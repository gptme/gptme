"""Lesson index for discovery and search."""

import dataclasses
import functools
import json
import logging
import os
import stat
import time
from pathlib import Path

from . import _trusted_cache_base
from .parser import Lesson, LessonMetadata, has_frontmatter_fence, parse_lesson

logger = logging.getLogger(__name__)


def _try_resolve_dir(dir_str: str, source: str) -> Path | None:
    """Resolve a user-configured directory, or warn and return None.

    ``Path.resolve`` raises on symlink loops (RuntimeError), over-long names
    (OSError ENAMETOOLONG) and NUL bytes (ValueError); one bad entry must not
    abort lesson discovery.
    """
    from ..util.workspace import resolve_in_workspace

    try:
        return resolve_in_workspace(Path(dir_str))
    except (OSError, RuntimeError, ValueError) as e:
        logger.warning(f"{source}: ignoring unresolvable path {dir_str!r}: {e}")
        return None


# Module-level cache for parsed lessons
# Key: lesson file path, Value: (mtime, parsed_lesson)
_LESSON_CACHE: dict[Path, tuple[float, Lesson]] = {}


# Parsed lessons also persist on disk, so short-lived processes (Claude Code
# hooks run one per prompt and tool call) don't re-parse every lesson file.
# Entries are keyed by absolute path and validated by mtime, size and file identity,
# and the whole cache is keyed on this module's and the parser's source, so a
# code change (including in an editable install) starts from scratch.
# The format is JSON, never pickle. The location honours the launch environment's
# XDG_CACHE_HOME, captured before workspace .env loading in lessons.__init__.
# User ownership alone cannot make a repository-provided cache trustworthy.
# It is only read if owned by the current user and not writable by others.
# GPTME_LESSON_CACHE=0 disables it.
_DISK_CACHE_FORMAT = 4  # 4: entries written inside the racy window are never stored

# Files whose mtime is within this window of now (or in the future) are not
# cached (see _cache_lesson).
_RACY_WINDOW_NS = 2_000_000_000
_disk_cache_loaded = False
_disk_cache_dirty = False

# Compact metadata-only cache for latency-sensitive hooks (`metadata_only=True`).
# Stores positional tuples keyed by str path (no body, no repeated JSON keys)
# and materializes Lesson objects lazily during directory scans so hook calls
# load in ~3 ms and only parse the 0-3 matched lesson files from disk.
_META_CACHE_FORMAT = 2
_META_RAW_CACHE: dict[str, list] = {}
_meta_cache_loaded = False
_meta_cache_dirty = False

_META_FIELDS = frozenset(f.name for f in dataclasses.fields(LessonMetadata))
_LESSON_FIELDS = frozenset(f.name for f in dataclasses.fields(Lesson)) - {
    "path",
    "metadata",
}


def _disk_cache_path() -> Path | None:
    if os.environ.get("GPTME_LESSON_CACHE", "1").lower() in ("0", "false", "no", "off"):
        return None
    return Path(_trusted_cache_base) / "gptme" / "lessons-cache.json"


def _meta_cache_path() -> Path | None:
    if os.environ.get("GPTME_LESSON_CACHE", "1").lower() in ("0", "false", "no", "off"):
        return None
    return Path(_trusted_cache_base) / "gptme" / "lessons-meta-cache.json"


def _disk_cache_key() -> list:
    from . import parser

    stamps: list[list[int] | None] = []
    for module_file in (__file__, parser.__file__):
        try:
            st = os.stat(module_file)
            stamps.append([st.st_mtime_ns, st.st_size])
        except (OSError, TypeError):
            stamps.append(None)
    return [_DISK_CACHE_FORMAT, *stamps]


def _meta_cache_key() -> list:
    return [_META_CACHE_FORMAT, *_disk_cache_key()[1:]]


def _metadata_to_dict(meta: LessonMetadata) -> dict:
    return {
        "name": meta.name,
        "description": meta.description,
        "depends": list(meta.depends),
        "id": meta.id,
        "keywords": list(meta.keywords),
        "patterns": list(meta.patterns),
        "tools": list(meta.tools),
        "status": meta.status,
        "globs": list(meta.globs),
        "priority": meta.priority,
        "triggers": list(meta.triggers),
        "always_apply": meta.always_apply,
        "version": meta.version,
    }


def _lesson_to_json(lesson: Lesson, *, include_body: bool = True) -> dict:
    return {
        "path": str(lesson.path),
        "metadata": _metadata_to_dict(lesson.metadata),
        "title": lesson.title,
        "description": lesson.description,
        "category": lesson.category,
        "body": lesson.body if include_body else "",
        "is_stub": lesson.is_stub if include_body else True,
        "malformed_frontmatter": lesson.malformed_frontmatter,
        "ambiguous_frontmatter": lesson.ambiguous_frontmatter,
    }


def _lesson_from_json(data: dict) -> Lesson:
    raw_meta = data["metadata"]
    metadata = LessonMetadata(
        **{k: v for k, v in raw_meta.items() if k in _META_FIELDS}
    )
    kwargs = {k: v for k, v in data.items() if k in _LESSON_FIELDS}
    return Lesson(path=Path(data["path"]), metadata=metadata, **kwargs)


def _lesson_to_meta_row(
    lesson: Lesson, mtime: float, sig: tuple[int, int, int]
) -> list:
    m = lesson.metadata
    return [
        mtime,
        sig[0],
        sig[1],
        sig[2],
        m.name,
        m.description,
        m.id,
        list(m.keywords),
        list(m.patterns),
        list(m.tools),
        m.status,
        list(m.globs),
        m.priority,
        m.always_apply,
        lesson.title,
        lesson.description,
        lesson.category,
        lesson.malformed_frontmatter,
        lesson.ambiguous_frontmatter,
    ]


def _lesson_from_meta_row(path_str: str, row: list) -> Lesson:
    return Lesson(
        path=Path(path_str),
        metadata=LessonMetadata(
            name=row[4],
            description=row[5],
            id=row[6],
            keywords=row[7],
            patterns=row[8],
            tools=row[9],
            status=row[10],
            globs=row[11],
            priority=row[12],
            always_apply=row[13],
        ),
        title=row[14],
        description=row[15],
        category=row[16],
        body="",
        is_stub=True,
        malformed_frontmatter=row[17],
        ambiguous_frontmatter=row[18],
    )


def _strip_lesson_body(lesson: Lesson) -> Lesson:
    return Lesson(
        path=lesson.path,
        metadata=lesson.metadata,
        title=lesson.title,
        description=lesson.description,
        category=lesson.category,
        body="",
        is_stub=True,
        malformed_frontmatter=lesson.malformed_frontmatter,
        ambiguous_frontmatter=lesson.ambiguous_frontmatter,
    )


def _load_disk_cache() -> None:
    global _disk_cache_loaded
    if _disk_cache_loaded:
        return
    _disk_cache_loaded = True
    path = _disk_cache_path()
    if path is None:
        return
    try:
        st = os.stat(path)
        if st.st_uid != os.getuid() or st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
            logger.debug(f"Ignoring lesson disk cache not private to this user: {path}")
            return
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return
    except Exception as e:  # corrupt or written by incompatible code: ignore
        logger.debug(f"Ignoring lesson disk cache: {e}")
        return
    if not isinstance(data, dict) or data.get("key") != _disk_cache_key():
        return
    entries = data.get("entries")
    if not isinstance(entries, dict):
        return
    for lesson_path, entry in entries.items():
        try:
            mtime, size, device, inode, lesson_data = entry
            key = Path(lesson_path)
            if key.is_absolute() and key not in _LESSON_CACHE:
                lesson = _lesson_from_json(lesson_data)
                _FILE_SIGNATURES[key] = (size, device, inode)
                _LESSON_CACHE[key] = (mtime, lesson)
        except Exception:
            continue


def _write_cache_file(path: Path, payload: dict) -> None:
    tmp: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        import tempfile  # only when writing; keeps hook imports light

        # mkstemp: unpredictable name, O_EXCL (never follows a planted symlink), 0600
        fd, tmp_name = tempfile.mkstemp(
            dir=path.parent, prefix=f"{path.name}.", suffix=".tmp"
        )
        tmp = Path(tmp_name)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"))
        os.replace(tmp, path)
    except Exception as e:  # cache is best-effort
        logger.debug(f"Could not write lesson disk cache: {e}")
        if tmp is not None:
            try:
                tmp.unlink()
            except OSError:
                pass


def _save_disk_cache() -> None:
    global _disk_cache_dirty, _meta_cache_dirty
    path = _disk_cache_path()
    if _disk_cache_dirty and path is not None:
        entries = {}
        for lesson_path, (mtime, lesson) in _LESSON_CACHE.items():
            if not lesson_path.is_absolute():
                continue  # relative keys could collide across workspaces
            signature = _FILE_SIGNATURES.get(lesson_path)
            if signature is None:
                continue
            entries[str(lesson_path)] = [mtime, *signature, _lesson_to_json(lesson)]
        _write_cache_file(path, {"key": _disk_cache_key(), "entries": entries})
        _disk_cache_dirty = False
    meta_path = _meta_cache_path()
    if _meta_cache_dirty and meta_path is not None:
        meta_entries = {k: v for k, v in _META_RAW_CACHE.items() if os.path.isabs(k)}
        _write_cache_file(
            meta_path, {"key": _meta_cache_key(), "entries": meta_entries}
        )
        _meta_cache_dirty = False


def _load_meta_cache() -> None:
    global _meta_cache_loaded
    if _meta_cache_loaded:
        return
    _meta_cache_loaded = True
    path = _meta_cache_path()
    if path is None:
        return
    try:
        st = os.stat(path)
        if st.st_uid != os.getuid() or st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
            logger.debug(f"Ignoring lesson meta cache not private to this user: {path}")
            return
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return
    except Exception as e:
        logger.debug(f"Ignoring lesson meta cache: {e}")
        return
    if not isinstance(data, dict) or data.get("key") != _meta_cache_key():
        return
    entries = data.get("entries")
    if not isinstance(entries, dict):
        return
    for lesson_path, row in entries.items():
        if (
            isinstance(lesson_path, str)
            and os.path.isabs(lesson_path)
            and isinstance(row, list)
            and len(row) == 19
            and lesson_path not in _META_RAW_CACHE
        ):
            _META_RAW_CACHE[lesson_path] = row


# Size and file identity associated with cached content, parsed locally or loaded
# from disk. Preserve them on save: a fresh stat could bless stale content. Device
# and inode distinguish symlink targets even with identical mtimes and sizes,
# without adding per-file realpath work to the hook's hot path.
_FILE_SIGNATURES: dict[Path, tuple[int, int, int]] = {}


@functools.lru_cache(maxsize=1024)
def _realpath_dir(directory: str) -> str:
    return os.path.realpath(directory)


def _realpath(path: Path) -> str:
    """``os.path.realpath`` for a file, resolving its directory once per scan.

    A file that is not itself a symlink resolves to its parent's real path plus
    its name; indexing calls this for every lesson, and full per-file resolution
    was a large share of a hook's runtime. The directory cache is cleared at the
    start of every index scan, so re-pointed directory symlinks are picked up.
    """
    if os.path.islink(path):
        return os.path.realpath(path)
    head, tail = os.path.split(os.fspath(path))
    return os.path.join(_realpath_dir(head), tail)


def _rel_posix(path: Path, directory: Path) -> str | None:
    """``path.relative_to(directory).as_posix()``, via a string prefix when possible.

    Index scans call this twice per lesson; pathlib's relative_to was a large
    share of a hook's runtime.
    """
    p, d = os.fspath(path), os.fspath(directory).rstrip(os.sep)
    if p.startswith(d + os.sep):
        return p[len(d) + 1 :].replace(os.sep, "/")
    try:
        return path.relative_to(directory).as_posix()
    except ValueError:
        return None


def _get_cached_lesson(
    path: Path,
    *,
    st: os.stat_result | None = None,
    metadata_only: bool = False,
) -> Lesson | None:
    """Get cached lesson if still valid.

    Args:
        path: Path to lesson file
        st: Optional pre-fetched stat_result from os.scandir
        metadata_only: If True, check the compact metadata-only cache first

    Returns:
        Cached lesson if valid, None otherwise
    """
    if metadata_only:
        _load_meta_cache()
        path_str = os.fspath(path)
        row = _META_RAW_CACHE.get(path_str)
        if row is not None:
            try:
                if st is None:
                    st = path.stat()
                if (
                    st.st_mtime == row[0]
                    and st.st_size == row[1]
                    and st.st_dev == row[2]
                    and st.st_ino == row[3]
                ):
                    return _lesson_from_meta_row(path_str, row)
            except FileNotFoundError:
                _META_RAW_CACHE.pop(path_str, None)
                return None
        # Reuse already-loaded in-process full cache if present.
        if path not in _LESSON_CACHE:
            return None
        cache = _LESSON_CACHE
        sigs = _FILE_SIGNATURES
    else:
        _load_disk_cache()
        cache = _LESSON_CACHE
        sigs = _FILE_SIGNATURES
        if path not in cache:
            return None

    cached_mtime, cached_lesson = cache[path]

    try:
        if st is None:
            st = path.stat()
        current_mtime = st.st_mtime
        expected_signature = sigs.get(path)
        if current_mtime == cached_mtime and expected_signature == (
            st.st_size,
            st.st_dev,
            st.st_ino,
        ):
            logger.debug(f"Cache hit: {path.name}")
            return cached_lesson
        logger.debug(f"Cache invalidated (file changed): {path.name}")
    except FileNotFoundError:
        # File was deleted, remove from cache
        logger.debug(f"Cache invalidated (file deleted): {path.name}")
        del cache[path]

    return None


def _cache_lesson(
    path: Path,
    lesson: Lesson,
    *,
    st: os.stat_result | None = None,
    metadata_only: bool = False,
) -> None:
    """Cache a parsed lesson.

    Args:
        path: Path to lesson file
        lesson: Parsed lesson
        st: Optional pre-fetched stat_result
        metadata_only: Also populate the compact metadata-only cache
    """
    global _disk_cache_dirty, _meta_cache_dirty
    try:
        if st is None:
            st = path.stat()
        # Racily clean (as in git): a file written within the timestamp
        # granularity of "now", or stamped in the future, can be rewritten
        # without its (mtime, size) changing, so a cached entry could hide that
        # edit. Parse it again next time rather than cache it.
        if st.st_mtime_ns > time.time_ns() - _RACY_WINDOW_NS:
            return
        sig = (st.st_size, st.st_dev, st.st_ino)
        _LESSON_CACHE[path] = (st.st_mtime, lesson)
        _FILE_SIGNATURES[path] = sig
        # Metadata-only callers never load lessons-cache.json, so
        # _LESSON_CACHE holds only this process's lessons. Rewriting the full
        # cache from it would drop every other entry; only mark it dirty when
        # the disk cache was loaded (the write is then a superset).
        if not metadata_only or _disk_cache_loaded:
            _disk_cache_dirty = True
        if metadata_only:
            _META_RAW_CACHE[os.fspath(path)] = _lesson_to_meta_row(
                lesson, st.st_mtime, sig
            )
            _meta_cache_dirty = True
        logger.debug(f"Cached lesson: {path.name}")
    except FileNotFoundError:
        logger.warning(f"Cannot cache lesson, file not found: {path}")


def clear_cache() -> None:
    """Clear the lesson cache.

    Useful for testing or when lessons are known to have changed.
    """
    global _disk_cache_loaded, _disk_cache_dirty, _meta_cache_loaded, _meta_cache_dirty
    cache_size = len(_LESSON_CACHE)
    _LESSON_CACHE.clear()
    _FILE_SIGNATURES.clear()
    _META_RAW_CACHE.clear()
    # Drop the persisted copy too: otherwise the next index build (here or in
    # another process) could restore the entries the caller just cleared.
    _disk_cache_loaded = True
    _disk_cache_dirty = False
    _meta_cache_loaded = True
    _meta_cache_dirty = False
    for path in (_disk_cache_path(), _meta_cache_path()):
        if path is not None:
            try:
                path.unlink()
            except OSError:
                pass
    logger.info(f"Cleared lesson cache ({cache_size} entries)")


def get_cache_stats() -> dict[str, int]:
    """Get cache statistics.

    Returns:
        Dictionary with cache statistics
    """
    return {
        "cached_lessons": len(_LESSON_CACHE),
    }


class LessonIndex:
    """Index of available lessons with search capabilities."""

    def __init__(
        self,
        lesson_dirs: list[Path] | None = None,
        *,
        metadata_only: bool = False,
    ):
        """Initialize lesson index.

        Args:
            lesson_dirs: Directories to search for lessons.
                         If None, uses default locations.
            metadata_only: Load metadata-only stubs from the compact cache when
                           available (bodies hydrated on demand via
                           ``materialize_lesson``). Intended for fast hook matching.
        """
        self.lesson_dirs = lesson_dirs or self._default_dirs()
        self.metadata_only = metadata_only
        self.lessons: list[Lesson] = []
        self._manifest_stub_paths: set[Path] = set()
        self._index_lessons()

    @staticmethod
    def _default_dirs() -> list[Path]:
        """Get default lesson and skill directories.

        Searches for lessons/skills in:

        User-level (lessons):
        - $XDG_CONFIG_HOME/gptme/lessons (i.e. get_config_dir()/lessons)
        - ~/.config/gptme/lessons (fallback for backward compatibility)
        - ~/.agents/lessons (cross-platform standard)

        User-level (skills, Anthropic SKILL.md format):
        - $XDG_CONFIG_HOME/gptme/skills (i.e. get_config_dir()/skills)
        - ~/.config/gptme/skills (fallback for backward compatibility)
        - ~/.claude/skills (Claude CLI compatibility)
        - ~/.agents/skills (cross-platform standard)

        Workspace-level (lessons):
        - ./lessons
        - ./.gptme/lessons

        Workspace-level (skills):
        - ./skills
        - ./.gptme/skills

        Also:
        - Configured directories from gptme.toml
        - .cursor/ directory (Cursor rules compatibility)

        Note: Skills use the same parser as lessons but with
        'name' and 'description' frontmatter instead of 'keywords'.
        """
        from pathlib import Path

        from ..config import get_config
        from ..util.workspace import current_workspace

        workspace = current_workspace()
        dirs = []

        # === User-level lessons directories ===

        # gptme native config (use get_config_dir to honour XDG_CONFIG_HOME)
        from ..dirs import (
            _claude_config_dir,
            claude_config_dir_rejected,
            get_config_dir,
        )

        config_dir = get_config_dir() / "lessons"
        if config_dir.exists():
            dirs.append(config_dir)

        # Fallback to old hardcoded path for backward compatibility
        # (when XDG_CONFIG_HOME is set to something other than ~/.config)
        legacy_config_dir = Path.home() / ".config" / "gptme" / "lessons"
        if legacy_config_dir.exists() and legacy_config_dir != config_dir:
            dirs.append(legacy_config_dir)

        # Cross-platform standard (~/.agents/lessons)
        agents_lessons_dir = Path.home() / ".agents" / "lessons"
        if agents_lessons_dir.exists():
            dirs.append(agents_lessons_dir)

        # === User-level skills directories ===

        # gptme native skills (use get_config_dir to honour XDG_CONFIG_HOME)
        gptme_skills_dir = get_config_dir() / "skills"
        if gptme_skills_dir.exists():
            dirs.append(gptme_skills_dir)

        # Fallback to old hardcoded path for backward compatibility
        # (when XDG_CONFIG_HOME is set to something other than ~/.config)
        legacy_skills_dir = Path.home() / ".config" / "gptme" / "skills"
        if legacy_skills_dir.exists() and legacy_skills_dir != gptme_skills_dir:
            dirs.append(legacy_skills_dir)

        # Claude CLI compatibility ($CLAUDE_CONFIG_DIR/skills or ~/.claude/skills)
        if not claude_config_dir_rejected(os.environ.get("CLAUDE_CONFIG_DIR")):
            claude_skills_dir = _claude_config_dir() / "skills"
            if claude_skills_dir.exists():
                dirs.append(claude_skills_dir)

        # Cross-platform standard (~/.agents/skills)
        agents_skills_dir = Path.home() / ".agents" / "skills"
        if agents_skills_dir.exists():
            dirs.append(agents_skills_dir)

        # === Workspace-level lessons directories ===

        # Current workspace lessons
        workspace_dir = workspace / "lessons"
        if workspace_dir.exists():
            dirs.append(workspace_dir)

        # Project-local lessons (.gptme/lessons/)
        gptme_lessons_dir = workspace / ".gptme" / "lessons"
        if gptme_lessons_dir.exists():
            dirs.append(gptme_lessons_dir)

        # === Workspace-level skills directories ===

        # Current workspace skills
        workspace_skills_dir = workspace / "skills"
        if workspace_skills_dir.exists():
            dirs.append(workspace_skills_dir)

        # Project-local skills (.gptme/skills/)
        gptme_project_skills_dir = workspace / ".gptme" / "skills"
        if gptme_project_skills_dir.exists():
            dirs.append(gptme_project_skills_dir)

        # Cursor rules directory (.cursor/)
        cursor_dir = workspace / ".cursor"
        if cursor_dir.exists():
            dirs.append(cursor_dir)
            logger.debug("Using Cursor rules from .cursor/ directory")

        # Check for legacy .cursorrules file and provide guidance
        cursorrules_file = workspace / ".cursorrules"
        if cursorrules_file.exists():
            logger.debug(
                "Found .cursorrules file, consider migrating to .cursor/ directory with .mdc files"
            )

        # Extra directories from environment variable (colon-separated)
        # Useful for injecting external lesson sets (e.g., agent workspace lessons
        # during eval runs, or shared lesson libraries across projects)
        extra_dirs_env = os.environ.get("GPTME_LESSONS_EXTRA_DIRS", "")
        if extra_dirs_env:
            for dir_str in extra_dirs_env.split(os.pathsep):
                dir_str = dir_str.strip()
                if dir_str:
                    extra_dir = _try_resolve_dir(dir_str, "GPTME_LESSONS_EXTRA_DIRS")
                    if extra_dir is None:
                        continue
                    if os.path.exists(extra_dir):
                        dirs.append(extra_dir)
                        logger.debug(f"Added extra lesson dir from env: {extra_dir}")
                    else:
                        logger.warning(
                            f"GPTME_LESSONS_EXTRA_DIRS: directory not found: {extra_dir}"
                        )

        # Configured directories from config
        config = get_config()

        # User config lessons directories
        if config.user and config.user.lessons and config.user.lessons.dirs:
            for dir_str in config.user.lessons.dirs:
                lesson_dir = _try_resolve_dir(dir_str, "[lessons] dirs")
                if lesson_dir is not None and os.path.exists(lesson_dir):
                    dirs.append(lesson_dir)

        # Project config lessons directories
        if config.project and config.project.lessons.dirs:
            for dir_str in config.project.lessons.dirs:
                lesson_dir = Path(dir_str)
                # Make relative paths relative to config file location or cwd
                if not lesson_dir.is_absolute():
                    lesson_dir = workspace / lesson_dir
                if os.path.exists(lesson_dir):
                    dirs.append(lesson_dir)

        # Plugin lesson directories (auto-discovered from user + project [plugins])
        plugin_paths, enabled_plugins = config.get_plugin_config()
        if plugin_paths:
            from ..plugins import _enabled_matcher, discover_plugins

            plugin_paths = [
                rp
                for p in plugin_paths
                if (rp := _try_resolve_dir(str(p), "[plugins] paths")) is not None
            ]
            plugins = discover_plugins(plugin_paths)
            is_enabled = _enabled_matcher(enabled_plugins)
            for plugin in plugins:
                if not is_enabled(plugin.name):
                    continue
                # Check for lessons/ directory in plugin
                # For flat layout: lessons/ is directly in plugin.path
                # For src/ layout: plugin.path is src/module/, so lessons/ is at project root
                plugin_lessons_dir = plugin.path / "lessons"
                if plugin_lessons_dir.is_dir():
                    dirs.append(plugin_lessons_dir)
                    logger.debug(
                        f"Found plugin lessons: {plugin.name} -> {plugin_lessons_dir}"
                    )
                else:
                    # Check for src/ layout: walk up to find project root
                    # plugin.path might be /project/src/module/, lessons at /project/lessons/
                    project_root = plugin.path.parent.parent
                    if (project_root / "pyproject.toml").exists():
                        project_lessons_dir = project_root / "lessons"
                        if project_lessons_dir.is_dir():
                            dirs.append(project_lessons_dir)
                            logger.debug(
                                f"Found plugin lessons (src layout): {plugin.name} -> {project_lessons_dir}"
                            )

        return dirs

    def _index_lessons(self) -> None:
        """Discover and parse all lessons (with caching and deduplication).

        Deduplication is two-level:
        1. By resolved path (realpath) — catches symlinks to the same file
        2. By relative filename — catches same-named lessons across directories

        Directory order determines precedence (first directory wins):
        1. User config (get_config_dir()/lessons, honouring XDG_CONFIG_HOME)
        2. Legacy user config (~/.config/gptme/lessons, fallback for XDG compat)
        3. Workspace (./lessons)
        4. Configured dirs (from gptme.toml)

        Malformed headers are fallbacks behind valid copies. This includes an
        unclosed opening ``---`` line or string-valued block, which are ambiguous
        with Markdown dividers and prose.
        """
        self.lessons = []
        self._manifest_stub_paths = set()
        _realpath_dir.cache_clear()
        cache_hits = 0
        cache_misses = 0
        skipped_duplicates = 0
        # Track seen lesson paths (resolved via realpath) for deduplication
        # This handles symlinks pointing to the same file
        seen_paths: set[str] = set()
        # Track seen relative paths for cross-directory deduplication
        # This handles same-named lessons in different configured directories
        # (e.g. lessons/social/foo.md and gptme-contrib/lessons/social/foo.md)
        seen_rel_paths: set[str] = set()
        # Track seen skill names for cross-directory deduplication.
        # Skills live in a directory named after the skill and every file is
        # called SKILL.md, so relative-path dedup can never collapse two copies
        # of the same skill (backup/snapshot dirs, versioned skill packs).
        seen_skill_names: set[str] = set()
        # Keep ordinary lessons with default metadata as a last resort. An
        # opening Markdown divider is indistinguishable from an unclosed header.
        fallback_lessons: list[tuple[Path, Lesson]] = []

        for lesson_dir in self.lesson_dirs:
            if not lesson_dir.exists():
                logger.debug(f"Lesson directory not found: {lesson_dir}")
                continue

            hits, misses, skipped = self._index_directory(
                lesson_dir,
                seen_paths,
                seen_rel_paths,
                seen_skill_names,
                fallback_lessons,
            )
            cache_hits += hits
            cache_misses += misses
            skipped_duplicates += skipped

        # Only after all roots have been scanned can we know that no valid copy
        # (including an intentionally inactive one) reserved this fallback's slot.
        for directory, lesson in fallback_lessons:
            if self._claim_lesson_slot(
                lesson.path, directory, seen_paths, seen_rel_paths
            ):
                self.lessons.append(lesson)
            else:
                skipped_duplicates += 1

        if cache_misses:
            _save_disk_cache()

        log_parts = [f"Indexed {len(self.lessons)} lessons"]
        log_parts.append(f"(cache: {cache_hits} hits, {cache_misses} misses)")
        if skipped_duplicates > 0:
            log_parts.append(f"(skipped {skipped_duplicates} duplicates)")
        logger.debug(" ".join(log_parts))

    def _index_directory(
        self,
        directory: Path,
        seen_paths: set[str],
        seen_rel_paths: set[str],
        seen_skill_names: set[str],
        fallback_lessons: list[tuple[Path, Lesson]],
    ) -> tuple[int, int, int]:
        """Index all lessons in a directory (with caching and deduplication).

        Args:
            directory: Directory to scan for lessons
            seen_paths: Set of resolved lesson paths already indexed (for deduplication)
            seen_rel_paths: Set of relative paths already indexed (cross-dir dedup)
            seen_skill_names: Set of skill names already indexed (cross-dir dedup)
            fallback_lessons: Ordinary lessons to retain if no valid copy wins

        Returns:
            Tuple of (cache_hits, cache_misses, skipped_duplicates)
        """
        cache_hits = 0
        cache_misses = 0
        skipped_duplicates = 0

        manifest_lessons, manifest_skill_paths = self._load_manifest_skill_stubs(
            directory
        )
        for lesson in manifest_lessons:
            if not self._claim_lesson_slot(
                lesson.path,
                directory,
                seen_paths,
                seen_rel_paths,
            ):
                skipped_duplicates += 1
                continue

            stub_skill_name = (lesson.metadata.name or lesson.path.parent.name).lower()
            if stub_skill_name in seen_skill_names:
                logger.debug(
                    f"Skipping duplicate skill: {stub_skill_name} "
                    f"(same skill name already indexed from earlier directory)"
                )
                skipped_duplicates += 1
                continue

            if lesson.metadata.status != "active":
                logger.debug(
                    "Skipping %s lesson: %s", lesson.metadata.status, lesson.path
                )
                continue

            seen_skill_names.add(stub_skill_name)
            self._manifest_stub_paths.add(lesson.path)
            self.lessons.append(lesson)

        manifest_skill_strs = {os.fspath(p) for p in manifest_skill_paths}

        # Walk once via os.scandir (replaces separate rglob("*.md") + rglob("*.mdc")).
        # Skips hidden subdirs and worktree/ during traversal so we never descend
        # into .git/, .trash/, or nested worktrees.
        root_str = os.fspath(directory)
        stack: list[tuple[str, str]] = [(root_str, "")]
        while stack:
            cur_dir, cur_rel = stack.pop()
            try:
                with os.scandir(cur_dir) as it:
                    entries = list(it)
            except OSError:
                continue

            subdirs: list[tuple[str, str]] = []
            for de in entries:
                name = de.name
                try:
                    is_link = de.is_symlink()
                    is_dir = de.is_dir(follow_symlinks=False)
                except OSError:
                    continue

                if is_dir:
                    # Skip hidden subdirs (.git, .trash, ...) and *worktree/ dirs.
                    if name.startswith(".") or name.endswith("worktree"):
                        logger.debug(
                            f"Skipping lesson in excluded/hidden directory: {de.path}"
                        )
                        continue
                    next_rel = f"{cur_rel}/{name}" if cur_rel else name
                    subdirs.append((de.path, next_rel))
                    continue

                if not name.endswith((".md", ".mdc")):
                    continue

                # Skip special files
                name_lower = name.lower()
                if name_lower in ("readme.md", "todo.md"):
                    continue
                if "template" in name_lower:
                    continue

                de_path = de.path
                if manifest_skill_strs and de_path in manifest_skill_strs:
                    continue

                rel_posix = f"{cur_rel}/{name}" if cur_rel else name
                if "worktree/" in f"/{rel_posix}" or "/.git/" in f"/{rel_posix}":
                    logger.debug(f"Skipping lesson in excluded directory: {de_path}")
                    continue

                # Compute resolved path once using cached directory realpath
                resolved_path = (
                    os.path.realpath(de_path)
                    if is_link
                    else os.path.join(_realpath_dir(cur_dir), name)
                )

                # Check the slot without reserving it: the slot is reserved only
                # once this copy loads cleanly, so a malformed copy cannot block a
                # valid copy at the same relative path in a later directory.
                if resolved_path in seen_paths or rel_posix in seen_rel_paths:
                    skipped_duplicates += 1
                    continue

                # Ultra-fast path for metadata_only warm cache hits: validate
                # stat directly against _META_RAW_CACHE without allocating Path
                # or Lesson objects for inactive/archived files.
                if self.metadata_only:
                    _load_meta_cache()
                    row = _META_RAW_CACHE.get(de_path)
                    if row is not None:
                        try:
                            st = de.stat()
                        except OSError as e:
                            logger.warning(f"Failed to parse lesson {de_path}: {e}")
                            continue
                        if (
                            st.st_mtime == row[0]
                            and st.st_size == row[1]
                            and st.st_dev == row[2]
                            and st.st_ino == row[3]
                        ):
                            cache_hits += 1
                            if not row[17] and name_lower != "skill.md":
                                seen_paths.add(resolved_path)
                                seen_rel_paths.add(rel_posix)
                                if row[10] != "active":
                                    continue
                                self.lessons.append(_lesson_from_meta_row(de_path, row))
                                continue

                lesson_file = Path(de_path)
                try:
                    st = de.stat()
                    lesson, from_cache = self._load_lesson_file(
                        lesson_file, st=st, metadata_only=self.metadata_only
                    )
                    if from_cache:
                        cache_hits += 1
                    else:
                        cache_misses += 1
                except Exception as e:
                    # Parse failures must not reserve the skill name: a later,
                    # valid copy of the same skill should still be indexed.
                    logger.warning(f"Failed to parse lesson {lesson_file}: {e}")
                    continue

                if lesson.malformed_frontmatter:
                    # Do not reserve the path: a valid copy in a later root wins.
                    # Preserve ordinary body-only lessons if no valid copy exists;
                    # malformed skills still require usable frontmatter as before.
                    if name_lower != "skill.md":
                        fallback_lessons.append((directory, lesson))
                        if lesson.ambiguous_frontmatter:
                            logger.debug(
                                "Using default lesson metadata: %s", lesson_file
                            )
                        else:
                            logger.warning(
                                "Malformed lesson frontmatter: %s", lesson_file
                            )
                    else:
                        logger.warning("Malformed lesson frontmatter: %s", lesson_file)
                    continue

                # Skills are identified by their declared name, not by file path:
                # the file is always SKILL.md, so relative-path dedup can never
                # collapse two copies of the same skill (backup/snapshot dirs,
                # versioned skill packs). The name is reserved only after the
                # lesson parses cleanly.
                skill_name: str | None = None
                if name_lower == "skill.md":
                    if lesson.metadata.name:
                        skill_name = lesson.metadata.name.lower()
                    else:
                        try:
                            has_frontmatter = has_frontmatter_fence(
                                lesson_file.read_text(encoding="utf-8")
                            )
                        except (OSError, UnicodeDecodeError):
                            logger.warning(
                                f"Skipping unreadable skill file: {lesson_file}"
                            )
                            continue
                        if has_frontmatter:
                            logger.warning(
                                f"Skipping skill with unparseable frontmatter: {lesson_file}"
                            )
                            continue
                        skill_name = lesson_file.parent.name.lower()

                # Loaded cleanly: now reserve the path slot (first valid copy wins).
                seen_paths.add(resolved_path)
                seen_rel_paths.add(rel_posix)
                if skill_name is not None and skill_name in seen_skill_names:
                    logger.debug(
                        f"Skipping duplicate skill: {skill_name} "
                        f"(same skill name already indexed from earlier directory)"
                    )
                    skipped_duplicates += 1
                    continue

                # Filter based on status - only include active lessons
                if lesson.metadata.status != "active":
                    logger.debug(
                        "Skipping %s lesson: %s", lesson.metadata.status, lesson_file
                    )
                    continue

                if skill_name is not None:
                    seen_skill_names.add(skill_name)
                self.lessons.append(lesson)

            if subdirs:
                stack.extend(subdirs)

        return cache_hits, cache_misses, skipped_duplicates

    @staticmethod
    def _load_lesson_file(
        path: Path,
        *,
        st: os.stat_result | None = None,
        metadata_only: bool = False,
    ) -> tuple[Lesson, bool]:
        """Load a lesson file, using the cache when possible."""
        lesson = _get_cached_lesson(path, st=st, metadata_only=metadata_only)
        if lesson is not None:
            return lesson, True

        lesson = parse_lesson(path)
        _cache_lesson(path, lesson, st=st, metadata_only=metadata_only)
        return (_strip_lesson_body(lesson) if metadata_only else lesson), False

    @staticmethod
    def _skill_path_from_manifest_entry(directory: Path, entry_path: str) -> Path:
        """Resolve a manifest entry path to its SKILL.md file."""
        skill_path = directory / Path(entry_path)
        if skill_path.name.lower() != "skill.md":
            skill_path = skill_path / "SKILL.md"
        return skill_path

    def _load_manifest_skill_stubs(
        self, directory: Path
    ) -> tuple[list[Lesson], set[Path]]:
        """Load lightweight skill stubs from ``index.json`` when present."""
        manifest_path = directory / "index.json"
        if not manifest_path.is_file():
            return [], set()

        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as e:
            logger.warning(f"Failed to read skill manifest {manifest_path}: {e}")
            return [], set()

        if not isinstance(manifest, dict):
            logger.warning(f"Skill manifest {manifest_path} is not a JSON object")
            return [], set()

        skills = manifest.get("skills")
        if not isinstance(skills, list):
            logger.warning(
                f"Skill manifest {manifest_path} is missing a top-level 'skills' list"
            )
            return [], set()

        stubs: list[Lesson] = []
        manifest_paths: set[Path] = set()

        for entry in skills:
            if not isinstance(entry, dict):
                continue

            name = entry.get("name")
            entry_path = entry.get("path")
            if not isinstance(name, str) or not name.strip():
                continue
            if not isinstance(entry_path, str) or not entry_path.strip():
                continue

            skill_file = self._skill_path_from_manifest_entry(directory, entry_path)

            # Apply the same hidden-subdirectory exclusion as the recursive
            # scan: a manifest entry pointing into e.g. .trash/<snap>/<skill>
            # must not stay discoverable while the live copy is filtered out.
            if self._is_in_hidden_subdir(directory, skill_file):
                logger.debug(
                    f"Skipping manifest skill in hidden subdirectory: {skill_file}"
                )
                continue

            if not skill_file.is_file():
                logger.warning(
                    f"Skill manifest {manifest_path} references missing file: {skill_file}"
                )
                continue

            manifest_paths.add(skill_file)

            raw_keywords = entry.get("keywords", [])
            if isinstance(raw_keywords, str):
                raw_keywords = [raw_keywords]
            elif not isinstance(raw_keywords, list):
                raw_keywords = []
            keywords = [kw for kw in raw_keywords if isinstance(kw, str) and kw.strip()]

            raw_depends = entry.get("depends", [])
            if isinstance(raw_depends, str):
                raw_depends = [raw_depends]
            elif not isinstance(raw_depends, list):
                raw_depends = []
            depends = [dep for dep in raw_depends if isinstance(dep, str) and dep]

            description = entry.get("description", "")
            if not isinstance(description, str):
                description = ""

            status = entry.get("status", "active")
            if not isinstance(status, str):
                status = "active"

            stubs.append(
                Lesson(
                    path=skill_file,
                    metadata=self._manifest_metadata(
                        name=name.strip(),
                        description=description.strip(),
                        keywords=keywords,
                        depends=depends,
                        status=status,
                    ),
                    title=name.strip(),
                    description=description.strip(),
                    category=skill_file.parent.name,
                    body="",
                    is_stub=True,
                )
            )

        return stubs, manifest_paths

    @staticmethod
    def _is_in_hidden_subdir(directory: Path, path: Path) -> bool:
        """True if ``path`` sits under a hidden subdirectory of ``directory``.

        The scan root itself may be hidden (e.g. ~/.claude/skills) — only
        sub-components below the root are checked.
        """
        rel = _rel_posix(path, directory)
        if rel is None:
            return False
        return any(part.startswith(".") for part in rel.split("/")[:-1])

    @staticmethod
    def _manifest_metadata(
        *,
        name: str,
        description: str,
        keywords: list[str],
        depends: list[str],
        status: str,
    ):
        return LessonMetadata(
            name=name,
            description=description,
            depends=depends,
            keywords=keywords,
            status=status,
        )

    @staticmethod
    def _claim_lesson_slot(
        lesson_file: Path,
        directory: Path,
        seen_paths: set[str],
        seen_rel_paths: set[str],
        *,
        reserve: bool = True,
    ) -> bool:
        """Reserve a lesson path slot for deduplication, first directory wins.

        With ``reserve=False`` only check that the slot is free, without
        claiming it.
        """
        relative_name = _rel_posix(lesson_file, directory)
        if relative_name is None:
            logger.warning(
                f"Skipping out-of-tree lesson while indexing {directory}: {lesson_file}"
            )
            return False

        resolved_path = _realpath(lesson_file)
        if resolved_path in seen_paths:
            logger.debug(
                f"Skipping duplicate lesson: {relative_name} "
                f"(resolves to already indexed file)"
            )
            return False

        if relative_name in seen_rel_paths:
            logger.debug(
                f"Skipping duplicate lesson: {relative_name} "
                f"(same relative path already indexed from earlier directory)"
            )
            return False

        if reserve:
            seen_paths.add(resolved_path)
            seen_rel_paths.add(relative_name)
        return True

    def materialize_lesson(self, lesson: Lesson, *, persist: bool = True) -> Lesson:
        """Load a skill stub, persisting it unless the caller will save a batch."""
        if not lesson.is_stub:
            return lesson

        try:
            if self.metadata_only:
                # Avoid loading the full 5+ MB lessons-cache.json just to hydrate
                # the 1-3 matched lessons for a hook invocation.
                return parse_lesson(lesson.path)
            materialized, from_cache = self._load_lesson_file(lesson.path)
            if persist and not from_cache:
                # Stubs are parsed after the index scan's cache save. Persist
                # selected skills too, so the next short-lived hook reuses them.
                _save_disk_cache()
            return materialized
        except Exception as e:
            logger.warning(f"Failed to materialize stub {lesson.path}: {e}")
            return lesson

    def search(self, query: str) -> list[Lesson]:
        """Search lessons by keyword or content.

        Args:
            query: Search query (case-insensitive)

        Returns:
            List of matching lessons
        """
        query_lower = query.lower()
        results = []

        for lesson in self.lessons:
            # Check skill name (metadata.name)
            if lesson.metadata.name and query_lower in lesson.metadata.name.lower():
                results.append(lesson)
                continue

            # Check title
            if query_lower in lesson.title.lower():
                results.append(lesson)
                continue

            # Check skill description (metadata.description)
            if (
                lesson.metadata.description
                and query_lower in lesson.metadata.description.lower()
            ):
                results.append(lesson)
                continue

            # Check description
            if query_lower in lesson.description.lower():
                results.append(lesson)
                continue

            # Check keywords
            if any(query_lower in kw.lower() for kw in lesson.metadata.keywords):
                results.append(lesson)
                continue

        materialized = [
            self.materialize_lesson(lesson, persist=False) for lesson in results
        ]
        _save_disk_cache()
        return materialized

    def get_by_category(self, category: str) -> list[Lesson]:
        """Get all lessons in a category.

        Args:
            category: Category name (e.g., "tools", "patterns")

        Returns:
            List of lessons in category (stubs are materialized on return)
        """
        materialized = [
            self.materialize_lesson(lesson, persist=False)
            for lesson in self.lessons
            if lesson.category == category
        ]
        _save_disk_cache()
        return materialized

    def refresh(self) -> None:
        """Refresh the index by re-parsing all lessons."""
        self._index_lessons()


def active_matches(index: "LessonIndex", matches: list) -> list:
    """Materialize matched skill stubs and drop any that are not active.

    A manifest entry without a status becomes an active stub, so matching
    admits it before SKILL.md is read. Call this right after matching, before
    dedup, truncation, dropout logging and budgets, so an archived or
    deprecated skill neither takes a slot nor is recorded as injected.
    """
    for match in matches:
        if match.lesson.is_stub:
            match.lesson = index.materialize_lesson(match.lesson)
    return [m for m in matches if m.lesson.metadata.status == "active"]
