"""Lesson index for discovery and search."""

import dataclasses
import functools
import json
import logging
import os
import stat
import threading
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
# Key: lesson file path as a string (hashing a Path is slow, and a hook looks up
# every lesson), Value: (mtime, parsed_lesson)
_LESSON_CACHE: dict[str, tuple[float, Lesson]] = {}
_CACHE_LOCK = threading.RLock()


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
_cache_generation = 0


def _disk_cache_path() -> Path | None:
    if os.environ.get("GPTME_LESSON_CACHE", "1").lower() in ("0", "false", "no", "off"):
        return None
    return Path(_trusted_cache_base) / "gptme" / "lessons-cache.json"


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


def _lesson_to_json(lesson: Lesson) -> dict:
    data = dataclasses.asdict(lesson)
    data["path"] = str(lesson.path)
    return data


_META_FIELDS = {f.name for f in dataclasses.fields(LessonMetadata)}
_LESSON_FIELDS = {f.name for f in dataclasses.fields(Lesson)} - {"path", "metadata"}


def _lesson_from_json(data: dict) -> Lesson:
    metadata = LessonMetadata(
        **{k: v for k, v in data["metadata"].items() if k in _META_FIELDS}
    )
    kwargs = {k: v for k, v in data.items() if k in _LESSON_FIELDS}
    return Lesson(path=Path(data["path"]), metadata=metadata, **kwargs)


def _load_disk_cache() -> None:
    global _disk_cache_loaded
    with _CACHE_LOCK:
        if _disk_cache_loaded:
            return
        _disk_cache_loaded = True
        load_generation = _cache_generation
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
    parsed: list[tuple[str, float, tuple[int, int, int], Lesson]] = []
    for lesson_path, entry in entries.items():
        try:
            mtime, size, device, inode, lesson_data = entry
            if os.path.isabs(lesson_path):
                lesson = _lesson_from_json(lesson_data)
                parsed.append((lesson_path, mtime, (size, device, inode), lesson))
        except Exception:
            continue
    with _CACHE_LOCK:
        # A concurrent clear must not be undone by this in-flight disk load.
        if _cache_generation != load_generation:
            return
        for lesson_path, mtime, signature, lesson in parsed:
            if lesson_path not in _LESSON_CACHE:
                _FILE_SIGNATURES[lesson_path] = signature
                _LESSON_CACHE[lesson_path] = (mtime, lesson)


def _save_disk_cache() -> None:
    global _disk_cache_dirty
    path = _disk_cache_path()
    if path is None:
        return
    with _CACHE_LOCK:
        if not _disk_cache_dirty:
            return
        snapshot_generation = _cache_generation
        snapshot = [
            (lesson_path, mtime, _FILE_SIGNATURES.get(lesson_path), lesson)
            for lesson_path, (mtime, lesson) in _LESSON_CACHE.items()
        ]
    entries = {}
    for lesson_path, mtime, signature, lesson in snapshot:
        if not os.path.isabs(lesson_path):
            continue  # relative keys could collide across workspaces
        if signature is None:
            continue
        entries[lesson_path] = [mtime, *signature, _lesson_to_json(lesson)]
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
            # dumps, not dump: only dumps uses the fast C encoder
            f.write(json.dumps({"key": _disk_cache_key(), "entries": entries}))
        with _CACHE_LOCK:
            # Never publish a snapshot invalidated during serialization or I/O.
            if _cache_generation != snapshot_generation:
                tmp.unlink()
                return
            os.replace(tmp, path)
            _disk_cache_dirty = False
    except Exception as e:  # cache is best-effort
        logger.debug(f"Could not write lesson disk cache: {e}")
        if tmp is not None:
            try:
                tmp.unlink()
            except OSError:
                pass


# Size and file identity associated with cached content, parsed locally or loaded
# from disk. Preserve them on save: a fresh stat could bless stale content. Device
# and inode distinguish symlink targets even with identical mtimes and sizes,
# without adding per-file realpath work to the hook's hot path.
_FILE_SIGNATURES: dict[str, tuple[int, int, int]] = {}


@functools.lru_cache(maxsize=1024)
def _realpath_dir(directory: str) -> str:
    return os.path.realpath(directory)


@functools.cache
def _realpath(path: Path) -> str:
    """``os.path.realpath`` for a file, resolving its directory once per scan.

    A file that is not itself a symlink resolves to its parent's real path plus
    its name; indexing calls this for every lesson, and full per-file resolution
    was a large share of a hook's runtime. Both caches are cleared at the start of
    every index scan, so re-pointed symlinks are picked up.
    """
    if os.path.islink(path):
        return os.path.realpath(path)
    head, tail = os.path.split(os.fspath(path))
    return os.path.join(_realpath_dir(head), tail)


def _find_lesson_files(directory: Path) -> list[Path]:
    """Every ``.md`` file below *directory*, then every ``.mdc`` file.

    Does not enter hidden directories (``.git``; a ``.trash`` copy must not win
    over the live one), worktrees, which often hold copied lessons, or
    ``node_modules``: npm packages can ship skills of their own, which nobody
    installed as skills. That is about directories below the root:
    ``~/.claude/skills`` itself is searched.
    """
    md: list[Path] = []
    mdc: list[Path] = []
    for root, dirs, files in os.walk(directory):
        dirs[:] = [
            d
            for d in dirs
            if not d.startswith(".")
            and not d.endswith("worktree")
            and d != "node_modules"
        ]
        for name in files:
            normalized = os.path.normcase(name)
            if normalized.endswith(".md"):
                md.append(Path(root, name))
            elif normalized.endswith(".mdc"):
                mdc.append(Path(root, name))
    return md + mdc


def _is_within(real_path: str, real_root: str) -> bool:
    """Whether one resolved path is *real_root* or lies below it."""
    return real_path == real_root or real_path.startswith(
        real_root.rstrip(os.sep) + os.sep
    )


# Directories searched in every workspace, without any configuration.
# Listing one here also confines it: links in it must not leave the workspace.
_WORKSPACE_DIRS = (
    "lessons",
    ".gptme/lessons",
    "skills",
    ".gptme/skills",
    ".claude/skills",
    ".agents/skills",
    ".cursor",
)


def _repository_dirs() -> tuple[str, set[Path], set[Path]]:
    """Resolved workspace, and the lesson directories the repository controls.

    Returns ``(real_workspace, discovered, configured)``. A repository can ship
    symlinks, so what these directories contain must stay inside the workspace.
    """
    from ..config import get_config
    from ..util.workspace import current_workspace

    workspace = current_workspace()
    project = get_config().project
    # With the home directory as workspace these are the user's own. Fixed paths,
    # not CLAUDE_CONFIG_DIR: no variable may lift the confinement of a project.
    own = {Path.home() / name / "skills" for name in (".agents", ".claude")}
    return (
        os.path.realpath(workspace),
        {workspace / name for name in _WORKSPACE_DIRS} - own,
        {workspace / name for name in (project.lessons.dirs if project else [])},
    )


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


def _get_cached_lesson(path: Path) -> Lesson | None:
    """Get cached lesson if still valid.

    Args:
        path: Path to lesson file

    Returns:
        Cached lesson if valid, None otherwise
    """
    global _disk_cache_dirty, _cache_generation
    _load_disk_cache()
    key = os.fspath(path)
    with _CACHE_LOCK:
        entry = _LESSON_CACHE.get(key)
        if entry is None:
            return None
        cached_mtime, cached_lesson = entry
        expected_signature = _FILE_SIGNATURES.get(key)

    try:
        st = os.stat(key)
        current_mtime = st.st_mtime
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
        with _CACHE_LOCK:
            _LESSON_CACHE.pop(key, None)
            _FILE_SIGNATURES.pop(key, None)
            _disk_cache_dirty = True
            _cache_generation += 1

    return None


def _cache_lesson(path: Path, lesson: Lesson) -> None:
    """Cache a parsed lesson.

    Args:
        path: Path to lesson file
        lesson: Parsed lesson
    """
    global _disk_cache_dirty, _cache_generation
    try:
        st = path.stat()
        # Racily clean (as in git): a file written within the timestamp
        # granularity of "now", or stamped in the future, can be rewritten
        # without its (mtime, size) changing, so a cached entry could hide that
        # edit. Parse it again next time rather than cache it.
        if st.st_mtime_ns > time.time_ns() - _RACY_WINDOW_NS:
            return
        key = os.fspath(path)
        with _CACHE_LOCK:
            _LESSON_CACHE[key] = (st.st_mtime, lesson)
            _FILE_SIGNATURES[key] = (st.st_size, st.st_dev, st.st_ino)
            _disk_cache_dirty = True
            _cache_generation += 1
        logger.debug(f"Cached lesson: {path.name}")
    except FileNotFoundError:
        logger.warning(f"Cannot cache lesson, file not found: {path}")


def clear_cache() -> None:
    """Clear the lesson cache.

    Useful for testing or when lessons are known to have changed.
    """
    global _disk_cache_loaded, _disk_cache_dirty, _cache_generation
    with _CACHE_LOCK:
        cache_size = len(_LESSON_CACHE)
        _LESSON_CACHE.clear()
        _FILE_SIGNATURES.clear()
        # Drop the persisted copy too: otherwise the next index build (here or in
        # another process) could restore the entries the caller just cleared.
        _disk_cache_loaded = True
        _disk_cache_dirty = False
        _cache_generation += 1
        path = _disk_cache_path()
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
    with _CACHE_LOCK:
        return {
            "cached_lessons": len(_LESSON_CACHE),
        }


class LessonIndex:
    """Index of available lessons with search capabilities."""

    def __init__(self, lesson_dirs: list[Path] | None = None):
        """Initialize lesson index.

        Args:
            lesson_dirs: Directories to search for lessons.
                         If None, uses default locations.
        """
        self.lesson_dirs = lesson_dirs or self._default_dirs()
        self.lessons: list[Lesson] = []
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
        - ./.claude/skills
        - ./.agents/skills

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

        # Project-local Claude Code and cross-platform skills (.claude/skills/, .agents/skills/)
        # Pure Markdown instructions (same trust model as CLAUDE.md and .cursor/rules);
        # no scripts or commands are executed on load.
        for project_skills_dir in (
            workspace / ".claude" / "skills",
            workspace / ".agents" / "skills",
        ):
            # os.path: an unreadable .claude must not raise and cost the user
            # every other lesson.
            if os.path.isdir(project_skills_dir) and project_skills_dir not in dirs:
                dirs.append(project_skills_dir)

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
        _realpath_dir.cache_clear()
        _realpath.cache_clear()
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

        workspace, discovered, configured = _repository_dirs()
        for lesson_dir in self.lesson_dirs:
            if not lesson_dir.exists():
                logger.debug(f"Lesson directory not found: {lesson_dir}")
                continue

            confine_to: str | None = None
            if lesson_dir in discovered or lesson_dir in configured:
                if _is_within(os.path.realpath(lesson_dir), workspace):
                    confine_to = workspace
                elif lesson_dir in discovered:
                    logger.warning(
                        "Ignoring %s: it links outside the workspace. To use it, "
                        "add the target to [lessons] dirs in your user config.",
                        lesson_dir,
                    )
                    continue

            hits, misses, skipped = self._index_directory(
                lesson_dir,
                seen_paths,
                seen_rel_paths,
                seen_skill_names,
                fallback_lessons,
                confine_to,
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
        confine_to: str | None = None,
    ) -> tuple[int, int, int]:
        """Index all lessons in a directory (with caching and deduplication).

        Args:
            directory: Directory to scan for lessons
            seen_paths: Set of resolved lesson paths already indexed (for deduplication)
            seen_rel_paths: Set of relative paths already indexed (cross-dir dedup)
            seen_skill_names: Set of skill names already indexed (cross-dir dedup)
            fallback_lessons: Ordinary lessons to retain if no valid copy wins
            confine_to: Resolved directory that every file must stay inside

        Returns:
            Tuple of (cache_hits, cache_misses, skipped_duplicates)
        """
        cache_hits = 0
        cache_misses = 0
        skipped_duplicates = 0

        def _escapes(path: Path) -> bool:
            if confine_to is None or _is_within(_realpath(path), confine_to):
                return False
            logger.warning("Ignoring lesson file outside the workspace: %s", path)
            return True

        manifest_lessons: list[Lesson] = []
        manifest_skill_paths: set[Path] = set()
        if not _escapes(directory / "index.json"):
            manifest_lessons, manifest_skill_paths = self._load_manifest_skill_stubs(
                directory
            )

        for lesson in manifest_lessons:
            if _escapes(lesson.path):
                continue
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
            self.lessons.append(lesson)

        for lesson_file in _find_lesson_files(directory):
            if lesson_file in manifest_skill_paths:
                continue

            # Skip special files
            if lesson_file.name.lower() in ("readme.md", "todo.md"):
                continue
            if "template" in lesson_file.name.lower():
                continue

            if _escapes(lesson_file):
                continue

            # Check the slot without reserving it: the slot is reserved only
            # once this copy loads cleanly, so a malformed copy cannot block a
            # valid copy at the same relative path in a later directory.
            if not self._claim_lesson_slot(
                lesson_file,
                directory,
                seen_paths,
                seen_rel_paths,
                reserve=False,
            ):
                skipped_duplicates += 1
                continue

            try:
                lesson, from_cache = self._load_lesson_file(lesson_file)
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
                if lesson_file.name.upper() != "SKILL.MD":
                    fallback_lessons.append((directory, lesson))
                    if lesson.ambiguous_frontmatter:
                        logger.debug("Using default lesson metadata: %s", lesson_file)
                    else:
                        logger.warning("Malformed lesson frontmatter: %s", lesson_file)
                else:
                    logger.warning("Malformed lesson frontmatter: %s", lesson_file)
                continue

            # Skills are identified by their declared name, not by file path:
            # the file is always SKILL.md, so relative-path dedup can never
            # collapse two copies of the same skill (backup/snapshot dirs,
            # versioned skill packs). The name is reserved only after the
            # lesson parses cleanly.
            skill_name: str | None = None
            if lesson_file.name.upper() == "SKILL.MD":
                if lesson.metadata.name:
                    skill_name = lesson.metadata.name.lower()
                else:
                    # No declared name: check whether frontmatter exists but
                    # failed to parse. The re-read is guarded — the file can
                    # change or disappear between parse and this check, and an
                    # unhandled error here would abort the whole index build.
                    try:
                        has_frontmatter = has_frontmatter_fence(
                            lesson_file.read_text(encoding="utf-8")
                        )
                    except (OSError, UnicodeDecodeError):
                        logger.warning(f"Skipping unreadable skill file: {lesson_file}")
                        continue
                    if has_frontmatter:
                        # Frontmatter delimiter present but nothing parsed: the
                        # frontmatter failed to parse. Skip it — and do not
                        # reserve the skill name, so a later valid copy of the
                        # same skill is still indexable.
                        logger.warning(
                            f"Skipping skill with unparseable frontmatter: {lesson_file}"
                        )
                        continue
                    # No frontmatter at all: fall back to the directory name.
                    skill_name = lesson_file.parent.name.lower()

            # Loaded cleanly: now reserve the path slot (first valid copy wins).
            self._claim_lesson_slot(lesson_file, directory, seen_paths, seen_rel_paths)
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

        return cache_hits, cache_misses, skipped_duplicates

    @staticmethod
    def _load_lesson_file(path: Path) -> tuple[Lesson, bool]:
        """Load a lesson file, using the cache when possible."""
        lesson = _get_cached_lesson(path)
        if lesson is not None:
            return lesson, True

        lesson = parse_lesson(path)
        _cache_lesson(path, lesson)
        return lesson, False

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
    stubs = [match for match in matches if match.lesson.is_stub]
    for match in stubs:
        match.lesson = index.materialize_lesson(match.lesson, persist=False)
    if stubs:
        _save_disk_cache()  # once: each save rewrites the whole cache
    return [m for m in matches if m.lesson.metadata.status == "active"]
