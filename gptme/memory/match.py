"""Triggered delivery of keyworded memories through the existing lesson matcher."""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, TypeVar

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ..lessons.parser import Lesson
    from .schema import MemoryEntry
    from .store import MemoryStore


@dataclass(frozen=True)
class MemoryMatch:
    """A living memory and the explicit keywords that triggered it."""

    entry: MemoryEntry
    score: float
    matched_by: list[str]

    def to_dict(self) -> dict[str, object]:
        return {
            **self.entry.to_dict(),
            "body": self.entry.body,
            "score": self.score,
            "matched_by": self.matched_by,
        }


def _keyworded_entries(
    store: MemoryStore, *, include_body: bool = False
) -> dict[Path, MemoryEntry]:
    return {
        entry.path: entry
        for entry in store.entries(
            status="living", include_body=include_body, keywords_only=True
        )
        if entry.keywords and entry.path is not None
    }


def _entries_as_lessons(
    entries: dict[Path, MemoryEntry], *, lazy_body: bool = False
) -> list[Lesson]:
    from ..lessons.parser import Lesson, LessonMetadata
    from .schema import read_entry_body

    lessons: list[Lesson] = []
    for path, entry in entries.items():
        if lazy_body:
            body = ""
            is_stub = True
        else:
            raw_body = entry.body
            if not raw_body:
                try:
                    raw_body = read_entry_body(path)
                except (OSError, UnicodeDecodeError):
                    raw_body = ""
            body = raw_body.strip() or entry.description
            is_stub = False
        lessons.append(
            Lesson(
                path=path,
                metadata=LessonMetadata(keywords=entry.keywords),
                title=entry.index_title,
                description=entry.description,
                category="memory",
                # Description-only rules must still deliver their text.
                body=body,
                is_stub=is_stub,
            )
        )
    return lessons


def memory_lessons(store: MemoryStore, *, lazy_body: bool = False) -> list[Lesson]:
    """Keyworded living entries as lessons, for gptme's lesson auto-inclusion.

    Same conversion :func:`match_memories` uses, so a memory triggers in gptme
    chat exactly when ``memory match`` would report it (keywords only; category
    ``memory``; path is the entry file, which the hook uses for session dedup).

    When ``lazy_body=True``, returned lessons carry ``is_stub=True`` and an
    empty ``body`` so hook callers only read files for winning matches.
    """
    return _entries_as_lessons(
        _keyworded_entries(store, include_body=False), lazy_body=lazy_body
    )


#: ``scope`` and ``type`` of a match that came from a lesson dir, not a memory root.
LESSON_SCOPE = "lesson"


def lesson_candidates(
    lesson_dirs: Iterable[Path] = (),
    *,
    include_default: bool = False,
    lazy_body: bool = False,
) -> list[Lesson]:
    """Active lessons from lesson dirs, reduced to their explicit triggers.

    ``include_default`` adds the directories gptme's own lesson index uses
    (user and workspace ``lessons/``, ``[lessons] dirs`` from config,
    ``GPTME_LESSONS_EXTRA_DIRS``); ``lesson_dirs`` adds explicit ones.

    Only ``keywords`` and ``patterns`` survive, so a lesson triggers from
    ``memory match`` under the rule memories follow: explicit phrases only.
    Skill names, tools, and Cursor rules never trigger here (a Cursor rule's
    keywords are generated from its globs and ``alwaysApply``, not written by
    its author), and entries without keywords or patterns (plain skills) are
    not candidates. Skills listed in an ``index.json`` manifest are read in
    full, so their ``SKILL.md`` patterns and keywords count as well as the
    manifest's keywords.

    With ``include_default`` and no project config loaded yet (``gptme-util``
    does not load one), the current directory's ``gptme.toml`` is read for the
    duration of directory discovery so its ``[lessons] dirs`` are searched, then
    dropped again: a read-only matcher leaves the process config as it found it.

    Discovery failures (an unreadable ``gptme.toml``, a broken lesson dir) warn on
    stderr and yield no lesson candidates, so memories are still delivered.
    """
    try:
        dirs = _lesson_search_dirs(lesson_dirs, include_default)
        if not dirs:
            return []
        return _reduce_to_triggers(dirs, lazy_body=lazy_body)
    except Exception as e:
        # Host logging handlers may write to stdout, corrupting JSON hook output.
        print(f"Skipping lesson matching, discovery failed: {e}", file=sys.stderr)
        return []


def _load_toml(path: Path) -> dict | None:
    """Read a TOML file without importing gptme.config."""
    if not path.is_file():
        return None
    if sys.version_info >= (3, 11):
        import tomllib
    else:
        import tomli as tomllib
    with open(path, "rb") as f:
        data = tomllib.load(f)
    return data if isinstance(data, dict) else None


def _resolve_in_workspace_light(path: Path, workspace: Path) -> Path:
    expanded = path.expanduser()
    return expanded if expanded.is_absolute() else workspace / expanded


def _default_lesson_dirs_light() -> list[Path]:
    """Resolve default lesson/skill directories without importing gptme.config.

    Mirrors ``LessonIndex._default_dirs()`` using stdlib ``tomllib`` so
    ``gptme-util memory match --lessons`` avoids importing ~200 modules.
    """
    from ..dirs import get_config_dir

    workspace = Path.cwd()
    home = Path.home()
    config_dir = get_config_dir()
    dirs: list[Path] = []

    candidates = [
        config_dir / "lessons",
        home / ".config" / "gptme" / "lessons",
        home / ".agents" / "lessons",
        config_dir / "skills",
        home / ".config" / "gptme" / "skills",
        home / ".claude" / "skills",
        home / ".agents" / "skills",
        workspace / "lessons",
        workspace / ".gptme" / "lessons",
        workspace / "skills",
        workspace / ".gptme" / "skills",
        workspace / ".cursor",
    ]
    for candidate in candidates:
        if candidate.exists() and candidate not in dirs:
            dirs.append(candidate)

    extra_dirs_env = os.environ.get("GPTME_LESSONS_EXTRA_DIRS", "")
    if extra_dirs_env:
        for dir_str in extra_dirs_env.split(":"):
            dir_str = dir_str.strip()
            if dir_str:
                extra_dir = _resolve_in_workspace_light(Path(dir_str), workspace)
                if extra_dir.exists():
                    dirs.append(extra_dir)

    # User config [lessons] dirs (runtime -> config -> local, later replaces earlier).
    # Mirrors gptme/config/user.py: $XDG_CONFIG_HOME/gptme defaulting to ~/.config/gptme
    # (on macOS get_config_dir() points at ~/Library/Application Support/gptme while
    # user config.toml lives under ~/.config/gptme).
    xdg_config = os.environ.get("XDG_CONFIG_HOME", "").strip()
    user_config_dir = (
        Path(xdg_config) / "gptme"
        if xdg_config and os.path.isabs(xdg_config)
        else home / ".config" / "gptme"
    )
    user_lesson_dirs: list[str] = []
    user_plugin_paths: list[str] = []
    user_plugin_enabled: list[str] | None = None
    for name in ("config.runtime.toml", "config.toml", "config.local.toml"):
        try:
            cfg = _load_toml(user_config_dir / name)
        except Exception:
            continue
        if cfg is None:
            continue
        lessons_cfg = cfg.get("lessons")
        if isinstance(lessons_cfg, dict) and isinstance(lessons_cfg.get("dirs"), list):
            user_lesson_dirs = [d for d in lessons_cfg["dirs"] if isinstance(d, str)]
        plugins_cfg = cfg.get("plugins")
        if isinstance(plugins_cfg, dict):
            if isinstance(plugins_cfg.get("paths"), list):
                user_plugin_paths = [
                    p for p in plugins_cfg["paths"] if isinstance(p, str)
                ]
            if isinstance(plugins_cfg.get("enabled"), list):
                user_plugin_enabled = [
                    e for e in plugins_cfg["enabled"] if isinstance(e, str)
                ]
    for dir_str in user_lesson_dirs:
        lesson_dir = _resolve_in_workspace_light(Path(dir_str), workspace)
        if lesson_dir.exists():
            dirs.append(lesson_dir)

    # Workspace gptme.toml [lessons] dirs (and [plugins] paths if configured)
    proj_plugin_paths: list[str] = []
    proj_plugin_enabled: list[str] | None = None
    project_cfg = _load_toml(workspace / "gptme.toml")
    if project_cfg is not None:
        proj_lessons = project_cfg.get("lessons")
        if isinstance(proj_lessons, dict) and isinstance(
            proj_lessons.get("dirs"), list
        ):
            for dir_str in proj_lessons["dirs"]:
                if isinstance(dir_str, str):
                    lesson_dir = _resolve_in_workspace_light(Path(dir_str), workspace)
                    if lesson_dir.exists():
                        dirs.append(lesson_dir)

        proj_plugins = project_cfg.get("plugins")
        if isinstance(proj_plugins, dict):
            if isinstance(proj_plugins.get("paths"), list):
                proj_plugin_paths = [
                    p for p in proj_plugins["paths"] if isinstance(p, str)
                ]
            if isinstance(proj_plugins.get("enabled"), list):
                proj_plugin_enabled = [
                    e for e in proj_plugins["enabled"] if isinstance(e, str)
                ]

    # Merge user + project [plugins] matching Config.get_plugin_config()
    if user_plugin_paths or proj_plugin_paths:
        from ..plugins import _enabled_matcher, discover_plugins

        plugin_paths: list[Path] = []
        seen_plugin_paths: set[Path] = set()
        for raw_p in (
            *(Path(p).expanduser() for p in user_plugin_paths),
            *(
                _resolve_in_workspace_light(Path(p), workspace)
                for p in proj_plugin_paths
            ),
        ):
            try:
                resolved_p = raw_p.resolve()
            except (OSError, RuntimeError, ValueError):
                resolved_p = raw_p
            if resolved_p not in seen_plugin_paths:
                seen_plugin_paths.add(resolved_p)
                plugin_paths.append(raw_p)

        if user_plugin_enabled is None and proj_plugin_enabled is None:
            enabled_plugins: list[str] | None = None
        else:
            enabled_plugins = list(
                dict.fromkeys(
                    [*(user_plugin_enabled or []), *(proj_plugin_enabled or [])]
                )
            )
        is_enabled = _enabled_matcher(enabled_plugins)
        for plugin in discover_plugins(plugin_paths):
            if not is_enabled(plugin.name):
                continue
            plugin_lessons_dir = plugin.path / "lessons"
            if plugin_lessons_dir.is_dir():
                dirs.append(plugin_lessons_dir)
            else:
                project_root = plugin.path.parent.parent
                if (project_root / "pyproject.toml").exists():
                    project_lessons_dir = project_root / "lessons"
                    if project_lessons_dir.is_dir():
                        dirs.append(project_lessons_dir)

    return dirs


def _lesson_search_dirs(
    lesson_dirs: Iterable[Path], include_default: bool
) -> list[Path]:
    """Existing lesson dirs, resolved so differently spelled aliases collapse."""
    dirs: list[Path] = []
    if include_default:
        # Inside an active session (where gptme.config is already loaded), use
        # LessonIndex._default_dirs() so session-scoped ContextVar workspaces
        # and configured plugins are honored. In cold CLI runs (where
        # gptme.config is not loaded), use the lightweight tomllib resolver to
        # avoid importing ~200 modules.
        if "gptme.config" in sys.modules:
            from ..config import get_config, get_project_config
            from ..lessons.index import LessonIndex
            from ..util.workspace import current_workspace

            config = get_config()
            loaded_here = config.project is None
            if loaded_here:
                config.project = get_project_config(current_workspace(), quiet=True)
            try:
                dirs.extend(LessonIndex._default_dirs())
            finally:
                if loaded_here:
                    config.project = None
        else:
            dirs.extend(_default_lesson_dirs_light())
    dirs.extend(Path(d).expanduser() for d in lesson_dirs)
    return [d for d in dict.fromkeys(d.resolve() for d in dirs) if d.is_dir()]


def _reduce_to_triggers(dirs: list[Path], *, lazy_body: bool = False) -> list[Lesson]:
    from ..lessons.index import LessonIndex, _save_disk_cache
    from ..lessons.parser import LessonMetadata

    index = LessonIndex(lesson_dirs=dirs, metadata_only=lazy_body)
    candidates: list[Lesson] = []
    materialized_any = False
    for lesson in index.lessons:
        manifest_keywords: list[str] = []
        if lesson.is_stub and (
            not lazy_body or lesson.path in index._manifest_stub_paths
        ):
            # Manifest skill stubs from index.json need SKILL.md parsed to
            # check archived status and SKILL.md-defined patterns/keywords.
            # Metadata-cache stubs (when lazy_body=True) already hold full
            # parsed frontmatter from SKILL.md/lesson.md.
            manifest_keywords = list(lesson.metadata.keywords)
            lesson = index.materialize_lesson(lesson, persist=False)
            materialized_any = True
        meta = lesson.metadata
        # Re-check status: a stub's manifest entry defaults to active, so the
        # index admits it before SKILL.md (which may be archived) is read.
        if meta.status != "active":
            continue
        if lesson.path.suffix == ".mdc" or meta.globs or meta.always_apply:
            continue
        keywords = list(dict.fromkeys(manifest_keywords + list(meta.keywords)))
        if not (keywords or meta.patterns):
            continue
        candidates.append(
            replace(
                lesson,
                metadata=LessonMetadata(
                    id=meta.id, keywords=keywords, patterns=meta.patterns
                ),
            )
        )
    if materialized_any and not lazy_body:
        _save_disk_cache()
    return candidates


def _lesson_file_name(path: Path) -> str:
    """A skill is named by its directory, any other lesson by its file stem."""
    return path.parent.name if path.name == "SKILL.md" else path.stem


def _lesson_as_entry(lesson: Lesson) -> MemoryEntry:
    """A matched lesson in the shape hits are rendered, deduped and serialized."""
    from .schema import MemoryEntry

    return MemoryEntry(
        name=lesson.metadata.id or _lesson_file_name(lesson.path),
        title=lesson.title or None,
        description=lesson.description or "",
        type=LESSON_SCOPE,
        body=lesson.body,
        keywords=list(lesson.metadata.keywords),
        path=lesson.path,
        scope=LESSON_SCOPE,
    )


def match_memories(
    store: MemoryStore,
    text: str,
    *,
    limit: int | None = 5,
    lessons: list[Lesson] | None = None,
) -> list[MemoryMatch]:
    """Match living entries by explicit keywords, using lesson wildcard semantics.

    Layering happens before lifecycle filtering, so a historical project entry
    still shadows a same-named user entry. Index selection is independent:
    unselected living memories remain eligible for triggered delivery.

    Memory names are identifiers, not skill names: only ``keywords`` participate
    in matching. No description/body similarity or tool-name bonus is added.
    ``limit=None`` returns every match (session dedup filters before capping).

    ``lessons`` (see :func:`lesson_candidates`) are matched in the same pass
    and ranked with the memories by score; ties keep memories first. A lesson
    hit is reported as an entry with scope and type ``lesson``. A file that is
    both a memory entry and a lesson is reported once, as the memory.
    """
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    if not text.strip():
        return []

    entries = _keyworded_entries(store, include_body=False)
    if not entries and not lessons:
        return []

    # Keep the lesson subsystem lazy for memory readers/writers that don't match.
    from ..lessons.matcher import LessonMatcher, MatchContext
    from ..lessons.parser import parse_lesson
    from .schema import read_entry_body

    candidates = _entries_as_lessons(entries, lazy_body=True) + list(lessons or [])
    matched_results = LessonMatcher().match(candidates, MatchContext(message=text))[
        :limit
    ]
    hits: list[MemoryMatch] = []
    for result in matched_results:
        mem_entry = entries.get(result.lesson.path)
        if mem_entry is not None:
            if not mem_entry.body and mem_entry.path is not None:
                try:
                    body = read_entry_body(mem_entry.path)
                except (OSError, UnicodeDecodeError):
                    body = ""
                mem_entry = replace(mem_entry, body=body)
            hits.append(MemoryMatch(mem_entry, result.score, result.matched_by))
        else:
            lesson = result.lesson
            if lesson.is_stub:
                try:
                    lesson = parse_lesson(lesson.path)
                except Exception:
                    pass
            hits.append(
                MemoryMatch(_lesson_as_entry(lesson), result.score, result.matched_by)
            )
    return hits


#: Session dedup state older than this is pruned on the next dedup call.
SEEN_TTL_SECONDS = 7 * 24 * 3600


def _seen_file(session_id: str, state_dir: Path | None) -> Path:
    import hashlib

    if state_dir is None:
        from ..dirs import get_state_dir

        state_dir = get_state_dir()
    # Hash the harness-supplied id so it can never act as a path component.
    digest = hashlib.sha256(session_id.encode()).hexdigest()[:32]
    return state_dir / "memory-match" / f"{digest}.json"


class _HasEntry(Protocol):
    @property
    def entry(self) -> MemoryEntry: ...


_Hit = TypeVar("_Hit", bound=_HasEntry)


def filter_unseen(
    matches: list[_Hit],
    session_id: str,
    *,
    limit: int | None = None,
    state_dir: Path | None = None,
) -> list[_Hit]:
    """Drop matches already delivered in this session, and record the rest.

    Accepts keyword matches and recall hits alike; both commands share one
    per-session store, so an entry delivered by either is not repeated.
    Hooks such as Claude Code's ``PreToolUse`` fire on every tool call, so a
    keyword that keeps matching would re-inject the same entry each time. This
    keeps a per-session set of delivered entry paths in the gptme state dir
    (keyed by a hash of ``session_id``) and returns only new matches, capped at
    ``limit``. Only returned matches are recorded, so entries cut by the cap
    stay eligible for a later call.

    Best effort by design: concurrent hook processes may both deliver an entry
    once (last writer wins), an unreadable or misshapen state file counts as
    empty, and a state write failure (unwritable dir, full disk) only loses
    dedup: the matches are still returned.
    Every call refreshes the session's state file, so pruning (state idle for
    :data:`SEEN_TTL_SECONDS`) tracks session activity, not the last new
    delivery.
    """
    if not session_id:
        return matches[:limit]
    path = _seen_file(session_id, state_dir)
    seen = _load_seen(path)
    fresh = [m for m in matches if str(m.entry.path) not in seen][:limit]
    if not fresh:
        _touch_seen(path)
        return []
    seen.update(str(m.entry.path) for m in fresh)
    _save_seen(path, seen)
    return fresh


def _load_seen(path: Path) -> set[str]:
    """Read delivered paths; anything unreadable or misshapen counts as empty."""
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return set()
    seen = data.get("seen") if isinstance(data, dict) else None
    if not isinstance(seen, list) or not all(isinstance(s, str) for s in seen):
        return set()
    return set(seen)


def _touch_seen(path: Path) -> None:
    """Mark an existing session state as active (keeps it from being pruned)."""
    try:
        os.utime(path)
    except OSError:
        pass  # no state yet, or not writable: best effort, like _save_seen


def _get_tempfile() -> Any:
    mod = globals().get("tempfile")
    if mod is None:
        import tempfile as mod

        globals()["tempfile"] = mod
    return mod


def __getattr__(name: str):
    if name == "tempfile":
        return _get_tempfile()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _save_seen(path: Path, seen: set[str]) -> None:
    """Persist delivered paths and prune stale state, best effort.

    Any filesystem failure (unwritable state dir, full disk) only loses dedup;
    the caller still delivers the matches.
    """
    tf = _get_tempfile()

    tmp: str | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tf.mkstemp(dir=path.parent, prefix=".seen-", suffix=".tmp")
        tmp = str(tmp_name)
        with os.fdopen(fd, "w") as f:
            json.dump({"seen": sorted(seen)}, f)
        os.replace(tmp, path)
        tmp = None
    except OSError:
        if tmp is not None:
            try:
                Path(tmp).unlink(missing_ok=True)
            except OSError:
                pass
        return
    cutoff = time.time() - SEEN_TTL_SECONDS
    try:
        olds = list(path.parent.glob("*.json"))
    except OSError:
        return
    for old in olds:
        try:
            if old.stat().st_mtime < cutoff:
                old.unlink()
        except OSError:
            pass


def render_matches(matches: list[MemoryMatch], *, body_chars: int = 1200) -> str:
    """Render bounded memory bodies with source paths for harness injection."""
    if body_chars <= 0:
        raise ValueError("body_chars must be positive")
    if not matches:
        return ""
    lines = ["<memory_triggered_entries>", "## Triggered Memories"]
    for hit in matches:
        entry = hit.entry
        lines.append(f"### {entry.index_title}")
        lines.append(f"Source: {entry.path} (scope: {entry.scope})")
        body = entry.body.strip() or entry.description
        if len(body) > body_chars:
            # Python 3 str is indexed by Unicode code point, so this cannot
            # split a UTF-8 sequence. json.dumps of the result stays valid.
            body = (
                body[: body_chars - 3].rstrip() + "..."
                if body_chars > 3
                else body[:body_chars]
            )
        lines.append(body)
    lines.append("</memory_triggered_entries>")
    return "\n\n".join(lines)
