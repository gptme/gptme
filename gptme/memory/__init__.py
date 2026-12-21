"""Cross-harness memory store: CC-compatible markdown entries with layered roots.

Storage depends on :mod:`gptme.dirs`; triggered delivery lazily adapts entries
to ``LessonMatcher``. See gptme/gptme#3734.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

# Imported eagerly (stdlib-only module): once the ``.recall`` submodule is
# loaded the import system binds it to the package attribute ``recall``, so a
# lazy export of the ``recall`` function would resolve to the module whenever
# anything imported ``gptme.memory.recall`` first.
from .recall import (
    RecallBackendUnavailable,
    RecallHit,
    RecallResult,
    recall,
    render_recall,
)

if TYPE_CHECKING:
    from .roots import MemoryRoot, resolve_roots
    from .schema import (
        MemoryEntry,
        MemoryFrontmatterError,
        MemoryParseError,
        parse_entry,
        slugify,
    )
    from .store import AuditIssue, MemoryStore, update_index_line

_LAZY: dict[str, tuple[str, str]] = {
    "MemoryRoot": (".roots", "MemoryRoot"),
    "resolve_roots": (".roots", "resolve_roots"),
    "MemoryEntry": (".schema", "MemoryEntry"),
    "MemoryFrontmatterError": (".schema", "MemoryFrontmatterError"),
    "MemoryParseError": (".schema", "MemoryParseError"),
    "parse_entry": (".schema", "parse_entry"),
    "slugify": (".schema", "slugify"),
    "AuditIssue": (".store", "AuditIssue"),
    "MemoryStore": (".store", "MemoryStore"),
    "update_index_line": (".store", "update_index_line"),
}


def __getattr__(name: str):
    if name in _LAZY:
        import importlib

        module_name, attr_name = _LAZY[name]
        mod = importlib.import_module(module_name, package=__package__)
        obj = getattr(mod, attr_name)
        globals()[name] = obj
        return obj
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    # List lazy exports too, so dir()-based tools (autodoc, completion) see them.
    return sorted({*globals(), *_LAZY})


__all__ = [
    "AuditIssue",
    "MemoryEntry",
    "MemoryFrontmatterError",
    "MemoryParseError",
    "MemoryRoot",
    "MemoryStore",
    "RecallBackendUnavailable",
    "RecallHit",
    "RecallResult",
    "parse_entry",
    "recall",
    "render_recall",
    "resolve_roots",
    "slugify",
    "update_index_line",
]
