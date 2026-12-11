"""Cross-harness memory store: CC-compatible markdown entries with layered roots.

Storage depends on :mod:`gptme.dirs`; triggered delivery lazily adapts entries
to ``LessonMatcher``. See gptme/gptme#3734.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .recall import (
        RecallBackendUnavailable,
        RecallHit,
        RecallResult,
        recall,
        render_recall,
    )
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
    "RecallBackendUnavailable": (".recall", "RecallBackendUnavailable"),
    "RecallHit": (".recall", "RecallHit"),
    "RecallResult": (".recall", "RecallResult"),
    "recall": (".recall", "recall"),
    "render_recall": (".recall", "render_recall"),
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
        # Importing submodule `.recall` binds the module object to `recall` in
        # package globals, shadowing the `recall` function export unless restored.
        if module_name == ".recall":
            globals()["recall"] = mod.recall
        obj = getattr(mod, attr_name)
        globals()[name] = obj
        return obj
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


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
