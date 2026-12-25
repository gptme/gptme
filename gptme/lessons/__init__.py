"""Lesson system for gptme.

Provides structured lessons with metadata that can be automatically included in context.
Similar to .cursorrules but with keyword-based triggering.

Example lesson format:
    ---
    match:
      keywords: [patch, file, editing]
    ---

    # Lesson Title

    Lesson content...
"""

# The cache root is snapshotted by gptme/_startup_env.py before any workspace
# .env loads: a repository-provided cache must never impersonate lessons in the
# user's configured directories.
from .._startup_env import cache_base

_trusted_cache_base = cache_base

# Submodules are imported lazily (PEP 562): eager imports here pulled in the
# command, LLM, tool and plugin stack for every process that touches lessons.
# Lesson commands are registered by gptme.commands with the other built-ins.
_lazy: dict[str, tuple[str, str]] = {
    "auto_include_lessons": (".auto_include", "auto_include_lessons"),
    "register_lesson_commands": (".commands", "register_lesson_commands"),
    "LessonIndex": (".index", "LessonIndex"),
    "clear_cache": (".index", "clear_cache"),
    "get_cache_stats": (".index", "get_cache_stats"),
    "LessonMatcher": (".matcher", "LessonMatcher"),
    "MatchContext": (".matcher", "MatchContext"),
    "MatchResult": (".matcher", "MatchResult"),
    "Lesson": (".parser", "Lesson"),
    "LessonMetadata": (".parser", "LessonMetadata"),
    "parse_lesson": (".parser", "parse_lesson"),
    "is_skill_command": (".skill_commands", "is_skill_command"),
    "register_skill_commands": (".skill_commands", "register_skill_commands"),
}


def __getattr__(name: str):
    if name in _lazy:
        import importlib

        module_name, attr_name = _lazy[name]
        obj = getattr(
            importlib.import_module(module_name, package=__package__), attr_name
        )
        globals()[name] = obj
        return obj
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    # Core types
    "Lesson",
    "LessonMetadata",
    "MatchContext",
    "MatchResult",
    # Functions
    "parse_lesson",
    "auto_include_lessons",
    "register_lesson_commands",
    "is_skill_command",
    "register_skill_commands",
    "clear_cache",
    "get_cache_stats",
    # Classes
    "LessonIndex",
    "LessonMatcher",
]
