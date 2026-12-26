"""Static built-in tool manifest for lazy discovery and fast CLI startup.

``gptme/tools/`` contains ~38 built-in tool modules alongside ~34 internal
helper modules and subpackage implementation modules that export no
``ToolSpec``. Maintaining this lightweight manifest (verified against full
discovery in ``tests/test_tool_discovery_import_cost.py``) lets:

- ``_collect_tool_modules`` skip internal helpers and leaf tool subpackages.
- ``get_toolchain`` import only default-enabled or explicitly allowlisted
  built-in tool modules on cold start instead of every tool in ``gptme/tools/``.
- ``gptme --help`` list available tools without eagerly importing heavy tools
  like ``computer``, ``subagent``, ``autocompact``, ``shell``, or ``memory``.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BuiltinToolEntry:
    """Static metadata for a built-in tool exported under ``gptme.tools``."""

    module: str
    disabled_by_default: bool = False
    always_available: bool = True
    requires_tools: tuple[str, ...] = ()


# Top-level modules under gptme/tools/ that never define a ToolSpec.
NON_TOOL_MODULES: frozenset[str] = frozenset(
    {
        "base",
        "chats_index",
        "computer_semantic",
        "computer_transport",
        "mcp_adapter",
        "native_names",
        "pruner",
        "python_kernel",
        "shell_background",
        "shell_flags",
        "shell_heredoc",
        "shell_memory",
        "shell_process",
        "shell_selfkill",
        "shell_syntax",
        "shell_validation",
    }
)

# Built-in tool packages whose __init__.py already exports their ToolSpec and
# whose submodules are internal implementation details.
LEAF_TOOL_PACKAGES: frozenset[str] = frozenset(
    {
        "gptme.tools.autocompact",
        "gptme.tools.subagent",
    }
)

# All built-in tools exported by gptme.tools.* (kept in sync by tests).
BUILTIN_TOOLS: dict[str, BuiltinToolEntry] = {
    "append": BuiltinToolEntry("gptme.tools.save"),
    "autocommit": BuiltinToolEntry("gptme.tools.autocommit"),
    "autocompact": BuiltinToolEntry("gptme.tools.autocompact"),
    "browser": BuiltinToolEntry("gptme.tools.browser", always_available=False),
    "chats": BuiltinToolEntry("gptme.tools.chats"),
    "choice": BuiltinToolEntry("gptme.tools.choice", disabled_by_default=True),
    "clarify": BuiltinToolEntry("gptme.tools.clarify", disabled_by_default=True),
    "complete": BuiltinToolEntry("gptme.tools.complete", disabled_by_default=True),
    "computer": BuiltinToolEntry("gptme.tools.computer", disabled_by_default=True),
    "convert": BuiltinToolEntry("gptme.tools.convert"),
    "elicit": BuiltinToolEntry("gptme.tools.elicit", disabled_by_default=True),
    "feedback": BuiltinToolEntry("gptme.tools.feedback"),
    "form": BuiltinToolEntry("gptme.tools.form", disabled_by_default=True),
    "gh": BuiltinToolEntry("gptme.tools.gh"),
    "hashline_edit": BuiltinToolEntry(
        "gptme.tools.hashline_edit",
        disabled_by_default=True,
        requires_tools=("read",),
    ),
    "ipython": BuiltinToolEntry("gptme.tools.python"),
    "jobs": BuiltinToolEntry("gptme.tools.jobs"),
    "lessons": BuiltinToolEntry("gptme.tools.lessons"),
    "mcp": BuiltinToolEntry("gptme.tools.mcp"),
    "memory": BuiltinToolEntry("gptme.tools.memory"),
    "morph": BuiltinToolEntry("gptme.tools.morph", always_available=False),
    "patch": BuiltinToolEntry("gptme.tools.patch"),
    "patch_many": BuiltinToolEntry("gptme.tools.patch_many"),
    "precommit": BuiltinToolEntry("gptme.tools.precommit", always_available=False),
    "progress": BuiltinToolEntry("gptme.tools.progress", disabled_by_default=True),
    "rag": BuiltinToolEntry("gptme.tools.rag", always_available=False),
    "read": BuiltinToolEntry("gptme.tools.read", disabled_by_default=True),
    "recall": BuiltinToolEntry("gptme.tools.recall"),
    "request_tool_change": BuiltinToolEntry(
        "gptme.tools.request_tool_change", disabled_by_default=True
    ),
    "restart": BuiltinToolEntry("gptme.tools.restart", disabled_by_default=True),
    "save": BuiltinToolEntry("gptme.tools.save"),
    "screenshot": BuiltinToolEntry("gptme.tools.screenshot", always_available=False),
    "shell": BuiltinToolEntry("gptme.tools.shell"),
    "subagent": BuiltinToolEntry("gptme.tools.subagent", disabled_by_default=True),
    "tmux": BuiltinToolEntry("gptme.tools.tmux", always_available=False),
    "todo": BuiltinToolEntry("gptme.tools.todo"),
    "vent": BuiltinToolEntry("gptme.tools.vent"),
    "vision": BuiltinToolEntry("gptme.tools.vision"),
    "watch": BuiltinToolEntry("gptme.tools.watch", disabled_by_default=True),
    "yield": BuiltinToolEntry("gptme.tools.yield_checkpoint", disabled_by_default=True),
}
