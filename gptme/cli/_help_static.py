"""Static command help text for ``gptme --help`` without importing ``gptme.llm``.

``gptme/commands/__init__.py`` eagerly imports ``gptme.llm`` and every built-in
command module to populate the interactive registry. ``gptme --help`` only needs
the static command names and one-line descriptions; keeping a lightweight copy
here (verified against ``_gen_help(incl_langtags=False)`` in tests) avoids
importing the LLM and tool stacks just to render CLI help.
"""

from __future__ import annotations

_CURATED_COMMANDS: tuple[tuple[str, str], ...] = (
    ("undo", "Undo the last action"),
    ("backtrack", "Rewind conversation to a checkpoint or message index"),
    ("log", "Show the conversation log"),
    ("checkpoint", "Manage workspace checkpoints"),
    ("edit", "Edit the conversation in your editor"),
    ("rename", "Rename the conversation"),
    ("fork", "Create a copy of the conversation"),
    ("delete", "Delete a conversation by ID (alias: /rm)"),
    ("summarize", "Summarize the conversation"),
    ("replay", "Replay tool operations"),
    ("export", "Export conversation as HTML"),
    ("model", "Show or switch the current model"),
    ("models", "List available models"),
    ("tokens", "Show token usage and costs (alias: /cost)"),
    ("context", "Show context token breakdown"),
    ("tools", "Show available tools"),
    ("commit", "Ask assistant to git commit"),
    ("compact", "Compact the conversation"),
    ("impersonate", "Impersonate the assistant"),
    ("plugin", "Manage plugins"),
    ("clear", "Clear the terminal screen"),
    ("setup", "Setup gptme with completions and configuration"),
    ("doctor", "Run system diagnostics"),
    ("restart", "Restart gptme, or switch interface: /restart [cli|tui|web]"),
    ("help", "Show this help message"),
    ("exit", "Exit the program"),
)

_EXTRA_BUILTIN_COMMANDS: tuple[tuple[str, str], ...] = (
    ("account", "Show account status and run provider onboarding."),
    ("lesson", "Lesson system commands. Use /lesson without args for help."),
    ("rag", "Search the RAG index and inject the top results into the conversation."),
    ("skills", "Skills system commands. Use /skills without args for help."),
    ("snapshot", "List, diff, restore, or prune workspace auto-snapshots."),
)


def format_cli_help_commands() -> str:
    """Render the ``Available commands`` and ``Keyboard shortcuts`` help block."""
    entries = [*_CURATED_COMMANDS, *_EXTRA_BUILTIN_COMMANDS]
    max_cmdlen = max(len(cmd) for cmd, _ in entries)
    lines = ["Available commands:"]
    for cmd, desc in entries:
        lines.append(f"  /{cmd.ljust(max_cmdlen)}  {desc}")
    lines.extend(
        [
            "\b",
            "Keyboard shortcuts:",
            "  Ctrl+X Ctrl+E  Edit prompt in your editor",
            "  Ctrl+J         Insert a new line without executing the prompt",
        ]
    )
    return "\n".join(lines)


# Kept in sync with gptme.llm.models.recommended.RECOMMENDED_MODELS by tests.
_RECOMMENDED_MODEL_EXAMPLES = "openai/gpt-5.6-sol, anthropic/claude-sonnet-5-5"


def format_cli_help_model_examples() -> str:
    """Return the model examples string for ``gptme --help`` without importing llm."""
    return _RECOMMENDED_MODEL_EXAMPLES


def _has_openrouter_key_light() -> bool:
    """Check OPENROUTER_API_KEY in process env or user config TOML without importing llm."""
    import os
    import sys
    from pathlib import Path

    if os.environ.get("OPENROUTER_API_KEY"):
        return True
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    config_dir = (
        Path(xdg) / "gptme"
        if xdg and os.path.isabs(xdg)
        else Path.home() / ".config" / "gptme"
    )
    if sys.version_info >= (3, 11):
        import tomllib
    else:
        import tomli as tomllib
    for name in ("config.local.toml", "config.toml", "config.runtime.toml"):
        path = config_dir / name
        if not path.is_file():
            continue
        try:
            with open(path, "rb") as f:
                cfg = tomllib.load(f)
            env_tbl = cfg.get("env")
            if isinstance(env_tbl, dict) and env_tbl.get("OPENROUTER_API_KEY"):
                return True
        except Exception:
            continue
    return False


def _check_dynamic_builtin_available(name: str) -> bool | None:
    """Fast availability probe for the 6 dynamic built-in tools.

    Returns ``True``/``False`` when determinable without importing the tool
    module, or ``None`` to fall back to importing that single module.
    """
    import importlib.util
    import os
    import shutil
    import sys

    if name == "tmux":
        sandbox = os.environ.get("GPTME_SANDBOX", "").strip().lower()
        return shutil.which("tmux") is not None and sandbox not in (
            "1",
            "true",
            "yes",
            "wasmtime",
        )
    if name == "morph":
        return _has_openrouter_key_light()
    if name == "rag":
        return shutil.which("gptme-rag") is not None
    if name == "screenshot":
        if sys.platform == "darwin":
            return shutil.which("screencapture") is not None
        if os.name == "posix":
            has_display = bool(
                os.environ.get("WAYLAND_DISPLAY") or os.environ.get("DISPLAY")
            )
            if not has_display:
                return False
            return any(
                shutil.which(cmd) is not None
                for cmd in ("gnome-screenshot", "scrot", "grim", "spectacle")
            )
        return False
    if name == "browser":
        return (
            importlib.util.find_spec("playwright") is not None
            or shutil.which("lynx") is not None
            or importlib.util.find_spec("perplexity") is not None
        )
    if name == "precommit":
        return (
            shutil.which("prek") is not None or shutil.which("pre-commit") is not None
        )
    return None


def get_cli_help_available_tools() -> list[str]:
    """Return sorted available tool names for ``gptme --help`` without full discovery.

    Avoids eagerly importing ~70 tool modules, ``gptme.llm``, and ``gptme.config``
    when default built-in tools and no custom ``TOOL_MODULES`` are in play.
    Falls back to ``get_available_tools(include_mcp=False)`` if ``TOOL_MODULES``
    is customized.
    """
    import os

    env_tool_modules = os.environ.get("TOOL_MODULES")
    if env_tool_modules and env_tool_modules.strip() != "gptme.tools":
        from ..tools import get_available_tools

        return sorted(
            t.name for t in get_available_tools(include_mcp=False) if t.is_available
        )

    from .._tool_manifest import BUILTIN_TOOLS

    names: list[str] = []
    for tool_name, entry in BUILTIN_TOOLS.items():
        if entry.always_available:
            names.append(tool_name)
            continue
        probe = _check_dynamic_builtin_available(tool_name)
        if probe is not None:
            if probe:
                names.append(tool_name)
            continue
        import importlib

        from ..tools.base import _iter_tool_specs

        try:
            mod = importlib.import_module(entry.module)
            names.extend(
                tool_name
                for spec in _iter_tool_specs(mod)
                if spec.name == tool_name and spec.is_available
            )
        except Exception:
            pass

    return sorted(names)
