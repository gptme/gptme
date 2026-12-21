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
    ("btw", "Ask a side question without saving it: /btw <question>"),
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


def _read_lightweight_tool_config() -> tuple[str | None, list[str], list[str] | None]:
    """Read ``[env].TOOL_MODULES`` and ``[plugins]`` from user/project TOML via stdlib ``tomllib``.

    Avoids importing ``gptme.config`` (and its heavy dependency graph) during
    ``gptme --help`` while still honoring config-file ``TOOL_MODULES`` and
    configured plugin paths.
    """
    import os
    from pathlib import Path

    import tomllib

    tool_modules = os.environ.get("TOOL_MODULES")
    plugin_paths: list[str] = []
    enabled_plugins: list[str] | None = None

    xdg_cfg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    if xdg_cfg and os.path.isabs(xdg_cfg):
        user_cfg_path = Path(xdg_cfg) / "gptme" / "config.toml"
    else:
        user_cfg_path = Path.home() / ".config" / "gptme" / "config.toml"

    cfg_files: list[Path] = []
    if user_cfg_path.is_file():
        cfg_files.append(user_cfg_path)

    # Walk up from CWD for a project gptme.toml (matching Config.project).
    cur = Path.cwd()
    while True:
        proj = cur / "gptme.toml"
        if proj.is_file():
            cfg_files.append(proj)
            break
        if (cur / ".git").exists() or cur == cur.parent:
            break
        cur = cur.parent

    for path in cfg_files:
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        env_sec = data.get("env")
        if isinstance(env_sec, dict) and tool_modules is None:
            tm = env_sec.get("TOOL_MODULES")
            if isinstance(tm, str) and tm.strip():
                tool_modules = tm.strip()
        plugins_sec = data.get("plugins")
        if isinstance(plugins_sec, dict):
            raw_paths = plugins_sec.get("paths")
            if isinstance(raw_paths, list):
                for p in raw_paths:
                    if isinstance(p, str) and p not in plugin_paths:
                        plugin_paths.append(p)
            raw_enabled = plugins_sec.get("enabled")
            if isinstance(raw_enabled, list):
                enabled_plugins = [str(x) for x in raw_enabled]

    return tool_modules, plugin_paths, enabled_plugins


def _collect_plugin_help_tool_names(
    plugin_paths: list[str], enabled_plugins: list[str] | None
) -> list[str]:
    """Return available tool names from configured or entry-point plugins only."""
    import importlib.metadata
    from pathlib import Path

    names: list[str] = []
    extra_modules: list[str] = []

    if plugin_paths:
        from ..plugins import get_plugin_tool_modules

        extra_modules.extend(
            get_plugin_tool_modules(
                [Path(p).expanduser() for p in plugin_paths],
                enabled_plugins=enabled_plugins,
            )
        )

    # Only load external entry-point plugins (skip built-in hook-only plugins
    # under gptme.hooks.* which provide no tools).
    try:
        eps = importlib.metadata.entry_points(group="gptme.plugins")
    except Exception:
        eps = ()  # type: ignore[assignment]
    for ep in eps:
        if ep.value.startswith("gptme.hooks."):
            continue
        try:
            loaded = ep.load()
            plugin = loaded() if callable(loaded) else loaded
            names.extend(
                spec.name
                for spec in (getattr(plugin, "tools", ()) or ())
                if getattr(spec, "is_available", False)
            )
            for mod in getattr(plugin, "tool_modules", ()) or ():
                if mod not in extra_modules:
                    extra_modules.append(mod)
        except Exception:
            continue

    if extra_modules:
        from ..tools import _discover_tools

        names.extend(
            spec.name for spec in _discover_tools(extra_modules) if spec.is_available
        )

    return names


def get_cli_help_available_tools() -> list[str]:
    """Return sorted available tool names for ``gptme --help`` without full discovery.

    Avoids eagerly importing ~70 built-in tool modules, ``gptme.llm``, and
    ``gptme.config`` when ``TOOL_MODULES`` is default. Still includes tools
    from configured ``[plugins]`` paths and third-party ``gptme.plugins`` entry
    points, and falls back to ``get_available_tools(include_mcp=False)`` if
    ``TOOL_MODULES`` is customized via environment or config files.
    """
    tool_modules, plugin_paths, enabled_plugins = _read_lightweight_tool_config()
    if tool_modules and tool_modules.strip() != "gptme.tools":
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

    names.extend(_collect_plugin_help_tool_names(plugin_paths, enabled_plugins))
    return sorted(set(names))
