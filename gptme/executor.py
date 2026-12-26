"""
Shared execution infrastructure for gptme.

This module provides common execution setup used by the server API,
evaluation agents, and subagent tool, ensuring consistent environment
initialization across execution contexts.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from .config import Config, set_config
from .init import _register_core_compaction_hook, init_hooks, init_tools

if TYPE_CHECKING:
    from pathlib import Path

    from .config import ChatConfig
    from .tools import ToolSpec

logger = logging.getLogger(__name__)


def prepare_execution_environment(
    workspace: Path,
    tools: list[str] | None = None,
    chat_config: ChatConfig | None = None,
    server: bool = False,
    saved_tools: tuple[str, ...] | None = None,
) -> tuple[Config, list[ToolSpec]]:
    """
    Prepare the execution environment with config, tools, and hooks.

    This is common setup needed by Server, evals, and subagents.
    It handles:
    - Loading configuration from workspace
    - Setting chat config (if provided)
    - Initializing tools
    - Initializing hooks

    The workspace's ``.env`` is deliberately not loaded: it is repository
    content, and the process environment decides what is trusted.

    Args:
        workspace: The workspace directory
        tools: Optional list of tools to initialize (defaults to all)
        chat_config: Optional ChatConfig to set on the config
        server: Running inside the server. The hook registry is per-context,
            so server worker threads start empty; this registers the server
            elicitation hook so choice/form reach the web UI instead of falling
            back to a terminal prompt (#5110). Confirmation is not re-registered:
            the server confirms tool calls before this context executes them.
        saved_tools: The conversation's saved list when ``tools`` is that list cut
            to the server's ``--tools``: see :func:`gptme.tools.init_tools`.

    Returns:
        Tuple of (Config, list of initialized ToolSpec)
    """
    # Load workspace config
    config = Config.from_workspace(workspace=workspace)

    # Set chat config if provided
    if chat_config:
        config.chat = chat_config

    set_config(config)

    # Reset context-local tools and hooks before re-initializing so reused
    # threads cannot serve stale plugin or MCP tools, or run a stale plugin's
    # hooks, after trust revocation or a workspace switch.
    from .hooks.registry import HookRegistry, set_registry
    from .tools import clear_tools

    clear_tools()
    set_registry(HookRegistry())

    # Initialize tools and hooks
    initialized_tools = (
        init_tools(tools)
        if saved_tools is None
        else init_tools(tools, saved_tools=saved_tools)
    )
    _register_core_compaction_hook()
    init_hooks()
    if server:
        from .hooks.server_elicit import register as register_server_elicit

        # Match init_hooks(): an explicit allowlist replaces the default hooks.
        allowlist = config.get_env("HOOK_ALLOWLIST")
        if not allowlist or "server_elicit" in allowlist.split(","):
            register_server_elicit()

    return config, initialized_tools
