"""Read-only observations of the toolchain used by a conversation worker.

Request contexts cannot inspect another worker's ContextVars. Capture descriptors
at generation, without rediscovery, and serve that timestamped observation rather
than initializing a second toolchain (which could connect MCP servers on GET).
"""

import hashlib
import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import tomlkit
from tomlkit.exceptions import TOMLKitError

from ..config.user import _read_config_text
from ..dirs import get_logs_dir
from ..tools import (
    ToolSpec,
    _get_available_tools_cache,
    get_session_allowlist,
    get_tools,
)
from ..tools._allowlist import tool_matches_allowlist
from ..tools.native_names import native_tool_name
from .tools_api import _serialize_tool


def config_revision(logdir: Path) -> str | None:
    """Fingerprint tool-affecting saved config, ignoring naming and sampling.

    Read only the saved TOML: loading ChatConfig here could create a workspace
    or resolve inherited configuration. Keep environment/MCP values hashed,
    never in the response. Model changes can change native tool support.
    """
    try:
        config = tomlkit.loads(_read_config_text(logdir / "config.toml")).unwrap()
    except FileNotFoundError:
        config = {}
    except (OSError, UnicodeError, TOMLKitError):
        # Observational metadata must not block generation on a racing edit or
        # unreadable config. An unknown revision never verifies a snapshot.
        return None
    chat = config.get("chat", {})
    selection = {
        "chat": {
            key: chat[key]
            for key in ("tools", "tool_format", "model", "workspace", "agent")
            if key in chat
        },
        "env": config.get("env", {}),
        "mcp": config.get("mcp", {}),
    }
    content = json.dumps(selection, sort_keys=True, default=str).encode()
    return hashlib.sha256(content).hexdigest()


def capture_tool_palette(
    model: str,
    tool_format: str,
    revision: str | None,
    native_tools: list[ToolSpec] | None = None,
) -> dict[str, Any]:
    """Serialize the worker's registry, loaded tools and native-call selection.

    ``native_tools`` is the exact list passed to the provider; markdown/XML
    sessions have enabled tools but no native function schemas. The fallback is
    useful for callers that capture immediately after selecting the toolchain.
    No tool initialization, MCP discovery, or provider call happens here.
    """
    loaded = {tool.name: tool for tool in get_tools()}
    registered = {tool.name: tool for tool in (_get_available_tools_cache() or [])}
    registered.update(loaded)
    exposed = (
        {
            tool.name
            for tool in (
                native_tools
                if native_tools is not None
                else [tool for tool in loaded.values() if tool.is_runnable]
            )
        }
        if tool_format == "tool"
        else set()
    )
    allowlist = get_session_allowlist()
    descriptors = []
    for tool in registered.values():
        enabled = tool.name in loaded
        model_exposed = tool.name in exposed
        reason = None
        # Never re-run availability callbacks here: optional service probes can
        # block or have side effects. Loaded means initialization accepted it;
        # an unselected callable check has no observed result in this worker.
        available = (
            True if enabled else None if callable(tool.available) else tool.available
        )
        if available is False:
            reason = "Tool availability check failed."
        elif not enabled:
            if allowlist is not None and not tool_matches_allowlist(
                tool.name, allowlist, tool.hints
            ):
                reason = "Excluded by the conversation's effective tool allowlist."
            elif tool.disabled_by_default and allowlist is None:
                reason = "Opt-in tool was not explicitly selected."
            else:
                reason = "Not loaded in this generation (selection or initialization)."
        elif tool_format != "tool":
            reason = f"Enabled via {tool_format}; no native callable schema is sent."
        elif not model_exposed:
            reason = "Enabled without a direct native call path (may be used through Python)."
        descriptors.append(
            {
                **_serialize_tool(
                    replace(tool, available=bool(available))
                ).model_dump(),
                "is_available": available,
                "enabled": enabled,
                "model_exposed": model_exposed,
                "native_name": native_tool_name(tool.name) if model_exposed else None,
                "unavailable_reason": reason,
            }
        )
    return {
        "tools": descriptors,
        "observed_at": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "tool_format": tool_format,
        "config_revision": revision,
    }


def conversation_tool_palette(conversation_id: str) -> dict[str, Any] | None:
    """Read the most recent live-session observation; None means no conversation.

    Observations intentionally do not survive a server restart. Reconnects see
    the existing session's snapshot; cold starts report not initialized until a
    worker has actually prepared a generation. No shared cross-auth/client cache.
    """
    from .session_models import SessionManager

    logdir = get_logs_dir() / conversation_id
    if not logdir.is_dir():
        return None
    snapshots = []
    for session in SessionManager.get_sessions_for_conversation(conversation_id):
        with session.step_lock:
            # ACP owns its toolchain in another process. Never attribute an old
            # in-process observation to it, including from a sibling session.
            if session.use_acp:
                return {
                    "conversation_id": conversation_id,
                    "state": "unavailable",
                    "reason": "Tool observations are unavailable for ACP-backed conversations.",
                    "tools": [],
                    "observed_at": None,
                    "model": None,
                    "tool_format": None,
                }
            if session.tool_palette is not None:
                snapshots.append(session.tool_palette)
    base: dict[str, Any] = {"conversation_id": conversation_id}
    if not snapshots:
        return {
            **base,
            "state": "not_initialized",
            "tools": [],
            "observed_at": None,
            "model": None,
            "tool_format": None,
        }
    latest = max(snapshots, key=lambda snapshot: snapshot["observed_at"])
    if latest.get("state") == "unavailable":
        return {**base, **latest}
    return {
        **base,
        **{key: value for key, value in latest.items() if key != "config_revision"},
        "state": (
            "last_generation"
            if latest["config_revision"] is not None
            and latest["config_revision"] == config_revision(logdir)
            else "stale"
        ),
    }
