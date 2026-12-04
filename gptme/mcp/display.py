"""Credential-safe display of MCP server targets.

Shared by the ``gptme-util mcp`` CLI and the conversational ``mcp`` tool so a
configured URL never leaks embedded credentials into terminals or into the
model's context.
"""

from __future__ import annotations

import shlex
import weakref
from typing import TYPE_CHECKING
from urllib.parse import urlsplit, urlunsplit

if TYPE_CHECKING:
    from ..config import Config, MCPServerConfig

_REDACTED_VALUE = "***"


# Server entries a ``/mcp load`` added or edited in memory, by identity: the
# value is (weak reference to the entry, where an added one came from, whether
# an override edited it). Weak references do not keep the config (and its env
# and headers) alive after unload or replacement; the identity check still
# prevents a reused ``id()`` from inheriting another entry's marks.
_session_entries: dict[
    int, tuple[weakref.ReferenceType[MCPServerConfig], str | None, bool]
] = {}


def _forget_session_entry(
    key: int, ref: weakref.ReferenceType[MCPServerConfig]
) -> None:
    entry = _session_entries.get(key)
    if entry is not None and entry[0] is ref:
        _session_entries.pop(key, None)


def mark_session_entry(
    server: MCPServerConfig, *, added_from: str | None = None, overridden: bool = False
) -> None:
    """Record that a load added ``server`` to a config layer or overrode fields."""
    key = id(server)
    entry = _session_entries.get(key)
    was_added_from: str | None
    was_overridden: bool
    if entry is not None and entry[0]() is server:
        ref, was_added_from, was_overridden = entry
    else:

        def forget(ref: weakref.ReferenceType[MCPServerConfig]) -> None:
            _forget_session_entry(key, ref)

        ref = weakref.ref(server, forget)
        was_added_from = None
        was_overridden = False
    _session_entries[key] = (
        ref,
        added_from or was_added_from,
        overridden or was_overridden,
    )


def session_changes(server: MCPServerConfig) -> tuple[str | None, bool]:
    """``(added_from, overridden)`` as recorded by :func:`mark_session_entry`."""
    entry = _session_entries.get(id(server))
    if entry is None or entry[0]() is not server:
        return None, False
    return entry[1], entry[2]


def server_sources(config: Config, name: str) -> list[str]:
    """Return the config layers that define server ``name``, strongest first.

    ``Config.mcp`` keeps the first entry it sees for a name (chat, then project,
    then user) and drops the others whole, so the first layer listed supplied
    every field and the rest were shadowed without any field merging.
    """
    from ..config.user import get_user_config_paths
    from ..util import path_with_tilde

    user_path = path_with_tilde(get_user_config_paths()[0])
    layers = (
        (config.chat, "chat config"),
        (config.project, "project config (gptme.toml)"),
        (config.user, f"user config ({user_path})"),
    )
    sources = []
    for layer, label in layers:
        if not (layer and layer.mcp):
            continue
        entry = next((s for s in layer.mcp.servers if s.name == name), None)
        if entry is None:
            continue
        # never name a file for something it does not hold
        added_from, overridden = session_changes(entry)
        if added_from:
            label = f"this session only, added from {added_from}"
        if overridden:
            label += ", changed by an earlier load override"
        sources.append(label)
    return sources


def _redact_param_values(params: str) -> str:
    """Mask every value in a query or fragment string.

    Values are masked regardless of the parameter name: a credential can ride
    under any name (``?sig=``, ``?X-Amz-Signature=``), so redacting only a
    hardcoded set of "known" credential names would leave the rest exposed.
    Names are kept so the target stays identifiable. A part without ``=`` may be
    the credential itself (``?token``), so it is masked whole.
    """
    # A semicolon may separate fields or be part of a single value,
    # depending on the server. Do not guess which pieces are safe to show.
    if ";" in params:
        return _REDACTED_VALUE

    redacted: list[str] = []
    for pair in params.split("&"):
        if not pair:
            redacted.append(pair)
            continue
        name, sep, _ = pair.partition("=")
        if sep:
            redacted.append(f"{name}={_REDACTED_VALUE}")
        else:
            redacted.append(_REDACTED_VALUE)
    return "&".join(redacted)


def redact_url(url: str | None) -> str:
    """Render a URL for display, hiding embedded credentials.

    Redacts userinfo (``user:pass@``) and every query/fragment parameter value.
    Never raises: a malformed port or an IPv6 host must not abort the
    diagnostic before it is even shown.
    """
    try:
        parts = urlsplit(url or "")
    except ValueError:
        # e.g. an unmatched IPv6 bracket. The URL can't be parsed to
        # redact it safely, so show nothing from it rather than abort.
        return "<unparseable URL>"
    if parts.username or parts.password:
        # Strip only the userinfo; keep host:port verbatim so an invalid
        # port or IPv6 brackets still match the URL the client will use.
        parts = parts._replace(netloc=parts.netloc.rpartition("@")[2])
    # A credential can ride in any query/fragment parameter, not just the
    # conventional names, so mask every value and omit ambiguous components.
    if parts.query:
        parts = parts._replace(query=_redact_param_values(parts.query))
    if parts.fragment:
        parts = parts._replace(fragment=_redact_param_values(parts.fragment))
    return urlunsplit(parts)


def display_target(server: MCPServerConfig) -> str:
    """Render a server target for display, hiding URL credentials.

    HTTP servers go through :func:`redact_url`; stdio command arguments are
    shown verbatim because they define the command being run.
    """
    if server.is_http:
        return redact_url(server.url)
    return shlex.join([server.command or "", *server.args])
