from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .client import MCPClient
    from .registry import (
        MCPRegistry,
        MCPServerInfo,
        format_server_details,
        format_server_list,
    )

_REGISTRY_EXPORTS = {
    "MCPRegistry",
    "MCPServerInfo",
    "format_server_details",
    "format_server_list",
}

__all__ = [
    "MCPClient",
    "MCPRegistry",
    "MCPServerInfo",
    "format_server_details",
    "format_server_list",
    "GptmeMCPServer",
    "create_server",
]


def __getattr__(name: str):
    # Lazy-import server symbols so that `from gptme.mcp import MCPClient`
    # does NOT trigger loading gptme.mcp.server (which imports the full tools
    # package). Only import the server module when explicitly requested.
    # Same for MCPClient: gptme.mcp.client imports the MCP SDK (pydantic,
    # starlette, uvicorn, ...), ~0.12-0.2 s, which SESSION_START hooks that only
    # need gptme.mcp.imports/registry would otherwise pay on every start.
    # Light helpers must not pay for registry's requests/tomlkit imports.
    # Keep the previously bound registry submodule reachable as an attribute.
    if name == "registry" or name in _REGISTRY_EXPORTS:
        registry = import_module(".registry", __name__)
        return registry if name == "registry" else getattr(registry, name)
    if name == "MCPClient":
        from .client import MCPClient

        return MCPClient
    if name in ("GptmeMCPServer", "create_server"):
        from .server import GptmeMCPServer, create_server

        if name == "GptmeMCPServer":
            return GptmeMCPServer
        return create_server
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _REGISTRY_EXPORTS | {"registry"})
