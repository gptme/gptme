from typing import TYPE_CHECKING

from .registry import (
    MCPRegistry,
    MCPServerInfo,
    format_server_details,
    format_server_list,
)

if TYPE_CHECKING:
    from .client import MCPClient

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
    if name == "MCPClient":
        from .client import MCPClient

        return MCPClient
    if name in ("GptmeMCPServer", "create_server"):
        from .server import GptmeMCPServer, create_server

        if name == "GptmeMCPServer":
            return GptmeMCPServer
        return create_server
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
