"""A dynamic MCP server loaded for one workspace is not reused by another.

The load registries are process-global and keyed by name. In a long-lived ACP
process, session B's `/mcp load x` must not be told session A's `x` (possibly a
different repository's server) is already loaded.
"""

import contextvars
import sys
from pathlib import Path

import pytest

from gptme.mcp import imports

# An inert stdlib-only MCP peer: no dependency downloads, network or tools.
_SERVER = (
    "import json, sys\n"
    "for line in sys.stdin:\n"
    "    request = json.loads(line)\n"
    "    if 'id' not in request: continue\n"
    "    if request['method'] == 'initialize':\n"
    "        result = {'protocolVersion': request['params']['protocolVersion'], "
    "'capabilities': {'tools': {}}, 'serverInfo': {'name': 'inert', 'version': '1'}}\n"
    "    else: result = {'tools': []}\n"
    "    print(json.dumps({'jsonrpc': '2.0', 'id': request['id'], 'result': result}), flush=True)\n"
)


@pytest.fixture
def loader(tmp_path: Path):
    from gptme.config import Config, get_config, set_config
    from gptme.tools import init_tools, mcp_adapter

    script = tmp_path / "server.py"
    script.write_text(_SERVER)
    override = {"command": sys.executable, "args": ["-I", str(script)]}
    previous = get_config()
    init_tools(["mcp"])
    set_config(Config())
    yield override
    mcp_adapter.close_mcp_clients()
    set_config(previous)


def _in_workspace(workspace: Path | None, fn, *args):
    def run():
        imports.set_discovery_workspace(workspace)
        return fn(*args)

    return contextvars.copy_context().run(run)


def test_load_refused_for_other_workspace(loader, tmp_path: Path):
    from gptme.tools.mcp_adapter import load_mcp_server, unload_mcp_server

    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()

    assert "Successfully" in _in_workspace(a, load_mcp_server, "srv", loader)
    # Same workspace: the existing client is the right one.
    assert "already loaded" in _in_workspace(a, load_mcp_server, "srv", loader)

    refused = _in_workspace(b, load_mcp_server, "srv", loader)
    assert "another workspace" in refused
    assert str(a) in refused
    # An unbound context is not workspace A either.
    assert "another workspace" in _in_workspace(None, load_mcp_server, "srv", loader)

    # Once unloaded, workspace B can load its own server under the name.
    assert "Successfully" in _in_workspace(a, unload_mcp_server, "srv")
    assert "Successfully" in _in_workspace(b, load_mcp_server, "srv", loader)
    assert "another workspace" in _in_workspace(a, load_mcp_server, "srv", loader)


def test_unbound_loads_keep_already_loaded(loader):
    """Outside ACP nothing binds a workspace, so behaviour is unchanged."""
    from gptme.tools.mcp_adapter import load_mcp_server

    assert "Successfully" in load_mcp_server("srv", loader)
    assert load_mcp_server("srv", loader) == "Server 'srv' is already loaded."
