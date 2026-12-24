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


@pytest.fixture(autouse=True)
def _reset_load_workspace():
    """The ownership table is process-global; no test may inherit another's."""
    imports.load_workspace._loaded.clear()
    yield
    imports.load_workspace._loaded.clear()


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


def test_lifecycle_calls_refused_for_other_workspace(loader, tmp_path: Path):
    """Unload, resources, prompts and roots must not reach another session's server."""
    from gptme.tools import mcp_adapter as m

    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    assert "Successfully" in _in_workspace(a, m.load_mcp_server, "srv", loader)

    not_loaded = "Server 'srv' is not loaded"
    calls = [
        (m.unload_mcp_server, ("srv",)),
        (m.list_mcp_resources, ("srv",)),
        (m.read_mcp_resource, ("srv", "file:///x")),
        (m.list_mcp_resource_templates, ("srv",)),
        (m.list_mcp_prompts, ("srv",)),
        (m.get_mcp_prompt, ("srv", "p", None)),
        (m.list_mcp_roots, ("srv",)),
        (m.add_mcp_root, ("srv", "file:///x")),
        (m.remove_mcp_root, ("srv", "file:///x")),
        (m.enable_mcp_elicitation, ("srv",)),
        (m.disable_mcp_elicitation, ("srv",)),
    ]
    for fn, args in calls:
        for workspace in (b, None):
            assert not_loaded in _in_workspace(workspace, fn, *args), fn.__name__

    # The aggregate roots listing does not name another session's server either.
    assert "srv" not in _in_workspace(b, m.list_mcp_roots)
    assert "srv" in _in_workspace(a, m.list_mcp_roots)
    for workspace in (b, None):
        assert not_loaded in _in_workspace(
            workspace, m.get_mcp_elicitation_status, "srv"
        )
        assert "srv" not in _in_workspace(workspace, m.get_mcp_elicitation_status)
    assert "srv" in _in_workspace(a, m.get_mcp_elicitation_status)
    # The refused unload left the server in place for its owner.
    assert "srv" in m._dynamic_servers
    assert "Successfully" in _in_workspace(a, m.unload_mcp_server, "srv")


def test_load_records_workspace_before_publication(loader, tmp_path: Path, monkeypatch):
    """The visible client and ownership table must agree at publication."""
    from gptme.tools import mcp_adapter as m

    workspace = tmp_path / "owner"
    workspace.mkdir()
    imports.load_workspace._loaded["srv"] = tmp_path / "previous-owner"
    published = []

    class Registry(dict):
        def __setitem__(self, name, client):
            published.append(imports.load_workspace._loaded.get(name))
            super().__setitem__(name, client)

    monkeypatch.setattr(m, "_dynamic_servers", Registry())
    assert "Successfully" in _in_workspace(workspace, m.load_mcp_server, "srv", loader)
    assert published == [workspace]
    assert "Successfully" in _in_workspace(workspace, m.unload_mcp_server, "srv")


def test_config_started_servers_are_shared(loader, tmp_path: Path):
    """Servers started from config (create_mcp_tools) have no owning workspace."""
    from gptme.tools import mcp_adapter as m

    class _Client:
        def get_roots(self):
            return []

    other = tmp_path / "other"
    other.mkdir()
    m._mcp_clients["cfg"] = _Client()  # type: ignore[assignment]
    try:
        assert m._get_mcp_client("cfg", session=True)
        assert _in_workspace(other, m.list_mcp_roots, "cfg") == (
            "No roots configured for server 'cfg'."
        )
        # A stale ownership row from an earlier dynamic load must not hide it.
        imports.load_workspace._loaded["cfg"] = tmp_path / "gone"
        assert _in_workspace(other, lambda: m._get_mcp_client("cfg", session=True))
    finally:
        m._mcp_clients.pop("cfg", None)
