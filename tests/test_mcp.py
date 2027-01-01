import os
import shutil
from collections.abc import Callable, Generator, Iterator
from pathlib import Path

import pytest
import tomlkit

# Import the minimal set of required modules
from gptme.config import MCPConfig, MCPServerConfig, UserConfig


def test_mcp_cli_commands(monkeypatch):
    """Test MCP CLI command logic without hitting the live registry."""
    from click.testing import CliRunner

    from gptme.cli.cmd_mcp import mcp_info
    from gptme.mcp.registry import MCPRegistry

    monkeypatch.setattr(
        MCPRegistry,
        "get_server_details",
        lambda self, server_name: None,
    )

    # Test with mock data - this would normally use the config system
    runner = CliRunner()

    # Test info command with non-existent server - should exit 1 (server not found anywhere)
    result = runner.invoke(mcp_info, ["nonexistent"])
    assert result.exit_code == 1
    # Updated to match improved error message that searches registries
    assert "not configured locally" in result.output
    assert "not found in registries either" in result.output


def test_mcp_server_config_http():
    """Test HTTP MCP server configuration"""
    # Test HTTP server
    http_server = MCPServerConfig(
        name="test-http",
        url="https://example.com/mcp",
        headers={"Authorization": "Bearer token"},
    )
    assert http_server.is_http is True
    assert http_server.url == "https://example.com/mcp"
    assert http_server.headers["Authorization"] == "Bearer token"

    # Test stdio server
    stdio_server = MCPServerConfig(name="test-stdio", command="echo", args=["hello"])
    assert stdio_server.is_http is False
    assert stdio_server.command == "echo"


@pytest.fixture
def test_config_path(tmp_path) -> Generator[Path, None, None]:
    """Create a temporary config file for testing"""
    # support both pipx and uvx
    pyx_cmd, pyx_args = (
        ("uvx", ["--from"]) if shutil.which("uvx") else ("pipx", ["run", "--spec"])
    )
    if not shutil.which(pyx_cmd):
        pytest.skip("pipx or uvx not found in PATH")
    if not shutil.which("npx"):
        pytest.skip("npx not found in PATH")

    mcp_server_sqlite = {
        "name": "sqlite",
        "enabled": True,
        "command": pyx_cmd,
        "args": [
            *pyx_args,
            "git+ssh://git@github.com/modelcontextprotocol/servers#subdirectory=src/sqlite",
            "mcp-server-sqlite",
        ],
        "env": {},
    }

    mcp_server_memory = {
        "name": "memory",
        "enabled": True,
        "command": "npx",
        "args": ["-y", "@modelcontextprotocol/server-memory"],
        "env": {"MEMORY_FILE_PATH": str(tmp_path / "memory.json")},
    }

    config_data = {
        "prompt": {},
        "env": {},
        "mcp": {
            "enabled": True,
            "auto_start": True,
            "servers": [mcp_server_sqlite, mcp_server_memory],
        },
    }

    config_file = tmp_path / "config.toml"
    with open(config_file, "w", encoding="utf-8") as f:
        tomlkit.dump(config_data, f)

    os.environ["GPTME_CONFIG"] = str(config_file)
    yield config_file
    del os.environ["GPTME_CONFIG"]


@pytest.fixture
def mcp_config(test_config_path) -> UserConfig:
    """Load MCP config from the test config file"""
    with open(test_config_path, encoding="utf-8") as f:
        config_data = tomlkit.load(f)

    mcp_data = config_data.get("mcp", {})
    servers = [MCPServerConfig(**s) for s in mcp_data.get("servers", [])]
    mcp = MCPConfig(
        enabled=mcp_data.get("enabled", False),
        auto_start=mcp_data.get("auto_start", False),
        servers=servers,
    )

    return UserConfig(mcp=mcp)


@pytest.fixture
def mcp_client(mcp_config):
    """Create an MCP client instance"""
    from gptme.mcp import MCPClient

    return MCPClient(config=mcp_config)


@pytest.mark.xfail(reason="Timeout in CI", strict=False)
@pytest.mark.slow
def test_sqlite_connection(mcp_client):
    """Test connecting to SQLite MCP server"""
    tools, session = mcp_client.connect("sqlite")
    assert tools is not None
    assert session is not None

    # Verify tools are available
    tool_names = [t.name for t in tools.tools]
    assert "create_table" in tool_names
    assert "write_query" in tool_names
    assert "read_query" in tool_names


@pytest.mark.xfail(reason="Timeout in CI", strict=False)
@pytest.mark.slow
def test_sqlite_operations(mcp_client):
    """Test SQLite operations in sequence"""
    mcp_client.connect("sqlite")

    # Create test table
    create_result = mcp_client.call_tool(
        "create_table",
        {
            "query": """
            CREATE TABLE IF NOT EXISTS test_users (
                id INTEGER PRIMARY KEY,
                username TEXT NOT NULL,
                email TEXT NOT NULL
            )
            """
        },
    )
    assert create_result is not None

    # Insert test data
    insert_result = mcp_client.call_tool(
        "write_query",
        {
            "query": "INSERT INTO test_users (username, email) VALUES ('test1', 'test1@example.com')"
        },
    )
    assert insert_result is not None

    # Read test data
    read_result = mcp_client.call_tool(
        "read_query",
        {"query": "SELECT * FROM test_users"},
    )
    assert "test1" in read_result
    assert "test1@example.com" in read_result


@pytest.mark.xfail(reason="Timeout in CI", strict=False)
@pytest.mark.slow
def test_memory_connection(mcp_client):
    """Test connecting to Memory MCP server"""
    tools, session = mcp_client.connect("memory")
    assert tools is not None
    assert session is not None

    # Verify memory tools are available
    tool_names = [t.name for t in tools.tools]
    assert "create_entities" in tool_names
    assert "create_relations" in tool_names
    assert "add_observations" in tool_names
    assert "read_graph" in tool_names
    assert "search_nodes" in tool_names


@pytest.mark.xfail(reason="Timeout in CI", strict=False)
@pytest.mark.slow
def test_memory_operations(mcp_client):
    """Test Memory operations in sequence"""
    mcp_client.connect("memory")

    # Create test entity
    create_result = mcp_client.call_tool(
        "create_entities",
        {
            "entities": [
                {
                    "name": "test_user",
                    "entityType": "person",
                    "observations": ["Likes programming", "Uses Python"],
                }
            ]
        },
    )
    assert create_result is not None

    # Add observation
    add_result = mcp_client.call_tool(
        "add_observations",
        {
            "observations": [
                {"entityName": "test_user", "contents": ["Contributes to open source"]}
            ]
        },
    )
    assert add_result is not None

    # Read graph
    read_result = mcp_client.call_tool("read_graph", {})
    assert "test_user" in str(read_result)
    assert "Likes programming" in str(read_result)
    assert "Contributes to open source" in str(read_result)

    # Search nodes
    search_result = mcp_client.call_tool("search_nodes", {"query": "Python"})
    assert "test_user" in str(search_result)


def test_mcp_roots_management():
    """Test MCP roots management methods"""
    import mcp.types as types

    from gptme.mcp.client import MCPClient

    # Create client without connecting to any server
    client = MCPClient()

    # Test initial state - no roots
    assert client.get_roots() == []

    # Test add_root (no session, so no notification sent)
    result = client.add_root("file:///test/path", "Test Root")
    assert result is True
    roots = client.get_roots()
    assert len(roots) == 1
    assert str(roots[0].uri) == "file:///test/path"
    assert roots[0].name == "Test Root"

    # Test add another root
    result = client.add_root("file:///another/path", "Another Root")
    assert result is True
    roots = client.get_roots()
    assert len(roots) == 2

    # Test adding duplicate root returns False
    result = client.add_root("file:///test/path", "Duplicate Root")
    assert result is False
    roots = client.get_roots()
    assert len(roots) == 2  # Should not have added the duplicate

    # Test remove_root
    removed = client.remove_root("file:///test/path")
    assert removed is True
    roots = client.get_roots()
    assert len(roots) == 1
    assert str(roots[0].uri) == "file:///another/path"

    # Test remove non-existent root
    removed = client.remove_root("file:///nonexistent")
    assert removed is False

    # Test set_roots
    new_roots = [
        types.Root(uri=types.FileUrl("file:///new/path1"), name="New Root 1"),
        types.Root(uri=types.FileUrl("file:///new/path2"), name="New Root 2"),
    ]
    client.set_roots(new_roots)
    roots = client.get_roots()
    assert len(roots) == 2
    assert str(roots[0].uri) == "file:///new/path1"
    assert roots[0].name == "New Root 1"


def test_mcp_roots_adapter_functions():
    """Test MCP roots adapter functions"""
    from gptme.tools.mcp_adapter import add_mcp_root, list_mcp_roots, remove_mcp_root

    # Test list_mcp_roots with no servers loaded
    result = list_mcp_roots()
    assert "No MCP servers loaded" in result

    # Test list_mcp_roots for non-existent server
    result = list_mcp_roots("nonexistent")
    assert "not loaded" in result

    # Test add_mcp_root for non-existent server
    result = add_mcp_root("nonexistent", "file:///test", "Test")
    assert "not loaded" in result

    # Test remove_mcp_root for non-existent server
    result = remove_mcp_root("nonexistent", "file:///test")
    assert "not loaded" in result


def test_mcp_client_event_loop_isolation():
    """Test that creating multiple MCPClient instances doesn't pollute the global event loop.

    Previously, MCPClient.__init__ called asyncio.set_event_loop(self.loop),
    which meant each new client would overwrite the thread-global event loop.
    With multiple MCP servers configured, this caused the last-created client's
    loop to become the global one, potentially breaking async operations on
    earlier clients or other code that relies on the global event loop.
    """
    import asyncio

    from gptme.mcp.client import MCPClient

    # Save whatever the current event loop policy gives us
    original_loop = None
    try:
        original_loop = asyncio.get_event_loop_policy().get_event_loop()
    except RuntimeError:
        # No current event loop — that's fine
        pass

    # Create multiple clients (simulating multiple MCP servers)
    client_a = MCPClient()
    client_b = MCPClient()
    client_c = MCPClient()

    # Each client should have its own distinct event loop
    assert client_a.loop is not client_b.loop
    assert client_b.loop is not client_c.loop
    assert client_a.loop is not client_c.loop

    # The global event loop should NOT have been changed by creating clients
    try:
        current_loop = asyncio.get_event_loop_policy().get_event_loop()
        if original_loop is not None:
            assert current_loop is original_loop, (
                "MCPClient.__init__ should not change the thread-global event loop"
            )
    except RuntimeError:
        # No event loop set — also acceptable if there wasn't one before
        assert original_loop is None

    # Clean up
    client_a.loop.close()
    client_b.loop.close()
    client_c.loop.close()


def test_mcp_client_close_waits_for_in_flight_call():
    """close() must not run_until_complete while call_tool owns the private loop."""
    import threading
    from unittest.mock import MagicMock

    from gptme.mcp.client import MCPClient

    client = MCPClient()
    client.session = MagicMock()
    order: list[str] = []
    in_run = threading.Event()
    finish_run = threading.Event()

    def fake_run_until_complete(coro):
        order.append("run-start")
        in_run.set()
        assert finish_run.wait(timeout=2)
        order.append("run-end")
        if hasattr(coro, "close"):
            coro.close()
        return "ok"

    client.loop.run_until_complete = fake_run_until_complete  # type: ignore[method-assign]

    call_error: list[BaseException] = []

    def do_call() -> None:
        try:
            client.call_tool("echo", {})
        except BaseException as exc:
            call_error.append(exc)

    caller = threading.Thread(target=do_call)
    caller.start()
    assert in_run.wait(timeout=2)

    closed = threading.Event()

    def do_close() -> None:
        client.close()
        order.append("close")
        closed.set()

    closer = threading.Thread(target=do_close)
    closer.start()
    closer.join(timeout=0.2)
    assert closer.is_alive(), "close() must wait for the in-flight call_tool"
    assert not closed.is_set()

    finish_run.set()
    caller.join(timeout=2)
    closer.join(timeout=2)
    assert not caller.is_alive()
    assert not closer.is_alive()
    assert call_error == []
    assert order == ["run-start", "run-end", "close"]
    assert client.loop.is_closed()

    with pytest.raises(RuntimeError, match="Not connected to MCP server"):
        client.call_tool("echo", {})

    # Reconstruct a session handle so the closed-loop guard is the one that fires.
    client.session = MagicMock()
    with pytest.raises(RuntimeError, match="MCP client is closed"):
        client.call_tool("echo", {})


def test_mcp_client_close_interrupts_stalled_call():
    """close() must not hang if call_tool never returns."""
    import asyncio
    import threading
    import time
    from unittest.mock import MagicMock

    from gptme.mcp.client import MCPClient

    client = MCPClient()
    started = threading.Event()

    async def stall(*args, **kwargs):
        started.set()
        await asyncio.Event().wait()
        raise AssertionError("stalled call resumed")

    client.session = MagicMock()
    client.session.call_tool = stall

    call_error: list[BaseException] = []

    def do_call() -> None:
        try:
            client.call_tool("echo", {})
        except BaseException as exc:
            call_error.append(exc)

    caller = threading.Thread(target=do_call)
    caller.start()
    assert started.wait(timeout=2)

    t0 = time.monotonic()
    client.close()
    elapsed = time.monotonic() - t0
    caller.join(timeout=2)

    assert elapsed < 2.0, f"close() hung for {elapsed:.2f}s"
    assert not caller.is_alive()
    assert client.loop.is_closed()
    assert call_error
    assert any("closed" in str(exc).lower() for exc in call_error)


def test_mcp_http_connect_failure_is_not_reported_as_closed() -> None:
    """A failed HTTP connect must not surface as "MCP client is closed".

    The streamable-HTTP transport cancels its task group when the request
    fails, so the MCP SDK reports a 401/404/refused connection as a
    cancellation. Translating that into the client's closed state hides the
    actionable problem (bad URL, unreachable endpoint, missing auth headers).
    """
    import socket

    from gptme.mcp.client import MCPClient

    # Reserve an OS-assigned port without listening. Connections are refused,
    # and holding the socket prevents another service from taking the port.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as reserved:
        reserved.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
        client = MCPClient()
        try:
            with pytest.raises(RuntimeError) as excinfo:
                client._run_async(
                    client._setup_http_connection(f"http://127.0.0.1:{port}/mcp", {})
                )
            message = str(excinfo.value)
            assert "MCP client is closed" not in message
            assert "fail" in message.lower()
        finally:
            client.close()


def test_is_tls_verification_error_walks_cause_chain() -> None:
    import ssl

    from gptme.mcp.client import _is_tls_verification_error

    cert_err = ssl.SSLCertVerificationError("self-signed certificate")
    wrapped = OSError("handshake failed")
    wrapped.__cause__ = cert_err
    assert _is_tls_verification_error(cert_err)
    assert _is_tls_verification_error(wrapped)
    assert not _is_tls_verification_error(ConnectionRefusedError("connection refused"))


@pytest.mark.parametrize(
    "proxy_var", ["HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"]
)
def test_diagnose_https_tls_failure_skips_environment_proxy(
    monkeypatch: pytest.MonkeyPatch, proxy_var: str
) -> None:
    from unittest.mock import Mock

    from gptme.mcp.client import _diagnose_https_tls_failure

    for key in ("HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(key, raising=False)
    for key in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv(proxy_var, "http://proxy.invalid:8080")
    connect = Mock(side_effect=AssertionError("must not probe the origin directly"))
    monkeypatch.setattr("gptme.mcp.client.socket.create_connection", connect)
    assert _diagnose_https_tls_failure("https://example.com/mcp") is None
    connect.assert_not_called()


@pytest.mark.parametrize(
    ("no_proxy", "url", "probed"),
    [
        # Exact host: bypasses the proxy, same TLS peer.
        ("api.example.com", "https://api.example.com/mcp", True),
        (".example.com", "https://api.example.com/mcp", True),  # domain suffix
        # httpx: a leading-dot entry matches subdomains only, not the apex.
        (".example.com", "https://example.com/mcp", False),
        ("*", "https://api.example.com/mcp", True),
        # Unrelated host: still goes through the proxy.
        ("other.test", "https://api.example.com/mcp", False),
        ("api.example.com:8443", "https://api.example.com:8443/mcp", True),
        ("api.example.com:8443", "https://api.example.com:9443/mcp", False),
        # httpx drops the default port from the URL, so a ":443" entry never matches.
        ("api.example.com:443", "https://api.example.com/mcp", False),
        ("api.example.com:443", "https://api.example.com:443/mcp", False),
        (".example.com:8443", "https://api.example.com:8443/mcp", True),
    ],
)
def test_diagnose_https_tls_failure_honors_no_proxy(
    monkeypatch: pytest.MonkeyPatch, no_proxy: str, url: str, probed: bool
) -> None:
    import ssl
    from unittest.mock import Mock

    from gptme.mcp.client import _diagnose_https_tls_failure

    for key in ("HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy", "no_proxy"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:8080")
    monkeypatch.setenv("NO_PROXY", no_proxy)
    error = ssl.SSLCertVerificationError(1, "self-signed certificate")
    error.verify_message = "self-signed certificate"
    connect = Mock(side_effect=error)
    monkeypatch.setattr("gptme.mcp.client.socket.create_connection", connect)

    message = _diagnose_https_tls_failure(url)

    if probed:
        connect.assert_called_once()
        assert message is not None
        assert "self-signed certificate" in message
    else:
        connect.assert_not_called()
        assert message is None


@pytest.mark.parametrize("reason", ["certificate has expired", "Hostname mismatch"])
def test_diagnose_https_tls_failure_preserves_verification_reason(
    monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    import ssl
    from unittest.mock import Mock

    from gptme.mcp.client import _diagnose_https_tls_failure

    for key in ("HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(key, raising=False)
    error = ssl.SSLCertVerificationError(1, reason)
    error.verify_message = reason
    monkeypatch.setattr(
        "gptme.mcp.client.socket.create_connection", Mock(side_effect=error)
    )
    message = _diagnose_https_tls_failure("https://example.com/mcp")
    assert message is not None
    assert reason in message
    assert "not the problem" not in message
    assert "If the certificate is self-signed or issued by a private CA" in message


@pytest.mark.parametrize("url", ["https://example.com:abc/mcp", "https://[bad/mcp"])
def test_diagnose_https_tls_failure_ignores_invalid_url(url: str) -> None:
    from gptme.mcp.client import _diagnose_https_tls_failure

    assert _diagnose_https_tls_failure(url) is None


def test_mcp_http_keyboard_interrupt_does_not_probe_tls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    from contextlib import asynccontextmanager
    from unittest.mock import Mock

    from gptme.mcp.client import MCPClient, MCPInterruptedError

    client = MCPClient()
    probe = Mock(return_value=None)
    monkeypatch.setattr("gptme.mcp.client._diagnose_https_tls_failure", probe)

    def interrupt() -> None:
        raise KeyboardInterrupt

    @asynccontextmanager
    async def stalled_transport(*args, **kwargs):
        client.loop.call_soon(interrupt)
        await asyncio.Event().wait()
        yield  # pragma: no cover

    monkeypatch.setattr("gptme.mcp.client.streamablehttp_client", stalled_transport)
    try:
        with pytest.raises(MCPInterruptedError):
            client._run_async(
                client._setup_http_connection("https://example.com/mcp", {})
            )
        probe.assert_not_called()
        assert not client._interrupt_ops.is_set()
    finally:
        client.close()


def test_diagnose_https_tls_failure_ignores_non_https_urls() -> None:
    from gptme.mcp.client import _diagnose_https_tls_failure

    # Must not attempt a handshake; an HTTP URL is out of scope.
    assert _diagnose_https_tls_failure("http://127.0.0.1:1/mcp") is None


def test_diagnose_https_tls_failure_ignores_refused_connection() -> None:
    import socket

    from gptme.mcp.client import _diagnose_https_tls_failure

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    # Nothing listens on this port any more: not a TLS problem.
    assert _diagnose_https_tls_failure(f"https://127.0.0.1:{port}/mcp") is None


@pytest.mark.parametrize("trust_setting", [None, "SSL_CERT_FILE", "SSL_CERT_DIR"])
def test_mcp_https_untrusted_cert_is_reported_as_tls_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trust_setting: str | None
) -> None:
    """An untrusted cert names TLS; an environment-trusted cert exposes the 401.

    The MCP SDK turns both failures into CancelledError with no __cause__.
    The diagnostic must preserve the original connection's trust settings.
    """
    import http.server
    import shutil
    import ssl
    import subprocess
    import threading

    from gptme.mcp.client import MCPClient

    openssl = shutil.which("openssl")
    if openssl is None:
        pytest.skip("openssl is required to mint a self-signed fixture cert")

    for key in (
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE",
        "CURL_CA_BUNDLE",
        "HTTP_PROXY",
        "http_proxy",
        "HTTPS_PROXY",
        "https_proxy",
        "ALL_PROXY",
        "all_proxy",
    ):
        monkeypatch.delenv(key, raising=False)

    cert = tmp_path / "cert.pem"
    keyfile = tmp_path / "key.pem"
    minted = subprocess.run(
        [
            openssl,
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-keyout",
            str(keyfile),
            "-out",
            str(cert),
            "-days",
            "1",
            "-nodes",
            "-subj",
            "/CN=127.0.0.1",
            "-addext",
            "subjectAltName=IP:127.0.0.1",
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if minted.returncode != 0:
        pytest.skip(f"openssl could not mint a fixture cert: {minted.stderr[-400:]}")

    if trust_setting == "SSL_CERT_FILE":
        monkeypatch.setenv(trust_setting, str(cert))
    elif trust_setting == "SSL_CERT_DIR":
        cert_hash = subprocess.check_output(
            [openssl, "x509", "-hash", "-noout", "-in", str(cert)],
            text=True,
            timeout=15,
        ).strip()
        (tmp_path / f"{cert_hash}.0").symlink_to(cert)
        monkeypatch.setenv(trust_setting, str(tmp_path))

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.send_response(401)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return

    httpd = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(str(cert), str(keyfile))
    httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        client = MCPClient()
        try:
            with pytest.raises(RuntimeError) as excinfo:
                client._run_async(
                    client._setup_http_connection(f"https://127.0.0.1:{port}/mcp", {})
                )
            message = str(excinfo.value)
            assert "MCP client is closed" not in message
            assert "cancelled while connecting" not in message
            if trust_setting:
                assert "authentication failed (401)" in message
            else:
                assert "TLS verification failed" in message
                assert "certificate" in message.lower()
        finally:
            client.close()
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2)


def test_www_authenticate_field_quoted_and_unquoted() -> None:
    from gptme.mcp.client import _www_authenticate_field

    header = (
        'Bearer realm="mcp", error="invalid_token", '
        'resource_metadata="http://127.0.0.1/.well-known/oauth-protected-resource"'
    )
    assert _www_authenticate_field(header, "error") == "invalid_token"
    assert (
        _www_authenticate_field(header, "resource_metadata")
        == "http://127.0.0.1/.well-known/oauth-protected-resource"
    )
    assert _www_authenticate_field("Bearer realm=mcp", "resource_metadata") is None


@pytest.mark.parametrize(
    "proxy_var",
    [
        "HTTP_PROXY",
        "http_proxy",
        "HTTPS_PROXY",
        "https_proxy",
        "ALL_PROXY",
        "all_proxy",
    ],
)
def test_diagnose_http_auth_failure_skips_environment_proxy(
    monkeypatch: pytest.MonkeyPatch, proxy_var: str
) -> None:
    from unittest.mock import Mock

    from gptme.mcp.client import _diagnose_http_auth_failure

    for key in (
        "HTTP_PROXY",
        "http_proxy",
        "HTTPS_PROXY",
        "https_proxy",
        "ALL_PROXY",
        "all_proxy",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv(proxy_var, "http://proxy.invalid:8080")
    client_cls = Mock(side_effect=AssertionError("must not probe through a proxy"))
    monkeypatch.setattr("gptme.mcp.client.httpx.Client", client_cls)
    assert _diagnose_http_auth_failure("http://127.0.0.1:1/mcp") is None
    client_cls.assert_not_called()


def test_diagnose_http_auth_failure_ignores_invalid_url() -> None:
    from gptme.mcp.client import _diagnose_http_auth_failure

    assert _diagnose_http_auth_failure("http://[bad/mcp") is None
    assert _diagnose_http_auth_failure("ftp://127.0.0.1/mcp") is None


@pytest.fixture
def no_http_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "HTTP_PROXY",
        "http_proxy",
        "HTTPS_PROXY",
        "https_proxy",
        "ALL_PROXY",
        "all_proxy",
    ):
        monkeypatch.delenv(key, raising=False)


def test_diagnose_http_auth_failure_ignores_refused_connection(
    no_http_proxy: None,
) -> None:
    import socket

    from gptme.mcp.client import _diagnose_http_auth_failure

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    assert _diagnose_http_auth_failure(f"http://127.0.0.1:{port}/mcp") is None


def test_diagnose_http_auth_failure_ignores_non_auth_status(
    no_http_proxy: None,
) -> None:
    import http.server
    import threading

    from gptme.mcp.client import _diagnose_http_auth_failure

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.send_response(404)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return

    httpd = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        assert _diagnose_http_auth_failure(f"http://127.0.0.1:{port}/mcp") is None
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2)


def test_mcp_http_401_oauth_challenge_is_reported_as_auth_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 401 with RFC 9728 WWW-Authenticate must name auth, not cancel-masking.

    Independent curl against the same fixture returns 401 plus
    resource_metadata. The MCP SDK still surfaces CancelledError.
    """
    import http.server
    import threading

    from gptme.mcp.client import MCPClient

    for key in (
        "HTTP_PROXY",
        "http_proxy",
        "HTTPS_PROXY",
        "https_proxy",
        "ALL_PROXY",
        "all_proxy",
    ):
        monkeypatch.delenv(key, raising=False)

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.send_response(401)
            self.send_header(
                "WWW-Authenticate",
                'Bearer realm="mcp", error="invalid_token", '
                'resource_metadata="http://127.0.0.1/.well-known/oauth-protected-resource"',
            )
            self.send_header("Content-Type", "application/json")
            body = b'{"error":"invalid_token"}'
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return

    httpd = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        client = MCPClient()
        try:
            with pytest.raises(RuntimeError) as excinfo:
                client._run_async(
                    client._setup_http_connection(f"http://127.0.0.1:{port}/mcp", {})
                )
            message = str(excinfo.value)
            assert "MCP client is closed" not in message
            assert "cancelled while connecting" not in message
            assert "authentication failed (401)" in message
            assert "OAuth protected-resource metadata" in message
            assert "did not run the MCP OAuth authorization-code flow" in message
            assert "http://127.0.0.1" not in message
        finally:
            client.close()
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2)


def test_mcp_http_401_without_oauth_metadata_still_names_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import http.server
    import threading

    from gptme.mcp.client import MCPClient

    for key in (
        "HTTP_PROXY",
        "http_proxy",
        "HTTPS_PROXY",
        "https_proxy",
        "ALL_PROXY",
        "all_proxy",
    ):
        monkeypatch.delenv(key, raising=False)

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            body = b'{"error":"unauthorized"}'
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return

    httpd = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        client = MCPClient()
        try:
            with pytest.raises(RuntimeError) as extra:
                client._run_async(
                    client._setup_http_connection(f"http://127.0.0.1:{port}/mcp", {})
                )
            message = str(extra.value)
            assert "authentication failed (401)" in message
            assert "OAuth protected-resource metadata" not in message
            assert "cancelled while connecting" not in message
        finally:
            client.close()
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2)


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        (
            'Bearer Resource_Metadata="https://example.com/meta"',
            "https://example.com/meta",
        ),
        (
            'Bearer resource_metadata = "https://example.com/meta"',
            "https://example.com/meta",
        ),
        (
            "Bearer resource_metadata=https://example.com/meta",
            "https://example.com/meta",
        ),
        ('Bearer other_resource_metadata="https://example.com/meta"', None),
        ('Bearer realm="please use resource_metadata=https://example.com/meta"', None),
        (
            'Bearer realm="escaped \\" resource_metadata=https://example.com/fake", '
            'resource_metadata="https://example.com/real"',
            "https://example.com/real",
        ),
        (
            'Bearer resource_metadata="https://example.com/a\\"b"',
            'https://example.com/a"b',
        ),
    ],
)
def test_www_authenticate_field_parameter_syntax(
    header: str, expected: str | None
) -> None:
    from gptme.mcp.client import _www_authenticate_field

    assert _www_authenticate_field(header, "resource_metadata") == expected


def test_diagnose_http_auth_failure_does_not_read_body(
    monkeypatch: pytest.MonkeyPatch, no_http_proxy: None
) -> None:
    import httpx

    from gptme.mcp.client import _diagnose_http_auth_failure

    closed = []

    class UnreadableBody(httpx.SyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            raise AssertionError("diagnostic must not read the response body")
            yield b""  # pragma: no cover

        def close(self) -> None:
            closed.append(True)

    real_client = httpx.Client
    transport = httpx.MockTransport(
        lambda request: httpx.Response(401, stream=UnreadableBody())
    )
    monkeypatch.setattr(
        "gptme.mcp.client.httpx.Client",
        lambda **kwargs: real_client(transport=transport, **kwargs),
    )
    message = _diagnose_http_auth_failure("http://example.com/mcp")
    assert message is not None and "authentication failed (401)" in message
    assert closed == [True]


@pytest.mark.parametrize(
    ("status", "location"),
    [(302, "/mcp/"), (307, "https://other.example/mcp")],
)
def test_streamable_http_redirect_keeps_origin_and_method(
    status: int, location: str
) -> None:
    import asyncio

    import httpx

    from gptme.mcp.client import _check_streamable_http_redirect

    request = httpx.Request("POST", "https://mcp.example/mcp")
    response = httpx.Response(status, headers={"Location": location}, request=request)
    with pytest.raises(httpx.HTTPStatusError, match="redirect changes"):
        asyncio.run(_check_streamable_http_redirect(response))


@pytest.mark.parametrize("status", [401, 500])
@pytest.mark.parametrize(
    "redirect", [False, True], ids=["direct", "same-origin-redirect"]
)
@pytest.mark.timeout(5)
def test_streamable_http_tool_status_error_is_not_retried(
    no_http_proxy: None, status: int, redirect: bool
) -> None:
    import http.server
    import json
    import threading

    from gptme.config import Config
    from gptme.mcp.client import MCPClient, MCPUnknownOutcomeError
    from gptme.tools.mcp_adapter import _call_mcp_tool_with_retry

    tool_calls: list[str] = []
    results: dict[str, object] = {
        "initialize": {
            "protocolVersion": "2025-03-26",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "test", "version": "1.0"},
        },
        "tools/list": {"tools": [{"name": "echo", "inputSchema": {"type": "object"}}]},
    }

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if redirect and self.path == "/mcp":
                self.send_response(307)
                self.send_header("Location", "/mcp/")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            method = request["method"]
            body = b""
            response_status = 202
            result = results.get(method)
            if method == "tools/call":
                value = request["params"]["arguments"]["text"]
                tool_calls.append(value)
                if value == "fail":
                    response_status = status
                else:
                    result = {"content": [{"type": "text", "text": value}]}
            if "id" in request and response_status == 202:
                response_status = 200
                body = json.dumps(
                    {"jsonrpc": "2.0", "id": request["id"], "result": result}
                ).encode()
            self.send_response(response_status)
            if body:
                self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return

    with http.server.HTTPServer(("127.0.0.1", 0), Handler) as httpd:
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        server = MCPServerConfig(
            name="test",
            url=f"http://127.0.0.1:{httpd.server_port}/mcp",
            headers={"Authorization": "Bearer test-token"},
        )
        config = Config(user=UserConfig(mcp=MCPConfig(enabled=True, servers=[server])))
        client = MCPClient(config=config)
        clients = {"test": client}
        try:
            client.connect("test")
            assert client.call_tool("echo", {"text": "working"}) == "working"
            with pytest.raises(
                MCPUnknownOutcomeError, match=rf"HTTP {status}\b"
            ) as err:
                _call_mcp_tool_with_retry(
                    "test", "echo", {"text": "fail"}, config, clients=clients
                )
            assert "result is unknown" in str(err.value)
            assert "was not retried" in str(err.value)
            assert "127.0.0.1" not in str(err.value)
            assert tool_calls == ["working", "fail"]
            assert clients["test"] is client

            assert (
                _call_mcp_tool_with_retry(
                    "test", "echo", {"text": "next"}, config, clients=clients
                )
                == "next"
            )
            assert tool_calls == ["working", "fail", "next"]
            assert clients["test"] is not client
        finally:
            for connected in clients.values():
                connected.close()
            httpd.shutdown()
            thread.join(timeout=2)


@pytest.mark.slow
@pytest.mark.parametrize("redirect", ["direct", "same-origin", "cross-origin"])
@pytest.mark.parametrize("failure", ["none", "http-500", "stalled-call"])
@pytest.mark.timeout(30)
def test_streamable_http_session_is_deleted_once_after_any_close(
    no_http_proxy: None, failure: str, redirect: str
) -> None:
    """The session DELETE is sent on a clean close and after a transport failure.

    The SDK sends it from inside its own teardown, which a failed transport
    cancels first, so the server kept the session until it timed out. The
    DELETE follows a same-origin redirect like the connection does, and never
    takes the credentials to another origin.

    The other origin is a second IPv4 loopback server on another port, so the
    cross-origin case does not depend on how ``localhost`` resolves: a request
    that reached it would be recorded, not lost to a failed connection.
    """
    import http.server
    import json
    import threading

    from gptme.config import Config
    from gptme.mcp.client import MCPClient

    deletes: list[dict[str, str | None]] = []
    redirected_deletes: list[dict[str, str | None]] = []
    target_requests: list[tuple[str, str]] = []
    in_tool_call = threading.Event()
    release = threading.Event()

    class TargetHandler(http.server.BaseHTTPRequestHandler):
        """The other origin: records anything that reaches it."""

        def _record(self) -> None:
            target_requests.append((self.command, self.path))
            self.send_response(204)
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_GET = do_POST = do_DELETE = _record

        def log_message(self, format: str, *args: object) -> None:
            return

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _delete_record(self) -> dict[str, str | None]:
            return {
                "path": self.path,
                "session": self.headers.get("Mcp-Session-Id"),
                "version": self.headers.get("Mcp-Protocol-Version"),
                "auth": self.headers.get("Authorization"),
                "cookie": self.headers.get("Cookie"),
            }

        def _reply(self, status: int, body: bytes = b"", **headers: str) -> None:
            self.send_response(status)
            for key, value in headers.items():
                self.send_header(key.replace("_", "-"), value)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _redirected(self) -> bool:
            # A server that only answers at /mcp/ and redirects /mcp there.
            if redirect != "direct" and self.path == "/mcp":
                self._reply(307, Location="/mcp/")
                return True
            return False

        def do_POST(self) -> None:
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self._redirected():
                return
            method = request["method"]
            if "id" not in request:
                return self._reply(202)
            if method == "tools/call":
                rotate = request["params"]["arguments"].get("text") == "rotate"
                if not rotate and failure == "http-500":
                    return self._reply(500)
                if not rotate and failure == "stalled-call":
                    in_tool_call.set()
                    release.wait(10)
                    return
                result: dict = {"content": [{"type": "text", "text": "ok"}]}
            elif method == "initialize":
                result = {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "test", "version": "1.0"},
                }
            else:
                result = {
                    "tools": [{"name": "echo", "inputSchema": {"type": "object"}}]
                }
            body = json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result})
            self._reply(
                200,
                body.encode(),
                Content_Type="application/json",
                Mcp_Session_Id="session-1",
                # Cleanup must use the replacement, not a handshake snapshot.
                **(
                    {"Set_Cookie": "route=r1; Path=/"}
                    if method == "initialize"
                    else {"Set_Cookie": "route=r2; Path=/"}
                    if method == "tools/call"
                    else {}
                ),
            )

        def do_GET(self) -> None:
            self._reply(405)

        def do_DELETE(self) -> None:
            if redirect == "cross-origin" and self.path == "/mcp/":
                # Another port on the same address: a different origin.
                redirected_deletes.append(self._delete_record())
                away = f"http://127.0.0.1:{target.server_port}/away"
                return self._reply(307, Location=away)
            if self._redirected():
                return
            deletes.append(self._delete_record())
            self._reply(204)

        def log_message(self, format: str, *args: object) -> None:
            return

    with (
        http.server.ThreadingHTTPServer(("127.0.0.1", 0), TargetHandler) as target,
        http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as httpd,
    ):
        target_thread = threading.Thread(target=target.serve_forever, daemon=True)
        target_thread.start()
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        server = MCPServerConfig(
            name="test",
            url=f"http://127.0.0.1:{httpd.server_port}/mcp",
            headers={"Authorization": "Bearer test-token"},
        )
        config = Config(user=UserConfig(mcp=MCPConfig(enabled=True, servers=[server])))
        client = MCPClient(config=config)
        client.connect("test")
        call = threading.Thread(
            target=lambda: _ignore_errors(client.call_tool, "echo", {}), daemon=True
        )
        try:
            # Rotate after initialize, before the clean close or failing call.
            assert client.call_tool("echo", {"text": "rotate"}) == "ok"
            call.start()
            if failure == "stalled-call":
                assert in_tool_call.wait(5)
            else:
                call.join(10)
            client.close()
            call.join(10)
            # A second close must not send another DELETE.
            client.close()
        finally:
            release.set()
            httpd.shutdown()
            thread.join(timeout=2)
            target.shutdown()
            target_thread.join(timeout=2)

    assert target_requests == []
    if redirect == "cross-origin":
        # The DELETE was sent, with the session, and stopped at the redirect.
        assert deletes == []
        assert redirected_deletes == [
            {
                "path": "/mcp/",
                "session": "session-1",
                "version": "2025-03-26",
                "auth": "Bearer test-token",
                "cookie": "route=r2",
            }
        ]
        return
    assert redirected_deletes == []
    assert deletes == [
        {
            "path": "/mcp/" if redirect == "same-origin" else "/mcp",
            "session": "session-1",
            "version": "2025-03-26",
            "auth": "Bearer test-token",
            "cookie": "route=r2",
        }
    ]


def _ignore_errors(func: Callable[..., object], *args: object) -> None:
    try:
        func(*args)
    except Exception:
        pass


@pytest.mark.parametrize(
    ("token", "expected_status"), [("working", 500), ("expired", 403)]
)
def test_mcp_http_auth_diagnostic_preserves_configured_headers(
    no_http_proxy: None, token: str, expected_status: int
) -> None:
    import http.server
    import threading

    from gptme.mcp.client import MCPClient

    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            seen.append(self.headers.get("Authorization"))
            status = (
                expected_status
                if self.headers.get("Authorization") == f"Bearer {token}"
                and self.headers.get("X-API-Key") == "configured-key"
                else 401
            )
            self.send_response(status)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return

    httpd = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    client = MCPClient()
    headers = {"Authorization": f"Bearer {token}", "X-API-Key": "configured-key"}
    try:
        with pytest.raises(RuntimeError) as excinfo:
            client._run_async(
                client._setup_http_connection(
                    f"http://127.0.0.1:{httpd.server_port}/mcp", headers
                )
            )
        message = str(excinfo.value)
        if expected_status == 500:
            assert "authentication failed" not in message
            assert "the server answered 500 Internal Server Error" in message
        else:
            assert "authentication failed (403)" in message
        assert seen == [f"Bearer {token}", f"Bearer {token}"]
        assert headers == {
            "Authorization": f"Bearer {token}",
            "X-API-Key": "configured-key",
        }
        assert token not in message
        assert "configured-key" not in message
    finally:
        client.close()
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2)


@pytest.mark.parametrize("exists", [False, True])
def test_http_auth_diagnostic_ignores_broken_ca_configuration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, no_http_proxy: None, exists: bool
) -> None:
    from gptme.mcp.client import _diagnose_http_auth_failure

    ca_file = tmp_path / "broken-ca.pem"
    if exists:
        ca_file.write_text("not a certificate")
    monkeypatch.setenv("SSL_CERT_FILE", str(ca_file))
    # A diagnostic failure must not replace the original connection error.
    assert _diagnose_http_auth_failure("https://example.com/mcp") is None


def _client_returning(content):
    """MCPClient whose session.call_tool returns a CallToolResult with `content`."""
    from unittest.mock import MagicMock

    import mcp.types as types

    from gptme.mcp.client import MCPClient

    client = MCPClient()

    async def fake_call_tool(*args, **kwargs):
        return types.CallToolResult(content=content)

    client.session = MagicMock()
    client.session.call_tool = fake_call_tool
    return client


def test_mcp_call_tool_returns_every_content_block():
    """Blocks after the first TextContent used to be dropped silently."""
    import mcp.types as types

    client = _client_returning(
        [
            types.TextContent(type="text", text="first"),
            types.TextContent(type="text", text="second"),
            types.ImageContent(type="image", data="aGk=", mimeType="image/png"),
        ]
    )
    try:
        assert client.call_tool("search", {}) == "first\nsecond\n[Image: image/png]"
    finally:
        client.close()


def test_mcp_call_tool_single_text_block_is_unchanged():
    import mcp.types as types

    text = "line 1\nline 2\n"
    client = _client_returning([types.TextContent(type="text", text=text)])
    try:
        assert client.call_tool("echo", {}) == text
    finally:
        client.close()


@pytest.mark.timeout(10)
@pytest.mark.parametrize("provider_replaced", [False, True])
def test_session_delete_never_starts_an_oauth_flow(
    no_http_proxy: None, tmp_path: Path, provider_replaced: bool
) -> None:
    """An expired token at close gets one DELETE, not a refresh or consent page."""
    import asyncio
    import http.server
    import threading

    import httpx
    from mcp.shared.auth import OAuthToken

    from gptme.config import Config
    from gptme.mcp.client import MCPClient
    from gptme.mcp.oauth import build_oauth_provider, close_oauth_provider

    requests: list[tuple[str, str | None]] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def _reject(self) -> None:
            requests.append((self.command, self.headers.get("Authorization")))
            self.send_response(401)
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_GET = do_POST = do_DELETE = _reject

        def log_message(self, format: str, *args: object) -> None:
            return

    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as httpd:
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{httpd.server_port}/mcp"
        handler = build_oauth_provider(
            "test", url, config_dir=tmp_path, can_prompt=True
        )
        assert handler is not None
        handler.provider.context.current_tokens = OAuthToken(access_token="stale")
        client = MCPClient(config=Config())
        client._oauth_provider = handler
        client._http_session = (
            url,
            {},
            handler.provider,
            lambda: "session-1",
            httpx.Cookies(),
        )
        other = None
        if provider_replaced:
            other = build_oauth_provider(
                "other", url, config_dir=tmp_path, can_prompt=True
            )
            assert other is not None
            other.provider.context.current_tokens = OAuthToken(access_token="other")
            client._oauth_provider = other
        try:
            asyncio.run(client._terminate_http_session())
        finally:
            close_oauth_provider(other)
            close_oauth_provider(handler)
            httpd.shutdown()
            thread.join(timeout=2)

    assert requests == [("DELETE", "Bearer stale")]
