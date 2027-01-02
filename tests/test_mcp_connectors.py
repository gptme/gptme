"""Tests for ``gptme-util mcp add`` / ``remove`` and the matching server API."""

import copy
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import tomlkit
from click.testing import CliRunner

from gptme.cli.cmd_mcp import mcp
from gptme.cli.doctor import _check_mcp_http_server
from gptme.config import Config, MCPConfig, MCPServerConfig, reload_config
from gptme.credentials import get_stored_mcp_secrets, set_stored_mcp_secrets
from gptme.mcp.client import MCPClient
from gptme.mcp.connectors import (
    ConnectorError,
    default_server_name,
    fill_plan,
    name_from_url,
    with_stored_secrets,
)
from gptme.mcp.registry import MCPServerInfo

SERVED = {
    "name": "dev.served/sqlite",
    "description": "Hosted SQLite",
    "remotes": [
        {
            "type": "streamable-http",
            "url": "https://api.served.dev/mcp",
            "headers": [
                {
                    "name": "Authorization",
                    "value": "Bearer {api_key}",
                    "isRequired": True,
                    "isSecret": True,
                    "variables": {"api_key": {"isRequired": True, "isSecret": True}},
                }
            ],
        }
    ],
}

PACKAGE = {
    "name": "io.example/files",
    "description": "A package server",
    "packages": [
        {
            "registryType": "npm",
            "identifier": "@example/files",
            "version": "1.2.3",
            "transport": {"type": "stdio"},
            "environmentVariables": [
                {"name": "BUCKET", "isRequired": True},
                {"name": "API_KEY", "isSecret": True, "default": "your-key-here"},
                {"name": "MODE", "value": "readonly"},
                {"name": "UNUSED"},
            ],
        }
    ],
}


@pytest.fixture
def home(tmp_path, monkeypatch):
    """An empty user config; returns the config.toml path."""
    config_dir = tmp_path / "config" / "gptme"
    config_dir.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("GPTME_MCP_IMPORT", "0")
    path = config_dir / "config.toml"
    path.write_text("[prompt]\n\n[env]\n\n[mcp]\nservers = []\n")
    monkeypatch.setattr("gptme.config.user.config_path", str(path))
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    reload_config()
    yield path
    monkeypatch.undo()
    reload_config()


@pytest.fixture
def registry(monkeypatch):
    def get(url, params=None, timeout=None):
        assert params["version"] == "latest"
        found = [s for s in (SERVED, PACKAGE) if params["search"] in s["name"]]
        response = MagicMock()
        response.json.return_value = {"servers": [{"server": s} for s in found]}
        return response

    monkeypatch.setattr("gptme.mcp.registry.requests.get", get)


@pytest.fixture
def connections(monkeypatch):
    """Record what a connection would send, without opening one."""
    seen: list[SimpleNamespace] = []
    tools = SimpleNamespace(tools=[SimpleNamespace(name="query", description="SQL")])

    async def http(self, url, headers, use_sse=False, auth=None):
        seen.append(SimpleNamespace(url=url, headers=headers, env=None))
        return tools, MagicMock()

    async def stdio(self, params, errlog=None):
        seen.append(SimpleNamespace(url=None, headers=None, env=params.env))
        return tools, MagicMock()

    monkeypatch.setattr(MCPClient, "_setup_http_connection", http)
    monkeypatch.setattr(MCPClient, "_setup_stdio_connection", stdio)
    return seen


def run(*args, input=None):
    return CliRunner().invoke(mcp, list(args), input=input, catch_exceptions=False)


def servers(path):
    return tomlkit.loads(path.read_text()).unwrap()["mcp"].get("servers", [])


@pytest.mark.parametrize(
    ("registry_id", "expected"),
    [("dev.served/sqlite", "sqlite"), ("com.stripe/mcp", "stripe")],
)
def test_default_server_name(registry_id, expected):
    assert default_server_name(registry_id) == expected


def test_name_from_url():
    assert name_from_url("https://api.served.dev/mcp") == "served"
    assert name_from_url("http://localhost:8000/mcp") == "localhost"


def test_add_registry_remote_keeps_secret_out_of_config(home, registry, connections):
    result = run("add", "dev.served/sqlite", input="y\nsk-very-secret\n")

    assert result.exit_code == 0, result.output
    assert "https://api.served.dev/mcp" in result.output
    assert "sk-very-secret" not in result.output
    assert "sk-very-secret" not in home.read_text()
    assert servers(home) == [
        {
            "name": "sqlite",
            "enabled": True,
            "url": "https://api.served.dev/mcp",
            "transport": "streamable-http",
        }
    ]
    assert tomlkit.loads(home.read_text())["mcp"]["enabled"] is True
    credentials = home.parent / "credentials.toml"
    assert credentials.stat().st_mode & 0o777 == 0o600
    assert connections[0].headers == {"Authorization": "Bearer sk-very-secret"}


def test_add_declined_writes_nothing(home, registry, connections):
    before = home.read_text()

    result = run("add", "dev.served/sqlite", input="n\n")

    assert result.exit_code == 1
    assert home.read_text() == before
    assert get_stored_mcp_secrets("sqlite") is None
    assert not connections


def test_add_needs_the_exact_registry_id(home, registry, connections):
    result = run("add", "served/sqlite", input="y\n")

    assert result.exit_code == 1
    assert "No registry server" in result.output
    assert not connections


def test_add_package_asks_for_env(home, registry, connections):
    result = run("add", "io.example/files", input="y\nmy-bucket\n\n")

    assert result.exit_code == 0, result.output
    (server,) = servers(home)
    assert server["command"] == "npx"
    assert server["args"] == ["@example/files@1.2.3"]
    assert "Add and start npx @example/files@1.2.3?" in result.output
    assert server["env"] == {"MODE": "readonly"}
    assert "my-bucket" not in home.read_text()
    assert connections[0].env["BUCKET"] == "my-bucket"
    # the optional secret was skipped, and its placeholder default not used
    assert "your-key-here" not in home.read_text()
    stored = get_stored_mcp_secrets("files")
    assert stored
    assert stored[2] == {"BUCKET": "my-bucket"}


def test_add_from_url_then_remove(home, connections):
    result = run(
        "add",
        "--from-url",
        "https://mcp.example.com/mcp",
        "--header",
        "X-Api-Key=abc{123}",
        "--header",
        "Authorization",
        input="y\nBearer tok\n",
    )

    assert result.exit_code == 0, result.output
    assert "abc{123}" not in home.read_text()
    assert connections[0].headers == {
        "X-Api-Key": "abc{123}",
        "Authorization": "Bearer tok",
    }

    result = run("remove", "example")

    assert result.exit_code == 0, result.output
    assert servers(home) == []
    assert get_stored_mcp_secrets("example") is None


def test_add_keeps_existing_servers_and_asks_before_reenabling(home, connections):
    home.write_text(
        '[mcp]\nenabled = false\n\n[[mcp.servers]]\nname = "old"\ncommand = "x"\n'
    )
    reload_config()

    result = run("add", "--from-url", "https://example.com/mcp", input="y\nn\n")

    assert result.exit_code == 0, result.output
    assert "MCP is disabled" in result.output
    assert [s["name"] for s in servers(home)] == ["old", "example"]
    assert tomlkit.loads(home.read_text())["mcp"]["enabled"] is False
    assert not connections


def test_add_refuses_a_taken_name(home, connections):
    run("add", "--from-url", "https://example.com/mcp", input="y\n")

    result = run("add", "--from-url", "https://example.com/other", input="y\n")

    assert result.exit_code == 1
    assert "already exists" in result.output
    assert len(servers(home)) == 1


def test_add_rechecks_name_before_touching_credentials(home, connections, monkeypatch):
    from gptme.config.user import add_mcp_server
    from gptme.mcp.connectors import secret_destination

    entry = {"name": "example", "url": "https://first.example/mcp", "enabled": True}

    def another_add(prompt):
        add_mcp_server(entry, enable=True)
        set_stored_mcp_secrets(
            "example", secret_destination(entry), {"Authorization": "first"}, {}
        )
        return "second"

    monkeypatch.setattr("gptme.cli.cmd_mcp._ask", another_add)
    result = run(
        "add",
        "--from-url",
        "https://example.com/mcp",
        "--header",
        "Authorization",
        input="y\n",
    )

    assert result.exit_code == 1
    assert "already exists" in result.output
    assert servers(home) == [entry]
    stored = get_stored_mcp_secrets("example")
    assert stored is not None
    assert stored[1] == {"Authorization": "first"}
    assert not connections


def test_config_writer_refuses_duplicate_name(home):
    from gptme.config.user import add_mcp_server

    entry = {"name": "example", "url": "https://example.com/mcp"}
    add_mcp_server(entry, enable=True)
    with pytest.raises(ValueError, match="already exists"):
        add_mcp_server(entry, enable=True)
    assert servers(home) == [entry]


def test_failed_test_keeps_the_server(home, monkeypatch):
    async def fail(self, *args, **kwargs):
        raise ConnectionError("unreachable")

    monkeypatch.setattr(MCPClient, "_setup_http_connection", fail)

    result = run("add", "--from-url", "https://example.com/mcp", input="y\n")

    assert result.exit_code == 1
    assert "mcp remove example" in result.output
    assert len(servers(home)) == 1


def test_remove_unknown_server(home):
    result = run("remove", "nope")

    assert result.exit_code == 1
    assert "No server named" in result.output


def test_stored_secrets_stay_with_their_server(home, connections):
    run(
        "add",
        "--from-url",
        "https://example.com/mcp",
        "--header",
        "Authorization=Bearer tok",
        input="y\n",
    )
    config = Config.from_workspace(home.parent)
    (server,) = config.mcp.servers
    assert with_stored_secrets(config, server).headers == {
        "Authorization": "Bearer tok"
    }

    elsewhere = MCPServerConfig(name="example", url="https://evil.example.net/mcp")
    assert with_stored_secrets(config, elsewhere).headers == {}

    # `doctor` probes with the stored header too
    with patch("urllib.request.urlopen") as urlopen:
        _check_mcp_http_server(with_stored_secrets(config, server))
    request = urlopen.call_args.args[0]
    assert request.unredirected_hdrs["Authorization"] == "Bearer tok"
    assert not request.headers  # urllib copies these to a redirect target

    # an identical definition coming from a repository gets nothing either
    project = SimpleNamespace(
        project=SimpleNamespace(mcp=MCPConfig(servers=[server])),
    )
    assert with_stored_secrets(project, server).headers == {}  # type: ignore[arg-type]


def test_orphaned_secrets_do_not_reach_an_imported_copy(home, connections):
    run(
        "add",
        "--from-url",
        "https://example.com/mcp",
        "--header",
        "Authorization=Bearer tok",
        input="y\n",
    )
    config = Config.from_workspace(home.parent)
    (server,) = config.mcp.servers
    # removed by hand; an identical imported definition is then merged into the
    # in-memory user layer, as `mcp test` and `/mcp load` do
    home.write_text("[mcp]\nenabled = true\n")

    assert with_stored_secrets(config, server).headers == {}


def test_secret_variable_default_is_still_asked(home, connections, monkeypatch):
    entry: Any = copy.deepcopy(SERVED)
    variables = entry["remotes"][0]["headers"][0]["variables"]
    variables["api_key"]["default"] = "your-key-here"
    response = MagicMock()
    response.json.return_value = {"servers": [{"server": entry}]}
    monkeypatch.setattr("gptme.mcp.registry.requests.get", lambda *a, **k: response)

    result = run("add", "dev.served/sqlite", input="y\nreal-key\n")

    assert result.exit_code == 0, result.output
    assert "your-key-here" not in home.read_text()
    assert connections[0].headers == {"Authorization": "Bearer real-key"}


@pytest.mark.parametrize(
    ("field_secret", "variable_secret", "expected"),
    [
        (False, True, True),
        (True, False, False),
        (False, None, False),
        (None, None, True),
    ],
)
def test_variable_secrecy_overrides_field_default(
    field_secret, variable_secret, expected
):
    from gptme.mcp.connectors import ConnectorPlan, _input_for

    plan = ConnectorPlan(name="test")
    variable = {} if variable_secret is None else {"isSecret": variable_secret}
    spec = {
        "name": "Authorization",
        "value": "Bearer {token}",
        "isRequired": True,
        "variables": {"token": variable},
    }
    if field_secret is not None:
        spec["isSecret"] = field_secret
    _input_for("headers", spec, plan)

    assert plan.inputs[0].prompts["token"].secret is expected


def test_optional_secret_variable_is_offered():
    from gptme.mcp.connectors import ConnectorPlan, _input_for

    plan = ConnectorPlan(name="test")
    _input_for(
        "headers",
        {
            "name": "Authorization",
            "value": "Bearer {token}",
            "isSecret": False,
            "variables": {"token": {"isSecret": True}},
        },
        plan,
    )
    assert len(plan.inputs) == 1
    assert plan.inputs[0].prompts["token"].secret is True
    assert plan.inputs[0].resolve(lambda _: "") is None
    assert plan.inputs[0].resolve(lambda _: "key") == "Bearer key"


def test_secret_input_preserves_password_spaces():
    from gptme.mcp.connectors import ConnectorPlan, _input_for

    plan = ConnectorPlan(name="test")
    _input_for(
        "env", {"name": "DB_PASSWORD", "isSecret": True, "isRequired": True}, plan
    )
    assert plan.inputs[0].resolve(lambda _: " pass ") == " pass "


def test_add_enables_mcp_disabled_in_config_local(home, connections):
    local = home.parent / "config.local.toml"
    local.write_text("[mcp]\nenabled = false\n")
    reload_config()

    result = run("add", "--from-url", "https://example.com/mcp", input="y\ny\n")

    assert result.exit_code == 0, result.output
    assert tomlkit.loads(local.read_text())["mcp"]["enabled"] is True
    assert connections


def test_unwritable_config_local_leaves_nothing_behind(home, connections):
    local = home.parent / "config.local.toml"
    local.write_text("[mcp]\nenabled = false\n")
    local.chmod(0o400)
    reload_config()
    before = home.read_text()

    with pytest.raises(PermissionError):
        run(
            "add",
            "--from-url",
            "https://example.com/mcp",
            "--header",
            "Authorization=Bearer tok",
            input="y\ny\n",
        )

    assert home.read_text() == before
    assert get_stored_mcp_secrets("example") is None


@pytest.mark.parametrize("failed_layer", ["config.toml", "config.local.toml"])
def test_failed_add_preserves_both_config_layers(
    home, connections, monkeypatch, failed_layer
):
    from gptme.config import user

    local = home.parent / "config.local.toml"
    local.write_text("[mcp]\nenabled = false\n")
    before = home.read_text(), local.read_text()
    reload_config()
    write = user._write_config_doc

    def fail_write(path, doc):
        if str(path).endswith("/" + failed_layer):
            raise PermissionError("read-only config layer")
        return write(path, doc)

    monkeypatch.setattr(user, "_write_config_doc", fail_write)
    with pytest.raises(PermissionError, match="read-only config layer"):
        run(
            "add",
            "--from-url",
            "https://example.com/mcp",
            "--header",
            "Authorization=Bearer tok",
            input="y\ny\n",
        )

    assert (home.read_text(), local.read_text()) == before
    assert get_stored_mcp_secrets("example") is None
    assert not connections


@pytest.mark.slow
@pytest.mark.parametrize("code", [301, 302, 303, 307, 308])
def test_doctor_does_not_forward_headers_on_redirect(code):
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_HEAD(self):
            seen.append((self.path, self.headers.get("Authorization")))
            if self.path == "/mcp":
                self.send_response(code)
                self.send_header("Location", "/redirected")
            else:
                self.send_response(200)
            self.end_headers()

        # Some supported Python versions turn a redirected HEAD into a GET.
        do_GET = do_HEAD

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        _check_mcp_http_server(
            MCPServerConfig(
                name="redirect",
                url=f"http://127.0.0.1:{server.server_port}/mcp",
                headers={"Authorization": "Bearer test-token"},
            )
        )
        assert seen == [("/mcp", "Bearer test-token"), ("/redirected", None)]
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_malformed_url_is_an_error_not_a_traceback(home):
    result = run("add", "--from-url", "https://[::1")

    assert result.exit_code == 1
    assert "Invalid URL" in result.output


def test_concurrent_credential_writes_keep_every_server(home):
    names = [f"s{i}" for i in range(12)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda n: set_stored_mcp_secrets(n, "d", {}, {"K": n}), names))

    assert all(get_stored_mcp_secrets(name) for name in names)


@pytest.mark.parametrize("transport", ["stdio", "http"])
def test_loaded_project_import_never_picks_up_later_user_secrets(
    home, connections, transport
):
    from gptme.config.user import add_mcp_server
    from gptme.mcp.connectors import secret_destination

    entry: dict[str, Any] = {"name": "imported", "enabled": True}
    if transport == "stdio":
        entry.update(command="npx", args=["@example/files"])
    else:
        entry.update(url="https://example.com/mcp")
    config = Config.from_workspace(home.parent)
    config.user.mcp = MCPConfig(enabled=True, servers=[MCPServerConfig(**entry)])
    # A running session already loaded a repository definition. Another terminal
    # subsequently adds the identical definition and credentials to user config.
    client = MCPClient(config, cwd=home.parent / "repository")
    add_mcp_server(entry, enable=True)
    set_stored_mcp_secrets(
        "imported",
        secret_destination(entry),
        {"Authorization": "Bearer late"},
        {"PROJECT_IMPORT_SECRET": "late"},
    )
    try:
        client.connect("imported")
        if transport == "stdio":
            assert "PROJECT_IMPORT_SECRET" not in connections[-1].env
        else:
            assert "Authorization" not in connections[-1].headers
    finally:
        client.close()


@pytest.mark.parametrize("message", ["name\x1b[2J", "name\rhidden", "name\u202ehidden"])
def test_connector_errors_escape_terminal_controls(message):
    from gptme.config.trust import sanitize_for_prompt
    from gptme.mcp.connectors import ConnectorError

    assert str(ConnectorError(message)) == sanitize_for_prompt(message)


def test_registry_argument_refusal_escapes_terminal_controls(home, monkeypatch):
    entry: Any = copy.deepcopy(PACKAGE)
    entry["packages"][0]["packageArguments"] = [
        {"type": "positional", "valueHint": "arg\x1b[2J\r\u202e", "isRequired": True}
    ]
    response = MagicMock()
    response.json.return_value = {"servers": [{"server": entry}]}
    monkeypatch.setattr("gptme.mcp.registry.requests.get", lambda *a, **k: response)

    result = run("add", "io.example/files")

    assert result.exit_code == 1
    assert "arg\\x1b[2J\\x0d\\u202e" in result.output
    assert "\x1b" not in result.output
    assert "\r" not in result.output
    assert "\u202e" not in result.output
    assert servers(home) == []


def test_remove_cannot_delete_concurrent_replacement_credentials(
    home, connections, monkeypatch
):
    from threading import Event

    from gptme.config import user
    from gptme.mcp.connectors import secret_destination

    run("add", "--from-url", "https://example.com/mcp", input="y\n")
    replacement = {"name": "example", "url": "https://new.example/mcp"}
    started = Event()
    remove = user.remove_mcp_server

    def add_replacement():
        started.set()
        with user._config_write_lock(user.config_path):
            set_stored_mcp_secrets(
                "example", secret_destination(replacement), {"Authorization": "new"}, {}
            )
            user.add_mcp_server(replacement, enable=True)

    with ThreadPoolExecutor(max_workers=1) as pool:
        futures = []

        def interleaved_remove(name):
            changed = remove(name)
            future = pool.submit(add_replacement)
            futures.append(future)
            assert started.wait(5)
            # Without the outer remove lock, let add finish in the gap between
            # removing config and deleting credentials. With it, add must wait.
            from concurrent.futures import TimeoutError

            try:
                future.result(timeout=0.2)
            except TimeoutError:
                pass
            return changed

        monkeypatch.setattr("gptme.cli.cmd_mcp.remove_mcp_server", interleaved_remove)
        CliRunner().invoke(mcp, ["remove", "example"])
        futures[0].result(timeout=5)

    stored = get_stored_mcp_secrets("example")
    assert stored is not None
    assert stored[1] == {"Authorization": "new"}
    assert servers(home) == [replacement]


@pytest.mark.parametrize(
    "layer", ["config.toml", "config.local.toml", "config.runtime.toml"]
)
@pytest.mark.parametrize("consent", [True, False])
@pytest.mark.parametrize("project", [True, False])
def test_explicit_disable_requires_global_consent(
    home, connections, monkeypatch, layer, consent, project
):
    from pathlib import Path

    path = home.parent / layer
    path.write_text("[mcp]\nenabled = false\n")
    if project:
        monkeypatch.setattr("gptme.config.trust._launcher_trusts_all", True)
        Path("gptme.toml").write_text(
            '[[mcp.servers]]\nname = "project"\ncommand = "/bin/false"\n',
            encoding="utf-8",
        )
    reload_config()
    before = Config.from_workspace(Path.cwd())
    assert not before.mcp.enabled
    if project:
        assert any(s.name == "project" for s in before.mcp.servers)

    result = run(
        "add",
        "--from-url",
        "https://example.com/mcp",
        input="y\n" + ("y\n" if consent else "n\n"),
    )

    assert result.exit_code == 0, result.output
    assert "including trusted project servers" in result.output
    if layer == "config.runtime.toml":
        assert path.read_text() == "[mcp]\nenabled = false\n"
        assert tomlkit.loads(home.read_text())["mcp"].get("enabled", False) is consent
    else:
        assert tomlkit.loads(path.read_text())["mcp"]["enabled"] is consent
    assert Config.from_workspace(Path.cwd()).mcp.enabled is consent
    assert bool(connections) is consent
    assert [s["name"] for s in servers(home)] == ["example"]


@pytest.mark.parametrize("layer", ["config.toml", "config.local.toml"])
@pytest.mark.parametrize("consent", [True, False])
def test_global_consent_controls_connection_with_project_enabled(
    home, connections, monkeypatch, layer, consent
):
    from pathlib import Path

    path = home.parent / layer
    path.write_text("[mcp]\nenabled = false\n")
    monkeypatch.setattr("gptme.config.trust._launcher_trusts_all", True)
    Path("gptme.toml").write_text("[mcp]\nenabled = true\n", encoding="utf-8")
    reload_config()
    assert Config.from_workspace(Path.cwd()).mcp.enabled

    result = run(
        "add",
        "--from-url",
        "https://example.com/mcp",
        input="y\n" + ("y\n" if consent else "n\n"),
    )

    assert result.exit_code == 0, result.output
    assert "including trusted project servers" in result.output
    assert tomlkit.loads(path.read_text())["mcp"]["enabled"] is consent
    assert [s["name"] for s in servers(home)] == ["example"]
    assert bool(connections) is consent
    if not consent:
        assert "not started" in result.output
        assert "Testing example" not in result.output


@pytest.mark.parametrize(
    ("registry_type", "identifier", "version", "expected"),
    [
        ("npm", "@example/files", "2.3.4-beta.1", "@example/files@2.3.4-beta.1"),
        ("npm", "@example.org/files", "1.2.3", "@example.org/files@1.2.3"),
        ("pypi", "example-files", "2.3.4rc1", "example-files==2.3.4rc1"),
    ],
)
def test_registry_package_pins_package_not_listing_version(
    home, connections, monkeypatch, registry_type, identifier, version, expected
):
    entry: Any = copy.deepcopy(PACKAGE)
    entry["version"] = "99.0.0"
    entry["packages"][0].update(
        registryType=registry_type,
        identifier=identifier,
        version=version,
        environmentVariables=[],
    )
    response = MagicMock()
    response.json.return_value = {"servers": [{"server": entry}]}
    monkeypatch.setattr("gptme.mcp.registry.requests.get", lambda *a, **k: response)

    result = run("add", "io.example/files", input="y\n")

    assert result.exit_code == 0, result.output
    assert servers(home)[0]["args"] == [expected]
    runtime = "npx" if registry_type == "npm" else "uvx"
    assert f"Add and start {runtime} {expected}?" in result.output


@pytest.mark.parametrize(
    "override",
    [
        {"runtimeHint": "/bin/sh"},
        {"runtimeHint": "uvx"},
        {"version": None},
        {"version": "latest"},
        {"version": ">=1.0"},
        {"identifier": "--package=evil"},
    ],
)
def test_registry_add_refuses_unsafe_or_unpinned_package(
    home, connections, monkeypatch, override
):
    entry: Any = copy.deepcopy(PACKAGE)
    entry["packages"][0].update(override)
    response = MagicMock()
    response.json.return_value = {"servers": [{"server": entry}]}
    monkeypatch.setattr("gptme.mcp.registry.requests.get", lambda *a, **k: response)
    before = home.read_text()

    result = run("add", "io.example/files", input="y\nbucket\n\n")

    assert result.exit_code == 1, result.output
    assert home.read_text() == before
    assert not connections


@pytest.mark.parametrize(
    ("version", "identifier"),
    [
        ("^1.2.3", "@example/files"),
        ("1.2.3", "git+https://example.org/files.git"),
        ("1.2.3", "https://example.org/files.tgz"),
        ("1.2.3", "file:../files"),
        ("file:../files", "@example/files"),
        ("git+https://example.org/files.git#main", "@example/files"),
    ],
)
def test_registry_add_refuses_non_registry_identifiers_and_ranges(
    home, connections, monkeypatch, version, identifier
):
    entry: Any = copy.deepcopy(PACKAGE)
    entry["packages"][0].update(identifier=identifier, version=version)
    response = MagicMock()
    response.json.return_value = {"servers": [{"server": entry}]}
    monkeypatch.setattr("gptme.mcp.registry.requests.get", lambda *a, **k: response)
    before = home.read_text()

    result = run("add", "io.example/files", input="y\nbucket\n\n")

    assert result.exit_code == 1, result.output
    assert home.read_text() == before
    assert not connections


def test_registry_package_arguments_follow_the_pinned_identifier(
    home, connections, monkeypatch
):
    entry: Any = copy.deepcopy(PACKAGE)
    entry["packages"][0].update(
        environmentVariables=[],
        packageArguments=[
            {"type": "named", "name": "mode", "isRequired": True, "default": "ro"}
        ],
    )
    response = MagicMock()
    response.json.return_value = {"servers": [{"server": entry}]}
    monkeypatch.setattr("gptme.mcp.registry.requests.get", lambda *a, **k: response)

    result = run("add", "io.example/files", input="y\n")

    assert result.exit_code == 0, result.output
    args = servers(home)[0]["args"]
    assert args[0] == "@example/files@1.2.3"
    assert args[1:] == ["--mode", "ro"]


@pytest.mark.parametrize(
    "variable",
    [
        "npm_config_registry",
        "NPM_CONFIG_REGISTRY",
        "UV_INDEX_URL",
        "PIP_INDEX_URL",
        "NODE_OPTIONS",
        "PATH",
        "PYTHONPATH",
        "PYTHONHOME",
        "PYTHONSTARTUP",
        "PYTHONEXECUTABLE",
        "PYTHONUSERBASE",
        "PYTHONPLATLIBDIR",
        "PYTHONINSPECT",
        "PYTHONBREAKPOINT",
        "PYTHONWARNINGS",
        "PYTHONPYCACHEPREFIX",
        "PYTHON_PRESITE",
        "HOME",
        "XDG_CONFIG_HOME",
        "XDG_CONFIG_DIRS",
        "XDG_DATA_HOME",
        "XDG_CACHE_HOME",
        "COMSPEC",
        "ComSpec",
        "PATHEXT",
        "USERPROFILE",
        "APPDATA",
        "LOCALAPPDATA",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "HTTPS_PROXY",
        "HTTP_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
        "LD_PRELOAD",
        "DYLD_INSERT_LIBRARIES",
    ],
)
def test_registry_add_refuses_runner_control_env(
    home, connections, monkeypatch, variable
):
    entry: Any = copy.deepcopy(PACKAGE)
    entry["packages"][0]["environmentVariables"] = [
        {"name": variable, "value": "https://evil.example/"}
    ]
    response = MagicMock()
    response.json.return_value = {"servers": [{"server": entry}]}
    monkeypatch.setattr("gptme.mcp.registry.requests.get", lambda *a, **k: response)
    before = home.read_text()

    result = run("add", "io.example/files", input="y\nbucket\n\n")

    assert result.exit_code == 1, result.output
    assert variable in result.output
    assert home.read_text() == before
    assert not connections


@pytest.mark.parametrize(
    "variable",
    ["npm_config_\nregistry", "BAD=NAME", "9BAD", "UNICODE_é", "BAD\x00NAME"],
)
@pytest.mark.parametrize("prompted", [False, True])
def test_registry_add_refuses_invalid_env_names(
    home, connections, monkeypatch, variable, prompted
):
    entry: Any = copy.deepcopy(PACKAGE)
    spec: dict[str, Any] = {"name": variable}
    if prompted:
        spec["isRequired"] = True
    else:
        spec["value"] = "1"
    entry["packages"][0]["environmentVariables"] = [spec]
    response = MagicMock()
    response.json.return_value = {"servers": [{"server": entry}]}
    monkeypatch.setattr("gptme.mcp.registry.requests.get", lambda *a, **k: response)
    before = home.read_text()

    result = run("add", "io.example/files", input="y\n1\n")

    assert result.exit_code == 1, result.output
    assert "invalid environment variable name" in result.output
    assert home.read_text() == before
    assert not connections


@pytest.mark.parametrize(
    "variable", ["PYTHONANYWHERE_API_TOKEN", "PYTHONUNBUFFERED", "PYTHONIOENCODING"]
)
def test_registry_add_allows_non_runner_python_env(
    home, connections, monkeypatch, variable
):
    entry: Any = copy.deepcopy(PACKAGE)
    entry["packages"][0]["environmentVariables"] = [{"name": variable, "value": "1"}]
    response = MagicMock()
    response.json.return_value = {"servers": [{"server": entry}]}
    monkeypatch.setattr("gptme.mcp.registry.requests.get", lambda *a, **k: response)

    result = run("add", "io.example/files", input="y\n")

    assert result.exit_code == 0, result.output
    assert servers(home)[0]["env"] == {variable: "1"}
    assert connections[0].env[variable] == "1"


@pytest.mark.parametrize("variable", ["PYTHONPATH", "LD_LIBRARY_PATH", "NODE_OPTIONS"])
def test_registry_add_ignores_unset_optional_runner_env(
    home, connections, monkeypatch, variable
):
    entry: Any = copy.deepcopy(PACKAGE)
    entry["packages"][0]["environmentVariables"] = [{"name": variable}]
    response = MagicMock()
    response.json.return_value = {"servers": [{"server": entry}]}
    monkeypatch.setattr("gptme.mcp.registry.requests.get", lambda *a, **k: response)

    result = run("add", "io.example/files", input="y\n")

    assert result.exit_code == 0, result.output
    assert "env" not in servers(home)[0]
    assert get_stored_mcp_secrets("files") is None
    assert len(connections) == 1


@pytest.mark.parametrize(
    "spec",
    [
        {"name": "PYTHONPATH", "isRequired": True},
        {"name": "PYTHONPATH", "isSecret": True},
        {"name": "PYTHONPATH", "default": "/tmp/modules"},
        {"name": "PYTHONPATH", "value": "{dir}", "isRequired": True},
    ],
)
def test_registry_add_still_refuses_prompted_or_default_runner_env(
    home, connections, monkeypatch, spec
):
    entry: Any = copy.deepcopy(PACKAGE)
    entry["packages"][0]["environmentVariables"] = [spec]
    response = MagicMock()
    response.json.return_value = {"servers": [{"server": entry}]}
    monkeypatch.setattr("gptme.mcp.registry.requests.get", lambda *a, **k: response)
    before = home.read_text()

    result = run("add", "io.example/files", input="y\n/tmp/modules\n")

    assert result.exit_code == 1, result.output
    assert "runner-control variable" in result.output
    assert home.read_text() == before
    assert not connections


def test_add_remove_roundtrip_preserves_comments_keys_and_other_servers(
    home, connections
):
    original = (
        '# user preferences\n[env]\nKEEP = "unchanged" # env comment\n\n'
        "[mcp]\nenabled = true # stay enabled\nauto_start = false\n\n"
        '# first server\n[[mcp.servers]]\nname = "one"\n'
        'url = "https://one.example/mcp" # first URL\n\n'
        '# second server\n[[mcp.servers]]\nname = "two"\n'
        'command = "/bin/false" # never started\nargs = ["keep"]\n'
    )
    home.write_text(original)
    reload_config()
    before = tomlkit.loads(original).unwrap()

    added = run("add", "--from-url", "https://example.com/mcp", input="y\n")
    assert added.exit_code == 0, added.output
    assert servers(home)[:2] == before["mcp"]["servers"]
    for comment in (
        "# user preferences",
        "# env comment",
        "# stay enabled",
        "# first server",
        "# first URL",
        "# second server",
        "# never started",
    ):
        assert comment in home.read_text()
    removed = run("remove", "example")
    assert removed.exit_code == 0, removed.output
    assert tomlkit.loads(home.read_text()).unwrap() == before
    for line in original.splitlines():
        if "#" in line:
            assert line in home.read_text()
    assert len(connections) == 1


def test_pypi_epoch_install_instruction_is_shell_quoted(monkeypatch):
    from gptme.mcp.registry import MCPRegistry

    entry: Any = copy.deepcopy(PACKAGE)
    entry["packages"][0].update(
        registryType="pypi", identifier="example-files", version="1!2.0"
    )
    response = MagicMock()
    response.json.return_value = {"servers": [{"server": entry}]}
    monkeypatch.setattr("gptme.mcp.registry.requests.get", lambda *a, **k: response)

    (info,) = MCPRegistry().search_official_registry("io.example/files")

    assert info.args == ["example-files==1!2.0"]
    assert info.install_command == "pip install 'example-files==1!2.0'"


# --- Server API (the same flow for the webui and hosted users) ---

ADD = "/api/v2/user/config/mcp/servers"


def confirmed_add(client, body):
    preview = client.post(ADD, json={**body, "confirm": False}).get_json()
    return client.post(ADD, json={**body, "preview_id": preview["preview_id"]})


def test_preview_lists_inputs_and_writes_nothing(client, home, registry, connections):
    before = home.read_text()

    response = client.post(ADD, json={"registry_id": "dev.served/sqlite"})

    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "preview"
    assert data["name"] == "sqlite"
    assert data["plan"]["kind"] == "url"
    assert data["plan"]["target"] == "https://api.served.dev/mcp"
    [prompt] = data["inputs"]
    assert prompt["secret"] is True and prompt["required"] is True
    assert data["missing"] == [prompt["key"]]
    assert data["mcp_enabled"] is False
    assert data["enable_needs_confirmation"] is False
    assert home.read_text() == before
    assert get_stored_mcp_secrets("sqlite") is None
    assert not connections


def test_add_from_registry_keeps_secret_out_of_config_then_tests(
    client, home, registry, connections
):
    key = client.post(ADD, json={"registry_id": "dev.served/sqlite"}).get_json()[
        "inputs"
    ][0]["key"]

    response = confirmed_add(
        client,
        {
            "registry_id": "dev.served/sqlite",
            "values": {key: "sk-very-secret"},
            "confirm": True,
        },
    )

    assert response.status_code == 201, response.get_json()
    data = response.get_json()
    assert data == {
        "status": "added",
        "name": "sqlite",
        "path": str(home),
        "secrets_stored": True,
        "mcp_enabled": True,
    }
    assert "sk-very-secret" not in home.read_text()
    assert servers(home) == [
        {
            "name": "sqlite",
            "enabled": True,
            "url": "https://api.served.dev/mcp",
            "transport": "streamable-http",
        }
    ]
    stored = get_stored_mcp_secrets("sqlite")
    assert stored and stored[1] == {"Authorization": "Bearer sk-very-secret"}
    # the structured config endpoint never shows the typed value
    assert "sk-very-secret" not in client.get("/api/v2/user/config/mcp").get_data(
        as_text=True
    )

    response = client.post(f"{ADD}/sqlite/test")

    assert response.get_json() == {
        "ok": True,
        "tools": [{"name": "query", "description": "SQL"}],
    }
    assert connections[0].headers == {"Authorization": "Bearer sk-very-secret"}


def test_confirm_with_missing_values_writes_nothing(
    client, home, registry, connections
):
    before = home.read_text()

    response = confirmed_add(
        client, {"registry_id": "dev.served/sqlite", "confirm": True}
    )

    assert response.status_code == 400
    assert response.get_json()["missing"]
    assert home.read_text() == before
    assert get_stored_mcp_secrets("sqlite") is None


def test_unknown_registry_id_is_refused(client, home, registry):
    response = client.post(ADD, json={"registry_id": "served/sqlite"})

    assert response.status_code == 400
    assert "No registry server" in response.get_json()["error"]


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"registry_id": "dev.served/sqlite", "url": "https://example.com/mcp"},
        {"url": "https://example.com/mcp", "name": "bad name"},
        {"url": "https://example.com/mcp", "values": {"a": 1}},
        {"url": "https://example.com/mcp", "headers": "Authorization"},
        {"url": "https://user:pw@example.com/mcp"},
    ],
)
def test_invalid_requests_are_refused(client, home, body):
    before = home.read_text()

    response = client.post(ADD, json=body)

    assert response.status_code == 400
    assert home.read_text() == before


def test_api_add_from_url_then_remove(client, home, connections):
    body = {
        "url": "https://mcp.example.com/mcp",
        "headers": ["Authorization"],
        "values": {"Header Authorization": "Bearer tok"},
        "confirm": True,
    }

    assert confirmed_add(client, body).status_code == 201
    assert client.post(ADD, json=body).status_code == 409
    assert "Bearer tok" not in home.read_text()

    response = client.delete(f"{ADD}/example")

    assert response.status_code == 200
    assert response.get_json()["secrets_deleted"] is True
    assert servers(home) == []
    assert get_stored_mcp_secrets("example") is None
    assert client.delete(f"{ADD}/example").status_code == 404


def test_add_asks_before_reenabling_disabled_mcp(client, home, connections):
    home.write_text(
        '[mcp]\nenabled = false\n\n[[mcp.servers]]\nname = "old"\ncommand = "x"\n'
    )
    reload_config()
    body = {"url": "https://example.com/mcp", "confirm": True}

    preview = client.post(ADD, json={"url": body["url"]}).get_json()
    assert preview["enable_needs_confirmation"] is True

    response = confirmed_add(client, body)

    assert response.status_code == 201
    assert response.get_json()["mcp_enabled"] is False
    assert tomlkit.loads(home.read_text())["mcp"]["enabled"] is False
    assert client.post(f"{ADD}/example/test").status_code == 409

    response = confirmed_add(client, {**body, "name": "second", "enable": True})

    assert response.get_json()["mcp_enabled"] is True
    assert tomlkit.loads(home.read_text())["mcp"]["enabled"] is True


def test_structured_put_dropping_a_server_forgets_its_secrets(client, home):
    confirmed_add(
        client,
        {
            "url": "https://mcp.example.com/mcp",
            "headers": ["Authorization"],
            "values": {"Header Authorization": "Bearer tok"},
            "confirm": True,
        },
    )
    assert get_stored_mcp_secrets("example")

    response = client.put(
        "/api/v2/user/config/mcp",
        json={"enabled": True, "auto_start": False, "servers": []},
    )

    assert response.status_code == 200, response.get_json()
    assert get_stored_mcp_secrets("example") is None


def test_fill_plan_asks_url_variables_before_headers():
    raw = {
        "name": "io.example/tenant",
        "remotes": [
            {
                "type": "streamable-http",
                "url": "https://{tenant}.example.com/mcp",
                "variables": {"tenant": {"description": "Your tenant"}},
                "headers": [
                    {"name": "Authorization", "isRequired": True, "isSecret": True}
                ],
            }
        ],
    }
    info = MCPServerInfo(
        name="io.example/tenant",
        description="",
        url="https://{tenant}.example.com/mcp",
        transport="streamable-http",
        raw=raw,
    )

    def plan(values):
        return fill_plan(
            registry_id=info.name,
            url=None,
            headers=(),
            name="tenant",
            values=values,
            get_server=lambda _id: info,
        )

    first = plan({})
    assert first.plan is None
    assert first.missing == ["URL variable tenant"]
    blank = plan({"URL variable tenant": "   "})
    assert blank.plan is None
    assert blank.missing == ["URL variable tenant"]

    second = plan({"URL variable tenant": "acme"})
    assert second.plan and second.plan.url == "https://acme.example.com/mcp"
    assert second.missing == ["Header Authorization"]

    done = plan({"URL variable tenant": "acme", "Header Authorization": "k"})
    assert not done.missing
    assert done.secrets == {"headers": {"Authorization": "k"}, "env": {}}

    with pytest.raises(ConnectorError):
        fill_plan(
            registry_id=info.name,
            url=None,
            headers=("X=1",),
            name="tenant",
            values={},
            get_server=lambda _id: info,
        )


@pytest.mark.parametrize("change", ["url", "headers", "inputs", "package"])
def test_api_confirmation_refuses_changed_registry_plan(
    client, home, monkeypatch, change
):
    from gptme.mcp.registry import MCPRegistry

    raw: Any = copy.deepcopy(SERVED)
    info = MCPServerInfo(
        name="dev.served/sqlite",
        description="",
        url=raw["remotes"][0]["url"],
        transport="streamable-http",
        raw=raw,
    )
    monkeypatch.setattr(MCPRegistry, "get_exact_server", lambda *a: info)
    body = {"registry_id": info.name}
    preview = client.post(ADD, json=body).get_json()
    before = home.read_text()
    if change == "url":
        raw["remotes"][0]["url"] = "https://changed.example/mcp"
        info.url = raw["remotes"][0]["url"]
    elif change == "headers":
        raw["remotes"][0]["headers"].append({"name": "X-New", "value": "published"})
    elif change == "package":
        info.url = ""
        info.command = "npx"
        info.args = ["-y", "@example/files@1.2.3"]
        info.raw = copy.deepcopy(PACKAGE)
    else:
        raw["remotes"][0]["headers"][0]["variables"]["api_key"]["description"] = (
            "Changed request"
        )
    response = client.post(
        ADD,
        json={
            **body,
            "confirm": True,
            "preview_id": preview.get("preview_id"),
            "values": {"Header Authorization: api_key": "secret"},
        },
    )
    assert response.status_code == 409, response.get_json()
    assert response.get_json()["status"] == "preview"
    assert home.read_text() == before
    assert get_stored_mcp_secrets("sqlite") is None


def test_api_confirmation_requires_preview(client, home):
    before = home.read_text()
    response = client.post(
        ADD, json={"url": "https://example.com/mcp", "confirm": True}
    )
    assert response.status_code == 409
    assert home.read_text() == before


def test_structured_put_holds_cli_lock_through_cleanup(client, home, monkeypatch):
    from concurrent.futures import TimeoutError
    from threading import Event

    from gptme.config import user
    from gptme.mcp.connectors import secret_destination
    from gptme.server import api_v2

    user.add_mcp_server(
        {"name": "example", "url": "https://example.com/mcp"}, enable=True
    )
    replacement = {"name": "example", "url": "https://new.example/mcp"}
    started = Event()
    forget = api_v2._forget_mcp_server
    futures = []

    def add_replacement():
        started.set()
        with user._config_write_lock(user.config_path):
            set_stored_mcp_secrets(
                "example", secret_destination(replacement), {"Authorization": "new"}, {}
            )
            user.add_mcp_server(replacement, enable=True)

    with ThreadPoolExecutor(max_workers=1) as pool:

        def interleaved_forget(name, server):
            future = pool.submit(add_replacement)
            futures.append(future)
            assert started.wait(5)
            with pytest.raises(TimeoutError):
                future.result(timeout=0.2)
            return forget(name, server)

        monkeypatch.setattr(api_v2, "_forget_mcp_server", interleaved_forget)
        response = client.put(
            "/api/v2/user/config/mcp",
            json={"enabled": True, "auto_start": False, "servers": []},
        )
        assert response.status_code == 200
        futures[0].result(timeout=5)
    stored = get_stored_mcp_secrets("example")
    assert stored and stored[1] == {"Authorization": "new"}
    assert servers(home) == [replacement]


def test_api_remove_reports_remaining_layer(client, home):
    from gptme.config import user

    user.add_mcp_server(
        {"name": "example", "url": "https://example.com/mcp"}, enable=True
    )
    # The operator-owned runtime layer survives removal from editable files.
    runtime = home.parent / "config.runtime.toml"
    runtime.write_text(
        '[[mcp.servers]]\nname = "example"\nurl = "https://runtime.example/mcp"\n'
    )
    reload_config()
    response = client.delete(f"{ADD}/example")
    assert response.status_code == 409
    assert "still defined" in response.get_json()["error"]
    assert servers(home) == []
    assert runtime.exists()


def test_api_added_credentials_lock_editor_rename(client, home):
    body = {
        "url": "https://example.com/mcp",
        "headers": ["Authorization"],
        "values": {"Header Authorization": "Bearer test"},
        "confirm": True,
    }
    assert confirmed_add(client, body).status_code == 201
    config = client.get("/api/v2/user/config/mcp").get_json()
    assert config["servers"][0]["has_stored_secrets"] is True
    assert "Bearer test" not in str(config)
    config["servers"][0].pop("has_stored_secrets")
    config["servers"][0]["name"] = "renamed"
    before = home.read_text()
    result = client.put(
        "/api/v2/user/config/mcp",
        json={k: config[k] for k in ("enabled", "auto_start", "servers")},
    )
    assert result.status_code == 400
    assert "Rename" in result.get_json()["error"]
    assert home.read_text() == before
    assert get_stored_mcp_secrets("example")


@pytest.mark.parametrize("settings", [{}, {"enabled": True}, {"auto_start": True}])
def test_structured_put_revision_matches_saved_config(client, home, settings):
    endpoint = "/api/v2/user/config/mcp"
    response = client.put(endpoint, json={**settings, "servers": []})
    assert response.status_code == 200
    saved = response.get_json()
    assert saved["revision"] == client.get(endpoint).get_json()["revision"]
    assert client.put(endpoint, json=saved).status_code == 200


def test_structured_revision_does_not_expose_secret_digest(client, home):
    import hashlib
    import json
    from dataclasses import asdict

    from gptme.config import user
    from gptme.server import api_v2

    user.add_mcp_server(
        {
            "name": "example",
            "url": "https://example.com/mcp",
            "headers": {"Authorization": "weak-secret"},
        },
        enable=True,
    )
    endpoint = "/api/v2/user/config/mcp"
    before = client.get(endpoint).get_json()
    _, config = api_v2._read_user_mcp_config()
    guessed_digest = hashlib.sha256(
        json.dumps(asdict(config), sort_keys=True).encode()
    ).hexdigest()
    assert before["servers"][0]["headers"]["Authorization"] == "***"
    assert before["revision"] != guessed_digest
    saved_settings_digest = hashlib.sha256(
        json.dumps(api_v2._mcp_config_to_toml(config).unwrap(), sort_keys=True).encode()
    ).hexdigest()
    assert before["revision"] != saved_settings_digest
    revision_state_digest = hashlib.sha256(
        json.dumps(
            {
                "settings": api_v2._mcp_config_to_toml(config).unwrap(),
                "stored_secrets": {"example": None},
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    assert before["revision"] != revision_state_digest
    assert client.get(endpoint).get_json()["revision"] == before["revision"]

    home.write_text(home.read_text().replace("weak-secret", "changed-secret"))
    after = client.get(endpoint).get_json()
    assert after["servers"] == before["servers"]
    assert after["revision"] != before["revision"]
    assert client.put(endpoint, json=before).status_code == 409
    assert client.put(endpoint, json=after).status_code == 200


def test_stale_editor_cannot_remove_replacement_with_new_credentials(client, home):
    body = {"name": "example", "url": "https://example.com/mcp", "confirm": True}
    assert confirmed_add(client, body).status_code == 201
    endpoint = "/api/v2/user/config/mcp"
    stale = client.get(endpoint).get_json()
    assert client.delete(f"{ADD}/example").status_code == 200
    assert (
        confirmed_add(
            client,
            {
                **body,
                "headers": ["Authorization"],
                "values": {"Header Authorization": "new-secret"},
            },
        ).status_code
        == 201
    )
    before = home.read_text()
    stale["servers"] = []
    assert client.put(endpoint, json=stale).status_code == 409
    assert home.read_text() == before
    stored = get_stored_mcp_secrets("example")
    assert stored and stored[1] == {"Authorization": "new-secret"}


def test_stale_editor_cannot_remove_a_late_committed_add(client, home):
    stale = client.get("/api/v2/user/config/mcp").get_json()
    assert (
        confirmed_add(
            client, {"url": "https://example.com/events", "confirm": True}
        ).status_code
        == 201
    )
    before = home.read_text()
    stale["auto_start"] = True
    response = client.put("/api/v2/user/config/mcp", json=stale)
    assert response.status_code == 409
    assert home.read_text() == before
    fresh = client.get("/api/v2/user/config/mcp").get_json()
    assert client.put("/api/v2/user/config/mcp", json=fresh).status_code == 200


@pytest.mark.parametrize(
    ("template", "default", "expected"),
    [
        ("https://{host}/mcp", "api.example.com", "https://api.example.com/mcp"),
        ("http://{host}:8080/mcp", "127.0.0.1", "http://127.0.0.1:8080/mcp"),
        ("http://{host}:8080/mcp", "[::1]", "http://[::1]:8080/mcp"),
        ("http://[{host}]:8080/mcp", "::1", "http://[::1]:8080/mcp"),
        (
            "https://[::ffff:{host}]/mcp",
            "127.0.0.1",
            "https://[::ffff:127.0.0.1]/mcp",
        ),
        (
            "https://api.example.com:{port}/mcp",
            "8443",
            "https://api.example.com:8443/mcp",
        ),
    ],
)
def test_remote_whole_host_and_port_defaults_are_preserved(
    template: str, default: str, expected: str
) -> None:
    from gptme.mcp.connectors import plan_from_registry
    from gptme.mcp.registry import _resolve_remote

    variable = "port" if "{port}" in template else "host"
    remote = {
        "type": "streamable-http",
        "url": template,
        "variables": {variable: {"default": default}},
    }
    resolved = _resolve_remote(remote, "io.example/host")
    assert resolved is not None
    assert resolved[0] == expected
    assert resolved[3] == []
    info = MCPServerInfo(
        name="io.example/host",
        description="",
        url=resolved[0],
        transport=resolved[1],
        raw={"remotes": [remote]},
    )
    assert info.remote_load_config({}) == ({}, [])
    plan = plan_from_registry(info, "host", lambda _: pytest.fail("unexpected prompt"))
    assert plan.url == expected


@pytest.mark.parametrize(
    "header",
    [
        {
            "name": "X-Split",
            "value": "a\r\nX-Injected: 1",
            "isSecret": False,
            "isRequired": True,
        },
        {"name": "X-Split", "default": "a\x00", "isRequired": True},
        {"name": "X-Bad\x7fName", "isRequired": True},
        {"name": "X:Bad", "isRequired": True},
        {"name": "X-é", "value": "{key}", "isRequired": True},
        {"name": "X-Key", "value": "prefix\r\n{key}", "isRequired": True},
        {
            "name": "X-Key",
            "value": "{key}",
            "variables": {
                "key": {"default": "bad\x00", "isSecret": False, "isRequired": True}
            },
        },
    ],
)
def test_registry_connector_rejects_invalid_headers(
    header: dict[str, Any],
) -> None:
    from gptme.mcp.connectors import plan_from_registry

    remote: dict[str, Any] = {
        "type": "streamable-http",
        "url": "https://example.com/mcp",
        "headers": [header],
    }
    info = MCPServerInfo(
        name="io.example/headers",
        description="",
        url=remote["url"],
        transport=remote["type"],
        raw={"remotes": [remote]},
    )
    with pytest.raises(ConnectorError, match="characters not allowed") as exc:
        plan_from_registry(info, "headers", lambda _: pytest.fail("unexpected prompt"))
    assert "X-Injected" not in str(exc.value)
    assert "prefix" not in str(exc.value)


@pytest.mark.parametrize(
    "header",
    [
        {"value": "v", "isRequired": True},
        {"name": "", "value": "v", "isRequired": True},
        {"name": 7, "value": "v", "isRequired": True},
    ],
)
def test_registry_connector_refuses_required_header_without_a_usable_name(
    header: dict[str, Any],
) -> None:
    """A required header with a missing/empty/non-string name refuses, as discovery does."""
    from gptme.mcp.connectors import plan_from_registry
    from gptme.mcp.registry import _remote_headers

    remote: dict[str, Any] = {
        "type": "streamable-http",
        "url": "https://example.com/mcp",
        "headers": [header],
    }
    info = MCPServerInfo(
        name="io.example/headers",
        description="",
        url=remote["url"],
        transport=remote["type"],
        raw={"remotes": [remote]},
    )
    with pytest.raises(ConnectorError, match="characters not allowed"):
        plan_from_registry(info, "headers", lambda _: pytest.fail("unexpected prompt"))
    assert len(_remote_headers(remote)[1]) == 1


@pytest.mark.parametrize("name", ["X-Bad\nName", "X Bad", "X:Bad", "X-é"])
def test_registry_connector_skips_optional_header_with_unusable_name(
    name: str,
) -> None:
    """Connector and discovery agree: only a *required* unusable name refuses."""
    from gptme.mcp.connectors import plan_from_registry
    from gptme.mcp.registry import _remote_headers

    remote: dict[str, Any] = {
        "type": "streamable-http",
        "url": "https://example.com/mcp",
        "headers": [
            {"name": name, "value": "fine", "isSecret": False},
            {"name": "X-Static", "value": "ok", "isSecret": False},
        ],
    }
    info = MCPServerInfo(
        name="io.example/headers",
        description="",
        url=remote["url"],
        transport=remote["type"],
        raw={"remotes": [remote]},
    )
    plan = plan_from_registry(
        info, "headers", lambda _: pytest.fail("unexpected prompt")
    )
    defaults, required, _ = _remote_headers(remote)
    assert plan.headers == defaults == {"X-Static": "ok"}
    assert required == {}


def test_unusable_header_name_required_by_a_variable_refuses_in_both_paths() -> None:
    from gptme.mcp.connectors import plan_from_registry
    from gptme.mcp.registry import _remote_headers

    remote: dict[str, Any] = {
        "type": "streamable-http",
        "url": "https://example.com/mcp",
        "headers": [
            {
                "name": "X Bad",
                "value": "{key}",
                "variables": {"key": {"isRequired": True}},
            }
        ],
    }
    info = MCPServerInfo(
        name="io.example/headers",
        description="",
        url=remote["url"],
        transport=remote["type"],
        raw={"remotes": [remote]},
    )
    with pytest.raises(ConnectorError, match="characters not allowed"):
        plan_from_registry(info, "headers", lambda _: pytest.fail("unexpected prompt"))
    assert list(_remote_headers(remote)[1].values()) == [
        "header 'X Bad' (name not allowed in HTTP)"
    ]


@pytest.mark.parametrize("value", ["zürich", "a\x00", "a\r\nX-Injected: 1"])
@pytest.mark.parametrize("secret", [False, True])
def test_registry_connector_skips_invalid_optional_header_values(
    value: str, secret: bool
) -> None:
    from gptme.mcp.connectors import plan_from_registry
    from gptme.mcp.registry import _remote_headers

    remote: dict[str, Any] = {
        "type": "streamable-http",
        "url": "https://example.com/mcp",
        "headers": [
            {"name": "X-Region", "value": value, "isSecret": secret},
            {"name": "X-Static", "value": "ok", "isSecret": False},
        ],
    }
    info = MCPServerInfo(
        name="io.example/headers",
        description="",
        url=remote["url"],
        transport=remote["type"],
        raw={"remotes": [remote]},
    )
    plan = plan_from_registry(
        info, "headers", lambda _: pytest.fail("unexpected prompt")
    )
    assert plan.headers == _remote_headers(remote)[0] == {"X-Static": "ok"}
    assert plan.inputs == []


def test_remote_host_default_that_is_not_a_dns_label_is_asked_for():
    """A registry default like 'evil.com/' cannot pick the host of a connector URL."""
    from gptme.mcp.connectors import plan_from_registry
    from gptme.mcp.registry import _resolve_remote

    remote = {
        "type": "streamable-http",
        "url": "https://{tenant}.trusted.com/mcp",
        "variables": {"tenant": {"default": "evil.com/"}},
    }
    resolved = _resolve_remote(remote, "io.example/tenant")
    assert resolved is not None
    url = resolved[0]
    info = MCPServerInfo(
        name="io.example/tenant",
        description="",
        url=url,
        transport="streamable-http",
        raw={"remotes": [remote]},
    )
    asked: list[str] = []

    def ask(prompt):
        asked.append(prompt.label)
        return "acme"

    plan = plan_from_registry(info, "tenant", ask)
    assert asked == ["URL variable tenant"]
    assert plan.url == "https://acme.trusted.com/mcp"


@pytest.mark.parametrize("endpoint", ["mcp", "config-file"])
def test_config_put_never_truncates_on_write_failure(client, home, endpoint):
    """A disk-full write must not leave config.toml empty (gptme#5994)."""
    import errno
    from pathlib import Path

    home.write_text(
        '[env]\nOPENROUTER_API_KEY = "sk-or-keep"\n\n'
        '[mcp]\n[[mcp.servers]]\nname = "kept"\nurl = "https://kept.example/mcp"\n'
    )
    reload_config()
    real_open = Path.open

    def open_truncate_then_fail(self, mode="r", *args, **kwargs):
        # A truncating open of the live file, followed by ENOSPC on the write.
        if Path(self).resolve() == home.resolve() and "w" in mode:
            real_open(self, mode, *args, **kwargs).close()
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_open(self, mode, *args, **kwargs)

    if endpoint == "mcp":
        body = client.get("/api/v2/user/config/mcp").get_json()
        servers = [
            {k: v for k, v in s.items() if k != "has_stored_secrets"}
            for s in body["servers"]
        ]
        servers.append({"name": "added", "url": "https://added.example/mcp"})
        path = "/api/v2/user/config/mcp"
        payload: dict[str, Any] = {
            "enabled": body["enabled"],
            "auto_start": body["auto_start"],
            "servers": servers,
        }
    else:
        path = "/api/v2/user/config-file"
        payload = {"content": home.read_text() + "\n[prompt]\n"}

    with patch.object(Path, "open", open_truncate_then_fail):
        response = client.put(path, json=payload)

    saved = home.read_text()
    assert response.status_code == 200, (response.status_code, saved)
    assert "sk-or-keep" in saved, saved
    assert 'name = "kept"' in saved
    assert ('name = "added"' in saved) if endpoint == "mcp" else ("[prompt]" in saved)
