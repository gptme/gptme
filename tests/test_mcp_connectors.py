"""Tests for ``gptme-util mcp add`` / ``remove``."""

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
    default_server_name,
    name_from_url,
    with_stored_secrets,
)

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
    return tomlkit.loads(path.read_text()).unwrap()["mcp"]["servers"]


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
            '[[mcp.servers]]\nname = "project"\ncommand = "/bin/false"\n'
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
    Path("gptme.toml").write_text("[mcp]\nenabled = true\n")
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
