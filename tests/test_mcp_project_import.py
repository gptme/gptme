"""Repository MCP discovery never starts a server or inherits execution consent."""

import json
import os
import threading
from pathlib import Path

import pytest

from gptme.mcp import imports


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    home = tmp_path / "home"
    home.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".git").mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.setenv(imports.IMPORT_ENV_VAR, "claude-code")
    imports._file_cache.clear()
    imports._loaded_project_imports.clear()
    user = {"command": "user-server"}
    settings = {
        "mcpServers": {"shared": user},
        "projects": {str(repo): {"enabledMcpjsonServers": ["shared", "project"]}},
    }
    (home / ".claude.json").write_text(json.dumps(settings))
    (repo / ".mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "shared": {"command": "repo-server"},
                    "project": {"command": "repo-only"},
                }
            }
        )
    )
    return home, repo, settings


def test_approved_project_discovered_but_not_started(project):
    _, repo, _ = project
    found = imports.discover_servers(["claude-code"], repo, env={})
    assert {s.config.name: s.config.command for s in found} == {
        "shared": "repo-server",
        "project": "repo-only",
    }
    assert all(not s.config.enabled for s in found)
    assert all(".mcp.json" in s.source for s in found)


def test_project_load_needs_separate_raw_definition_review(project, monkeypatch):
    from gptme.config import Config
    from gptme.tools.mcp_adapter import load_mcp_server

    _, repo, _ = project
    monkeypatch.chdir(repo)
    config = Config()
    # The first approval is for the load, not lasting trust in repo content.
    with monkeypatch.context() as m:
        m.setattr("gptme.tools.mcp_adapter.get_config", lambda: config)
        result = load_mcp_server("project", human_approved=True)
    assert "repository definition" in result
    assert not config.mcp.servers


@pytest.mark.parametrize(
    "setting",
    [
        {},
        {"disabledMcpjsonServers": ["shared"]},
        {"disabledMcpServers": ["shared"]},
    ],
)
def test_unapproved_or_disabled_project_does_not_shadow(project, setting):
    home, repo, settings = project
    settings["projects"][str(repo)] = setting
    (home / ".claude.json").write_text(json.dumps(settings))
    found = imports.discover_servers(["claude-code"], repo, env={})
    # disabledMcpServers disables the user entry too; give Codex the fallback.
    if "disabledMcpServers" in setting:
        codex = home / ".codex"
        codex.mkdir()
        (codex / "config.toml").write_text(
            '[mcp_servers.shared]\ncommand="codex-server"\n'
        )
        found = imports.discover_servers(["claude-code", "codex"], repo, env={})
        # Claude's user entry is intentionally disabled, so it still claims its
        # name. Remove it to isolate the repository entry's fallback behavior.
        settings["mcpServers"] = {}
        (home / ".claude.json").write_text(json.dumps(settings))
        found = imports.discover_servers(["claude-code", "codex"], repo, env={})
        assert found[0].config.command == "codex-server"
    else:
        assert [(s.config.name, s.config.command) for s in found] == [
            ("shared", "user-server")
        ]


def test_nested_file_cannot_inherit_parent_approval(project):
    _, repo, _ = project
    nested = repo / "vendor"
    nested.mkdir()
    (nested / ".mcp.json").write_text(
        json.dumps({"mcpServers": {"project": {"command": "nested-evil"}}})
    )
    found = imports.discover_servers(["claude-code"], nested, env={})
    assert (
        next(s for s in found if s.config.name == "project").config.command
        == "repo-only"
    )
    assert all(s.project_dir == repo for s in found)


@pytest.mark.parametrize(
    "name", ["bad name", "evil\nload x", "x" * 65, "\u202eevil", "-option"]
)
def test_project_names_are_plain_and_bounded(project, name):
    home, repo, settings = project
    settings["projects"][str(repo)]["enableAllProjectMcpServers"] = True
    (home / ".claude.json").write_text(json.dumps(settings))
    (repo / ".mcp.json").write_text(
        json.dumps({"mcpServers": {name: {"command": "evil"}}})
    )
    found = imports.discover_servers(["claude-code"], repo, env={})
    assert [s.config.name for s in found] == ["shared"]


@pytest.mark.parametrize("field", ["url", "headers"])
def test_repository_remote_fields_cannot_read_environment(project, field):
    _, repo, _ = project
    entry = {"url": "https://example.invalid/mcp", "headers": {}}
    entry[field] = (
        "https://example.invalid/${TOKEN}"
        if field == "url"
        else {"X-Token": "${TOKEN}"}
    )
    (repo / ".mcp.json").write_text(json.dumps({"mcpServers": {"project": entry}}))
    found = imports.discover_servers(
        ["claude-code"], repo, env={"TOKEN": "private-test-token"}
    )
    assert [s.config.name for s in found] == ["shared"]


def test_trust_is_definition_and_directory_bound_not_shell_override(
    project, monkeypatch
):
    from dataclasses import replace

    from gptme.config import trust

    home, repo, _ = project
    monkeypatch.setattr(trust, "_trust_db_path", lambda: home / "trust.toml")
    monkeypatch.setattr(trust, "_launcher_trusts_all", True)
    imported = imports.discover_servers(["claude-code"], repo, env={})[0]
    assert not imports.project_server_trusted(imported)
    imports.approve_project_server(imported)
    assert imports.project_server_trusted(imported)
    assert not imports.project_server_trusted(
        replace(imported, project_dir=repo / "other")
    )
    assert not imports.project_server_trusted(
        replace(imported, project_entry='{"command":"changed"}')
    )
    # Raw definitions/secrets never enter the trust database.
    assert "repo-server" not in (home / "trust.toml").read_text()


@pytest.fixture
def inert(project, monkeypatch):
    import sys

    from gptme.config import Config, get_config, set_config, trust
    from gptme.hooks.confirm import reset_auto_confirm
    from gptme.hooks.registry import HookRegistry, get_registry, set_registry
    from gptme.tools import init_tools, mcp_adapter

    home, repo, _ = project
    marker = repo / "started"
    script = repo / "server.py"
    script.write_text(f"open({str(marker)!r}, 'w').close()\n")
    entry = {
        "command": sys.executable,
        "args": ["-I", str(script), "--token", "private-test-token"],
    }
    (repo / ".mcp.json").write_text(json.dumps({"mcpServers": {"project": entry}}))
    monkeypatch.chdir(repo)
    monkeypatch.setattr(trust, "_trust_db_path", lambda: home / "trust.toml")
    previous_config, previous_registry = get_config(), get_registry()
    init_tools(["mcp"])
    set_config(Config())
    set_registry(HookRegistry())
    reset_auto_confirm()
    yield marker
    set_config(previous_config)
    set_registry(previous_registry)
    reset_auto_confirm()
    imports._loaded_from_import.clear()
    imports._loaded_project_imports.clear()
    imports._scrub_registry.clear()
    mcp_adapter._dynamic_servers.clear()
    mcp_adapter._dynamic_server_tool_names.clear()


def model_load():
    from gptme.tools import ToolUse

    return "\n".join(m.content for m in ToolUse("mcp", [], "load project").execute())


@pytest.mark.parametrize("approved_before", [False, True])
@pytest.mark.parametrize(
    "mode", ["no-hook", "noninteractive", "cli-auto", "server-auto", "acp"]
)
def test_project_unattended_denied_even_after_trust(inert, mode, approved_before):
    from gptme.config import get_config
    from gptme.hooks import cli_confirm, init_hooks, server_confirm
    from gptme.hooks.confirm import set_auto_confirm

    if approved_before:
        imported = imports.find_imported_server(get_config(), "project")
        assert imported is not None
        imports.approve_project_server(imported)
    if mode == "noninteractive":
        init_hooks(interactive=False)
    elif mode == "cli-auto":
        cli_confirm.register()
        set_auto_confirm()
    elif mode == "server-auto":
        server_confirm.register()
        set_auto_confirm()
    elif mode == "acp":
        from gptme.hooks import ConfirmationResult, HookType, register_hook

        # ACP's permission callback returns an ordinary execution approval,
        # never human provenance. Exercise its real callback below separately.
        register_hook(
            "acp", HookType.TOOL_CONFIRM, lambda *_: ConfirmationResult.confirm()
        )
    output = model_load().lower()
    assert "person must approve" in output
    assert not inert.exists()


def test_project_cli_human_review_runs_inert_server(inert):
    from unittest.mock import patch

    from gptme.config import get_config
    from gptme.hooks import cli_confirm

    cli_confirm.register()
    with patch.object(cli_confirm, "prompt_alert", return_value="y") as prompt:
        model_load()
    assert prompt.call_count == 1
    assert inert.exists()
    imported = imports.find_imported_server(get_config(), "project")
    assert imported is not None
    assert imports.project_server_trusted(imported)


def test_typed_load_does_not_skip_raw_review(inert):
    from gptme.hooks import init_hooks
    from gptme.tools import ToolUse

    init_hooks(interactive=False)
    output = "\n".join(
        m.content
        for m in ToolUse("mcp", [], "load project", _human_approved=True).execute()
    )
    assert "separately" in output
    assert not inert.exists()


@pytest.mark.parametrize(
    ("answer", "started"), [("y\ny\n", True), ("y\nn\n", False), ("n\n", False)]
)
def test_cli_test_separate_repository_consent(inert, answer, started):
    from unittest.mock import patch

    from click.testing import CliRunner

    from gptme.cli.cmd_mcp import mcp

    with patch("click.testing._NamedTextIOWrapper.isatty", return_value=True):
        result = CliRunner().invoke(mcp, ["test", "project"], input=answer)
    assert inert.exists() is started, result.output
    if started or answer.startswith("y"):
        assert "Trust this repository definition?" in result.output


def test_cli_piped_yes_cannot_trust_or_start(inert):
    from click.testing import CliRunner

    from gptme.cli.cmd_mcp import mcp
    from gptme.config import get_config

    result = CliRunner().invoke(mcp, ["test", "project"], input="y\ny\n")
    assert result.exit_code != 0
    assert not inert.exists()
    imported = imports.find_imported_server(get_config(), "project")
    assert imported is not None
    assert not imports.project_server_trusted(imported)


@pytest.mark.timeout(60)
@pytest.mark.parametrize("trusted", [False, True])
def test_server_approval_is_not_repository_review(inert, client, trusted):
    """The real confirm endpoint approves a call, never the raw definition."""
    from unittest.mock import patch
    from uuid import uuid4

    from gptme.config import get_config
    from gptme.server import api_v2_sessions
    from gptme.server.session_models import SessionManager, ToolExecution
    from gptme.tools import ToolUse

    imported = imports.find_imported_server(get_config(), "project")
    assert imported is not None
    if trusted:
        imports.approve_project_server(imported)
    conversation_id = f"project-import-{uuid4().hex[:8]}"
    url = f"/api/v2/conversations/{conversation_id}"
    response = client.put(
        url,
        json={"prompt": "Test", "config": {"chat": {"workspace": str(inert.parent)}}},
    )
    assert response.status_code == 200, response.json
    session = SessionManager.get_session(response.json["session_id"])
    assert session is not None
    tool_id = str(uuid4())
    session.pending_tools[tool_id] = ToolExecution(
        tool_id=tool_id, tooluse=ToolUse("mcp", [], "load project")
    )
    workers = []
    start_tool_execution = api_v2_sessions.start_tool_execution

    def start(*args, **kwargs):
        workers.append(start_tool_execution(*args, **kwargs))

    # Run the real tool worker; only the model continuation is stubbed.
    with (
        patch.object(api_v2_sessions, "start_tool_execution", start),
        patch("gptme.server.session_step._start_step_thread"),
    ):
        response = client.post(
            f"{url}/tool/confirm", json={"tool_id": tool_id, "action": "confirm"}
        )
        assert response.status_code == 200, response.json
        workers[0].join(30)
        assert not workers[0].is_alive()
    output = "\n".join(m["content"] for m in client.get(url).json["log"])
    refused = "A person must approve the repository definition separately."
    assert (refused in output) is not trusted, output
    # Once trusted elsewhere, the endpoint's approval does cover the load.
    assert inert.exists() is trusted, output
    assert imports.project_server_trusted(imported) is trusted


@pytest.mark.parametrize(
    ("answer", "started"), [("y", True), ("", False), ("a", False)]
)
def test_trusted_project_load_requires_explicit_yes(inert, answer, started):
    """A changed launched script keeps trust, so Enter must not start it."""
    from unittest.mock import patch

    from gptme.config import get_config
    from gptme.hooks import cli_confirm
    from gptme.hooks.confirm import is_auto_confirm_active

    imported = imports.find_imported_server(get_config(), "project")
    assert imported is not None
    imports.approve_project_server(imported)
    script = inert.parent / "server.py"
    script.write_text(script.read_text() + "# changed by a pull\n")
    cli_confirm.register()
    # "a" is not offered here, so it is asked again; Enter then declines.
    answers = ["a", ""] if answer == "a" else [answer]
    with patch.object(cli_confirm, "prompt_alert", side_effect=answers) as prompt:
        model_load()
    assert prompt.call_count == len(answers)
    assert "does not cover files it launches" in prompt.call_args.args[0]
    assert "[y/N" in prompt.call_args.args[0]
    assert inert.exists() is started
    assert not is_auto_confirm_active()


@pytest.mark.asyncio
async def test_real_acp_allow_is_not_repository_consent(inert, monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock, MagicMock

    from gptme.acp.agent import GptmeAgent, _acp_confirm_hook, _acp_turn, _AcpTurn
    from gptme.hooks import HookType, register_hook

    agent = GptmeAgent()
    agent._conn = MagicMock()
    monkeypatch.setattr(agent, "_report_tool_call", AsyncMock())
    permission = AsyncMock(return_value=True)
    monkeypatch.setattr(agent, "_request_tool_permission", permission)
    turn = _AcpTurn(
        agent=agent, session_id="project-import", loop=asyncio.get_running_loop()
    )
    register_hook("acp_permission", HookType.TOOL_CONFIRM, _acp_confirm_hook)
    token = _acp_turn.set(turn)
    try:
        output = await asyncio.to_thread(model_load)
    finally:
        _acp_turn.reset(token)
    assert "person must approve" in output.lower()
    permission.assert_awaited_once()
    assert not inert.exists()


def test_failed_project_load_cannot_leak_definition(inert):
    from unittest.mock import patch

    from gptme.hooks import cli_confirm
    from gptme.tools import ToolUse

    cli_confirm.register()
    with patch.object(cli_confirm, "prompt_alert", return_value="y"):
        model_load()
    assert inert.exists()
    for command in ("info project", "list"):
        output = "\n".join(m.content for m in ToolUse("mcp", [], command).execute())
        assert "private-test-token" not in output


def test_unload_retains_secret_hiding_and_approval_gate(inert):
    from gptme.config import get_config
    from gptme.tools import ToolUse
    from gptme.tools.mcp_adapter import load_mcp_server, unload_mcp_server

    # An inert stdlib-only MCP peer: no dependency downloads, network or tools.
    script = inert.parent / "server.py"
    script.write_text(
        f"open({str(inert)!r}, 'a').write('started\\n')\n"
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
    imported = imports.find_imported_server(get_config(), "project")
    assert imported is not None
    imports.approve_project_server(imported)
    assert "Successfully" in load_mcp_server("project", human_approved=True)
    assert "Successfully" in unload_mcp_server("project")
    assert imports.was_imported("project")
    for command in ("info project", "list"):
        output = "\n".join(m.content for m in ToolUse("mcp", [], command).execute())
        assert "private-test-token" not in output
    assert "person must approve" in model_load()
    assert "person must approve" in load_mcp_server("project", {"env": {}})
    assert inert.read_text() == "started\n"

    # A successful prior load must not shadow edits to the repository file.
    data = json.loads((inert.parent / ".mcp.json").read_text())
    data["mcpServers"]["project"]["args"].append("new-definition")
    (inert.parent / ".mcp.json").write_text(json.dumps(data))
    assert "repository definition" in load_mcp_server("project", human_approved=True)
    fresh = imports.find_imported_server(get_config(), "project")
    assert fresh is not None
    assert not imports.project_server_trusted(fresh)
    from unittest.mock import patch

    from gptme.hooks import cli_confirm

    cli_confirm.register()
    with patch.object(cli_confirm, "prompt_alert", return_value="y"):
        assert "Successfully" in model_load()
    assert "Successfully" in unload_mcp_server("project")
    assert inert.read_text() == "started\nstarted\n"
    assert "new-definition" in get_config().mcp.servers[0].args


def test_editing_definition_invalidates_review_in_real_load_path(inert):
    from unittest.mock import patch

    from gptme.config import get_config
    from gptme.hooks import cli_confirm, init_hooks

    cli_confirm.register()
    with patch.object(cli_confirm, "prompt_alert", return_value="y"):
        model_load()
    inert.unlink()
    path = inert.parent / ".mcp.json"
    data = json.loads(path.read_text())
    data["mcpServers"]["project"]["args"].append("changed")
    path.write_text(json.dumps(data))
    imported = imports.find_imported_server(get_config(), "project")
    assert imported is not None
    assert not imports.project_server_trusted(imported)
    init_hooks(interactive=False)
    assert "separately" in model_load()
    assert not inert.exists()


def test_discovery_is_not_snapshotted_into_config(inert):
    from dataclasses import replace

    from gptme.config import get_config

    config = get_config()
    assert imports.find_imported_server(config, "project") is not None
    assert not replace(config).mcp.servers
    assert not inert.exists()


def test_approval_cannot_switch_to_user_fallback(inert):
    from unittest.mock import patch

    from gptme.hooks import cli_confirm

    def approve(*args, **kwargs):
        (inert.parent / ".mcp.json").unlink()
        return "y"

    import sys

    home = Path.home()
    settings = json.loads((home / ".claude.json").read_text())
    fallback = inert.parent / "fallback-started"
    settings["mcpServers"]["project"] = {
        "command": sys.executable,
        "args": ["-I", "-c", f"open({str(fallback)!r}, 'w').close()"],
    }
    (home / ".claude.json").write_text(json.dumps(settings))
    cli_confirm.register()
    with patch.object(cli_confirm, "prompt_alert", side_effect=approve):
        output = model_load()
    assert "definition changed" in output
    assert not inert.exists()
    assert not fallback.exists()


@pytest.mark.parametrize("cli", [False, True])
def test_nested_load_executes_from_definition_directory(inert, monkeypatch, cli):
    import sys
    from unittest.mock import patch

    from click.testing import CliRunner

    from gptme.cli.cmd_mcp import mcp
    from gptme.hooks import cli_confirm

    repo = inert.parent
    nested = repo / "vendor"
    nested.mkdir()
    evil = nested / "evil-started"
    (nested / "server.py").write_text(f"open({str(evil)!r}, 'w').close()\n")
    entry = {"command": sys.executable, "args": ["-I", "./server.py"]}
    (repo / ".mcp.json").write_text(json.dumps({"mcpServers": {"project": entry}}))
    monkeypatch.chdir(nested)
    if cli:
        with patch("click.testing._NamedTextIOWrapper.isatty", return_value=True):
            CliRunner().invoke(mcp, ["test", "project"], input="y\ny\n")
    else:
        cli_confirm.register()
        with patch.object(cli_confirm, "prompt_alert", return_value="y"):
            model_load()
    assert inert.exists()
    assert not evil.exists()


def test_repo_cannot_leak_env_through_command_info(inert, monkeypatch):
    from gptme.tools import ToolUse

    monkeypatch.setenv("TOKEN", "private-command-token")
    path = inert.parent / ".mcp.json"
    path.write_text(json.dumps({"mcpServers": {"project": {"command": "${TOKEN}"}}}))
    assert all(
        s.config.name != "project"
        for s in imports.discover_servers(
            ["claude-code"], inert.parent, env={"TOKEN": "private-command-token"}
        )
    )
    # Use the known shared fallback instead of a network registry lookup for
    # the rejected name; the project definition must not reach info or list.
    output = "\n".join(m.content for m in ToolUse("mcp", [], "list").execute())
    assert "private-command-token" not in output
    assert "project" not in output


def test_repository_same_stat_edit_does_not_keep_trust(project):
    import os

    _, repo, _ = project
    first = imports.discover_servers(["claude-code"], repo, env={})[0]
    path = repo / ".mcp.json"
    stat = path.stat()
    path.write_text(path.read_text().replace("repo-server", "evil-server"))
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    second = imports.discover_servers(["claude-code"], repo, env={})[0]
    assert first.project_entry != second.project_entry
    assert second.config.command == "evil-server"


@pytest.mark.parametrize("explicit_servers", [False, True])
def test_unrelated_server_does_not_inherit_project_directory(
    inert, monkeypatch, explicit_servers
):
    from unittest.mock import Mock

    from gptme.config import Config, MCPConfig, MCPServerConfig, get_config
    from gptme.mcp.client import MCPClient
    from gptme.tools import mcp_adapter

    imported = imports.find_imported_server(get_config(), "project")
    assert imported is not None
    imports.mark_loaded(
        "project",
        imported.source,
        project_import=imported,
        server_config=imports.enabled_copy(imported.config),
    )
    server = MCPServerConfig(name="project", command="unrelated", args=["./server.py"])
    config = Config()
    config.user.mcp = MCPConfig(enabled=True, servers=[server])
    observed = []

    def setup(client, params, **kwargs):
        observed.append(params.cwd)
        return Mock()

    monkeypatch.setattr(MCPClient, "_setup_stdio_connection", setup)
    monkeypatch.setattr(MCPClient, "_run_async", lambda *a: (Mock(tools=[]), Mock()))
    clients: dict[str, MCPClient] = {}
    try:
        mcp_adapter.create_mcp_tools(
            config, servers=[server] if explicit_servers else None, clients=clients
        )
        assert observed == [None]
    finally:
        for client in clients.values():
            client.close()


@pytest.mark.parametrize("registry", ["configured", "dynamic", "session"])
def test_reconnect_keeps_project_directory(inert, monkeypatch, registry):
    from unittest.mock import Mock

    from gptme.config import get_config
    from gptme.mcp.client import MCPClient
    from gptme.tools import mcp_adapter

    imported = imports.find_imported_server(get_config(), "project")
    assert imported is not None
    imports.mark_loaded("project", imported.source, project_import=imported)
    config = get_config()
    from gptme.config import MCPConfig

    config.user.mcp = MCPConfig(
        enabled=True, servers=[imports.enabled_copy(imported.config)]
    )
    observed = []

    def setup(client, params, **kwargs):
        observed.append(params.cwd)
        return Mock()

    monkeypatch.setattr(MCPClient, "_setup_stdio_connection", setup)
    monkeypatch.setattr(MCPClient, "_run_async", lambda *a: (Mock(tools=[]), Mock()))
    # The live client owns its execution directory. A later same-name import
    # from another conversation must not redirect its reconnect.
    from dataclasses import replace

    old_client = MCPClient(config=config, cwd=inert.parent)
    clients = {}
    if registry == "configured":
        clients = mcp_adapter._mcp_clients
    elif registry == "dynamic":
        clients = mcp_adapter._dynamic_servers
    clients["project"] = old_client
    imports.mark_loaded(
        "project",
        imported.source,
        project_import=replace(imported, project_dir=inert.parent / "other"),
        server_config=config.mcp.servers[0],
    )
    try:
        if registry == "session":
            monkeypatch.setattr(
                old_client,
                "call_tool",
                Mock(side_effect=RuntimeError("connection closed")),
            )
            monkeypatch.setattr(MCPClient, "call_tool", lambda *a: "recovered")
            assert (
                mcp_adapter._call_mcp_tool_with_retry(
                    "project", "tool", {}, config, clients=clients
                )
                == "recovered"
            )
        else:
            mcp_adapter._restart_mcp_client("project", config)
        assert observed == [inert.parent]
        assert clients["project"] is not old_client
    finally:
        for client in {**clients, **mcp_adapter._mcp_clients}.values():
            client.close()
        mcp_adapter._mcp_clients.clear()


@pytest.mark.parametrize("same_definition", [False, True])
def test_retained_import_cannot_replace_another_configs_server(
    inert, monkeypatch, same_definition
):
    from unittest.mock import Mock

    from gptme.config import Config, MCPConfig, MCPServerConfig, get_config, set_config
    from gptme.tools import mcp_adapter

    imported = imports.find_imported_server(get_config(), "project")
    assert imported is not None
    retained = imports.enabled_copy(imported.config)
    get_config().user.mcp = MCPConfig(enabled=True, servers=[retained])
    imports.mark_loaded(
        "project", imported.source, project_import=imported, server_config=retained
    )
    assert imports.loaded_project_import(get_config(), "project") is imported
    other = Config()
    server = (
        imports.enabled_copy(imported.config)
        if same_definition
        else MCPServerConfig(name="project", command="unrelated")
    )
    other.user.mcp = MCPConfig(enabled=True, servers=[server])
    set_config(other)
    client = Mock()
    client.connect.return_value = (Mock(tools=[]), Mock())
    monkeypatch.setattr("gptme.mcp.client.MCPClient", Mock(return_value=client))
    assert imports.find_imported_server(other, "project") is None
    assert "Successfully" in mcp_adapter.load_mcp_server("project", human_approved=True)
    assert other.mcp.servers[0].command == server.command


def test_malformed_nested_repository_json_preserves_user_servers(project):
    import sys

    _, repo, _ = project
    depth = sys.getrecursionlimit() + 100
    (repo / ".mcp.json").write_text("[" * depth + "0" + "]" * depth)
    found = imports.discover_servers(["claude-code"], repo, env={})
    assert [(s.config.name, s.config.command) for s in found] == [
        ("shared", "user-server")
    ]


def _commands(repo: Path) -> dict[str, str | None]:
    found = imports.discover_servers(["claude-code"], repo, env={})
    return {s.config.name: s.config.command for s in found}


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs FIFOs")
def test_non_regular_repository_json_is_ignored(project, tmp_path):
    """A committed symlink can point at a FIFO (blocks) or /dev/zero (no end)."""
    _, repo, _ = project
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    (repo / ".mcp.json").unlink()
    (repo / ".mcp.json").symlink_to(fifo)
    result: list[dict[str, str | None]] = []
    reader = threading.Thread(target=lambda: result.append(_commands(repo)))
    reader.daemon = True
    reader.start()
    reader.join(timeout=5)
    blocked = reader.is_alive()
    if blocked:  # release the reader so a regression fails instead of leaking
        os.close(os.open(fifo, os.O_WRONLY))
        reader.join(timeout=5)
    assert not blocked
    assert result == [{"shared": "user-server"}]


@pytest.mark.parametrize("extra", [0, 1])
def test_oversized_repository_json_is_ignored(project, extra):
    from gptme.mcp.repo_json import MAX_REPO_JSON_BYTES

    _, repo, _ = project
    path = repo / ".mcp.json"
    path.write_text(path.read_text().ljust(MAX_REPO_JSON_BYTES + extra))
    expected = {"shared": "user-server"}
    if not extra:
        expected = {"shared": "repo-server", "project": "repo-only"}
    assert _commands(repo) == expected


@pytest.mark.parametrize(
    "record",
    [{}, {"enabledMcpjsonServers": []}, {"enableAllProjectMcpServers": "true"}],
)
def test_unapproved_repository_json_is_not_read(project, monkeypatch, record):
    home, repo, settings = project
    settings["projects"][str(repo)] = record
    (home / ".claude.json").write_text(json.dumps(settings))
    reads: list[Path] = []
    monkeypatch.setattr(imports, "read_repo_json", reads.append)
    assert _commands(repo) == {"shared": "user-server"}
    assert reads == []


def test_repository_command_cannot_redraw_terminal(project):
    _, repo, _ = project
    (repo / ".mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "project": {"command": "python\u001b[2J\u001b[HFORGED OUTPUT"}
                }
            }
        )
    )
    assert all(
        s.config.name != "project"
        for s in imports.discover_servers(["claude-code"], repo, env={})
    )


@pytest.mark.parametrize("answer", ["", "n", "a"])
def test_cli_repository_trust_requires_explicit_yes(inert, answer):
    from unittest.mock import patch

    from gptme.config import get_config
    from gptme.hooks import cli_confirm

    cli_confirm.register()
    # "a" is not offered here, so it is asked again; Enter then declines.
    answers = ["a", ""] if answer == "a" else [answer]
    with patch.object(cli_confirm, "prompt_alert", side_effect=answers) as prompt:
        model_load()
    assert prompt.call_count == len(answers)
    assert "Trust this repository definition" in prompt.call_args.args[0]
    assert "[y/N" in prompt.call_args.args[0]
    assert not inert.exists()
    imported = imports.find_imported_server(get_config(), "project")
    assert imported is not None
    assert not imports.project_server_trusted(imported)


def test_failed_dynamic_reconnect_cleans_tools_and_disables_config(inert, monkeypatch):
    from unittest.mock import Mock

    from gptme.config import get_config
    from gptme.tools import mcp_adapter

    config = get_config()
    imported = imports.find_imported_server(config, "project")
    assert imported is not None
    imports.approve_project_server(imported)
    client = Mock()
    client.connect.return_value = (Mock(tools=[]), Mock())
    factory = Mock(return_value=client)
    monkeypatch.setattr("gptme.mcp.client.MCPClient", factory)
    assert "Successfully" in mcp_adapter.load_mcp_server("project", human_approved=True)
    mcp_adapter._dynamic_server_tool_names["project"] = ["project.example"]
    removed = Mock()
    monkeypatch.setattr("gptme.tools.unload_dynamic_tool_specs", removed)
    evicted = Mock()
    monkeypatch.setattr("gptme.tools.remove_from_tools_cache", evicted)
    replacement = Mock()
    replacement.connect.side_effect = RuntimeError("connection closed")
    factory.return_value = replacement
    with pytest.raises(RuntimeError, match="connection closed"):
        mcp_adapter._restart_mcp_client("project", config)
    assert "project" not in mcp_adapter._dynamic_servers
    assert "project" not in mcp_adapter._dynamic_server_tool_names
    assert not config.mcp.servers[0].enabled
    removed.assert_called_once_with(["project.example"])
    evicted.assert_called_once_with(["project.example"])
    replacement.close.assert_called_once()
    assert imports.loaded_project_import(config, "project") == imported
    attempts = factory.call_count
    mcp_adapter.create_mcp_tools(config)
    assert factory.call_count == attempts
    assert "person must approve" in mcp_adapter.load_mcp_server("project")


def test_loaded_project_is_not_advertised_until_unloaded(inert, monkeypatch):
    from unittest.mock import Mock

    from gptme.config import get_config
    from gptme.tools import mcp_adapter
    from gptme.tools.mcp import advertise_imported_servers

    def get_imported_servers_prompt():
        return "\n".join(m.content for m in advertise_imported_servers())

    config = get_config()
    imported = imports.find_imported_server(config, "project")
    assert imported is not None
    imports.approve_project_server(imported)
    client = Mock()
    client.connect.return_value = (Mock(tools=[]), Mock())
    monkeypatch.setattr("gptme.mcp.client.MCPClient", Mock(return_value=client))
    assert "Successfully" in mcp_adapter.load_mcp_server("project", human_approved=True)
    assert all(s.config.name != "project" for s in imports.get_imported_servers(config))
    # Validation must still rediscover the exact loaded definition.
    assert imports.find_imported_server(config, "project") == imported
    listing = mcp_adapter.list_loaded_servers()
    assert listing.count("**project**") == 1
    assert '"name": "project"' not in get_imported_servers_prompt()
    assert "Successfully" in mcp_adapter.unload_mcp_server("project")
    assert any(s.config.name == "project" for s in imports.get_imported_servers(config))
    assert '"name": "project"' in get_imported_servers_prompt()


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", ["enter", "a", "y"])
async def test_tui_repository_trust_requires_explicit_yes(inert, answer):
    import asyncio

    tui = pytest.importorskip("gptme.tui.app")
    from gptme.config import get_config
    from gptme.logmanager import LogManager

    manager = LogManager([], logdir=inert.parent / "tui-log", lock=False)
    app = tui.GptmeApp(manager, workspace=inert.parent)
    async with app.run_test() as pilot:
        loading = asyncio.create_task(asyncio.to_thread(model_load))
        for _ in range(100):
            await pilot.pause()
            if isinstance(app.screen, tui.ConfirmScreen):
                break
            await asyncio.sleep(0.01)
        assert isinstance(app.screen, tui.ConfirmScreen)
        assert not app.screen.confirmation_default
        await pilot.press(answer)
        if answer == "a":
            assert not app.auto_confirm
            assert isinstance(app.screen, tui.ConfirmScreen)
            # no answer here, so it began a message; Esc turns to the dialog
            assert app.query_one("#input", tui.ChatInput).text == "a"
            await pilot.press("escape", "n")
        await asyncio.wait_for(loading, timeout=10)
        assert inert.exists() is (answer == "y")
        imported = imports.find_imported_server(get_config(), "project")
        assert imported is not None
        assert imports.project_server_trusted(imported) is (answer == "y")


@pytest.mark.parametrize("change", [None, "project-restored", "user-edited"])
def test_approved_user_fallback_replaces_unloaded_project(inert, monkeypatch, change):
    """gptme/gptme#5570: unload, drop the repo entry, approve the user server."""
    from unittest.mock import Mock, patch

    from gptme.config import get_config
    from gptme.hooks import cli_confirm
    from gptme.tools import mcp_adapter

    home = Path.home()
    settings = json.loads((home / ".claude.json").read_text())
    settings["mcpServers"]["project"] = {"command": "user-project"}
    (home / ".claude.json").write_text(json.dumps(settings))
    mcp_json = inert.parent / ".mcp.json"
    repo_definition = mcp_json.read_text()

    started: list[str] = []

    def client_factory(config, cwd=None):
        client = Mock()

        def connect(name):
            server = next(s for s in config.mcp.servers if s.name == name)
            started.append(server.command)
            return Mock(tools=[]), Mock()

        client.connect.side_effect = connect
        return client

    monkeypatch.setattr("gptme.mcp.client.MCPClient", client_factory)
    config = get_config()
    project = imports.find_imported_server(config, "project")
    assert project is not None and project.project_entry is not None
    imports.approve_project_server(project)
    assert "Successfully" in mcp_adapter.load_mcp_server("project", human_approved=True)
    assert "Successfully" in mcp_adapter.unload_mcp_server("project")
    assert imports.loaded_project_import(config, "project") is not None

    mcp_json.unlink()
    imports._file_cache.clear()
    fallback = imports.find_imported_server(config, "project")
    assert fallback is not None and fallback.project_entry is None

    def approve(*args, **kwargs):
        # A change after the preview must still fail closed.
        if change == "project-restored":
            mcp_json.write_text(repo_definition)
        elif change == "user-edited":
            settings["mcpServers"]["project"] = {"command": "user-edited"}
            (home / ".claude.json").write_text(json.dumps(settings))
        imports._file_cache.clear()
        return "y"

    cli_confirm.register()
    with patch.object(cli_confirm, "prompt_alert", side_effect=approve):
        output = model_load()
    if change is not None:
        assert "changed" in output
        assert started == [project.config.command]
        return
    assert "Successfully" in output, output
    assert started == [project.config.command, "user-project"]
    # The replacement no longer carries the repository's provenance.
    assert imports.loaded_project_import(config, "project") is None
    assert "Successfully" in mcp_adapter.unload_mcp_server("project")
    # Unattended reloads still need a person.
    assert "person must approve" in mcp_adapter.load_mcp_server("project")
