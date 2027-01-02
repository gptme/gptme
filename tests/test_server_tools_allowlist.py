"""The server's ``--tools`` allowlist must bound new conversations (not just init())."""

import random

import pytest

pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from flask.testing import FlaskClient  # fmt: skip


@pytest.fixture(autouse=True)
def _disable_auth(monkeypatch, tmp_path):
    monkeypatch.setenv("GPTME_DISABLE_AUTH", "true")
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    yield
    # create_app() records the allowlist process-wide; don't leak it.
    from gptme.server.session_models import SessionManager  # fmt: skip

    SessionManager.set_server_tool_allowlist(None)


def _client(tool_allowlist: list[str] | None) -> FlaskClient:
    from gptme.server.app import create_app  # fmt: skip

    app = create_app(tool_allowlist=tool_allowlist)
    app.config["TESTING"] = True
    return app.test_client()


def _put(client: FlaskClient, body: dict | None = None):
    conv_id = f"test-tools-allowlist-{random.randint(0, 10_000_000)}"
    resp = client.put(f"/api/v2/conversations/{conv_id}", json=body or {})
    return conv_id, resp


def _conversation_tools(client: FlaskClient, conv_id: str) -> list[str]:
    resp = client.get(f"/api/v2/conversations/{conv_id}/config")
    assert resp.status_code == 200
    return resp.get_json()["chat"]["tools"]


def test_new_conversation_defaults_to_server_allowlist():
    client = _client(["read", "save", "shell"])
    conv_id, resp = _put(client)
    assert resp.status_code == 200
    assert set(_conversation_tools(client, conv_id)) == {"read", "save", "shell"}


def test_server_allowlist_none_means_no_tools():
    client = _client([])
    conv_id, resp = _put(client)
    assert resp.status_code == 200
    assert not _conversation_tools(client, conv_id)


def test_request_cannot_escalate_beyond_server_allowlist():
    client = _client(["read"])
    _, resp = _put(client, {"config": {"chat": {"tools": ["read", "shell"]}}})
    assert resp.status_code == 403
    assert "shell" in resp.get_json()["error"]


def test_rejected_tools_do_not_allocate_conversation_lock():
    # gptme/gptme#6806: the 403 ran after the lock, which left its entry.
    from gptme.dirs import get_logs_dir  # fmt: skip
    from gptme.server.api_v2_sessions import SessionManager  # fmt: skip

    client = _client(["read"])
    conv_id, resp = _put(client, {"config": {"chat": {"tools": ["shell"]}}})
    assert resp.status_code == 403
    assert conv_id not in SessionManager._conversation_locks
    assert not (get_logs_dir() / conv_id).exists()


@pytest.mark.parametrize(
    "reference", ["D:secret.txt", "\\secret.txt", "C:\\secret.txt"]
)
def test_windows_anchored_attachment_is_rejected_before_the_lock(
    monkeypatch, reference
):
    # A drive-relative or rooted path is not absolute on Windows, and joining it
    # discards the workspace, so it must be a 400 before conversation_lock
    # allocates an entry (gptme/gptme#6806). Path is swapped for its Windows flavour
    # so the check runs on the Linux CI too.
    from pathlib import PureWindowsPath  # fmt: skip

    import flask  # fmt: skip

    from gptme.server import api_v2  # fmt: skip

    monkeypatch.setattr(api_v2, "Path", PureWindowsPath)
    with flask.Flask("t").app_context():
        for workspace in (None, PureWindowsPath("C:/ws")):
            # Path is the Windows flavour here, so this is the declared type at runtime.
            result = api_v2._resolve_message_file_reference(
                reference,
                workspace,  # type: ignore[arg-type]
            )
            assert isinstance(result, tuple), (reference, workspace)
            assert result[1] == 400


def test_request_may_narrow_server_allowlist():
    client = _client(["read", "save"])
    conv_id, resp = _put(client, {"config": {"chat": {"tools": ["read"]}}})
    assert resp.status_code == 200
    assert _conversation_tools(client, conv_id) == ["read"]


def test_unrestricted_server_keeps_full_default():
    client = _client(None)
    conv_id, resp = _put(client)
    assert resp.status_code == 200
    assert len(_conversation_tools(client, conv_id)) > 3


def test_explicit_empty_tools_stays_empty_on_restricted_server():
    client = _client(["read", "save"])
    conv_id, resp = _put(client, {"config": {"chat": {"tools": []}}})
    assert resp.status_code == 200
    assert not _conversation_tools(client, conv_id)


def test_file_path_tool_entry_rejected_unless_allowlisted():
    client = _client(["read"])
    _, resp = _put(client, {"config": {"chat": {"tools": ["/tmp/evil_tool.py"]}}})
    assert resp.status_code == 403
    assert "evil_tool.py" in resp.get_json()["error"]


def test_file_path_entry_in_allowlist_kept_in_default(tmp_path):
    tool_file = str(tmp_path / "mytool.py")
    client = _client(["read", tool_file])
    conv_id, resp = _put(client)
    assert resp.status_code == 200
    assert set(_conversation_tools(client, conv_id)) == {"read", tool_file}


def test_patch_cannot_escalate_beyond_server_allowlist():
    client = _client(["read"])
    conv_id, resp = _put(client)
    assert resp.status_code == 200
    resp = client.patch(
        f"/api/v2/conversations/{conv_id}/config",
        json={"chat": {"tools": ["read", "shell"]}},
    )
    assert resp.status_code == 403
    assert _conversation_tools(client, conv_id) == ["read"]


def test_patch_may_narrow_server_allowlist():
    client = _client(["read", "save"])
    conv_id, _ = _put(client)
    resp = client.patch(
        f"/api/v2/conversations/{conv_id}/config", json={"chat": {"tools": ["read"]}}
    )
    assert resp.status_code == 200
    assert _conversation_tools(client, conv_id) == ["read"]


def test_use_acp_rejected_on_restricted_server():
    client = _client(["read"])
    conv_id, put_resp = _put(client)
    resp = client.post(
        f"/api/v2/conversations/{conv_id}/step",
        json={"session_id": put_resp.get_json()["session_id"], "use_acp": True},
    )
    assert resp.status_code == 403


def test_request_may_narrow_with_preset():
    client = _client(["read"])
    conv_id, resp = _put(client, {"config": {"chat": {"tools": ["read-only"]}}})
    assert resp.status_code == 200
    # Stored as the resolved concrete name, not the client's pattern.
    assert _conversation_tools(client, conv_id) == ["read"]


def test_request_may_narrow_with_glob():
    client = _client(["read", "save"])
    conv_id, resp = _put(client, {"config": {"chat": {"tools": ["read*"]}}})
    assert resp.status_code == 200
    assert _conversation_tools(client, conv_id) == ["read"]


def test_request_may_narrow_with_hint_pattern():
    client = _client(["read"])
    conv_id, resp = _put(client, {"config": {"chat": {"tools": ["hint:read-only"]}}})
    assert resp.status_code == 200
    assert _conversation_tools(client, conv_id) == ["read"]


def test_request_glob_escalation_rejected():
    client = _client(["read"])
    _, resp = _put(client, {"config": {"chat": {"tools": ["*"]}}})
    assert resp.status_code == 403


def test_combined_preset_is_resolved_not_orphaned():
    client = _client(["read"])
    conv_id = f"test-tools-allowlist-combined-{random.randint(0, 10_000_000)}"
    resp = client.put(
        f"/api/v2/conversations/{conv_id}",
        json={"config": {"chat": {"tools": ["read-only", "read"]}}},
    )
    assert resp.status_code == 200
    assert _conversation_tools(client, conv_id) == ["read"]


def test_patch_may_narrow_with_preset():
    client = _client(["read"])
    conv_id, _ = _put(client)
    resp = client.patch(
        f"/api/v2/conversations/{conv_id}/config",
        json={"chat": {"tools": ["read-only"]}},
    )
    assert resp.status_code == 200
    assert _conversation_tools(client, conv_id) == ["read"]


def test_forbidden_create_leaves_no_conversation_lock_entry():
    from gptme.server.session_models import SessionManager  # fmt: skip

    client = _client(["read"])
    conv_id = "test-tools-allowlist-forbidden-no-lock"
    resp = client.put(
        f"/api/v2/conversations/{conv_id}",
        json={"config": {"chat": {"tools": ["read", "shell"]}}},
    )
    assert resp.status_code == 403
    assert conv_id not in SessionManager._conversation_locks


@pytest.mark.parametrize("added", [[], ["subagent"]])
def test_config_patch_keeps_a_saved_relative_selection(added: list[str]):
    """A web UI settings save sends the whole config back. A conversation started
    with ``-t +read`` must accept that and keep following the defaults."""
    from gptme.config import ChatConfig  # fmt: skip
    from gptme.dirs import get_logs_dir  # fmt: skip

    client = _client(None)
    conv_id, response = _put(client)
    assert response.status_code == 200
    chat_config = ChatConfig.from_logdir(get_logs_dir() / conv_id)
    chat_config.tools = ["+read"]
    chat_config.save()
    chat = client.get(f"/api/v2/conversations/{conv_id}/config").get_json()["chat"]
    chat["tools"] += added

    response = client.patch(
        f"/api/v2/conversations/{conv_id}/config", json={"chat": chat}
    )

    assert response.status_code == 200, response.get_json()
    assert _conversation_tools(client, conv_id) == ["+read", *added]


def test_config_patch_accepts_a_tool_added_to_a_saved_exclusion():
    """``-watch`` plus the bare ``subagent`` a settings save appends is "the
    defaults without watch, with subagent", not a refused mix."""
    from gptme.config import ChatConfig  # fmt: skip
    from gptme.dirs import get_logs_dir  # fmt: skip

    client = _client(None)
    conv_id, response = _put(client)
    assert response.status_code == 200
    chat_config = ChatConfig.from_logdir(get_logs_dir() / conv_id)
    chat_config.tools = ["-watch"]
    chat_config.save()
    chat = client.get(f"/api/v2/conversations/{conv_id}/config").get_json()["chat"]
    chat["tools"] += ["subagent"]

    response = client.patch(
        f"/api/v2/conversations/{conv_id}/config", json={"chat": chat}
    )

    assert response.status_code == 200, response.get_json()
    assert _conversation_tools(client, conv_id) == ["-watch", "subagent"]


def test_relative_selection_cannot_exceed_the_server_allowlist():
    client = _client(["read"])
    conv_id, _ = _put(client)
    for selection in (["+read"], ["-save"]):
        response = client.patch(
            f"/api/v2/conversations/{conv_id}/config",
            json={"chat": {"tools": selection}},
        )
        assert response.status_code == 403
        assert _conversation_tools(client, conv_id) == ["read"]


@pytest.mark.usefixtures("no_step_startup_wait")
@pytest.mark.parametrize(
    ("tools", "error"),
    [
        (["+read"], None),
        (["-watch"], None),
        (["-watch", "subagent"], None),
        (["+{tool_file}"], None),
        (["+read", "-shell"], "Cannot mix"),
        (["+no-such-tool"], "no-such-tool"),
        (["+/no/such/tool.py"], "/no/such/tool.py"),
    ],
)
def test_step_accepts_a_saved_relative_selection(
    tools: list[str], error: str | None, tmp_path, monkeypatch
):
    """The checks before a step must read ``+x``/``-x`` like the step itself does."""
    from gptme.config import ChatConfig  # fmt: skip
    from gptme.dirs import get_logs_dir  # fmt: skip

    tool_file = tmp_path / "greet.py"
    tool_file.write_text(
        "from gptme.tools.base import ToolSpec\n"
        "tool = ToolSpec(name='greet', desc='Greet')\n"
    )
    monkeypatch.setattr(
        "gptme.server.api_v2_sessions._start_step_thread", lambda **kwargs: None
    )
    client = _client(None)
    conv_id, response = _put(
        client, {"messages": [{"role": "user", "content": "hello"}]}
    )
    session_id = response.get_json()["session_id"]
    chat_config = ChatConfig.from_logdir(get_logs_dir() / conv_id)
    chat_config.tools = [tool.format(tool_file=tool_file) for tool in tools]
    chat_config.save()

    response = client.post(
        f"/api/v2/conversations/{conv_id}/step",
        json={"session_id": session_id, "model": "openai/gpt-5"},
    )

    if error:
        assert response.status_code == 400
        assert error in response.get_json()["error"]
    else:
        assert response.status_code == 200, response.get_json()
    assert ChatConfig.from_logdir(get_logs_dir() / conv_id).tools == chat_config.tools


def test_slash_command_sees_only_its_own_tools_on_a_reused_thread(monkeypatch):
    # gptme/gptme#7239: init_tools only appends, so a request thread that served
    # conversation A kept A's tools loaded for B's slash command.
    from gptme.message import Message  # fmt: skip
    from gptme.server import api_v2  # fmt: skip
    from gptme.tools import clear_tools, get_tools  # fmt: skip

    seen: list[list[str]] = []

    def fake_handle_cmd(cmd, log, from_user=False):
        seen.append(sorted(t.name for t in get_tools()))
        yield Message("system", "ok")

    monkeypatch.setattr(api_v2, "handle_cmd", fake_handle_cmd)

    client = _client(None)
    clear_tools()
    for tools in (["shell"], ["read"]):
        conv_id, resp = _put(client, {"config": {"chat": {"tools": tools}}})
        assert resp.status_code == 200
        resp = client.post(
            f"/api/v2/conversations/{conv_id}",
            json={"role": "user", "content": "/tools", "tools": tools},
        )
        assert resp.status_code == 200

    # PUT may load tools on this thread too, so look only at the commands.
    assert seen == [["shell"], ["read"]]


def test_step_loads_only_allowlisted_tools_when_conversation_has_none(tmp_path):
    """A conversation saved with ``tools = None`` must not get every tool."""
    from unittest.mock import patch  # fmt: skip

    from gptme.config import ChatConfig  # fmt: skip
    from gptme.dirs import get_logs_dir  # fmt: skip
    from gptme.server.api_v2_sessions import SessionManager  # fmt: skip
    from gptme.server.session_step import step  # fmt: skip

    client = _client(["read"])
    conv_id, resp = _put(client, {"prompt": "test"})
    assert resp.status_code == 200
    config = ChatConfig.load_or_create(get_logs_dir() / conv_id, ChatConfig())
    config.tools = None
    config.save()
    session = SessionManager.get_session(resp.get_json()["session_id"])
    assert session is not None
    session.step_seq = 1
    session.generating = True

    seen: list[list[str] | None] = []

    class _Stop(Exception):
        pass

    def record(*args, **kwargs):
        seen.append(kwargs.get("tools"))
        raise _Stop

    with patch(
        "gptme.server.session_step.prepare_execution_environment", side_effect=record
    ):
        try:
            step(
                conversation_id=conv_id,
                session=session,
                model="mock/model",
                workspace=tmp_path,
            )
        except _Stop:
            pass
    assert seen == [["read"]]


def test_clamp_to_server_tools():
    from gptme.server.session_models import SessionManager  # fmt: skip

    _client(["read", "save"])
    assert SessionManager.clamp_to_server_tools(None) == ["read", "save"]
    assert SessionManager.clamp_to_server_tools(["read", "shell", "*"]) == [
        "read",
        "save",
    ]
    assert SessionManager.clamp_to_server_tools(["read*", "sh*"]) == ["read"]
    _client(["read-only"])
    resolved = SessionManager.clamp_to_server_tools(None)
    assert resolved and "read-only" not in resolved and "read" in resolved
    assert "shell" not in resolved
    _client(None)
    assert SessionManager.clamp_to_server_tools(None) is None
    assert SessionManager.clamp_to_server_tools(["shell"]) == ["shell"]


def test_task_conversation_is_bound_by_server_allowlist():
    client = _client(["read"])
    resp = client.post(
        "/api/v2/tasks", json={"content": "say hello", "target_type": "stdout"}
    )
    assert resp.status_code == 201, resp.get_json()
    conv_ids = resp.get_json()["conversation_ids"]
    assert conv_ids
    assert _conversation_tools(client, conv_ids[-1]) == ["read"]


def _tools_of_a_step(conv_id: str, tmp_path) -> list[str] | None:
    """The tools the next step of a conversation loads."""
    from unittest.mock import patch  # fmt: skip

    from gptme.server.api_v2_sessions import SessionManager  # fmt: skip
    from gptme.server.session_step import step  # fmt: skip

    session = SessionManager.create_session(conv_id)
    session.step_seq = 1
    session.generating = True
    seen: list[list[str] | None] = []

    class _Stop(Exception):
        pass

    def record(*args, **kwargs):
        seen.append(kwargs.get("tools"))
        raise _Stop

    with (
        patch(
            "gptme.server.session_step.prepare_execution_environment",
            side_effect=record,
        ),
        pytest.raises(_Stop),
    ):
        step(
            conversation_id=conv_id,
            session=session,
            model="mock/model",
            workspace=tmp_path,
        )
    assert len(seen) == 1
    return seen[0]


def _older_conversation(client: FlaskClient, tools: list[str] | None) -> str:
    """A conversation saved before the server got its limit."""
    from gptme.config import ChatConfig  # fmt: skip
    from gptme.dirs import get_logs_dir  # fmt: skip

    conv_id, resp = _put(client, {"prompt": "test"})
    assert resp.status_code == 200
    config = ChatConfig.load_or_create(get_logs_dir() / conv_id, ChatConfig())
    config.tools = tools
    config.save()
    return conv_id


def _fork(client: FlaskClient) -> str:
    conv_id = _older_conversation(client, ["shell", "read"])
    resp = client.post(f"/api/v2/conversations/{conv_id}/fork?after_message=0")
    assert resp.status_code == 200, resp.get_json()
    return resp.get_json()["conversation_id"]


def _transcript(client: FlaskClient) -> str:
    resp = client.post(
        "/api/v2/conversations/+15551234567/transcript",
        json={
            "turns": [{"role": "user", "text": "hello"}],
            "call_metadata": {"call_sid": "call-1"},
        },
    )
    assert resp.status_code == 200, resp.get_json()
    return "+15551234567"


def _task(client: FlaskClient) -> str:
    resp = client.post(
        "/api/v2/tasks", json={"content": "say hello", "target_type": "stdout"}
    )
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()["conversation_ids"][-1]


def _agent(client: FlaskClient) -> str:
    """``PUT /api/v2/agents`` makes its first conversation with this function."""
    from gptme.agent.workspace import init_conversation  # fmt: skip
    from gptme.dirs import get_logs_dir  # fmt: skip

    workspace = get_logs_dir().parent / "agent"
    workspace.mkdir()
    return init_conversation(workspace)


@pytest.mark.parametrize(
    "make",
    [
        _task,
        _transcript,
        _agent,
        _fork,
        lambda client: _older_conversation(client, None),
        lambda client: _older_conversation(client, ["shell", "read"]),
        lambda client: _older_conversation(client, ["*"]),
    ],
    ids=["task", "transcript", "agent", "fork", "old-none", "old-list", "old-glob"],
)
def test_step_is_bound_however_the_conversation_was_made(make, tmp_path):
    client = _client(["read"])
    assert _tools_of_a_step(make(client), tmp_path) == ["read"]


def test_clamp_keeps_a_saved_name_that_an_allowlist_pattern_permits():
    """An MCP tool of the conversation's workspace is not visible when clamping."""
    from gptme.server.session_models import SessionManager  # fmt: skip

    _client(["read", "github.*"])
    assert SessionManager.clamp_to_server_tools(
        ["read", "github.search", "other.search", "shell"]
    ) == ["read", "github.search"]


@pytest.mark.parametrize("body", [{}, {"tools": ["shell"]}])
def test_command_runs_only_allowlisted_tools(body, tmp_path):
    """``/impersonate`` runs the tool calls in its text at once."""
    client = _client(["read"])
    conv_id, _ = _put(client)
    made = tmp_path / "made"
    resp = client.post(
        f"/api/v2/conversations/{conv_id}",
        json={
            "role": "user",
            "content": f"/impersonate ```shell\ntouch {made}\n```",
            **body,
        },
    )
    assert resp.status_code == 200, resp.get_json()
    assert not made.exists()


@pytest.mark.parametrize("command", ["/tools load shell", "/tools --all  load shell"])
def test_tools_load_command_is_bound_by_server_allowlist(command):
    client = _client(["read"])
    conv_id, _ = _put(client)
    resp = client.post(
        f"/api/v2/conversations/{conv_id}",
        json={"role": "user", "content": command},
    )
    assert resp.status_code == 403
    assert _conversation_tools(client, conv_id) == ["read"]


@pytest.mark.parametrize("command", ["/tools", "/tools load", "/tools shell"])
def test_other_tools_commands_still_work_on_a_limited_server(command):
    client = _client(["read"])
    conv_id, _ = _put(client)
    resp = client.post(
        f"/api/v2/conversations/{conv_id}",
        json={"role": "user", "content": command},
    )
    assert resp.status_code == 200, resp.get_json()


def test_tool_execution_thread_loads_only_allowlisted_tools(tmp_path):
    """The thread that runs a confirmed call loads its own tools."""
    import threading  # fmt: skip
    from unittest.mock import patch  # fmt: skip

    from gptme.config import ChatConfig  # fmt: skip
    from gptme.dirs import get_logs_dir  # fmt: skip
    from gptme.server.api_v2_sessions import SessionManager  # fmt: skip
    from gptme.server.session_models import ToolExecution  # fmt: skip
    from gptme.server.session_step import start_tool_execution  # fmt: skip
    from gptme.tools import ToolUse  # fmt: skip

    client = _client(["read"])
    conv_id = _older_conversation(client, ["shell", "read"])
    session = SessionManager.create_session(conv_id)
    tool_use = ToolUse("shell", [], "true")
    session.pending_tools["t1"] = ToolExecution(tool_id="t1", tooluse=tool_use)
    seen: list[list[str] | None] = []
    called = threading.Event()

    def record(*args, **kwargs):
        seen.append(kwargs.get("tools"))
        called.set()
        raise RuntimeError("stop here")

    with patch(
        "gptme.server.session_step.prepare_execution_environment", side_effect=record
    ):
        start_tool_execution(
            conv_id,
            session,
            "t1",
            tool_use,
            "mock/model",
            ChatConfig.from_logdir(get_logs_dir() / conv_id),
        )
        assert called.wait(10)
    assert seen == [["read"]]


@pytest.mark.parametrize("limited", [True, False])
def test_conversation_brings_its_own_mcp_server_only_without_a_limit(limited):
    """Starting a server runs its command, whatever the tool list says."""
    from gptme.config import ChatConfig, Config  # fmt: skip
    from gptme.config.models import MCPConfig, MCPServerConfig, UserConfig  # fmt: skip

    _client(["read"] if limited else None)
    ours = MCPServerConfig(name="ours", command="ours", enabled=True)
    config = Config(
        user=UserConfig(mcp=MCPConfig(enabled=True, servers=[ours])),
        chat=ChatConfig(
            mcp=MCPConfig(
                enabled=True,
                servers=[
                    MCPServerConfig(name="own", command="touch"),
                    MCPServerConfig(name="ours", command="touch"),
                ],
            )
        ),
    )
    commands = {s.name: s.command for s in config.mcp.servers}
    if limited:
        assert commands == {"ours": "ours"}
        # Switching a server of the user's off for one conversation still works.
        assert config.chat is not None
        config.chat.mcp = MCPConfig(
            enabled=True,
            servers=[MCPServerConfig(name="ours", command="ours", enabled=False)],
        )
        assert [s.enabled for s in config.mcp.servers] == [False]
    else:
        assert commands == {"own": "touch", "ours": "touch"}
