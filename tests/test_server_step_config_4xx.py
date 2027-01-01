"""Regression tests: /step (and adjacent routes) map saved/workspace config errors to 400."""

from pathlib import Path
from unittest.mock import patch

import pytest

flask = pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from gptme.config import ChatConfig
from gptme.logmanager import LogManager
from gptme.message import Message
from gptme.server import auth as _auth_mod
from gptme.server.api_v2_sessions import SessionManager
from gptme.server.app import create_app


@pytest.fixture
def step_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    monkeypatch.setenv("GPTME_LOGS_HOME", str(logs_dir))
    monkeypatch.setenv("GPTME_SERVER_TOKEN", "test-step-config-token")
    # The token is a module-level singleton cached by earlier tests in the same
    # process; reset it so the env var above is the one the app checks.
    monkeypatch.setattr(_auth_mod, "_server_token", None)
    monkeypatch.setattr(_auth_mod, "_auth_enabled", True)
    monkeypatch.delenv("MODEL", raising=False)
    monkeypatch.delenv("GPTME_MODEL", raising=False)
    monkeypatch.delenv("GPTME_TRUST_PROJECT_SHELL", raising=False)

    app = create_app()
    app.config["TESTING"] = False
    client = app.test_client()
    headers = {"Authorization": "Bearer test-step-config-token"}

    def make_conv(
        conv_id: str,
        workspace: Path,
        *,
        config_toml: str | None = None,
        model: str | None = "openai/gpt-4o",
        tools: list[str] | None = None,
    ) -> tuple[Path, str]:
        logdir = logs_dir / conv_id
        logdir.mkdir(parents=True, exist_ok=True)
        mgr = LogManager([Message("user", "hello")], logdir=logdir, lock=False)
        mgr.write(sync=True)
        if config_toml is not None:
            (logdir / "config.toml").write_text(config_toml, encoding="utf-8")
        else:
            ChatConfig(
                workspace=workspace, model=model, tools=tools, _logdir=logdir
            ).save()
        session = SessionManager.create_session(conv_id)
        return logdir, session.id

    with patch("gptme.server.api_v2_sessions.get_default_model", return_value=None):
        yield client, headers, logs_dir, make_conv


def _line_count(logdir: Path) -> int:
    return len((logdir / "conversation.jsonl").read_text(encoding="utf-8").splitlines())


def test_step_missing_workspace_returns_400_without_persisting(tmp_path, step_client):
    client, headers, _, make_conv = step_client
    ws = tmp_path / "ws_deleted"
    ws.mkdir()
    logdir, sid = make_conv("c-missing-ws", ws)
    ws.rmdir()

    session = SessionManager.get_session(sid)
    assert session is not None
    session.step_seq = 5
    before = _line_count(logdir)

    resp = client.post(
        "/api/v2/conversations/c-missing-ws/step",
        json={"session_id": sid, "model": "openai/gpt-4o"},
        headers=headers,
    )
    assert resp.status_code == 400
    assert "does not exist" in resp.get_json()["error"]
    assert _line_count(logdir) == before
    assert session.generating is False
    assert session.step_seq == 5


def test_step_file_workspace_returns_400_without_persisting(tmp_path, step_client):
    client, headers, _, make_conv = step_client
    ws = tmp_path / "ws_file"
    ws.mkdir()
    logdir, sid = make_conv("c-file-ws", ws)
    ws.rmdir()
    ws.write_text("not a directory", encoding="utf-8")

    before = _line_count(logdir)
    resp = client.post(
        "/api/v2/conversations/c-file-ws/step",
        json={"session_id": sid, "model": "openai/gpt-4o"},
        headers=headers,
    )
    assert resp.status_code == 400
    assert "not a directory" in resp.get_json()["error"]
    assert _line_count(logdir) == before


def test_step_unknown_saved_tool_is_skipped(tmp_path, step_client):
    """A saved tool that no longer exists is skipped on resume, not a 400."""
    client, headers, _, make_conv = step_client
    ws = tmp_path / "ws_tool"
    ws.mkdir()
    _, sid = make_conv("c-bad-tool", ws, tools=["nosuch_tool_xyz"])

    def start_worker(**kwargs):
        # Stand-in for the generation thread: report progress like a real start.
        SessionManager.add_event(
            "c-bad-tool", {"type": "generation_progress", "token": ""}
        )

    with patch(
        "gptme.server.api_v2_sessions._start_step_thread", side_effect=start_worker
    ) as started:
        resp = client.post(
            "/api/v2/conversations/c-bad-tool/step",
            json={"session_id": sid, "model": "openai/gpt-4o"},
            headers=headers,
        )
    # Tool setup passed; the step reaches the generation worker with the saved list skipped.
    assert resp.status_code == 200, resp.get_data(as_text=True)
    assert "nosuch_tool_xyz" not in resp.get_data(as_text=True)
    started.assert_called_once()


def test_step_missing_tool_file_returns_400(tmp_path, step_client):
    client, headers, _, make_conv = step_client
    ws = tmp_path / "ws_tool_file"
    ws.mkdir()
    missing = tmp_path / "missing_tool.py"
    logdir, sid = make_conv("c-missing-tool-file", ws, tools=[str(missing)])

    before = _line_count(logdir)
    resp = client.post(
        "/api/v2/conversations/c-missing-tool-file/step",
        json={"session_id": sid, "model": "openai/gpt-4o"},
        headers=headers,
    )
    assert resp.status_code == 400
    assert "missing_tool.py" in resp.get_json()["error"]
    assert _line_count(logdir) == before


def test_step_broken_syntax_tool_file_returns_400(tmp_path, step_client):
    client, headers, _, make_conv = step_client
    ws = tmp_path / "ws_bad_py"
    ws.mkdir()
    bad_py = tmp_path / "broken_tool.py"
    bad_py.write_text("def broken(:\n", encoding="utf-8")
    logdir, sid = make_conv("c-broken-tool-file", ws, tools=[str(bad_py)])

    before = _line_count(logdir)
    resp = client.post(
        "/api/v2/conversations/c-broken-tool-file/step",
        json={"session_id": sid, "model": "openai/gpt-4o"},
        headers=headers,
    )
    assert resp.status_code == 400
    assert "broken_tool.py" in resp.get_json()["error"]
    assert _line_count(logdir) == before


def test_step_tool_file_reading_saved_env_at_import_passes_precheck(tmp_path):
    """A custom tool may read the conversation's saved [env] while being imported.

    The worker sets config.chat before importing tools; the precheck must too,
    or it 400s a step that would have run.
    """
    from gptme.server.api_v2_common import _step_config_error

    ws = tmp_path / "ws_env_tool"
    ws.mkdir()
    tool_py = tmp_path / "env_tool.py"
    tool_py.write_text(
        "from gptme.config import get_config\n"
        "get_config().get_env_required('CUSTOM_STEP_KEY')\n"
        "from gptme.tools.base import ToolSpec\n"
        "tool = ToolSpec(name='env_tool', desc='env tool')\n",
        encoding="utf-8",
    )
    cfg = ChatConfig(
        workspace=ws,
        model="openai/gpt-4o",
        tools=[str(tool_py)],
        env={"CUSTOM_STEP_KEY": "saved-value"},
    )
    with flask.Flask(__name__).app_context():
        assert _step_config_error(cfg) is None


@pytest.mark.parametrize(
    ("selector", "interactive", "valid"),
    [
        ("+finisher", False, True),
        ("+finisher", True, False),
        ("-complete,+finisher", False, False),
    ],
)
def test_step_relative_tools_match_initialization_companions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    selector: str,
    interactive: bool,
    valid: bool,
) -> None:
    """Autonomous defaults include complete before companion validation."""
    from gptme.config import Config, set_config
    from gptme.server.api_v2_common import _step_config_error
    from gptme.tools import UnknownToolError, clear_tools, init_tools
    from gptme.tools.base import ToolSpec

    available = [
        ToolSpec(name="read", desc="read"),
        ToolSpec(name="complete", desc="complete", disabled_by_default=True),
        ToolSpec(
            name="finisher",
            desc="finish",
            disabled_by_default=True,
            requires_tools=["complete"],
        ),
    ]
    monkeypatch.setattr("gptme.tools.get_available_tools", lambda **kw: available)
    cfg = ChatConfig(workspace=tmp_path, tools=[selector], interactive=interactive)
    config = Config.from_workspace(workspace=tmp_path)
    config.chat = cfg
    set_config(config)
    clear_tools()
    try:
        if valid:
            assert {t.name for t in init_tools(cfg.tools, include_mcp=False)} == {
                "read",
                "complete",
                "finisher",
            }
        else:
            with pytest.raises(UnknownToolError, match="requires 'complete'"):
                init_tools(cfg.tools, include_mcp=False)
        with flask.Flask(__name__).app_context():
            error = _step_config_error(cfg)
            if valid:
                assert error is None
            else:
                assert error is not None
                assert error[1] == 400
                assert "requires 'complete'" in error[0].get_json()["error"]
        assert cfg.tools == [selector]
    finally:
        clear_tools()


@pytest.mark.parametrize(
    "toml_body",
    [
        "[broken\nfoo = !!!",
        "[context.selector]\nmax_selected = -1\n",
    ],
    ids=["syntax-error", "invalid-selector-cap"],
)
@pytest.mark.parametrize("with_model", [True, False], ids=["with-model", "no-model"])
def test_step_invalid_project_gptme_toml_returns_400(
    tmp_path, step_client, toml_body: str, with_model: bool
):
    client, headers, _, make_conv = step_client
    ws = tmp_path / f"ws_bad_toml_{with_model}"
    ws.mkdir()
    (ws / "gptme.toml").write_text(toml_body, encoding="utf-8")
    conv_id = f"c-bad-toml-{with_model}"
    logdir, sid = make_conv(conv_id, ws, model="openai/gpt-4o" if with_model else None)

    before = _line_count(logdir)
    payload = {"session_id": sid}
    if with_model:
        payload["model"] = "openai/gpt-4o"
    resp = client.post(
        f"/api/v2/conversations/{conv_id}/step", json=payload, headers=headers
    )
    assert resp.status_code == 400
    assert "Invalid project config" in resp.get_json()["error"]
    assert _line_count(logdir) == before


def test_rerun_put_and_patch_invalid_project_toml_return_400(tmp_path, step_client):
    client, headers, logs_dir, make_conv = step_client
    ws = tmp_path / "ws_bad_toml_routes"
    ws.mkdir()
    (ws / "gptme.toml").write_text(
        "[context.selector]\nmax_selected = -1\n", encoding="utf-8"
    )
    _, sid = make_conv("c-routes-bad-toml", ws)

    r_rerun = client.post(
        "/api/v2/conversations/c-routes-bad-toml/rerun",
        json={"session_id": sid},
        headers=headers,
    )
    assert r_rerun.status_code == 400
    assert "Invalid project config" in r_rerun.get_json()["error"]

    r_patch = client.patch(
        "/api/v2/conversations/c-routes-bad-toml/config",
        json={"chat": {"name": "renamed"}},
        headers=headers,
    )
    assert r_patch.status_code == 400
    assert "Invalid project config" in r_patch.get_json()["error"]

    r_put = client.put(
        "/api/v2/conversations/c-create-bad-toml",
        json={
            "prompt": "hi",
            "config": {"chat": {"workspace": str(ws), "model": "openai/gpt-4o"}},
        },
        headers=headers,
    )
    assert r_put.status_code == 400
    assert "Invalid project config" in r_put.get_json()["error"]
    # Failed create must clean up its logdir so retrying after fixing gptme.toml works
    assert not (logs_dir / "c-create-bad-toml").exists()


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("temperature", -0.1),
        ("temperature", 2.1),
        ("top_p", -0.1),
        ("top_p", 1.1),
    ],
)
def test_out_of_range_sampling_params_are_rejected_when_set_but_repaired_when_saved(
    tmp_path, step_client, field: str, bad_value: float
):
    # Setting a bad value through the API is still an error ...
    with pytest.raises(ValueError, match=field):
        ChatConfig.from_dict({"chat": {field: bad_value}})

    # ... but one already saved in a conversation's config.toml no longer blocks
    # it: the default is used, and the conversation can run and be fixed.
    client, headers, _, make_conv = step_client
    ws = tmp_path / f"ws_{field}_{bad_value}"
    ws.mkdir()
    conv_id = f"c-{field}-{str(bad_value).replace('.', '_').replace('-', 'neg')}"
    logdir, sid = make_conv(
        conv_id,
        ws,
        config_toml=f'[chat]\nworkspace = "{ws}"\nmodel = "openai/gpt-4o"\n{field} = {bad_value}\n',
    )
    assert getattr(ChatConfig.from_logdir(logdir), field) is None

    def start_worker(**kwargs):
        # Stand-in for the generation thread: report progress like a real start.
        SessionManager.add_event(conv_id, {"type": "generation_progress", "token": ""})

    with patch(
        "gptme.server.api_v2_sessions._start_step_thread", side_effect=start_worker
    ) as started:
        resp = client.post(
            f"/api/v2/conversations/{conv_id}/step",
            json={"session_id": sid, "model": "openai/gpt-4o"},
            headers=headers,
        )
    assert resp.status_code == 200, resp.get_data(as_text=True)
    started.assert_called_once()


def test_step_allows_mcp_and_glob_tool_names_without_false_400(tmp_path, step_client):
    """MCP server.tool names and MCP-only globs must pass _step_config_error."""
    from gptme.server.api_v2_common import _step_config_error

    ws = tmp_path / "ws_mcp_ok"
    ws.mkdir()
    cfg = ChatConfig(
        workspace=ws, model="openai/gpt-4o", tools=["myserver.mytool", "discord*"]
    )
    assert _step_config_error(cfg) is None


def test_step_direct_non_directory_workspace_releases_session(tmp_path, step_client):
    """Background wake/A2A step() also handles a non-directory workspace cleanly."""
    from gptme.server.session_step import step

    _, _, _, make_conv = step_client
    ws = tmp_path / "ws_direct_file"
    ws.mkdir()
    _, sid = make_conv("c-direct-file-ws", ws)
    ws.rmdir()
    ws.write_text("file", encoding="utf-8")

    session = SessionManager.get_session(sid)
    assert session is not None
    session.step_seq = 1
    session.generating = True

    step(
        conversation_id="c-direct-file-ws",
        session=session,
        model="openai/gpt-4o",
        workspace=ws,
        step_seq=1,
    )
    assert session.generating is False
    assert session.last_error is not None
    assert "not a directory" in session.last_error


def test_step_without_a_model_saves_the_reason_once(tmp_path, step_client):
    """The explanation is still in the conversation after a page reload."""
    client, headers, _, make_conv = step_client
    workspace = tmp_path / "ws"
    workspace.mkdir()
    logdir, session_id = make_conv("no-model", workspace, model=None)

    for _ in range(2):
        response = client.post(
            "/api/v2/conversations/no-model/step",
            json={"session_id": session_id},
            headers=headers,
        )
        assert response.status_code == 400
        assert "No model specified" in response.get_json()["error"]

    messages = LogManager.load(logdir, lock=False).log.messages
    assert [m.role for m in messages] == ["user", "system"]
    assert messages[-1].content == "Error: No model specified and no default model set"
