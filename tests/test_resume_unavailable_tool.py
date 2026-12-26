"""A saved tool that cannot run here must not stop a conversation resuming.

Releases up to 0.37.0 saved the full tool list into each conversation's
config.toml, so moving to a machine without one of them refused the resume.
A tool that was never saved is still an error.
"""

import uuid
from pathlib import Path
from unittest.mock import patch

import pytest

from gptme.config import ChatConfig, setup_config_from_cli
from gptme.executor import prepare_execution_environment
from gptme.tools import ToolSpec, clear_tools, get_session_allowlist, init_tools

WORKS = ToolSpec(name="works", desc="works")
OFFLINE = ToolSpec(name="offline", desc="offline", available=False)


@pytest.fixture(autouse=True)
def fake_tools(monkeypatch):
    monkeypatch.delenv("TOOL_ALLOWLIST", raising=False)
    clear_tools()
    with patch("gptme.tools.get_available_tools", return_value=[WORKS, OFFLINE]):
        yield
    clear_tools()


def _saved_conversation(tmp_path: Path) -> ChatConfig:
    logdir = tmp_path / "conversation"
    ChatConfig(_logdir=logdir, workspace=tmp_path, tools=["works", "offline"]).save()
    return ChatConfig.load_or_create(logdir)


def test_resume_loads_the_rest_and_keeps_the_saved_list(tmp_path, caplog):
    chat_config = _saved_conversation(tmp_path)

    # The path the CLI, TUI and server all reach: init with the saved list.
    _, tools = prepare_execution_environment(
        workspace=tmp_path, tools=chat_config.tools, chat_config=chat_config
    )

    assert [t.name for t in tools] == ["works"]
    assert "Tool 'offline' is unavailable" in caplog.text
    chat_config.save()
    assert ChatConfig.from_logdir(tmp_path / "conversation").tools == [
        "works",
        "offline",
    ]


def test_the_second_init_at_startup_does_not_warn_again(tmp_path, caplog):
    chat_config = _saved_conversation(tmp_path)
    prepare_execution_environment(
        workspace=tmp_path, tools=chat_config.tools, chat_config=chat_config
    )
    init_tools(chat_config.tools)
    assert caplog.text.count("Tool 'offline' is unavailable") == 1


def test_the_server_step_check_accepts_the_saved_list(tmp_path):
    """POST /step checks the tools before a worker loads them."""
    flask = pytest.importorskip("flask")
    from gptme.server.api_v2_common import _load_step_config, _unknown_tool_error

    _saved_conversation(tmp_path)
    with flask.Flask("test").app_context():
        loaded = _load_step_config(tmp_path / "conversation")
        assert isinstance(loaded, ChatConfig)
        assert loaded.tools == ["works", "offline"]
        # The same list in a request that creates a conversation is refused.
        new = ChatConfig(workspace=tmp_path, tools=["works", "offline"])
        assert _unknown_tool_error(new) is not None


def test_resume_on_a_server_that_cuts_the_saved_list(tmp_path, caplog):
    """`gptme-server --tools` leaves fewer names than the conversation saved."""
    pytest.importorskip("flask")
    from gptme.server.api_v2_common import _init_request_tools
    from gptme.server.session_models import SessionManager

    logdir = tmp_path / "conversation"
    ChatConfig(
        _logdir=logdir, workspace=tmp_path, tools=["works", "offline", "shell"]
    ).save()
    chat_config = ChatConfig.load_or_create(logdir)
    SessionManager.set_server_tool_allowlist(["works", "off*"])
    try:
        cut = SessionManager.clamp_to_server_tools(chat_config.tools)
        assert cut == ["works", "offline"]
        # A step, and a slash command.
        _, tools = prepare_execution_environment(
            workspace=tmp_path,
            tools=cut,
            chat_config=chat_config,
            saved_tools=chat_config._saved_tools,
        )
        assert [t.name for t in tools] == ["works"]
        assert _init_request_tools(chat_config) is None
        assert get_session_allowlist() == cut
    finally:
        SessionManager.set_server_tool_allowlist(None)


def test_unsaved_unavailable_tool_still_errors(tmp_path):
    chat_config = ChatConfig(workspace=tmp_path, tools=["works", "offline"])

    with pytest.raises(ValueError, match="'offline' is unavailable"):
        prepare_execution_environment(
            workspace=tmp_path, tools=chat_config.tools, chat_config=chat_config
        )


def test_another_list_stays_strict(tmp_path):
    """Sharing a name with the saved list does not make a request lenient."""
    chat_config = _saved_conversation(tmp_path)

    with pytest.raises(ValueError, match="'offline' is unavailable"):
        prepare_execution_environment(
            workspace=tmp_path, tools=["offline"], chat_config=chat_config
        )


def test_typed_tools_on_resume_still_errors(tmp_path):
    _saved_conversation(tmp_path)

    with pytest.raises(ValueError, match="'offline' is unavailable"):
        setup_config_from_cli(
            workspace=tmp_path,
            logdir=tmp_path / "conversation",
            tool_allowlist="works,offline",
        )


def test_skipped_tool_stays_permitted(tmp_path):
    chat_config = _saved_conversation(tmp_path)

    prepare_execution_environment(
        workspace=tmp_path, tools=chat_config.tools, chat_config=chat_config
    )

    assert get_session_allowlist() == ["works", "offline"]


def test_explicit_saved_tools_cover_a_resent_list():
    """The server's settings PATCH echoes the saved list back."""
    assert [
        t.name
        for t in init_tools(["works", "offline"], saved_tools=("works", "offline"))
    ] == ["works"]


def test_settings_patch_on_old_conversation(client):
    """Unrelated edits and an echoed tool list both succeed and keep the list."""
    pytest.importorskip("flask")
    from gptme.dirs import get_logs_dir

    conversation_id = f"unavailable-{uuid.uuid4().hex}"
    url = f"/api/v2/conversations/{conversation_id}"
    assert client.put(url, json={}).status_code == 200
    logdir = get_logs_dir() / conversation_id
    chat_config = ChatConfig.load_or_create(logdir)
    chat_config.tools = ["works", "offline"]
    chat_config.save()

    for patch_body in ({"name": "renamed"}, {"tools": ["works", "offline"]}):
        response = client.patch(f"{url}/config", json={"chat": patch_body})
        assert response.status_code == 200, response.get_json()
        assert ChatConfig.from_logdir(logdir).tools == ["works", "offline"]


def test_tool_needing_a_skipped_companion_is_skipped_too(caplog):
    """A saved tool whose companion cannot run here is dropped, not refused."""
    needs_offline = ToolSpec(
        name="needs_offline", desc="needs offline", requires_tools=["offline"]
    )
    needs_that = ToolSpec(
        name="needs_that", desc="chain", requires_tools=["needs_offline"]
    )
    saved = ("works", "needs_that", "needs_offline", "offline")
    with patch(
        "gptme.tools.get_available_tools",
        return_value=[WORKS, OFFLINE, needs_offline, needs_that],
    ):
        tools = init_tools(list(saved), saved_tools=saved)

    assert [t.name for t in tools] == ["works"]
    assert "Tool 'needs_offline' requires 'offline'" in caplog.text
    assert "Tool 'needs_that' requires 'needs_offline'" in caplog.text


def _old_conversation(tmp_path: Path) -> ChatConfig:
    """Saved by 0.30.0: ``todoread`` and ``todowrite`` became ``todo`` in 0.31."""
    logdir = tmp_path / "old"
    ChatConfig(
        _logdir=logdir, workspace=tmp_path, tools=["works", "todoread", "todowrite"]
    ).save()
    return ChatConfig.load_or_create(logdir)


def test_resume_skips_a_saved_tool_that_no_longer_exists(tmp_path, caplog):
    chat_config = _old_conversation(tmp_path)

    _, tools = prepare_execution_environment(
        workspace=tmp_path, tools=chat_config.tools, chat_config=chat_config
    )

    assert [t.name for t in tools] == ["works"]
    assert "Tool 'todoread' is not known here" in caplog.text
    chat_config.save()
    assert ChatConfig.from_logdir(tmp_path / "old").tools == [
        "works",
        "todoread",
        "todowrite",
    ]


def test_the_server_step_check_accepts_a_saved_tool_that_no_longer_exists(tmp_path):
    flask = pytest.importorskip("flask")
    from gptme.server.api_v2_common import _load_step_config, _unknown_tool_error

    _old_conversation(tmp_path)
    with flask.Flask("test").app_context():
        loaded = _load_step_config(tmp_path / "old")
        assert isinstance(loaded, ChatConfig)
        new = ChatConfig(workspace=tmp_path, tools=["works", "todoread"])
        assert _unknown_tool_error(new) is not None


def test_typed_tool_that_does_not_exist_still_errors(tmp_path):
    _old_conversation(tmp_path)

    with pytest.raises(ValueError, match="todoread"):
        setup_config_from_cli(
            workspace=tmp_path,
            logdir=tmp_path / "old",
            tool_allowlist="works,todoread",
        )


def test_unavailable_tools_leaves_out_globs_and_undiscovered_mcp_names():
    from gptme.tools import unavailable_tools

    saved = ("works", "offline", "todoread", "server.tool", "work*", "read-only")
    assert set(unavailable_tools(saved)) == {"offline", "todoread", "server.tool"}
    # Nobody asked the MCP servers: the name may still be right.
    assert set(unavailable_tools(saved, include_mcp=False)) == {"offline", "todoread"}


def test_unavailable_tools_sets_aside_a_glob_that_matches_nothing():
    from gptme.tools import unavailable_tools

    saved = ("works", "work*", "ser*.t", "gone*", "server.*")
    # Once the MCP servers were asked, an MCP-form glob matching nothing is gone.
    assert set(unavailable_tools(saved)) == {"ser*.t", "gone*", "server.*"}
    # Before that it may still match; a plain glob matching nothing never will.
    assert set(unavailable_tools(saved, include_mcp=False)) == {"gone*"}


@pytest.mark.parametrize(
    ("gone", "reason"),
    [
        ("server.search", "No MCP server here has the tool 'server.search'"),
        ("/nowhere/my_tool.py", "Tool file '/nowhere/my_tool.py' does not exist"),
    ],
)
def test_resume_without_a_deleted_tool_file_or_mcp_server(
    tmp_path, caplog, gone, reason
):
    logdir = tmp_path / "conversation"
    ChatConfig(_logdir=logdir, workspace=tmp_path, tools=["works", gone]).save()
    chat_config = ChatConfig.load_or_create(logdir)

    _, tools = prepare_execution_environment(
        workspace=tmp_path, tools=chat_config.tools, chat_config=chat_config
    )

    assert [t.name for t in tools] == ["works"]
    assert reason in caplog.text
    # It comes back with the file or the server.
    chat_config.save()
    assert ChatConfig.from_logdir(logdir).tools == ["works", gone]


@pytest.mark.parametrize("gone", ["server.search", "/nowhere/my_tool.py"])
def test_typed_mcp_tool_or_file_that_does_not_exist_still_errors(tmp_path, gone):
    with pytest.raises(ValueError, match="not found|does not exist"):
        setup_config_from_cli(
            workspace=tmp_path,
            logdir=tmp_path / "new",
            tool_allowlist=f"works,{gone}",
        )


def test_the_server_step_check_skips_an_unrunnable_tool_a_selector_adds(tmp_path):
    """A saved ``+offline`` resumes on a machine without it, as the CLI does."""
    flask = pytest.importorskip("flask")
    from gptme.server.api_v2_common import _step_config_error

    logdir = tmp_path / "conversation"
    ChatConfig(_logdir=logdir, workspace=tmp_path, tools=["+offline"]).save()
    chat_config = ChatConfig.load_or_create(logdir)
    assert chat_config.tools == ["+offline"]

    with flask.Flask("test").app_context():
        assert _step_config_error(chat_config) is None
    # The conversation's own config keeps the selector.
    assert chat_config.tools == ["+offline"]


@pytest.mark.parametrize("interactive", [True, False])
def test_a_selector_keeps_an_unavailable_tool_in_the_session_allowlist(
    tmp_path, interactive, caplog
):
    """A tool that recovers during the conversation may then still be enabled."""
    logdir = tmp_path / "conversation"
    ChatConfig(_logdir=logdir, workspace=tmp_path, tools=["+offline"]).save()
    config = setup_config_from_cli(
        workspace=tmp_path, logdir=logdir, model="mock/echo", interactive=interactive
    )
    assert config.chat
    # A non-interactive run adds `complete`, so the fake toolset needs one.
    available = [WORKS, OFFLINE, ToolSpec(name="complete", desc="complete")]
    with patch("gptme.tools.get_available_tools", return_value=available):
        tools = init_tools(config.chat.tools, interactive=interactive)

    assert "offline" not in [t.name for t in tools]
    assert "offline" in (get_session_allowlist() or [])
    assert caplog.text.count("Tool 'offline' is unavailable") == 1
    config.chat.save()
    assert ChatConfig.from_logdir(logdir).tools == ["+offline"]
