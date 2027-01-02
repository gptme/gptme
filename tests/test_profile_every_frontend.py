"""A conversation's saved agent profile applies in every frontend, not only the CLI."""

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gptme.config import ChatConfig
from gptme.dirs import get_logs_dir
from gptme.message import Message
from gptme.tools import (
    clear_tools,
    get_tools,
    init_tools,
    is_read_only_session,
    load_tool,
    set_read_only_session,
)

WRITERS = {"shell", "save", "patch", "append", "ipython"}


@pytest.fixture(autouse=True)
def reviewer_profile(tmp_path_factory, monkeypatch):
    """A user profile that is read-only and names no tools."""
    profiles = tmp_path_factory.mktemp("profiles")
    (profiles / "reviewer.toml").write_text(
        'name = "reviewer"\ndescription = "Reads only"\n[behavior]\nread_only = true\n',
        encoding="utf-8",
    )
    monkeypatch.setattr("gptme.profiles.get_user_profiles_dir", lambda: profiles)
    clear_tools()
    yield
    clear_tools()


def _conversation(name: str, workspace: Path, profile: str | None) -> ChatConfig:
    """Save a conversation the way the CLI leaves it behind."""
    logdir = get_logs_dir() / name
    logdir.mkdir(parents=True)
    (logdir / "conversation.jsonl").write_text(
        '{"role": "system", "content": "prompt", "timestamp": "2026-01-01T00:00:00"}\n',
        encoding="utf-8",
    )
    config = ChatConfig(
        _logdir=logdir,
        workspace=workspace,
        agent_profile=profile,
        model="openai/gpt-4o",
    )
    config.save()
    return ChatConfig.from_logdir(logdir)


def _loaded() -> set[str]:
    return {tool.name for tool in get_tools()}


@pytest.mark.parametrize("tools", [None, ["read", "shell", "save", "patch"]])
def test_server_step_keeps_profile_read_only(tmp_path, tools):
    """Every server step and tool run goes through prepare_execution_environment."""
    from gptme.executor import prepare_execution_environment

    saved = _conversation("reviewed", tmp_path, "reviewer")
    prepare_execution_environment(tmp_path, tools, saved, server=True)
    assert "read" in _loaded()
    assert not _loaded() & WRITERS
    with pytest.raises(ValueError, match="read-only session"):
        load_tool("shell", allow_required=True)

    # A reused server thread must not restrict the next conversation.
    other = _conversation("ordinary", tmp_path, None)
    prepare_execution_environment(tmp_path, tools, other, server=True)
    assert {"shell", "save", "patch"} <= _loaded()
    assert not is_read_only_session()


@pytest.mark.parametrize("request_tools", [None, ["read", "shell"]])
def test_server_command_keeps_profile_read_only(
    client, tmp_path, monkeypatch, request_tools
):
    """A slash command runs with its own conversation's profile."""
    _conversation("reviewed", tmp_path, "reviewer")
    _conversation("ordinary", tmp_path, None)
    seen: list[set[str]] = []

    def record(*args, **kwargs):
        seen.append(_loaded())
        return iter(())

    monkeypatch.setattr("gptme.server.api_v2.handle_cmd", record)
    body: dict = {"role": "user", "content": "/tools"}
    if request_tools:
        body["tools"] = request_tools
    for name in ("reviewed", "ordinary", "reviewed"):
        response = client.post(f"/api/v2/conversations/{name}", json=body)
        assert response.status_code == 200, response.get_json()
    assert ["shell" in tools for tools in seen] == [False, True, False]
    assert all("read" in tools for tools in seen)


def test_server_create_prompt_describes_loaded_tools(client, tmp_path, monkeypatch):
    """The prompt has the tools, in the form, that the conversation's steps load."""
    from gptme.executor import prepare_execution_environment

    described: list[dict[str, bool]] = []

    def record(tools, **kwargs):
        described.append({tool.name: tool.is_function_only for tool in tools})
        return [Message("system", "prompt")]

    monkeypatch.setattr("gptme.server.api_v2.get_prompt", record)
    response = client.put(
        "/api/v2/conversations/created",
        json={
            "config": {
                "chat": {
                    "agent_profile": "reviewer",
                    "tools": ["read", "shell", "ipython", "chats"],
                    "workspace": str(tmp_path),
                }
            }
        },
    )
    assert response.status_code == 200, response.get_json()
    saved = ChatConfig.from_logdir(get_logs_dir() / "created")
    prepare_execution_environment(tmp_path, saved.tools, saved, server=True)
    assert described == [{tool.name: tool.is_function_only for tool in get_tools()}]
    # `chats` is normally called through ipython, which this profile leaves out.
    assert described == [{"read": False, "chats": False}]


def test_tui_resume_keeps_profile_read_only(tmp_path, monkeypatch):
    pytest.importorskip("textual")
    from click.testing import CliRunner

    from gptme.tui import main as tui_main
    from gptme.tui.app import GptmeApp

    _conversation("reviewed", tmp_path, "reviewer")
    seen: list[set[str]] = []
    monkeypatch.setattr("gptme.init._init_done", False)
    monkeypatch.setattr("gptme.init.init_model", lambda *_: None)
    monkeypatch.setattr(GptmeApp, "run", lambda self: seen.append(_loaded()))

    result = CliRunner(capture="fd").invoke(
        tui_main.main, ["--name", "reviewed", "--workspace", str(tmp_path)]
    )
    assert result.exit_code == 0, result.output
    assert len(seen) == 1
    assert "read" in seen[0]
    assert not seen[0] & WRITERS


def test_acp_load_keeps_profile_read_only(tmp_path):
    pytest.importorskip("acp")
    from gptme.acp.agent import GptmeAgent
    from gptme.tools.base import ToolSpec

    _conversation("reviewed", tmp_path, "reviewer")
    _conversation("ordinary", tmp_path, None)
    agent = GptmeAgent()
    agent._tools = list(init_tools(["read", "shell", "save"], include_mcp=False))
    host_tool = ToolSpec(name="host.write", desc="Write", is_mcp=True)

    async def load(name: str) -> tuple[set[str], bool]:
        with patch.object(
            agent,
            "_create_session_mcp_tools",
            AsyncMock(return_value=([host_tool], {})),
        ):
            assert await agent.load_session(session_id=name, cwd=str(tmp_path))
        agent._bind_session_tools(name)
        return _loaded(), is_read_only_session()

    async def run():
        agent._conn = MagicMock(session_update=AsyncMock())
        return [await load("reviewed"), await load("ordinary")]

    reviewed, ordinary = asyncio.run(run())
    assert reviewed == ({"read"}, True)
    assert "reviewed" not in agent._session_tool_prompts
    assert ordinary == ({"read", "shell", "save", "host.write"}, False)
    agent._cleanup_session("reviewed")
    assert "reviewed" not in agent._read_only_sessions
    set_read_only_session(False)


def test_acp_load_fails_closed_when_profile_cannot_be_read(tmp_path):
    """An unreadable profile loads the session read-only and keeps the workspace."""
    pytest.importorskip("acp")
    from gptme.acp.agent import GptmeAgent

    _conversation("unreadable", tmp_path, "reviewer")
    agent = GptmeAgent()
    agent._tools = list(init_tools(["read", "shell", "save"], include_mcp=False))

    async def run():
        agent._conn = MagicMock(session_update=AsyncMock())
        with (
            patch(
                "gptme.acp.agent.is_read_only_profile", side_effect=OSError("denied")
            ),
            patch.object(
                agent, "_create_session_mcp_tools", AsyncMock(return_value=([], {}))
            ),
        ):
            # No cwd from the client: it falls back to the saved workspace.
            assert await agent.load_session(session_id="unreadable", cwd="")

    asyncio.run(run())
    assert "unreadable" in agent._read_only_sessions
    assert {t.name for t in agent._session_tools["unreadable"]} == {"read"}
    session = agent._registry.get("unreadable")
    assert session is not None and session.cwd == str(tmp_path.resolve())
    agent._cleanup_session("unreadable")


def test_unloadable_profile_file_counts_as_read_only(tmp_path_factory, monkeypatch):
    """A malformed ``<name>.toml`` is not an absent profile: it may be read-only."""
    from gptme.profiles import get_user_profiles_dir, is_read_only_profile

    (get_user_profiles_dir() / "garbled.toml").write_text(
        "name = [unterminated", encoding="utf-8"
    )
    assert is_read_only_profile("garbled")
    assert not is_read_only_profile("never-existed")
    assert not is_read_only_profile(None)


def test_unloadable_builtin_override_counts_as_read_only():
    """A broken user file does not fall through to the built-in of the same name."""
    from gptme.profiles import get_user_profiles_dir, is_read_only_profile

    # developer.toml was read-only, then became invalid TOML. The built-in
    # developer profile is not read-only, so a fall-through would fail open.
    (get_user_profiles_dir() / "developer.toml").write_text(
        'name = "developer"\n[behavior]\nread_only = true\n[unterminated\n',
        encoding="utf-8",
    )
    assert is_read_only_profile("developer")
    assert is_read_only_profile("explorer")
    assert not is_read_only_profile("never-existed")


def test_acp_load_fails_closed_when_saved_config_cannot_be_read(tmp_path):
    """A config.toml that does not parse may have named a read-only profile."""
    pytest.importorskip("acp")
    from gptme.acp.agent import GptmeAgent

    _conversation("garbled", tmp_path, "reviewer")
    (get_logs_dir() / "garbled" / "config.toml").write_text(
        "agent_profile = [unterminated", encoding="utf-8"
    )
    agent = GptmeAgent()
    agent._tools = list(init_tools(["read", "shell", "save"], include_mcp=False))

    async def run():
        agent._conn = MagicMock(session_update=AsyncMock())
        with patch.object(
            agent, "_create_session_mcp_tools", AsyncMock(return_value=([], {}))
        ):
            assert await agent.load_session(session_id="garbled", cwd=str(tmp_path))

    asyncio.run(run())
    assert "garbled" in agent._read_only_sessions
    assert {t.name for t in agent._session_tools["garbled"]} == {"read"}
    agent._cleanup_session("garbled")


def test_acp_load_fails_closed_when_config_loading_raises(tmp_path):
    pytest.importorskip("acp")
    from gptme.acp.agent import GptmeAgent

    _conversation("unloadable", tmp_path, "reviewer")
    agent = GptmeAgent()
    agent._tools = list(init_tools(["read", "shell", "save"], include_mcp=False))

    async def run():
        agent._conn = MagicMock(session_update=AsyncMock())
        with (
            patch.object(ChatConfig, "from_logdir", side_effect=OSError("denied")),
            patch.object(
                agent, "_create_session_mcp_tools", AsyncMock(return_value=([], {}))
            ),
        ):
            assert await agent.load_session(session_id="unloadable", cwd=str(tmp_path))

    asyncio.run(run())
    assert "unloadable" in agent._read_only_sessions
    assert {t.name for t in agent._session_tools["unloadable"]} == {"read"}
    agent._cleanup_session("unloadable")


def test_server_create_ignores_read_only_left_on_the_thread(client, tmp_path):
    """A new ordinary conversation gets the full default tools on a reused thread."""
    set_read_only_session(True)  # what a read-only conversation's step leaves behind
    response = client.put(
        "/api/v2/conversations/ordinary-created",
        json={"config": {"chat": {"workspace": str(tmp_path)}}},
    )
    assert response.status_code == 200, response.get_json()
    saved = ChatConfig.from_logdir(get_logs_dir() / "ordinary-created")
    assert WRITERS & set(saved.tools or [])
    # A wildcard selection is resolved before anything else reads the state.
    client.application.config["SERVER_TOOL_ALLOWLIST"] = ["read", "shell"]
    set_read_only_session(True)
    response = client.put(
        "/api/v2/conversations/ordinary-wildcard",
        json={"config": {"chat": {"workspace": str(tmp_path), "tools": ["sh*"]}}},
    )
    assert response.status_code == 200, response.get_json()


def test_server_config_patch_ignores_read_only_left_by_tools(client, tmp_path):
    """PATCH resolves ``sh*`` on an ordinary conversation after ``/tools`` left the thread read-only."""
    _conversation("reviewed", tmp_path, "reviewer")
    _conversation("ordinary", tmp_path, None)
    response = client.post(
        "/api/v2/conversations/reviewed",
        json={"role": "user", "content": "/tools"},
    )
    assert response.status_code == 200, response.get_json()
    previous = client.application.config.get("SERVER_TOOL_ALLOWLIST")
    client.application.config["SERVER_TOOL_ALLOWLIST"] = ["read", "shell"]
    try:
        response = client.patch(
            "/api/v2/conversations/ordinary/config",
            json={"chat": {"tools": ["sh*"]}},
        )
        assert response.status_code == 200, response.get_json()
        saved = ChatConfig.from_logdir(get_logs_dir() / "ordinary")
        assert "shell" in (saved.tools or [])
    finally:
        client.application.config["SERVER_TOOL_ALLOWLIST"] = previous
