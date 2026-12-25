"""The conversation goes on after the client stopped a turn (gptme/acp/reopen.py)."""

import asyncio
import importlib
import threading
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

pytest.importorskip("acp")

from gptme.acp.agent import GptmeAgent
from gptme.message import Message


@pytest.fixture
def agent(tmp_path, monkeypatch):
    (tmp_path / "logs").mkdir()
    monkeypatch.setattr("gptme.acp.agent.get_logs_dir", lambda: tmp_path / "logs")
    monkeypatch.setattr("gptme.acp.agent._CANCEL_GRACE_S", 0.2)
    agent = GptmeAgent()
    agent._conn = MagicMock()
    agent._conn.session_update = AsyncMock()
    agent._model = "local/test"
    agent._tools = []
    return agent


@pytest.fixture
def chat(monkeypatch):
    """Answer each prompt; "slow" blocks until `release` is set."""
    seen: list[list[str]] = []
    release = threading.Event()

    def step(log, on_token=None, **kwargs):
        seen.append([m.content for m in log if m.role == "user"])
        if seen[-1][-1] == "slow":
            release.wait(10)
        return iter([Message("assistant", "answer")])

    monkeypatch.setattr(importlib.import_module("gptme.chat"), "step", step)
    return MagicMock(seen=seen, release=release)


def _prompt(agent, sid, text):
    return agent.prompt(prompt=[{"type": "text", "text": text}], session_id=sid)


async def _stop_while_slow(agent, chat, sid):
    task = asyncio.create_task(_prompt(agent, sid, "slow"))
    while not chat.seen or chat.seen[-1][-1] != "slow":
        assert not task.done()
        await asyncio.sleep(0.01)
    await agent.cancel(session_id=sid)
    return (await asyncio.wait_for(task, 5)).stop_reason


def _sent(agent) -> str:
    updates = [c.kwargs["update"] for c in agent._conn.session_update.call_args_list]
    return "\n".join(
        getattr(getattr(u, "content", None), "text", "") or "" for u in updates
    )


def test_next_prompt_after_stop_continues(agent, chat, tmp_path):
    async def scenario():
        sid = (await agent.new_session(cwd=str(tmp_path), mcp_servers=[])).session_id
        await agent.set_session_mode(mode_id="auto", session_id=sid)
        agent._permission_policies[sid] = {"execute": "allow"}
        agent._session_models[sid] = "local/other"
        assert (await _prompt(agent, sid, "first")).stop_reason == "end_turn"
        assert await _stop_while_slow(agent, chat, sid) == "cancelled"
        chat.release.set()
        agent._conn.session_update.reset_mock()
        result = await asyncio.wait_for(_prompt(agent, sid, "next"), 5)
        return sid, result

    sid, result = asyncio.run(scenario())
    assert result.stop_reason == "end_turn"
    assert chat.seen[-1] == ["first", "slow", "next"]
    assert agent._registry.get(sid).cwd == str(tmp_path)
    assert agent._session_modes[sid] == "auto"
    assert agent._permission_policies[sid] == {"execute": "allow"}
    assert agent._session_models[sid] == "local/other"
    # The client still shows the thread: nothing is sent to it again.
    assert "first" not in _sent(agent)
    assert not agent._stopped_sessions


def test_stop_that_arrives_after_the_turn(agent, chat, tmp_path):
    async def scenario():
        sid = (await agent.new_session(cwd=str(tmp_path), mcp_servers=[])).session_id
        await _prompt(agent, sid, "first")
        await agent.cancel(session_id=sid)
        await agent.cancel(session_id=sid)
        return await _prompt(agent, sid, "next")

    assert asyncio.run(scenario()).stop_reason == "end_turn"
    assert chat.seen[-1] == ["first", "next"]


def test_mcp_servers_are_connected_again(agent, chat, tmp_path, monkeypatch):
    connected = []

    async def create(servers):
        connected.append(servers)
        return [], {"notes": MagicMock()}

    monkeypatch.setattr(agent, "_create_session_mcp_tools", create)
    servers = [MagicMock()]

    async def scenario():
        new = await agent.new_session(cwd=str(tmp_path), mcp_servers=servers)
        sid = new.session_id
        await _prompt(agent, sid, "first")
        await agent.cancel(session_id=sid)
        await _prompt(agent, sid, "next")
        return sid

    sid = asyncio.run(scenario())
    assert connected == [servers, servers]
    assert "notes" in agent._session_mcp_clients[sid]


def test_next_prompt_while_mcp_servers_close(agent, chat, tmp_path, monkeypatch):
    """A client may send its next message while the servers still close."""

    async def create(servers):
        client = MagicMock()
        client.close.side_effect = lambda: time.sleep(0.5)
        return [], {"notes": client}

    monkeypatch.setattr(agent, "_create_session_mcp_tools", create)

    async def scenario():
        new = await agent.new_session(cwd=str(tmp_path), mcp_servers=[MagicMock()])
        sid = new.session_id
        await _prompt(agent, sid, "first")
        stop = asyncio.create_task(agent.cancel(session_id=sid))
        await asyncio.sleep(0.1)
        assert not stop.done()
        result = await asyncio.wait_for(_prompt(agent, sid, "next"), 5)
        await stop
        return result

    assert asyncio.run(scenario()).stop_reason == "end_turn"
    assert chat.seen[-1] == ["first", "next"]


def test_waits_for_the_stopped_command(agent, chat, tmp_path, monkeypatch):
    monkeypatch.setattr("gptme.acp.reopen._TELL_AFTER_S", 0.1)

    async def scenario():
        sid = (await agent.new_session(cwd=str(tmp_path), mcp_servers=[])).session_id
        await _stop_while_slow(agent, chat, sid)
        waiting = asyncio.create_task(_prompt(agent, sid, "next"))
        await asyncio.sleep(0.3)
        assert not waiting.done()
        assert "Waiting for the stopped reply" in _sent(agent)
        chat.release.set()
        return await asyncio.wait_for(waiting, 5)

    assert asyncio.run(scenario()).stop_reason == "end_turn"
    assert chat.seen[-1] == ["slow", "next"]


@pytest.mark.parametrize("fails", [True, False], ids=["raises", "hangs"])
def test_notice_that_cannot_be_sent(agent, chat, tmp_path, monkeypatch, fails):
    monkeypatch.setattr("gptme.acp.reopen._TELL_AFTER_S", 0.1)
    monkeypatch.setattr("gptme.acp.reopen._TELL_TIMEOUT_S", 0.1)
    tried = []

    async def send(**kwargs):
        text = getattr(getattr(kwargs["update"], "content", None), "text", "")
        if "Waiting for the stopped" not in (text or ""):
            return
        tried.append(text)
        if fails:
            raise ConnectionError("client gone")
        await asyncio.sleep(30)

    agent._conn.session_update = AsyncMock(side_effect=send)

    async def scenario():
        sid = (await agent.new_session(cwd=str(tmp_path), mcp_servers=[])).session_id
        await _stop_while_slow(agent, chat, sid)
        waiting = asyncio.create_task(_prompt(agent, sid, "next"))
        await asyncio.sleep(0.4)
        chat.release.set()
        return await asyncio.wait_for(waiting, 5)

    assert asyncio.run(scenario()).stop_reason == "end_turn"
    assert len(tried) == 1


def test_stop_also_ends_the_wait(agent, chat, tmp_path):
    async def scenario():
        sid = (await agent.new_session(cwd=str(tmp_path), mcp_servers=[])).session_id
        await _stop_while_slow(agent, chat, sid)
        waiting = asyncio.create_task(_prompt(agent, sid, "next"))
        await asyncio.sleep(0.1)
        await agent.cancel(session_id=sid)
        stopped = await asyncio.wait_for(waiting, 3)
        assert agent._session_is_finishing(sid)  # the command still runs
        chat.release.set()
        return stopped, await asyncio.wait_for(_prompt(agent, sid, "last"), 5)

    stopped, last = asyncio.run(scenario())
    assert stopped.stop_reason == "cancelled"
    assert last.stop_reason == "end_turn"
    assert chat.seen[-1] == ["slow", "last"]


def test_mode_and_model_set_after_the_stop_win(agent, chat, tmp_path):
    async def scenario():
        sid = (await agent.new_session(cwd=str(tmp_path), mcp_servers=[])).session_id
        await agent.set_session_mode(mode_id="auto", session_id=sid)
        await agent.cancel(session_id=sid)
        await agent.set_session_mode(mode_id="default", session_id=sid)
        await agent.set_session_model(model_id="local/other", session_id=sid)
        await _prompt(agent, sid, "next")
        return sid

    sid = asyncio.run(scenario())
    assert agent._session_modes[sid] == "default"
    assert agent._session_models[sid] == "local/other"


def test_forgets_old_stopped_sessions(agent, tmp_path, monkeypatch):
    monkeypatch.setattr("gptme.acp.reopen._MAX_STOPPED", 2)

    async def scenario():
        sids = []
        for _ in range(3):
            new = await agent.new_session(cwd=str(tmp_path), mcp_servers=[])
            sids.append(new.session_id)
            await agent.cancel(session_id=new.session_id)
        return sids

    sids = asyncio.run(scenario())
    assert list(agent._stopped_sessions) == sids[1:]


def test_says_why_it_cannot_continue(agent, chat, tmp_path):
    async def scenario():
        sid = (await agent.new_session(cwd=str(tmp_path), mcp_servers=[])).session_id
        await _prompt(agent, sid, "first")
        await agent.cancel(session_id=sid)
        (tmp_path / "logs" / sid / "conversation.jsonl").unlink()
        return await _prompt(agent, sid, "next")

    assert asyncio.run(scenario()).stop_reason == "cancelled"
    assert "could not be continued" in _sent(agent)


def test_new_session_in_a_missing_folder(agent, tmp_path):
    from acp import RequestError

    missing = Path(tmp_path) / "gone"
    with pytest.raises(RequestError, match="does not exist"):
        asyncio.run(agent.new_session(cwd=str(missing), mcp_servers=[]))


def test_refused_tool_is_reported_once(agent, tmp_path, monkeypatch):
    """The refusal belongs to the tool call, not also below the reply."""
    from types import SimpleNamespace

    from gptme.acp.agent import _acp_confirm_hook
    from gptme.hooks import HookType
    from gptme.hooks.registry import HookRegistry
    from gptme.tools import execute_msg, init_tools

    monkeypatch.chdir(tmp_path)
    agent._tools = init_tools(["shell"])
    agent._hook_registry = HookRegistry()
    agent._hook_registry.register(
        "acp_permission", HookType.TOOL_CONFIRM, _acp_confirm_hook, priority=100
    )
    replies = ["```shell\necho no > made.txt\n```", "understood"]
    chat_module = importlib.import_module("gptme.chat")

    def step(log, on_token=None, on_tool_execution=None, **kwargs):
        reply = Message("assistant", replies.pop(0))
        yield reply
        yield from execute_msg(reply, on_tool_execution=on_tool_execution)

    monkeypatch.setattr(chat_module, "step", step)
    agent._conn.request_permission = AsyncMock(
        return_value=SimpleNamespace(outcome=SimpleNamespace(outcome="cancelled"))
    )

    async def scenario():
        sid = (await agent.new_session(cwd=str(tmp_path), mcp_servers=[])).session_id
        return await _prompt(agent, sid, "go")

    asyncio.run(scenario())
    assert agent._conn.request_permission.await_count == 1
    assert not (tmp_path / "made.txt").exists()
    assert (
        str(agent._conn.session_update.call_args_list).count("Permission denied") == 1
    )


def test_output_of_an_unreported_call_is_still_sent(agent, tmp_path, monkeypatch):
    """A stalled client may miss the call: its output then comes as text."""
    from gptme.tools import execute_msg, init_tools

    monkeypatch.chdir(tmp_path)
    agent._tools = init_tools(["shell"])
    replies = ["```shell\necho $((6 * 7))-from-the-tool\n```", "done"]

    def step(log, on_token=None, on_tool_execution=None, **kwargs):
        reply = Message("assistant", replies.pop(0))
        yield reply
        yield from execute_msg(reply, on_tool_execution=on_tool_execution)

    monkeypatch.setattr(importlib.import_module("gptme.chat"), "step", step)
    # Nothing is recorded, as when the send times out before it starts.
    monkeypatch.setattr(agent, "_report_tool_call", AsyncMock())

    async def scenario():
        sid = (await agent.new_session(cwd=str(tmp_path), mcp_servers=[])).session_id
        await agent.set_session_mode(mode_id="auto", session_id=sid)
        return await _prompt(agent, sid, "go")

    asyncio.run(scenario())
    assert "42-from-the-tool" in _sent(agent)


def test_prompt_queued_behind_a_reconnect_is_stopped_by_a_new_stop(
    agent, chat, tmp_path, monkeypatch
):
    """Stop while another prompt reconnects: the prompt that waits behind it does not run."""
    from dataclasses import replace

    loads = []

    async def slow_failing_load(session_id, cwd, mcp_servers, replay=True):
        loads.append(session_id)
        await asyncio.sleep(0.2)
        raise RuntimeError("no servers")

    async def scenario():
        sid = (await agent.new_session(cwd=str(tmp_path), mcp_servers=[])).session_id
        await _prompt(agent, sid, "first")
        await agent.cancel(session_id=sid)
        monkeypatch.setattr(agent, "_load_locked", slow_failing_load)
        from gptme.acp import reopen

        first = asyncio.create_task(reopen.reopen(agent, sid))
        second = asyncio.create_task(reopen.reopen(agent, sid))
        await asyncio.sleep(0.05)  # the first holds the lock, the second waits
        # The user presses Stop again: remember() saves a new object.
        agent._stopped_sessions[sid] = replace(agent._stopped_sessions[sid])
        return await first, await second

    assert asyncio.run(scenario()) == (False, False)
    assert len(loads) == 1
