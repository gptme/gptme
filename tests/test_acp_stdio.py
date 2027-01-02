"""Offline editor workflows through the ACP SDK and a real gptme process."""

from __future__ import annotations

import asyncio
import sys
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, cast

import pytest

pytest.importorskip("acp")

from acp import PROTOCOL_VERSION, Client
from acp.schema import (
    AllowedOutcome,
    DeniedOutcome,
    RequestPermissionResponse,
    TextContentBlock,
)
from acp.stdio import spawn_agent_process

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from acp.client.connection import ClientSideConnection
    from acp.schema import PermissionOption, ToolCallUpdate

pytestmark = [pytest.mark.slow, pytest.mark.asyncio, pytest.mark.timeout(45)]


class Editor:
    def __init__(self) -> None:
        self.updates: list[tuple[str, Any]] = []
        self.requests: asyncio.Queue[tuple[str, str]] = asyncio.Queue()
        self.decisions: asyncio.Queue[str] = asyncio.Queue()

    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
        self.updates.append((session_id, update))

    @property
    def chunks(self) -> list[str]:
        return [
            update.content.text
            for _, update in self.updates
            if update.session_update == "agent_message_chunk"
        ]

    @property
    def text(self) -> str:
        return "".join(self.chunks)

    async def request_permission(
        self,
        session_id: str,
        tool_call: ToolCallUpdate,
        options: list[PermissionOption],
        **kwargs: Any,
    ) -> RequestPermissionResponse:
        self.requests.put_nowait((session_id, tool_call.tool_call_id))
        decision = await self.decisions.get()
        if decision == "cancel":
            return RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))
        option = next(o for o in options if o.kind == decision)
        return RequestPermissionResponse(
            outcome=AllowedOutcome(outcome="selected", option_id=option.option_id)
        )


@asynccontextmanager
async def agent(
    workspace: Path, editor: Editor, *, steps: int = 2, **extra_env: str
) -> AsyncIterator[ClientSideConnection]:
    # The SDK passes a limited environment. Keep config and persisted chats
    # local to the test, but share them between launches in the same workspace.
    env = {
        "HOME": str(workspace),
        "USERPROFILE": str(workspace),
        "APPDATA": str(workspace),
        "LOCALAPPDATA": str(workspace),
        "GPTME_LOGS_HOME": str(workspace / "logs"),
        "MODEL": "mock/echo",
        "TOOL_ALLOWLIST": "save",
        "GPTME_MAX_STEPS": str(steps),
    }
    env |= extra_env
    async with spawn_agent_process(
        cast(Client, editor),  # Only the two callbacks exercised here.
        sys.executable,
        "-m",
        "gptme.acp",
        cwd=workspace,
        env=env,
        transport_kwargs={"stderr": None},
    ) as (conn, _):
        init = await conn.initialize(protocol_version=PROTOCOL_VERSION)
        caps = init.agent_capabilities
        assert caps and caps.load_session
        assert caps.session_capabilities and caps.session_capabilities.list is not None
        yield conn


@pytest.mark.parametrize("decision", ["allow_once", "reject_once", "cancel"])
async def test_save_awaits_editor_permission(tmp_path: Path, decision: str) -> None:
    editor = Editor()
    target = tmp_path / "example.txt"
    # Echo the fenced tool call through the actual model and Markdown parser.
    # Limit the turn to one step or mock/echo would repeat the same save.
    message = TextContentBlock(
        type="text", text="Write this:\n```save example.txt\nhello\n```"
    )
    async with agent(tmp_path, editor, steps=1) as conn:
        session = await conn.new_session(cwd=str(tmp_path), mcp_servers=[])
        assert session.modes and session.modes.current_mode_id == "default"
        sid = session.session_id
        turn = asyncio.create_task(conn.prompt(session_id=sid, prompt=[message]))
        try:
            request_sid, call_id = await asyncio.wait_for(editor.requests.get(), 10)
            assert request_sid == sid
            assert not target.exists()
            if decision == "cancel":
                await conn.cancel(session_id=sid)
            # ACP clients answer outstanding permission requests with the
            # cancelled outcome as soon as they send session/cancel.
            editor.decisions.put_nowait(decision)
            result = await asyncio.wait_for(turn, 10)
        finally:
            if not turn.done():
                editor.decisions.put_nowait("cancel")
                turn.cancel()
            await asyncio.gather(turn, return_exceptions=True)

    if decision == "cancel":
        assert result.stop_reason == "cancelled"
        assert not target.exists()
        return

    assert result.stop_reason == "max_turn_requests"
    start, finish = [
        u
        for s, u in editor.updates
        if s == sid and u.session_update in ("tool_call", "tool_call_update")
    ]
    assert start.tool_call_id == finish.tool_call_id == call_id
    assert start.session_update == "tool_call" and start.status == "in_progress"
    assert finish.session_update == "tool_call_update"
    output = "".join(block.content.text for block in finish.content)
    if decision == "allow_once":
        assert finish.status == "completed"
        assert "example.txt" in output
        assert target.read_text() == "hello\n"
    else:
        assert finish.status == "failed"
        assert "denied" in output.lower()
        assert not target.exists()


async def check_echo(
    conn: ClientSideConnection, editor: Editor, session_id: str, text: str
) -> None:
    before = len(editor.updates)
    result = await conn.prompt(
        session_id=session_id, prompt=[TextContentBlock(type="text", text=text)]
    )
    assert result.stop_reason == "end_turn"
    reply = "".join(
        u.content.text
        for sid, u in editor.updates[before:]
        if sid == session_id and u.session_update == "agent_message_chunk"
    )
    assert f"Echo: {text}" in reply


async def test_reopen_one_of_two_threads_after_restart(tmp_path: Path) -> None:
    cwd = str(tmp_path)
    live = Editor()
    async with agent(tmp_path, live) as conn:
        first = await conn.new_session(cwd=cwd, mcp_servers=[])
        second = await conn.new_session(cwd=cwd, mcp_servers=[])
        assert first.session_id != second.session_id
        await check_echo(conn, live, first.session_id, "first thread")
        await check_echo(conn, live, second.session_id, "other thread")

    editor = Editor()
    async with agent(tmp_path, editor) as conn:
        listing = await conn.list_sessions(cwd=cwd)
        assert {s.session_id for s in listing.sessions} == {
            first.session_id,
            second.session_id,
        }
        await conn.load_session(cwd=cwd, session_id=first.session_id, mcp_servers=[])
        history = [
            (sid, u.session_update, u.content.text)
            for sid, u in editor.updates
            if u.session_update in ("user_message_chunk", "agent_message_chunk")
        ]
        # A deferred session banner can follow the replay.
        assert history[:2] == [
            (first.session_id, "user_message_chunk", "first thread"),
            (first.session_id, "agent_message_chunk", "Echo: first thread"),
        ]
        assert all("other thread" not in text for _, _, text in history)

        await check_echo(conn, editor, first.session_id, "continue")


@pytest.mark.parametrize("command", ["/rename", "/fork", "/impersonate"])
async def test_command_that_asks_leaves_the_protocol_alone(
    tmp_path: Path, command: str
) -> None:
    """It waited for the editor's next message, and took it for the answer."""
    editor = Editor()

    async with agent(tmp_path, editor) as conn:
        session = await conn.new_session(cwd=str(tmp_path), mcp_servers=[])
        for text in (command, "still there?"):
            result = await asyncio.wait_for(
                conn.prompt(
                    session_id=session.session_id,
                    prompt=[TextContentBlock(type="text", text=text)],
                ),
                10,
            )
            assert result.stop_reason == "end_turn"

    # The sentence closes what the command showed before it asked.
    hint = (
        f"{command} asks for more input, which an editor chat can't give. "
        "Add it after the command, or see /help."
    )
    assert any(c.endswith(hint) for c in editor.chunks)
    # Not "Echo: still": /impersonate itself stays in the chat, before this message.
    assert editor.text.endswith("still there?")
