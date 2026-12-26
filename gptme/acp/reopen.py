"""Keep a conversation usable after the client stops a turn.

``session/cancel`` drops the session's in-memory state and closes its MCP
servers, which is what interrupts a call to them. For the client only the turn
is over: the thread stays open, and its next prompt uses the same session ID.
That prompt reopens the saved conversation with what the session had before.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..message import Message
    from .agent import GptmeAgent

logger = logging.getLogger(__name__)

# A stopped command can take a while to end. Say so after this long.
_TELL_AFTER_S = 2.0
# A client that stopped reading must not hold the prompt.
_TELL_TIMEOUT_S = 5.0
# Most stopped sessions are never continued. Keep this many, newest first.
_MAX_STOPPED = 50


@dataclass
class StoppedSession:
    cwd: str | None
    mcp_servers: list[Any] | None
    model: str | None
    mode: str | None
    permission_policies: dict[str, str]
    tool_prompts: list[Message] | None


def remember(agent: GptmeAgent, session_id: str) -> None:
    """Note what a session needs to continue, before cancel() drops its state."""
    stopped = agent._stopped_sessions
    previous = stopped.pop(session_id, None)
    if session := agent._registry.get(session_id):
        stopped[session_id] = StoppedSession(
            cwd=session.cwd,
            mcp_servers=agent._session_mcp_servers.get(session_id),
            model=agent._session_models.get(session_id),
            mode=agent._session_modes.get(session_id),
            permission_policies=dict(agent._permission_policies.get(session_id, {})),
            tool_prompts=agent._session_tool_prompts.get(session_id),
        )
    elif previous:
        # Stopped again before it was reopened. A new object tells a prompt
        # that is waiting in reopen() that it was stopped as well.
        stopped[session_id] = replace(previous)
    while len(stopped) > _MAX_STOPPED:
        del stopped[next(iter(stopped))]


async def reopen(agent: GptmeAgent, session_id: str) -> bool:
    """Load a stopped session again. False if that failed or it was stopped again."""
    stopped = agent._stopped_sessions[session_id]
    started = time.monotonic()
    told = False
    # The stopped turn may still be writing to the conversation.
    while agent._session_is_finishing(session_id):
        if agent._stopped_sessions.get(session_id) is not stopped:
            return False
        if not told and time.monotonic() - started > _TELL_AFTER_S:
            told = True
            await _tell(
                agent,
                session_id,
                "Waiting for the stopped reply to end.\n\n",
            )
        await asyncio.sleep(0.05)
    if agent._registry.get(session_id):
        return True  # another request reopened it
    if agent._stopped_sessions.get(session_id) is not stopped:
        return False

    lock = agent._session_load_locks.setdefault(session_id, asyncio.Lock())
    async with lock:
        if agent._registry.get(session_id):
            return True
        # A Stop that came while this prompt waited for the lock replaced the
        # saved session: this message was stopped as well.
        if agent._stopped_sessions.get(session_id) is not stopped:
            return False
        error = "its saved messages could not be read"
        try:
            await agent._load_locked(
                session_id, stopped.cwd, stopped.mcp_servers, replay=False
            )
        except Exception as e:
            logger.exception("Could not reopen stopped session %s", session_id)
            error = str(e)
        if agent._registry.get(session_id):
            if stopped.model:
                agent._session_models[session_id] = stopped.model
            if stopped.mode:
                agent._session_modes[session_id] = stopped.mode
            if stopped.permission_policies:
                agent._permission_policies[session_id] = stopped.permission_policies
            # Unlike in a conversation from an earlier process, the saved prompt
            # may describe the tools of the client's MCP servers already.
            if stopped.tool_prompts is None:
                agent._session_tool_prompts.pop(session_id, None)
            return True
    if agent._stopped_sessions.get(session_id) is stopped:
        await _tell(
            agent,
            session_id,
            f"⚠️ This conversation could not be continued after the stop: {error}. "
            "Start a new one.",
        )
    return False


async def _tell(agent: GptmeAgent, session_id: str, text: str) -> None:
    from .agent import text_block, update_agent_message

    if not agent._conn:
        return
    send = agent._conn.session_update(
        session_id=session_id,
        update=update_agent_message(text_block(text)),
        source="gptme",
    )
    try:
        await asyncio.wait_for(send, _TELL_TIMEOUT_S)
    except Exception:
        logger.warning("Could not send a notice to the client", exc_info=True)
