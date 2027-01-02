"""How a parent joins the messages of an ACP subagent's turn into one reply."""

import asyncio

import pytest

from gptme.tools.subagent.api import _AcpSubagentHandler
from gptme.tools.subagent.types import clarification_result_from_content

pytest.importorskip("acp")

from acp.schema import ToolCallStart

from gptme.acp.adapter import text_block, update_agent_message


def _received(*updates: tuple[str, str]) -> str:
    """The reply a parent assembles from (source, text) updates of one turn."""
    handler = _AcpSubagentHandler()
    handler.active_session = "s"

    async def send() -> None:
        for source, text in updates:
            if source == "tool_call":
                call = ToolCallStart(
                    session_update="tool_call", tool_call_id="1", title=text
                )
                await handler.session_update("s", call)
            else:
                chunk = update_agent_message(text_block(text))
                await handler.session_update("s", chunk, source=source)

    asyncio.run(send())
    return "".join(handler.chunks)


QUESTION = "```clarify\nWhich one?\n```"


@pytest.mark.parametrize(
    "updates",
    [
        [("gptme-stream", QUESTION), ("gptme", "Stopped: reached max steps limit (1)")],
        [("gptme", "Denied."), ("gptme-stream", QUESTION)],
        [
            ("gptme-stream", "Let me look."),
            ("tool_call", "read"),
            ("gptme-stream", QUESTION),
        ],
        [("gptme-stream", QUESTION), ("tool_call", "read"), ("gptme-stream", "Ok")],
    ],
)
def test_acp_question_survives_a_second_message(updates: list[tuple[str, str]]) -> None:
    result = clarification_result_from_content(_received(*updates))
    assert result is not None
    assert result.result == "Which one?"


def test_acp_streamed_reply_is_joined_without_line_breaks() -> None:
    parts = ["``", "`clar", "ify\nWhich", " one?\n`", "``"]
    assert _received(*(("gptme-stream", part) for part in parts)) == QUESTION


def test_acp_adds_no_second_line_break_between_messages() -> None:
    assert _received(("gptme-stream", "One\n"), ("gptme", "Two")) == "One\nTwo"
