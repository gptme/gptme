"""Offline subagent round trips through a real gptme-acp process."""

import asyncio
import os
import sys
from pathlib import Path

import pytest

from gptme.tools.subagent import subagent, subagent_continue, subagent_wait
from gptme.tools.subagent.api import _ACP_SUBAGENT_ENV, _AcpSubagentHandler
from gptme.tools.subagent.types import clarification_result_from_content

pytest.importorskip("acp")
pytestmark = [pytest.mark.slow, pytest.mark.timeout(60)]


@pytest.fixture(autouse=True)
def acp_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent), prepend=os.pathsep)
    # conftest.isolate_logs_home already isolates the parent registry.
    # The SDK filters the child environment. Keep both launches in the same
    # empty home and give the real agent a deterministic, offline provider.
    for key, value in {
        "HOME": str(tmp_path),
        "USERPROFILE": str(tmp_path),
        "APPDATA": str(tmp_path),
        "LOCALAPPDATA": str(tmp_path),
        "GPTME_LOGS_HOME": str(tmp_path / "logs"),
        "MODEL": "mock/echo",
        "TOOL_ALLOWLIST": "save",
        "GPTME_MAX_STEPS": "2",
    }.items():
        monkeypatch.setitem(_ACP_SUBAGENT_ENV, key, value)


def test_acp_returns_only_current_reply(tmp_path: Path) -> None:
    subagent("echo", "first turn", use_acp=True, isolated=False, workdir=tmp_path)
    first = subagent_wait("echo", timeout=20)
    assert first["status"] == "success", first
    assert first["result"] == "Echo: first turn"

    subagent_continue("echo", "next turn")
    second = subagent_wait("echo", timeout=20)
    assert second["status"] == "success", second
    assert second["result"] == "Echo: next turn"


def test_acp_declines_tool_requests_on_launch_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Limit the echo model to one save attempt per turn.
    monkeypatch.setitem(_ACP_SUBAGENT_ENV, "GPTME_MAX_STEPS", "1")
    for index, name in enumerate(("first.txt", "next.txt"), start=1):
        message = f"Write this:\n```save {name}\nhello\n```"
        if index == 1:
            subagent("writer", message, use_acp=True, isolated=False, workdir=tmp_path)
        else:
            message += "\n```clarify\nCan you save it instead?\n```"
            subagent_continue("writer", message)
        result = subagent_wait("writer", timeout=20)
        assert not (tmp_path / name).exists()
        assert "ACP permission denied" in result["result"], result
        if index == 1:
            assert result["status"] == "failure", result
        else:
            assert result["status"] == "clarification_needed", result
            assert result["result"].endswith("Can you save it instead?")


def _received(*updates: tuple[str, str]) -> str:
    """The reply a parent assembles from (source, text) updates of one turn."""
    from acp.schema import ToolCallStart

    from gptme.acp.adapter import text_block, update_agent_message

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
