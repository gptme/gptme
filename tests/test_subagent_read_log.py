"""A parent's advertised recovery path must preserve the child's full output."""

from collections.abc import Generator
from pathlib import Path

import pytest

from gptme.logmanager import LogManager
from gptme.message import Message
from gptme.tools.subagent import subagent_read_log, subagent_wait
from gptme.tools.subagent.types import Subagent, _subagents, _subagents_lock

REPORT = "x" * 2900 + "THE-END"


@pytest.fixture
def child(tmp_path: Path) -> Generator[Subagent, None, None]:
    logdir = tmp_path / "child"
    log = LogManager(
        [
            Message("system", "hidden setup"),
            Message("user", "Write a long report"),
            Message("assistant", f"```complete\n{REPORT}\n```"),
        ],
        logdir=logdir,
        lock=False,
    )
    log.write()
    sa = Subagent("long-report", "Write a long report", None, logdir, None)
    with _subagents_lock:
        _subagents.append(sa)
    try:
        yield sa
    finally:
        with _subagents_lock:
            _subagents.remove(sa)


def test_truncated_wait_result_can_be_recovered(child: Subagent) -> None:
    """The wait result's hint and the child's log both give the complete report."""
    result = subagent_wait(child.agent_id, timeout=0)
    assert result["status"] == "success"
    assert "truncated" in result["result"]
    assert "subagent_wait('long-report', max_result_chars=0)" in result["result"]
    assert "THE-END" not in result["result"]

    full = subagent_wait(child.agent_id, timeout=0, max_result_chars=0)
    assert full["result"].startswith(REPORT)

    output = subagent_read_log(child.agent_id)
    assert REPORT in output
    assert "hidden setup" not in output


def test_message_limit_keeps_full_last_message(child: Subagent) -> None:
    output = subagent_read_log(child.agent_id, max_messages=1)
    assert "Total messages: 1" in output
    assert "Write a long report" not in output
    assert REPORT in output


def test_role_filter_and_system_opt_in(child: Subagent) -> None:
    output = subagent_read_log(child.agent_id, message_filter="user")
    assert "Write a long report" in output
    assert REPORT not in output
    assert "hidden setup" not in output

    output = subagent_read_log(
        child.agent_id, include_system=True, message_filter="system"
    )
    assert "hidden setup" in output
    assert REPORT not in output
