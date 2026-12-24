"""Completion reports must survive native complete calls."""

import json
from pathlib import Path

import pytest

from gptme.logmanager import Log
from gptme.message import Message
from gptme.tools.base import ToolUse
from gptme.tools.complete import auto_reply_hook
from gptme.tools.subagent.types import Subagent


def native_call(tool: str, call_id: str = "call_complete") -> str:
    # This is the persisted native Message representation, not a tool_calls field.
    return f"@{tool}({call_id}): {{}}"


def read_result(
    tmp_path: Path,
    messages: list[Message],
    fork_count: int = 0,
    output_schema: dict | None = None,
) -> str:
    logdir = tmp_path / "child"
    logdir.mkdir()
    (logdir / "conversation.jsonl").write_text(
        "".join(json.dumps(message.to_dict()) + "\n" for message in messages)
    )
    child = Subagent(
        agent_id="summary-regression",
        prompt="task",
        thread=None,
        logdir=logdir,
        model=None,
        fork_message_count=fork_count,
        output_schema=output_schema,
    )
    result = child._read_log()
    assert result.status == "success"
    assert isinstance(result.result, str)
    return result.result.split("\n\nFull log:")[0]


def test_complete_declares_the_parameter_the_parent_reads() -> None:
    from gptme.tools.complete import tool

    assert [(p.name, p.required) for p in tool.parameters] == [("result", False)]


def test_native_complete_result_reaches_parent(tmp_path: Path) -> None:
    report = "37 lines.\nNo trailing newline."
    call = f"@complete(call_complete): {json.dumps({'result': report})}"
    messages = [
        Message("assistant", "Earlier prose."),
        Message("assistant", "<think>Count is 37.</think>\n\n" + call),
    ]
    assert read_result(tmp_path, messages) == report


@pytest.mark.parametrize("value", [{"answer": 42}, '{"answer": 42}'])
def test_native_complete_result_with_output_schema(tmp_path: Path, value) -> None:
    call = f"@complete(call_complete): {json.dumps({'result': value})}"
    result = read_result(
        tmp_path, [Message("assistant", call)], output_schema={"type": "object"}
    )
    assert json.loads(result) == {"answer": 42}


@pytest.mark.parametrize("value", ["", "  ", None])
def test_native_complete_blank_result_falls_back_to_prose(
    tmp_path: Path, value
) -> None:
    call = f"@complete(call_complete): {json.dumps({'result': value})}"
    assert (
        read_result(tmp_path, [Message("assistant", "The report.\n\n" + call)])
        == "The report."
    )


@pytest.mark.parametrize("same_message", [False, True])
def test_native_complete_recovers_final_prose(
    tmp_path: Path, same_message: bool
) -> None:
    report = "PR: https://github.com/gptme/gptme/pull/123\nTests passed; CI pending."
    completion = native_call("complete")
    parsed = list(ToolUse.iter_from_content(completion, tool_format_override="tool"))
    assert parsed[0].content is None
    assert parsed[0].kwargs == {}
    messages = [Message("assistant", "old report"), Message("user", "new task")]
    if same_message:
        messages.append(Message("assistant", report + "\n\n" + completion))
    else:
        messages.extend(
            [Message("assistant", report), Message("assistant", completion)]
        )
    messages.extend(
        [
            Message("system", "Task complete. Autonomous session finished."),
            Message("system", "Token usage warning"),
        ]
    )
    assert read_result(tmp_path, messages) == report


@pytest.mark.parametrize("same_message", [False, True])
@pytest.mark.parametrize("tag", ["think", "thinking"])
@pytest.mark.parametrize("structured", [False, True])
def test_native_complete_excludes_thinking_and_signatures(
    tmp_path: Path, same_message: bool, tag: str, structured: bool
) -> None:
    report = '{"answer":42}' if structured else "Tests passed; CI pending."
    thinking = (
        f"<{tag}>Private reasoning\n"
        "<!-- think-sig: inside-signature -->\n"
        f"</{tag}>\n<!-- think-sig: outside\nsignature -->\n"
    )
    completion = native_call("complete")
    if same_message:
        messages = [Message("assistant", thinking + report + "\n\n" + completion)]
    else:
        messages = [
            Message("assistant", thinking + report),
            Message("assistant", thinking + completion),
        ]
    schema = {"type": "object"} if structured else None
    result = read_result(tmp_path, messages, output_schema=schema)
    assert result == (json.dumps(json.loads(report)) if structured else report)
    if structured:
        assert json.loads(result) == {"answer": 42}


@pytest.mark.parametrize("same_message", [False, True])
def test_native_complete_thinking_only_is_not_a_report(
    tmp_path: Path, same_message: bool
) -> None:
    thinking = "<think>Private reasoning</think>\n<!-- think-sig: signature -->\n"
    completion = native_call("complete")
    messages = (
        [Message("assistant", thinking + completion)]
        if same_message
        else [Message("assistant", thinking), Message("assistant", completion)]
    )
    assert read_result(tmp_path, messages) == "Task completed (no summary provided)"


@pytest.mark.parametrize(
    "barrier",
    [
        Message("user", "new task"),
        Message("assistant", native_call("shell", "call_shell")),
        Message("assistant", "Running tests.\n```shell\npytest\n```"),
        Message("assistant", "```complete\nold explicit report\n```"),
    ],
)
def test_native_complete_does_not_reuse_older_report(
    tmp_path: Path, barrier: Message
) -> None:
    messages = [
        Message("assistant", "old report"),
        barrier,
        Message("system", "tool output or warning"),
        Message("assistant", native_call("complete")),
    ]
    assert read_result(tmp_path, messages) == "Task completed (no summary provided)"


def test_native_complete_does_not_reuse_forked_parent_report(tmp_path: Path) -> None:
    assert (
        read_result(
            tmp_path,
            [
                Message("assistant", "parent report"),
                Message("assistant", native_call("complete")),
            ],
            fork_count=1,
        )
        == "Task completed (no summary provided)"
    )


@pytest.mark.parametrize(
    "completion", ["```complete\nexplicit report\n```", "```complete\n\n```"]
)
def test_textual_complete_keeps_existing_summary_semantics(
    tmp_path: Path, completion: str
) -> None:
    result = read_result(
        tmp_path,
        [Message("assistant", "preceding prose"), Message("assistant", completion)],
    )
    assert result == (
        "explicit report"
        if "explicit report" in completion
        else "Task completed (no summary provided)"
    )


def production_nudge(report: str) -> Message:
    """The real completion nudge, as auto_reply_hook emits it after a report."""
    from unittest.mock import MagicMock

    manager = MagicMock()
    manager.log = Log([Message("user", "task"), Message("assistant", report)])
    (nudge,) = list(auto_reply_hook(manager, interactive=False, prompt_queue=None))
    assert isinstance(nudge, Message)
    assert "Did you mean to finish?" in nudge.content
    return nudge


REPORT = "PR: https://github.com/gptme/gptme/pull/123\nTests passed."


def test_native_complete_recovers_report_across_production_nudge(
    tmp_path: Path,
) -> None:
    messages = [
        Message("user", "task"),
        Message("assistant", REPORT),
        production_nudge(REPORT),
        Message("assistant", native_call("complete")),
    ]
    assert read_result(tmp_path, messages) == REPORT


def test_nudge_provenance_survives_log_roundtrip(tmp_path: Path) -> None:
    nudge = production_nudge(REPORT)
    assert (nudge.metadata or {}).get("harness_nudge") is True
    # read_result serializes via to_dict() and reloads from conversation.jsonl
    messages = [
        Message("assistant", REPORT),
        nudge,
        Message("assistant", native_call("complete")),
    ]
    assert read_result(tmp_path, messages) == REPORT


@pytest.mark.parametrize(
    "boundary",
    [
        Message("user", "new task"),
        # Quoting the nudge text is not provenance: no metadata, still a boundary.
        Message(
            "user",
            "<system>No tool call detected in last message. Did you mean to "
            "finish?</system>",
        ),
    ],
)
def test_native_complete_stops_at_user_authored_boundary(
    tmp_path: Path, boundary: Message
) -> None:
    messages = [
        Message("assistant", "old report"),
        boundary,
        Message("assistant", native_call("complete")),
    ]
    assert read_result(tmp_path, messages) == "Task completed (no summary provided)"


def test_nudge_does_not_bridge_to_unrelated_older_prose(tmp_path: Path) -> None:
    messages = [
        Message("assistant", "old report"),
        Message("user", "new task"),
        production_nudge("x"),
        Message("assistant", native_call("complete")),
    ]
    assert read_result(tmp_path, messages) == "Task completed (no summary provided)"


def test_native_complete_recovers_prose_beside_other_call(tmp_path: Path) -> None:
    """Prose survives when ``complete`` shares the message with another call (#5247 item 3)."""
    content = (
        "Wrote it (MARKER).\n\n"
        '@save(call_save): {"path": "out.txt", "content": "x"}\n'
        + native_call("complete")
    )
    messages = [Message("user", "task"), Message("assistant", content)]
    assert read_result(tmp_path, messages) == "Wrote it (MARKER)."


def test_native_complete_with_other_call_does_not_reuse_older_prose(
    tmp_path: Path,
) -> None:
    content = '@save(call_save): {"path": "out.txt", "content": "x"}\n' + native_call(
        "complete"
    )
    messages = [
        Message("user", "task"),
        Message("assistant", "Plan: write the file."),
        Message("assistant", content),
    ]
    assert read_result(tmp_path, messages) == "Task completed (no summary provided)"


def test_tool_uses_counts_native_calls(tmp_path: Path) -> None:
    """``tool_uses`` must count native-format calls, not only markdown blocks."""
    logdir = tmp_path / "child"
    logdir.mkdir()
    messages = [
        Message("user", "task"),
        Message("assistant", native_call("shell", "call_shell")),
        Message("system", "ok"),
        Message("assistant", "Done.\n\n" + native_call("complete")),
    ]
    (logdir / "conversation.jsonl").write_text(
        "".join(json.dumps(message.to_dict()) + "\n" for message in messages)
    )
    child = Subagent(
        agent_id="count-regression",
        prompt="task",
        thread=None,
        logdir=logdir,
        model=None,
    )
    assert child._read_log().tool_uses == 2
