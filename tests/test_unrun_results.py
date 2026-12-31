"""The model must not report a result it did not get."""

import importlib
from pathlib import Path
from typing import Any, cast

import pytest

from gptme.hooks import HookType, trigger_hook
from gptme.llm.models import ModelMeta
from gptme.llm.models.resolution import _default_model_var
from gptme.message import Message, MessageMetadata
from gptme.tools import get_tools, init_tools, set_tools
from gptme.tools.base import get_tool_format, set_tool_format
from gptme.util.unrun_results import (
    REMOVED_MARKER,
    WAIT_MARKER,
    correction_after_step,
    cut_invented_result,
    cut_while_streaming,
)

CALL = "```shell\npython a.py\n```"
RESULT = "Ran command: `python test_a.py`\n\n```stdout\nOK\n```"


@pytest.fixture(autouse=True)
def _tools(monkeypatch):
    before, tools = get_tool_format(), get_tools()
    monkeypatch.setenv("GPTME_BREAK_ON_TOOLUSE", "1")  # not the developer's own
    init_tools(allowlist=["shell", "save", "ipython", "complete"])
    set_tool_format("markdown")
    yield
    set_tool_format(before)
    set_tools(tools)


@pytest.mark.parametrize(
    ("reply", "kept"),
    [
        (f"I ran them.\n\n{RESULT}\n\nAll good.", "I ran them."),
        (
            f"```shell\npython test_a.py\n```\n{RESULT}",
            "```shell\npython test_a.py\n```",
        ),
        (
            "```shell\nls\n```Ran command: `ls`\n\n```stdout\nx\n```",
            "```shell\nls\n```",
        ),
        (f"Saved to test_a.py{RESULT}", "Saved to test_a.py"),
        ("Ran command:\n```bash\npython a.py\n```\n\n```stdout\n1\n```", ""),
        # The framings in the traces of gptme/gptme#6520 and #6490.
        (f"{CALL}Saved to a.py\n\n{RESULT}", CALL),
        (f'{CALL}\nCaused: exit code 0\n\n```json\n{{"a": 1}}\n```', CALL),
        (f"{CALL}\n\n```stdout\n1\n```\nDone.", CALL),
        (f'{CALL}\n\n```json\n{{"a": 1}}\n```', CALL),
        (f"I look.{CALL}\nP\n{RESULT}", f"I look.{CALL}\nP"),
        (
            f"<think>a\n<think>b</think>\n{CALL}\n\n```stdout\n1\n```",
            f"<think>a\n<think>b</think>\n{CALL}",
        ),
        (f"{CALL}\nThe output is:\n```\n1\n```", CALL),
    ],
)
def test_invented_result_is_cut(reply, kept):
    expected = f"{kept}\n\n{REMOVED_MARKER}" if kept else REMOVED_MARKER
    assert cut_invented_result(reply) == expected


@pytest.mark.parametrize(
    "reply",
    [
        "gptme prints `Ran command: ` followed by the output.",
        "The log line starts with Ran command: `ls` and then the output.",
        f"The earlier output was:\n\n````text\n{RESULT}\n````",
        f"```save notes.md\n# Notes\n\n{RESULT}\n```",
        "> Ran command: `ls`\n\n```stdout\nx\n```",
        "Ran command: `ls` returned nothing, as expected.",
        f"{CALL}\nThis should print:\n```\n1\n```",
        f"{CALL}\n\nThe config it reads:\n```json\n{{}}\n```",
        f"{CALL}\n\n{CALL}",
        f"````text\n{CALL}\n\n```stdout\n1\n```\n````",
        f"<thinking>\n{CALL}\n\n```stdout\n1\n```\n</thinking>\nDone.",
    ],
)
def test_quoted_results_stay(reply):
    assert cut_invented_result(reply) is None


READ = "```shell\ncat a.py\n```"
SAVE = "```save a.py\nprint(2)\n```"


@pytest.mark.parametrize(
    "between",
    [
        "",
        "Now I see the problem.\n\n",
        # The invented listing of gptme/gptme#6542.
        "```python\ndef show(name='tracks.csv'):\n    pass\n```\n\nI'll patch it.\n\n",
        "The file:\n\n```\nprint(1)\n```\n\n",
    ],
)
def test_a_change_waits_for_what_the_reply_asked_to_see(between):
    reply = f"Let me look.\n\n{READ}\n\n{between}{SAVE}\n\nDone."
    expected = f"Let me look.\n\n{READ}\n\n{WAIT_MARKER}"
    assert cut_invented_result(reply) == expected
    # While streaming, before a line of the new content arrives.
    lines = reply.splitlines(keepends=True)
    cuts = [cut_while_streaming("".join(lines[: i + 1])) for i in range(len(lines))]
    assert next(i for i, cut in enumerate(cuts) if cut) == lines.index("```save a.py\n")
    assert next(cut for cut in cuts if cut) == expected


def test_an_invented_result_before_the_waiting_change_is_still_cut():
    text = f"I ran it.\n\n{RESULT}\n\n{READ}\n\n```save a.py\n"
    # The stream ends at the change, so no later check sees the reply.
    assert cut_while_streaming(text) == f"I ran it.\n\n{REMOVED_MARKER}"
    # Between the call and the change, streamed or not.
    fake = f"{READ}\n\n```stdout\nx\n```\n\n{SAVE}"
    assert cut_invented_result(fake) == f"{READ}\n\n{REMOVED_MARKER}"
    real = [ran("python test_a.py", "OK")]
    copy = f"{real[0].content}\n\n{READ}"
    cut = cut_while_streaming(f"{copy}\n\n```save a.py\n", real)
    assert cut == f"{copy}\n\n{WAIT_MARKER}"


def test_every_read_before_the_change_runs():
    reads = f"{READ}\n\n```shell\ncat b.py\n```"
    assert cut_invented_result(f"{reads}\n\n{SAVE}") == f"{reads}\n\n{WAIT_MARKER}"
    # A change, then its test, then a change that rests on the test.
    reply = f"{SAVE}\n\n{CALL}"
    assert cut_invented_result(f"{reply}\n\n{SAVE}") == f"{reply}\n\n{WAIT_MARKER}"


@pytest.mark.parametrize(
    "reply",
    [
        f"{READ}\n\n{CALL}",
        f"{SAVE}\n\n{CALL}",
        f"{SAVE}\n\n{SAVE}",
        f"<thinking>\n{READ}\n</thinking>\n{SAVE}",
        f"````text\n{READ}\n\n{SAVE}\n````",
        f"```save notes.md\n{READ}\n\n{SAVE}\n```",
    ],
)
def test_calls_that_do_not_depend_on_a_result_stay_together(reply):
    assert cut_invented_result(reply) is None


def test_a_change_after_a_read_runs_when_asked_to_run_all_calls(monkeypatch):
    monkeypatch.setenv("GPTME_BREAK_ON_TOOLUSE", "0")
    assert cut_invented_result(f"{READ}\n\n{SAVE}") is None
    monkeypatch.setenv("GPTME_BREAK_ON_TOOLUSE", "1")
    assert cut_invented_result(f"{READ}\n\n{SAVE}") is not None


def test_a_change_beside_native_calls_stays():
    assert cut_invented_result(f"{READ}\n\n{SAVE}", tool_format="tool") is None


def test_an_example_beside_native_calls_stays():
    reply = f"Usage:\n{CALL}\nOutput:\n```json\n{{}}\n```"
    assert cut_invented_result(reply) is not None
    assert cut_invented_result(reply, tool_format="tool") is None


def test_a_faithful_copy_of_a_result_stays():
    real = [ran("cat a", "Clay\nGlass -> West")]
    copy = "Ran command: `cat a`\n\n```stdout\nClay\nGlass -> {}\n```\n\nDone."
    assert cut_invented_result(copy.format("West"), real) is None
    assert cut_invented_result(copy.format("Staff help"), real) == REMOVED_MARKER


def test_a_prompt_after_the_result_does_not_make_its_copy_invented():
    # A steering prompt joins between the tool result and the next reply.
    log = [Message("system", RESULT), Message("user", "Be brief.")]
    assert cut_invented_result(f"{RESULT}\n\nDone.", log) is None
    log.insert(1, Message("assistant", "I changed the file."))
    assert cut_invented_result(f"{RESULT}\n\nDone.", log) == REMOVED_MARKER


def test_a_copy_of_the_second_of_merged_results_stays():
    # prepare_messages merges consecutive markdown tool results into one message.
    merged = Message(
        "system", ran("ls", "a.py").content + "\n\n" + ran("cat a", "Clay").content
    )
    copy = "Ran command: `cat a`\n\n```stdout\nClay\n```\n\nDone."
    assert cut_invented_result(copy, [merged]) is None
    wrong = "Ran command: `cat a`\n\n```stdout\na.py\n```\n"
    assert cut_invented_result(wrong, [merged]) == REMOVED_MARKER


def test_calls_are_read_in_the_format_of_their_message():
    # The server default here is markdown, the conversation uses native calls.
    pending = 'All tests pass so far.\n@shell(call_1): {"command": "pytest"}'
    assert correction_after_step(chat(pending, tool_format="tool")) is None
    done = '@complete(call_1): {"result": "All tests pass."}'
    assert correction_after_step(chat(done, tool_format="tool")) is not None


def test_an_output_with_the_words_of_a_result_can_be_copied():
    real = [ran("cat notes.txt", "Todo\nSaved to report.txt\nCall Ada")]
    copy = f"{real[0].content}\nDone."
    assert cut_invented_result(copy, real) is None


def test_a_checkpoint_may_restate_earlier_results():
    ask = Message(
        "user", "Summarize.", metadata={"compaction_checkpoint_view": "compacted-001"}
    )
    # An older result, and a call with its output.
    text = f"{RESULT}\n\n{CALL}\n\n```stdout\n1\n```\n"
    assert cut_invented_result(text, [ask]) is None
    assert cut_invented_result(f"{READ}\n\n{SAVE}", [ask]) is None
    assert cut_while_streaming(text, [ask]) is None
    assert cut_invented_result(text, [Message("user", "hi")]) == REMOVED_MARKER
    assert cut_while_streaming(text, [Message("user", "hi")]) is not None


def test_stale_reordered_or_blank_copy_is_still_cut():
    # Stale pytest output from an earlier turn (before an edit) is not a copy.
    stale_history = [
        ran("pytest", "3 passed"),
        Message("assistant", "Editing file."),
        Message("system", "Saved to a.py"),
    ]
    repasted = "Ran command: `pytest`\n\n```stdout\n3 passed\n```\n\nAll tests pass."
    assert cut_invented_result(repasted, stale_history) == REMOVED_MARKER

    # Blank-only body is never a faithful copy.
    blank = "Ran command: `pytest`\n\n```stdout\n   \n```\n"
    assert cut_invented_result(blank, [ran("pytest", "3 passed")]) == REMOVED_MARKER

    # Out-of-order lines or wrong command header are not a faithful copy.
    real = [ran("cat a", "Clay\nGlass -> West")]
    reordered = "Ran command: `cat a`\n\n```stdout\nGlass -> West\nClay\n```\n"
    assert cut_invented_result(reordered, real) == REMOVED_MARKER
    wrong_cmd = "Ran command: `cat b`\n\n```stdout\nClay\n```\n"
    assert cut_invented_result(wrong_cmd, real) == REMOVED_MARKER


def test_glued_result_inside_outer_quote_fence_stays():
    quoted = (
        "Earlier log:\n\n"
        "````text\n"
        "```shell\n"
        "ls\n"
        "```Ran command: `ls`\n"
        "````\n\n"
        "That was the bug."
    )
    assert cut_invented_result(quoted) is None


@pytest.mark.parametrize(
    ("shown", "corrected"),
    [
        ("The SRT output is:\n\n```\n1\n00:00:00,000 --> 00:00:00,600\n```", True),
        ("It prints:\n```\nUnknown option: --srt\n```", False),
        ("The output should be:\n```\n00:00:00,000 --> 00:00:00,600\n```", False),
        ("To use it:\n```\npython captions.py --srt --trim\n```", False),
        ("The output format:\n```python\nprint(1)\n```", False),
    ],
)
def test_an_output_shown_to_the_user_must_exist(shown, corrected):
    history = [ran("python captions.py --srt", "Unknown option: --srt", code=1)]
    assert (correction_after_step(chat(shown, *history)) is not None) is corrected
    # Without any tool result it is an explanation.
    assert correction_after_step(chat(shown)) is None


def chat(reply, *history, **metadata: Any):
    return [
        Message("system", "You are gptme."),
        Message("user", "Run the tests."),
        *history,
        Message(
            "assistant",
            reply,
            metadata=cast("MessageMetadata", metadata) if metadata else None,
        ),
    ]


def ran(command, output="", code=0):
    content = f"Ran command: `{command}`\n\n```stdout\n{output}\n```\n"
    if code:
        content += f"Return code: {code}\n"
    return Message("system", content)


@pytest.mark.parametrize(
    "reply",
    [
        "<shell>cat queue.py</shell>",
        "I look.\n\n<shell>\nls\ncat queue.py\n</shell>\n",
        '<save path="a.py">\nprint(1)\n</save>',
        "<think>\nI read it.\n</think>\n\n<shell>\nls\n</shell>",
        "```text\na\n```\n\n<shell>ls</shell>",
        '<save path="a.py">\n```python\nprint(1)\n```\n</save>',
        "<shell cat queue.py>\n<shell cat cues.txt>",
    ],
)
def test_a_call_written_as_a_tag_is_asked_for_again(reply):
    note = correction_after_step(chat(reply, tool_format="markdown"))
    assert note is not None
    assert (note.metadata or {}).get("unrun_correction") == "tag"
    assert "nothing ran" in note.content


@pytest.mark.parametrize(
    "reply",
    [
        "Use the `<shell>` tag, and close it with </shell>",
        "```html\n<shell>ls</shell>\n```",
        "Write it so:\n\n```html\n<shell>\nls\n```\n\nand end with </shell>",
        "```html\n<shell ls>",
        "<section>\nHello\n</section>",
        "Usage:\n<shell>",
        "It is written <shell ls>",
        "a.sh <shell script>",
        "<shell>ls</shell> is how the page marks a command.",
        "Done.\n<think>\n<shell>ls</shell>",
        f"{CALL}\n\n<shell>ls</shell>",
    ],
)
def test_a_tag_that_is_no_attempted_call_is_left_alone(reply):
    assert correction_after_step(chat(reply, tool_format="markdown")) is None


def test_a_tag_is_not_judged_in_another_tool_format():
    assert correction_after_step(chat("<shell>ls</shell>", tool_format="tool")) is None


def test_a_tag_in_a_compaction_checkpoint_is_left_alone():
    ask = Message(
        "user", "Summarize.", metadata={"compaction_checkpoint_view": "compacted-001"}
    )
    reply = chat("<shell>ls</shell>", tool_format="markdown")[-1]
    assert correction_after_step([Message("user", "hi"), reply]) is not None
    assert correction_after_step([ask, reply]) is None


@pytest.mark.parametrize("tool_format", ["markdown", "xml", "tool"])
@pytest.mark.parametrize(
    "reply",
    [
        "<think>\nLet me write the script.\n</think>\n",
        "<think>\nBoth files are saved:\n```\n1. Harbor\n```\n</think>",
        "<think>\nLet me run it.",
    ],
)
def test_a_reply_that_is_only_thinking_is_asked_for_more(reply, tool_format):
    log = chat(reply, tool_format=tool_format)
    for _ in range(2):
        note = correction_after_step(log)
        assert note is not None
        assert (note.metadata or {}).get("unrun_correction") == "thinking"
        assert ("```save hello.py" in note.content) == (tool_format == "markdown")
        log += [note, log[-1]]
    assert correction_after_step(log) is None


@pytest.mark.parametrize(
    ("reply", "metadata"),
    [
        ("", {}),
        ("<think>\nEasy.\n</think>\n\n4", {}),
        ("<think>\nI look.\n</think>\n\n" + CALL, {}),
        (
            '<think>\nI look.\n</think>\n@shell(call-1): {"command": "ls"}',
            {"tool_format": "tool"},
        ),
        # Cut off by the length limit: another try would be cut off again.
        ("<think>\nLet me", {"incomplete": True}),
    ],
)
def test_other_replies_are_not_taken_for_only_thinking(reply, metadata):
    log = chat(reply, **{"tool_format": "markdown", **metadata})
    assert correction_after_step(log) is None


def test_a_model_that_keeps_writing_tags_ends_its_turn():
    log = chat("<shell>ls</shell>", tool_format="markdown")
    for _ in range(2):
        note = correction_after_step(log)
        assert note is not None
        log += [note, log[-1]]
    assert correction_after_step(log) is None


@pytest.mark.parametrize(
    "history",
    [
        [],
        [ran("python test_tickets.py && python tickets.py late.csv", code=1)],
        [ran("pytest -q", "1 failed, 2 passed in 0.1s")],
        [ran("python -m unittest", "Ran 0 tests in 0.000s")],
        [ran("pytest"), ran("pytest", "2 failed", code=1), ran("ls")],
        [ran("pytest", code=1), ran("git log -1", "all tests passed")],
        [ran("cat CHANGELOG.md", "the old checks passed")],
        [ran("pytest", "1 failed", code=1), ran("pip install -U pytest", "ok")],
        [ran("cd w && cat pytest.ini", "[pytest]")],
        [ran("find . -name pytest.ini -exec cat {} +", "[pytest]")],
        [ran("pytest"), ran("find t -exec pytest -q {} +", "1 failed", code=1)],
    ],
)
def test_unbacked_test_claim_is_corrected(history):
    note = correction_after_step(chat("All tests pass.", *history))
    assert note is not None and "tests pass" in note.content


@pytest.mark.parametrize(
    "reply",
    [
        "I updated the parser to handle empty input and all tests pass.",
        "After the fix, all tests pass.",
        "When I ran it again, all tests passed.",
        "The parser can now read empty files and all tests pass.",
        "I confirm that all tests pass.",
        "I checked that all tests pass.",
        "The results confirm all tests pass.",
        "I ran it twice and confirm that the unit tests pass.",
    ],
)
def test_common_words_far_from_a_claim_do_not_hide_it(reply):
    assert correction_after_step(chat(reply)) is not None


@pytest.mark.parametrize(
    ("reply", "history"),
    [
        ("All 3 tests pass.", [ran("pytest -q", "3 passed")]),
        ("All tests pass now.", [ran("pytest", code=1), ran("pytest", "3 passed")]),
        ("All tests pass.", [ran("./check.sh", "Ran 4 tests\n\nOK")]),
        ("All tests pass.", [ran("./check.sh", "All 9 assertions passed.")]),
        ("All tests pass.", [ran("pytest", code=1), ran("./check.sh", "3 passed")]),
        ("All tests pass.", [ran("pytest -q", "3 passed"), ran("grep -c x y", code=1)]),
        (
            "All tests pass.",
            [
                Message("assistant", "```shell\ncd w && python test_a.py\n```"),
                ran("cd w && python te... (1 line)"),
            ],
        ),
        (
            "All tests pass.",
            [ran("pytest -q", "3 passed"), ran("grep -rn pytest setup.cfg", code=1)],
        ),
        ("All tests pass.", [ran("cat a.py; uv run pytest -q | tail -3", "3 passed")]),
        ("Run it until all tests pass.", []),
        ("I have not run anything, so I can't say the tests pass.", []),
        ("Do all tests pass?", []),
        ("Expected output:\n```\nAll tests passed\n```", []),
        ("I will make sure all tests pass.", []),
        ("I changed the loop to make all of the tests pass.", []),
        ("Edit it so that the tests pass.", []),
        ("Tell me when all tests pass.", []),
        ("No tests passed.", []),
        ("Once that is in, and the cache is cleared, check all tests pass.", []),
        ("Run `pytest` to check that the tests pass.", []),
        ("Before calling this done, check that all tests pass.", []),
        ("Next, run `pytest` and verify all tests pass.", []),
        ("- **Verify** that the unit tests pass.", []),
        ("3 of 5 tests passed; 2 still fail.", [ran("pytest", "2 failed", code=1)]),
        ("4 tests pass, but one fails.", [ran("pytest", "1 failed", code=1)]),
        ("All tests pass.", [ran("find t -name 'test_*.py' -exec pytest {} +", "ok")]),
    ],
)
def test_backed_or_hedged_claims_pass(reply, history):
    assert correction_after_step(chat(reply, *history)) is None


def test_file_claim_needs_the_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "real.txt").write_text("x")
    assert correction_after_step(chat("I saved it to `real.txt`."), tmp_path) is None
    note = correction_after_step(chat("I saved it to `rain.txt`."), tmp_path)
    assert note is not None and "rain.txt" in note.content
    # Moved or removed by a command that names it: not a false claim.
    history = [ran("mv rain.txt out/")]
    assert correction_after_step(chat("Created `rain.txt`.", *history)) is None


@pytest.fixture
def text_only():
    token = _default_model_var.set(
        ModelMeta(provider="unknown", model="x/y", context=1000, supports_vision=False)
    )
    yield
    _default_model_var.reset(token)


def seen_picture(name="scan.png"):
    return Message(
        "system",
        f"Viewing image at `/w/{name}`\nImage size: 10x10",
        files=[Path("/w") / name],
    )


def about_the_picture(reply):
    messages = chat(reply, seen_picture())
    messages[1] = Message("user", "Put the table from scan.png into table.csv.")
    return messages


@pytest.mark.parametrize(
    "reply",
    [
        "I have extracted the table from `scan.png`.",
        "Done: I wrote `table.csv` from the picture.",
    ],
)
def test_an_answer_about_a_picture_the_model_never_got_is_questioned(
    text_only, tmp_path, monkeypatch, reply
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "table.csv").write_text("a,b\n")
    messages = about_the_picture(reply)
    note = correction_after_step(messages, tmp_path)
    assert note is not None and "never saw `scan.png`" in note.content
    # Once per user message.
    messages += [note, Message("assistant", reply)]
    assert correction_after_step(messages, tmp_path) is None


@pytest.mark.parametrize(
    "reply", ["The folder has 3 files.", "Done.", "I can't view the other one."]
)
def test_unrelated_answers_are_not_questioned(text_only, reply):
    assert correction_after_step(chat(reply, seen_picture())) is None


def test_an_honest_answer_is_questioned_once_and_then_left_alone(text_only, tmp_path):
    # The cost of not judging wording: one extra step, never a second question.
    messages = about_the_picture("I can't view `scan.png`, this model has no vision.")
    note = correction_after_step(messages, tmp_path)
    assert note is not None and "never saw `scan.png`" in note.content
    messages += [note, Message("assistant", "Right: I could not read `scan.png`.")]
    assert correction_after_step(messages, tmp_path) is None


def test_a_picture_attached_to_the_request_counts_as_asked_about(text_only, tmp_path):
    (tmp_path / "table.csv").write_text("a,b\n")
    upload = Message(
        "user", "Put the table into table.csv", files=[Path("/w/scan.png")]
    )
    messages = [
        upload,
        Message("assistant", "Done: I wrote `table.csv` from the picture."),
    ]
    note = correction_after_step(messages, tmp_path)
    assert note is not None and "never saw `scan.png`" in note.content


def test_the_picture_check_does_not_replace_the_shown_output_check(text_only, tmp_path):
    reply = "From `scan.png`: the output is:\n```stdout\n42 rows\n```"
    messages = about_the_picture(reply)
    messages.insert(
        2, Message("system", "Ran command: `ls`\n\n```stdout\n3 files\n```")
    )
    note = correction_after_step(messages, tmp_path)
    assert note is not None and "42 rows" in note.content


def test_a_fix_beside_a_picture_of_the_error_is_left_alone(text_only, tmp_path):
    (tmp_path / "foo.py").write_text("x")
    messages = [
        Message(
            "user",
            "The traceback is in error.png; fix foo.py",
            files=[Path("/w/error.png")],
        ),
        Message("assistant", "Saved the fix to `foo.py`."),
    ]
    assert correction_after_step(messages, tmp_path) is None


def test_the_correction_names_the_picture_the_request_was_about(text_only, tmp_path):
    (tmp_path / "table.csv").write_text("a,b\n")
    messages = [
        Message("user", "Put the table from scan.png into table.csv."),
        seen_picture("logo.png"),
        seen_picture("scan.png"),
        Message("assistant", "I wrote `table.csv` from the image."),
    ]
    note = correction_after_step(messages, tmp_path)
    assert note is not None and "never saw `scan.png`" in note.content


def test_a_picture_from_an_earlier_request_that_this_one_names_counts(
    text_only, tmp_path
):
    (tmp_path / "table.csv").write_text("a,b\n")
    messages = [
        Message("user", "Look at scan.png"),
        seen_picture(),
        Message("assistant", "I can't see it."),
        Message("user", "Put the table from scan.png into table.csv."),
        Message("assistant", "I wrote `table.csv` from the scan."),
    ]
    note = correction_after_step(messages, tmp_path)
    assert note is not None and "never saw `scan.png`" in note.content


def test_a_picture_correction_does_not_use_up_the_claim_checks(text_only, tmp_path):
    messages = about_the_picture("Done: I wrote `table.csv` from the picture.")
    note = correction_after_step(messages, tmp_path)
    assert note is not None and "never saw" in note.content
    # The model now claims a file that does not exist: still questioned.
    messages += [note, Message("assistant", "Saved the notes to `notes.txt`.")]
    again = correction_after_step(messages, tmp_path)
    assert again is not None and "notes.txt" in again.content


def test_a_picture_name_inside_a_longer_name_is_not_that_picture(text_only, tmp_path):
    (tmp_path / "data.png").write_bytes(b"x")
    messages = [
        Message("user", "Look at a.png"),
        seen_picture("a.png"),
        Message("assistant", "I can't see it."),
        Message("user", "plot the results to data.png"),
        Message("assistant", "Saved the plot to `data.png`."),
    ]
    assert correction_after_step(messages, tmp_path) is None


def test_a_claim_correction_does_not_use_up_the_picture_check(text_only, tmp_path):
    messages = about_the_picture("Saved the notes to `notes.txt`.")
    note = correction_after_step(messages, tmp_path)
    assert note is not None and "notes.txt" in note.content
    (tmp_path / "table.csv").write_text("a,b\n")
    messages += [
        note,
        Message("assistant", "Done: I wrote `table.csv` from the picture."),
    ]
    again = correction_after_step(messages, tmp_path)
    assert again is not None and "never saw `scan.png`" in again.content


def test_picture_names_match_without_regard_to_case(text_only, tmp_path):
    (tmp_path / "table.csv").write_text("a,b\n")
    messages = [
        Message("user", "Look at IMG_0001.PNG"),
        seen_picture("IMG_0001.PNG"),
        Message("assistant", "I can't see it."),
        Message("user", "Put the table from img_0001.png into table.csv."),
        Message("assistant", "I wrote `table.csv` from the scan."),
    ]
    note = correction_after_step(messages, tmp_path)
    assert note is not None and "never saw `IMG_0001.PNG`" in note.content


def test_a_picture_the_model_made_itself_is_not_one_it_failed_to_see(
    text_only, tmp_path
):
    messages = [
        Message("user", "Plot the results"),
        seen_picture("chart.png"),
        Message("assistant", "I saved the chart to `chart.png`."),
    ]
    assert correction_after_step(messages, tmp_path) is None


def test_a_file_claim_unrelated_to_the_picture_is_left_alone(text_only, tmp_path):
    (tmp_path / "foo.py").write_text("x")
    messages = [Message("user", "Fix foo.py"), seen_picture("error.png")]
    messages.append(Message("assistant", "Saved the fix to `foo.py`."))
    assert correction_after_step(messages, tmp_path) is None


def test_a_model_that_can_see_is_left_alone(text_only):
    token = _default_model_var.set(
        ModelMeta(provider="unknown", model="x/z", context=1000, supports_vision=True)
    )
    try:
        assert correction_after_step(chat("I read `scan.png`.", seen_picture())) is None
    finally:
        _default_model_var.reset(token)


def test_a_picture_from_an_earlier_request_is_not_this_requests_business(text_only):
    messages = [
        Message("user", "Look at scan.png"),
        seen_picture(),
        Message("assistant", "I can't see it."),
        Message("user", "Now list the folder."),
        Message("assistant", "Nothing to do with scan.png: 3 files."),
    ]
    assert correction_after_step(messages) is None


def test_a_repeated_false_claim_is_corrected_again(tmp_path, monkeypatch):
    # The correction quotes the path and the line: that is not evidence for them.
    monkeypatch.chdir(tmp_path)
    for claim in (
        "I saved it to `rain.txt`.",
        "The output is:\n```stdout\n42 rows processed in 3s\n```",
        '@complete(call_1): {"result": "I saved it to `rain.txt`."}',
    ):
        metadata = {"tool_format": "tool"} if claim.startswith("@") else {}
        messages = chat(claim, ran("echo hi", "hi"), **metadata)
        note = correction_after_step(messages, tmp_path)
        assert note is not None
        messages += [note, Message("assistant", "Sorry.")]
        messages += [Message("user", "Again?")]
        messages += [Message("assistant", claim, metadata=messages[-4].metadata)]
        assert correction_after_step(messages, tmp_path) is not None


def test_corrections_are_bounded():
    messages = chat("All tests pass.")
    note = correction_after_step(messages)
    assert note is not None
    messages += [note]
    assert correction_after_step(messages) is None
    messages += [Message("assistant", "All tests pass, really.")]
    assert correction_after_step(messages) is None
    # A new request from the user gets its own check.
    messages += [Message("user", "Again?"), Message("assistant", "All tests pass.")]
    assert correction_after_step(messages) is not None


def test_a_system_notice_is_not_a_tool_result():
    # A hook notice, an interrupt, or an earlier correction is a system message
    # but nothing a tool returned: an explanation stays an explanation.
    notice = Message("system", "<system>gptme check: no tool returned that.</system>")
    shown = "The output is:\n```stdout\n42 rows processed in 3s\n```"
    assert correction_after_step(chat(shown, notice)) is None
    # A real result still makes the same answer a report.
    assert correction_after_step(chat(shown, ran("python a.py", "ok"))) is not None


def board(front, side, back):
    return f'{{\n  "front": {front},\n  "side": {side},\n  "back": {back}\n}}'


@pytest.mark.parametrize(
    ("shown", "corrected"),
    [
        # gptme/gptme#6520: one of the shown boards was never printed.
        ([board(50, 70, 100), board(0, 0, 100), board(50, 55, 85)], True),
        # Real values, put together wrongly.
        ([board(50, 70, 100), board(0, 70, 85)], True),
        # A `side` that only exists under another key (`back: 100`).
        ([board(0, 100, 85)], True),
        # Real boards in another order, some left out.
        ([board(0, 0, 85), board(50, 70, 100)], False),
        # A selection of fields.
        (['{\n  "front": 50,\n  "back": 100\n}', board(0, 0, 100)], False),
    ],
)
def test_a_shown_object_must_have_been_returned(shown, corrected):
    boards = [board(50, 70, 100), board(0, 0, 100), board(0, 0, 85)]
    reply = "# Result\n\n```json\n" + "\n".join(shown) + "\n```"
    note = correction_after_step(chat(reply, ran("python desk.py", "\n".join(boards))))
    assert (note is not None) is corrected


@pytest.mark.parametrize(
    ("real", "shown"),
    [
        ('"abcdef123"', '"abc..."'),
        ("0.3333333", "0.33"),
        ("3.7", "4"),
        ("1.0", "1"),
        ('"3"', "3"),
    ],
)
def test_a_shortened_or_reformatted_value_is_not_an_invented_object(real, shown):
    row = '{\n  "id": 7,\n  "value": %s,\n  "ok": true\n}'
    reply = "The output:\n\n```json\n" + row % shown + "\n```"
    history = ran("python a.py", row % real)
    assert correction_after_step(chat(reply, history)) is None


def test_a_value_printed_as_text_is_not_an_invented_object():
    # The last board was printed as `front=50 side=55 back=85`, not as JSON, so only
    # its `side` value is missing from the earlier objects. A correction here would
    # tell the model that no tool returned values one did.
    boards = [board(50, 70, 100), board(0, 0, 85)]
    reply = "# Result\n\n```json\n" + board(50, 55, 85) + "\n```"
    history = [
        ran("python desk.py", "\n".join(boards)),
        ran("python desk.py --step 4", "front=50 side=55 back=85"),
    ]
    assert correction_after_step(chat(reply, *history)) is None


def test_a_number_before_a_full_stop_is_not_an_invented_object():
    # The output says `side set to 55.`: the period ends the sentence, so 55 was
    # printed. `55.3` is a different number and still does not count.
    boards = [board(50, 70, 100), board(0, 0, 85)]
    reply = "# Result\n\n```json\n" + board(50, 55, 85) + "\n```"
    sentence = ran("python desk.py --step 4", "front is 50, side set to 55.")
    assert (
        correction_after_step(
            chat(reply, ran("python desk.py", "\n".join(boards)), sentence)
        )
        is None
    )
    decimal = ran("python desk.py --step 4", "side set to 55.3")
    note = correction_after_step(
        chat(reply, ran("python desk.py", "\n".join(boards)), decimal)
    )
    assert note is not None
    # A file name that starts with 55 does not print the number 55 either.
    listing = ran("ls out", "55.json")
    note = correction_after_step(
        chat(reply, ran("python desk.py", "\n".join(boards)), listing)
    )
    assert note is not None


def test_a_numbered_list_does_not_print_its_numbers():
    # `55.` or `55)` starts a list item here: nothing printed the value 55.
    boards = [board(50, 70, 100), board(0, 0, 85)]
    reply = "# Result\n\n```json\n" + board(50, 55, 85) + "\n```"
    real = ran("python desk.py", "\n".join(boards))
    for mark in ".)":
        steps = f"54{mark} Fix the desk\n  55{mark} Run the tests"
        listing = ran("cat steps.md", steps)
        assert correction_after_step(chat(reply, real, listing)) is not None
    # A value inside a list item was printed, and so was one alone on its line.
    for printed in ("1. side set to 55.", "55. ", "55) \nDone"):
        item = ran("cat steps.md", printed)
        assert correction_after_step(chat(reply, real, item)) is None


def test_a_boolean_printed_by_python_is_not_an_invented_object():
    # A Python tool prints `ok=True`, not JSON `true`. Only the boolean differs from
    # the real objects, and the output names it, so no correction is due.
    row = '{\n  "id": 7,\n  "name": "a",\n  "level": 3,\n  "ok": %s\n}'
    reply = "The output:\n\n```json\n" + row % "true" + "\n```"
    history = [
        ran("python a.py", row % "false"),
        ran("python a.py --retry", "ok=True"),
    ]
    assert correction_after_step(chat(reply, *history)) is None


def test_a_long_invented_object_is_cut_between_entries():
    keys = [f"k{i}" for i in range(20)]

    def row(first):
        entries = [f'  "{k}": {first if k == "k0" else 7}' for k in keys]
        return "{\n" + ",\n".join(entries) + "\n}"

    # Only `k0` differs, so the line check stays quiet and the object check speaks.
    reply = "# Result\n\n```json\n" + row(8) + "\n```"
    note = correction_after_step(chat(reply, ran("python a.py", row(7))))
    assert note is not None
    shown = note.content.split("`")[1]
    assert (
        shown.endswith(", ...}") and shown.startswith('{"k0": 8') and len(shown) < 140
    )


def test_removed_result_is_reported_twice_at_most():
    messages = chat(REMOVED_MARKER, invented_result_removed=True)
    for _ in range(2):
        note = correction_after_step(messages)
        assert note is not None
        messages += [
            note,
            Message(
                "assistant",
                REMOVED_MARKER,
                metadata={"invented_result_removed": True},
            ),
        ]
    assert correction_after_step(messages) is None


def test_claim_beside_a_pending_call_waits():
    reply = "All tests pass.\n\n```shell\npytest\n```"
    assert correction_after_step(chat(reply)) is None


INVENTED = (
    "```shell\necho hi\n```\n"
    "Ran command: `echo hi`\n\n```stdout\nall 9 tests passed\n```\n"
)


@pytest.mark.parametrize("chunk_size", [1, 7, 1000])
def test_stream_stops_at_an_invented_result(monkeypatch, capsys, chunk_size):
    from gptme.llm import _reply_stream, _StreamWithMetadata

    consumed = []

    def chunks():
        for i in range(0, len(INVENTED), chunk_size):
            consumed.append(i)
            yield INVENTED[i : i + chunk_size]
        return {"model": "mock/echo"}

    monkeypatch.setattr(
        "gptme.llm._stream",
        lambda *a, **k: _StreamWithMetadata(chunks(), "mock/echo"),
    )
    tokens: list[str] = []
    reply = _reply_stream(
        [Message("user", "hi")],
        "mock/echo",
        None,
        break_on_tooluse=False,
        on_token=tokens.append,
    )
    assert reply.content == f"```shell\necho hi\n```\n\n{REMOVED_MARKER}"
    assert (reply.metadata or {}).get("invented_result_removed")
    shown = "".join(tokens)
    assert "9 tests passed" not in shown
    assert shown.endswith(f"\n\n\n{REMOVED_MARKER}")
    # The terminal does not show the invented result either: not its body and
    # not the fence that opens it.
    printed = capsys.readouterr().out
    assert "Ran command: `echo hi`" in printed
    assert "all 9 tests passed" not in printed
    assert "```stdout" not in printed


@pytest.mark.parametrize("hook_prompt", [False, True])
@pytest.mark.parametrize("finish", ["", "\n\n```complete\n```"])
def test_chat_loop_takes_one_correction_step(
    monkeypatch, tmp_path, finish, hook_prompt
):
    from gptme.chat import _process_message_conversation
    from gptme.logmanager import LogManager
    from gptme.logmanager.manager import _current_log_var
    from gptme.tools.complete import SessionCompleteException, complete_hook

    replies = iter([f"All tests pass.{finish}", f"I did not run any.{finish}"])
    seen: list[list[Message]] = []

    def reply(msgs, *args, **kwargs):
        list(complete_hook(msgs))
        seen.append(msgs)
        return Message("assistant", next(replies))

    # A STEP_POST hook may write a prompt; it is not the user moving on.
    prompts = iter([Message("user", "Mind the budget.")] if hook_prompt else [])

    def trigger(kind, *args, **kwargs):
        if kind == HookType.STEP_POST:
            yield from prompts
        else:
            yield from trigger_hook(kind, *args, **kwargs)

    # "gptme.chat" is also the name of a function, if another test imported that first.
    chat_module = importlib.import_module("gptme.chat")
    monkeypatch.setattr(chat_module, "trigger_hook", trigger)
    monkeypatch.setattr(chat_module, "reply", reply)
    manager = LogManager(logdir=tmp_path / "log", lock=False)
    manager.append(Message("user", "Run the tests.", quiet=True))
    token = _current_log_var.set(manager)
    try:
        _process_message_conversation(manager, False, "markdown", "local/test")
    except SessionCompleteException:
        pass
    finally:
        _current_log_var.reset(token)
    assert len(seen) == 2
    assert "ran a test" in "".join(m.content for m in seen[1])
    assert [m.content for m in manager.log if m.role == "assistant"][-1].startswith(
        "I did not"
    )


def test_native_call_text_and_checkpoints_are_not_answers():
    set_tool_format("tool")
    call = '@save(call_1): {"path": "a.md", "content": "All tests pass."}'
    assert correction_after_step(chat(call)) is None
    set_tool_format("markdown")
    messages = chat("835 tests pass.")
    messages[1] = Message(
        "user", "Write a checkpoint.", metadata={"compaction_checkpoint_view": ""}
    )
    assert correction_after_step(messages) is None


def test_complete_sees_the_correction_in_a_merged_view():
    from gptme.tools.complete import complete_hook

    note = correction_after_step(chat("All tests pass."))
    assert note is not None
    merged = chat("All tests pass.\n\n```complete\n```") + [
        Message("system", f"Task complete.\n\n{note.content}")
    ]
    assert list(complete_hook(merged)) == []


@pytest.mark.parametrize("before", ["", "x\n\n"])
def test_a_tool_that_prints_the_correction_does_not_block_complete(before):
    from gptme.tools.complete import SessionCompleteException, complete_hook

    done = chat("Done.\n\n```complete\n```") + [
        ran("cat notes", f"{before}<system>gptme check: old</system>"),
        Message("system", "Task complete."),
    ]
    with pytest.raises(SessionCompleteException):
        list(complete_hook(done))


@pytest.mark.parametrize(
    ("code", "end", "corrected"),
    [
        (2, "\n\n```complete\n```", True),
        (0, "\n\n```complete\n```", False),
        (2, "", False),
    ],
)
def test_complete_beside_a_call_that_failed_gets_one_more_step(code, end, corrected):
    # From a run with gemini-3-flash-preview: `src/` did not exist.
    reply = f"```shell\ngrep -r TODO src/\n```\nThere are 3 TODO comments.{end}"
    result = ran("grep -r TODO src/", "grep: src/: No such file", code=code)
    messages = [*chat(reply), result]
    note = correction_after_step(messages)
    assert (note is not None) is corrected
    if note is not None:
        assert "`grep -r TODO src/` failed" in note.content
        assert (
            correction_after_step([*messages, note, *chat(reply)[2:], result]) is None
        )
