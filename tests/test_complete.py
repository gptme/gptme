"""Tests for complete tool and auto-reply hook."""

from unittest.mock import MagicMock, patch

import pytest

from gptme.logmanager import Log
from gptme.message import Message
from gptme.tools import todo
from gptme.tools.base import ToolUse, get_tool_format, set_tool_format
from gptme.tools.complete import (
    SessionCompleteException,
    auto_reply_hook,
    stuck_detect_hook,
)


class TestAutoReplyHook:
    """Tests for auto_reply_hook behavior."""

    def test_no_auto_replies(self):
        """Should not exit when no auto-replies have been sent."""
        messages = [
            Message("assistant", "Let me work on this\n```shell\nls\n```"),
            Message("user", "Please continue"),
            Message("assistant", "Some response without tools"),
        ]

        # Create mock manager
        manager = MagicMock()
        manager.log = Log(messages)

        # Should yield auto-reply message, not raise
        result = list(auto_reply_hook(manager, interactive=False, prompt_queue=None))
        assert len(result) == 1
        assert isinstance(result[0], Message)
        assert "use the `complete` tool" in result[0].content

    def test_one_auto_reply(self):
        """Should not exit after just one auto-reply."""
        messages = [
            Message("assistant", "Working\n```shell\nls\n```"),
            Message(
                "user",
                "<system>No tool call detected in last message. Did you mean to finish? If so, make sure you are completely done and then use the `complete` tool to end the session.</system>",
            ),
            Message("assistant", "Still working without tools"),
        ]

        manager = MagicMock()
        manager.log = Log(messages)

        # Should yield second auto-reply, not raise
        result = list(auto_reply_hook(manager, interactive=False, prompt_queue=None))
        assert len(result) == 1
        assert isinstance(result[0], Message)
        assert "use the `complete` tool" in result[0].content

    def test_two_auto_replies_exits(self):
        """Should exit after two auto-replies without tools."""
        messages = [
            Message("assistant", "Working\n```shell\nls\n```"),
            Message(
                "user",
                "<system>No tool call detected in last message. Did you mean to finish? If so, make sure you are completely done and then use the `complete` tool to end the session.</system>",
            ),
            Message("assistant", "First response without tools"),
            Message(
                "user",
                "<system>No tool call detected in last message. Did you mean to finish? If so, make sure you are completely done and then use the `complete` tool to end the session.</system>",
            ),
            Message("assistant", "Second response without tools"),
        ]

        manager = MagicMock()
        manager.log = Log(messages)

        # Should raise SessionCompleteException
        with pytest.raises(SessionCompleteException) as exc_info:
            list(auto_reply_hook(manager, interactive=False, prompt_queue=None))

        assert "2 auto-reply confirmations" in str(exc_info.value)

    def test_auto_reply_with_tools_resets_count(self):
        """Should reset count when tools are used after auto-reply."""
        messages = [
            Message("assistant", "Initial work\n```shell\nls\n```"),
            Message(
                "user",
                "<system>No tool call detected in last message. Did you mean to finish? If so, make sure you are completely done and then use the `complete` tool to end the session.</system>",
            ),
            Message(
                "assistant", "Doing more work\n```shell\npwd\n```"
            ),  # Tools used - resets count
            Message(
                "user",
                "<system>No tool call detected in last message. Did you mean to finish? If so, make sure you are completely done and then use the `complete` tool to end the session.</system>",
            ),
            Message("assistant", "Another response without tools"),
        ]

        manager = MagicMock()
        manager.log = Log(messages)

        # Mock tool detection to return tools for messages with shell blocks
        def mock_iter_from_content(content):
            if "```shell" in content and "```" in content:
                yield ToolUse(tool="shell", args=[], content="ls", kwargs={})

        with patch.object(
            ToolUse, "iter_from_content", side_effect=mock_iter_from_content
        ):
            # Should yield auto-reply (only 1 in consecutive sequence), not raise
            result = list(
                auto_reply_hook(manager, interactive=False, prompt_queue=None)
            )
            assert len(result) == 1
            assert isinstance(result[0], Message)
            assert "use the `complete` tool" in result[0].content

    def test_interactive_mode_skips_hook(self):
        """Should not run in interactive mode."""
        messages = [
            Message("assistant", "Response without tools"),
        ]

        manager = MagicMock()
        manager.log = Log(messages)

        # Should return None in interactive mode
        result = list(auto_reply_hook(manager, interactive=True, prompt_queue=None))
        assert len(result) == 0

    def test_queued_prompts_skips_hook(self):
        """Should not run when prompts are queued."""
        messages = [
            Message("assistant", "Response without tools"),
        ]

        manager = MagicMock()
        manager.log = Log(messages)

        # Should return None when prompts are queued
        result = list(
            auto_reply_hook(manager, interactive=False, prompt_queue=["some prompt"])
        )
        assert len(result) == 0

    def test_assistant_with_tools_skips_hook(self):
        """Should not run when assistant used tools."""
        messages = [
            Message("assistant", "Working on it\n```shell\nls -la\n```"),
        ]

        manager = MagicMock()
        manager.log = Log(messages)

        # Mock tool detection to return tools
        def mock_iter_from_content(content):
            if "```shell" in content:
                yield ToolUse(tool="shell", args=[], content="ls -la", kwargs={})

        with patch.object(
            ToolUse, "iter_from_content", side_effect=mock_iter_from_content
        ):
            # Should return None when tools were used
            result = list(
                auto_reply_hook(manager, interactive=False, prompt_queue=None)
            )
            assert len(result) == 0

    def test_two_auto_replies_mixed_variants_exits(self):
        """Should exit after two no-tool replies even when the two auto-reply
        messages are *different* variants.

        Realistic production case: the first turn has incomplete todos, so the
        reminder variant fires; the model then completes the todos but still
        produces a tool-less response, so the confirm variant fires. Both
        variants share the ``"No tool call detected in last message"`` marker,
        so they must count toward the same exit threshold. This is the exact
        cross-variant counting that gptme/gptme#2846 fixed — before that, the
        two full-string markers were distinct and a mixed sequence undercounted
        and never exited (infinite cycle).
        """
        messages = [
            Message("assistant", "Working\n```shell\nls\n```"),
            # First auto-reply: incomplete-todos (reminder) variant
            Message(
                "user",
                "<system>No tool call detected in last message. You have incomplete todos:\n- Implement feature X (in_progress)\n\nPlease continue working on these tasks, or mark them complete/remove them before finishing.</system>",
            ),
            Message("assistant", "First response without tools"),
            # Second auto-reply: confirm variant (todos now done, still no tools)
            Message(
                "user",
                "<system>No tool call detected in last message. Did you mean to finish? If so, make sure you are completely done and then use the `complete` tool to end the session.</system>",
            ),
            Message("assistant", "Second response without tools"),
        ]

        manager = MagicMock()
        manager.log = Log(messages)

        # Should raise SessionCompleteException despite the two messages being
        # different variants (regression guard for the shared marker).
        with pytest.raises(SessionCompleteException) as exc_info:
            list(auto_reply_hook(manager, interactive=False, prompt_queue=None))

        assert "2 auto-reply confirmations" in str(exc_info.value)


class TestTodoContinuationEnforcer:
    """Tests for todo-based continuation enforcement."""

    def setup_method(self):
        """Clear todos before each test."""
        todo._get_todos().clear()

    def teardown_method(self):
        """Clear todos after each test."""
        todo._get_todos().clear()

    def test_auto_reply_with_incomplete_todos(self):
        """Should mention incomplete todos when they exist."""
        # Add some incomplete todos
        todo._get_todos()["1"] = {
            "id": "1",
            "text": "Implement feature X",
            "state": "in_progress",
            "created": "2025-01-01T00:00:00",
            "updated": "2025-01-01T00:00:00",
        }
        todo._get_todos()["2"] = {
            "id": "2",
            "text": "Write tests",
            "state": "pending",
            "created": "2025-01-01T00:00:00",
            "updated": "2025-01-01T00:00:00",
        }

        messages = [
            Message("assistant", "Let me think about this..."),
        ]

        manager = MagicMock()
        manager.log = Log(messages)

        result = list(auto_reply_hook(manager, interactive=False, prompt_queue=None))
        assert len(result) == 1
        assert isinstance(result[0], Message)
        # Should mention incomplete todos
        assert "incomplete todos" in result[0].content
        assert "Implement feature X" in result[0].content
        assert "Write tests" in result[0].content

    def test_two_auto_replies_with_incomplete_todos_exits(self):
        """Should exit after 2 consecutive no-tool replies even with incomplete todos."""
        # Add incomplete todos
        todo._get_todos()["1"] = {
            "id": "1",
            "text": "Implement feature X",
            "state": "in_progress",
            "created": "2025-01-01T00:00:00",
            "updated": "2025-01-01T00:00:00",
        }

        messages = [
            Message("assistant", "Working\n```shell\nls\n```"),
            Message(
                "user",
                "<system>No tool call detected in last message. You have incomplete todos:\n- Implement feature X (in_progress)\n\nPlease continue working on these tasks, or mark them complete/remove them before finishing.</system>",
            ),
            Message("assistant", "First response without tools"),
            Message(
                "user",
                "<system>No tool call detected in last message. You have incomplete todos:\n- Implement feature X (in_progress)\n\nPlease continue working on these tasks, or mark them complete/remove them before finishing.</system>",
            ),
            Message("assistant", "Second response without tools"),
        ]

        manager = MagicMock()
        manager.log = Log(messages)

        # Should raise SessionCompleteException (not cycle infinitely)
        with pytest.raises(SessionCompleteException) as exc_info:
            list(auto_reply_hook(manager, interactive=False, prompt_queue=None))

        assert "2 auto-reply confirmations" in str(exc_info.value)

    def test_auto_reply_without_incomplete_todos(self):
        """Should show normal message when no incomplete todos."""
        # Add only completed todos
        todo._get_todos()["1"] = {
            "id": "1",
            "text": "Done task",
            "state": "completed",
            "created": "2025-01-01T00:00:00",
            "updated": "2025-01-01T00:00:00",
        }

        messages = [
            Message("assistant", "Let me think about this..."),
        ]

        manager = MagicMock()
        manager.log = Log(messages)

        result = list(auto_reply_hook(manager, interactive=False, prompt_queue=None))
        assert len(result) == 1
        assert isinstance(result[0], Message)
        # Should show normal "Did you mean to finish?" message
        assert "Did you mean to finish?" in result[0].content
        assert "use the `complete` tool" in result[0].content

    @pytest.mark.parametrize("unattended_y", [False, True])
    def test_auto_reply_is_not_a_yes_to_an_offer(self, unattended_y):
        """An answer that ends on an offer must not read the nudge as approval (#6543)."""
        messages = [
            Message("user", "Run the cue sheet and compare it with the written order."),
            Message("assistant", "`sorted()` reorders them. Shall I apply that fix?"),
        ]
        manager = MagicMock()
        manager.log = Log(messages)

        [nudge] = auto_reply_hook(
            manager,
            interactive=unattended_y,
            prompt_queue=None,
            no_confirm=unattended_y,
        )
        assert isinstance(nudge, Message)
        assert "not a reply from the user" in nudge.content
        assert "only offered or suggested undone" in nudge.content
        # Unfinished work still has to go on.
        assert "not done yet," in nudge.content
        assert "continue with" in nudge.content

    def test_auto_reply_empty_todos(self):
        """Should show normal message when todo list is empty."""
        # Ensure no todos
        assert len(todo._get_todos()) == 0

        messages = [
            Message("assistant", "Let me think about this..."),
        ]

        manager = MagicMock()
        manager.log = Log(messages)

        result = list(auto_reply_hook(manager, interactive=False, prompt_queue=None))
        assert len(result) == 1
        assert isinstance(result[0], Message)
        # Should show normal "Did you mean to finish?" message
        assert "Did you mean to finish?" in result[0].content


class TestTodoHelpers:
    """Tests for todo helper functions."""

    def setup_method(self):
        """Clear todos before each test."""
        todo._get_todos().clear()

    def teardown_method(self):
        """Clear todos after each test."""
        todo._get_todos().clear()

    def test_has_incomplete_todos_true(self):
        """Should return True when incomplete todos exist."""
        todo._get_todos()["1"] = {
            "id": "1",
            "text": "Task",
            "state": "pending",
            "created": "2025-01-01T00:00:00",
            "updated": "2025-01-01T00:00:00",
        }
        assert todo.has_incomplete_todos() is True

    def test_has_incomplete_todos_in_progress(self):
        """Should return True for in_progress todos."""
        todo._get_todos()["1"] = {
            "id": "1",
            "text": "Task",
            "state": "in_progress",
            "created": "2025-01-01T00:00:00",
            "updated": "2025-01-01T00:00:00",
        }
        assert todo.has_incomplete_todos() is True

    def test_has_incomplete_todos_false(self):
        """Should return False when all todos are completed."""
        todo._get_todos()["1"] = {
            "id": "1",
            "text": "Task",
            "state": "completed",
            "created": "2025-01-01T00:00:00",
            "updated": "2025-01-01T00:00:00",
        }
        assert todo.has_incomplete_todos() is False

    def test_has_incomplete_todos_empty(self):
        """Should return False when no todos exist."""
        assert todo.has_incomplete_todos() is False

    def test_get_incomplete_todos_summary(self):
        """Should return formatted summary of incomplete todos."""
        todo._get_todos()["1"] = {
            "id": "1",
            "text": "Task 1",
            "state": "in_progress",
            "created": "2025-01-01T00:00:00",
            "updated": "2025-01-01T00:00:00",
        }
        todo._get_todos()["2"] = {
            "id": "2",
            "text": "Task 2",
            "state": "pending",
            "created": "2025-01-01T00:00:00",
            "updated": "2025-01-01T00:00:00",
        }

        summary = todo.get_incomplete_todos_summary()
        assert "Task 1" in summary
        assert "Task 2" in summary
        assert "🔄" in summary  # in_progress emoji
        assert "🔲" in summary  # pending emoji

    def test_get_incomplete_todos_summary_empty(self):
        """Should return empty string when no incomplete todos."""
        todo._get_todos()["1"] = {
            "id": "1",
            "text": "Done",
            "state": "completed",
            "created": "2025-01-01T00:00:00",
            "updated": "2025-01-01T00:00:00",
        }
        assert todo.get_incomplete_todos_summary() == ""


# ---------------------------------------------------------------------------
# TestStuckDetectHook
# ---------------------------------------------------------------------------


def _make_stuck_manager(repeat: int, extra_user_nudges: int = 0):
    """Build a LogManager mock that looks like a session with `repeat` identical
    assistant turns (each calling the `shell` tool with the same args)."""
    shell_content = "```shell\nwhich python3\n```"

    msgs: list[Message] = []
    for _ in range(repeat):
        msgs.append(Message("assistant", shell_content))
        msgs.append(Message("system", "/usr/bin/python3", call_id="call_001"))

    # Prepend any already-injected stuck nudges (simulate prior escalations)
    for _ in range(extra_user_nudges):
        msgs.insert(
            0,
            Message(
                "user",
                "<system>You appear stuck: …</system>",
                metadata={"harness_nudge": True},  # as stuck_detect_hook writes it
            ),
        )

    log = MagicMock()
    log.messages = msgs
    manager = MagicMock()
    manager.log = log
    return manager


class TestStuckDetectHook:
    """Tests for stuck_detect_hook behavior in interactive vs non-interactive mode."""

    def test_non_interactive_nudges_when_stuck(self, monkeypatch):
        """In non-interactive mode, nudge is injected after repeat_threshold repeats."""
        monkeypatch.setenv("GPTME_STUCK_REPEAT_THRESHOLD", "3")
        monkeypatch.setenv("GPTME_STUCK_DETECT", "1")
        manager = _make_stuck_manager(repeat=3)
        results = list(stuck_detect_hook(manager, interactive=False, prompt_queue=None))
        assert len(results) == 1
        assert isinstance(results[0], Message)
        assert "appear stuck" in results[0].content

    def test_non_interactive_raises_after_escalations(self, monkeypatch):
        """After escalate_max escalations in non-interactive mode, raises SessionCompleteException."""
        monkeypatch.setenv("GPTME_STUCK_REPEAT_THRESHOLD", "3")
        monkeypatch.setenv("GPTME_STUCK_ESCALATE_MAX", "1")
        monkeypatch.setenv("GPTME_STUCK_DETECT", "1")
        manager = _make_stuck_manager(repeat=3, extra_user_nudges=1)
        with pytest.raises(SessionCompleteException):
            list(stuck_detect_hook(manager, interactive=False, prompt_queue=None))

    def test_warning_logger_compatibility(self, monkeypatch, caplog):
        """Nudge and exit warnings retain the historical logger and RCA fields."""
        monkeypatch.setenv("GPTME_STUCK_REPEAT_THRESHOLD", "3")
        monkeypatch.setenv("GPTME_STUCK_ESCALATE_MAX", "1")
        monkeypatch.setenv("GPTME_STUCK_DETECT", "1")
        caplog.set_level("ERROR")
        caplog.set_level("WARNING", logger="gptme.tools.complete")

        manager = _make_stuck_manager(repeat=3)
        list(stuck_detect_hook(manager, interactive=False))
        assert len(caplog.records) == 1
        nudge = caplog.records[0]
        assert nudge.name == "gptme.tools.complete"
        assert nudge.getMessage().startswith("Stuck detected:")
        assert nudge.tool == "shell"
        assert nudge.classification == "unknown"
        assert nudge.evidence == ""

        caplog.clear()
        manager = _make_stuck_manager(repeat=3, extra_user_nudges=1)
        with pytest.raises(SessionCompleteException):
            list(stuck_detect_hook(manager, interactive=False))
        assert len(caplog.records) == 1
        assert caplog.records[0].name == "gptme.tools.complete"
        assert caplog.records[0].getMessage().startswith("Stuck loop not broken")

    def test_interactive_nudges_when_stuck(self, monkeypatch):
        """In interactive mode (e.g. web sessions), nudge is still injected when stuck."""
        monkeypatch.setenv("GPTME_STUCK_REPEAT_THRESHOLD", "3")
        monkeypatch.setenv("GPTME_STUCK_DETECT", "1")
        manager = _make_stuck_manager(repeat=3)
        results = list(stuck_detect_hook(manager, interactive=True, prompt_queue=None))
        assert len(results) == 1
        assert isinstance(results[0], Message)
        assert "appear stuck" in results[0].content

    def test_interactive_does_not_raise_after_escalations(self, monkeypatch):
        """After escalate_max escalations in interactive mode, returns quietly (no force-exit)."""
        monkeypatch.setenv("GPTME_STUCK_REPEAT_THRESHOLD", "3")
        monkeypatch.setenv("GPTME_STUCK_ESCALATE_MAX", "1")
        monkeypatch.setenv("GPTME_STUCK_DETECT", "1")
        manager = _make_stuck_manager(repeat=3, extra_user_nudges=1)
        # Must NOT raise — user can break the loop manually
        results = list(stuck_detect_hook(manager, interactive=True, prompt_queue=None))
        assert results == []

    def test_below_threshold_no_action(self, monkeypatch):
        """Below repeat_threshold, no nudge is emitted."""
        monkeypatch.setenv("GPTME_STUCK_REPEAT_THRESHOLD", "3")
        monkeypatch.setenv("GPTME_STUCK_DETECT", "1")
        manager = _make_stuck_manager(repeat=2)
        results = list(stuck_detect_hook(manager, interactive=False, prompt_queue=None))
        assert results == []

    def test_changing_output_poll_is_not_stuck(self, monkeypatch):
        """The same call returning different output each time is progress."""
        monkeypatch.setenv("GPTME_STUCK_REPEAT_THRESHOLD", "3")
        monkeypatch.setenv("GPTME_STUCK_ESCALATE_MAX", "1")
        monkeypatch.setenv("GPTME_STUCK_DETECT", "1")
        msgs: list[Message] = []
        for n in range(8):
            msgs.append(Message("assistant", "```shell\nsleep 60; gh pr checks 1\n```"))
            msgs.append(Message("system", f"{n} of 10 checks passed", call_id=f"c{n}"))
        manager = _make_stuck_manager(repeat=0)
        manager.log.messages = msgs
        assert (
            list(stuck_detect_hook(manager, interactive=False, prompt_queue=None)) == []
        )

    def test_poll_that_stops_changing_is_stuck(self, monkeypatch):
        """Once the output stops changing, the identical repeats count again."""
        monkeypatch.setenv("GPTME_STUCK_REPEAT_THRESHOLD", "3")
        monkeypatch.setenv("GPTME_STUCK_DETECT", "1")
        msgs: list[Message] = []
        for n in (1, 2, 3, 3, 3, 3):
            msgs.append(Message("assistant", "```shell\nsleep 60; gh pr checks 1\n```"))
            msgs.append(Message("system", f"{n} of 10 checks passed"))
        manager = _make_stuck_manager(repeat=0)
        manager.log.messages = msgs
        results = list(stuck_detect_hook(manager, interactive=False, prompt_queue=None))
        assert len(results) == 1
        nudge = results[0]
        assert isinstance(nudge, Message)
        assert "repeated 4 times" in nudge.content

    def test_hook_notices_between_turns_do_not_hide_the_loop(self, monkeypatch):
        """Hook messages (token/time awareness) change every turn; the tool's own
        result does not. Only the call's output may count as progress."""
        monkeypatch.setenv("GPTME_STUCK_REPEAT_THRESHOLD", "3")
        monkeypatch.setenv("GPTME_STUCK_DETECT", "1")
        msgs: list[Message] = []
        for n in range(3):
            msgs.append(Message("assistant", "```shell\npytest tests/test_x.py\n```"))
            msgs.append(
                Message("system", "1 failed, 3 passed", metadata={"tool_call": 0})
            )
            msgs.append(
                Message(
                    "system", f"Retained log estimate: {1000 + n} tokens", hide=True
                )
            )
        manager = _make_stuck_manager(repeat=0)
        manager.log.messages = msgs
        results = list(stuck_detect_hook(manager, interactive=False, prompt_queue=None))
        assert len(results) == 1

    @pytest.mark.parametrize(
        "timings",
        [
            ("0.53s", "0.61s", "1.2 s"),
            ("3s", "12s", "4 s"),
            ("12ms", "13.5ms", "14 ms"),
            (
                "2026-12-09T19:25:10Z",
                "2026-12-09T19:26:11Z",
                "2026-12-09T19:27:12Z",
            ),
            ("19:25:10", "19:26:11", "19:27:12"),
        ],
        ids=[
            "decimal-seconds",
            "integer-seconds",
            "milliseconds",
            "iso",
            "clock",
        ],
    )
    def test_changing_duration_is_not_progress(self, monkeypatch, timings):
        """Each timing format varies independently in an otherwise identical run."""
        monkeypatch.setenv("GPTME_STUCK_REPEAT_THRESHOLD", "3")
        monkeypatch.setenv("GPTME_STUCK_DETECT", "1")
        msgs: list[Message] = []
        for timing in timings:
            msgs.append(Message("assistant", "```shell\npytest tests/test_x.py\n```"))
            msgs.append(
                Message(
                    "system",
                    f"FAILED test_x - 1 failed; timing: {timing}",
                    metadata={"tool_call": 0},
                )
            )
        manager = _make_stuck_manager(repeat=0)
        manager.log.messages = msgs
        results = list(stuck_detect_hook(manager, interactive=False, prompt_queue=None))
        assert len(results) == 1

    @pytest.mark.parametrize(
        "outputs",
        [
            tuple(
                f"--- FAIL: TestFoo ({n}.01s)\n"
                f"    --- FAIL: TestFoo/bar (0.0{n}s)\n"
                f"FAIL\texample.com/project\t0.0{n}5s\nFAIL"
                for n in range(3)
            ),
            tuple(f"1 failed in 6{n}.12s (0:01:0{n})" for n in range(3)),
            tuple(
                f"ERROR: file not found: test_missing.py\nno tests ran in 0.0{n}s"
                for n in range(3)
            ),
            tuple(
                f"real\t0m0.0{n}s\nuser\t0m0.0{n}s\nsys\t0m0.0{n}s" for n in range(3)
            ),
        ],
        ids=["go-test", "pytest-long-summary", "pytest-no-tests", "shell-time"],
    )
    def test_wrapped_timings_do_not_hide_a_loop(self, monkeypatch, outputs):
        monkeypatch.setenv("GPTME_STUCK_REPEAT_THRESHOLD", "3")
        monkeypatch.setenv("GPTME_STUCK_DETECT", "1")
        manager = _make_stuck_manager(repeat=0)
        manager.log.messages = [
            msg
            for output in outputs
            for msg in (
                Message("assistant", "```shell\nrun-tests\n```"),
                Message("system", output, metadata={"tool_call": 0}),
            )
        ]
        assert (
            len(list(stuck_detect_hook(manager, interactive=False, prompt_queue=None)))
            == 1
        )

    @pytest.mark.parametrize(
        "output",
        [
            "latest_processed: 2026-12-09T19:2{n}:10Z",
            "2026-12-09T19:2{n}:10Z",
            "[2026-12-09 19:20:1{n}] FAILED test_x",
            "R  0:0{n}:12  1 node01",
            "1:0{n}:03 python3 worker.py",
            "Deployment starts in {n}0s",
        ],
    )
    def test_advancing_timestamp_data_is_progress(self, monkeypatch, output):
        """Watermarks and elapsed clocks are data, not execution timestamps."""
        monkeypatch.setenv("GPTME_STUCK_REPEAT_THRESHOLD", "3")
        monkeypatch.setenv("GPTME_STUCK_DETECT", "1")
        manager = _make_stuck_manager(repeat=0)
        manager.log.messages = [
            msg
            for n in range(8)
            for msg in (
                Message("assistant", "```shell\nsleep 60; poll-status\n```"),
                Message("system", output.format(n=n), metadata={"tool_call": 0}),
            )
        ]
        assert (
            list(stuck_detect_hook(manager, interactive=False, prompt_queue=None)) == []
        )

    @pytest.mark.parametrize("elapsed", ["{n}m12s", "{n}s", "{n}.5s"])
    def test_ci_elapsed_column_is_progress(self, monkeypatch, elapsed):
        monkeypatch.setenv("GPTME_STUCK_REPEAT_THRESHOLD", "3")
        monkeypatch.setenv("GPTME_STUCK_DETECT", "1")
        manager = _make_stuck_manager(repeat=0)
        manager.log.messages = [
            msg
            for n in range(8)
            for msg in (
                Message("assistant", "```shell\nsleep 60; gh run list --limit 1\n```"),
                Message(
                    "system",
                    "in_progress\t\tCI\tmaster\tpush\t123\t"
                    f"{elapsed.format(n=n)}\t2026-12-09T19:20:10Z",
                    metadata={"tool_call": 0},
                ),
            )
        ]
        assert (
            list(stuck_detect_hook(manager, interactive=False, prompt_queue=None)) == []
        )

    @pytest.mark.parametrize(
        "filename",
        [
            "{n}s.txt",
            "{n}ms.txt",
            "{n}m0.532s.log",
            "build-2026-12-09T19:2{n}:10Z.log",
            "build-19:2{n}:10.log",
            "[2026-12-09T19:2{n}:10Z.log",
            "in {n}s.txt",
            "timing: {n}ms.txt",
            "real {n}s",
            "user {n}s",
            "sys {n}s",
        ],
    )
    def test_changing_timing_like_filenames_are_progress(self, monkeypatch, filename):
        """Timing normalization must not collapse distinct directory entries."""
        monkeypatch.setenv("GPTME_STUCK_REPEAT_THRESHOLD", "3")
        monkeypatch.setenv("GPTME_STUCK_DETECT", "1")
        msgs: list[Message] = []
        for n in range(3):
            msgs.append(Message("assistant", "```shell\nls\n```"))
            msgs.append(
                Message("system", filename.format(n=n), metadata={"tool_call": 0})
            )
        manager = _make_stuck_manager(repeat=0)
        manager.log.messages = msgs
        assert (
            list(stuck_detect_hook(manager, interactive=False, prompt_queue=None)) == []
        )

    def test_multi_call_native_turn_digests_every_result(self, monkeypatch, request):
        """A native turn with two calls: a change in either result is progress,
        and a hook notice in between is ignored."""
        monkeypatch.setenv("GPTME_STUCK_REPEAT_THRESHOLD", "3")
        monkeypatch.setenv("GPTME_STUCK_DETECT", "1")
        previous = get_tool_format()
        set_tool_format("tool")
        request.addfinalizer(lambda: set_tool_format(previous))

        def turns(second_results: list[str]) -> list[Message]:
            msgs: list[Message] = []
            for n, second in enumerate(second_results):
                msgs.append(
                    Message(
                        "assistant",
                        f'@shell(a{n}): {{"command": "ls"}}\n'
                        f'@shell(b{n}): {{"command": "gh pr checks 1"}}',
                    )
                )
                msgs.append(Message("system", "a.txt", call_id=f"a{n}"))
                msgs.append(Message("system", f"elapsed {n}m", hide=True))
                msgs.append(Message("system", second, call_id=f"b{n}"))
            return msgs

        manager = _make_stuck_manager(repeat=0)
        manager.log.messages = turns(
            ["1 of 3 passed", "2 of 3 passed", "3 of 3 passed"]
        )
        assert (
            list(stuck_detect_hook(manager, interactive=False, prompt_queue=None)) == []
        )
        manager.log.messages = turns(["3 of 3 passed"] * 3)
        results = list(stuck_detect_hook(manager, interactive=False, prompt_queue=None))
        assert len(results) == 1

    def test_disabled_via_env_var(self, monkeypatch):
        """GPTME_STUCK_DETECT=0 disables the hook entirely."""
        monkeypatch.setenv("GPTME_STUCK_DETECT", "0")
        manager = _make_stuck_manager(repeat=5)
        results = list(stuck_detect_hook(manager, interactive=False, prompt_queue=None))
        assert results == []


@pytest.fixture(autouse=True)
def todo_conversation(tmp_path):
    from gptme.logmanager import LogManager

    manager = LogManager(logdir=tmp_path / "conversation", lock=False)
    yield
    list(todo.clear_todo_state(manager))
