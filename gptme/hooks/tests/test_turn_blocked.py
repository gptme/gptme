"""Tests for the TURN_BLOCKED observation event."""

import threading
import time
from unittest.mock import patch

import pytest

from gptme.hooks import HookType, get_hooks, register_hook, unregister_hook
from gptme.hooks.cli_confirm import reset_auto_confirm
from gptme.hooks.elicitation import ElicitationRequest, FormField, cli_elicit
from gptme.hooks.types import TurnBlockedData, emit_turn_blocked
from gptme.tools.base import ToolUse


@pytest.fixture(autouse=True)
def cleanup():
    """Reset auto-confirm and unregister TURN_BLOCKED hooks after each test."""
    reset_auto_confirm()
    yield
    for hook in get_hooks(HookType.TURN_BLOCKED):
        unregister_hook(hook.name, HookType.TURN_BLOCKED)


def _wait_for(seen: list, timeout: float = 5.0) -> None:
    """Wait for the emission thread to deliver its observation."""
    deadline = time.monotonic() + timeout
    while not seen and time.monotonic() < deadline:
        time.sleep(0.01)


class TestEmitTurnBlocked:
    def test_fires_registered_hook_with_data(self):
        seen: list[TurnBlockedData] = []
        register_hook("record", HookType.TURN_BLOCKED, lambda data: seen.append(data))

        emit_turn_blocked("confirmation", "Approve shell execution", tool="shell")

        _wait_for(seen)
        assert len(seen) == 1
        assert seen[0].kind == "confirmation"
        assert seen[0].summary == "Approve shell execution"
        assert seen[0].tool == "shell"

    def test_sync_hook_does_not_block(self):
        """Emission is threaded even for a sync (async_mode=False) hook."""
        release = threading.Event()
        seen: list[TurnBlockedData] = []

        def slow(data: TurnBlockedData) -> None:
            release.wait(timeout=5)
            seen.append(data)

        register_hook("slow-sync", HookType.TURN_BLOCKED, slow)

        try:
            start = time.monotonic()
            emit_turn_blocked("confirmation", "Approve shell execution", tool="shell")
            elapsed = time.monotonic() - start
            assert elapsed < 1.0, f"emission blocked for {elapsed:.2f}s"
        finally:
            release.set()
        _wait_for(seen)
        assert seen and seen[0].tool == "shell"

    def test_async_hook_does_not_block(self):
        started = threading.Event()
        release = threading.Event()
        seen: list[TurnBlockedData] = []

        def slow(data: TurnBlockedData) -> None:
            started.set()
            # Hold the callback until the test releases it: a synchronous
            # emission would block here and fail the timing assertion below.
            release.wait(timeout=5)
            seen.append(data)

        register_hook("slow-async", HookType.TURN_BLOCKED, slow, async_mode=True)

        try:
            start = time.monotonic()
            emit_turn_blocked("elicitation", "What is your name?")
            elapsed = time.monotonic() - start

            assert elapsed < 1.0, f"emission blocked for {elapsed:.2f}s"
            assert started.wait(timeout=5), "async hook never started"
            assert not seen, "emit_turn_blocked ran the hook synchronously"
        finally:
            release.set()

        # The background thread appends after the release; wait for it.
        for _ in range(500):
            if seen:
                break
            time.sleep(0.01)
        assert seen and seen[0].kind == "elicitation"

    def test_failing_hook_is_swallowed(self):
        def boom(data):
            raise RuntimeError("sink down")

        register_hook("boom", HookType.TURN_BLOCKED, boom)

        # Must not raise: a broken notification sink cannot block the prompt.
        emit_turn_blocked("confirmation", "Approve shell execution", tool="shell")

    def test_no_hooks_registered_does_not_start_thread(self):
        """With nothing listening, emission must not create a thread.

        Use a mock + ``assert_not_called`` rather than a raising replacement:
        ``emit_turn_blocked`` swallows thread-creation errors, so a raising
        fake would pass even if the no-hooks guard were removed.
        """
        with patch("gptme.hooks.types.threading.Thread") as mock_thread:
            emit_turn_blocked("confirmation", "Approve shell execution", tool="shell")

        mock_thread.assert_not_called()

    def test_thread_start_failure_is_swallowed(self):
        """A failed thread start must not surface as a failed confirmation."""

        def boom(data):
            pass

        register_hook("record", HookType.TURN_BLOCKED, boom)

        class ExplodingThread(threading.Thread):
            def start(self) -> None:
                raise RuntimeError("can't start new thread")

        with patch("gptme.hooks.types.threading.Thread", ExplodingThread):
            # Must not raise: observation-only emission cannot skip the tool.
            emit_turn_blocked("confirmation", "Approve shell execution", tool="shell")


class TestCliConfirmEmitsBeforePrompt:
    @patch("gptme.util.terminal.termios", None)
    @patch("gptme.hooks.cli_confirm.print_preview")
    @patch("gptme.hooks.cli_confirm.print_bell")
    def test_blocked_emits_and_prompt_is_not_delayed(self, mock_bell, mock_preview):
        """The observation is emitted at the input boundary without delaying it."""
        release = threading.Event()
        seen: list[TurnBlockedData] = []

        def slow_blocked(data):
            release.wait(timeout=5)
            seen.append(data)

        register_hook("record", HookType.TURN_BLOCKED, slow_blocked)
        tool = ToolUse(tool="shell", args=None, content="rm -rf /tmp/test")

        with patch("gptme.hooks.cli_confirm.prompt_alert", return_value="y"):
            from gptme.hooks.cli_confirm import cli_confirm_hook

            start = time.monotonic()
            result = cli_confirm_hook(tool)
            elapsed = time.monotonic() - start

        release.set()
        _wait_for(seen)
        assert result.action.value == "confirm"
        assert elapsed < 1.0, f"slow sink delayed the prompt for {elapsed:.2f}s"
        assert seen and seen[0].tool == "shell"

    @patch("gptme.util.terminal.termios", None)
    @patch("gptme.hooks.cli_confirm.print_preview")
    @patch("gptme.hooks.cli_confirm.print_bell")
    def test_hook_return_value_cannot_change_confirm_result(
        self, mock_bell, mock_preview
    ):
        """TURN_BLOCKED is observational: a returned result is discarded."""
        from gptme.hooks.confirm import ConfirmationResult

        register_hook(
            "deny-attempt",
            HookType.TURN_BLOCKED,
            lambda data: ConfirmationResult.skip("hook says no"),  # type: ignore[call-overload]
        )
        tool = ToolUse(tool="shell", args=None, content="rm -rf /tmp/test")

        with patch("gptme.hooks.cli_confirm.prompt_alert", return_value="y"):
            from gptme.hooks.cli_confirm import cli_confirm_hook

            result = cli_confirm_hook(tool)

        assert result.action.value == "confirm"


class TestCliElicitEmitsAtInputBoundary:
    """Notifications fire only when input is actually requested."""

    def _record(self) -> list[TurnBlockedData]:
        seen: list[TurnBlockedData] = []
        register_hook("record", HookType.TURN_BLOCKED, lambda data: seen.append(data))
        return seen

    def test_choice_with_invalid_default_does_not_emit(self):
        seen = self._record()
        response = cli_elicit(
            ElicitationRequest(
                type="choice", prompt="Pick", options=["a", "b"], default="z"
            )
        )
        assert response.cancelled
        assert seen == []

    def test_confirmation_with_unsupported_default_does_not_emit(self):
        seen = self._record()
        response = cli_elicit(
            ElicitationRequest(type="confirmation", prompt="Sure?", default="maybe")
        )
        assert response.cancelled
        assert seen == []

    def test_form_emits_once_per_field(self):
        seen = self._record()
        with patch("builtins.input", return_value="Bob"):
            response = cli_elicit(
                ElicitationRequest(
                    type="form",
                    prompt="Who are you?",
                    fields=[FormField(name="name", prompt="Name")],
                )
            )
        _wait_for(seen)
        assert not response.cancelled
        assert len(seen) == 1, [d.summary for d in seen]

    def test_text_emits_at_input_boundary(self):
        seen = self._record()
        with patch("builtins.input", return_value="Bob"):
            response = cli_elicit(ElicitationRequest(type="text", prompt="Name"))
        _wait_for(seen)
        assert response.value == "Bob"
        assert [d.summary for d in seen] == ["Name"]
