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


class TestEmitTurnBlocked:
    def test_fires_registered_hook_with_data(self):
        seen: list[TurnBlockedData] = []
        register_hook("record", HookType.TURN_BLOCKED, lambda data: seen.append(data))

        emit_turn_blocked("confirmation", "Approve shell execution", tool="shell")

        assert len(seen) == 1
        assert seen[0].kind == "confirmation"
        assert seen[0].summary == "Approve shell execution"
        assert seen[0].tool == "shell"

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


class TestCliConfirmEmitsBeforePrompt:
    @patch("gptme.util.terminal.termios", None)
    @patch("gptme.hooks.cli_confirm.print_preview")
    @patch("gptme.hooks.cli_confirm.print_bell")
    def test_blocked_fires_before_prompt_alert(self, mock_bell, mock_preview):
        order: list[str] = []

        def record_blocked(data):
            order.append(f"blocked:{data.tool}")

        def record_prompt(_prompt):
            order.append("prompt")
            return "y"

        register_hook("record", HookType.TURN_BLOCKED, record_blocked)
        tool = ToolUse(tool="shell", args=None, content="rm -rf /tmp/test")

        with patch("gptme.hooks.cli_confirm.prompt_alert", side_effect=record_prompt):
            from gptme.hooks.cli_confirm import cli_confirm_hook

            result = cli_confirm_hook(tool)

        assert result.action.value == "confirm"
        assert order == ["blocked:shell", "prompt"], order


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
        assert not response.cancelled
        assert len(seen) == 1, [d.summary for d in seen]

    def test_text_emits_before_input(self):
        seen = self._record()
        with patch("builtins.input", return_value="Bob"):
            response = cli_elicit(ElicitationRequest(type="text", prompt="Name"))
        assert response.value == "Bob"
        assert [d.summary for d in seen] == ["Name"]
