"""Tests for the TURN_BLOCKED observation event."""

from unittest.mock import patch

import pytest

from gptme.hooks import HookType, get_hooks, register_hook, unregister_hook
from gptme.hooks.cli_confirm import reset_auto_confirm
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
        seen: list[TurnBlockedData] = []
        register_hook(
            "record-async",
            HookType.TURN_BLOCKED,
            lambda data: seen.append(data),
            async_mode=True,
        )

        emit_turn_blocked("elicitation", "What is your name?")

        # Async hooks run in a background thread; give it a moment.
        import time

        for _ in range(50):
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
