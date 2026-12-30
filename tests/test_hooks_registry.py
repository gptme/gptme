"""Unit tests for the hook registry and execution infrastructure.

Tests registration, unregistration, triggering, priority ordering,
enable/disable, async hooks, StopPropagation, error handling,
context-local isolation, and module-level API functions in
gptme/hooks/registry.py.
"""

import logging
import threading
import unittest.mock
from typing import Any

import pytest

from gptme.hooks.registry import (
    HookRegistry,
    clear_hooks,
    disable_hook,
    enable_hook,
    get_hooks,
    get_registry,
    register_hook,
    set_registry,
    trigger_hook,
    unregister_hook,
)
from gptme.hooks.types import Hook, HookType, StopPropagation
from gptme.message import Message

# ── Helpers ──────────────────────────────────────────────────────────


def _make_hook_func(
    messages: list[Message] | None = None,
) -> Any:
    """Create a simple hook function that yields given messages."""

    def hook_func(*args: Any, **kwargs: Any) -> Any:
        if messages:
            yield from messages

    return hook_func


def _make_noop_hook() -> Any:
    """Hook that returns None (no messages)."""

    def hook_func(*args: Any, **kwargs: Any) -> None:
        return None

    return hook_func


def _make_stop_hook(msg_before: Message | None = None) -> Any:
    """Hook that yields StopPropagation, optionally preceded by a message."""

    def hook_func(*args: Any, **kwargs: Any) -> Any:
        if msg_before:
            yield msg_before
        yield StopPropagation()

    return hook_func


def _make_error_hook(error: Exception) -> Any:
    """Hook that raises an exception."""

    def hook_func(*args: Any, **kwargs: Any) -> Any:
        raise error

    return hook_func


def _make_tracking_hook(tracker: list, label: str) -> Any:
    """Hook that appends to a tracker list when called, for ordering verification."""

    def hook_func(*args: Any, **kwargs: Any) -> None:
        tracker.append(label)

    return hook_func


def _make_message_returning_hook(msg: Message) -> Any:
    """Hook that returns a single Message (not a generator)."""

    def hook_func(*args: Any, **kwargs: Any) -> Message:
        return msg

    return hook_func


# ── HookRegistry: Registration ──────────────────────────────────────


class TestRegistration:
    """Tests for hook registration."""

    def test_register_single_hook(self):
        registry = HookRegistry()
        func = _make_noop_hook()
        registry.register("test-hook", HookType.SESSION_START, func)

        hooks = registry.get_hooks(HookType.SESSION_START)
        assert len(hooks) == 1
        assert hooks[0].name == "test-hook"
        assert hooks[0].hook_type == HookType.SESSION_START
        assert hooks[0].func is func
        assert hooks[0].priority == 0
        assert hooks[0].enabled is True
        assert hooks[0].async_mode is False

    def test_register_with_priority(self):
        registry = HookRegistry()
        registry.register("low", HookType.SESSION_START, _make_noop_hook(), priority=1)
        registry.register(
            "high", HookType.SESSION_START, _make_noop_hook(), priority=10
        )

        hooks = registry.get_hooks(HookType.SESSION_START)
        assert len(hooks) == 2
        # Higher priority should come first (sorted descending)
        assert hooks[0].name == "high"
        assert hooks[1].name == "low"

    def test_register_disabled_hook(self):
        registry = HookRegistry()
        registry.register(
            "disabled-hook", HookType.SESSION_START, _make_noop_hook(), enabled=False
        )

        hooks = registry.get_hooks(HookType.SESSION_START)
        assert len(hooks) == 1
        assert hooks[0].enabled is False

    def test_register_async_hook(self):
        registry = HookRegistry()
        registry.register(
            "async-hook",
            HookType.SESSION_START,
            _make_noop_hook(),
            async_mode=True,
        )

        hooks = registry.get_hooks(HookType.SESSION_START)
        assert len(hooks) == 1
        assert hooks[0].async_mode is True

    def test_register_replaces_existing_same_name(self):
        registry = HookRegistry()
        func1 = _make_noop_hook()
        func2 = _make_noop_hook()

        registry.register("my-hook", HookType.SESSION_START, func1)
        registry.register("my-hook", HookType.SESSION_START, func2)

        hooks = registry.get_hooks(HookType.SESSION_START)
        assert len(hooks) == 1
        assert hooks[0].func is func2  # replaced with the new one

    def test_register_multiple_types(self):
        registry = HookRegistry()
        registry.register("hook-a", HookType.SESSION_START, _make_noop_hook())
        registry.register("hook-b", HookType.SESSION_END, _make_noop_hook())

        assert len(registry.get_hooks(HookType.SESSION_START)) == 1
        assert len(registry.get_hooks(HookType.SESSION_END)) == 1

    def test_register_multiple_same_type(self):
        registry = HookRegistry()
        registry.register("hook-a", HookType.SESSION_START, _make_noop_hook())
        registry.register("hook-b", HookType.SESSION_START, _make_noop_hook())
        registry.register("hook-c", HookType.SESSION_START, _make_noop_hook())

        assert len(registry.get_hooks(HookType.SESSION_START)) == 3


# ── HookRegistry: Unregistration ────────────────────────────────────


class TestUnregistration:
    """Tests for hook unregistration."""

    def test_unregister_by_name_and_type(self):
        registry = HookRegistry()
        registry.register("hook-a", HookType.SESSION_START, _make_noop_hook())
        registry.register("hook-b", HookType.SESSION_START, _make_noop_hook())

        registry.unregister("hook-a", HookType.SESSION_START)
        hooks = registry.get_hooks(HookType.SESSION_START)
        assert len(hooks) == 1
        assert hooks[0].name == "hook-b"

    def test_unregister_by_name_all_types(self):
        registry = HookRegistry()
        registry.register("shared-name", HookType.SESSION_START, _make_noop_hook())
        registry.register("shared-name", HookType.SESSION_END, _make_noop_hook())

        registry.unregister("shared-name")  # no type filter
        assert len(registry.get_hooks(HookType.SESSION_START)) == 0
        assert len(registry.get_hooks(HookType.SESSION_END)) == 0

    def test_unregister_nonexistent_name(self):
        registry = HookRegistry()
        registry.register("exists", HookType.SESSION_START, _make_noop_hook())
        # Should not raise
        registry.unregister("does-not-exist", HookType.SESSION_START)
        assert len(registry.get_hooks(HookType.SESSION_START)) == 1

    def test_unregister_wrong_type(self):
        registry = HookRegistry()
        registry.register("my-hook", HookType.SESSION_START, _make_noop_hook())

        registry.unregister("my-hook", HookType.SESSION_END)
        # Hook should still exist in SESSION_START
        assert len(registry.get_hooks(HookType.SESSION_START)) == 1


# ── HookRegistry: get_hooks ─────────────────────────────────────────


class TestGetHooks:
    """Tests for getting hooks from the registry."""

    def test_get_hooks_empty_registry(self):
        registry = HookRegistry()
        assert registry.get_hooks() == []
        assert registry.get_hooks(HookType.SESSION_START) == []

    def test_get_hooks_filtered_by_type(self):
        registry = HookRegistry()
        registry.register("a", HookType.SESSION_START, _make_noop_hook())
        registry.register("b", HookType.SESSION_END, _make_noop_hook())

        start_hooks = registry.get_hooks(HookType.SESSION_START)
        assert len(start_hooks) == 1
        assert start_hooks[0].name == "a"

    def test_get_hooks_all(self):
        registry = HookRegistry()
        registry.register("a", HookType.SESSION_START, _make_noop_hook())
        registry.register("b", HookType.SESSION_END, _make_noop_hook())
        registry.register("c", HookType.STEP_PRE, _make_noop_hook())

        all_hooks = registry.get_hooks()
        assert len(all_hooks) == 3


# ── HookRegistry: Enable/Disable ────────────────────────────────────


class TestEnableDisable:
    """Tests for enabling and disabling hooks."""

    def test_disable_hook(self):
        registry = HookRegistry()
        registry.register("my-hook", HookType.SESSION_START, _make_noop_hook())

        registry.disable_hook("my-hook")
        hooks = registry.get_hooks(HookType.SESSION_START)
        assert hooks[0].enabled is False

    def test_enable_hook(self):
        registry = HookRegistry()
        registry.register(
            "my-hook", HookType.SESSION_START, _make_noop_hook(), enabled=False
        )

        registry.enable_hook("my-hook")
        hooks = registry.get_hooks(HookType.SESSION_START)
        assert hooks[0].enabled is True

    def test_disable_with_type_filter(self):
        registry = HookRegistry()
        registry.register("hook", HookType.SESSION_START, _make_noop_hook())
        registry.register("hook", HookType.SESSION_END, _make_noop_hook())

        # Disable only for SESSION_START
        registry.disable_hook("hook", HookType.SESSION_START)

        start_hooks = registry.get_hooks(HookType.SESSION_START)
        end_hooks = registry.get_hooks(HookType.SESSION_END)
        assert start_hooks[0].enabled is False
        assert end_hooks[0].enabled is True

    def test_disable_nonexistent_hook(self):
        registry = HookRegistry()
        # Should not raise
        registry.disable_hook("nonexistent")

    def test_enable_nonexistent_hook(self):
        registry = HookRegistry()
        # Should not raise
        registry.enable_hook("nonexistent")


# ── HookRegistry: Trigger (sync) ────────────────────────────────────


class TestTriggerSync:
    """Tests for triggering sync hooks."""

    def test_trigger_no_hooks(self):
        registry = HookRegistry()
        messages = list(registry.trigger(HookType.SESSION_START))
        assert messages == []

    def test_trigger_yields_messages(self):
        registry = HookRegistry()
        msg = Message("system", "hello from hook")
        registry.register("msg-hook", HookType.STEP_PRE, _make_hook_func([msg]))

        messages = list(registry.trigger(HookType.STEP_PRE))
        assert len(messages) == 1
        assert messages[0].content == "hello from hook"

    def test_trigger_multiple_messages(self):
        registry = HookRegistry()
        msg1 = Message("system", "first")
        msg2 = Message("system", "second")
        registry.register("multi-msg", HookType.STEP_PRE, _make_hook_func([msg1, msg2]))

        messages = list(registry.trigger(HookType.STEP_PRE))
        assert len(messages) == 2
        assert messages[0].content == "first"
        assert messages[1].content == "second"

    def test_trigger_noop_hook(self):
        registry = HookRegistry()
        registry.register("noop", HookType.STEP_PRE, _make_noop_hook())

        messages = list(registry.trigger(HookType.STEP_PRE))
        assert messages == []

    def test_trigger_skips_disabled_hooks(self):
        registry = HookRegistry()
        msg = Message("system", "should not appear")
        registry.register(
            "disabled", HookType.STEP_PRE, _make_hook_func([msg]), enabled=False
        )

        messages = list(registry.trigger(HookType.STEP_PRE))
        assert messages == []

    def test_trigger_respects_priority_order(self):
        registry = HookRegistry()
        tracker: list[str] = []

        registry.register(
            "low", HookType.STEP_PRE, _make_tracking_hook(tracker, "low"), priority=1
        )
        registry.register(
            "high", HookType.STEP_PRE, _make_tracking_hook(tracker, "high"), priority=10
        )
        registry.register(
            "med", HookType.STEP_PRE, _make_tracking_hook(tracker, "med"), priority=5
        )

        list(registry.trigger(HookType.STEP_PRE))
        assert tracker == ["high", "med", "low"]

    def test_trigger_message_return_not_generator(self):
        """Hook that returns a Message directly (not via yield)."""
        registry = HookRegistry()
        msg = Message("system", "returned directly")
        registry.register(
            "direct-return",
            HookType.STEP_PRE,
            _make_message_returning_hook(msg),
        )

        messages = list(registry.trigger(HookType.STEP_PRE))
        assert len(messages) == 1
        assert messages[0].content == "returned directly"

    def test_trigger_passes_args_to_hooks(self):
        """Verify that trigger passes positional and keyword arguments."""
        registry = HookRegistry()
        received_args: dict[str, Any] = {}

        def capturing_hook(*args: Any, **kwargs: Any) -> None:
            received_args["args"] = args
            received_args["kwargs"] = kwargs

        registry.register("capture", HookType.STEP_PRE, capturing_hook)
        list(registry.trigger(HookType.STEP_PRE, "arg1", "arg2", key="val"))

        assert received_args["args"] == ("arg1", "arg2")
        assert received_args["kwargs"] == {"key": "val"}

    def test_trigger_wrong_type_returns_nothing(self):
        registry = HookRegistry()
        registry.register("hook", HookType.SESSION_START, _make_noop_hook())

        # Trigger a different type
        messages = list(registry.trigger(HookType.SESSION_END))
        assert messages == []

    def test_trigger_multiple_hooks_aggregate_messages(self):
        registry = HookRegistry()

def test_async_hook_does_not_swallow_typeerror(caplog):
    """TypeError raised inside an async generator hook body must be logged, not swallowed (#7739)."""
    import logging
    import time

    reg = HookRegistry()

    def buggy_async_hook(**kwargs):
        if False:
            yield None
        _ = None + 1  # type: ignore[operator]

    reg.register(
        name="buggy-async",
        hook_type=HookType.SESSION_START,
        func=buggy_async_hook,
        async_mode=True,
    )
    with caplog.at_level(logging.ERROR, logger="gptme.hooks.registry"):
        list(reg.trigger(HookType.SESSION_START))
        time.sleep(0.25)

    assert any(
        "buggy-async" in r.message and "Error in async hook" in r.message
        for r in caplog.records
    ), f"Expected error log for buggy-async, got: {[r.message for r in caplog.records]}"
