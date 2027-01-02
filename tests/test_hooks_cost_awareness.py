"""Tests for gptme.hooks.cost_awareness module.

Tests the cache-cold warning, cost threshold warnings, pending warning injection,
session start/end hooks, and their interaction with the CostTracker.

See Issue #935 for design context, #2320 for cache-cold warning.
"""

import time
from collections.abc import Iterator
from unittest.mock import MagicMock

import pytest

from gptme.hooks import HookRegistry, HookType, get_registry, set_registry, trigger_hook
from gptme.hooks.cost_awareness import (
    _pending_warning_var,
    cost_warning_hook,
    inject_pending_warning,
    register,
    session_end_cost_summary,
    session_start_cost_tracking,
)
from gptme.message import Message
from gptme.util.cost_tracker import CostEntry, CostTracker


@pytest.fixture(autouse=True)
def _clean_cost_tracker():
    """Reset CostTracker state before and after each test."""
    CostTracker.reset()
    _pending_warning_var.set(None)
    yield
    CostTracker.reset()
    _pending_warning_var.set(None)


# === inject_pending_warning ===


class TestInjectPendingWarning:
    def test_no_pending_warning(self):
        """No pending warning → yields nothing."""
        results = list(inject_pending_warning(messages=[]))
        assert results == []
        assert _pending_warning_var.get() is None

    def test_pending_warning_injected(self):
        """Pending warning with user message → yields system message."""
        _pending_warning_var.set("<system_warning>test warning</system_warning>")
        results = list(inject_pending_warning(messages=[Message("user", "continue")]))
        assert len(results) == 1
        assert results[0].role == "system"  # type: ignore[union-attr]
        assert results[0].content == "<system_warning>test warning</system_warning>"  # type: ignore[union-attr]
        # Warning should be cleared after injection
        assert _pending_warning_var.get() is None

    def test_pending_warning_not_user_message(self):
        """Pending warning with assistant message → no injection."""
        _pending_warning_var.set("<system_warning>test warning</system_warning>")
        results = list(
            inject_pending_warning(
                messages=[Message("assistant", "Here is my response.")]
            )
        )
        assert results == []
        # Warning should NOT be cleared
        assert _pending_warning_var.get() is not None

    def test_pending_warning_empty_messages(self):
        """Pending warning with empty messages → no injection."""
        _pending_warning_var.set("<system_warning>test warning</system_warning>")
        results = list(inject_pending_warning(messages=[]))
        assert results == []
        assert _pending_warning_var.get() is not None

    def test_no_pending_multiple_messages(self):
        """No pending warning with multiple messages → yields nothing."""
        _pending_warning_var.set(None)
        results = list(
            inject_pending_warning(
                messages=[
                    Message("user", "first"),
                    Message("assistant", "response"),
                    Message("user", "follow-up"),
                ]
            )
        )
        assert results == []


# === cost_warning_hook ===


class TestCostWarningHook:
    def test_no_costs_no_warning(self):
        """No session costs → no warning."""
        manager = MagicMock()
        results = list(cost_warning_hook(manager))
        assert results == []

    def test_below_threshold_no_warning(self):
        """Cost below $0.10 → no warning."""
        CostTracker.start_session("test")
        CostTracker.record(
            CostEntry(
                timestamp=time.time(),
                model="openai/gpt-4o",
                input_tokens=10,
                output_tokens=5,
                cache_read_tokens=0,
                cache_creation_tokens=0,
                cost=0.005,
            )
        )
        manager = MagicMock()
        list(cost_warning_hook(manager))
        assert _pending_warning_var.get() is None

    def test_above_threshold_warning(self):
        """Cost above $0.10 → warning set."""
        CostTracker.start_session("test")
        CostTracker.record(
            CostEntry(
                timestamp=time.time(),
                model="anthropic/claude-sonnet-4-6",
                input_tokens=10000,
                output_tokens=5000,
                cache_read_tokens=0,
                cache_creation_tokens=0,
                cost=0.15,
            )
        )
        manager = MagicMock()
        list(cost_warning_hook(manager))
        warning = _pending_warning_var.get()
        assert warning is not None
        assert "$0.15" in warning

    def test_hook_yields_nothing(self):
        """Hook should be tracking-only - yields nothing."""
        CostTracker.start_session("test")
        CostTracker.record(
            CostEntry(
                timestamp=time.time(),
                model="anthropic/claude-sonnet-4-6",
                input_tokens=10000,
                output_tokens=5000,
                cache_read_tokens=0,
                cache_creation_tokens=0,
                cost=0.15,
            )
        )
        manager = MagicMock()
        results = list(cost_warning_hook(manager))
        assert results == []

    def test_multiple_thresholds_crossed_one_warning(self):
        """Multiple thresholds crossed in one entry → one warning per entry."""
        CostTracker.start_session("test")
        CostTracker.record(
            CostEntry(
                timestamp=time.time(),
                model="anthropic/claude-sonnet-4-6",
                input_tokens=1000000,
                output_tokens=500000,
                cache_read_tokens=0,
                cache_creation_tokens=0,
                cost=55.0,
            )
        )
        manager = MagicMock()
        list(cost_warning_hook(manager))
        warning = _pending_warning_var.get()
        assert warning is not None
        assert "$55.00" in warning

    def test_incremental_thresholds(self):
        """Two entries crossing separate thresholds → both warnings (one per entry)."""
        CostTracker.start_session("test")
        # First entry crosses $0.10
        CostTracker.record(
            CostEntry(
                timestamp=time.time(),
                model="anthropic/claude-sonnet-4-6",
                input_tokens=10000,
                output_tokens=5000,
                cache_read_tokens=0,
                cache_creation_tokens=0,
                cost=0.15,
            )
        )
        manager = MagicMock()
        list(cost_warning_hook(manager))
        assert "$0.15" in (_pending_warning_var.get() or "")

        # Clear and add another entry crossing $0.50
        _pending_warning_var.set(None)
        CostTracker.record(
            CostEntry(
                timestamp=time.time(),
                model="anthropic/claude-sonnet-4-6",
                input_tokens=50000,
                output_tokens=10000,
                cache_read_tokens=0,
                cache_creation_tokens=0,
                cost=0.40,
            )
        )
        list(cost_warning_hook(manager))
        warning = _pending_warning_var.get()
        assert warning is not None
        assert "$0.55" in warning

    def test_cache_hit_rate_in_warning(self):
        """Warning includes cache hit percentage."""
        CostTracker.start_session("test")
        CostTracker.record(
            CostEntry(
                timestamp=time.time(),
                model="anthropic/claude-sonnet-4-6",
                input_tokens=1000,
                output_tokens=500,
                cache_read_tokens=9000,
                cache_creation_tokens=1000,
                cost=0.15,
            )
        )
        manager = MagicMock()
        list(cost_warning_hook(manager))
        warning = _pending_warning_var.get()
        assert warning is not None
        assert "cache hit" in warning.lower() or "cache" in warning.lower()


# === session_start_cost_tracking ===


class TestSessionStartCostTracking:
    def test_starts_session_tracking(self):
        """Calling session_start should initialize CostTracker."""
        results = list(
            session_start_cost_tracking(
                logdir=MagicMock(__str__=lambda _: "test-session"),
                workspace=None,
                initial_msgs=[],
            )
        )
        assert results == []
        costs = CostTracker.get_session_costs()
        assert costs is not None
        assert costs.session_id == "test-session"

    def test_is_idempotent(self):
        """Calling session_start twice should not error."""
        list(
            session_start_cost_tracking(
                logdir=MagicMock(__str__=lambda _: "session-1"),
                workspace=None,
                initial_msgs=[],
            )
        )
        list(
            session_start_cost_tracking(
                logdir=MagicMock(__str__=lambda _: "session-2"),
                workspace=None,
                initial_msgs=[],
            )
        )
        costs = CostTracker.get_session_costs()
        assert costs is not None
        assert costs.session_id == "session-2"

    def test_same_session_keeps_tracking_id(self):
        logdir = MagicMock(__str__=lambda _: "session-keep")
        list(session_start_cost_tracking(logdir, None, []))
        first = CostTracker.get_session_costs()
        assert first is not None
        list(session_start_cost_tracking(logdir, None, []))
        second = CostTracker.get_session_costs()
        assert second is first
        assert second.tracking_id == first.tracking_id


# === session_end_cost_summary ===


class TestSessionEndCostSummary:
    def test_no_costs_no_output(self):
        """No costs → no output."""
        manager = MagicMock()
        results = list(session_end_cost_summary(manager))
        assert results == []

    def test_zero_cost_no_output(self):
        """Zero total cost → no output."""
        CostTracker.start_session("test")
        CostTracker.record(
            CostEntry(
                timestamp=time.time(),
                model="anthropic/claude-sonnet-4-6",
                input_tokens=0,
                output_tokens=0,
                cache_read_tokens=0,
                cache_creation_tokens=0,
                cost=0.0,
            )
        )
        manager = MagicMock()
        results = list(session_end_cost_summary(manager))
        assert results == []

    def test_with_costs_prints_summary(self):
        """Non-zero cost → yields nothing (prints via console)."""
        CostTracker.start_session("test")
        CostTracker.record(
            CostEntry(
                timestamp=time.time(),
                model="anthropic/claude-sonnet-4-6",
                input_tokens=1000,
                output_tokens=500,
                cache_read_tokens=5000,
                cache_creation_tokens=2000,
                cost=0.25,
            )
        )
        manager = MagicMock()
        # console.log is called; nothing yielded
        results = list(session_end_cost_summary(manager))
        assert results == []


# === Integration tests ===


@pytest.fixture
def registered_cost_hooks() -> Iterator[None]:
    previous = get_registry()
    set_registry(HookRegistry())
    try:
        register()
        yield
    finally:
        set_registry(previous)


class TestCostAwarenessIntegration:
    @pytest.mark.parametrize(
        ("next_model", "cache_count"),
        [("claude-sonnet-4-6", 1), ("openai/gpt-5", 0)],
    )
    @pytest.mark.parametrize(
        "pending", [None, "<system_warning>Budget warning</system_warning>"]
    )
    def test_registered_generation_warnings(
        self,
        registered_cost_hooks: None,
        next_model: str,
        cache_count: int,
        pending: str | None,
    ) -> None:
        CostTracker.start_session("test")
        CostTracker.record(
            CostEntry(
                timestamp=time.time() - 600,
                model="anthropic/claude-sonnet-4-6",
                input_tokens=100,
                output_tokens=50,
                cache_read_tokens=0,
                cache_creation_tokens=500,
                cost=0.01,
            )
        )
        _pending_warning_var.set(pending)
        warnings = [
            m.content
            for m in trigger_hook(
                HookType.GENERATION_PRE,
                messages=[Message("user", "continue")],
                model=next_model,
            )
        ]
        assert (
            sum("cache likely cold" in warning for warning in warnings) == cache_count
        )
        if pending is not None:
            assert warnings.count(pending) == 1
        assert len(warnings) == cache_count + int(pending is not None)
        assert _pending_warning_var.get() is None

    def test_full_session_lifecycle(self):
        """Simulate a full session: start, cache turns, cold warning, inject, end."""
        manager = MagicMock()

        # Start session
        list(
            session_start_cost_tracking(
                logdir=MagicMock(__str__=lambda _: "integration-test"),
                workspace=None,
                initial_msgs=[],
            )
        )

        # Initial turns (recent)
        CostTracker.record(
            CostEntry(
                timestamp=time.time() - 120,
                model="anthropic/claude-sonnet-4-6",
                input_tokens=500,
                output_tokens=200,
                cache_read_tokens=1000,
                cache_creation_tokens=2000,
                cost=0.05,
            )
        )
        list(cost_warning_hook(manager))

        # No warning yet (under threshold, recent)
        assert _pending_warning_var.get() is None

        # Record a large cost (crosses $0.10 threshold)
        CostTracker.record(
            CostEntry(
                timestamp=time.time() - 60,
                model="anthropic/claude-sonnet-4-6",
                input_tokens=5000,
                output_tokens=2000,
                cache_read_tokens=10000,
                cache_creation_tokens=5000,
                cost=0.20,
            )
        )
        list(cost_warning_hook(manager))
        cost_warning = _pending_warning_var.get()
        assert cost_warning is not None
        assert "$0.25" in cost_warning

        # Clear cost warning and simulate cold cache (time passes)
        _pending_warning_var.set(None)
        # Manually push a stale entry since we can't mock time.time() easily
        CostTracker.reset()
        CostTracker.start_session("integration-test")
        CostTracker.record(
            CostEntry(
                timestamp=time.time() - 400,
                model="anthropic/claude-sonnet-4-6",
                input_tokens=500,
                output_tokens=200,
                cache_read_tokens=1000,
                cache_creation_tokens=2000,
                cost=0.05,
            )
        )

        results = list(
            inject_pending_warning(
                messages=[Message("user", "continue work")],
                model="anthropic/claude-sonnet-4-6",
            )
        )
        assert len(results) == 1
        assert isinstance(results[0], Message)
        assert "cache likely cold" in results[0].content

        # End session
        list(session_end_cost_summary(manager))


# === register function ===


def test_register_called():
    """Verify the register() function can be called without error."""
    register()  # Registry silently replaces existing hooks with same name
