"""Unit tests for subagent concurrency limiter."""

import os
import threading
import time

import pytest

from gptme.tools.subagent.concurrency import (
    _max_concurrent,
    _reset_slot_sem,
    get_slot_sem,
)


@pytest.fixture(autouse=True)
def reset_semaphore():
    """Reset the global semaphore before and after each test."""
    _reset_slot_sem()
    yield
    _reset_slot_sem()


class TestMaxConcurrent:
    def test_env_var_takes_priority(self, monkeypatch):
        monkeypatch.setenv("GPTME_SUBAGENT_MAX_CONCURRENT", "3")
        assert _max_concurrent() == 3

    def test_env_var_overrides_config(self, monkeypatch):
        monkeypatch.setenv("GPTME_SUBAGENT_MAX_CONCURRENT", "2")
        # Even if config would return something else, env wins
        assert _max_concurrent() == 2

    def test_default_is_reasonable(self, monkeypatch):
        monkeypatch.delenv("GPTME_SUBAGENT_MAX_CONCURRENT", raising=False)
        val = _max_concurrent()
        assert 1 <= val <= 16, f"default {val} not in reasonable range [1, 16]"

    def test_env_var_is_integer(self, monkeypatch):
        monkeypatch.setenv("GPTME_SUBAGENT_MAX_CONCURRENT", "7")
        assert _max_concurrent() == 7

    def test_env_var_invalid_string_falls_back_to_default(self, monkeypatch):
        monkeypatch.setenv("GPTME_SUBAGENT_MAX_CONCURRENT", "not-a-number")
        val = _max_concurrent()
        assert 1 <= val <= 16, f"fallback {val} not in reasonable range"

    def test_env_var_zero_falls_back_to_default(self, monkeypatch):
        monkeypatch.setenv("GPTME_SUBAGENT_MAX_CONCURRENT", "0")
        val = _max_concurrent()
        assert val >= 1, "zero env var must not produce a deadlocking semaphore"

    def test_env_var_negative_falls_back_to_default(self, monkeypatch):
        monkeypatch.setenv("GPTME_SUBAGENT_MAX_CONCURRENT", "-1")
        val = _max_concurrent()
        assert val >= 1, "negative env var must not produce a deadlocking semaphore"

    def test_config_zero_falls_back_to_default(self, monkeypatch):
        """Config max_concurrent=0 must warn and fall back to default, not deadlock."""
        monkeypatch.delenv("GPTME_SUBAGENT_MAX_CONCURRENT", raising=False)
        from unittest.mock import MagicMock, patch

        mock_project = MagicMock()
        mock_project.subagent.max_concurrent = 0
        mock_config = MagicMock()
        mock_config.project = mock_project
        with patch("gptme.config.get_config", return_value=mock_config):
            val = _max_concurrent()
        assert val >= 1, (
            "config max_concurrent=0 must not produce a deadlocking semaphore"
        )

    def test_config_negative_falls_back_to_default(self, monkeypatch):
        """Config max_concurrent=-1 must warn and fall back to default."""
        monkeypatch.delenv("GPTME_SUBAGENT_MAX_CONCURRENT", raising=False)
        from unittest.mock import MagicMock, patch

        mock_project = MagicMock()
        mock_project.subagent.max_concurrent = -1
        mock_config = MagicMock()
        mock_config.project = mock_project
        with patch("gptme.config.get_config", return_value=mock_config):
            val = _max_concurrent()
        assert val >= 1, (
            "config max_concurrent=-1 must not raise into background threads"
        )

    @pytest.fixture(autouse=True)
    def _plenty_of_memory(self, monkeypatch):
        """The delegate cap is clamped to host memory; keep CI's size out of it."""
        from gptme.util import delegate

        monkeypatch.setattr(delegate, "available_memory", lambda: 64 * 1024**3)

    def test_project_cap_bounds_delegate(self, monkeypatch):
        """A pinned project cap is a ceiling on ``--delegate``, never raised by it."""
        monkeypatch.delenv("GPTME_SUBAGENT_MAX_CONCURRENT", raising=False)
        monkeypatch.setenv("GPTME_DELEGATE", "3")
        from unittest.mock import MagicMock, patch

        mock_project = MagicMock()
        mock_project.subagent.max_concurrent = 1
        mock_config = MagicMock()
        mock_config.project = mock_project
        with patch("gptme.config.get_config", return_value=mock_config):
            assert _max_concurrent() == 1
        mock_project.subagent.max_concurrent = 4
        monkeypatch.setenv("GPTME_DELEGATE", "2")
        with patch("gptme.config.get_config", return_value=mock_config):
            assert _max_concurrent() == 2  # lower --delegate is not raised to 4

    def test_delegate_applies_without_project_config(self, monkeypatch):
        monkeypatch.delenv("GPTME_SUBAGENT_MAX_CONCURRENT", raising=False)
        monkeypatch.setenv("GPTME_DELEGATE", "3")
        from unittest.mock import MagicMock, patch

        mock_config = MagicMock()
        mock_config.project = None
        with patch("gptme.config.get_config", return_value=mock_config):
            assert _max_concurrent() == 3

    def test_explicit_env_beats_delegate(self, monkeypatch):
        monkeypatch.setenv("GPTME_SUBAGENT_MAX_CONCURRENT", "2")
        monkeypatch.setenv("GPTME_DELEGATE", "5")
        assert _max_concurrent() == 2

    @pytest.mark.parametrize("bad", [1.5, 2.9, 2.0, True, "3", "false", [2]])
    def test_config_wrong_type_warns_and_falls_back(self, monkeypatch, caplog, bad):
        """A non-integer config value must not reach the semaphore.

        A float made BoundedSemaphore effectively unlimited (1.5 -> 0.5 -> -0.5,
        never 0), and a string fell back silently with no warning.
        """
        monkeypatch.delenv("GPTME_SUBAGENT_MAX_CONCURRENT", raising=False)
        from unittest.mock import MagicMock, patch

        mock_project = MagicMock()
        mock_project.subagent.max_concurrent = bad
        mock_config = MagicMock()
        mock_config.project = mock_project
        with (
            patch("gptme.config.get_config", return_value=mock_config),
            caplog.at_level("WARNING", logger="gptme.tools.subagent.concurrency"),
        ):
            val = _max_concurrent()
        assert type(val) is int and val >= 1
        assert val == min(8, os.cpu_count() or 2)
        assert "must be an integer >= 1" in caplog.text

    def test_config_float_semaphore_stays_bounded(self, monkeypatch):
        """End to end: max_concurrent=1.5 must yield a semaphore that blocks."""
        monkeypatch.delenv("GPTME_SUBAGENT_MAX_CONCURRENT", raising=False)
        from unittest.mock import MagicMock, patch

        mock_project = MagicMock()
        mock_project.subagent.max_concurrent = 1.5
        mock_config = MagicMock()
        mock_config.project = mock_project
        with patch("gptme.config.get_config", return_value=mock_config):
            sem = get_slot_sem()
        acquired = 0
        while acquired < 50 and sem.acquire(blocking=False):
            acquired += 1
        assert acquired < 50, "semaphore must enforce a finite cap"

    def test_config_valid_int_is_used(self, monkeypatch):
        monkeypatch.delenv("GPTME_SUBAGENT_MAX_CONCURRENT", raising=False)
        from unittest.mock import MagicMock, patch

        mock_project = MagicMock()
        mock_project.subagent.max_concurrent = 3
        mock_config = MagicMock()
        mock_config.project = mock_project
        with patch("gptme.config.get_config", return_value=mock_config):
            assert _max_concurrent() == 3


class TestGetSlotSem:
    def test_returns_bounded_semaphore(self):
        sem = get_slot_sem()
        assert isinstance(sem, type(threading.BoundedSemaphore()))

    def test_same_instance_on_repeated_calls(self):
        sem1 = get_slot_sem()
        sem2 = get_slot_sem()
        assert sem1 is sem2

    def test_reset_creates_new_instance(self):
        sem1 = get_slot_sem()
        _reset_slot_sem()
        sem2 = get_slot_sem()
        assert sem1 is not sem2

    def test_reset_zero_raises(self):
        """_reset_slot_sem(0) must raise to prevent creating a deadlocking semaphore."""
        with pytest.raises(ValueError, match="must be >= 1"):
            _reset_slot_sem(0)

    def test_reset_negative_raises(self):
        """_reset_slot_sem(-1) must raise."""
        with pytest.raises(ValueError, match="must be >= 1"):
            _reset_slot_sem(-1)

    def test_reset_with_explicit_count(self, monkeypatch):
        monkeypatch.delenv("GPTME_SUBAGENT_MAX_CONCURRENT", raising=False)
        _reset_slot_sem(max_concurrent=4)
        sem = get_slot_sem()
        # Acquire 4 times — 5th should block (non-blocking acquire returns False)
        acquired = [sem.acquire(blocking=False) for _ in range(4)]
        assert all(acquired), "should acquire 4 times with cap=4"
        assert not sem.acquire(blocking=False), "5th acquire should fail with cap=4"
        # Release all
        for _ in range(4):
            sem.release()


class TestConcurrencyEnforcement:
    """Verify the semaphore actually caps concurrent executions."""

    def test_cap_enforced_with_mock_workers(self, monkeypatch):
        """N workers with cap=3: peak concurrency must not exceed 3."""
        CAP = 3
        N = 10
        _reset_slot_sem(max_concurrent=CAP)
        sem = get_slot_sem()

        peak = [0]
        current = [0]
        lock = threading.Lock()

        def worker():
            sem.acquire()
            try:
                with lock:
                    current[0] += 1
                    if current[0] > peak[0]:
                        peak[0] = current[0]
                time.sleep(0.01)  # simulate work
                with lock:
                    current[0] -= 1
            finally:
                sem.release()

        threads = [threading.Thread(target=worker) for _ in range(N)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)

        assert peak[0] <= CAP, f"peak concurrency {peak[0]} exceeded cap {CAP}"

    def test_planner_path_respects_semaphore(self, monkeypatch):
        """Planner-spawned executors must go through the same semaphore as direct calls.

        Simulate what _run_planner does: spawn N threads each calling get_slot_sem()
        and confirm peak concurrency never exceeds the cap.
        """
        CAP = 2
        N = 6
        _reset_slot_sem(max_concurrent=CAP)

        peak = [0]
        current = [0]
        lock = threading.Lock()

        def executor_thread():
            # Mimics what run_executor() in _run_planner does
            _sem = get_slot_sem()
            _sem.acquire()
            try:
                with lock:
                    current[0] += 1
                    if current[0] > peak[0]:
                        peak[0] = current[0]
                time.sleep(0.02)  # simulate LLM work
                with lock:
                    current[0] -= 1
            finally:
                _sem.release()

        threads = [threading.Thread(target=executor_thread) for _ in range(N)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        assert peak[0] <= CAP, f"planner executor peak {peak[0]} exceeded cap {CAP}"
