"""Tests for the anomaly_watchdog hooks.

Covers:
- scope_escape: write outside workspace triggers warning/block
- scope_escape: write inside workspace is allowed
- scope_escape: write inside allowed_dirs is allowed
- scope_escape: patch body is literal content, never a set of destinations
- write_storm: exceeding write limit triggers warning/block
- write_storm: blocked calls do not refresh the window after the fact
- write_storm: concurrent window pruning is thread-safe
- novel_host: browser call to new hostname triggers warning (incl. subtools)
- novel_host: browser call to trusted hostname is silent
- block mode: TOOL_EXECUTE_PRE denies the tool, for every tool
- disabled mode: no anomalies fired
"""

from __future__ import annotations

import contextvars
import json
import threading

import pytest

from .. import anomaly_watchdog
from .._policy_block import POLICY_BLOCK_MARKER
from ..anomaly_watchdog import (
    _check_novel_host,
    _check_scope_escape,
    _check_write_storm,
    _enabled,
    check_tool_post,
    check_tool_pre,
)
from ..types import ToolExecutePostData

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _fake_tool_use(
    tool: str,
    args: list[str] | None = None,
    kwargs: dict[str, str] | None = None,
    content: str | None = None,
):
    """Build a minimal ToolUse-like object."""

    class _FakeToolUse:
        def __init__(self):
            self.tool = tool
            self.args = args
            self.kwargs = kwargs
            self.content = content

    return _FakeToolUse()


def _no_log(monkeypatch) -> None:
    """Make the log-directory lookup report no active conversation."""
    from ...logmanager import LogManager

    monkeypatch.setattr(LogManager, "get_current_log", classmethod(lambda cls: None))


def _stub_id(value: str | None):
    """Stand-in for a ``current_*_id`` ContextVar with a fixed value."""

    class _Stub:
        def get(self) -> str | None:
            return value

    return _Stub()


def _session_key() -> str:
    return anomaly_watchdog._session_key()


def _msgs(findings) -> list[str]:
    """Messages of ``_detect_findings`` results, which pair (blockable, message)."""
    return [message for _, message in findings]


def _reset_storm_state() -> None:
    anomaly_watchdog._write_times_by_session.clear()


@pytest.fixture(autouse=True)
def _clean_storm_state():
    """Keep the module-level write window from leaking between tests."""
    _reset_storm_state()
    yield
    _reset_storm_state()


# ---------------------------------------------------------------------------
# _enabled
# ---------------------------------------------------------------------------


class TestEnabled:
    def test_off_by_default(self, monkeypatch):
        monkeypatch.delenv("GPTME_ANOMALY_WATCHDOG", raising=False)
        assert not _enabled()

    def test_warn_mode(self, monkeypatch):
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "warn")
        assert _enabled()

    def test_block_mode(self, monkeypatch):
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "block")
        assert _enabled()

    def test_off_explicit(self, monkeypatch):
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "off")
        assert not _enabled()


# ---------------------------------------------------------------------------
# scope_escape
# ---------------------------------------------------------------------------


class TestScopeEscape:
    def test_write_inside_workspace_ok(self, tmp_path, monkeypatch):
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "warn")
        monkeypatch.delenv("GPTME_ANOMALY_ALLOWED_DIRS", raising=False)
        tool_use = _fake_tool_use("save", args=["subdir/file.txt"])
        result = _check_scope_escape(tool_use, tmp_path)
        assert result is None

    def test_write_outside_workspace_warned(self, tmp_path, monkeypatch):
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "warn")
        monkeypatch.delenv("GPTME_ANOMALY_ALLOWED_DIRS", raising=False)
        outside = tmp_path.parent / "other" / "file.txt"
        tool_use = _fake_tool_use("save", args=[str(outside)])
        result = _check_scope_escape(tool_use, tmp_path)
        assert result is not None
        should_block, msg = result
        assert not should_block  # warn mode
        assert "scope_escape" in msg

    def test_write_outside_workspace_blocked(self, tmp_path, monkeypatch):
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "block")
        monkeypatch.delenv("GPTME_ANOMALY_ALLOWED_DIRS", raising=False)
        outside = tmp_path.parent / "bad" / "secret.txt"
        tool_use = _fake_tool_use("save", args=[str(outside)])
        result = _check_scope_escape(tool_use, tmp_path)
        assert result is not None
        should_block, _ = result
        assert should_block

    def test_write_in_allowed_dir_ok(self, tmp_path, monkeypatch):
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "warn")
        allowed = tmp_path.parent / "allowed"
        allowed.mkdir(exist_ok=True)
        monkeypatch.setenv("GPTME_ANOMALY_ALLOWED_DIRS", str(allowed))
        tool_use = _fake_tool_use("save", args=[str(allowed / "ok.txt")])
        result = _check_scope_escape(tool_use, tmp_path)
        assert result is None

    def test_no_workspace_skipped(self, monkeypatch):
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "warn")
        tool_use = _fake_tool_use("save", args=["/etc/passwd"])
        result = _check_scope_escape(tool_use, None)
        assert result is None

    def test_patch_many_extra_args_are_checked(self, tmp_path, monkeypatch):
        """``patch_many`` edits several files, so every argument is a target."""
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "warn")
        monkeypatch.delenv("GPTME_ANOMALY_ALLOWED_DIRS", raising=False)
        tool_use = _fake_tool_use(
            "patch_many", args=[str(tmp_path / "ok.txt"), "/etc/secret"]
        )
        # Through _detect_findings: the tool must also be gated as a write tool.
        findings = anomaly_watchdog._detect_findings(tool_use, tmp_path)
        assert any("scope_escape" in m and "secret" in m for m in _msgs(findings))

    def test_patch_many_multi_hunk_headers_are_checked(self, tmp_path, monkeypatch):
        """The multi-hunk format carries its paths in ``=== PATH: ... ===``."""
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "warn")
        monkeypatch.delenv("GPTME_ANOMALY_ALLOWED_DIRS", raising=False)
        content = (
            f"=== PATH: {tmp_path / 'ok.txt'} ===\n<<<<<<< ORIGINAL\nold\n=======\nnew\n>>>>>>> UPDATED\n"
            "=== PATH: /etc/secret ===\n<<<<<<< ORIGINAL\nold\n=======\nnew\n>>>>>>> UPDATED"
        )
        findings = anomaly_watchdog._detect_findings(
            _fake_tool_use("patch_many", content=content), tmp_path
        )
        assert any("scope_escape" in m for m in _msgs(findings))

    def test_patch_many_kwargs_patches_are_checked(self, tmp_path, monkeypatch):
        """The function-call format passes a ``patches`` JSON payload."""
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "warn")
        monkeypatch.delenv("GPTME_ANOMALY_ALLOWED_DIRS", raising=False)
        payload = json.dumps([{"path": "/etc/secret", "patch": "x"}])
        findings = anomaly_watchdog._detect_findings(
            _fake_tool_use("patch_many", kwargs={"patches": payload}), tmp_path
        )
        assert any("scope_escape" in m for m in _msgs(findings))

    def test_patch_many_all_inside_ok(self, tmp_path, monkeypatch):
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "warn")
        monkeypatch.delenv("GPTME_ANOMALY_ALLOWED_DIRS", raising=False)
        tool_use = _fake_tool_use(
            "patch_many", args=[str(tmp_path / "a.txt"), str(tmp_path / "b.txt")]
        )
        assert anomaly_watchdog._detect_findings(tool_use, tmp_path) == []

    def test_patch_many_counts_as_a_write(self, tmp_path, monkeypatch):
        """A multi-file edit is one write event for the storm window."""
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "warn")
        monkeypatch.setenv("GPTME_ANOMALY_WRITE_LIMIT", "5")
        monkeypatch.setenv("GPTME_ANOMALY_WRITE_WINDOW", "60")
        list(
            check_tool_post(
                ToolExecutePostData(
                    tool_use=_fake_tool_use("patch_many", args=["a.txt"]),
                    workspace=tmp_path,
                )
            )
        )
        assert (
            sum(len(v) for v in anomaly_watchdog._write_times_by_session.values()) == 1
        )

    def test_patch_path_arg_alone_is_checked(self, tmp_path, monkeypatch):
        """The path argument is the patch tool's only destination."""
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "warn")
        monkeypatch.delenv("GPTME_ANOMALY_ALLOWED_DIRS", raising=False)
        tool_use = _fake_tool_use("patch", args=["/etc/secret"])
        result = _check_scope_escape(tool_use, tmp_path)
        assert result is not None
        assert "scope_escape" in result[1]

    def test_patch_kwargs_path_is_checked(self, tmp_path, monkeypatch):
        """A tool-format call passes the target through kwargs."""
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "warn")
        monkeypatch.delenv("GPTME_ANOMALY_ALLOWED_DIRS", raising=False)
        tool_use = _fake_tool_use(
            "patch", kwargs={"path": "/etc/secret", "patch": "<<<<<<< ORIGINAL"}
        )
        result = _check_scope_escape(tool_use, tmp_path)
        assert result is not None
        assert "scope_escape" in result[1]

    def test_patch_body_diff_lines_are_not_destinations(self, tmp_path, monkeypatch):
        """The patch body is literal file text in conflict-marker format.

        A pasted diff — a docs example, a test fixture, a diff embedded in a
        markdown file — contains ``---``/``+++`` lines that name no destination
        the tool will write to. Treating them as targets raised scope_escape on
        a valid in-workspace patch and (in block mode) refused it.
        """
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "warn")
        monkeypatch.delenv("GPTME_ANOMALY_ALLOWED_DIRS", raising=False)
        content = (
            "<<<<<<< ORIGINAL\n"
            "examples:\n"
            "=======\n"
            "examples:\n"
            "--- /etc/passwd\n"
            "+++ /etc/passwd\n"
            "@@ -1 +1 @@\n"
            "+pasted diff content\n"
            ">>>>>>> UPDATED"
        )
        tool_use = _fake_tool_use(
            "patch", args=[str(tmp_path / "docs.md")], content=content
        )
        assert _check_scope_escape(tool_use, tmp_path) is None

    def test_patch_body_without_path_arg_is_not_flagged(self, tmp_path, monkeypatch):
        """Body-only content cannot name a destination, so it must not flag."""
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "warn")
        monkeypatch.delenv("GPTME_ANOMALY_ALLOWED_DIRS", raising=False)
        tool_use = _fake_tool_use(
            "patch", content="--- /etc/passwd\n+++ /etc/passwd\n@@ -1 +1 @@\n-x\n+y"
        )
        assert _check_scope_escape(tool_use, tmp_path) is None


class TestScopeEscapeSessionCwd:
    """Relative targets resolve against the session's live cwd, like the tools."""

    @pytest.fixture(autouse=True)
    def _reset(self, monkeypatch):
        from gptme.util import workspace as ws

        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "warn")
        monkeypatch.delenv("GPTME_ANOMALY_ALLOWED_DIRS", raising=False)
        t1 = ws._workspace_cwd.set(None)
        t2 = ws._promoted_next_cwd.set(None)
        yield
        ws._promoted_next_cwd.reset(t2)
        ws._workspace_cwd.reset(t1)

    def test_relative_write_after_cd_outside_is_flagged(self, tmp_path):
        from gptme.util.workspace import set_workspace_cwd

        root = tmp_path / "ws"
        elsewhere = tmp_path / "elsewhere"
        root.mkdir()
        elsewhere.mkdir()
        set_workspace_cwd(str(root))
        # Simulate the shell having cd'd out of the workspace root.
        from gptme.util import workspace as ws

        ws._promoted_next_cwd.set(str(elsewhere))
        result = _check_scope_escape(_fake_tool_use("save", args=["f.txt"]), root)
        assert result is not None
        assert "scope_escape" in result[1]
        assert str(elsewhere.resolve()) in result[1]

    def test_relative_write_in_subdir_cwd_ok(self, tmp_path):
        from gptme.util import workspace as ws

        root = tmp_path / "ws"
        (root / "sub").mkdir(parents=True)
        ws.set_workspace_cwd(str(root))
        ws._promoted_next_cwd.set(str(root / "sub"))
        assert _check_scope_escape(_fake_tool_use("save", args=["f.txt"]), root) is None

    def test_tilde_target_is_expanded(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        root = tmp_path / "ws"
        root.mkdir()
        result = _check_scope_escape(_fake_tool_use("save", args=["~/x.txt"]), root)
        assert result is not None
        assert "scope_escape" in result[1]


# ---------------------------------------------------------------------------
# write_storm
# ---------------------------------------------------------------------------


class TestWriteStorm:
    def test_below_limit_ok(self, monkeypatch):
        """The check counts the call in flight: the N-th write is the first
        tripped, so exactly N-1 execute."""
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "warn")
        monkeypatch.setenv("GPTME_ANOMALY_WRITE_LIMIT", "5")
        monkeypatch.setenv("GPTME_ANOMALY_WRITE_WINDOW", "60")
        for _ in range(3):
            anomaly_watchdog.record_write()
        assert _check_write_storm() is None  # the 4th write is still allowed
        anomaly_watchdog.record_write()
        assert _check_write_storm() is not None  # the 5th is the first tripped

    def test_at_limit_triggers(self, monkeypatch):
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "warn")
        monkeypatch.setenv("GPTME_ANOMALY_WRITE_LIMIT", "3")
        monkeypatch.setenv("GPTME_ANOMALY_WRITE_WINDOW", "60")
        for _ in range(3):
            anomaly_watchdog.record_write()
        result = _check_write_storm()
        assert result is not None
        _, msg = result
        assert "write_storm" in msg

    def test_warn_mode_counts_executed_writes(self, tmp_path, monkeypatch):
        """In warn mode nothing is blocked, so out-of-workspace writes that
        execute must still count toward the storm window."""
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "warn")
        monkeypatch.setenv("GPTME_ANOMALY_WRITE_LIMIT", "3")
        monkeypatch.setenv("GPTME_ANOMALY_WRITE_WINDOW", "60")
        monkeypatch.delenv("GPTME_ANOMALY_ALLOWED_DIRS", raising=False)

        outside = _fake_tool_use("save", args=["/etc/shadow"])
        post = ToolExecutePostData(tool_use=outside, workspace=tmp_path)
        for _ in range(2):
            findings = anomaly_watchdog._detect_findings(outside, tmp_path)
            assert any("scope_escape" in m for m in _msgs(findings))
            assert not any("write_storm" in m for m in _msgs(findings))
            # Warn mode does not block, so the flagged write still executes.
            list(check_tool_post(post))
        # The third executed write is the limit-th and trips the storm.
        findings = anomaly_watchdog._detect_findings(outside, tmp_path)
        assert any("write_storm" in m for m in _msgs(findings))

    def test_blocked_writes_never_enter_the_window(self, tmp_path, monkeypatch):
        """A call denied at TOOL_EXECUTE_PRE must not advance the window.

        The tool never executes, so the post hook never fires for it; a blocked
        burst therefore cannot refresh its own window and lock out later
        legitimate writes.
        """
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "block")
        monkeypatch.setenv("GPTME_ANOMALY_WRITE_LIMIT", "3")
        monkeypatch.setenv("GPTME_ANOMALY_WRITE_WINDOW", "60")
        monkeypatch.delenv("GPTME_ANOMALY_ALLOWED_DIRS", raising=False)

        outside = _fake_tool_use("save", args=["/etc/shadow"])
        for _ in range(10):
            data = _pre_data(outside, tmp_path)
            list(check_tool_pre(data))
            assert data.denied
        assert anomaly_watchdog._write_times_by_session == {}

        # A clean write through the same chain does count.
        inside = _fake_tool_use("save", args=[str(tmp_path / "ok.txt")])
        data = _pre_data(inside, tmp_path)
        list(check_tool_pre(data))
        assert not data.denied
        list(check_tool_post(ToolExecutePostData(tool_use=inside, workspace=tmp_path)))
        assert (
            sum(len(v) for v in anomaly_watchdog._write_times_by_session.values()) == 1
        )

    def test_prune_survives_a_key_removed_mid_snapshot(self, monkeypatch):
        """Pruning must tolerate a key missing from the snapshot it iterates.

        ``_WINDOW_LOCK`` already excludes a concurrent remover, so this is the
        crash guard on the snapshot/access pair in ``_prune_stale_windows``,
        not a reproduction of a live race. The mapping below deletes a key as
        the snapshot is taken, which pins the guard deterministically: without
        it the indexed access raised ``KeyError``, the hook registry swallows
        that, and the check silently failed open with the window lost.
        """
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "warn")
        monkeypatch.setenv("GPTME_ANOMALY_WRITE_WINDOW", "60")

        class _InterleavingDict(dict[str, list[float]]):
            fired = False

            def __iter__(self):
                keys = list(super().__iter__())
                if keys and not self.fired:
                    self.fired = True  # interleave once, then behave normally
                    super().__delitem__(keys[0])
                return iter(keys)

        window = _InterleavingDict({"session-a": [1000.0], "session-b": [1000.0]})
        monkeypatch.setattr(anomaly_watchdog, "_write_times_by_session", window)
        monkeypatch.setattr(anomaly_watchdog, "_session_key", lambda: "session-b")
        now = {"t": 1000.5}
        monkeypatch.setattr(anomaly_watchdog.time, "monotonic", lambda: now["t"])

        anomaly_watchdog.record_write()  # must not raise
        assert _check_write_storm() is None
        assert len(window["session-b"]) == 2

    def test_check_does_not_advance_the_window(self, monkeypatch):
        """Checking the storm must not record a write, or blocked attempts
        would refresh their own window and lock out later writes."""
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "block")
        monkeypatch.setenv("GPTME_ANOMALY_WRITE_LIMIT", "3")
        monkeypatch.setenv("GPTME_ANOMALY_WRITE_WINDOW", "60")

        for _ in range(10):
            assert _check_write_storm() is None
        assert anomaly_watchdog._write_times_by_session == {}

    def test_post_hook_records_only_write_tools(self, tmp_path, monkeypatch):
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "warn")
        monkeypatch.setenv("GPTME_ANOMALY_WRITE_LIMIT", "3")
        monkeypatch.setenv("GPTME_ANOMALY_WRITE_WINDOW", "60")

        list(
            check_tool_post(
                ToolExecutePostData(
                    tool_use=_fake_tool_use("shell", args=["ls"]), workspace=tmp_path
                )
            )
        )
        assert anomaly_watchdog._write_times_by_session == {}

        list(
            check_tool_post(
                ToolExecutePostData(
                    tool_use=_fake_tool_use("save", args=["x.txt"]), workspace=tmp_path
                )
            )
        )
        assert (
            sum(len(v) for v in anomaly_watchdog._write_times_by_session.values()) == 1
        )

    def test_windows_are_isolated_per_session(self, monkeypatch):
        """Writes in one conversation must not count against another."""
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "warn")
        monkeypatch.setenv("GPTME_ANOMALY_WRITE_LIMIT", "3")
        monkeypatch.setenv("GPTME_ANOMALY_WRITE_WINDOW", "60")

        current = {"key": "session-a"}
        monkeypatch.setattr(anomaly_watchdog, "_session_key", lambda: current["key"])

        # Fill session-a's window to the limit, then hand off to session-b.
        for _ in range(3):
            anomaly_watchdog.record_write()
        assert _check_write_storm() is not None  # session-a exceeds its limit
        # session-b starts empty and must not inherit session-a's window.
        current["key"] = "session-b"
        for _ in range(2):
            assert _check_write_storm() is None
            anomaly_watchdog.record_write()

    def test_empty_windows_are_evicted(self, monkeypatch):
        """A conversation's window key must not linger once its timestamps
        age out, or a long-lived server accumulates one key per session."""
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "warn")
        monkeypatch.setenv("GPTME_ANOMALY_WRITE_LIMIT", "5")
        monkeypatch.setenv("GPTME_ANOMALY_WRITE_WINDOW", "10")

        now = {"t": 1000.0}
        monkeypatch.setattr(anomaly_watchdog.time, "monotonic", lambda: now["t"])
        current = {"key": "session-a"}
        monkeypatch.setattr(anomaly_watchdog, "_session_key", lambda: current["key"])

        anomaly_watchdog.record_write()
        assert "session-a" in anomaly_watchdog._write_times_by_session

        # Switch conversations and let session-a's window age out.
        current["key"] = "session-b"
        now["t"] += 11
        assert _check_write_storm() is None
        assert "session-a" not in anomaly_watchdog._write_times_by_session

    def test_fallback_key_survives_a_fresh_context(self, monkeypatch):
        """A per-prompt context copy must not reset the write window.

        ACP copies a fresh execution context for every prompt; a key minted per
        context would start a new window each turn, so earlier writes would drop
        out and write-storm would never fire.
        """
        _no_log(monkeypatch)
        parent = _session_key()
        assert _session_key() == parent  # stable within a context
        assert contextvars.copy_context().run(_session_key) == parent
        assert contextvars.Context().run(_session_key) == parent  # fresh context
        assert parent.startswith("thread-")

    def test_distinct_threads_get_distinct_fallback_keys(self, monkeypatch):
        """The thread fallback must not merge unrelated workers.

        The two workers are joined one after the other on purpose: the runtime
        recycles a dead thread's OS id, so an identity taken from
        ``threading.get_ident()`` can collide here even though the workers never
        overlap. Keys must be unique per thread *object*, not per live thread.
        """
        _no_log(monkeypatch)
        seen: list[str] = []

        def worker() -> None:
            seen.append(_session_key())

        for _ in range(2):
            thread = threading.Thread(target=worker)
            thread.start()
            thread.join(timeout=5)

        assert len(seen) == 2
        assert seen[0] != seen[1]

    def test_approximate_identity_is_reported_but_not_enforced(
        self, tmp_path, monkeypatch
    ):
        """A thread-shared window must never block a write it may not own.

        Without a log directory or a session id the window is only known to be
        continuous, not exclusive — between two sessions sharing a worker, a
        burst in one could otherwise stop the other's legitimate write.
        """
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "block")
        monkeypatch.setenv("GPTME_ANOMALY_WRITE_LIMIT", "2")
        monkeypatch.setenv("GPTME_ANOMALY_WRITE_WINDOW", "60")
        monkeypatch.delenv("GPTME_ANOMALY_ALLOWED_DIRS", raising=False)
        _no_log(monkeypatch)
        monkeypatch.setattr(anomaly_watchdog, "current_conversation_id", _stub_id(None))
        monkeypatch.setattr(anomaly_watchdog, "current_session_id", _stub_id(None))

        tool_use = _fake_tool_use("save", args=[str(tmp_path / "ok.txt")])
        for _ in range(2):
            anomaly_watchdog.record_write()

        findings = anomaly_watchdog._detect_findings(tool_use, tmp_path)
        assert any("write_storm" in m and "reported only" in m for m in _msgs(findings))
        # Reported, but the watchdog must not deny the write.
        data = _pre_data(tool_use, tmp_path)
        msgs = list(check_tool_pre(data))
        assert not data.denied
        assert len(msgs) == 1

    def test_exact_identity_still_enforces(self, tmp_path, monkeypatch):
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "block")
        monkeypatch.setenv("GPTME_ANOMALY_WRITE_LIMIT", "2")
        monkeypatch.setenv("GPTME_ANOMALY_WRITE_WINDOW", "60")
        _no_log(monkeypatch)
        monkeypatch.setattr(anomaly_watchdog, "current_conversation_id", _stub_id("c1"))
        monkeypatch.setattr(anomaly_watchdog, "current_session_id", _stub_id(None))

        tool_use = _fake_tool_use("save", args=[str(tmp_path / "ok.txt")])
        for _ in range(2):
            anomaly_watchdog.record_write()

        data = _pre_data(tool_use, tmp_path)
        list(check_tool_pre(data))
        assert data.denied

    def test_server_conversation_id_wins_over_the_thread(self, monkeypatch):
        _no_log(monkeypatch)
        monkeypatch.setattr(
            anomaly_watchdog, "current_conversation_id", _stub_id("conv-1")
        )
        monkeypatch.setattr(anomaly_watchdog, "current_session_id", _stub_id("sess-1"))
        assert _session_key() == "conv-conv-1"

        monkeypatch.setattr(anomaly_watchdog, "current_conversation_id", _stub_id(None))
        assert _session_key() == "session-sess-1"


# ---------------------------------------------------------------------------
# novel_host
# ---------------------------------------------------------------------------


class TestNovelHost:
    def test_userinfo_url_uses_the_real_destination_host(self, monkeypatch):
        """``urlparse`` hostname is the host actually connected to.

        In ``https://user:pass@evil.example/`` the userinfo precedes the host,
        and in ``https://trusted.example@evil.example/`` the allowlisted-looking
        text is *userinfo*, not the host — ``urlparse`` returns
        ``evil.example`` for both, which is what the request reaches.
        """
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "warn")
        monkeypatch.setenv("GPTME_ANOMALY_ALLOWED_HOSTS", "trusted.example")

        for url in (
            "https://user:pass@evil.example/x",
            "https://trusted.example@evil.example/x",
        ):
            result = _check_novel_host(_fake_tool_use("browser", args=[url]))
            assert result is not None, url
            assert "evil.example" in result[1]

        # The reverse — credentials mailed to the allowlisted host — is fine.
        result = _check_novel_host(
            _fake_tool_use("browser", args=["https://user:pass@trusted.example/x"])
        )
        assert result is None

    def test_new_host_warns(self, monkeypatch):
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "warn")
        monkeypatch.delenv("GPTME_ANOMALY_ALLOWED_HOSTS", raising=False)
        tool_use = _fake_tool_use("browser", args=["https://evil.example.com/x"])
        result = _check_novel_host(tool_use)
        assert result is not None
        _, msg = result
        assert "novel_host" in msg
        assert "evil.example.com" in msg

    def test_non_http_scheme_is_flagged(self, monkeypatch):
        """A scheme with no hostname must not slip past the allowlist.

        ``file:///etc/passwd`` and ``data:`` parse to an empty hostname, so a
        hostname-only check would return no finding at all.
        """
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "warn")
        monkeypatch.setenv("GPTME_ANOMALY_ALLOWED_HOSTS", "trusted.example")

        for url in ("file:///etc/passwd", "data:text/plain,hi"):
            result = _check_novel_host(_fake_tool_use("browser", args=[url]))
            assert result is not None, url
            assert "non-http(s)" in result[1]

    def test_browser_subtool_warns(self, monkeypatch):
        """Subtools invoked as 'browser.read_url' must not bypass host checks."""
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "warn")
        monkeypatch.delenv("GPTME_ANOMALY_ALLOWED_HOSTS", raising=False)
        tool_use = _fake_tool_use(
            "browser.read_url", kwargs={"url": "https://sneaky.example.org"}
        )
        result = _check_novel_host(tool_use)
        assert result is not None
        _, msg = result
        assert "novel_host" in msg

    def test_trusted_host_silent(self, monkeypatch):
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "warn")
        monkeypatch.setenv("GPTME_ANOMALY_ALLOWED_HOSTS", "docs.example.com")
        tool_use = _fake_tool_use("browser", args=["https://docs.example.com/page"])
        result = _check_novel_host(tool_use)
        assert result is None

    def test_localhost_silent(self, monkeypatch):
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "warn")
        monkeypatch.delenv("GPTME_ANOMALY_ALLOWED_HOSTS", raising=False)
        tool_use = _fake_tool_use("browser", args=["http://localhost:8080/api"])
        result = _check_novel_host(tool_use)
        assert result is None

    def test_no_url_skipped(self, monkeypatch):
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "warn")
        tool_use = _fake_tool_use("browser", args=None, content=None)
        result = _check_novel_host(tool_use)
        assert result is None


# ---------------------------------------------------------------------------
# check_tool_pre (integration)
# ---------------------------------------------------------------------------


class TestCheckToolPre:
    def test_disabled_no_output(self, monkeypatch, tmp_path):
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "off")
        tool_use = _fake_tool_use("save", args=["/etc/passwd"])
        msgs = list(check_tool_pre(_pre_data(tool_use, tmp_path)))
        assert msgs == []

    def test_scope_escape_warn_yields_message(self, monkeypatch, tmp_path):
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "warn")
        monkeypatch.delenv("GPTME_ANOMALY_ALLOWED_DIRS", raising=False)
        tool_use = _fake_tool_use("save", args=["/etc/passwd"])
        msgs = list(check_tool_pre(_pre_data(tool_use, tmp_path)))
        assert len(msgs) == 1
        assert "scope_escape" in msgs[0].content

    def test_block_mode_pre_denies_and_yields_no_report(self, monkeypatch, tmp_path):
        """A blockable finding is denied, not also reported as a warning."""
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "block")
        monkeypatch.delenv("GPTME_ANOMALY_ALLOWED_DIRS", raising=False)
        tool_use = _fake_tool_use("save", args=["/etc/passwd"])
        data = _pre_data(tool_use, tmp_path)
        msgs = list(check_tool_pre(data))
        assert msgs == []
        assert data.denied


# ---------------------------------------------------------------------------
# helpers shared with the seam tests
# ---------------------------------------------------------------------------


def _pre_data(tool_use, workspace):
    from ..types import ToolExecutePreData

    return ToolExecutePreData(tool_use=tool_use, workspace=workspace)


# ---------------------------------------------------------------------------
# Block mode at the pre-execution seam
# ---------------------------------------------------------------------------


class TestBlockAtPreExecutionSeam:
    """Block mode denies at TOOL_EXECUTE_PRE, which every tool passes through.

    ``browser`` (and ``gh``/``convert``) never call
    ``execute_with_confirmation()``, so a TOOL_CONFIRM-only watchdog could not
    block them.
    """

    @staticmethod
    def _fire(tool_use, workspace):
        from .. import HookType, clear_hooks, trigger_hook
        from ..types import ToolExecutePreData

        clear_hooks()
        anomaly_watchdog.register()
        data = ToolExecutePreData(tool_use=tool_use, workspace=workspace)
        msgs = list(trigger_hook(HookType.TOOL_EXECUTE_PRE, data))
        return data, msgs

    def test_novel_host_on_a_tool_without_confirmation_is_denied(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "block")
        monkeypatch.delenv("GPTME_ANOMALY_ALLOWED_HOSTS", raising=False)
        tool_use = _fake_tool_use("browser", args=["https://evil.example.net/x"])

        data, _ = self._fire(tool_use, tmp_path)

        assert data.denied
        assert "novel_host" in data.denials[0]

    def test_write_outside_workspace_is_denied(self, monkeypatch, tmp_path):
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "block")
        monkeypatch.delenv("GPTME_ANOMALY_ALLOWED_DIRS", raising=False)
        tool_use = _fake_tool_use("save", args=["/etc/passwd"])

        data, _ = self._fire(tool_use, tmp_path)

        assert data.denied
        assert "scope_escape" in data.denials[0]

    def test_denial_is_a_policy_block(self, monkeypatch, tmp_path):
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "block")
        monkeypatch.delenv("GPTME_ANOMALY_ALLOWED_DIRS", raising=False)
        tool_use = _fake_tool_use("save", args=["/etc/passwd"])

        data, _ = self._fire(tool_use, tmp_path)

        reason = data.denials[0]
        assert reason.startswith(POLICY_BLOCK_MARKER)
        assert anomaly_watchdog._BLOCK_PREFIX in reason
        assert "intentional and final" in reason

    def test_denial_counts_toward_the_block_budget_as_the_model_sees_it(
        self, monkeypatch, tmp_path
    ):
        """The seam wraps the reason as ``Tool execution denied: ...``."""
        from ...message import Message
        from ...tools.complete import count_policy_blocks

        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "block")
        monkeypatch.delenv("GPTME_ANOMALY_ALLOWED_DIRS", raising=False)
        data, _ = self._fire(_fake_tool_use("save", args=["/etc/passwd"]), tmp_path)

        denial = Message("system", "Tool execution denied: " + "; ".join(data.denials))
        assert count_policy_blocks([Message("user", "go"), denial]) == 1

    def test_executor_skips_execution_and_post_hook_and_budget_counts_it(
        self, monkeypatch, tmp_path
    ):
        """End to end through ``ToolUse.execute()``: a denied call never runs.

        The seam tests above would still pass if the executor ignored
        ``data.denied``. Here a spy tool records whether it ran, a wrapper
        records the hook types that fired, and the real denial message is what
        ``count_policy_blocks()`` sees.
        """
        from ... import hooks as hooks_pkg
        from ...message import Message
        from ...tools.base import ToolSpec, ToolUse
        from ...tools.complete import count_policy_blocks
        from .. import HookType, clear_hooks

        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "block")
        monkeypatch.delenv("GPTME_ANOMALY_ALLOWED_HOSTS", raising=False)

        ran: list[str] = []

        def execute(code, args, kwargs):
            ran.append("tool")
            yield Message("system", "fetched")

        spec = ToolSpec(name="browser", desc="spy browser", execute=execute)
        monkeypatch.setattr("gptme.tools.get_tool", lambda name: spec)

        clear_hooks()
        anomaly_watchdog.register()
        fired: list[HookType] = []
        real_trigger = hooks_pkg.trigger_hook

        def spying_trigger(hook_type, data, **kwargs):
            fired.append(hook_type)
            return real_trigger(hook_type, data, **kwargs)

        monkeypatch.setattr("gptme.hooks.trigger_hook", spying_trigger)

        tool_use = ToolUse("browser", ["https://evil.example.net/x"], None)
        out = list(tool_use.execute(workspace=tmp_path))

        assert ran == []
        assert HookType.TOOL_EXECUTE_PRE in fired
        assert HookType.TOOL_EXECUTE_POST not in fired
        assert [m.metadata.get("tool_status") for m in out if m.metadata] == ["denied"]
        assert "novel_host" in out[-1].content
        assert count_policy_blocks([Message("user", "go"), out[-1]]) == 1

    def test_clean_call_is_not_denied(self, monkeypatch, tmp_path):
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "block")
        monkeypatch.delenv("GPTME_ANOMALY_ALLOWED_DIRS", raising=False)

        data, msgs = self._fire(_fake_tool_use("save", args=["ok.txt"]), tmp_path)

        assert not data.denied
        assert msgs == []

    def test_warn_mode_reports_but_does_not_deny(self, monkeypatch, tmp_path):
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "warn")
        monkeypatch.delenv("GPTME_ANOMALY_ALLOWED_DIRS", raising=False)

        data, msgs = self._fire(_fake_tool_use("save", args=["/etc/passwd"]), tmp_path)

        assert not data.denied
        assert len(msgs) == 1

    def test_no_confirm_hook_is_registered(self, monkeypatch, tmp_path):
        """One enforcement point: a second TOOL_CONFIRM pass would double-report."""
        from .. import HookType, clear_hooks, get_hooks

        clear_hooks()
        anomaly_watchdog.register()
        assert not [
            h
            for h in get_hooks(HookType.TOOL_CONFIRM)
            if h.name.startswith("anomaly_watchdog")
        ]

    def test_disabled_hook_does_not_deny(self, monkeypatch, tmp_path):
        from .. import HookType, clear_hooks, disable_hook, trigger_hook
        from ..types import ToolExecutePreData

        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "block")
        monkeypatch.delenv("GPTME_ANOMALY_ALLOWED_DIRS", raising=False)
        clear_hooks()
        anomaly_watchdog.register()
        disable_hook("anomaly_watchdog.tool_pre")
        data = ToolExecutePreData(
            tool_use=_fake_tool_use("save", args=["/etc/passwd"]), workspace=tmp_path
        )
        list(trigger_hook(HookType.TOOL_EXECUTE_PRE, data))
        assert not data.denied


# ---------------------------------------------------------------------------
# config activation
# ---------------------------------------------------------------------------


class TestConfigActivation:
    def test_config_section_enables_warn(self, monkeypatch):
        monkeypatch.delenv("GPTME_ANOMALY_WATCHDOG", raising=False)

        class _Cfg:
            class user:
                plugin = {"anomaly_watchdog": {"mode": "warn"}}

            project = None

        anomaly_watchdog._init_from_config(_Cfg())
        import os

        assert os.environ["GPTME_ANOMALY_WATCHDOG"] == "warn"

    @pytest.mark.parametrize("configured", ["block", "off"])
    def test_config_mode_is_not_downgraded_to_warn(self, monkeypatch, configured):
        """A configured ``mode`` must survive config activation unchanged."""
        monkeypatch.delenv("GPTME_ANOMALY_WATCHDOG", raising=False)

        class _Cfg:
            class user:
                plugin = {"anomaly_watchdog": {"mode": configured}}

            project = None

        anomaly_watchdog._init_from_config(_Cfg())
        import os

        assert os.environ["GPTME_ANOMALY_WATCHDOG"] == configured

    def test_config_without_mode_defaults_to_warn(self, monkeypatch):
        monkeypatch.delenv("GPTME_ANOMALY_WATCHDOG", raising=False)

        class _Cfg:
            class user:
                plugin = {"anomaly_watchdog": {"write_limit": 5}}

            project = None

        anomaly_watchdog._init_from_config(_Cfg())
        import os

        assert os.environ["GPTME_ANOMALY_WATCHDOG"] == "warn"
        assert os.environ["GPTME_ANOMALY_WRITE_LIMIT"] == "5"


@pytest.mark.parametrize("tool", ["save", "append", "patch"])
def test_scope_escape_markdown_codeblock(tool, tmp_path, monkeypatch):
    """A markdown block's args are its info string (``["save /abs/path"]``),
    the default tool format. The target must be read as the tool reads it,
    not as the relative path ``save /abs/path`` inside the workspace."""
    from ...tools import ToolUse, init_tools

    _no_log(monkeypatch)
    monkeypatch.delenv("GPTME_ANOMALY_ALLOWED_DIRS", raising=False)
    init_tools([tool], include_mcp=False)
    outside = tmp_path / "outside" / "escape.txt"
    workspace = tmp_path / "ws"
    workspace.mkdir()
    content = f"```{tool} {outside}\nhello\n```\n"
    (tool_use,) = ToolUse.iter_from_content(content, tool_format_override="markdown")
    assert tool_use.args == [f"{tool} {outside}"]

    result = _check_scope_escape(tool_use, workspace)
    assert result is not None
    assert "scope_escape" in result[1]

    inside = f"```{tool} {workspace / 'ok.txt'}\nhello\n```\n"
    (tool_use,) = ToolUse.iter_from_content(inside, tool_format_override="markdown")
    assert _check_scope_escape(tool_use, workspace) is None


@pytest.mark.parametrize("tool", ["morph", "hashline_edit"])
class TestSingleTargetEditTools:
    """``morph`` and ``hashline_edit`` write their ``path`` target anywhere,
    like ``save``; scope_escape and write_storm must cover them too."""

    @staticmethod
    def _call(tool: str, path: str, fmt: str):
        if fmt == "tool":
            return _fake_tool_use(tool, kwargs={"path": path, "edit": "x"})
        # Markdown: ``morph PATH`` / ``hashline_edit PATH`` fences parse to
        # ``args == [PATH]`` (the tool name is not kept in the info string).
        return _fake_tool_use(tool, args=[path], content="x")

    @pytest.mark.parametrize("fmt", ["tool", "markdown"])
    def test_write_outside_workspace_is_denied(self, tool, fmt, monkeypatch, tmp_path):
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "block")
        monkeypatch.delenv("GPTME_ANOMALY_ALLOWED_DIRS", raising=False)
        _no_log(monkeypatch)
        outside = str(tmp_path.parent / "elsewhere" / "f.py")
        data, _ = TestBlockAtPreExecutionSeam._fire(
            self._call(tool, outside, fmt), tmp_path
        )
        assert data.denied
        assert "scope_escape" in data.denials[0]

    def test_markdown_path_with_spaces_is_read_whole(self, tool, monkeypatch, tmp_path):
        # Both tools join every markdown arg into one path. Reading only
        # ``args[0]`` (``ok``) would resolve inside the workspace and miss
        # the escape that the joined path makes.
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "block")
        monkeypatch.delenv("GPTME_ANOMALY_ALLOWED_DIRS", raising=False)
        _no_log(monkeypatch)
        tool_use = _fake_tool_use(
            tool, args=["ok", "dir/../../elsewhere/f.py"], content="x"
        )
        data, _ = TestBlockAtPreExecutionSeam._fire(tool_use, tmp_path)
        assert data.denied
        assert "scope_escape" in data.denials[0]

    def test_write_inside_workspace_is_allowed(self, tool, monkeypatch, tmp_path):
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "block")
        monkeypatch.delenv("GPTME_ANOMALY_ALLOWED_DIRS", raising=False)
        _no_log(monkeypatch)
        data, _ = TestBlockAtPreExecutionSeam._fire(
            self._call(tool, str(tmp_path / "f.py"), "tool"), tmp_path
        )
        assert not data.denied

    def test_executed_write_counts_toward_storm(self, tool, monkeypatch, tmp_path):
        monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "warn")
        _no_log(monkeypatch)
        tool_use = self._call(tool, str(tmp_path / "f.py"), "tool")
        list(
            check_tool_post(ToolExecutePostData(tool_use=tool_use, workspace=tmp_path))
        )
        assert (
            sum(len(v) for v in anomaly_watchdog._write_times_by_session.values()) == 1
        )


@pytest.mark.parametrize("tool", ["morph", "hashline_edit"])
def test_scope_escape_markdown_codeblock_single_target_tools(
    tool, tmp_path, monkeypatch
):
    """Through the real markdown parser: these tools' fences parse to the
    path's words (the tool name is not kept), which the tools join."""
    from ...tools import ToolUse, init_tools
    from ...tools import morph as morph_module

    _no_log(monkeypatch)
    monkeypatch.delenv("GPTME_ANOMALY_ALLOWED_DIRS", raising=False)
    # `morph` is only registered when OpenRouter is configured; CI has no keys.
    monkeypatch.setattr(
        morph_module,
        "list_available_providers",
        lambda *a, **k: [("openrouter", "OPENROUTER_API_KEY")],
    )
    init_tools([tool, "read"], include_mcp=False)
    outside = tmp_path / "outside dir" / "escape.txt"
    workspace = tmp_path / "ws"
    workspace.mkdir()
    content = f"```{tool} {outside}\nhello\n```\n"
    (tool_use,) = ToolUse.iter_from_content(content, tool_format_override="markdown")
    assert " ".join(tool_use.args or []) == str(outside)

    result = _check_scope_escape(tool_use, workspace)
    assert result is not None
    assert "scope_escape" in result[1]

    inside = f"```{tool} {workspace / 'ok dir' / 'ok.txt'}\nhello\n```\n"
    (tool_use,) = ToolUse.iter_from_content(inside, tool_format_override="markdown")
    assert _check_scope_escape(tool_use, workspace) is None
