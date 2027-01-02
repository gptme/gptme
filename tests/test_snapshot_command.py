"""Tests for the /snapshot command (#495 — agents that tree search)."""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

if TYPE_CHECKING:
    from pathlib import Path

import pytest

import gptme.commands  # noqa: F401 – ensures all commands are registered
from gptme.commands.base import handle_cmd
from gptme.workspace_snapshot import (
    Shadow,
    get_snapshot_n_msgs,
    init_shadow,
    list_snapshots,
    restore,
    snapshot,
    tree_hash,
)

# ── fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture
def isolated_state_dir(tmp_path, monkeypatch):
    """Redirect XDG_STATE_HOME to tmp so shadow repos don't leak into live state."""
    state = tmp_path / "state"
    state.mkdir()
    monkeypatch.setenv("XDG_STATE_HOME", str(state))
    return state


@pytest.fixture
def workspace(tmp_path, isolated_state_dir):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "hello.txt").write_text("hello\n")
    return ws


@pytest.fixture
def initialized_shadow(workspace):
    return init_shadow(workspace)


# ── helpers ───────────────────────────────────────────────────────────────────


def _make_manager(workspace: Path, n_msgs: int | None = None) -> MagicMock:
    manager = MagicMock()
    manager.workspace = str(workspace)
    if n_msgs is not None:
        manager.full_log = [MagicMock(role="user")] * n_msgs
    else:
        manager.full_log = MagicMock()
        manager.full_log.__len__ = MagicMock(return_value=0)
        manager.full_log.__iter__ = MagicMock(return_value=iter([]))
    return manager


def _run_cmd(manager: MagicMock, args: str) -> None:
    """Dispatch a /snapshot command via handle_cmd."""
    list(handle_cmd(f"/snapshot {args}", manager))


# ── workspace_snapshot primitive tests ────────────────────────────────────────


class TestWorkspaceSnapshotPrimitives:
    def test_init_shadow_idempotent(self, workspace, isolated_state_dir):
        shadow1 = init_shadow(workspace)
        shadow2 = init_shadow(workspace)
        assert shadow1.git_dir == shadow2.git_dir
        assert shadow1.initialized()

    def test_snapshot_returns_sha(self, workspace, isolated_state_dir):
        shadow = init_shadow(workspace)
        sha = snapshot(shadow, label="test-snap")
        assert sha is not None
        assert len(sha) >= 7

    def test_list_snapshots_after_init(self, workspace, isolated_state_dir):
        shadow = init_shadow(workspace)
        entries = list_snapshots(shadow)
        # init_shadow takes one initial snapshot labelled "initial"
        assert len(entries) >= 1
        assert entries[0][1] == "initial"

    def test_restore_reverts_deletion(self, workspace, isolated_state_dir):
        shadow = init_shadow(workspace)
        sha = snapshot(shadow, label="before-delete")
        assert sha is not None

        (workspace / "hello.txt").unlink()
        assert not (workspace / "hello.txt").exists()

        ok = restore(shadow, sha)
        assert ok
        assert (workspace / "hello.txt").exists()


# ── /snapshot command tests ───────────────────────────────────────────────────


class TestSnapshotCommand:
    def test_registered(self):
        from gptme.commands.base import get_registered_commands

        assert "snapshot" in get_registered_commands()

    def test_list_no_workspace(self, tmp_path, capsys):
        manager = MagicMock()
        manager.workspace = None
        _run_cmd(manager, "list")
        out = capsys.readouterr().out
        assert "no workspace" in out.lower()

    def test_list_uninitialized_workspace(self, workspace, isolated_state_dir, capsys):
        """Snapshot command reports clearly when no snapshot history exists."""
        manager = _make_manager(workspace)
        # Shadow not initialized — workspace dir exists but no shadow repo
        mock_shadow = MagicMock(spec=Shadow)
        mock_shadow.initialized.return_value = False
        with patch(
            "gptme.commands.snapshot.Shadow.for_workspace", return_value=mock_shadow
        ):
            _run_cmd(manager, "list")
        out = capsys.readouterr().out
        assert "no snapshot history" in out.lower()

    def test_list_shows_entries(self, workspace, isolated_state_dir, capsys):
        shadow = init_shadow(workspace)
        snapshot(shadow, label="step-1")
        snapshot(shadow, label="step-2")

        manager = _make_manager(workspace)
        with patch("gptme.commands.snapshot.Shadow.for_workspace", return_value=shadow):
            _run_cmd(manager, "list")
        out = capsys.readouterr().out
        assert "step-1" in out or "step-2" in out

    def test_list_limit_flag(self, workspace, isolated_state_dir, capsys):
        shadow = init_shadow(workspace)
        for i in range(5):
            snapshot(shadow, label=f"snap-{i}")

        manager = _make_manager(workspace)
        with patch("gptme.commands.snapshot.Shadow.for_workspace", return_value=shadow):
            _run_cmd(manager, "list --limit 2")
        out = capsys.readouterr().out
        lines = [
            line
            for line in out.splitlines()
            if line.strip() and not line.startswith(("SHA", "-"))
        ]
        # At most 2 snapshot entries
        assert len(lines) <= 2

    def test_restore_missing_sha(self, workspace, isolated_state_dir, capsys):
        shadow = init_shadow(workspace)
        manager = _make_manager(workspace)
        with patch("gptme.commands.snapshot.Shadow.for_workspace", return_value=shadow):
            _run_cmd(manager, "restore deadbeefdeadbeef")
        out = capsys.readouterr().out
        assert "restore failed" in out.lower()

    def test_restore_valid_sha(self, workspace, isolated_state_dir, capsys):
        shadow = init_shadow(workspace)
        (workspace / "extra.txt").write_text("extra\n")
        sha = snapshot(shadow, label="with-extra")
        assert sha is not None

        (workspace / "extra.txt").unlink()
        assert not (workspace / "extra.txt").exists()

        manager = _make_manager(workspace)
        with patch("gptme.commands.snapshot.Shadow.for_workspace", return_value=shadow):
            _run_cmd(manager, f"restore {sha}")

        out = capsys.readouterr().out
        assert "restored" in out.lower()
        assert (workspace / "extra.txt").exists()

    def test_help_no_args(self, workspace, isolated_state_dir, capsys):
        manager = _make_manager(workspace)
        _run_cmd(manager, "")
        out = capsys.readouterr().out
        assert "Usage" in out

    def test_unknown_subcommand(self, workspace, isolated_state_dir, capsys):
        manager = _make_manager(workspace)
        _run_cmd(manager, "frobnitz")
        out = capsys.readouterr().out
        assert "unknown subcommand" in out.lower()

    def test_diff_no_changes(self, workspace, isolated_state_dir, capsys):
        shadow = init_shadow(workspace)
        sha = snapshot(shadow, label="current")
        assert sha is not None

        manager = _make_manager(workspace)
        with patch("gptme.commands.snapshot.Shadow.for_workspace", return_value=shadow):
            _run_cmd(manager, f"diff {sha}")
        out = capsys.readouterr().out
        # Either empty or explicit "no changes" message
        assert "no changes" in out.lower() or out.strip() == ""

    def test_restore_requires_one_arg(self, workspace, isolated_state_dir, capsys):
        manager = _make_manager(workspace)
        _run_cmd(manager, "restore")
        out = capsys.readouterr().out
        assert "restore requires" in out.lower()

    def test_diff_requires_one_arg(self, workspace, isolated_state_dir, capsys):
        manager = _make_manager(workspace)
        _run_cmd(manager, "diff")
        out = capsys.readouterr().out
        assert "diff requires" in out.lower()

    def test_create_explicit_snapshot(self, workspace, isolated_state_dir, capsys):
        """Agent can explicitly record a named snapshot before a risky attempt."""
        shadow = init_shadow(workspace)
        manager = _make_manager(workspace)
        with patch("gptme.commands.snapshot.Shadow.for_workspace", return_value=shadow):
            _run_cmd(manager, "create before-attempt")
        out = capsys.readouterr().out
        assert "snapshot recorded" in out.lower()
        assert "before-attempt" in out

    def test_create_keeps_every_word_of_the_label(self, workspace, isolated_state_dir):
        _run_cmd(_make_manager(workspace), "create before the risky rewrite")
        snapshots = list_snapshots(Shadow.for_workspace(workspace))
        assert any("before the risky rewrite" in str(s) for s in snapshots)

    def test_create_default_label(self, workspace, isolated_state_dir, capsys):
        """Create with no label uses 'manual' as default."""
        shadow = init_shadow(workspace)
        manager = _make_manager(workspace)
        with patch("gptme.commands.snapshot.Shadow.for_workspace", return_value=shadow):
            _run_cmd(manager, "create")
        out = capsys.readouterr().out
        assert "snapshot recorded" in out.lower()
        assert "manual" in out

    def test_create_no_workspace_prints_single_error(self, capsys):
        """Create without a workspace reports the error once."""
        manager = MagicMock()
        manager.workspace = None
        _run_cmd(manager, "create before-attempt")
        out = capsys.readouterr().out
        assert out.lower().count("no workspace configured") == 1

    def test_create_initializes_uninitialized_workspace(
        self, workspace, isolated_state_dir, capsys
    ):
        """First explicit create initializes the shadow without spurious warnings."""
        manager = _make_manager(workspace)
        _run_cmd(manager, "create before-attempt")
        out = capsys.readouterr().out
        assert "snapshot recorded" in out.lower()
        assert "no snapshot history" not in out.lower()

    def test_create_then_restore_roundtrip(self, workspace, isolated_state_dir, capsys):
        """Full tree-search round-trip: create snapshot, mutate, restore."""
        shadow = init_shadow(workspace)
        manager = _make_manager(workspace)

        # Step 1: record state before attempt
        with patch("gptme.commands.snapshot.Shadow.for_workspace", return_value=shadow):
            _run_cmd(manager, "create before-attempt")
        out = capsys.readouterr().out
        # Extract SHA from output like "Snapshot recorded: abc1234  (before-attempt)"
        match = re.search(r"Snapshot recorded:\s+(\S+)", out)
        sha = match.group(1) if match else None
        assert sha is not None, f"Could not extract SHA from: {out!r}"

        # Step 2: mutate workspace (simulate a failed attempt)
        (workspace / "bad_change.txt").write_text("oops\n")
        assert (workspace / "bad_change.txt").exists()

        # Step 3: restore to before-attempt
        with patch("gptme.commands.snapshot.Shadow.for_workspace", return_value=shadow):
            _run_cmd(manager, f"restore {sha}")
        capsys.readouterr()  # consume

        # Mutation should be gone
        assert not (workspace / "bad_change.txt").exists()


# ── conversation-summary tests ────────────────────────────────────────────────


class TestSnapshotConversationSummary:
    """Tests for the conversation-message summary embedded in snapshots."""

    def test_get_snapshot_n_msgs_absent(self, workspace, isolated_state_dir):
        """Old snapshots without n_msgs metadata return None."""
        shadow = init_shadow(workspace)
        sha = snapshot(shadow, label="no-meta")
        assert sha is not None
        assert get_snapshot_n_msgs(shadow, sha) is None

    def test_get_snapshot_n_msgs_present(self, workspace, isolated_state_dir):
        """Snapshots created with n_msgs embed and return the count."""
        shadow = init_shadow(workspace)
        sha = snapshot(shadow, label="with-meta", n_msgs=7)
        assert sha is not None
        assert get_snapshot_n_msgs(shadow, sha) == 7

    def test_diff_shows_conversation_summary(
        self, workspace, isolated_state_dir, capsys
    ):
        """diff output includes message count when n_msgs was stored at create time."""
        shadow = init_shadow(workspace)
        # Snapshot at 2 messages.
        sha = snapshot(shadow, label="checkpoint", n_msgs=2)
        assert sha is not None

        # Manager now has 5 messages; 3 added since snapshot (user, assistant, user).
        manager = MagicMock()
        manager.workspace = str(workspace)
        manager.full_log = [
            MagicMock(role="user"),
            MagicMock(role="assistant"),
            # --- snapshot boundary ---
            MagicMock(role="user"),
            MagicMock(role="assistant"),
            MagicMock(role="user"),
        ]

        with patch("gptme.commands.snapshot.Shadow.for_workspace", return_value=shadow):
            _run_cmd(manager, f"diff {sha}")
        out = capsys.readouterr().out
        assert "+3 messages" in out
        assert "assistant" in out
        assert "user" in out

    def test_diff_no_new_messages(self, workspace, isolated_state_dir, capsys):
        """diff with same message count shows no-new-messages line."""
        shadow = init_shadow(workspace)
        sha = snapshot(shadow, label="checkpoint", n_msgs=4)
        assert sha is not None

        manager = _make_manager(workspace, n_msgs=4)
        with patch("gptme.commands.snapshot.Shadow.for_workspace", return_value=shadow):
            _run_cmd(manager, f"diff {sha}")
        out = capsys.readouterr().out
        assert "no new messages" in out.lower()

    def test_diff_with_meta_and_clean_workspace_prints_no_changes(
        self, workspace, isolated_state_dir, capsys
    ):
        """diff should still say the workspace is clean when metadata is present."""
        shadow = init_shadow(workspace)
        sha = snapshot(shadow, label="checkpoint", n_msgs=4)
        assert sha is not None

        manager = _make_manager(workspace, n_msgs=4)
        with patch("gptme.commands.snapshot.Shadow.for_workspace", return_value=shadow):
            _run_cmd(manager, f"diff {sha}")
        out = capsys.readouterr().out
        assert "no changes between current workspace and snapshot" in out.lower()

    def test_diff_without_meta_skips_summary(
        self, workspace, isolated_state_dir, capsys
    ):
        """diff against a legacy snapshot (no n_msgs) shows no summary line."""
        shadow = init_shadow(workspace)
        sha = snapshot(shadow, label="legacy-no-meta")  # no n_msgs
        assert sha is not None

        manager = _make_manager(workspace, n_msgs=4)
        with patch("gptme.commands.snapshot.Shadow.for_workspace", return_value=shadow):
            _run_cmd(manager, f"diff {sha}")
        out = capsys.readouterr().out
        assert "messages" not in out.lower() or "no changes" in out.lower()

    def test_create_embeds_n_msgs(self, workspace, isolated_state_dir, capsys):
        """create command stores the current message count in the snapshot."""
        shadow = init_shadow(workspace)
        manager = _make_manager(workspace, n_msgs=6)

        with patch("gptme.commands.snapshot.Shadow.for_workspace", return_value=shadow):
            _run_cmd(manager, "create after-setup")
        out = capsys.readouterr().out
        match = re.search(r"Snapshot recorded:\s+(\S+)", out)
        assert match, f"No SHA in output: {out!r}"
        sha = match.group(1)

        # The embedded count should be recoverable.
        assert get_snapshot_n_msgs(shadow, sha) == 6


# ── prune tests ───────────────────────────────────────────────────────────────


class TestSnapshotPrune:
    """Tests that prune() preserves conversation metadata (n_msgs) after
    the retain-and-replay pass so /snapshot diff still shows the summary."""

    def test_prune_includes_n_msgs_in_commit_body(self, workspace, isolated_state_dir):
        """After pruning, metadata-bearing commits keep their n_msgs body line."""
        from gptme.workspace_snapshot import prune

        shadow = init_shadow(workspace)

        # Create a few snapshots, each with a distinct n_msgs.
        shas: list[str] = []
        for i in range(3):
            sha = snapshot(shadow, label=f"gen-{i}", n_msgs=10 + i)
            assert sha is not None
            shas.append(sha)

        # Prune to keep=2 and confirm each kept commit still carries its body.
        pruned = prune(shadow, keep=2)
        assert pruned > 0

        # The oldest (gen-0, n_msgs=10) should be gone; gen-1 and gen-2 survive.
        survivors = [sha for sha, _ in list_snapshots(shadow, limit=10)]
        # At least one snapshot should still have recoverable n_msgs metadata.
        preserved = any(
            get_snapshot_n_msgs(shadow, sha) is not None for sha in survivors
        )
        assert preserved, (
            "After prune, no surviving snapshot has n_msgs metadata — "
            "prune() dropped the commit body"
        )

    def test_prune_keep_entire_body_recovery(self, workspace, isolated_state_dir):
        """Full round-trip: create metadata snapshots, prune, recover n_msgs
        for the survivors via get_snapshot_n_msgs."""
        from gptme.workspace_snapshot import prune

        shadow = init_shadow(workspace)

        sha_before = snapshot(shadow, label="before-prune", n_msgs=42)
        assert sha_before is not None

        # Create enough additional snapshots to trigger pruning.
        for i in range(5):
            snapshot(shadow, label=f"filler-{i}", n_msgs=99)

        pruned = prune(shadow, keep=3)
        assert pruned > 0, "Expected some snapshots to be pruned"

        # The before-prune commit may or may not have survived,
        # but at least one survivor should still report n_msgs=42 or 99.
        survivors = [sha for sha, _ in list_snapshots(shadow, limit=10)]
        recovered = {sha: get_snapshot_n_msgs(shadow, sha) for sha in survivors}
        assert any(v in {42, 99} for v in recovered.values()), (
            f"After prune, no surviving snapshot recovered its original "
            f"n_msgs value. Recovered: {recovered!r}"
        )


class TestSnapshotPruneCommand:
    def test_prune_no_args_defaults_to_30_days(
        self, workspace, isolated_state_dir, capsys
    ):
        """Bare prune should apply the documented 30-day age window."""
        import time

        shadow = init_shadow(workspace)
        for i in range(4):
            (workspace / f"f{i}.txt").write_text(str(i))
            snapshot(shadow, label=f"snap-{i}")

        future = time.time() + 31 * 86400
        manager = _make_manager(workspace)
        with (
            patch("gptme.commands.snapshot.Shadow.for_workspace", return_value=shadow),
            patch("gptme.workspace_snapshot.time.time", return_value=future),
        ):
            _run_cmd(manager, "prune")
        out = capsys.readouterr().out
        assert "pruned" in out.lower()
        remaining = list_snapshots(shadow, limit=50)
        assert len(remaining) == 1

    def test_prune_no_op_when_all_recent(self, workspace, isolated_state_dir, capsys):
        """All snapshots are fresh — nothing pruned, reports 0."""
        shadow = init_shadow(workspace)
        snapshot(shadow, label="fresh")
        manager = _make_manager(workspace)
        with patch("gptme.commands.snapshot.Shadow.for_workspace", return_value=shadow):
            _run_cmd(manager, "prune --days 30")
        out = capsys.readouterr().out
        assert "no snapshots to prune" in out.lower()

    def test_prune_drops_old_snapshots(self, workspace, isolated_state_dir, capsys):
        """With mocked future time, old snapshots are removed."""
        import time

        shadow = init_shadow(workspace)
        for i in range(4):
            (workspace / f"f{i}.txt").write_text(str(i))
            snapshot(shadow, label=f"snap-{i}")

        future = time.time() + 31 * 86400
        manager = _make_manager(workspace)
        with (
            patch("gptme.commands.snapshot.Shadow.for_workspace", return_value=shadow),
            patch("gptme.workspace_snapshot.time.time", return_value=future),
        ):
            _run_cmd(manager, "prune --days 30")
        out = capsys.readouterr().out
        assert "pruned" in out.lower()
        remaining = list_snapshots(shadow, limit=50)
        assert len(remaining) == 1

    def test_prune_max_entries_flag(self, workspace, isolated_state_dir, capsys):
        """--max-entries keeps only K newest snapshots."""
        shadow = init_shadow(workspace)
        for i in range(8):
            (workspace / f"f{i}.txt").write_text(str(i))
            snapshot(shadow, label=f"snap-{i}")

        manager = _make_manager(workspace)
        with patch("gptme.commands.snapshot.Shadow.for_workspace", return_value=shadow):
            _run_cmd(manager, "prune --days 3650 --max-entries 3")
        out = capsys.readouterr().out
        assert "pruned" in out.lower()
        remaining = list_snapshots(shadow, limit=50)
        assert len(remaining) == 3

    def test_prune_max_entries_without_days_skips_age_prune(
        self, workspace, isolated_state_dir, capsys
    ):
        """--max-entries alone should not implicitly trigger age pruning."""
        import time

        shadow = init_shadow(workspace)
        for i in range(8):
            (workspace / f"f{i}.txt").write_text(str(i))
            snapshot(shadow, label=f"snap-{i}")

        future = time.time() + 31 * 86400
        manager = _make_manager(workspace)
        with (
            patch("gptme.commands.snapshot.Shadow.for_workspace", return_value=shadow),
            patch("gptme.workspace_snapshot.time.time", return_value=future),
        ):
            _run_cmd(manager, "prune --max-entries 3")
        out = capsys.readouterr().out
        assert "pruned" in out.lower()
        remaining = list_snapshots(shadow, limit=50)
        assert len(remaining) == 3
        assert [label for _, label in remaining] == ["snap-7", "snap-6", "snap-5"]

    def test_prune_unknown_arg(self, workspace, isolated_state_dir, capsys):
        manager = _make_manager(workspace)
        _run_cmd(manager, "prune --invalid-flag")
        out = capsys.readouterr().out
        assert "unknown argument" in out.lower()

    def test_prune_days_missing_value(self, workspace, isolated_state_dir, capsys):
        manager = _make_manager(workspace)
        _run_cmd(manager, "prune --days")
        out = capsys.readouterr().out
        assert "--days requires a value" in out.lower()

    def test_prune_days_non_integer(self, workspace, isolated_state_dir, capsys):
        manager = _make_manager(workspace)
        _run_cmd(manager, "prune --days abc")
        out = capsys.readouterr().out
        assert "--days must be an integer" in out.lower()

    @pytest.mark.parametrize("value", ["0", "-1"])
    def test_prune_days_requires_positive_integer(
        self, workspace, isolated_state_dir, capsys, value
    ):
        manager = _make_manager(workspace)
        _run_cmd(manager, f"prune --days {value}")
        out = capsys.readouterr().out
        assert "--days must be a positive integer" in out.lower()

    @pytest.mark.parametrize("value", ["0", "-1"])
    def test_prune_max_entries_requires_positive_integer(
        self, workspace, isolated_state_dir, capsys, value
    ):
        manager = _make_manager(workspace)
        _run_cmd(manager, f"prune --max-entries {value}")
        out = capsys.readouterr().out
        assert "--max-entries must be a positive integer" in out.lower()

    def test_prune_dry_run_skips_deletion_by_count(
        self, workspace, isolated_state_dir, capsys
    ):
        """--dry-run reports what would be pruned without removing anything."""
        shadow = init_shadow(workspace)
        for i in range(5):
            (workspace / f"f{i}.txt").write_text(str(i))
            snapshot(shadow, label=f"snap-{i}")

        before = list_snapshots(shadow, limit=50)
        manager = _make_manager(workspace)
        with patch("gptme.commands.snapshot.Shadow.for_workspace", return_value=shadow):
            _run_cmd(manager, "prune --max-entries 3 --dry-run")
        out = capsys.readouterr().out
        assert "would prune" in out.lower()
        # Nothing should have been deleted.
        after = list_snapshots(shadow, limit=50)
        assert len(after) == len(before)

    def test_prune_dry_run_default_age_applied(
        self, workspace, isolated_state_dir, capsys
    ):
        """--dry-run alone previews the default 30-day prune, not a no-op."""
        import time

        shadow = init_shadow(workspace)
        for i in range(3):
            (workspace / f"f{i}.txt").write_text(str(i))
            snapshot(shadow, label=f"snap-{i}")

        future = time.time() + 31 * 86400
        before = list_snapshots(shadow, limit=50)
        manager = _make_manager(workspace)
        with (
            patch("gptme.commands.snapshot.Shadow.for_workspace", return_value=shadow),
            patch("gptme.workspace_snapshot.time.time", return_value=future),
        ):
            _run_cmd(manager, "prune --dry-run")
        out = capsys.readouterr().out
        assert "would prune" in out.lower()
        after = list_snapshots(shadow, limit=50)
        assert len(after) == len(before)

    def test_prune_dry_run_short_flag_skips_deletion_by_age(
        self, workspace, isolated_state_dir, capsys
    ):
        """-n mirrors --dry-run for age-based prune previews."""
        import time

        shadow = init_shadow(workspace)
        for i in range(3):
            (workspace / f"f{i}.txt").write_text(str(i))
            snapshot(shadow, label=f"snap-{i}")

        future = time.time() + 31 * 86400
        before = list_snapshots(shadow, limit=50)
        manager = _make_manager(workspace)
        with (
            patch("gptme.commands.snapshot.Shadow.for_workspace", return_value=shadow),
            patch("gptme.workspace_snapshot.time.time", return_value=future),
        ):
            _run_cmd(manager, "prune -n --days 30")
        out = capsys.readouterr().out
        assert "would prune" in out.lower()
        after = list_snapshots(shadow, limit=50)
        assert len(after) == len(before)


# ── repositories inside the workspace ─────────────────────────────────────────


def _git_init(path: Path) -> None:
    subprocess.run(["git", "init", "-q", str(path)], check=True)


def _first_commit(repo: Path) -> None:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run(
        ["git", *identity, "commit", "-q", "--allow-empty", "--no-verify"]
        + ["--no-gpg-sign", "-m", "x"],
        cwd=repo,
        check=True,
    )


class TestNestedRepositories:
    def test_files_of_a_repository_without_commits_are_saved(
        self, workspace, isolated_state_dir, capsys
    ):
        """``git init new-project`` used to make every snapshot and restore fail."""
        manager = _make_manager(workspace)
        for name in ("caf\u00e9 app", "empty"):
            _git_init(workspace / name)
        code = workspace / "caf\u00e9 app" / "main.py"
        code.write_text("v1\n")

        _run_cmd(manager, "create before")
        assert "Snapshot recorded" in capsys.readouterr().out
        sha = list_snapshots(Shadow.for_workspace(workspace))[0][0]
        code.write_text("v2\n")
        (workspace / "hello.txt").write_text("changed\n")

        _run_cmd(manager, f"restore {sha}")
        assert "Restored" in capsys.readouterr().out
        assert code.read_text() == "v1\n"
        assert (workspace / "hello.txt").read_text() == "hello\n"
        assert (workspace / "empty" / ".git").is_dir()
        assert not list(workspace.rglob("*placeholder*"))

    def test_auto_snapshot_covers_a_new_repository(self, workspace, isolated_state_dir):
        _git_init(workspace / "app")
        (workspace / "app" / "main.py").write_text("v1\n")
        shadow = init_shadow(workspace)
        before = tree_hash(shadow)
        (workspace / "app" / "main.py").write_text("v2\n")
        assert before is not None
        assert tree_hash(shadow) != before

    def test_a_saved_repository_stays_saved_after_its_first_commit(
        self, workspace, isolated_state_dir
    ):
        _git_init(workspace / "app")
        code = workspace / "app" / "main.py"
        code.write_text("v1\n")
        shadow = init_shadow(workspace)
        _first_commit(workspace / "app")
        code.write_text("v2\n")
        sha = snapshot(shadow)
        assert sha is not None
        assert shadow.separate_repos() == []
        code.write_text("v3\n")
        assert restore(shadow, sha)
        assert code.read_text() == "v2\n"

    def test_names_a_repository_whose_files_are_not_saved(
        self, workspace, isolated_state_dir, capsys
    ):
        _git_init(workspace / "app")
        _first_commit(workspace / "app")
        manager = _make_manager(workspace)
        _run_cmd(manager, "create")
        out = capsys.readouterr().out
        assert "Not part of snapshots" in out
        assert out.rstrip().endswith("app")

    def test_names_a_repository_with_a_name_git_prints_as_raw_bytes(
        self, workspace, isolated_state_dir, capsys
    ):
        """A gitlink name that is not UTF-8 used to raise ``UnicodeDecodeError``."""
        # A lone surrogate encodes back to the raw bytes git prints, 0xe9 alone.
        name = "caf\udce9"
        _git_init(workspace / name)
        _first_commit(workspace / name)
        shadow = init_shadow(workspace)
        snapshot(shadow)

        assert "caf\\xe9" in shadow.separate_repos()

        _run_cmd(_make_manager(workspace), "create")
        out = capsys.readouterr().out
        assert "Not part of snapshots" in out
        assert "caf\\xe9" in out


def test_list_shows_the_label_alone(workspace, isolated_state_dir, capsys):
    shadow = init_shadow(workspace)
    snapshot(shadow, label="first", n_msgs=3)
    _run_cmd(_make_manager(workspace), "list")
    out = capsys.readouterr().out
    assert "first" in out
    assert "n_msgs" not in out


def test_diff_shows_new_files(workspace, isolated_state_dir, capsys):
    init_shadow(workspace)
    sha = list_snapshots(Shadow.for_workspace(workspace))[0][0]
    (workspace / "new.py").write_text("x = 1\n")
    _run_cmd(_make_manager(workspace), f"diff {sha}")
    assert "+x = 1" in capsys.readouterr().out


def test_restore_of_an_unknown_id_records_nothing(workspace, isolated_state_dir):
    shadow = init_shadow(workspace)
    before = list_snapshots(shadow)
    assert not restore(shadow, "nosuch")
    assert list_snapshots(shadow) == before


# Windows has no geteuid, and it does not refuse reads of a mode-0000 file either.
_UNREADABLE_IS_UNREADABLE = pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0,
    reason="root reads a mode-0000 file, so git does not fail",
)


@_UNREADABLE_IS_UNREADABLE
def test_unreadable_file_fails_the_snapshot_instead_of_escaping(
    workspace, isolated_state_dir, caplog
):
    """``git add -A`` used to raise ``CalledProcessError`` out of ``snapshot``.

    The error names no repository without commits, so ``stage_all`` has nothing
    to seed and re-raises. The caller logs it and records no snapshot.
    """
    shadow = init_shadow(workspace)
    unreadable = workspace / "secret.txt"
    unreadable.write_text("nope\n")
    unreadable.chmod(0o000)
    try:
        with caplog.at_level(logging.WARNING, logger="gptme.workspace_snapshot"):
            assert snapshot(shadow) is None
    finally:
        unreadable.chmod(0o644)
    assert "cannot read the workspace" in caplog.text


@_UNREADABLE_IS_UNREADABLE
def test_failed_staging_leaves_no_placeholder_behind(workspace, isolated_state_dir):
    shadow = init_shadow(workspace)
    before = shadow.run("ls-files").stdout
    _git_init(workspace / "app")
    unreadable = workspace / "secret.txt"
    unreadable.write_text("nope\n")
    unreadable.chmod(0o000)
    try:
        # Git names the repository first, and the unreadable file on the retry.
        with pytest.raises(subprocess.CalledProcessError) as exc:
            shadow.stage_all()
    finally:
        unreadable.chmod(0o644)
    assert "secret.txt" in exc.value.stderr
    assert shadow.run("ls-files").stdout == before


@_UNREADABLE_IS_UNREADABLE
def test_diff_reports_a_workspace_it_cannot_read(workspace, isolated_state_dir, capsys):
    """The ``/snapshot diff`` staging error is printed, not raised."""
    shadow = init_shadow(workspace)
    sha = list_snapshots(shadow)[0][0]
    unreadable = workspace / "secret.txt"
    unreadable.write_text("nope\n")
    unreadable.chmod(0o000)
    try:
        _run_cmd(_make_manager(workspace), f"diff {sha}")
    finally:
        unreadable.chmod(0o644)
    assert "diff failed" in capsys.readouterr().out


def test_restore_says_what_it_removed_and_how_to_undo_it(
    workspace, isolated_state_dir, capsys
):
    sha = snapshot(init_shadow(workspace), label="before")
    (workspace / "new.txt").write_text("made after\n")
    manager = _make_manager(workspace)

    _run_cmd(manager, f"restore {sha}")
    out = capsys.readouterr().out
    assert not (workspace / "new.txt").exists()
    assert "no such file: new.txt\n" in out
    undo = out.split("To undo this: /snapshot restore ")[1].split()[0]

    _run_cmd(manager, f"restore {undo}")
    assert (workspace / "new.txt").read_text() == "made after\n"
    assert "Removed" not in capsys.readouterr().out


def test_restore_keeps_a_file_that_was_ignored_then(
    workspace, isolated_state_dir, capsys
):
    """It existed all along, but the snapshot could not know that."""
    (workspace / ".gitignore").write_text("*.db\nlogs/\n")
    names = ["data.db", "a [1].db", "sub/x.db", "logs/a.log", "sub/logs/b/c.log"]
    for name in names:
        (workspace / name).parent.mkdir(parents=True, exist_ok=True)
        (workspace / name).write_text("rows\n")
    sha = snapshot(init_shadow(workspace), label="before")
    (workspace / ".gitignore").write_text("")

    _run_cmd(_make_manager(workspace), f"restore {sha}")
    assert (workspace / ".gitignore").read_text() == "*.db\nlogs/\n"
    for name in names:
        assert (workspace / name).read_text() == "rows\n"
    assert "Removed" not in capsys.readouterr().out


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no * in a file name")
@pytest.mark.parametrize("now", ["file", "folder", "link"])
def test_restore_can_bring_back_an_ignored_file_it_overwrote(
    workspace, isolated_state_dir, now
):
    """A restore replaced an ignored file without saving it anywhere."""
    shadow = init_shadow(workspace)
    old = workspace / "conf" / "*.env"  # also a pathspec, if taken as one
    old.parent.mkdir()
    old.write_text("old\n")
    sha = snapshot(shadow, label="before it was ignored")
    assert sha
    old.unlink()
    old.parent.rmdir()
    (workspace / ".gitignore").write_text("conf\n")
    snapshot(shadow, label="without it")
    conf = workspace / "conf"
    if now == "folder":
        conf.mkdir()
        old.write_text("new\n")
        (conf / "other.env").write_text("stays\n")
    elif now == "file":
        conf.write_text("new\n")
    else:
        conf.symlink_to("hello.txt")

    assert restore(shadow, sha)
    assert old.read_text() == "old\n"

    assert restore(shadow, list_snapshots(shadow)[0][0])
    if now == "folder":
        assert old.read_text() == "new\n"
        assert (conf / "other.env").read_text() == "stays\n"
    elif now == "file":
        assert conf.read_text() == "new\n"
    else:
        assert conf.is_symlink()


@pytest.mark.parametrize("unsaved", ["node_modules/big.js", "nested/.git"])
def test_restore_refuses_to_replace_a_folder_it_cannot_save(
    workspace, isolated_state_dir, unsaved
):
    shadow = init_shadow(workspace)
    (workspace / "app").write_text("a file\n")
    sha = snapshot(shadow, label="before")
    assert sha
    (workspace / "app").unlink()
    (workspace / ".gitignore").write_text("app\n")
    path = workspace / "app" / unsaved
    path.parent.mkdir(parents=True)
    if path.name == ".git":
        subprocess.run(["git", "init", "-q", str(path.parent)], check=True)
    else:
        path.write_text("x\n")

    assert restore(shadow, sha) is None
    assert path.exists()


def test_restore_names_the_undo_when_it_cannot_list_what_it_removed(
    workspace, isolated_state_dir, capsys
):
    sha = snapshot(init_shadow(workspace), label="before")
    error = subprocess.CalledProcessError(128, "git")
    with patch("gptme.workspace_snapshot.Shadow.removed_since", side_effect=error):
        _run_cmd(_make_manager(workspace), f"restore {sha}")
    assert "To undo this: /snapshot restore " in capsys.readouterr().out


@pytest.mark.parametrize("fails", ["commit", "read-tree"])
def test_a_failed_restore_does_not_make_later_snapshots_save_ignored_files(
    workspace, isolated_state_dir, monkeypatch, fails
):
    shadow = init_shadow(workspace)
    (workspace / "local.cfg").write_text("old\n")
    sha = snapshot(shadow, label="before it was ignored")
    assert sha
    (workspace / "local.cfg").unlink()
    (workspace / ".gitignore").write_text("local.cfg\n")
    snapshot(shadow, label="without it")
    (workspace / "local.cfg").write_text("new\n")

    real_run = type(shadow).run

    def run(self, *args, **kwargs):
        if args[0] == fails:
            return subprocess.CompletedProcess(args, 1, "", "no space left")
        return real_run(self, *args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(type(shadow), "run", run)
        assert restore(shadow, sha) is None
    assert (workspace / "local.cfg").read_text() == "new\n"

    later = snapshot(shadow, label="later")
    assert later
    assert "local.cfg" not in shadow.run("ls-tree", "-r", "--name-only", later).stdout


def test_undoing_a_restore_does_not_make_later_snapshots_save_ignored_files(
    workspace, isolated_state_dir
):
    shadow = init_shadow(workspace)
    (workspace / "local.cfg").write_text("old\n")
    sha = snapshot(shadow, label="before it was ignored")
    assert sha
    (workspace / "local.cfg").unlink()
    (workspace / ".gitignore").write_text("local.cfg\n")
    snapshot(shadow, label="without it")
    (workspace / "local.cfg").write_text("new\n")

    undo = restore(shadow, sha)
    assert undo
    assert restore(shadow, undo)
    assert (workspace / "local.cfg").read_text() == "new\n"

    later = snapshot(shadow, label="later")
    assert later
    assert "local.cfg" not in shadow.run("ls-tree", "-r", "--name-only", later).stdout


def test_a_restore_that_cannot_put_ignored_files_back_still_unstages_them(
    workspace, isolated_state_dir, monkeypatch
):
    shadow = init_shadow(workspace)
    (workspace / "local.cfg").write_text("old\n")
    sha = snapshot(shadow, label="before it was ignored")
    assert sha
    (workspace / "local.cfg").unlink()
    (workspace / ".gitignore").write_text("local.cfg\n")
    snapshot(shadow, label="without it")
    (workspace / "local.cfg").write_text("new\n")

    undo = restore(shadow, sha)
    assert undo

    def fail(self, *args, **kwargs):
        raise subprocess.CalledProcessError(128, "git", stderr="unsupported")

    with monkeypatch.context() as patched:
        patched.setattr(type(shadow), "keep_ignored", fail)
        assert restore(shadow, undo)

    later = snapshot(shadow, label="later")
    assert later
    assert "local.cfg" not in shadow.run("ls-tree", "-r", "--name-only", later).stdout


def test_restore_names_a_file_that_the_snapshot_replaced_with_a_folder(
    workspace, isolated_state_dir, capsys
):
    shadow = init_shadow(workspace)
    (workspace / "x").mkdir()
    (workspace / "x" / "y").write_text("in a folder\n")
    sha = snapshot(shadow, label="folder")
    assert sha
    (workspace / "x" / "y").unlink()
    (workspace / "x").rmdir()
    (workspace / "x").write_text("a file\n")

    _run_cmd(_make_manager(workspace), f"restore {sha}")

    assert (workspace / "x" / "y").is_file()
    assert "Removed, as the snapshot has no such file: x" in capsys.readouterr().out


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no CR in a file name")
def test_restore_keeps_an_ignored_file_with_a_carriage_return_in_its_name(
    workspace, isolated_state_dir
):
    shadow = init_shadow(workspace)
    name = "local\rcfg"
    (workspace / name).write_text("old\n")
    sha = snapshot(shadow, label="before it was ignored")
    assert sha
    (workspace / name).unlink()
    (workspace / ".gitignore").write_text("local?cfg\n")
    snapshot(shadow, label="without it")
    (workspace / name).write_text("new\n")

    undo = restore(shadow, sha)
    assert undo
    assert (workspace / name).read_text() == "old\n"

    assert restore(shadow, undo)
    assert (workspace / name).read_text() == "new\n"


def test_restore_checks_many_folders_in_the_way_in_batches(
    workspace, isolated_state_dir, monkeypatch
):
    shadow = init_shadow(workspace)
    folders = [f"dir{i:04}" for i in range(450)]
    for folder in folders:
        (workspace / folder).write_text("a file\n")
    sha = snapshot(shadow, label="files")
    assert sha
    for folder in folders:
        (workspace / folder).unlink()
        (workspace / folder).mkdir()
        (workspace / folder / "f").write_text("inside\n")

    real_run = type(shadow).run
    sizes: list[int] = []

    def run(self, *args, **kwargs):
        if "ls-files" in args:
            sizes.append(len(args))
        return real_run(self, *args, **kwargs)

    monkeypatch.setattr(type(shadow), "run", run)
    assert restore(shadow, sha)
    assert all((workspace / folder).is_file() for folder in folders[::50])
    assert sizes and max(sizes) < 250


def test_restore_keeps_saving_a_file_that_was_tracked_before_it_was_ignored(
    workspace, isolated_state_dir
):
    shadow = init_shadow(workspace)
    (workspace / "local.cfg").write_text("one\n")
    snapshot(shadow, label="tracked")
    (workspace / ".gitignore").write_text("local.cfg\n")
    sha = snapshot(shadow, label="ignored now, but saved as before")
    assert sha
    (workspace / "local.cfg").write_text("two\n")

    assert restore(shadow, sha)
    (workspace / "local.cfg").write_text("three\n")

    later = snapshot(shadow, label="later")
    assert later
    assert "local.cfg" in shadow.run("ls-tree", "-r", "--name-only", later).stdout


def test_restore_keeps_saving_a_tracked_ignored_file_of_the_snapshot(
    workspace, isolated_state_dir
):
    shadow = init_shadow(workspace)
    (workspace / "local.cfg").write_text("one\n")
    snapshot(shadow, label="tracked")
    (workspace / ".gitignore").write_text("local.cfg\n")
    sha = snapshot(shadow, label="ignored now, but saved as before")
    assert sha
    (workspace / "local.cfg").unlink()
    assert snapshot(shadow, label="deleted")
    (workspace / "local.cfg").write_text("two\n")

    assert restore(shadow, sha)
    (workspace / "local.cfg").write_text("three\n")

    later = snapshot(shadow, label="later")
    assert later
    assert "local.cfg" in shadow.run("ls-tree", "-r", "--name-only", later).stdout


@pytest.mark.parametrize(
    ("attributes", "autocrlf"),
    [
        (None, "true"),  # what Git for Windows sets
        (None, "input"),
        ("* text=auto\n", "false"),
        ("* text eol=crlf\n", "false"),
        ("* ident\n", "false"),
        # Not valid UTF-16, so git refused to read the workspace at all.
        ("*.txt working-tree-encoding=UTF-16\n", "false"),
        # Like nbstripout: cleans on the way in and can't bring it back.
        ("*.txt filter=strip\n", "false"),
    ],
)
def test_restore_and_its_undo_give_back_the_exact_bytes(
    workspace, isolated_state_dir, monkeypatch, attributes, autocrlf
):
    """The user's line-ending, encoding and filter rules don't apply to snapshots."""
    monkeypatch.setenv("GIT_CONFIG_COUNT", "2")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "core.autocrlf")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", autocrlf)
    monkeypatch.setenv("GIT_CONFIG_KEY_1", "filter.strip.clean")
    monkeypatch.setenv("GIT_CONFIG_VALUE_1", "git stripspace")
    if attributes:
        (workspace / ".gitattributes").write_bytes(attributes.encode())
    saved = {
        "run.sh": b"#!/bin/sh\necho one\n",
        "run.bat": b"@echo one\r\n",
        "mixed.txt": b"one\r\ntwo\n",
        "version.c": b"$Id: mine $\n",
    }
    later = {
        name: data.replace(b"one", b"1").replace(b"mine", b"my")
        for name, data in saved.items()
    }

    def write(files: dict[str, bytes]) -> None:
        for name, data in files.items():
            (workspace / name).write_bytes(data)

    def read() -> dict[str, bytes]:
        return {name: (workspace / name).read_bytes() for name in saved}

    write(saved)
    shadow = init_shadow(workspace)
    sha = snapshot(shadow, "before")
    assert sha is not None
    write(later)

    undo = restore(shadow, sha)
    assert undo is not None
    assert read() == saved
    assert restore(shadow, undo) is not None
    assert read() == later
