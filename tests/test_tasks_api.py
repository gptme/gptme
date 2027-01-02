"""Tests for the tasks API module (gptme/server/tasks_api.py).

Tests the pure data logic (Task, status progression, save/load)
and the Flask API endpoints for task management.
"""

import errno
import json
import os
import subprocess
from dataclasses import asdict
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from gptme.server.session_models import SessionManager
from gptme.server.tasks_api import (
    Task,
    TaskStatus,
    _find_git_workspace,
    _last_tool_in,
    determine_task_status,
    get_git_status,
    is_status_progression,
    list_tasks,
    load_task,
    save_task,
)

# ── Task dataclass ──────────────────────────────────────────────────


class TestTaskDataclass:
    """Tests for the Task dataclass."""

    def test_create_minimal(self):
        task = Task(
            id="task-1",
            content="Fix the bug",
            created_at="2026-01-01T00:00:00Z",
            status="pending",
            target_type="stdout",
        )
        assert task.id == "task-1"
        assert task.content == "Fix the bug"
        assert task.status == "pending"
        assert task.target_type == "stdout"
        assert task.conversation_ids == []
        assert task.metadata == {}
        assert task.archived is False
        assert task.target_repo is None

    def test_create_full(self):
        task = Task(
            id="task-2",
            content="Create PR",
            created_at="2026-01-01T00:00:00Z",
            status="active",
            target_type="pr",
            target_repo="owner/repo",
            conversation_ids=["conv-1", "conv-2"],
            metadata={"priority": "high"},
            archived=False,
        )
        assert task.target_repo == "owner/repo"
        assert len(task.conversation_ids) == 2
        assert task.metadata["priority"] == "high"

    def test_asdict_roundtrip(self):
        task = Task(
            id="task-3",
            content="Test roundtrip",
            created_at="2026-01-01T00:00:00Z",
            status="pending",
            target_type="stdout",
            metadata={"key": "value"},
        )
        data = asdict(task)
        restored = Task(**data)
        assert restored.id == task.id
        assert restored.content == task.content
        assert restored.metadata == task.metadata


# ── is_status_progression ───────────────────────────────────────────


class TestIsStatusProgression:
    """Tests for status transition validation."""

    def test_pending_to_active(self):
        assert is_status_progression("pending", "active")

    def test_pending_to_completed(self):
        assert is_status_progression("pending", "completed")

    def test_pending_to_failed(self):
        assert is_status_progression("pending", "failed")

    def test_active_to_completed(self):
        assert is_status_progression("active", "completed")

    def test_active_to_failed(self):
        assert is_status_progression("active", "failed")

    def test_active_to_pending(self):
        assert is_status_progression("active", "pending")

    def test_completed_no_regression(self):
        assert not is_status_progression("completed", "pending")
        assert not is_status_progression("completed", "active")
        assert not is_status_progression("completed", "failed")

    def test_failed_to_pending_retry(self):
        assert is_status_progression("failed", "pending")

    def test_failed_no_other_progression(self):
        assert not is_status_progression("failed", "active")
        assert not is_status_progression("failed", "completed")

    def test_same_status_not_progression(self):
        assert not is_status_progression("pending", "pending")
        assert not is_status_progression("active", "active")
        assert not is_status_progression("completed", "completed")
        assert not is_status_progression("failed", "failed")

    def test_unknown_status_returns_false(self):
        assert not is_status_progression("unknown", "active")  # type: ignore[arg-type]
        assert not is_status_progression("pending", "unknown")  # type: ignore[arg-type]


# ── determine_task_status ───────────────────────────────────────────


class TestDetermineTaskStatus:
    """Tests for git-info-based task status determination."""

    def _make_task(self, status: "TaskStatus" = "pending") -> Task:
        return Task(
            id="task-test",
            content="Test task",
            created_at="2026-01-01T00:00:00Z",
            status=status,
            target_type="pr",
        )

    def test_pr_merged(self):
        task = self._make_task()
        git_info = {"pr_status": "MERGED", "pr_merged": True}
        assert determine_task_status(task, git_info) == "completed"

    def test_pr_merged_via_status_only(self):
        task = self._make_task()
        git_info = {"pr_status": "MERGED", "pr_merged": False}
        assert determine_task_status(task, git_info) == "completed"

    def test_pr_closed_without_merge(self):
        task = self._make_task()
        git_info = {"pr_status": "CLOSED", "pr_merged": False}
        assert determine_task_status(task, git_info) == "failed"

    def test_pr_open(self):
        task = self._make_task()
        git_info = {"pr_status": "OPEN", "pr_merged": False}
        assert determine_task_status(task, git_info) == "pending"

    @pytest.mark.parametrize("pr_status", ["MERGED", "CLOSED"])
    def test_pr_closed_before_the_task_is_not_its_result(self, pr_status):
        """A chosen checkout may sit on a branch whose PR is long over."""
        task = self._make_task()
        git_info = {"pr_status": pr_status, "pr_merged": pr_status == "MERGED"}
        before = {**git_info, "pr_closed_at": "2020-01-01T00:00:00Z"}
        after = {**git_info, "pr_closed_at": "2099-01-01T00:00:00Z"}
        assert determine_task_status(task, before) == "pending"
        assert determine_task_status(task, after) != "pending"

    @pytest.mark.parametrize("pr_status", ["MERGED", "CLOSED"])
    def test_task_stored_without_a_timezone(self, pr_status):
        """Tasks made before created_at carried a timezone still get their PR result."""
        task = self._make_task()
        task.created_at = "2026-01-01T00:00:00.123456"
        git_info = {"pr_status": pr_status, "pr_merged": pr_status == "MERGED"}
        before = {**git_info, "pr_closed_at": "2020-01-01T00:00:00Z"}
        after = {**git_info, "pr_closed_at": "2099-01-01T00:00:00Z"}
        assert determine_task_status(task, before) == "pending"
        assert determine_task_status(task, after) == (
            "completed" if pr_status == "MERGED" else "failed"
        )

    def test_has_commits_no_pr(self):
        task = self._make_task()
        git_info = {"recent_commits": ["abc123 fix: something"]}
        assert determine_task_status(task, git_info) == "pending"

    def test_has_files_changed_no_pr(self):
        task = self._make_task()
        git_info = {"diff_stats": {"files_changed": 3}}
        assert determine_task_status(task, git_info) == "pending"

    def test_no_git_info(self):
        task = self._make_task()
        assert determine_task_status(task, None) == "pending"

    def test_empty_git_info(self):
        task = self._make_task()
        assert determine_task_status(task, {}) == "pending"

    def test_git_info_no_commits_no_pr(self):
        task = self._make_task()
        git_info = {
            "recent_commits": [],
            "diff_stats": {"files_changed": 0},
        }
        assert determine_task_status(task, git_info) == "pending"

    def test_preserves_status_on_error(self):
        task = self._make_task("active")
        # Pass malformed data: diff_stats=None causes AttributeError when
        # the function calls None.get("files_changed", 0), triggering the
        # except branch which returns task.status unchanged.
        result = determine_task_status(task, {"diff_stats": None})
        assert result == "active"  # Returns current task status on error


# ── _find_git_workspace ─────────────────────────────────────────────


class TestFindGitWorkspace:
    """Tests for git workspace discovery."""

    def test_no_target_repo(self, tmp_path: Path):
        task = Task(
            id="t1",
            content="test",
            created_at="2026-01-01T00:00:00Z",
            status="pending",
            target_type="stdout",
        )
        mock_manager = type("M", (), {"workspace": tmp_path})()
        assert _find_git_workspace(task, mock_manager) == tmp_path

    def test_target_repo_with_matching_subdir(self, tmp_path: Path):
        # Create a fake repo subdir with .git
        repo_dir = tmp_path / "repo-name"
        repo_dir.mkdir()
        (repo_dir / ".git").mkdir()

        task = Task(
            id="t2",
            content="test",
            created_at="2026-01-01T00:00:00Z",
            status="pending",
            target_type="pr",
            target_repo="owner/repo-name",
        )
        mock_manager = type("M", (), {"workspace": tmp_path})()
        assert _find_git_workspace(task, mock_manager) == repo_dir

    def test_target_repo_no_matching_subdir(self, tmp_path: Path):
        task = Task(
            id="t3",
            content="test",
            created_at="2026-01-01T00:00:00Z",
            status="pending",
            target_type="pr",
            target_repo="owner/nonexistent",
        )
        mock_manager = type("M", (), {"workspace": tmp_path})()
        # Falls back to workspace root
        assert _find_git_workspace(task, mock_manager) == tmp_path

    def test_target_repo_subdir_exists_but_no_git(self, tmp_path: Path):
        # Directory exists but no .git
        repo_dir = tmp_path / "repo-name"
        repo_dir.mkdir()

        task = Task(
            id="t4",
            content="test",
            created_at="2026-01-01T00:00:00Z",
            status="pending",
            target_type="pr",
            target_repo="owner/repo-name",
        )
        mock_manager = type("M", (), {"workspace": tmp_path})()
        # Falls back to workspace root since no .git
        assert _find_git_workspace(task, mock_manager) == tmp_path

    def test_target_repo_no_slash(self, tmp_path: Path):
        task = Task(
            id="t5",
            content="test",
            created_at="2026-01-01T00:00:00Z",
            status="pending",
            target_type="pr",
            target_repo="just-repo-name",
        )
        mock_manager = type("M", (), {"workspace": tmp_path})()
        # No slash means the condition is skipped
        assert _find_git_workspace(task, mock_manager) == tmp_path


# ── save_task / load_task / list_tasks ──────────────────────────────


class TestTaskPersistence:
    """Tests for task save/load/list operations."""

    def test_save_and_load(self, tmp_path: Path):
        with patch("gptme.server.tasks_api.get_tasks_dir", return_value=tmp_path):
            task = Task(
                id="persist-1",
                content="Test persistence",
                created_at="2026-01-01T00:00:00Z",
                status="active",
                target_type="stdout",
                metadata={"key": "value"},
            )
            save_task(task)

            loaded = load_task("persist-1")
            assert loaded is not None
            assert loaded.id == "persist-1"
            assert loaded.content == "Test persistence"
            assert loaded.status == "active"
            assert loaded.metadata == {"key": "value"}

    def test_load_nonexistent(self, tmp_path: Path):
        with patch("gptme.server.tasks_api.get_tasks_dir", return_value=tmp_path):
            assert load_task("nonexistent") is None

    def test_save_creates_directory(self, tmp_path: Path):
        tasks_dir = tmp_path / "tasks"
        with patch("gptme.server.tasks_api.get_tasks_dir", return_value=tasks_dir):
            task = Task(
                id="mkdir-test",
                content="Test",
                created_at="2026-01-01T00:00:00Z",
                status="pending",
                target_type="stdout",
            )
            save_task(task)
            assert tasks_dir.exists()
            assert (tasks_dir / "mkdir-test.json").exists()

    def test_save_overwrites(self, tmp_path: Path):
        with patch("gptme.server.tasks_api.get_tasks_dir", return_value=tmp_path):
            task = Task(
                id="overwrite-test",
                content="Original",
                created_at="2026-01-01T00:00:00Z",
                status="pending",
                target_type="stdout",
            )
            save_task(task)

            task.content = "Updated"
            task.status = "active"
            save_task(task)

            loaded = load_task("overwrite-test")
            assert loaded is not None
            assert loaded.content == "Updated"
            assert loaded.status == "active"

    def test_save_fsyncs_file_before_rename_and_directory_after(self, tmp_path: Path):
        """Data must be durable before os.replace, and the rename itself synced."""
        events: list[str] = []
        real_fsync = os.fsync
        real_replace = os.replace

        def fake_fsync(fd: int) -> None:
            events.append("fsync")
            # The buffered JSON must already be visible to a second handle:
            # without f.flush() this reads an empty file.
            (tmp_file,) = tmp_path.glob(".tmp-*")
            assert json.loads(tmp_file.read_text())["id"] == "fsync-test"
            real_fsync(fd)

        def fake_replace(src, dst) -> None:
            events.append("replace")
            real_replace(src, dst)

        def fake_fsync_dir(directory: Path) -> None:
            events.append(f"fsync_dir:{directory}")

        task = Task(
            id="fsync-test",
            content="Durable",
            created_at="2026-01-01T00:00:00Z",
            status="pending",
            target_type="stdout",
        )
        with (
            patch("gptme.server.tasks_api.get_tasks_dir", return_value=tmp_path),
            patch("gptme.server.tasks_api.os.fsync", fake_fsync),
            patch("gptme.server.tasks_api.os.replace", fake_replace),
            patch("gptme.server.tasks_api.fsync_directory", fake_fsync_dir),
        ):
            save_task(task)

        assert events == ["fsync", "replace", f"fsync_dir:{tmp_path}"]

    def test_list_tasks_empty(self, tmp_path: Path):
        with patch("gptme.server.tasks_api.get_tasks_dir", return_value=tmp_path):
            assert list_tasks() == []

    def test_list_tasks_nonexistent_dir(self, tmp_path: Path):
        nonexistent = tmp_path / "nonexistent"
        with patch("gptme.server.tasks_api.get_tasks_dir", return_value=nonexistent):
            assert list_tasks() == []

    def test_list_tasks_multiple(self, tmp_path: Path):
        with patch("gptme.server.tasks_api.get_tasks_dir", return_value=tmp_path):
            for i in range(3):
                task = Task(
                    id=f"list-{i}",
                    content=f"Task {i}",
                    created_at=f"2026-01-0{i + 1}T00:00:00Z",
                    status="pending",
                    target_type="stdout",
                )
                save_task(task)

            tasks = list_tasks()
            assert len(tasks) == 3

    def test_list_tasks_sorted_by_created_at_desc(self, tmp_path: Path):
        with patch("gptme.server.tasks_api.get_tasks_dir", return_value=tmp_path):
            for i, date in enumerate(["2026-01-01", "2026-01-03", "2026-01-02"]):
                task = Task(
                    id=f"sort-{i}",
                    content=f"Task {i}",
                    created_at=f"{date}T00:00:00Z",
                    status="pending",
                    target_type="stdout",
                )
                save_task(task)

            tasks = list_tasks()
            assert tasks[0].created_at.startswith("2026-01-03")
            assert tasks[1].created_at.startswith("2026-01-02")
            assert tasks[2].created_at.startswith("2026-01-01")

    def test_load_corrupted_file(self, tmp_path: Path):
        with patch("gptme.server.tasks_api.get_tasks_dir", return_value=tmp_path):
            # Write invalid JSON
            (tmp_path / "bad.json").write_text("not valid json")
            assert load_task("bad") is None

    def test_load_missing_fields(self, tmp_path: Path):
        with patch("gptme.server.tasks_api.get_tasks_dir", return_value=tmp_path):
            # Write JSON with missing required fields
            (tmp_path / "incomplete.json").write_text(json.dumps({"id": "incomplete"}))
            assert load_task("incomplete") is None

    def test_list_ignores_non_json(self, tmp_path: Path):
        with patch("gptme.server.tasks_api.get_tasks_dir", return_value=tmp_path):
            task = Task(
                id="real-task",
                content="Real",
                created_at="2026-01-01T00:00:00Z",
                status="pending",
                target_type="stdout",
            )
            save_task(task)
            # Create non-JSON file
            (tmp_path / "readme.txt").write_text("ignore me")

            tasks = list_tasks()
            assert len(tasks) == 1
            assert tasks[0].id == "real-task"


# ── setup_task_workspace ────────────────────────────────────────────


class TestSetupTaskWorkspace:
    """Tests for workspace setup logic."""

    def test_no_target_repo(self, tmp_path: Path):
        from gptme.server.tasks_api import setup_task_workspace

        with patch("gptme.server.tasks_api.get_tasks_dir", return_value=tmp_path):
            workspace = setup_task_workspace("task-1")
            assert workspace.exists()
            assert workspace == tmp_path / "task-1" / "workspace"

    def test_invalid_target_repo_format(self, tmp_path: Path):
        from gptme.server.tasks_api import setup_task_workspace

        with patch("gptme.server.tasks_api.get_tasks_dir", return_value=tmp_path):
            # Invalid format (injection attempt)
            workspace = setup_task_workspace("task-2", "owner/repo; rm -rf /")
            # Should fall back to plain workspace
            assert workspace == tmp_path / "task-2" / "workspace"

    def test_valid_target_repo_clone_failure(self, tmp_path: Path):
        import subprocess as sp

        from gptme.server.tasks_api import setup_task_workspace

        with (
            patch("gptme.server.tasks_api.get_tasks_dir", return_value=tmp_path),
            patch(
                "subprocess.run",
                side_effect=sp.CalledProcessError(128, "git clone"),
            ),
        ):
            workspace = setup_task_workspace("task-3", "owner/repo")
            # Falls back to workspace directory
            assert workspace == tmp_path / "task-3" / "workspace"

    def test_valid_target_repo_already_cloned(self, tmp_path: Path):
        from gptme.server.tasks_api import setup_task_workspace

        with patch("gptme.server.tasks_api.get_tasks_dir", return_value=tmp_path):
            # Pre-create the repo directory
            repo_path = tmp_path / "task-4" / "workspace" / "repo"
            repo_path.mkdir(parents=True)

            workspace = setup_task_workspace("task-4", "owner/repo")
            assert workspace == repo_path


# ── Flask API endpoints ─────────────────────────────────────────────


@pytest.fixture
def mock_auth():
    """Disable auth for testing."""
    import gptme.server.auth as auth_mod

    original = auth_mod._auth_enabled
    auth_mod._auth_enabled = False
    yield
    auth_mod._auth_enabled = original


@pytest.fixture
def app(tmp_path: Path, mock_auth):
    """Create a Flask app with the tasks API blueprint for testing."""
    import flask

    from gptme.server.tasks_api import tasks_api

    app = flask.Flask(__name__)
    app.config["TESTING"] = True
    app.register_blueprint(tasks_api)

    with patch("gptme.server.tasks_api.get_tasks_dir", return_value=tmp_path):
        yield app


@pytest.fixture
def client(app):
    """Flask test client."""
    return app.test_client()


@pytest.fixture
def sample_task(tmp_path: Path) -> Task:
    """Create and save a sample task."""
    with patch("gptme.server.tasks_api.get_tasks_dir", return_value=tmp_path):
        task = Task(
            id="sample-task",
            content="Sample task for testing",
            created_at="2026-01-15T10:30:00Z",
            status="pending",
            target_type="stdout",
        )
        save_task(task)
        return task


class TestTasksListAPI:
    """Tests for GET /api/v2/tasks."""

    def test_list_empty(self, client):
        resp = client.get("/api/v2/tasks")
        assert resp.status_code == 200
        assert resp.json == {"tasks": []}

    def test_list_with_tasks(self, client):
        for i in range(2):
            save_task(
                Task(
                    id=f"api-task-{i}",
                    content=f"Task {i}",
                    created_at=f"2026-01-0{i + 1}T00:00:00Z",
                    status="pending",
                    target_type="stdout",
                )
            )

        resp = client.get("/api/v2/tasks")
        assert resp.status_code == 200
        data = resp.json
        assert "tasks" in data
        assert len(data["tasks"]) == 2

    def test_list_filter_by_status(self, client):
        save_task(
            Task(
                id="pending-task",
                content="Pending task",
                created_at="2026-01-01T00:00:00Z",
                status="pending",
                target_type="stdout",
            )
        )
        save_task(
            Task(
                id="active-task",
                content="Active task",
                created_at="2026-01-02T00:00:00Z",
                status="active",
                target_type="stdout",
            )
        )

        resp = client.get("/api/v2/tasks?status=pending")
        assert resp.status_code == 200
        data = resp.json
        assert len(data["tasks"]) == 1
        assert data["tasks"][0]["id"] == "pending-task"

    def test_list_filter_by_status_no_match(self, client):
        save_task(
            Task(
                id="pending-task-2",
                content="Pending task",
                created_at="2026-01-01T00:00:00Z",
                status="pending",
                target_type="stdout",
            )
        )

        resp = client.get("/api/v2/tasks?status=completed")
        assert resp.status_code == 200
        assert resp.json == {"tasks": []}

    def test_list_filter_by_status_with_archived(self, client):
        save_task(
            Task(
                id="archived-pending-task",
                content="Archived pending task",
                created_at="2026-01-01T00:00:00Z",
                status="pending",
                target_type="stdout",
                archived=True,
            )
        )

        resp = client.get("/api/v2/tasks?status=pending")
        assert resp.status_code == 200
        assert resp.json == {"tasks": []}

        resp = client.get("/api/v2/tasks?include_archived=true&status=pending")
        assert resp.status_code == 200
        data = resp.json
        assert len(data["tasks"]) == 1
        assert data["tasks"][0]["id"] == "archived-pending-task"

    def test_list_filter_by_status_invalid(self, client):
        resp = client.get("/api/v2/tasks?status=unknown")
        assert resp.status_code == 400
        assert "error" in resp.json
        assert "status" in resp.json["error"]


class TestTasksGetAPI:
    """Tests for GET /api/v2/tasks/<task_id>."""

    def test_get_nonexistent(self, client):
        resp = client.get("/api/v2/tasks/nonexistent")
        assert resp.status_code == 404
        assert "error" in resp.json

    def test_get_existing(self, client, sample_task):
        resp = client.get(f"/api/v2/tasks/{sample_task.id}")
        assert resp.status_code == 200
        data = resp.json
        assert data["id"] == "sample-task"
        assert data["content"] == "Sample task for testing"


class TestTaskActivity:
    """The API says what a task's conversation is doing, next to its status."""

    @pytest.fixture
    def activity(self, client, sample_task: Task, tmp_path: Path, monkeypatch):
        """Write the conversation's roles, return the activity both endpoints give."""
        sample_task.conversation_ids = ["task-activity-0"]
        save_task(sample_task)
        monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
        logdir = tmp_path / "logs" / "task-activity-0"

        def get(*rows: str | dict) -> str | None:
            if rows:
                logdir.mkdir(parents=True, exist_ok=True)
                (logdir / "conversation.jsonl").write_text(
                    "".join(
                        json.dumps(
                            {
                                "content": "text",
                                "timestamp": "2026-12-26T06:00:00+00:00",
                                **(row if isinstance(row, dict) else {"role": row}),
                            }
                        )
                        + "\n"
                        for row in rows
                    )
                )
            (listed,) = client.get("/api/v2/tasks").get_json()["tasks"]
            single = client.get(f"/api/v2/tasks/{sample_task.id}").get_json()
            assert listed["activity"] == single["activity"]
            return listed["activity"]

        return get

    @pytest.fixture
    def session(self):
        session = SessionManager.create_session("task-activity-0")
        yield session
        SessionManager.remove_session(session.id)

    def test_from_the_last_message(self, activity):
        assert activity("system", "user") == "unanswered"
        assert activity("system", "user", "assistant") == "answered"
        assert activity("system", "user", "assistant", "user") == "unanswered"
        stopped = {"role": "assistant", "content": "I will [INTERRUPTED]"}
        assert activity("user", stopped) == "unanswered"
        assert activity("user", "assistant", "user", "system") == "unanswered"

    @pytest.mark.parametrize(
        ("content", "tool_format", "expected"),
        [
            # A tool ran, then the model failed or somebody pressed Stop
            ("```shell\nls\n```", "markdown", "unanswered"),
            ('@shell(call_1): {"command": "ls"}', "tool", "unanswered"),
            ("<tool-use><shell>ls</shell></tool-use>", "xml", "unanswered"),
            # The reply was the end, e.g. pre-commit failed after it
            ("Done.", "markdown", "answered"),
            ("Like this:\n```json\n{}\n```", "markdown", "answered"),
            ("@complete(call_1): {}", "tool", "answered"),
        ],
    )
    def test_a_system_message_after_the_reply(
        self, activity, content, tool_format, expected
    ):
        reply = {
            "role": "assistant",
            "content": content,
            "metadata": {"tool_format": tool_format},
        }
        assert activity("user", reply) == expected
        assert activity("user", reply, "system") == expected
        assert activity("user", reply, "system", "system") == expected

    def test_the_conversation_decides_what_a_tool_is(self, activity, tmp_path):
        reply = {"role": "assistant", "content": "```shell\nls\n```"}
        assert activity("user", reply, "system") == "unanswered"
        config = tmp_path / "logs" / "task-activity-0" / "config.toml"
        config.write_text('[chat]\ntools = ["read"]\n')
        assert activity("user", reply, "system") == "answered"
        config.write_text('[chat]\ntools = ["complete"]\n')
        reply["content"] = "```complete\n```"
        assert activity("user", reply, "system") == "answered"

    def test_polling_discovers_the_tools_once_per_reply(
        self, activity, tmp_path, monkeypatch, caplog
    ):
        """The web UI polls: a reply that stays must not cost a discovery each time."""
        import gptme.tools as tools_mod

        discover, calls = tools_mod._discover_tools, []

        def counted(modules: list[str]):
            calls.append(modules)
            return discover(modules)

        monkeypatch.setattr(tools_mod, "_discover_tools", counted)
        logdir = tmp_path / "logs" / "task-activity-0"
        logdir.mkdir(parents=True)
        (logdir / "config.toml").write_text('[chat]\ntools = ["shell", "gone-tool"]\n')

        def discoveries(reply: str) -> tuple[int, int]:
            calls.clear()
            caplog.clear()
            row = {"role": "assistant", "content": reply}
            assert activity("user", row) == "unanswered"
            assert activity("user", row) == "unanswered"
            return len(calls), caplog.text.count("gone-tool")

        _last_tool_in.cache_clear()
        found, warned = discoveries("```shell\nls\n```")
        assert found
        assert warned == 1
        # Kept for this reply, asked again for another one
        assert discoveries("```shell\nls\n```") == (0, 0)
        assert discoveries("```shell\npwd\n```") == (found, 1)

    def test_a_conversation_that_fails_to_load_keeps_the_list(self, activity):
        with patch(
            "gptme.server.tasks_api.list_pending_events", side_effect=RuntimeError
        ):
            assert activity("user", "assistant") is None

    def test_unknown_without_a_conversation(self, activity):
        assert activity() is None

    def test_working_and_waiting(self, activity, session):
        roles = ("system", "user", "assistant")
        session.generating = True
        assert activity(*roles) == "working"
        session.generating = False
        tool = session.pending_tools["tool"] = MagicMock(auto_confirm=False)
        assert activity(*roles) == "waiting"
        tool.auto_confirm = True  # approved, about to run
        assert activity(*roles) == "working"
        session.pending_tools.clear()
        session._executing_tools.add("tool")
        assert activity(*roles) == "working"
        # A form is asked by the tool that runs
        with patch("gptme.server.tasks_api.list_pending_events", return_value=[{}]):
            assert activity(*roles) == "waiting"

    def test_an_approval_waits_across_a_restart(self, activity):
        # What counts as saved: test_server_pending_approvals_restart.py
        with patch("gptme.server.tasks_api.has_saved_approvals", return_value=True):
            assert activity("system", "user", "assistant") == "waiting"

    def test_is_not_saved(self, activity, sample_task: Task, tmp_path: Path):
        assert activity("user", "assistant") == "answered"
        saved = json.loads((tmp_path / f"{sample_task.id}.json").read_text())
        assert saved["id"] == sample_task.id
        assert "activity" not in saved


class TestTasksUpdateAPI:
    """Tests for PUT /api/v2/tasks/<task_id>."""

    def test_update_nonexistent(self, client):
        resp = client.put(
            "/api/v2/tasks/nonexistent",
            json={"content": "Updated"},
        )
        assert resp.status_code == 404

    def test_update_content(self, client, sample_task):
        resp = client.put(
            f"/api/v2/tasks/{sample_task.id}",
            json={"content": "Updated content"},
        )
        assert resp.status_code == 200

        # Verify persisted
        loaded = load_task(sample_task.id)
        assert loaded is not None
        assert loaded.content == "Updated content"

    def test_update_target_type(self, client, sample_task):
        resp = client.put(
            f"/api/v2/tasks/{sample_task.id}",
            json={"target_type": "pr", "target_repo": "owner/repo"},
        )
        assert resp.status_code == 200

        loaded = load_task(sample_task.id)
        assert loaded is not None
        assert loaded.target_type == "pr"
        assert loaded.target_repo == "owner/repo"

    def test_update_metadata_merges(self, client, sample_task):
        # First set metadata
        client.put(
            f"/api/v2/tasks/{sample_task.id}",
            json={"metadata": {"key1": "value1"}},
        )
        # Then update with new key
        client.put(
            f"/api/v2/tasks/{sample_task.id}",
            json={"metadata": {"key2": "value2"}},
        )

        loaded = load_task(sample_task.id)
        assert loaded is not None
        assert loaded.metadata["key1"] == "value1"
        assert loaded.metadata["key2"] == "value2"

    def test_update_no_json(self, client, sample_task):
        resp = client.put(
            f"/api/v2/tasks/{sample_task.id}",
            content_type="application/json",
        )
        assert resp.status_code == 400

    def test_update_invalid_json_body(self, client, sample_task):
        # Malformed JSON body must return a JSON error, not an HTML 400 page
        resp = client.put(
            f"/api/v2/tasks/{sample_task.id}",
            data="this is not json",
            content_type="application/json",
        )
        assert resp.status_code == 400
        assert resp.is_json
        assert "error" in resp.json

    def test_update_array_json_body(self, client, sample_task):
        # Array body must return "JSON body must be an object"
        resp = client.put(
            f"/api/v2/tasks/{sample_task.id}",
            json=[{"content": "task"}],
        )
        assert resp.status_code == 400
        assert resp.is_json
        assert "object" in resp.json["error"]


class TestTasksArchiveAPI:
    """Tests for POST /api/v2/tasks/<task_id>/archive and /unarchive."""

    def test_archive_task(self, client, sample_task):
        resp = client.post(f"/api/v2/tasks/{sample_task.id}/archive")
        assert resp.status_code == 200

        loaded = load_task(sample_task.id)
        assert loaded is not None
        assert loaded.archived is True

    def test_archive_already_archived(self, client, sample_task):
        sample_task.archived = True
        save_task(sample_task)

        resp = client.post(f"/api/v2/tasks/{sample_task.id}/archive")
        assert resp.status_code == 400
        assert "already archived" in resp.json["error"]

    def test_archive_nonexistent(self, client):
        resp = client.post("/api/v2/tasks/nonexistent/archive")
        assert resp.status_code == 404

    def test_unarchive_task(self, client, sample_task):
        sample_task.archived = True
        save_task(sample_task)

        resp = client.post(f"/api/v2/tasks/{sample_task.id}/unarchive")
        assert resp.status_code == 200

        loaded = load_task(sample_task.id)
        assert loaded is not None
        assert loaded.archived is False

    def test_unarchive_not_archived(self, client, sample_task):
        resp = client.post(f"/api/v2/tasks/{sample_task.id}/unarchive")
        assert resp.status_code == 400
        assert "not archived" in resp.json["error"]

    def test_unarchive_nonexistent(self, client):
        resp = client.post("/api/v2/tasks/nonexistent/unarchive")
        assert resp.status_code == 404


class TestTasksCreateAPI:
    """Tests for POST /api/v2/tasks."""

    def test_create_missing_content(self, client):
        resp = client.post("/api/v2/tasks", json={"target_type": "stdout"})
        assert resp.status_code == 400
        assert "content" in resp.json["error"]

    def test_create_no_json(self, client):
        # Sending application/json content-type with no body → 400
        resp = client.post("/api/v2/tasks", content_type="application/json")
        assert resp.status_code == 400

    def test_create_invalid_json_body(self, client):
        # Malformed JSON body must return a JSON error, not an HTML 400 page
        resp = client.post(
            "/api/v2/tasks",
            data="this is not json",
            content_type="application/json",
        )
        assert resp.status_code == 400
        assert resp.is_json
        assert "error" in resp.json

    def test_create_array_json_body(self, client):
        # Array body must return "JSON body must be an object"
        resp = client.post(
            "/api/v2/tasks",
            json=[{"content": "task"}],
        )
        assert resp.status_code == 400
        assert resp.is_json
        assert "object" in resp.json["error"]

    def test_create_happy_path(self, client):
        # Mock create_task_conversation to avoid real logdir/workspace creation.
        # Mock get_task_info to avoid LogManager trying to load the fake conv ID.
        mock_info = {
            "id": "task-mock",
            "content": "Write tests for the module",
            "status": "pending",
            "target_type": "stdout",
            "conversation_ids": ["conv-mock-0"],
            "archived": False,
            "target_repo": None,
            "metadata": {},
            "created_at": "2026-01-01T00:00:00Z",
        }
        with (
            patch(
                "gptme.server.tasks_api.create_task_conversation",
                return_value="conv-mock-0",
            ),
            patch(
                "gptme.server.tasks_api.get_task_info",
                return_value=mock_info,
            ),
        ):
            resp = client.post(
                "/api/v2/tasks",
                json={"content": "Write tests for the module"},
            )
        assert resp.status_code == 201
        data = resp.json
        assert data["content"] == "Write tests for the module"
        assert data["status"] == "pending"
        assert "conv-mock-0" in data["conversation_ids"]

    def test_create_with_target_repo(self, client):
        with (
            patch(
                "gptme.server.tasks_api.create_task_conversation",
                return_value="conv-mock-0",
            ),
            patch(
                "gptme.server.tasks_api.get_task_info",
                side_effect=lambda t: {**asdict(t)},
            ),
        ):
            resp = client.post(
                "/api/v2/tasks",
                json={
                    "content": "Fix the bug",
                    "target_type": "pr",
                    "target_repo": "owner/repo",
                },
            )
        assert resp.status_code == 201
        data = resp.json
        assert data["target_type"] == "pr"
        assert data["target_repo"] == "owner/repo"

    def test_create_persists_task(self, client):
        with (
            patch(
                "gptme.server.tasks_api.create_task_conversation",
                return_value="conv-mock-0",
            ),
            patch(
                "gptme.server.tasks_api.get_task_info",
                side_effect=lambda t: {**asdict(t)},
            ),
        ):
            resp = client.post(
                "/api/v2/tasks",
                json={"content": "Persist me"},
            )
        assert resp.status_code == 201
        task_id = resp.json["id"]

        # Verify persisted via GET (get_task_info is NOT mocked here, so it will
        # try to load the log, fail gracefully, and return the saved task data)
        get_resp = client.get(f"/api/v2/tasks/{task_id}")
        assert get_resp.status_code == 200
        assert get_resp.json["content"] == "Persist me"

    def test_create_task_ids_are_unique(self, client):
        """Two tasks created within the same second must have different IDs."""
        ids: list[str] = []
        with (
            patch(
                "gptme.server.tasks_api.create_task_conversation",
                return_value="conv-mock-0",
            ),
            patch(
                "gptme.server.tasks_api.get_task_info",
                side_effect=lambda t: {**asdict(t)},
            ),
        ):
            for _ in range(10):
                resp = client.post(
                    "/api/v2/tasks",
                    json={"content": f"task-{len(ids)}"},
                )
                assert resp.status_code == 201
                ids.append(resp.json["id"])
        # All IDs must be unique
        assert len(set(ids)) == len(ids), f"Duplicate task IDs: {ids}"


class TestTasksCreateWorkspace:
    """The folder a new task works in (real conversation, no mocks of our own code)."""

    @pytest.fixture(autouse=True)
    def logs_dir(self, tmp_path: Path, monkeypatch) -> Path:
        logs = tmp_path / "logs"
        logs.mkdir()
        monkeypatch.setattr("gptme.server.tasks_api.get_logs_dir", lambda: logs)
        monkeypatch.setattr("gptme.logmanager.manager.get_logs_dir", lambda: logs)
        return logs

    def test_shows_up_in_the_list_of_conversations(
        self, app, client, logs_dir: Path, monkeypatch
    ):
        from gptme.server.api_v2 import v2_api

        app.register_blueprint(v2_api)
        monkeypatch.setattr(
            "gptme.logmanager.conversations.get_logs_dir", lambda: logs_dir
        )
        # The server keeps this empty list for a while
        assert client.get("/api/v2/conversations").json == []

        resp = client.post("/api/v2/tasks", json={"content": "Add a page"})

        assert resp.status_code == 201, resp.json
        listed = client.get("/api/v2/conversations").json
        assert [c["id"] for c in listed] == resp.json["conversation_ids"]

    def test_works_in_the_chosen_folder(self, client, tmp_path: Path):
        project = tmp_path / "my project"
        project.mkdir()
        resp = client.post(
            "/api/v2/tasks", json={"content": "Add a page", "workspace": str(project)}
        )
        assert resp.status_code == 201, resp.json
        assert resp.json["workspace"] == str(project.resolve())
        # Neither an own folder next to it nor anything new inside it
        assert not (tmp_path / resp.json["id"]).exists()
        assert list(project.iterdir()) == []

    def test_chosen_folder_is_used_instead_of_a_clone(self, client, tmp_path: Path):
        project = tmp_path / "repo"
        project.mkdir()
        with patch("gptme.server.tasks_api.setup_task_workspace") as setup:
            resp = client.post(
                "/api/v2/tasks",
                json={
                    "content": "Fix it",
                    "target_type": "pr",
                    "target_repo": "owner/repo",
                    "workspace": str(project),
                },
            )
        assert resp.json["workspace"] == str(project.resolve())
        setup.assert_not_called()

    @pytest.mark.parametrize(
        ("target_repo", "cloned"),
        [
            ("acme/widgets", True),
            ("acme/widgets", False),
            ("widgets", False),
            ("acme/..", False),
        ],
    )
    def test_first_message_says_when_the_clone_failed(
        self, client, logs_dir: Path, target_repo: str, cloned: bool
    ):
        run = subprocess.run

        def fake_clone(cmd, *args, **kwargs):
            if "clone" not in cmd:
                return run(cmd, *args, **kwargs)
            # A missing repository must not wait for a login on the terminal.
            assert kwargs["env"]["GIT_TERMINAL_PROMPT"] == "0"
            if not cloned:
                raise subprocess.CalledProcessError(128, cmd)
            return run(["git", "init", "-q", cmd[-1]], check=True)

        with patch("gptme.server.tasks_api.subprocess.run", fake_clone):
            resp = client.post(
                "/api/v2/tasks",
                json={
                    "content": "Fix it",
                    "target_type": "pr",
                    "target_repo": target_repo,
                },
            )
        assert resp.status_code == 201, resp.json
        folder = "workspace/widgets" if cloned else "workspace"
        assert resp.json["workspace"].endswith(f"/{resp.json['id']}/{folder}")
        (conversation_id,) = resp.json["conversation_ids"]
        log = (logs_dir / conversation_id / "conversation.jsonl").read_text()
        first = json.loads(log.splitlines()[-1])
        assert first["role"] == "user"
        assert (f"could not clone {target_repo}" in first["content"]) is not cloned

    @pytest.mark.parametrize("workspace", [None, "", "."])
    def test_own_folder_when_none_is_chosen(self, client, tmp_path: Path, workspace):
        resp = client.post(
            "/api/v2/tasks", json={"content": "Hello", "workspace": workspace}
        )
        assert resp.status_code == 201, resp.json
        own = tmp_path / resp.json["id"] / "workspace"
        assert resp.json["workspace"] == str(own.resolve())

    @pytest.mark.parametrize(
        "workspace",
        [7, ["/tmp"], "some/folder", "/no/such/folder", __file__, "/a\0b", "/\ud800"],
    )
    def test_unusable_folder_is_refused(
        self, client, tmp_path: Path, logs_dir: Path, workspace
    ):
        resp = client.post(
            "/api/v2/tasks", json={"content": "Hello", "workspace": workspace}
        )
        assert resp.status_code == 400
        assert "workspace" in resp.json["error"]
        assert list(logs_dir.iterdir()) == []
        assert list(tmp_path.glob("task-*")) == []


class TestTasksInputValidation:
    """Tests for input validation on create and update endpoints."""

    def test_create_invalid_target_type(self, client):
        resp = client.post(
            "/api/v2/tasks",
            json={"content": "Test", "target_type": "invalid"},
        )
        assert resp.status_code == 400
        assert "target_type" in resp.json["error"]

    def test_create_non_string_content(self, client):
        resp = client.post(
            "/api/v2/tasks",
            json={"content": 123},
        )
        assert resp.status_code == 400
        assert "content" in resp.json["error"]

    def test_create_non_dict_metadata(self, client):
        resp = client.post(
            "/api/v2/tasks",
            json={"content": "Test", "metadata": "not-a-dict"},
        )
        assert resp.status_code == 400
        assert "metadata" in resp.json["error"]

    def test_create_list_metadata(self, client):
        resp = client.post(
            "/api/v2/tasks",
            json={"content": "Test", "metadata": [1, 2, 3]},
        )
        assert resp.status_code == 400
        assert "metadata" in resp.json["error"]

    def test_update_invalid_target_type(self, client, sample_task):
        resp = client.put(
            f"/api/v2/tasks/{sample_task.id}",
            json={"target_type": "invalid"},
        )
        assert resp.status_code == 400
        assert "target_type" in resp.json["error"]

    def test_update_non_string_content(self, client, sample_task):
        resp = client.put(
            f"/api/v2/tasks/{sample_task.id}",
            json={"content": 42},
        )
        assert resp.status_code == 400
        assert "content" in resp.json["error"]

    def test_update_non_dict_metadata(self, client, sample_task):
        resp = client.put(
            f"/api/v2/tasks/{sample_task.id}",
            json={"metadata": "not-a-dict"},
        )
        assert resp.status_code == 400
        assert "metadata" in resp.json["error"]

    def test_create_non_string_target_repo(self, client):
        resp = client.post(
            "/api/v2/tasks",
            json={"content": "Test", "target_repo": 123},
        )
        assert resp.status_code == 400
        assert "target_repo" in resp.json["error"]

    def test_update_non_string_target_repo(self, client, sample_task):
        resp = client.put(
            f"/api/v2/tasks/{sample_task.id}",
            json={"target_repo": ["not", "a", "string"]},
        )
        assert resp.status_code == 400
        assert "target_repo" in resp.json["error"]

    def test_update_null_target_repo_accepted(self, client, sample_task):
        """Verify null target_repo is accepted (clears the field)."""
        resp = client.put(
            f"/api/v2/tasks/{sample_task.id}",
            json={"target_repo": None},
        )
        assert resp.status_code == 200

    def test_update_valid_target_types(self, client, sample_task):
        """Verify all valid target_type values are accepted."""
        for tt in ("stdout", "pr", "email", "tweet"):
            resp = client.put(
                f"/api/v2/tasks/{sample_task.id}",
                json={"target_type": tt},
            )
            assert resp.status_code == 200, f"target_type '{tt}' should be valid"

    def test_update_status_field_rejected(self, client, sample_task):
        """status is derived state and cannot be set directly."""
        resp = client.put(
            f"/api/v2/tasks/{sample_task.id}",
            json={"status": "done"},
        )
        assert resp.status_code == 400
        assert "status" in resp.json["error"]
        assert "archive" in resp.json["error"]

    def test_update_unknown_field_rejected(self, client, sample_task):
        """Unknown fields must be rejected to prevent silent no-ops."""
        resp = client.put(
            f"/api/v2/tasks/{sample_task.id}",
            json={"bogus_field": 1},
        )
        assert resp.status_code == 400
        assert "bogus_field" in resp.json["error"]


# ── Path traversal prevention ─────────────────────────────────────


class TestTaskIdPathTraversal:
    """Verify task_id values with path traversal characters are rejected."""

    def test_load_rejects_parent_traversal(self):
        assert load_task("../../etc/passwd") is None

    def test_load_rejects_absolute_path(self):
        assert load_task("/etc/passwd") is None

    def test_load_rejects_dot_segments(self):
        assert load_task("../secret") is None
        assert load_task("foo/../bar") is None

    def test_load_rejects_null_bytes(self):
        assert load_task("task\x00.json") is None

    def test_load_accepts_valid_id(self, tmp_path, monkeypatch):
        """A valid task_id should still work normally."""
        # Create a temp task file
        task_file = tmp_path / "task-valid-123.json"
        task_file.write_text(
            json.dumps(
                {
                    "id": "task-valid-123",
                    "content": "test",
                    "created_at": "2026-01-01T00:00:00Z",
                    "status": "pending",
                    "target_type": "stdout",
                }
            )
        )

        monkeypatch.setattr("gptme.server.tasks_api.get_tasks_dir", lambda: tmp_path)
        task = load_task("task-valid-123")
        assert task is not None
        assert task.id == "task-valid-123"

    def test_save_rejects_traversal_id(self, tmp_path, monkeypatch):
        """save_task should raise on path traversal task IDs."""
        monkeypatch.setattr("gptme.server.tasks_api.get_tasks_dir", lambda: tmp_path)
        task = Task(
            id="../../evil",
            content="test",
            created_at="2026-01-01T00:00:00Z",
            status="pending",
            target_type="stdout",
        )
        with pytest.raises(ValueError, match="Invalid task_id"):
            save_task(task)

    def test_api_get_rejects_traversal(self, client):
        resp = client.get("/api/v2/tasks/../../etc/passwd")
        assert resp.status_code == 404

    # -- null-byte injection via %-encoding ----------------------------------
    # Before the fix (gptme/gptme#3709), these returned 404 with the raw
    # task_id (including the null byte) echoed in the error message.  After
    # the fix they must return 400 with {"error": "Invalid task_id"}.

    def test_api_get_rejects_null_byte(self, client):
        resp = client.get("/api/v2/tasks/test%00malicious")
        assert resp.status_code == 400
        assert resp.json == {"error": "Invalid task_id"}

    def test_api_update_rejects_null_byte(self, client):
        resp = client.put(
            "/api/v2/tasks/test%00malicious",
            json={"content": "x"},
        )
        assert resp.status_code == 400
        assert resp.json == {"error": "Invalid task_id"}

    def test_api_archive_rejects_null_byte(self, client):
        resp = client.post("/api/v2/tasks/test%00malicious/archive")
        assert resp.status_code == 400
        assert resp.json == {"error": "Invalid task_id"}

    def test_api_unarchive_rejects_null_byte(self, client):
        resp = client.post("/api/v2/tasks/test%00malicious/unarchive")
        assert resp.status_code == 400
        assert resp.json == {"error": "Invalid task_id"}

    @pytest.mark.parametrize("length", [129, 4090, 5000])
    def test_api_overlong_task_id_is_400_not_500(self, client, length):
        task_id = "a" * length
        assert client.get(f"/api/v2/tasks/{task_id}").status_code == 400
        resp = client.put(f"/api/v2/tasks/{task_id}", json={"content": "x"})
        assert resp.status_code == 400
        assert client.post(f"/api/v2/tasks/{task_id}/archive").status_code == 400
        assert client.post(f"/api/v2/tasks/{task_id}/unarchive").status_code == 400


class TestTaskSaveAtomicity:
    """A failed save must not truncate or delete the previous task file."""

    def _assert_existing_task_survives(self, client, task_id, task_file, previous):
        # The update failed, but the previously saved task must still be there.
        assert client.get(f"/api/v2/tasks/{task_id}").status_code == 200
        ids = [t["id"] for t in client.get("/api/v2/tasks").get_json()["tasks"]]
        assert task_id in ids
        assert task_file.read_text() == previous

    def test_failed_update_keeps_previous_task_enospc(
        self, client, sample_task, tmp_path, monkeypatch
    ):
        task_file = tmp_path / f"{sample_task.id}.json"
        previous = task_file.read_text()

        def dump(obj, fp, *args, **kwargs):
            fp.write('{\n  "id": ')  # partial output, then the disk fills
            raise OSError(errno.ENOSPC, "No space left on device")

        with monkeypatch.context() as m:
            m.setattr("gptme.server.tasks_api.json.dump", dump)
            resp = client.put(
                f"/api/v2/tasks/{sample_task.id}", json={"content": "edited"}
            )

        assert resp.status_code == 500
        self._assert_existing_task_survives(client, sample_task.id, task_file, previous)
        assert not list(tmp_path.glob(".tmp-*"))

    def test_failed_update_keeps_previous_task_after_serialization_error(
        self, client, sample_task, tmp_path, monkeypatch
    ):
        task_file = tmp_path / f"{sample_task.id}.json"
        previous = task_file.read_text()

        def dump(obj, fp, *args, **kwargs):
            fp.write('{\n  "id": ')
            raise RecursionError("simulated recursion error during serialization")

        with monkeypatch.context() as m:
            m.setattr("gptme.server.tasks_api.json.dump", dump)
            resp = client.put(
                f"/api/v2/tasks/{sample_task.id}", json={"metadata": {"nested": {}}}
            )

        assert resp.status_code == 500
        self._assert_existing_task_survives(client, sample_task.id, task_file, previous)
        assert not list(tmp_path.glob(".tmp-*"))


def test_diff_stats_leave_out_what_was_merged_upstream_since(tmp_path):
    """Only the branch's own changes count, also when upstream has moved on."""
    origin, clone = tmp_path / "origin", tmp_path / "clone"

    def git(repo: Path, *args: str) -> None:
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
            cwd=repo,
            check=True,
            capture_output=True,
        )

    def commit(repo: Path, name: str, lines: int) -> None:
        (repo / name).write_text("line\n" * lines)
        git(repo, "add", name)
        git(repo, "-c", "commit.gpgsign=false", "commit", "-m", f"add {name}")

    origin.mkdir()
    git(origin, "init", "-b", "master")
    commit(origin, "base.txt", 1)
    git(tmp_path, "clone", str(origin), str(clone))
    git(clone, "checkout", "-b", "task")
    commit(clone, "task.txt", 2)
    commit(origin, "theirs.txt", 50)
    git(clone, "fetch")

    info = get_git_status(clone)
    assert info["diff_stats"] == {
        "files_changed": 1,
        "lines_added": 2,
        "lines_removed": 0,
    }
    assert len(info["recent_commits"]) == 1
