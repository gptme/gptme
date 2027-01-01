"""Tests for the V2 agents API endpoint.

Tests agent creation validation, slugification, workspace setup (mocked),
and error handling paths.
"""

import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Skip if flask not installed
pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from flask.testing import FlaskClient  # fmt: skip

from gptme.agent.workspace import DEFAULT_FORK_SCRIPT  # fmt: skip
from gptme.server import api_v2_agents  # fmt: skip
from gptme.server.api_v2_agents import slugify_name  # fmt: skip

pytestmark = [pytest.mark.timeout(10)]


# --- Unit tests for slugify_name ---


class TestSlugifyName:
    """Test the slugify_name utility function."""

    def test_simple_name(self):
        assert slugify_name("Bob") == "bob"

    def test_name_with_spaces(self):
        assert slugify_name("My Agent") == "my-agent"

    def test_name_with_special_chars(self):
        assert slugify_name("Agent@v2!") == "agentv2"

    def test_name_with_multiple_spaces(self):
        assert slugify_name("My  Cool  Agent") == "my-cool-agent"

    def test_name_with_hyphens(self):
        assert slugify_name("my-agent-name") == "my-agent-name"

    def test_name_with_underscores(self):
        assert slugify_name("my_agent_name") == "my_agent_name"

    def test_name_with_leading_trailing_hyphens(self):
        assert slugify_name("-agent-") == "agent"

    def test_name_with_mixed_special_chars(self):
        assert slugify_name("Agent #1 (test)") == "agent-1-test"

    def test_empty_string(self):
        assert slugify_name("") == ""

    def test_all_special_chars(self):
        assert slugify_name("@#$%") == ""

    def test_unicode_letters(self):
        # Unicode word chars should be preserved by \w regex
        result = slugify_name("agënt")
        assert "ag" in result


# --- Integration tests for agents PUT endpoint ---


class TestAgentsPutEndpoint:
    """Test the PUT /api/v2/agents endpoint."""

    def _make_agent_request(
        self,
        client: FlaskClient,
        name: str = "test-agent",
        template_repo: str = "https://github.com/gptme/gptme-agent-template",
        template_branch: str = "master",
        fork_command: str | None = DEFAULT_FORK_SCRIPT,
        path: str | None = None,
    ) -> dict:
        """Helper to construct agent creation request body."""
        body: dict = {
            "name": name,
            "template_repo": template_repo,
            "template_branch": template_branch,
        }
        if fork_command is not None:
            body["fork_command"] = fork_command
        if path is not None:
            body["path"] = path
        return body

    def test_missing_json_body(self, client: FlaskClient):
        """PUT without JSON body returns 400."""
        response = client.put(
            "/api/v2/agents",
            content_type="application/json",
            data="",
        )
        assert response.status_code == 400

    def test_missing_name(self, client: FlaskClient):
        """PUT without name field returns 400."""
        response = client.put(
            "/api/v2/agents",
            json={
                "template_repo": "https://example.com/repo",
                "template_branch": "main",
                "fork_command": DEFAULT_FORK_SCRIPT,
            },
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert "name" in data["error"].lower()

    def test_missing_template_repo(self, client: FlaskClient):
        """PUT without template_repo returns 400."""
        response = client.put(
            "/api/v2/agents",
            json={
                "name": "test-agent",
                "template_branch": "main",
                "fork_command": DEFAULT_FORK_SCRIPT,
            },
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert "template_repo" in data["error"]

    def test_missing_template_branch(self, client: FlaskClient):
        """PUT without template_branch returns 400."""
        response = client.put(
            "/api/v2/agents",
            json={
                "name": "test-agent",
                "template_repo": "https://example.com/repo",
                "fork_command": DEFAULT_FORK_SCRIPT,
            },
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert "template_branch" in data["error"]

    @patch("gptme.server.api_v2_agents.create_workspace_from_template")
    @patch("gptme.server.api_v2_agents.init_conversation")
    def test_missing_fork_command_defaults_to_template_script(
        self,
        mock_init_conv: MagicMock,
        mock_create_workspace: MagicMock,
        client: FlaskClient,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """PUT without fork_command uses the default template fork script."""
        monkeypatch.setattr(
            api_v2_agents, "INITIAL_WORKING_DIRECTORY", tmp_path.resolve()
        )
        mock_init_conv.return_value = "conv-default-fork"

        response = client.put(
            "/api/v2/agents",
            json={
                "name": "test-agent",
                "template_repo": "https://example.com/repo",
                "template_branch": "main",
            },
        )
        assert response.status_code == 200
        mock_create_workspace.assert_called_once()
        assert (
            mock_create_workspace.call_args.kwargs["fork_command"]
            == DEFAULT_FORK_SCRIPT
        )

    @patch("gptme.server.api_v2_agents.create_workspace_from_template")
    @patch("gptme.server.api_v2_agents.init_conversation")
    def test_successful_creation(
        self,
        mock_init_conv: MagicMock,
        mock_create_workspace: MagicMock,
        client: FlaskClient,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Successful agent creation with all required fields."""
        monkeypatch.setattr(
            api_v2_agents, "INITIAL_WORKING_DIRECTORY", tmp_path.resolve()
        )
        mock_init_conv.return_value = "test-conversation-id"
        agent_path = str(tmp_path / "my-agent")

        response = client.put(
            "/api/v2/agents",
            json=self._make_agent_request(client, name="My Agent", path=agent_path),
        )

        assert response.status_code == 200
        data = response.get_json()
        assert data is not None
        assert data["status"] == "ok"
        assert data["message"] == "Agent created"
        assert data["initial_conversation_id"] == "test-conversation-id"
        assert data["agent_path"] == str(Path(agent_path).resolve())

        mock_create_workspace.assert_called_once()
        mock_init_conv.assert_called_once()
        assert (
            mock_create_workspace.call_args.kwargs["fork_command"]
            == DEFAULT_FORK_SCRIPT
        )

    def test_rejects_bash_c_fork_command(
        self,
        client: FlaskClient,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Arbitrary fork_command payloads such as bash -c are rejected."""
        monkeypatch.setattr(
            api_v2_agents, "INITIAL_WORKING_DIRECTORY", tmp_path.resolve()
        )

        with patch(
            "gptme.server.api_v2_agents.create_workspace_from_template"
        ) as mock_create_workspace:
            response = client.put(
                "/api/v2/agents",
                json=self._make_agent_request(
                    client,
                    path=str(tmp_path / "pwned"),
                    fork_command="bash -c 'touch pwned'",
                ),
            )

        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert "fork_command" in data["error"]
        mock_create_workspace.assert_not_called()

    def test_rejects_unsupported_fork_command_extra_args(
        self,
        client: FlaskClient,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Trailing tokens other than {path} {name} are rejected with 400."""
        monkeypatch.setattr(
            api_v2_agents, "INITIAL_WORKING_DIRECTORY", tmp_path.resolve()
        )

        with patch(
            "gptme.server.api_v2_agents.create_workspace_from_template"
        ) as mock_create_workspace:
            response = client.put(
                "/api/v2/agents",
                json=self._make_agent_request(
                    client,
                    path=str(tmp_path / "flagged"),
                    fork_command="./scripts/custom.sh --flag value",
                ),
            )

        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert "extra arguments" in data["error"]
        mock_create_workspace.assert_not_called()

    @patch("gptme.server.api_v2_agents.create_workspace_from_template")
    @patch("gptme.server.api_v2_agents.init_conversation")
    def test_webui_default_fork_command_is_normalized(
        self,
        mock_init_conv: MagicMock,
        mock_create_workspace: MagicMock,
        client: FlaskClient,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """The webui default './scripts/fork.sh {path} {name}' is accepted."""
        monkeypatch.setattr(
            api_v2_agents, "INITIAL_WORKING_DIRECTORY", tmp_path.resolve()
        )
        mock_init_conv.return_value = "conv-webui-fork"

        response = client.put(
            "/api/v2/agents",
            json=self._make_agent_request(
                client,
                path=str(tmp_path / "webui-agent"),
                fork_command="./scripts/fork.sh {path} {name}",
            ),
        )

        assert response.status_code == 200
        assert (
            mock_create_workspace.call_args.kwargs["fork_command"]
            == DEFAULT_FORK_SCRIPT
        )

    @patch("gptme.server.api_v2_agents.create_workspace_from_template")
    @patch("gptme.server.api_v2_agents.init_conversation")
    def test_auto_generated_path(
        self,
        mock_init_conv: MagicMock,
        mock_create_workspace: MagicMock,
        client: FlaskClient,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """When no path provided, auto-generates from INITIAL_WORKING_DIRECTORY + slugified name."""
        monkeypatch.setattr(
            api_v2_agents, "INITIAL_WORKING_DIRECTORY", tmp_path.resolve()
        )
        mock_init_conv.return_value = "conv-123"

        response = client.put(
            "/api/v2/agents",
            json=self._make_agent_request(client, name="Cool Agent"),
        )

        assert response.status_code == 200
        data = response.get_json()
        assert data is not None
        # Path should end with the slugified name
        assert data["agent_path"].endswith("cool-agent")

    @patch("gptme.server.api_v2_agents.create_workspace_from_template")
    def test_workspace_already_exists(
        self,
        mock_create_workspace: MagicMock,
        client: FlaskClient,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """DestinationExistsError returns 400."""
        from gptme.agent.workspace import DestinationExistsError

        monkeypatch.setattr(
            api_v2_agents, "INITIAL_WORKING_DIRECTORY", tmp_path.resolve()
        )
        mock_create_workspace.side_effect = DestinationExistsError(
            "Workspace already exists at /some/path"
        )

        response = client.put(
            "/api/v2/agents",
            json=self._make_agent_request(client, path=str(tmp_path / "existing")),
        )

        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert "already exists" in data["error"].lower()

    @patch("gptme.server.api_v2_agents.create_workspace_from_template")
    def test_workspace_creation_timeout(
        self,
        mock_create_workspace: MagicMock,
        client: FlaskClient,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """A typed workspace timeout returns 504, independent of its text."""
        from gptme.agent.workspace import WorkspaceTimeoutError

        monkeypatch.setattr(
            api_v2_agents, "INITIAL_WORKING_DIRECTORY", tmp_path.resolve()
        )
        mock_create_workspace.side_effect = WorkspaceTimeoutError("deadline exceeded")

        response = client.put(
            "/api/v2/agents",
            json=self._make_agent_request(client, path=str(tmp_path / "timeout")),
        )

        assert response.status_code == 504
        data = response.get_json()
        assert data is not None
        assert data["error"] == "deadline exceeded"

    @patch("gptme.server.api_v2_agents.create_workspace_from_template")
    def test_workspace_creation_generic_error(
        self,
        mock_create_workspace: MagicMock,
        client: FlaskClient,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """WorkspaceError with generic message returns 500."""
        from gptme.agent.workspace import WorkspaceError

        monkeypatch.setattr(
            api_v2_agents, "INITIAL_WORKING_DIRECTORY", tmp_path.resolve()
        )
        mock_create_workspace.side_effect = WorkspaceError("Something went wrong")

        response = client.put(
            "/api/v2/agents",
            json=self._make_agent_request(client, path=str(tmp_path / "broken")),
        )

        assert response.status_code == 500
        data = response.get_json()
        assert data is not None
        assert "something went wrong" in data["error"].lower()

    @patch("gptme.server.api_v2_agents.create_workspace_from_template")
    @patch("gptme.server.api_v2_agents.init_conversation")
    def test_conversation_init_failure(
        self,
        mock_init_conv: MagicMock,
        mock_create_workspace: MagicMock,
        client: FlaskClient,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Failure in init_conversation returns 500."""
        monkeypatch.setattr(
            api_v2_agents, "INITIAL_WORKING_DIRECTORY", tmp_path.resolve()
        )
        mock_init_conv.side_effect = RuntimeError("Conversation init failed")

        response = client.put(
            "/api/v2/agents",
            json=self._make_agent_request(client, path=str(tmp_path / "init-fail")),
        )

        assert response.status_code == 500
        data = response.get_json()
        assert data is not None
        assert "failed to initialize" in data["error"].lower()

    @patch("gptme.server.api_v2_agents.create_workspace_from_template")
    @patch("gptme.server.api_v2_agents.init_conversation")
    def test_path_expansion(
        self,
        mock_init_conv: MagicMock,
        mock_create_workspace: MagicMock,
        client: FlaskClient,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Path with ~ gets expanded and resolved."""
        home = Path.home().resolve()
        monkeypatch.setattr(api_v2_agents, "INITIAL_WORKING_DIRECTORY", home)
        mock_init_conv.return_value = "conv-456"

        response = client.put(
            "/api/v2/agents",
            json=self._make_agent_request(client, path="~/my-agents/test"),
        )

        assert response.status_code == 200
        data = response.get_json()
        assert data is not None
        # Path should be resolved (no ~)
        assert "~" not in data["agent_path"]
        assert data["agent_path"].startswith("/")


# --- Real creates against a local template: failure, retry, cleanup ---


@pytest.fixture
def local_template(tmp_path: Path) -> Path:
    """A template repo whose fork script writes a file, then fails if FORK_FAIL is set."""
    template = tmp_path / "template"
    script = template / "scripts" / "fork.sh"
    script.parent.mkdir(parents=True)
    script.write_text(
        '#!/bin/sh\nmkdir -p "$1" && echo "$2" > "$1/NAME"\n'
        # a real error text that contains "already exists"
        'if [ -n "$FORK_FAIL" ]; then echo "cp: $1/NAME already exists" >&2; '
        "exit 1; fi\n"
        'if [ -n "$FORK_ERROR" ]; then echo "$FORK_ERROR" >&2; exit 1; fi\n'
        'if [ -n "$FORK_WAIT" ]; then while :; do :; done; fi\n'
    )
    script.chmod(0o755)
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com"]
    git += ["-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false"]
    for args in (
        ["init", "-q"],
        ["checkout", "-q", "-B", "master"],
        ["add", "."],
        ["commit", "-qm", "t"],
    ):
        subprocess.run([*git, *args], cwd=template, check=True)
    return template


@pytest.mark.skipif(sys.platform == "win32", reason="runs a #!/bin/sh script")
class TestAgentsPutRetry:
    """PUT /api/v2/agents tells the caller how to retry, and deletes no user files."""

    @pytest.fixture(autouse=True)
    def _setup(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        self.work = (tmp_path / "work").resolve()
        self.work.mkdir()
        monkeypatch.setattr(api_v2_agents, "INITIAL_WORKING_DIRECTORY", self.work)
        monkeypatch.setattr(
            api_v2_agents, "init_conversation", lambda workspace: "conv-1"
        )
        monkeypatch.delenv("FORK_FAIL", raising=False)
        monkeypatch.delenv("FORK_ERROR", raising=False)
        monkeypatch.delenv("FORK_WAIT", raising=False)

    def _put(self, client: FlaskClient, dest: Path, template: Path | str):
        return client.put(
            "/api/v2/agents",
            json={
                "name": "test-agent",
                "template_repo": str(template),
                "template_branch": "master",
                "path": str(dest),
            },
        )

    @pytest.mark.parametrize("existing_dir", [False, True])
    @pytest.mark.slow
    def test_fork_stderr_is_not_a_server_timeout(
        self,
        client: FlaskClient,
        local_template: Path,
        monkeypatch: pytest.MonkeyPatch,
        existing_dir: bool,
    ):
        dest = self.work / "agent"
        if existing_dir:
            dest.mkdir()
        message = "ssh: connect to host github.com port 22: Connection timed out"
        monkeypatch.setenv("FORK_ERROR", message)

        response = self._put(client, dest, local_template)

        assert response.status_code == 500, response.get_json()
        error = response.get_json()["error"]
        assert message in error
        assert ("Empty it, then try again" in error) == existing_dir
        if existing_dir:
            assert (dest / "NAME").read_text() == "test-agent\n"
        else:
            assert not dest.exists()
        assert not list(self.work.glob(".*"))

    @pytest.mark.parametrize("existing_dir", [False, True])
    @pytest.mark.slow
    def test_fork_deadline_returns_504(
        self,
        client: FlaskClient,
        local_template: Path,
        monkeypatch: pytest.MonkeyPatch,
        existing_dir: bool,
    ):
        dest = self.work / "agent"
        if existing_dir:
            dest.mkdir()
        monkeypatch.setenv("FORK_WAIT", "1")
        real_run = subprocess.run

        def short_fork_deadline(argv, **kwargs):
            if str(argv[0]).endswith("/scripts/fork.sh"):
                kwargs["timeout"] = 0.1
            return real_run(argv, **kwargs)

        monkeypatch.setattr(subprocess, "run", short_fork_deadline)

        response = self._put(client, dest, local_template)

        assert response.status_code == 504, response.get_json()
        error = response.get_json()["error"]
        assert "Operation timed out" in error
        assert ("Empty it, then try again" in error) == existing_dir
        if existing_dir:
            assert (dest / "NAME").read_text() == "test-agent\n"
        else:
            assert not dest.exists()
        assert not list(self.work.glob(".*"))

    def test_partial_create_returns_retry_guidance_and_keeps_files(
        self,
        client: FlaskClient,
        local_template: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        dest = self.work / "agent"
        dest.mkdir()
        monkeypatch.setenv("FORK_FAIL", "1")

        response = self._put(client, dest, local_template)

        # a failed create, not a refusal, though the script's error says "already exists"
        assert response.status_code == 500
        error = response.get_json()["error"]
        assert "Fork command failed" in error
        assert f"{dest} still has files from this create" in error
        assert "Empty it, then try again" in error
        assert (dest / "NAME").read_text() == "test-agent\n"

        # a retry is refused, and the refusal says why and what to do
        monkeypatch.delenv("FORK_FAIL")
        response = self._put(client, dest, local_template)
        assert response.status_code == 400
        error = response.get_json()["error"]
        assert f"not an empty directory: {dest}" in error
        assert "empty it, then try again" in error
        assert (dest / "NAME").read_text() == "test-agent\n"

        # following the guidance works
        (dest / "NAME").unlink()
        response = self._put(client, dest, local_template)
        assert response.status_code == 200, response.get_json()
        assert (dest / "gptme.toml").is_file()

    def test_failed_clone_leaves_the_directory_empty_and_retryable(
        self, client: FlaskClient, local_template: Path, tmp_path: Path
    ):
        dest = self.work / "agent"
        dest.mkdir()

        response = self._put(client, dest, tmp_path / "missing")

        assert response.status_code == 500
        error = response.get_json()["error"]
        assert "Failed to clone" in error
        assert "try again" not in error
        assert list(dest.iterdir()) == []

        response = self._put(client, dest, local_template)
        assert response.status_code == 200, response.get_json()
        assert (dest / "NAME").read_text() == "test-agent\n"

    def test_failed_create_at_a_new_path_is_cleaned_up(
        self,
        client: FlaskClient,
        local_template: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        dest = self.work / "agent"
        monkeypatch.setenv("FORK_FAIL", "1")

        response = self._put(client, dest, local_template)

        assert response.status_code == 500
        error = response.get_json()["error"]
        assert "Fork command failed" in error
        assert "try again" not in error
        assert not dest.exists()
        assert not list(self.work.glob(".*")), "the clone or the claim is still there"

        monkeypatch.delenv("FORK_FAIL")
        response = self._put(client, dest, local_template)
        assert response.status_code == 200, response.get_json()
