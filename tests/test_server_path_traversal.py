"""Tests for path traversal validation on conversation_id and branch names.

Ensures all endpoints that accept conversation_id or branch parameters
reject path traversal attempts (CWE-22) before any file system operations occur.
"""

import base64
import os

import pytest

# Minimal valid 1×1 white-pixel PNG, pre-computed so tests don't need PIL.
# Verified: `PIL.Image.open(io.BytesIO(_VALID_PNG)).format == "PNG"`
_VALID_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ"
    "AAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)

# Skip if flask not installed
pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from flask.testing import FlaskClient  # fmt: skip

pytestmark = [pytest.mark.timeout(10)]


# Payloads that bypass Flask's URL routing (no '/' so <string:> matches them).
# Payloads with '/' are already blocked by Flask routing (<string:> doesn't match '/').
TRAVERSAL_PAYLOADS = [
    ".",
    "..",
    "test\\..\\..\\secret",
    "..\\..\\etc\\passwd",
]


def _assert_traversal_rejected(response):
    """Assert the response is a 400 with the path traversal error message."""
    assert response.status_code == 400
    data = response.get_json()
    assert data is not None
    assert data["error"] == "Invalid conversation_id"


class TestSessionEndpointValidation:
    """Session API endpoints must reject path traversal in conversation_id."""

    @pytest.mark.parametrize("payload", TRAVERSAL_PAYLOADS)
    def test_events_rejects_traversal(self, client: FlaskClient, payload: str):
        response = client.get(f"/api/v2/conversations/{payload}/events")
        _assert_traversal_rejected(response)

    @pytest.mark.parametrize("payload", TRAVERSAL_PAYLOADS)
    def test_step_rejects_traversal(self, client: FlaskClient, payload: str):
        response = client.post(
            f"/api/v2/conversations/{payload}/step",
            json={"session_id": "fake"},
        )
        _assert_traversal_rejected(response)

    @pytest.mark.parametrize("payload", TRAVERSAL_PAYLOADS)
    def test_tool_confirm_rejects_traversal(self, client: FlaskClient, payload: str):
        response = client.post(
            f"/api/v2/conversations/{payload}/tool/confirm",
            json={"tool_id": "fake", "action": "approve"},
        )
        _assert_traversal_rejected(response)

    @pytest.mark.parametrize("payload", TRAVERSAL_PAYLOADS)
    def test_rerun_rejects_traversal(self, client: FlaskClient, payload: str):
        response = client.post(f"/api/v2/conversations/{payload}/rerun")
        _assert_traversal_rejected(response)

    @pytest.mark.parametrize("payload", TRAVERSAL_PAYLOADS)
    def test_elicit_respond_rejects_traversal(self, client: FlaskClient, payload: str):
        response = client.post(
            f"/api/v2/conversations/{payload}/elicit/respond",
            json={"elicit_id": "fake", "response": "test"},
        )
        _assert_traversal_rejected(response)

    @pytest.mark.parametrize("payload", TRAVERSAL_PAYLOADS)
    def test_interrupt_rejects_traversal(self, client: FlaskClient, payload: str):
        response = client.post(
            f"/api/v2/conversations/{payload}/interrupt",
            json={"session_id": "fake"},
        )
        _assert_traversal_rejected(response)


class TestWorkspaceEndpointValidation:
    """Workspace API endpoints must reject path traversal in conversation_id."""

    @pytest.mark.parametrize("payload", TRAVERSAL_PAYLOADS)
    def test_browse_rejects_traversal(self, client: FlaskClient, payload: str):
        response = client.get(f"/api/v2/conversations/{payload}/workspace")
        _assert_traversal_rejected(response)

    @pytest.mark.parametrize("payload", TRAVERSAL_PAYLOADS)
    def test_upload_rejects_traversal(self, client: FlaskClient, payload: str):
        response = client.post(f"/api/v2/conversations/{payload}/workspace/upload")
        _assert_traversal_rejected(response)

    @pytest.mark.parametrize("payload", TRAVERSAL_PAYLOADS)
    def test_file_rejects_traversal(self, client: FlaskClient, payload: str):
        # Route is /files/<path:filepath>, not /workspace/file/...
        response = client.get(f"/api/v2/conversations/{payload}/files/test.py")
        _assert_traversal_rejected(response)

    @pytest.mark.parametrize("payload", TRAVERSAL_PAYLOADS)
    def test_preview_rejects_traversal(self, client: FlaskClient, payload: str):
        # Route is /workspace/<path:filepath>/preview
        response = client.get(
            f"/api/v2/conversations/{payload}/workspace/test.py/preview"
        )
        _assert_traversal_rejected(response)

    @pytest.mark.parametrize("payload", TRAVERSAL_PAYLOADS)
    def test_download_rejects_traversal(self, client: FlaskClient, payload: str):
        # Route is /workspace/<path:filepath>/download
        response = client.get(
            f"/api/v2/conversations/{payload}/workspace/test.py/download"
        )
        _assert_traversal_rejected(response)


class TestConversationEndpointValidation:
    """Conversation CRUD endpoints must reject path traversal in conversation_id."""

    @pytest.mark.parametrize("payload", TRAVERSAL_PAYLOADS)
    def test_post_message_rejects_traversal(self, client: FlaskClient, payload: str):
        response = client.post(
            f"/api/v2/conversations/{payload}",
            json={"role": "user", "content": "test"},
        )
        _assert_traversal_rejected(response)


FILE_TRAVERSAL_PAYLOADS = [
    "/etc/passwd",
    "../../etc/passwd",
    "/tmp/secret",
    "../../../root/.ssh/id_rsa",
]


class TestFileAttachmentPathValidation:
    """POST /conversations/:id must reject path traversal in the files field."""

    def _make_conv(self, tmp_path, monkeypatch):
        """Create a minimal conversation and wire up get_logs_dir."""
        from gptme.logmanager import LogManager
        from gptme.message import Message

        logs_dir = tmp_path / "logs"
        conv_logdir = logs_dir / "test-conv"
        LogManager.load(
            logdir=conv_logdir,
            initial_msgs=[Message("user", "hi")],
            create=True,
        ).write()

        monkeypatch.setattr(
            "gptme.server.api_v2.get_logs_dir",
            lambda: logs_dir,
        )

    @pytest.mark.parametrize("payload", FILE_TRAVERSAL_PAYLOADS)
    def test_rejects_traversal_in_files(
        self, client: FlaskClient, tmp_path, monkeypatch, payload: str
    ):
        self._make_conv(tmp_path, monkeypatch)
        response = client.post(
            "/api/v2/conversations/test-conv",
            json={"role": "user", "content": "hello", "files": [payload]},
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert "error" in data

    def test_safe_relative_path_not_rejected_as_traversal(
        self, client: FlaskClient, tmp_path, monkeypatch
    ):
        """A relative path within workspace must not be rejected for traversal.

        The request may still fail (file doesn't exist, etc.) but the 400
        must not be due to the traversal guard.
        """
        self._make_conv(tmp_path, monkeypatch)
        response = client.post(
            "/api/v2/conversations/test-conv",
            json={"role": "user", "content": "hello", "files": ["data.txt"]},
        )
        if response.status_code == 400:
            data = response.get_json()
            assert data is None or "escapes workspace" not in data.get("error", "")
            assert data is None or "Absolute file paths" not in data.get("error", "")


class TestValidConversationIdAccepted:
    """Valid conversation_ids must not be rejected by path traversal checks."""

    def test_simple_name(self, client: FlaskClient):
        """A valid name passes validation (may fail later with 404/etc, not 400 traversal)."""
        response = client.get("/api/v2/conversations/valid-conv-name/workspace")
        # Should not be rejected as traversal — the error (if any) will be
        # about the conversation not existing, not about invalid ID
        if response.status_code == 400:
            data = response.get_json()
            assert data["error"] != "Invalid conversation_id"

    def test_name_with_numbers(self, client: FlaskClient):
        response = client.get("/api/v2/conversations/test-2026-04-03/workspace")
        if response.status_code == 400:
            data = response.get_json()
            assert data["error"] != "Invalid conversation_id"

    def test_name_with_dots_no_traversal(self, client: FlaskClient):
        """A single dot is fine (not '..')."""
        response = client.get("/api/v2/conversations/test.conv.name/workspace")
        if response.status_code == 400:
            data = response.get_json()
            assert data["error"] != "Invalid conversation_id"


BRANCH_TRAVERSAL_PAYLOADS = [
    "../../../etc/passwd",
    "..\\..\\secret",
    "..",
    "main/../../secret",
]


def _assert_branch_rejected(response):
    """Assert the response is a 400 with the branch validation error message."""
    assert response.status_code == 400
    data = response.get_json()
    assert data is not None
    assert data["error"] == "Invalid branch name"


class TestBranchParameterValidation:
    """Branch parameters in request bodies must reject path traversal.

    Tested via the generate endpoint (POST /conversations/:id) which reaches
    branch validation after conversation_id validation. The step endpoint
    requires a live session, so branch validation there is tested via the
    unit test for _validate_branch below.
    """

    @pytest.mark.parametrize("payload", BRANCH_TRAVERSAL_PAYLOADS)
    def test_generate_rejects_branch_traversal(self, client: FlaskClient, payload: str):
        """POST /conversations/:id with traversal branch should be rejected."""
        response = client.post(
            "/api/v2/conversations/test-conv",
            json={
                "role": "user",
                "content": "hello",
                "branch": payload,
            },
        )
        _assert_branch_rejected(response)

    def test_valid_branch_accepted(self, client: FlaskClient):
        """Valid branch names like 'main' or 'feature-1' should not be rejected."""
        response = client.post(
            "/api/v2/conversations/test-conv",
            json={
                "role": "user",
                "content": "hello",
                "branch": "main",
            },
        )
        # Should not be rejected as traversal
        if response.status_code == 400:
            data = response.get_json()
            assert data["error"] != "Invalid branch name"


class TestAvatarPathSecurity:
    """Avatar endpoints must not serve non-image files."""

    def test_user_avatar_rejects_non_image_extension(
        self, client: FlaskClient, tmp_path, monkeypatch
    ):
        """User avatar path pointing to a non-image file must be rejected."""
        from unittest.mock import MagicMock

        fake_key = tmp_path / "id_rsa"
        fake_key.write_text("PRIVATE KEY")

        mock_config = MagicMock()
        mock_config.user.avatar = str(fake_key)

        monkeypatch.setattr("gptme.server.api_v2.load_user_config", lambda: mock_config)
        response = client.get("/api/v2/user/avatar")
        assert response.status_code == 400
        data = response.get_json()
        assert "image" in data["error"].lower()

    def test_user_avatar_accepts_image_extension(
        self, client: FlaskClient, tmp_path, monkeypatch
    ):
        """User avatar path pointing to a valid image file must be served."""
        from unittest.mock import MagicMock

        fake_img = tmp_path / "avatar.png"
        fake_img.write_bytes(_VALID_PNG)

        mock_config = MagicMock()
        mock_config.user.avatar = str(fake_img)

        monkeypatch.setattr("gptme.server.api_v2.load_user_config", lambda: mock_config)
        response = client.get("/api/v2/user/avatar")
        assert response.status_code == 200

    def test_user_avatar_rejects_dotfile_without_image_ext(
        self, client: FlaskClient, tmp_path, monkeypatch
    ):
        """Files like .env or .bashrc must be rejected even if they exist."""
        from unittest.mock import MagicMock

        fake_env = tmp_path / ".env"
        fake_env.write_text("SECRET=value")

        mock_config = MagicMock()
        mock_config.user.avatar = str(fake_env)

        monkeypatch.setattr("gptme.server.api_v2.load_user_config", lambda: mock_config)
        response = client.get("/api/v2/user/avatar")
        assert response.status_code == 400

    def test_agent_avatar_by_path_rejects_non_image_extension(
        self, client: FlaskClient, tmp_path, monkeypatch, auth_headers
    ):
        """Agent avatar endpoint must reject non-image files inside the workspace."""
        from unittest.mock import MagicMock

        agent_dir = tmp_path / "agent"
        agent_dir.mkdir()
        fake_key = agent_dir / "id_rsa"
        fake_key.write_text("PRIVATE KEY")

        mock_config = MagicMock()
        mock_config.agent.avatar = "id_rsa"

        monkeypatch.setattr(
            "gptme.server.api_v2.get_project_config",
            lambda path, quiet=True: mock_config,
        )
        response = client.get(
            f"/api/v2/agents/avatar?path={agent_dir}",
            headers=auth_headers,
        )
        assert response.status_code == 400
        data = response.get_json()
        assert "image" in data["error"].lower()

    def test_agent_avatar_by_path_accepts_image_extension(
        self, client: FlaskClient, tmp_path, monkeypatch, auth_headers
    ):
        """Agent avatar endpoint should still serve valid image files."""
        from unittest.mock import MagicMock

        agent_dir = tmp_path / "agent"
        agent_dir.mkdir()
        fake_img = agent_dir / "avatar.png"
        fake_img.write_bytes(_VALID_PNG)

        mock_config = MagicMock()
        mock_config.agent.avatar = "avatar.png"

        monkeypatch.setattr(
            "gptme.server.api_v2.get_project_config",
            lambda path, quiet=True: mock_config,
        )
        response = client.get(
            f"/api/v2/agents/avatar?path={agent_dir}",
            headers=auth_headers,
        )
        assert response.status_code == 200

    def test_agent_avatar_serves_validated_handle_not_reopened(
        self, client: FlaskClient, tmp_path, monkeypatch, auth_headers
    ):
        """A rename after validation must not swap the served bytes.

        The route validates the opened handle; reopening the path by name to
        serve it leaves a window where a non-image file renamed over the avatar
        is sent as ``image/png``.
        """
        from unittest.mock import MagicMock

        import gptme.server.api_v2 as api_v2

        agent_dir = tmp_path / "agent"
        agent_dir.mkdir()
        avatar = agent_dir / "avatar.png"
        avatar.write_bytes(_VALID_PNG)
        secret = agent_dir / "secret.txt"
        secret.write_text("SECRET")

        real_validate = api_v2._is_valid_image_content

        def validate_then_swap(path, fobj=None):
            valid = real_validate(path, fobj)
            if valid:
                secret.rename(avatar)  # non-image now sits at the avatar name
            return valid

        monkeypatch.setattr(api_v2, "_is_valid_image_content", validate_then_swap)

        mock_config = MagicMock()
        mock_config.agent.avatar = "avatar.png"
        monkeypatch.setattr(
            "gptme.server.api_v2.get_project_config",
            lambda path, quiet=True: mock_config,
        )
        response = client.get(
            f"/api/v2/agents/avatar?path={agent_dir}",
            headers=auth_headers,
        )
        assert response.status_code == 200
        assert response.data == _VALID_PNG
        assert b"SECRET" not in response.data

    def test_agent_avatar_unreadable_file_is_400_not_500(
        self, client: FlaskClient, tmp_path, monkeypatch, auth_headers
    ):
        """EACCES on the avatar is a client-visible 400, not an unhandled 500.

        ``_open_beneath`` is stubbed to raise ``PermissionError`` so the test
        is hermetic: chmod-based setups pass as root and on filesystems that
        ignore mode bits, where the branch under test would never run.
        """
        from unittest.mock import MagicMock

        import gptme.server.api_v2 as api_v2

        agent_dir = tmp_path / "agent"
        agent_dir.mkdir()
        (agent_dir / "avatar.png").write_bytes(_VALID_PNG)

        def deny(*args, **kwargs):
            raise PermissionError(13, "Permission denied")

        monkeypatch.setattr(api_v2, "_open_beneath", deny)

        mock_config = MagicMock()
        mock_config.agent.avatar = "avatar.png"
        monkeypatch.setattr(
            "gptme.server.api_v2.get_project_config",
            lambda path, quiet=True: mock_config,
        )
        response = client.get(
            f"/api/v2/agents/avatar?path={agent_dir}",
            headers=auth_headers,
        )
        assert response.status_code == 400
        assert "image" in response.get_json()["error"].lower()

    def test_conversation_agent_avatar_rejects_non_image_extension(
        self, client: FlaskClient, tmp_path, monkeypatch
    ):
        """Conversation agent avatar endpoint must reject non-image files."""
        from unittest.mock import MagicMock

        agent_dir = tmp_path / "agent"
        agent_dir.mkdir()
        fake_key = agent_dir / "id_rsa"
        fake_key.write_text("PRIVATE KEY")

        mock_chat_config = MagicMock()
        mock_chat_config.agent_config.avatar = "id_rsa"
        mock_chat_config.agent = agent_dir

        # Create the logdir and a valid conversation log so the
        # conversation-exists guards pass and the test reaches avatar
        # validation.
        from gptme.logmanager import LogManager
        from gptme.message import Message

        logs_dir = tmp_path / "logs"
        conv_logdir = logs_dir / "test-conv"
        LogManager.load(
            logdir=conv_logdir,
            initial_msgs=[Message("user", "hi")],
            create=True,
        ).write()

        monkeypatch.setattr(
            "gptme.server.api_v2.get_logs_dir",
            lambda: logs_dir,
        )
        monkeypatch.setattr(
            "gptme.server.api_v2.ChatConfig.load_or_create",
            lambda *args: mock_chat_config,
        )
        response = client.get("/api/v2/conversations/test-conv/agent/avatar")
        assert response.status_code == 400
        data = response.get_json()
        assert "image" in data["error"].lower()

    def test_user_avatar_rejects_disguised_non_image(
        self, client: FlaskClient, tmp_path, monkeypatch
    ):
        """A file with an image extension but non-image content must be rejected.

        Extension checks alone can be bypassed by renaming a file (e.g.
        ``secrets.env`` → ``avatar.jpg``).  This test ensures content-based
        validation (Pillow magic-byte detection) catches such files.
        """
        from unittest.mock import MagicMock

        disguised = tmp_path / "avatar.jpg"
        disguised.write_text("PRIVATE KEY MATERIAL\nnot a JPEG at all")

        mock_config = MagicMock()
        mock_config.user.avatar = str(disguised)

        monkeypatch.setattr("gptme.server.api_v2.load_user_config", lambda: mock_config)
        response = client.get("/api/v2/user/avatar")
        assert response.status_code == 400
        data = response.get_json()
        assert "image" in data["error"].lower()


class TestAgentCreationPathValidation:
    """Agent creation endpoint must reject paths outside the server working directory."""

    def _put_agent(self, client: FlaskClient, path: str | None = None):
        """Helper to send an agent creation request with optional path."""
        payload = {
            "name": "test-agent",
            "template_repo": "https://github.com/gptme/gptme-agent-template",
            "template_branch": "master",
            "fork_command": "./scripts/fork.sh",
        }
        if path is not None:
            payload["path"] = path
        return client.put(
            "/api/v2/agents",
            json=payload,
            content_type="application/json",
        )

    def test_rejects_absolute_path_outside_cwd(
        self, client: FlaskClient, tmp_path, monkeypatch
    ):
        """Absolute paths outside server working directory must be rejected."""
        from gptme.server import api_v2_agents

        monkeypatch.setattr(
            api_v2_agents, "INITIAL_WORKING_DIRECTORY", tmp_path.resolve()
        )
        response = self._put_agent(client, path="/tmp/evil-agent")
        assert response.status_code == 400
        data = response.get_json()
        assert data["error"] == "Path must be within the server working directory"

    def test_rejects_home_directory_path(
        self, client: FlaskClient, tmp_path, monkeypatch
    ):
        """Paths under home directory but outside cwd must be rejected."""
        from gptme.server import api_v2_agents

        monkeypatch.setattr(
            api_v2_agents, "INITIAL_WORKING_DIRECTORY", tmp_path.resolve()
        )
        response = self._put_agent(client, path="~/sneaky-agent")
        assert response.status_code == 400
        data = response.get_json()
        assert data["error"] == "Path must be within the server working directory"

    def test_rejects_traversal_in_path(
        self, client: FlaskClient, tmp_path, monkeypatch
    ):
        """Path traversal via ../ must be rejected."""
        from gptme.server import api_v2_agents

        monkeypatch.setattr(
            api_v2_agents, "INITIAL_WORKING_DIRECTORY", tmp_path.resolve()
        )
        response = self._put_agent(client, path="../../../tmp/escape")
        assert response.status_code == 400
        data = response.get_json()
        assert data["error"] == "Path must be within the server working directory"

    def test_rejects_etc_path(self, client: FlaskClient, tmp_path, monkeypatch):
        """System directories must be rejected."""
        from gptme.server import api_v2_agents

        monkeypatch.setattr(
            api_v2_agents, "INITIAL_WORKING_DIRECTORY", tmp_path.resolve()
        )
        response = self._put_agent(client, path="/etc/gptme-agent")
        assert response.status_code == 400
        data = response.get_json()
        assert data["error"] == "Path must be within the server working directory"

    @pytest.mark.parametrize("body", [[], [1, 2, 3], "string", 42])
    def test_rejects_non_object_json_body(self, client: FlaskClient, body: object):
        """Agent creation should reject non-object JSON bodies with 400."""
        response = client.put(
            "/api/v2/agents",
            json=body,
            content_type="application/json",
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert data["error"] == "Request body must be a JSON object"

    def test_rejects_name_that_slugifies_to_empty(
        self, client: FlaskClient, tmp_path, monkeypatch
    ):
        """Names that produce an empty slug must be rejected to prevent workspace-at-cwd."""
        from gptme.server import api_v2_agents

        monkeypatch.setattr(
            api_v2_agents, "INITIAL_WORKING_DIRECTORY", tmp_path.resolve()
        )
        # "@#$%" slugifies to "" — INITIAL_WORKING_DIRECTORY / "" == INITIAL_WORKING_DIRECTORY
        payload = {
            "name": "@#$%",
            "template_repo": "https://github.com/gptme/gptme-agent-template",
            "template_branch": "master",
            "fork_command": "./scripts/fork.sh",
        }
        response = client.put(
            "/api/v2/agents",
            json=payload,
            content_type="application/json",
        )
        assert response.status_code == 400
        data = response.get_json()
        assert "alphanumeric" in data["error"].lower()


class TestConversationIdLengthValidation:
    """conversation_id values longer than NAME_MAX must return 400, not 500.

    Linux filesystems (ext4, xfs) raise OSError ENAMETOOLONG for path components
    longer than NAME_MAX (typically 255).  The server used to catch only
    FileNotFoundError, so an over-long ID triggered an unhandled 500.
    """

    def test_too_long_id_returns_400_not_500(self, client: FlaskClient):
        """A 256-char conversation_id must return 400, not 500 (OSError)."""
        long_id = "a" * 256
        response = client.get(f"/api/v2/conversations/{long_id}")
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert "too long" in data["error"]

    def test_exactly_255_chars_is_accepted(self, client: FlaskClient):
        """A 255-char ID is at the limit and must not be rejected by length check."""
        ok_id = "a" * 255
        response = client.get(f"/api/v2/conversations/{ok_id}")
        # Must not crash (500) and must not be rejected for length
        assert response.status_code != 500
        if response.status_code == 400:
            data = response.get_json()
            assert data is None or "too long" not in data.get("error", "")

    def test_very_long_id_unit(self):
        """Unit test: _validate_conversation_id returns error for over-limit IDs."""
        from gptme.server.api_v2_common import _validate_conversation_id
        from gptme.server.app import create_app

        app = create_app()
        with app.app_context():
            result = _validate_conversation_id("a" * 256)
            assert result is not None
            _response, status_code = result
            assert status_code == 400

    def test_255_char_id_passes_unit(self):
        """Unit test: _validate_conversation_id accepts IDs up to 255 chars."""
        from gptme.server.api_v2_common import _validate_conversation_id
        from gptme.server.app import create_app

        app = create_app()
        with app.app_context():
            assert _validate_conversation_id("a" * 255) is None

    def test_whitespace_only_id_rejected_unit(self):
        """Whitespace-only conversation IDs must be rejected before hitting disk."""
        from gptme.server.api_v2_common import _validate_conversation_id
        from gptme.server.app import create_app

        app = create_app()
        with app.app_context():
            result = _validate_conversation_id("   ")
            assert result is not None
            _response, status_code = result
            assert status_code == 400

    @pytest.mark.parametrize(
        "bad_id", [" leading", "trailing ", "foo\tbar", "foo\nbar"]
    )
    def test_control_or_edge_whitespace_id_rejected_unit(self, bad_id: str):
        """Control chars and edge whitespace should fail before filesystem access."""
        from gptme.server.api_v2_common import _validate_conversation_id
        from gptme.server.app import create_app

        app = create_app()
        with app.app_context():
            result = _validate_conversation_id(bad_id)
            assert result is not None
            _response, status_code = result
            assert status_code == 400

    def test_multibyte_over_limit_rejected(self):
        """Multi-byte chars counted by UTF-8 bytes, not code points.

        255 CJK chars = 765 bytes > NAME_MAX and must be rejected even though
        len() == 255 (code points).
        """
        from gptme.server.api_v2_common import _validate_conversation_id
        from gptme.server.app import create_app

        app = create_app()
        with app.app_context():
            # Each CJK char is 3 UTF-8 bytes; 85 * 3 = 255 bytes (at limit, OK)
            assert _validate_conversation_id("あ" * 85) is None
            # 86 * 3 = 258 bytes (over limit, must reject)
            result = _validate_conversation_id("あ" * 86)
            assert result is not None
            _response, status_code = result
            assert status_code == 400


class TestBranchLengthValidation:
    """Branch names longer than NAME_MAX must return 400, not 500."""

    def test_too_long_branch_unit(self):
        """Unit test: _validate_branch returns error for over-limit names.

        Effective limit is NAME_MAX - len(".jsonl") = 249 bytes because the
        on-disk filename is ``{branch}.jsonl``.
        """
        from gptme.server.api_v2_common import _validate_branch
        from gptme.server.app import create_app

        app = create_app()
        with app.app_context():
            result = _validate_branch("b" * 250)
            assert result is not None
            _response, status_code = result
            assert status_code == 400

    def test_249_char_branch_passes_unit(self):
        """Unit test: _validate_branch accepts names up to 249 bytes.

        249 bytes is the effective limit: NAME_MAX (255) minus the 6-byte
        ``.jsonl`` suffix that is appended when the branch is stored on disk.
        """
        from gptme.server.api_v2_common import _validate_branch
        from gptme.server.app import create_app

        app = create_app()
        with app.app_context():
            # 249 bytes: at the effective limit — must pass
            assert _validate_branch("b" * 249) is None
            # 250 bytes: one over the limit — must be rejected
            result = _validate_branch("b" * 250)
            assert result is not None
            _response, status_code = result
            assert status_code == 400

    def test_multibyte_branch_over_limit_rejected(self):
        """Multi-byte branch names counted by UTF-8 bytes, not code points.

        Effective limit is 249 bytes (NAME_MAX - len(".jsonl")).
        Each CJK char is 3 UTF-8 bytes, so 83 chars = 249 bytes (OK),
        84 chars = 252 bytes (over limit).
        """
        from gptme.server.api_v2_common import _validate_branch
        from gptme.server.app import create_app

        app = create_app()
        with app.app_context():
            # 83 CJK chars = 249 bytes (at effective limit, OK)
            assert _validate_branch("あ" * 83) is None
            # 84 CJK chars = 252 bytes (over effective limit, must reject)
            result = _validate_branch("あ" * 84)
            assert result is not None
            _response, status_code = result
            assert status_code == 400

    def test_too_long_branch_via_endpoint(self, client: FlaskClient):
        """Over-limit branch name in generate request must return 400.

        Effective limit is 249 bytes; 250 bytes must be rejected.
        """
        response = client.post(
            "/api/v2/conversations/test-conv",
            json={
                "role": "user",
                "content": "hello",
                "branch": "b" * 250,
            },
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert "too long" in data["error"]


class TestValidateBranchUnit:
    """Unit tests for _validate_branch function (requires Flask app context)."""

    def test_rejects_traversal_payloads(self):
        """All traversal payloads must be rejected by _validate_branch."""
        from gptme.server.api_v2_common import _validate_branch
        from gptme.server.app import create_app

        app = create_app()
        with app.app_context():
            for payload in BRANCH_TRAVERSAL_PAYLOADS:
                assert _validate_branch(payload) is not None, (
                    f"Should reject: {payload}"
                )

    def test_accepts_valid_names(self):
        """Valid branch names should pass validation."""
        from gptme.server.api_v2_common import _validate_branch
        from gptme.server.app import create_app

        app = create_app()
        with app.app_context():
            for name in ["main", "feature-1", "my_branch", "v2.0"]:
                assert _validate_branch(name) is None, f"Should accept: {name}"

    def test_rejects_null_branch(self):
        """A null branch value must be rejected with 400, not raise TypeError (500)."""
        from gptme.server.api_v2_common import _validate_branch
        from gptme.server.app import create_app

        app = create_app()
        with app.app_context():
            result = _validate_branch(None)
            assert result is not None, "Should reject None branch"
            _response, status_code = result
            assert status_code == 400

    def test_rejects_non_string_branch(self):
        """Non-string branch values (int, list) must be rejected with 400."""
        from gptme.server.api_v2_common import _validate_branch
        from gptme.server.app import create_app

        app = create_app()
        with app.app_context():
            for value in [123, [], {}, True]:
                result = _validate_branch(value)
                assert result is not None, f"Should reject non-string: {value!r}"
                _response, status_code = result
                assert status_code == 400


@pytest.mark.skipif(
    not hasattr(os, "O_NOFOLLOW") or os.open not in os.supports_dir_fd,
    reason="needs dir_fd and O_NOFOLLOW",
)
def test_agent_avatar_swap_after_check_is_not_followed(
    client: FlaskClient, tmp_path, monkeypatch, auth_headers
):
    """A symlink swapped in after the avatar's containment and content checks
    must not make the endpoint serve an image outside the agent directory."""
    from unittest.mock import MagicMock

    from gptme.server import api_v2

    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    avatar = agent_dir / "avatar.png"
    avatar.write_bytes(_VALID_PNG)
    outside = tmp_path / "outside.png"
    outside.write_bytes(_VALID_PNG + b"OUTSIDE")

    mock_config = MagicMock()
    mock_config.agent.avatar = "avatar.png"
    monkeypatch.setattr(
        "gptme.server.api_v2.get_project_config",
        lambda path, quiet=True: mock_config,
    )
    real_check = api_v2._is_valid_image_content

    def check_then_swap(path, fobj=None):
        ok = real_check(path, fobj)
        avatar.unlink()
        avatar.symlink_to(outside)
        return ok

    monkeypatch.setattr(api_v2, "_is_valid_image_content", check_then_swap)
    response = client.get(
        f"/api/v2/agents/avatar?path={agent_dir}", headers=auth_headers
    )
    assert b"OUTSIDE" not in response.data
    # The route serves the handle it already validated, so a swap after the
    # check yields the original bytes rather than the outside target.
    assert response.status_code == 200
    assert response.data == _VALID_PNG


def test_agent_avatar_mimetype_follows_requested_extension(
    client: FlaskClient, tmp_path, monkeypatch, auth_headers
):
    """A symlinked avatar keeps the MIME type of the extension that passed the
    allow-list, instead of the symlink target's extensionless name."""
    from unittest.mock import MagicMock

    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    target = agent_dir / "avatar-data"  # no extension: guess_type() gives None
    target.write_bytes(_VALID_PNG)
    (agent_dir / "avatar.png").symlink_to(target)

    mock_config = MagicMock()
    mock_config.agent.avatar = "avatar.png"
    monkeypatch.setattr(
        "gptme.server.api_v2.get_project_config",
        lambda path, quiet=True: mock_config,
    )

    response = client.get(
        f"/api/v2/agents/avatar?path={agent_dir}", headers=auth_headers
    )
    assert response.status_code == 200
    assert response.content_type.startswith("image/png")
    assert response.data == _VALID_PNG


def test_agent_avatar_rejects_non_image_content(
    client: FlaskClient, tmp_path, monkeypatch, auth_headers
):
    """Content validation reads the same handle the route would serve."""
    from unittest.mock import MagicMock

    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    (agent_dir / "avatar.png").write_bytes(b"not an image")

    mock_config = MagicMock()
    mock_config.agent.avatar = "avatar.png"
    monkeypatch.setattr(
        "gptme.server.api_v2.get_project_config",
        lambda path, quiet=True: mock_config,
    )

    response = client.get(
        f"/api/v2/agents/avatar?path={agent_dir}", headers=auth_headers
    )
    assert response.status_code == 400


def test_agent_avatar_served_when_protected_open_unavailable(
    client: FlaskClient, tmp_path, monkeypatch, auth_headers
):
    """Platforms without dir_fd/O_NOFOLLOW still serve the avatar."""
    from unittest.mock import MagicMock

    from gptme.server import api_v2

    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    (agent_dir / "avatar.png").write_bytes(_VALID_PNG)

    mock_config = MagicMock()
    mock_config.agent.avatar = "avatar.png"
    monkeypatch.setattr(
        "gptme.server.api_v2.get_project_config",
        lambda path, quiet=True: mock_config,
    )
    monkeypatch.setattr(api_v2, "_open_beneath", lambda root, path: None)

    response = client.get(
        f"/api/v2/agents/avatar?path={agent_dir}", headers=auth_headers
    )
    assert response.status_code == 200
    assert response.data == _VALID_PNG


def test_agent_avatar_unreadable_without_protected_open_is_400(
    client: FlaskClient, tmp_path, monkeypatch, auth_headers
):
    """Without a protected open, an unreadable avatar is still a 400, not a 500."""
    from unittest.mock import MagicMock

    from gptme.server import api_v2

    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    (agent_dir / "avatar.png").write_bytes(_VALID_PNG)

    mock_config = MagicMock()
    mock_config.agent.avatar = "avatar.png"
    monkeypatch.setattr(
        "gptme.server.api_v2.get_project_config",
        lambda path, quiet=True: mock_config,
    )
    monkeypatch.setattr(api_v2, "_open_beneath", lambda root, path: None)

    def deny(*args, **kwargs):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(api_v2, "open", deny, raising=False)
    response = client.get(
        f"/api/v2/agents/avatar?path={agent_dir}", headers=auth_headers
    )
    assert response.status_code == 400


def test_conversation_agent_avatar_unreadable_without_protected_open_is_400(
    client: FlaskClient, tmp_path, monkeypatch, auth_headers
):
    """The conversation avatar route has the same unprotected-open handling."""
    import shutil
    from types import SimpleNamespace
    from uuid import uuid4

    from gptme.logmanager import LogManager
    from gptme.server import api_v2

    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    (agent_dir / "avatar.png").write_bytes(_VALID_PNG)

    convname = f"test-avatar-{uuid4().hex[:8]}"
    assert (
        client.put(
            f"/api/v2/conversations/{convname}", json={"prompt": "avatar test"}
        ).status_code
        == 200
    )
    manager = LogManager.load(convname, lock=False)
    try:
        chat_config = SimpleNamespace(
            agent=agent_dir,
            agent_config=SimpleNamespace(avatar="avatar.png"),
        )
        monkeypatch.setattr(
            api_v2.ChatConfig,
            "load_or_create",
            classmethod(lambda cls, logdir: chat_config),
        )
        monkeypatch.setattr(api_v2, "_open_beneath", lambda root, path: None)

        def deny(*args, **kwargs):
            raise PermissionError(13, "Permission denied")

        monkeypatch.setattr(api_v2, "open", deny, raising=False)
        response = client.get(
            f"/api/v2/conversations/{convname}/agent/avatar", headers=auth_headers
        )
        assert response.status_code == 400
    finally:
        shutil.rmtree(manager.logdir, ignore_errors=True)


def test_conversation_agent_avatar_served(
    client: FlaskClient, tmp_path, monkeypatch, auth_headers
):
    """The conversation avatar route serves the validated handle."""
    import shutil
    from types import SimpleNamespace
    from uuid import uuid4

    from gptme.logmanager import LogManager
    from gptme.server import api_v2

    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    (agent_dir / "avatar.png").write_bytes(_VALID_PNG)

    convname = f"test-avatar-{uuid4().hex[:8]}"
    assert (
        client.put(
            f"/api/v2/conversations/{convname}", json={"prompt": "avatar test"}
        ).status_code
        == 200
    )
    manager = LogManager.load(convname, lock=False)
    try:
        chat_config = SimpleNamespace(
            agent=agent_dir,
            agent_config=SimpleNamespace(avatar="avatar.png"),
        )
        monkeypatch.setattr(
            api_v2.ChatConfig,
            "load_or_create",
            classmethod(lambda cls, logdir: chat_config),
        )
        response = client.get(
            f"/api/v2/conversations/{convname}/agent/avatar", headers=auth_headers
        )
        assert response.status_code == 200
        assert response.content_type.startswith("image/png")
        assert response.data == _VALID_PNG
    finally:
        if manager.logdir.exists():
            shutil.rmtree(manager.logdir)


def test_conversation_agent_avatar_open_paths(
    client: FlaskClient, tmp_path, monkeypatch, auth_headers
):
    """The conversation avatar route handles a swapped file, an unavailable
    protected open, and invalid image content."""
    import shutil
    from types import SimpleNamespace
    from uuid import uuid4

    from gptme.logmanager import LogManager
    from gptme.server import api_v2

    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    avatar = agent_dir / "avatar.png"
    avatar.write_bytes(_VALID_PNG)

    convname = f"test-avatar-{uuid4().hex[:8]}"
    assert (
        client.put(
            f"/api/v2/conversations/{convname}", json={"prompt": "avatar test"}
        ).status_code
        == 200
    )
    manager = LogManager.load(convname, lock=False)
    url = f"/api/v2/conversations/{convname}/agent/avatar"
    try:
        chat_config = SimpleNamespace(
            agent=agent_dir,
            agent_config=SimpleNamespace(avatar="avatar.png"),
        )
        monkeypatch.setattr(
            api_v2.ChatConfig,
            "load_or_create",
            classmethod(lambda cls, logdir: chat_config),
        )

        def raise_missing(root, path):
            raise FileNotFoundError(path)

        with monkeypatch.context() as m:
            m.setattr(api_v2, "_open_beneath", raise_missing)
            assert client.get(url, headers=auth_headers).status_code == 404

        with monkeypatch.context() as m:
            m.setattr(api_v2, "_open_beneath", lambda root, path: None)
            assert client.get(url, headers=auth_headers).status_code == 200

        avatar.write_bytes(b"not an image")
        assert client.get(url, headers=auth_headers).status_code == 400
    finally:
        shutil.rmtree(manager.logdir, ignore_errors=True)


def test_agent_avatar_swap_before_open_returns_404(
    client: FlaskClient, tmp_path, monkeypatch, auth_headers
):
    """A file removed between the checks and the open is a 404, not a 500."""
    from unittest.mock import MagicMock

    from gptme.server import api_v2

    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    (agent_dir / "avatar.png").write_bytes(_VALID_PNG)

    mock_config = MagicMock()
    mock_config.agent.avatar = "avatar.png"
    monkeypatch.setattr(
        "gptme.server.api_v2.get_project_config",
        lambda path, quiet=True: mock_config,
    )

    def raise_missing(root, path):
        raise FileNotFoundError(path)

    monkeypatch.setattr(api_v2, "_open_beneath", raise_missing)
    response = client.get(
        f"/api/v2/agents/avatar?path={agent_dir}", headers=auth_headers
    )
    assert response.status_code == 404


def test_conversation_snapshot_under_symlinked_logdir_uses_protected_open(
    client: FlaskClient, tmp_path, monkeypatch, auth_headers
):
    """Snapshot files under a symlinked logdir must still pass a serve_root to _open_beneath."""
    from types import SimpleNamespace

    from gptme.server import workspace_api

    real_logs = tmp_path / "real_logs"
    conv_dir = real_logs / "conv1"
    (conv_dir / "files").mkdir(parents=True)
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()

    # Store a snapshot under a different extension than the requested URL so
    # serve_conversation_file takes the get_stored_path() fallback branch.
    digest = "a" * 16
    snapshot_file = conv_dir / "files" / f"{digest}.png"
    snapshot_file.write_bytes(b"snapshot-bytes")

    sym_logs = tmp_path / "sym_logs"
    sym_logs.symlink_to(real_logs)
    sym_logdir = sym_logs / "conv1"

    fake_manager = SimpleNamespace(logdir=sym_logdir, workspace=workspace_dir)
    monkeypatch.setattr(workspace_api, "_find_conversation", lambda cid: fake_manager)

    seen_roots: list = []
    real_open_beneath = workspace_api._open_beneath

    def spy_open_beneath(root, path):
        seen_roots.append(root)
        return real_open_beneath(root, path)

    monkeypatch.setattr(workspace_api, "_open_beneath", spy_open_beneath)

    response = client.get(
        f"/api/v2/conversations/conv1/files/files/{digest}.jpg",
        headers=auth_headers,
    )
    assert response.status_code == 200
    assert response.data == b"snapshot-bytes"
    assert seen_roots == [sym_logdir]


def test_conversation_snapshot_symlink_escape_under_symlinked_logdir_returns_404(
    client: FlaskClient, tmp_path, monkeypatch, auth_headers
):
    """A symlinked snapshot pointing outside a symlinked logdir must return 404."""
    from types import SimpleNamespace

    from gptme.server import workspace_api

    secret = tmp_path / "secret.txt"
    secret.write_text("top-secret")

    real_logs = tmp_path / "real_logs"
    conv_dir = real_logs / "conv1"
    (conv_dir / "files").mkdir(parents=True)
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()

    digest = "b" * 16
    (conv_dir / "files" / f"{digest}.png").symlink_to(secret)

    sym_logs = tmp_path / "sym_logs"
    sym_logs.symlink_to(real_logs)
    sym_logdir = sym_logs / "conv1"

    fake_manager = SimpleNamespace(logdir=sym_logdir, workspace=workspace_dir)
    monkeypatch.setattr(workspace_api, "_find_conversation", lambda cid: fake_manager)

    response = client.get(
        f"/api/v2/conversations/conv1/files/files/{digest}.jpg",
        headers=auth_headers,
    )
    assert response.status_code == 404
    assert b"top-secret" not in response.data


def test_conversation_snapshot_symlink_to_internal_config_returns_404(
    client: FlaskClient, tmp_path, monkeypatch, auth_headers
):
    """A symlinked snapshot pointing to ../config.toml inside logdir must return 404."""
    from types import SimpleNamespace

    from gptme.server import workspace_api

    real_logs = tmp_path / "real_logs"
    conv_dir = real_logs / "conv1"
    (conv_dir / "files").mkdir(parents=True)
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()

    config_toml = conv_dir / "config.toml"
    config_toml.write_text('mcp_secret = "super-secret-token"\n')

    digest = "c" * 16
    (conv_dir / "files" / f"{digest}.png").symlink_to(config_toml)

    fake_manager = SimpleNamespace(logdir=conv_dir.resolve(), workspace=workspace_dir)
    monkeypatch.setattr(workspace_api, "_find_conversation", lambda cid: fake_manager)

    response = client.get(
        f"/api/v2/conversations/conv1/files/files/{digest}.jpg",
        headers=auth_headers,
    )
    assert response.status_code == 404
    assert b"super-secret-token" not in response.data
