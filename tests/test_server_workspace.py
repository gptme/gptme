"""Tests for the workspace API endpoints.

Tests browse_workspace and preview_file endpoints, including:
- Directory listing with hidden files
- File metadata
- File preview (text, binary, images)
- Path traversal protection
- Error handling
"""

import io
import os
import shutil
from pathlib import Path
from uuid import uuid4

import pytest

# Skip if flask not installed
pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from flask.testing import FlaskClient  # fmt: skip
from server_upload_streams import (  # fmt: skip
    MAX_STREAM_READ,
    record_server_stream_reads,
)

from gptme.server.workspace_api import (  # fmt: skip
    WorkspaceFile,
    list_directory,
    safe_workspace_path,
)

# Mark tests that require the server and add timeouts
pytestmark = [pytest.mark.timeout(10)]


def _replace_workspace_link(workspace_link: Path, target: Path) -> None:
    """Replace a conversation workspace path with a symlink for test setup."""
    if workspace_link.is_symlink() or workspace_link.is_file():
        workspace_link.unlink()
    elif workspace_link.is_dir():
        shutil.rmtree(workspace_link)
    workspace_link.symlink_to(target)


# ============================================================
# Unit tests for helper functions
# ============================================================


class TestSafeWorkspacePath:
    """Tests for the safe_workspace_path function."""

    def test_no_subpath_returns_workspace(self, tmp_path: Path):
        """With no subpath, returns the workspace root."""
        result = safe_workspace_path(tmp_path)
        assert result == tmp_path.resolve()

    def test_none_subpath_returns_workspace(self, tmp_path: Path):
        """None subpath returns the workspace root."""
        result = safe_workspace_path(tmp_path, None)
        assert result == tmp_path.resolve()

    def test_valid_subpath(self, tmp_path: Path):
        """Valid subpath resolves within workspace."""
        subdir = tmp_path / "subdir"
        subdir.mkdir()
        result = safe_workspace_path(tmp_path, "subdir")
        assert result == subdir.resolve()

    def test_nested_subpath(self, tmp_path: Path):
        """Nested subpath resolves correctly."""
        nested = tmp_path / "a" / "b" / "c"
        nested.mkdir(parents=True)
        result = safe_workspace_path(tmp_path, "a/b/c")
        assert result == nested.resolve()

    def test_path_traversal_blocked(self, tmp_path: Path):
        """Path traversal with .. is blocked."""
        with pytest.raises(ValueError, match="Path escapes workspace"):
            safe_workspace_path(tmp_path, "../../../etc/passwd")

    def test_path_traversal_mixed(self, tmp_path: Path):
        """Mixed path with traversal that escapes is blocked."""
        with pytest.raises(ValueError, match="Path escapes workspace"):
            safe_workspace_path(tmp_path, "subdir/../../..")

    def test_path_traversal_within_workspace_ok(self, tmp_path: Path):
        """Path with .. that stays within workspace is allowed."""
        subdir = tmp_path / "a" / "b"
        subdir.mkdir(parents=True)
        # a/b/../b stays within workspace
        result = safe_workspace_path(tmp_path, "a/b/../b")
        assert result == subdir.resolve()

    def test_absolute_path_in_subpath(self, tmp_path: Path):
        """Absolute path in subpath resolves relative to workspace."""
        # Path("/foo") joined with workspace still resolves
        # The behavior depends on pathlib: (workspace / "/foo") = Path("/foo")
        # which would escape workspace
        with pytest.raises(ValueError, match="Path escapes workspace"):
            safe_workspace_path(tmp_path, "/etc/passwd")

    def test_empty_string_subpath(self, tmp_path: Path):
        """Empty string subpath returns workspace root."""
        result = safe_workspace_path(tmp_path, "")
        assert result == tmp_path.resolve()

    def test_symlink_escape_blocked(self, tmp_path: Path):
        """Symlink that escapes workspace is blocked."""
        # Create a symlink pointing outside workspace
        link = tmp_path / "escape_link"
        link.symlink_to("/tmp")
        with pytest.raises(ValueError, match="Path escapes workspace"):
            safe_workspace_path(tmp_path, "escape_link")


class TestWorkspaceFile:
    """Tests for the WorkspaceFile dataclass."""

    def test_is_dir(self, tmp_path: Path):
        """Test is_dir property."""
        subdir = tmp_path / "mydir"
        subdir.mkdir()
        wf = WorkspaceFile(subdir, tmp_path)
        assert wf.is_dir is True

    def test_is_not_dir(self, tmp_path: Path):
        """Test is_dir property for regular file."""
        f = tmp_path / "file.txt"
        f.write_text("hello")
        wf = WorkspaceFile(f, tmp_path)
        assert wf.is_dir is False

    def test_is_hidden(self, tmp_path: Path):
        """Test hidden file detection."""
        hidden = tmp_path / ".hidden"
        hidden.write_text("secret")
        wf = WorkspaceFile(hidden, tmp_path)
        assert wf.is_hidden is True

    def test_is_not_hidden(self, tmp_path: Path):
        """Test non-hidden file detection."""
        visible = tmp_path / "visible.txt"
        visible.write_text("hello")
        wf = WorkspaceFile(visible, tmp_path)
        assert wf.is_hidden is False

    def test_relative_path(self, tmp_path: Path):
        """Test relative_path property."""
        nested = tmp_path / "a" / "b" / "file.txt"
        nested.parent.mkdir(parents=True)
        nested.write_text("content")
        wf = WorkspaceFile(nested, tmp_path)
        assert wf.relative_path == "a/b/file.txt"

    def test_relative_path_root(self, tmp_path: Path):
        """Test relative_path for file at workspace root."""
        f = tmp_path / "root.txt"
        f.write_text("content")
        wf = WorkspaceFile(f, tmp_path)
        assert wf.relative_path == "root.txt"

    def test_mime_type_text(self, tmp_path: Path):
        """Test MIME type for text file."""
        f = tmp_path / "file.txt"
        f.write_text("hello")
        wf = WorkspaceFile(f, tmp_path)
        assert wf.mime_type is not None
        assert "text" in wf.mime_type

    def test_mime_type_python(self, tmp_path: Path):
        """Test MIME type for Python file."""
        f = tmp_path / "script.py"
        f.write_text("print('hello')")
        wf = WorkspaceFile(f, tmp_path)
        # Python files may return text/x-python or similar
        assert wf.mime_type is not None

    def test_mime_type_json(self, tmp_path: Path):
        """Test MIME type for JSON file."""
        f = tmp_path / "data.json"
        f.write_text('{"key": "value"}')
        wf = WorkspaceFile(f, tmp_path)
        assert wf.mime_type == "application/json"

    def test_mime_type_directory(self, tmp_path: Path):
        """Test MIME type is None for directory."""
        d = tmp_path / "subdir"
        d.mkdir()
        wf = WorkspaceFile(d, tmp_path)
        assert wf.mime_type is None

    def test_mime_type_unknown(self, tmp_path: Path):
        """Test MIME type for unknown extension."""
        f = tmp_path / "file.xyz123"
        f.write_text("data")
        wf = WorkspaceFile(f, tmp_path)
        # Unknown extensions return None
        assert wf.mime_type is None

    def test_is_text_for_text_file(self, tmp_path: Path):
        """Test is_text for a text file."""
        f = tmp_path / "file.txt"
        f.write_text("hello world")
        wf = WorkspaceFile(f, tmp_path)
        assert wf.is_text is True

    def test_is_text_for_json(self, tmp_path: Path):
        """Test is_text for a JSON file."""
        f = tmp_path / "data.json"
        f.write_text('{"a": 1}')
        wf = WorkspaceFile(f, tmp_path)
        assert wf.is_text is True

    def test_is_text_for_binary(self, tmp_path: Path):
        """Test is_text for a binary file."""
        f = tmp_path / "binary.bin"
        f.write_bytes(b"\x00\x01\x02\xff\xfe\x80\x81")
        wf = WorkspaceFile(f, tmp_path)
        assert wf.is_text is False

    def test_is_text_for_utf8_without_mime(self, tmp_path: Path):
        """Test is_text fallback to content detection for unknown extension."""
        f = tmp_path / "data.customext"
        f.write_text("readable text content")
        wf = WorkspaceFile(f, tmp_path)
        assert wf.is_text is True

    def test_to_dict(self, tmp_path: Path):
        """Test to_dict returns expected structure."""
        f = tmp_path / "file.txt"
        f.write_text("hello")
        wf = WorkspaceFile(f, tmp_path)
        d = wf.to_dict()
        assert d["name"] == "file.txt"
        assert d["path"] == "file.txt"
        assert d["type"] == "file"
        assert d["size"] == 5
        assert "modified" in d
        assert "T" in d["modified"]  # ISO format

    def test_to_dict_stat_wins_over_swapped_path(self, tmp_path: Path):
        """Metadata describes the passed stat, not a by-name re-resolution.

        The preview route opens the file once and passes ``os.fstat`` of that
        handle. If the path is swapped after the containment check, deriving
        type/mime from ``self.path`` would describe the swapped-in object.
        """
        f = tmp_path / "file.json"
        f.write_text("{}")
        wf = WorkspaceFile(f, tmp_path)
        with open(f, "rb") as fh:
            st = os.fstat(fh.fileno())
            f.unlink()
            f.symlink_to(tmp_path, target_is_directory=True)
            d = wf.to_dict(st)
        assert d["type"] == "file"
        assert d["mime_type"] == "application/json"

    def test_to_dict_directory(self, tmp_path: Path):
        """Test to_dict for a directory."""
        d = tmp_path / "subdir"
        d.mkdir()
        wf = WorkspaceFile(d, tmp_path)
        result = wf.to_dict()
        assert result["name"] == "subdir"
        assert result["type"] == "directory"
        assert result["mime_type"] is None


class TestListDirectory:
    """Tests for the list_directory function."""

    def test_list_empty_dir(self, tmp_path: Path):
        """Test listing an empty directory."""
        empty = tmp_path / "empty"
        empty.mkdir()
        result = list_directory(empty, tmp_path)
        assert result == []

    def test_list_files_and_dirs(self, tmp_path: Path):
        """Test listing a directory with files and subdirectories."""
        (tmp_path / "file_b.txt").write_text("b")
        (tmp_path / "file_a.txt").write_text("a")
        (tmp_path / "subdir").mkdir()
        result = list_directory(tmp_path, tmp_path)
        # Directories should come first, then files, both sorted by name
        assert result[0]["name"] == "subdir"
        assert result[0]["type"] == "directory"
        assert result[1]["name"] == "file_a.txt"
        assert result[2]["name"] == "file_b.txt"

    def test_hidden_files_excluded_by_default(self, tmp_path: Path):
        """Test that hidden files are excluded by default."""
        (tmp_path / ".hidden").write_text("secret")
        (tmp_path / "visible.txt").write_text("hello")
        result = list_directory(tmp_path, tmp_path, show_hidden=False)
        names = [f["name"] for f in result]
        assert ".hidden" not in names
        assert "visible.txt" in names

    def test_hidden_files_included_when_requested(self, tmp_path: Path):
        """Test that hidden files are included when show_hidden=True."""
        (tmp_path / ".hidden").write_text("secret")
        (tmp_path / "visible.txt").write_text("hello")
        result = list_directory(tmp_path, tmp_path, show_hidden=True)
        names = [f["name"] for f in result]
        assert ".hidden" in names
        assert "visible.txt" in names

    def test_sort_order_dirs_first(self, tmp_path: Path):
        """Test sorting: directories before files."""
        (tmp_path / "z_file.txt").write_text("z")
        (tmp_path / "a_dir").mkdir()
        (tmp_path / "m_file.txt").write_text("m")
        (tmp_path / "b_dir").mkdir()
        result = list_directory(tmp_path, tmp_path)
        types = [f["type"] for f in result]
        # All directories should come before all files
        dir_end = max(i for i, t in enumerate(types) if t == "directory")
        file_start = min(i for i, t in enumerate(types) if t == "file")
        assert dir_end < file_start

    def test_not_a_directory_raises(self, tmp_path: Path):
        """Test that listing a file raises ValueError."""
        f = tmp_path / "file.txt"
        f.write_text("hello")
        with pytest.raises(ValueError, match="not a directory"):
            list_directory(f, tmp_path)


# ============================================================
# Integration tests for API endpoints
# ============================================================


@pytest.fixture
def workspace_conv(client: FlaskClient, tmp_path: Path):
    """Create a conversation with a workspace containing test files."""
    convname = f"test-workspace-{uuid4().hex[:8]}"

    # Create conversation
    response = client.put(
        f"/api/v2/conversations/{convname}",
        json={"prompt": "Test workspace."},
    )
    assert response.status_code == 200

    # Get the conversation's log directory and create workspace symlink
    from gptme.logmanager import LogManager

    manager = LogManager.load(convname, lock=False)

    # Create a temp workspace with test files
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    # Create test files
    (workspace / "readme.txt").write_text("Hello World")
    (workspace / "script.py").write_text("print('hello')")
    (workspace / "data.json").write_text('{"key": "value"}')
    (workspace / ".hidden").write_text("secret")

    # Create subdirectory with files
    subdir = workspace / "src"
    subdir.mkdir()
    (subdir / "main.py").write_text("def main(): pass")

    # Create binary file
    (workspace / "binary.bin").write_bytes(b"\x00\x01\x02\xff" * 100)

    # Create image file (minimal valid PNG)
    png_header = (
        b"\x89PNG\r\n\x1a\n"  # PNG signature
        b"\x00\x00\x00\rIHDR"  # IHDR chunk
        b"\x00\x00\x00\x01"  # width 1
        b"\x00\x00\x00\x01"  # height 1
        b"\x08\x02"  # bit depth 8, color type RGB
        b"\x00\x00\x00"  # compression, filter, interlace
        b"\x90wS\xde"  # CRC
        b"\x00\x00\x00\x0cIDATx"  # IDAT chunk
        b"\x9cc\xf8\x0f\x00\x00\x01\x01\x00\x05"
        b"\x18\xd8N"  # CRC
        b"\x00\x00\x00\x00IEND"  # IEND chunk
        b"\xaeB`\x82"  # CRC
    )
    (workspace / "image.png").write_bytes(png_header)

    # Create a minimal GLB file (binary glTF, version 2)
    # Header: magic 0x46546C67, version 2, length 12 (header only, no chunks)
    import struct

    glb_header = struct.pack("<III", 0x46546C67, 2, 12)
    (workspace / "model.glb").write_bytes(glb_header)

    # Symlink the workspace directory
    workspace_link = manager.logdir / "workspace"
    _replace_workspace_link(workspace_link, workspace)

    yield {
        "conversation_id": convname,
        "workspace": workspace,
    }

    # Cleanup: remove the conversation log directory
    import shutil

    if manager.logdir.exists():
        shutil.rmtree(manager.logdir)


class TestBrowseWorkspaceEndpoint:
    """Tests for the browse_workspace API endpoint."""

    def test_list_workspace_root(self, client: FlaskClient, workspace_conv):
        """Test listing workspace root directory."""
        conv_id = workspace_conv["conversation_id"]
        response = client.get(f"/api/v2/conversations/{conv_id}/workspace")
        assert response.status_code == 200
        data = response.get_json()
        assert isinstance(data, list)
        names = [f["name"] for f in data]
        assert "readme.txt" in names
        assert "script.py" in names
        assert "src" in names
        # Hidden files excluded by default
        assert ".hidden" not in names

    def test_list_workspace_with_hidden(self, client: FlaskClient, workspace_conv):
        """Test listing workspace with hidden files."""
        conv_id = workspace_conv["conversation_id"]
        response = client.get(
            f"/api/v2/conversations/{conv_id}/workspace?show_hidden=true"
        )
        assert response.status_code == 200
        data = response.get_json()
        names = [f["name"] for f in data]
        assert ".hidden" in names

    def test_list_subdirectory(self, client: FlaskClient, workspace_conv):
        """Test listing a subdirectory."""
        conv_id = workspace_conv["conversation_id"]
        response = client.get(f"/api/v2/conversations/{conv_id}/workspace/src")
        assert response.status_code == 200
        data = response.get_json()
        assert isinstance(data, list)
        names = [f["name"] for f in data]
        assert "main.py" in names

    def test_get_single_file_metadata(self, client: FlaskClient, workspace_conv):
        """Test getting metadata for a single file."""
        conv_id = workspace_conv["conversation_id"]
        response = client.get(f"/api/v2/conversations/{conv_id}/workspace/readme.txt")
        assert response.status_code == 200
        data = response.get_json()
        assert data["name"] == "readme.txt"
        assert data["type"] == "file"
        assert data["size"] == len("Hello World")

    def test_path_traversal_blocked(self, client: FlaskClient, workspace_conv):
        """Test that path traversal is blocked."""
        conv_id = workspace_conv["conversation_id"]
        response = client.get(
            f"/api/v2/conversations/{conv_id}/workspace/../../../etc/passwd"
        )
        assert response.status_code == 400
        data = response.get_json()
        assert "error" in data

    def test_nonexistent_conversation(self, client: FlaskClient):
        """Test browsing workspace of nonexistent conversation."""
        response = client.get("/api/v2/conversations/nonexistent-conv-999/workspace")
        assert response.status_code == 404

    def test_nonexistent_subpath_returns_404_without_path_leak(
        self, client: FlaskClient, workspace_conv
    ):
        """Nonexistent subpath returns 404, not 400 with internal filesystem path."""
        conv_id = workspace_conv["conversation_id"]
        response = client.get(
            f"/api/v2/conversations/{conv_id}/workspace/nonexistent-subdir"
        )
        assert response.status_code == 404
        error = response.get_json()["error"]
        # Must not expose internal filesystem paths in the error message
        assert "/" not in error, f"Internal path leaked in error: {error!r}"

    def test_file_metadata_fields(self, client: FlaskClient, workspace_conv):
        """Test that file metadata contains all expected fields."""
        conv_id = workspace_conv["conversation_id"]
        response = client.get(f"/api/v2/conversations/{conv_id}/workspace/data.json")
        assert response.status_code == 200
        data = response.get_json()
        assert "name" in data
        assert "path" in data
        assert "type" in data
        assert "size" in data
        assert "modified" in data
        assert "mime_type" in data
        assert data["mime_type"] == "application/json"

    def test_directory_listing_sorted(self, client: FlaskClient, workspace_conv):
        """Test that directory listing is sorted: dirs first, then files."""
        conv_id = workspace_conv["conversation_id"]
        response = client.get(f"/api/v2/conversations/{conv_id}/workspace")
        assert response.status_code == 200
        data = response.get_json()
        types = [f["type"] for f in data]
        # Find boundary between dirs and files
        dirs = [i for i, t in enumerate(types) if t == "directory"]
        files = [i for i, t in enumerate(types) if t == "file"]
        if dirs and files:
            assert max(dirs) < min(files)

    def test_nested_file_metadata(self, client: FlaskClient, workspace_conv):
        """Test metadata for a file in a subdirectory."""
        conv_id = workspace_conv["conversation_id"]
        response = client.get(f"/api/v2/conversations/{conv_id}/workspace/src/main.py")
        assert response.status_code == 200
        data = response.get_json()
        assert data["name"] == "main.py"
        assert data["path"] == "src/main.py"

    def test_browse_model3d_serves_raw_bytes(self, client: FlaskClient, workspace_conv):
        """GLB file served as raw bytes from browse endpoint (model-viewer base URL)."""
        conv_id = workspace_conv["conversation_id"]
        response = client.get(f"/api/v2/conversations/{conv_id}/workspace/model.glb")
        assert response.status_code == 200
        assert response.content_type.startswith("model/gltf-binary")
        # Raw bytes, not JSON metadata
        assert response.data[:4] == b"glTF"

    def test_browse_image_serves_raw_bytes(self, client: FlaskClient, workspace_conv):
        """Image file served as raw bytes from browse endpoint.

        model-viewer resolves glTF texture paths relative to the model's workspace
        URL, so the browse endpoint must return raw bytes for image files too.
        """
        conv_id = workspace_conv["conversation_id"]
        response = client.get(f"/api/v2/conversations/{conv_id}/workspace/image.png")
        assert response.status_code == 200
        assert response.content_type.startswith("image/png")
        # PNG magic bytes
        assert response.data[:4] == b"\x89PNG"

    def test_browse_bin_serves_raw_bytes(self, client: FlaskClient, workspace_conv):
        """Binary buffer (.bin) served as raw bytes from browse endpoint.

        model-viewer resolves glTF geometry buffer paths relative to the model's
        workspace URL, so the browse endpoint must return raw bytes for .bin files.
        """
        conv_id = workspace_conv["conversation_id"]
        response = client.get(f"/api/v2/conversations/{conv_id}/workspace/binary.bin")
        assert response.status_code == 200
        assert response.content_type == "application/octet-stream"
        assert len(response.data) > 0


class TestPreviewFileEndpoint:
    """Tests for the preview_file API endpoint."""

    def test_preview_text_file(self, client: FlaskClient, workspace_conv):
        """Test previewing a text file."""
        conv_id = workspace_conv["conversation_id"]
        response = client.get(
            f"/api/v2/conversations/{conv_id}/workspace/readme.txt/preview"
        )
        assert response.status_code == 200
        data = response.get_json()
        assert data["type"] == "text"
        assert data["content"] == "Hello World"

    def test_preview_python_file(self, client: FlaskClient, workspace_conv):
        """Test previewing a Python file."""
        conv_id = workspace_conv["conversation_id"]
        response = client.get(
            f"/api/v2/conversations/{conv_id}/workspace/script.py/preview"
        )
        assert response.status_code == 200
        data = response.get_json()
        assert data["type"] == "text"
        assert "print" in data["content"]

    def test_preview_json_file(self, client: FlaskClient, workspace_conv):
        """Test previewing a JSON file."""
        conv_id = workspace_conv["conversation_id"]
        response = client.get(
            f"/api/v2/conversations/{conv_id}/workspace/data.json/preview"
        )
        assert response.status_code == 200
        data = response.get_json()
        assert data["type"] == "text"
        assert '"key"' in data["content"]

    def test_preview_binary_file(self, client: FlaskClient, workspace_conv):
        """Test previewing a binary file returns metadata only."""
        conv_id = workspace_conv["conversation_id"]
        response = client.get(
            f"/api/v2/conversations/{conv_id}/workspace/binary.bin/preview"
        )
        assert response.status_code == 200
        data = response.get_json()
        assert data["type"] == "binary"
        assert "metadata" in data
        assert data["metadata"]["name"] == "binary.bin"

    def test_preview_image_file(self, client: FlaskClient, workspace_conv):
        """Test previewing an image returns binary data."""
        conv_id = workspace_conv["conversation_id"]
        response = client.get(
            f"/api/v2/conversations/{conv_id}/workspace/image.png/preview"
        )
        assert response.status_code == 200
        # Image files are returned as binary via send_file
        assert response.content_type.startswith("image/png")

    def test_preview_nonexistent_file(self, client: FlaskClient, workspace_conv):
        """Test previewing a file that doesn't exist."""
        conv_id = workspace_conv["conversation_id"]
        response = client.get(
            f"/api/v2/conversations/{conv_id}/workspace/nonexistent.txt/preview"
        )
        assert response.status_code == 404
        data = response.get_json()
        assert "error" in data

    def test_preview_directory_returns_404(self, client: FlaskClient, workspace_conv):
        """Test that previewing a directory returns 404."""
        conv_id = workspace_conv["conversation_id"]
        response = client.get(f"/api/v2/conversations/{conv_id}/workspace/src/preview")
        assert response.status_code == 404

    def test_preview_path_traversal_blocked(self, client: FlaskClient, workspace_conv):
        """Test that path traversal is blocked in preview."""
        conv_id = workspace_conv["conversation_id"]
        response = client.get(
            f"/api/v2/conversations/{conv_id}/workspace/../../../etc/passwd/preview"
        )
        assert response.status_code == 400

    def test_preview_nested_file(self, client: FlaskClient, workspace_conv):
        """Test previewing a file in a subdirectory."""
        conv_id = workspace_conv["conversation_id"]
        response = client.get(
            f"/api/v2/conversations/{conv_id}/workspace/src/main.py/preview"
        )
        assert response.status_code == 200
        data = response.get_json()
        assert data["type"] == "text"
        assert "def main" in data["content"]

    def test_preview_nonexistent_conversation(self, client: FlaskClient):
        """Test previewing file in nonexistent conversation."""
        response = client.get(
            "/api/v2/conversations/nonexistent-conv-999/workspace/file.txt/preview"
        )
        assert response.status_code == 404

    def test_preview_hidden_file(self, client: FlaskClient, workspace_conv):
        """Test previewing a hidden file (should work - preview doesn't filter)."""
        conv_id = workspace_conv["conversation_id"]
        response = client.get(
            f"/api/v2/conversations/{conv_id}/workspace/.hidden/preview"
        )
        assert response.status_code == 200
        data = response.get_json()
        assert data["type"] == "text"
        assert data["content"] == "secret"


class TestDownloadFileEndpoint:
    """Tests for the download_file API endpoint."""

    def test_download_text_file(self, client: FlaskClient, workspace_conv):
        """Test downloading a text file returns raw content."""
        conv_id = workspace_conv["conversation_id"]
        response = client.get(
            f"/api/v2/conversations/{conv_id}/workspace/readme.txt/download"
        )
        assert response.status_code == 200
        assert response.data == b"Hello World"
        assert "text" in response.content_type
        assert "attachment" in response.headers.get("Content-Disposition", "")
        assert "readme.txt" in response.headers.get("Content-Disposition", "")

    def test_download_binary_file(self, client: FlaskClient, workspace_conv):
        """Test downloading a binary file returns raw bytes."""
        conv_id = workspace_conv["conversation_id"]
        response = client.get(
            f"/api/v2/conversations/{conv_id}/workspace/binary.bin/download"
        )
        assert response.status_code == 200
        assert response.data == b"\x00\x01\x02\xff" * 100
        assert "application/octet-stream" in response.content_type
        assert "binary.bin" in response.headers.get("Content-Disposition", "")

    def test_download_image_file(self, client: FlaskClient, workspace_conv):
        """Test downloading an image file."""
        conv_id = workspace_conv["conversation_id"]
        response = client.get(
            f"/api/v2/conversations/{conv_id}/workspace/image.png/download"
        )
        assert response.status_code == 200
        assert response.content_type.startswith("image/png")
        assert response.data[:4] == b"\x89PNG"
        assert "image.png" in response.headers.get("Content-Disposition", "")

    def test_download_json_file(self, client: FlaskClient, workspace_conv):
        """Test downloading a JSON file returns raw JSON content."""
        conv_id = workspace_conv["conversation_id"]
        response = client.get(
            f"/api/v2/conversations/{conv_id}/workspace/data.json/download"
        )
        assert response.status_code == 200
        assert response.data == b'{"key": "value"}'
        assert "application/json" in response.content_type

    def test_download_nested_file(self, client: FlaskClient, workspace_conv):
        """Test downloading a file from a subdirectory."""
        conv_id = workspace_conv["conversation_id"]
        response = client.get(
            f"/api/v2/conversations/{conv_id}/workspace/src/main.py/download"
        )
        assert response.status_code == 200
        assert b"def main" in response.data
        assert "main.py" in response.headers.get("Content-Disposition", "")

    def test_download_nonexistent_file(self, client: FlaskClient, workspace_conv):
        """Test downloading a file that doesn't exist returns 404."""
        conv_id = workspace_conv["conversation_id"]
        response = client.get(
            f"/api/v2/conversations/{conv_id}/workspace/nonexistent.txt/download"
        )
        assert response.status_code == 404

    def test_download_path_traversal_blocked(self, client: FlaskClient, workspace_conv):
        """Test that path traversal is blocked in downloads."""
        conv_id = workspace_conv["conversation_id"]
        response = client.get(
            f"/api/v2/conversations/{conv_id}/workspace/../../../etc/passwd/download"
        )
        assert response.status_code == 400

    def test_download_nonexistent_conversation(self, client: FlaskClient):
        """Test downloading from nonexistent conversation returns 404."""
        response = client.get(
            "/api/v2/conversations/nonexistent-conv-999/workspace/file.txt/download"
        )
        assert response.status_code == 404

    def test_download_directory_returns_404(self, client: FlaskClient, workspace_conv):
        """Test that downloading a directory returns 404."""
        conv_id = workspace_conv["conversation_id"]
        response = client.get(f"/api/v2/conversations/{conv_id}/workspace/src/download")
        assert response.status_code == 404


class TestWorkspaceEdgeCases:
    """Edge cases and error handling tests."""

    def test_empty_workspace(self, client: FlaskClient, tmp_path: Path):
        """Test browsing an empty workspace."""
        convname = f"test-workspace-empty-{uuid4().hex[:8]}"
        response = client.put(
            f"/api/v2/conversations/{convname}",
            json={"prompt": "Test."},
        )
        assert response.status_code == 200

        from gptme.logmanager import LogManager

        manager = LogManager.load(convname, lock=False)
        # Create an empty temp dir and symlink as workspace
        empty_ws = tmp_path / "empty_workspace"
        empty_ws.mkdir()
        workspace_link = manager.logdir / "workspace"
        _replace_workspace_link(workspace_link, empty_ws)

        response = client.get(f"/api/v2/conversations/{convname}/workspace")
        assert response.status_code == 200
        data = response.get_json()
        assert isinstance(data, list)
        assert len(data) == 0

    def test_large_file_preview(self, client: FlaskClient, workspace_conv):
        """Test previewing a large text file."""
        workspace = workspace_conv["workspace"]
        large_file = workspace / "large.txt"
        large_file.write_text("x" * 100_000)

        conv_id = workspace_conv["conversation_id"]
        response = client.get(
            f"/api/v2/conversations/{conv_id}/workspace/large.txt/preview"
        )
        assert response.status_code == 200
        data = response.get_json()
        assert data["type"] == "text"
        assert len(data["content"]) == 100_000

    def test_large_file_truncated(
        self, client: FlaskClient, workspace_conv, monkeypatch
    ):
        """Test that files exceeding the preview limit are truncated."""
        import gptme.server.workspace_api as ws_mod

        # Use a tiny limit so we can test truncation without huge files
        monkeypatch.setattr(ws_mod, "MAX_PREVIEW_BYTES", 50)

        workspace = workspace_conv["workspace"]
        large_file = workspace / "huge.txt"
        large_file.write_text("a" * 200)

        conv_id = workspace_conv["conversation_id"]
        response = client.get(
            f"/api/v2/conversations/{conv_id}/workspace/huge.txt/preview"
        )
        assert response.status_code == 200
        data = response.get_json()
        assert data["type"] == "text"
        assert len(data["content"]) == 50
        assert data["truncated"] is True
        assert data["total_size"] == 200

    def test_small_file_not_truncated(self, client: FlaskClient, workspace_conv):
        """Test that small files have no truncation metadata."""
        conv_id = workspace_conv["conversation_id"]
        response = client.get(
            f"/api/v2/conversations/{conv_id}/workspace/readme.txt/preview"
        )
        assert response.status_code == 200
        data = response.get_json()
        assert data["type"] == "text"
        assert "truncated" not in data

    def test_multibyte_utf8_truncation(
        self, client: FlaskClient, workspace_conv, monkeypatch
    ):
        """Test that truncation respects byte boundaries, not character counts.

        Each CJK character is 3 bytes in UTF-8. With a limit of 9 bytes and
        10 CJK characters (30 bytes total), we expect exactly 3 characters
        (9 bytes) returned — not 9 characters (27 bytes).
        """
        import gptme.server.workspace_api as ws_mod

        monkeypatch.setattr(ws_mod, "MAX_PREVIEW_BYTES", 9)  # 3 CJK chars

        workspace = workspace_conv["workspace"]
        cjk_file = workspace / "cjk.txt"
        # Each '中' is 3 bytes in UTF-8
        cjk_file.write_text("中" * 10, encoding="utf-8")

        conv_id = workspace_conv["conversation_id"]
        response = client.get(
            f"/api/v2/conversations/{conv_id}/workspace/cjk.txt/preview"
        )
        assert response.status_code == 200
        data = response.get_json()
        assert data["type"] == "text"
        # 9 bytes = 3 CJK chars, not 9 chars
        assert len(data["content"].replace("\ufffd", "")) == 3
        assert data["truncated"] is True

    def test_special_characters_in_filename(self, client: FlaskClient, workspace_conv):
        """Test files with special characters in names."""
        workspace = workspace_conv["workspace"]
        special = workspace / "file with spaces.txt"
        special.write_text("content")

        conv_id = workspace_conv["conversation_id"]
        response = client.get(
            f"/api/v2/conversations/{conv_id}/workspace/file with spaces.txt"
        )
        assert response.status_code == 200
        data = response.get_json()
        assert data["name"] == "file with spaces.txt"

    def test_unicode_filename(self, client: FlaskClient, workspace_conv):
        """Test files with unicode characters."""
        workspace = workspace_conv["workspace"]
        (workspace / "日本語.txt").write_text("content")

        conv_id = workspace_conv["conversation_id"]
        response = client.get(f"/api/v2/conversations/{conv_id}/workspace/日本語.txt")
        assert response.status_code == 200
        data = response.get_json()
        assert data["name"] == "日本語.txt"

    def test_empty_file_preview(self, client: FlaskClient, workspace_conv):
        """Test previewing an empty file."""
        workspace = workspace_conv["workspace"]
        (workspace / "empty.txt").write_text("")

        conv_id = workspace_conv["conversation_id"]
        response = client.get(
            f"/api/v2/conversations/{conv_id}/workspace/empty.txt/preview"
        )
        assert response.status_code == 200
        data = response.get_json()
        assert data["type"] == "text"
        assert data["content"] == ""

    def test_show_hidden_false_explicit(self, client: FlaskClient, workspace_conv):
        """Test explicit show_hidden=false query parameter."""
        conv_id = workspace_conv["conversation_id"]
        response = client.get(
            f"/api/v2/conversations/{conv_id}/workspace?show_hidden=false"
        )
        assert response.status_code == 200
        data = response.get_json()
        names = [f["name"] for f in data]
        assert ".hidden" not in names

    def test_symlink_within_workspace(self, client: FlaskClient, workspace_conv):
        """Test that symlinks within workspace are followed."""
        workspace = workspace_conv["workspace"]
        link = workspace / "link_to_src"
        link.symlink_to(workspace / "src")

        conv_id = workspace_conv["conversation_id"]
        response = client.get(f"/api/v2/conversations/{conv_id}/workspace/link_to_src")
        assert response.status_code == 200
        data = response.get_json()
        # Should list contents of src through symlink
        names = [f["name"] for f in data]
        assert "main.py" in names

    def test_no_workspace_symlink_falls_back(self, client: FlaskClient):
        """Test browsing workspace when no symlink exists (falls back to logdir)."""
        convname = f"test-no-workspace-{uuid4().hex[:8]}"
        response = client.put(
            f"/api/v2/conversations/{convname}",
            json={"prompt": "Test."},
        )
        assert response.status_code == 200

        # Without explicit workspace symlink, workspace resolves to a default
        # path (usually the log dir). This should return 200 with a listing,
        # not 404, since the resolved path is a valid directory.
        response = client.get(f"/api/v2/conversations/{convname}/workspace")
        assert response.status_code == 200
        data = response.get_json()
        assert isinstance(data, list)


class TestUploadFilesEndpoint:
    """Tests for the upload_files API endpoint."""

    def _create_conv(self, client: FlaskClient) -> str:
        convname = f"test-upload-{uuid4().hex[:8]}"
        resp = client.put(
            f"/api/v2/conversations/{convname}",
            json={"prompt": "Test."},
        )
        assert resp.status_code == 200
        return convname

    def test_upload_success_returns_logdir_relative_path(self, client: FlaskClient):
        """Uploaded file path is logdir-relative (e.g. attachments/filename)."""
        conv_id = self._create_conv(client)
        data = {"file": (io.BytesIO(b"hello world"), "test.txt")}
        resp = client.post(
            f"/api/v2/conversations/{conv_id}/workspace/upload",
            data=data,
            content_type="multipart/form-data",
        )
        assert resp.status_code == 200
        result = resp.get_json()
        assert result is not None
        assert "files" in result
        assert len(result["files"]) == 1
        f = result["files"][0]
        assert f["name"] == "test.txt"
        # Path is logdir-relative, not absolute
        assert not Path(f["path"]).is_absolute()
        assert f["path"] == "attachments/test.txt"
        assert f["size"] == len(b"hello world")
        assert f["type"] == "file"

    def test_upload_no_files_returns_400(self, client: FlaskClient):
        conv_id = self._create_conv(client)
        resp = client.post(
            f"/api/v2/conversations/{conv_id}/workspace/upload",
            data={},
            content_type="multipart/form-data",
        )
        assert resp.status_code == 400
        assert "No files provided" in resp.get_json()["error"]

    def test_upload_hidden_filename_rejected(self, client: FlaskClient):
        """Files whose names start with '.' are skipped → 400."""
        conv_id = self._create_conv(client)
        data = {"file": (io.BytesIO(b"secret"), ".hidden")}
        resp = client.post(
            f"/api/v2/conversations/{conv_id}/workspace/upload",
            data=data,
            content_type="multipart/form-data",
        )
        assert resp.status_code == 400
        assert "No valid files uploaded" in resp.get_json()["error"]

    def test_upload_path_traversal_filename_sanitized(self, client: FlaskClient):
        """Path-traversal component in filename is stripped to basename."""
        conv_id = self._create_conv(client)
        data = {"file": (io.BytesIO(b"pwned"), "../../../etc/evil.txt")}
        resp = client.post(
            f"/api/v2/conversations/{conv_id}/workspace/upload",
            data=data,
            content_type="multipart/form-data",
        )
        assert resp.status_code == 200
        result = resp.get_json()
        assert result["files"][0]["name"] == "evil.txt"
        assert "etc" not in result["files"][0]["path"]

    @pytest.mark.parametrize("name", ["x" * 256, "é" * 128 + ".txt"])
    def test_upload_overlong_filename_returns_400(self, client: FlaskClient, name: str):
        conv_id = self._create_conv(client)
        resp = client.post(
            f"/api/v2/conversations/{conv_id}/workspace/upload",
            data={"file": (io.BytesIO(b"content"), name)},
            content_type="multipart/form-data",
        )
        assert resp.status_code == 400
        assert "too long" in resp.get_json()["error"]

    @pytest.mark.parametrize("name", ["a" * 251 + ".txt", "é" * 125 + "a.txt"])
    def test_upload_collision_name_fits_byte_limit(
        self, client: FlaskClient, name: str
    ):
        conv_id = self._create_conv(client)
        names = []
        for _ in range(2):
            resp = client.post(
                f"/api/v2/conversations/{conv_id}/workspace/upload",
                data={"file": (io.BytesIO(b"content"), name)},
                content_type="multipart/form-data",
            )
            assert resp.status_code == 200
            names.append(resp.get_json()["files"][0]["name"])
        assert names[0] == name
        assert names[1] != name
        assert len(names[1].encode()) <= 255
        assert names[1].endswith("-1.txt")

    def test_upload_creates_file_exclusively(self, client: FlaskClient, monkeypatch):
        conv_id = self._create_conv(client)
        original_open = Path.open
        modes = []

        def record_open(path, mode="r", *args, **kwargs):
            if path.name == "exclusive.txt":
                modes.append(mode)
            return original_open(path, mode, *args, **kwargs)

        monkeypatch.setattr(Path, "open", record_open)
        resp = client.post(
            f"/api/v2/conversations/{conv_id}/workspace/upload",
            data={"file": (io.BytesIO(b"content"), "exclusive.txt")},
            content_type="multipart/form-data",
        )
        assert resp.status_code == 200
        assert modes == ["xb"]

    def test_upload_long_suffix_block_gets_collision_name(self, client: FlaskClient):
        """A 255-byte name whose suffix block fills the limit still collides.

        "a" + ".b" * 127 is a legal basename, but its whole suffix block is 254
        bytes, so trimming only the stem leaves no room for the "-N" counter.
        """
        conv_id = self._create_conv(client)
        name = "a" + ".b" * 127
        names = []
        for _ in range(2):
            resp = client.post(
                f"/api/v2/conversations/{conv_id}/workspace/upload",
                data={"file": (io.BytesIO(b"content"), name)},
                content_type="multipart/form-data",
            )
            assert resp.status_code == 200
            names.append(resp.get_json()["files"][0]["name"])
        assert names[0] == name
        assert names[1] == "a-1.b"
        assert len(names[1].encode()) <= 255

    def test_upload_creation_conflict_renames_and_retries(
        self, client: FlaskClient, monkeypatch
    ):
        """Losing the exclusive-create race renames instead of failing."""
        from gptme.logmanager import LogManager

        conv_id = self._create_conv(client)
        attachments = LogManager.load(conv_id, lock=False).logdir / "attachments"
        original_open = Path.open

        def conflict_open(path, mode="r", *args, **kwargs):
            if mode == "xb" and path.name == "conflict.txt":
                # A concurrent upload won the name between allocation and write.
                path.write_bytes(b"RACER")
                raise FileExistsError("Concurrent creation")
            return original_open(path, mode, *args, **kwargs)

        monkeypatch.setattr(Path, "open", conflict_open)
        resp = client.post(
            f"/api/v2/conversations/{conv_id}/workspace/upload",
            data={"file": (io.BytesIO(b"content"), "conflict.txt")},
            content_type="multipart/form-data",
        )
        assert resp.status_code == 200
        assert resp.get_json()["files"][0]["name"] == "conflict-1.txt"
        assert (attachments / "conflict.txt").read_bytes() == b"RACER"
        assert (attachments / "conflict-1.txt").read_bytes() == b"content"

    def test_upload_late_conflict_renames_and_keeps_earlier_files(
        self, client: FlaskClient, monkeypatch
    ):
        """A name taken after allocation is renamed; earlier files are kept."""
        from gptme.logmanager import LogManager

        conv_id = self._create_conv(client)
        attachments = LogManager.load(conv_id, lock=False).logdir / "attachments"
        original_open = Path.open

        def racing_open(path, mode="r", *args, **kwargs):
            if mode == "xb" and path.name == "a.txt":
                (path.parent / "b.txt").write_bytes(b"RACER")
            return original_open(path, mode, *args, **kwargs)

        monkeypatch.setattr(Path, "open", racing_open)
        resp = client.post(
            f"/api/v2/conversations/{conv_id}/workspace/upload",
            data={
                "file": [
                    (io.BytesIO(b"A"), "a.txt"),
                    (io.BytesIO(b"B"), "b.txt"),
                ]
            },
            content_type="multipart/form-data",
        )
        assert resp.status_code == 200
        names = sorted(f["name"] for f in resp.get_json()["files"])
        assert names == ["a.txt", "b-1.txt"]
        assert (attachments / "a.txt").read_bytes() == b"A"
        assert (attachments / "b.txt").read_bytes() == b"RACER"
        assert (attachments / "b-1.txt").read_bytes() == b"B"

    def test_upload_write_failure_rolls_back_earlier_files(
        self, client: FlaskClient, monkeypatch
    ):
        """A non-race write failure still rolls back files this request created."""
        from gptme.logmanager import LogManager

        conv_id = self._create_conv(client)
        attachments = LogManager.load(conv_id, lock=False).logdir / "attachments"
        original_open = Path.open

        def failing_open(path, mode="r", *args, **kwargs):
            if mode == "xb" and path.name == "b.txt":
                raise OSError("disk full")
            return original_open(path, mode, *args, **kwargs)

        monkeypatch.setattr(Path, "open", failing_open)
        resp = client.post(
            f"/api/v2/conversations/{conv_id}/workspace/upload",
            data={
                "file": [
                    (io.BytesIO(b"A"), "a.txt"),
                    (io.BytesIO(b"B"), "b.txt"),
                ]
            },
            content_type="multipart/form-data",
        )
        assert resp.status_code == 500
        assert list(attachments.iterdir()) == []

    def test_upload_stat_failure_rolls_back_earlier_files(
        self, client: FlaskClient, monkeypatch
    ):
        """A stat failure while building the response rolls back the whole batch."""
        from gptme.logmanager import LogManager

        conv_id = self._create_conv(client)
        attachments = LogManager.load(conv_id, lock=False).logdir / "attachments"
        original_stat = Path.stat

        def failing_stat(path, *args, **kwargs):
            if path.name == "b.txt":
                raise FileNotFoundError("vanished between creation and stat")
            return original_stat(path, *args, **kwargs)

        monkeypatch.setattr(Path, "stat", failing_stat)
        resp = client.post(
            f"/api/v2/conversations/{conv_id}/workspace/upload",
            data={
                "file": [
                    (io.BytesIO(b"A"), "a.txt"),
                    (io.BytesIO(b"B"), "b.txt"),
                ]
            },
            content_type="multipart/form-data",
        )
        assert resp.status_code == 404
        assert list(attachments.iterdir()) == []

    def test_upload_nul_byte_filename_returns_400(self, client: FlaskClient):
        """A NUL byte in the filename is a malformed request, not a 409 conflict."""
        conv_id = self._create_conv(client)
        resp = client.post(
            f"/api/v2/conversations/{conv_id}/workspace/upload",
            data={"file": (io.BytesIO(b"content"), "bad\x00name.txt")},
            content_type="multipart/form-data",
        )
        assert resp.status_code == 400

    def test_upload_over_dangling_symlink_gets_new_name(self, client: FlaskClient):
        from gptme.logmanager import LogManager

        conv_id = self._create_conv(client)
        attachments = LogManager.load(conv_id, lock=False).logdir / "attachments"
        attachments.mkdir(exist_ok=True)
        target = attachments.parent / "dangling-target.txt"
        (attachments / "link.txt").symlink_to(target)
        resp = client.post(
            f"/api/v2/conversations/{conv_id}/workspace/upload",
            data={"file": (io.BytesIO(b"content"), "link.txt")},
            content_type="multipart/form-data",
        )
        assert resp.status_code == 200
        assert resp.get_json()["files"][0]["name"] != "link.txt"
        assert (attachments / "link.txt").is_symlink()
        assert not target.exists()

    def test_upload_duplicate_filename_renamed(self, client: FlaskClient):
        """Second upload with same name gets a unique suffix."""
        conv_id = self._create_conv(client)
        names = []
        for i in range(2):
            data = {"file": (io.BytesIO(f"c{i}".encode()), "same.txt")}
            resp = client.post(
                f"/api/v2/conversations/{conv_id}/workspace/upload",
                data=data,
                content_type="multipart/form-data",
            )
            assert resp.status_code == 200
            names.append(resp.get_json()["files"][0]["name"])
        assert names[0] != names[1], "Duplicate filenames must be renamed"

    def test_upload_repeated_uploads_keep_extension(self, client: FlaskClient):
        """A third upload of the same name advances the counter, keeping the suffix."""
        conv_id = self._create_conv(client)
        names = []
        for _ in range(3):
            resp = client.post(
                f"/api/v2/conversations/{conv_id}/workspace/upload",
                data={"file": (io.BytesIO(b"content"), "photo.png")},
                content_type="multipart/form-data",
            )
            assert resp.status_code == 200
            names.append(resp.get_json()["files"][0]["name"])
        assert names == ["photo.png", "photo-1.png", "photo-2.png"]

    def test_upload_long_suffix_falls_back_when_counter_widens(
        self, client: FlaskClient
    ):
        """A 252-byte suffix fits with one-digit counters but not with two.

        The suffix must be dropped for the wider counter instead of returning
        409, and every name must stay within the 255-byte basename limit.
        """
        conv_id = self._create_conv(client)
        filename = "a." + "b" * 251
        names = []
        for _ in range(11):
            resp = client.post(
                f"/api/v2/conversations/{conv_id}/workspace/upload",
                data={"file": (io.BytesIO(b"content"), filename)},
                content_type="multipart/form-data",
            )
            assert resp.status_code == 200, resp.get_json()
            name = resp.get_json()["files"][0]["name"]
            assert len(name.encode()) <= 255
            names.append(name)
        assert names[10] == "a-10"

    def test_upload_write_pass_name_exhaustion_returns_409(
        self, client: FlaskClient, monkeypatch
    ):
        """A retry that cannot allocate a name is 409, not 400, and rolls back."""
        from gptme.logmanager import LogManager
        from gptme.server import workspace_api

        conv_id = self._create_conv(client)
        attachments = LogManager.load(conv_id, lock=False).logdir / "attachments"
        original_open = Path.open
        real_allocate = workspace_api.allocate_attachment_path
        retries = 0

        def conflict_open(path, mode="r", *args, **kwargs):
            if mode == "xb" and path.name == "b.txt":
                raise FileExistsError("Concurrent creation")
            return original_open(path, mode, *args, **kwargs)

        def exhausted_allocate(attachments_dir, filename, reserved_names=None):
            nonlocal retries
            if filename == "b.txt":
                retries += 1
                if retries > 1:
                    raise ValueError(f"Could not allocate unique name for {filename}")
            return real_allocate(attachments_dir, filename, reserved_names)

        monkeypatch.setattr(Path, "open", conflict_open)
        monkeypatch.setattr(
            workspace_api, "allocate_attachment_path", exhausted_allocate
        )
        resp = client.post(
            f"/api/v2/conversations/{conv_id}/workspace/upload",
            data={
                "file": [
                    (io.BytesIO(b"A"), "a.txt"),
                    (io.BytesIO(b"B"), "b.txt"),
                ]
            },
            content_type="multipart/form-data",
        )
        assert resp.status_code == 409
        assert "Could not allocate unique name" in resp.get_json()["error"]
        assert list(attachments.iterdir()) == []

    def test_upload_nonexistent_conversation_returns_404(self, client: FlaskClient):
        data = {"file": (io.BytesIO(b"x"), "x.txt")}
        resp = client.post(
            "/api/v2/conversations/nonexistent-conv-xyz/workspace/upload",
            data=data,
            content_type="multipart/form-data",
        )
        assert resp.status_code == 404

    def test_upload_over_request_limit_returns_413(self, client: FlaskClient):
        """The route's catch-all handler must not turn the 413 into a 500."""
        conv_id = self._create_conv(client)
        # The server sets a bounded default; lower it to keep the body small.
        assert client.application.config["MAX_CONTENT_LENGTH"] == 256 * 1024 * 1024
        client.application.config["MAX_CONTENT_LENGTH"] = 1024
        data = {"file": (io.BytesIO(b"x" * 2048), "big.bin")}
        resp = client.post(
            f"/api/v2/conversations/{conv_id}/workspace/upload",
            data=data,
            content_type="multipart/form-data",
        )
        assert resp.status_code == 413
        assert "error" in resp.get_json()

    def test_upload_never_buffers_file_in_memory(
        self, client: FlaskClient, monkeypatch: pytest.MonkeyPatch
    ):
        """Size check and write stream the spooled part; read() would hold every
        file of a request (up to MAX_CONTENT_LENGTH) in server memory at once."""
        with record_server_stream_reads(monkeypatch) as streams:
            conv_id = self._create_conv(client)
            payload = bytes(range(256)) * 4096  # 1 MiB: spooled to disk by werkzeug
            data = {"file": (io.BytesIO(payload), "big.bin")}
            resp = client.post(
                f"/api/v2/conversations/{conv_id}/workspace/upload",
                data=data,
                content_type="multipart/form-data",
            )
            assert resp.status_code == 200
            saved = client.get(
                f"/api/v2/conversations/{conv_id}/files/attachments/big.bin"
            )
            assert saved.status_code == 200
            assert saved.data == payload

        # The stream wrapper catches a read from any module, including a helper
        # such as uploaded_file_size(), and a direct upload.stream.read().
        assert streams, "server did not parse the uploaded part"
        assert any(stream.read_sizes for stream in streams), "write pass read nothing"
        for stream in streams:
            for size in stream.read_sizes:
                assert 0 < size <= MAX_STREAM_READ, (
                    f"unbounded read({size}) on an uploaded part"
                )

    def test_upload_over_file_limit_returns_413_without_reading(
        self, client: FlaskClient, monkeypatch: pytest.MonkeyPatch
    ):
        with record_server_stream_reads(monkeypatch) as streams:
            conv_id = self._create_conv(client)
            data = {"file": (io.BytesIO(b"x" * (50 * 1024 * 1024 + 1)), "huge.bin")}
            resp = client.post(
                f"/api/v2/conversations/{conv_id}/workspace/upload",
                data=data,
                content_type="multipart/form-data",
            )
            assert resp.status_code == 413
            assert "exceeds 50MB" in resp.get_json()["error"]

        assert streams, "server did not parse the uploaded part"
        assert all(not stream.read_sizes for stream in streams), (
            "oversize part was read before rejection"
        )

    def test_upload_empty_file_accepted(self, client: FlaskClient):
        """Zero-byte files are valid uploads."""
        conv_id = self._create_conv(client)
        data = {"file": (io.BytesIO(b""), "empty.txt")}
        resp = client.post(
            f"/api/v2/conversations/{conv_id}/workspace/upload",
            data=data,
            content_type="multipart/form-data",
        )
        assert resp.status_code == 200
        result = resp.get_json()
        assert result["files"][0]["size"] == 0

    def test_upload_whitespace_only_filename_rejected(self, client: FlaskClient):
        """Filenames containing only whitespace must be rejected."""
        conv_id = self._create_conv(client)
        for bad_name in ("   ", "\t", " \t "):
            data = {"file": (io.BytesIO(b"content"), bad_name)}
            resp = client.post(
                f"/api/v2/conversations/{conv_id}/workspace/upload",
                data=data,
                content_type="multipart/form-data",
            )
            assert resp.status_code == 400, (
                f"Expected 400 for whitespace filename {bad_name!r}, got {resp.status_code}"
            )


class TestRawFileIsolation:
    """Agent-written files served raw must not run script on the API origin.

    The server origin carries the session (bearer token in the webui, the
    ``gptme_auth`` cookie for the bundled webui), so an ``.html`` or ``.svg``
    written by the agent (or by a prompt-injected tool call) that a user opens
    must not execute with that origin's privileges.
    """

    @pytest.mark.parametrize(
        ("name", "body"),
        [
            ("report.html", "<script>fetch('/api/v2/conversations')</script>"),
            (
                "chart.svg",
                '<svg xmlns="http://www.w3.org/2000/svg"><script>1</script></svg>',
            ),
        ],
    )
    @pytest.mark.parametrize("route", ["files/attachments", "workspace"])
    def test_raw_file_is_sandboxed(
        self, client: FlaskClient, workspace_conv, name: str, body: str, route: str
    ):
        from gptme.logmanager import LogManager

        conv_id = workspace_conv["conversation_id"]
        if route == "workspace":
            (workspace_conv["workspace"] / name).write_text(body)
        else:
            attachments = LogManager.load(conv_id, lock=False).logdir / "attachments"
            attachments.mkdir(exist_ok=True)
            (attachments / name).write_text(body)
        response = client.get(f"/api/v2/conversations/{conv_id}/{route}/{name}")
        assert response.status_code == 200
        if route == "workspace" and name.endswith(".html"):
            # The browse endpoint returns JSON metadata for non-image files.
            assert response.content_type.startswith("application/json")
            assert response.get_json()["name"] == name
            return
        assert response.headers.get("X-Content-Type-Options") == "nosniff"
        csp = response.headers.get("Content-Security-Policy", "")
        assert csp.split(";")[0].strip() == "sandbox", csp
        expected_mimetype = "text/html" if name.endswith(".html") else "image/svg+xml"
        assert response.mimetype == expected_mimetype
        assert response.data == body.encode()

    def test_files_workspace_prefix_resolves_through_symlink(
        self, client: FlaskClient, workspace_conv
    ):
        """`<logdir>/workspace` is a symlink out of the logdir, so `workspace/x`
        must fall back to the workspace instead of returning 400."""
        conv_id = workspace_conv["conversation_id"]
        base = f"/api/v2/conversations/{conv_id}/files"
        response = client.get(f"{base}/workspace/readme.txt")
        assert response.status_code == 200
        assert response.data == b"Hello World"
        # A prefixed path that escapes the workspace is still refused.
        response = client.get(f"{base}/workspace/..%2Foutside.txt")
        assert response.status_code == 400

    def test_pdf_served_inline_without_sandbox(
        self, client: FlaskClient, workspace_conv
    ):
        """Browsers block their PDF viewer under a sandbox CSP, so PDFs are exempt."""
        from gptme.logmanager import LogManager

        conv_id = workspace_conv["conversation_id"]
        attachments = LogManager.load(conv_id, lock=False).logdir / "attachments"
        attachments.mkdir(exist_ok=True)
        (attachments / "doc.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
        response = client.get(
            f"/api/v2/conversations/{conv_id}/files/attachments/doc.pdf"
        )
        assert response.status_code == 200
        assert response.mimetype == "application/pdf"
        assert "Content-Security-Policy" not in response.headers
        assert response.headers.get("X-Content-Type-Options") == "nosniff"
        disposition = response.headers.get("Content-Disposition", "inline")
        assert disposition.split(";")[0].strip() == "inline", disposition


# Protected opens need dir_fd + O_NOFOLLOW; on platforms without them
# ``_open_beneath`` deliberately returns None and these tests do not apply.
requires_protected_open = pytest.mark.skipif(
    not hasattr(os, "O_NOFOLLOW") or os.open not in os.supports_dir_fd,
    reason="needs dir_fd and O_NOFOLLOW",
)


@requires_protected_open
class TestServeSymlinkSwapRace:
    """A symlink swapped in after safe_workspace_path() resolved the path must not
    make the file routes serve a file outside the workspace."""

    def _setup(self, client: FlaskClient, tmp_path: Path):
        convname = f"test-swap-{uuid4().hex[:8]}"
        ws = tmp_path / "ws"
        ws.mkdir()
        (ws / "sub").mkdir()
        (ws / "sub" / "f.txt").write_text("SAFE")
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "f.txt").write_text("SECRET")
        resp = client.put(
            f"/api/v2/conversations/{convname}",
            json={"prompt": "Test.", "config": {"chat": {"workspace": str(ws)}}},
        )
        assert resp.status_code == 200
        return convname, ws, outside

    @pytest.mark.parametrize("swap", ["file", "dir"])
    @pytest.mark.parametrize(
        "route",
        [
            "files/workspace/sub/f.txt",
            "workspace/sub/f.txt/download",
            "workspace/sub/f.txt/preview",
        ],
    )
    def test_swap_after_check_is_not_followed(
        self, client: FlaskClient, tmp_path: Path, monkeypatch, swap: str, route: str
    ):
        from gptme.server import workspace_api

        conv, ws, outside = self._setup(client, tmp_path)
        real = workspace_api.safe_workspace_path

        def check_then_swap(workspace, path=None):
            resolved = real(workspace, path)
            if path and path.endswith("f.txt") and resolved.is_file():
                if swap == "file":
                    resolved.unlink()
                    resolved.symlink_to(outside / "f.txt")
                else:
                    sub = ws / "sub"
                    (ws / "sub").rename(ws / "sub-moved")
                    sub.symlink_to(outside, target_is_directory=True)
            return resolved

        monkeypatch.setattr(workspace_api, "safe_workspace_path", check_then_swap)
        resp = client.get(f"/api/v2/conversations/{conv}/{route}")
        assert b"SECRET" not in resp.data
        assert resp.status_code == 404

    def test_unswapped_file_still_served_with_headers(
        self, client: FlaskClient, tmp_path: Path
    ):
        conv, ws, _ = self._setup(client, tmp_path)
        resp = client.get(f"/api/v2/conversations/{conv}/files/workspace/sub/f.txt")
        assert resp.status_code == 200 and resp.data == b"SAFE"
        assert resp.headers["X-Content-Type-Options"] == "nosniff"
        assert resp.headers["Content-Security-Policy"] == "sandbox"
        assert resp.headers.get("ETag") and resp.headers.get("Last-Modified")
        again = client.get(
            f"/api/v2/conversations/{conv}/files/workspace/sub/f.txt",
            headers={"If-None-Match": resp.headers["ETag"]},
        )
        assert again.status_code == 304

    def test_internal_symlink_to_workspace_file_still_served(
        self, client: FlaskClient, tmp_path: Path
    ):
        conv, ws, _ = self._setup(client, tmp_path)
        (ws / "alias.txt").symlink_to(ws / "sub" / "f.txt")
        resp = client.get(f"/api/v2/conversations/{conv}/files/workspace/alias.txt")
        assert resp.status_code == 200 and resp.data == b"SAFE"

    def test_fd_served_file_keeps_length_range_and_filename(
        self, client: FlaskClient, tmp_path: Path
    ):
        conv, ws, _ = self._setup(client, tmp_path)
        (ws / "sub" / "f.txt").write_text("0123456789")
        url = f"/api/v2/conversations/{conv}/files/workspace/sub/f.txt"
        resp = client.get(url)
        assert resp.status_code == 200
        assert resp.headers["Content-Length"] == "10"
        assert resp.headers["Accept-Ranges"] == "bytes"
        part = client.get(url, headers={"Range": "bytes=2-4"})
        assert part.status_code == 206 and part.data == b"234"
        assert part.headers["Content-Range"] == "bytes 2-4/10"
        dl = client.get(f"/api/v2/conversations/{conv}/workspace/sub/f.txt/download")
        assert dl.status_code == 200 and dl.data == b"0123456789"
        assert dl.headers["Content-Disposition"].startswith("attachment;")
        assert "f.txt" in dl.headers["Content-Disposition"]

    @requires_protected_open
    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs mkfifo")
    def test_open_beneath_refuses_fifo_without_blocking(self, tmp_path: Path):
        """A FIFO swapped in after the routes' is_file() check must not be
        opened: a blocking open() waits for a writer and hangs the worker."""
        from gptme.server.workspace_api import _open_beneath

        os.mkfifo(tmp_path / "f.txt")
        with pytest.raises(FileNotFoundError):
            _open_beneath(tmp_path, tmp_path / "f.txt")


class TestProtectedOpenHelpers:
    """Unit tests for the safe-open helpers used by the file routes."""

    def test_is_text_stream_treats_unreadable_handle_as_binary(self):
        """The old by-name sniff caught OSError (EIO, EAGAIN on O_NONBLOCK)."""
        import io

        from gptme.server.workspace_api import _is_text_stream

        class Flaky(io.BytesIO):
            def read(self, size: int | None = -1) -> bytes:
                raise BlockingIOError("EAGAIN")

        assert _is_text_stream(Flaky(b"x"), None) is False

    @pytest.mark.parametrize("name", ["ELOOP", "EMLINK", "EFTYPE", "ENOTDIR", "ENOENT"])
    def test_symlink_swap_errnos_map_to_missing_file(self, name: str, tmp_path: Path):
        """O_NOFOLLOW on a symlink is EMLINK on FreeBSD and EFTYPE on NetBSD."""
        import errno as errno_mod

        from gptme.server.workspace_api import _raise_swapped

        code = getattr(errno_mod, name, None)
        if code is None:
            pytest.skip(f"{name} not defined on this platform")
        with pytest.raises(FileNotFoundError):
            _raise_swapped(tmp_path / "f.txt", OSError(code, os.strerror(code)))

    @pytest.mark.skipif(
        os.name == "nt" or os.geteuid() == 0,
        reason="requires POSIX non-root permissions",
    )
    def test_non_swap_oserror_is_not_reported_as_missing(self, tmp_path: Path):
        """EACCES is a server fault, not a missing file (which would 404)."""
        from gptme.server.workspace_api import _open_beneath

        locked_dir = tmp_path / "locked"
        locked_dir.mkdir()
        (locked_dir / "f.txt").write_text("x")
        locked_file = tmp_path / "locked.txt"
        locked_file.write_text("x")
        try:
            locked_dir.chmod(0o000)
            locked_file.chmod(0o000)
            with pytest.raises(PermissionError):
                _open_beneath(tmp_path, locked_dir / "f.txt")
            with pytest.raises(PermissionError):
                _open_beneath(tmp_path, locked_file)
        finally:
            locked_dir.chmod(0o755)
            locked_file.chmod(0o644)

    @requires_protected_open
    @pytest.mark.skipif(
        os.name == "nt" or os.geteuid() == 0,
        reason="requires POSIX non-root permissions",
    )
    @pytest.mark.skipif(
        not any(hasattr(os, f) for f in ("O_PATH", "O_SEARCH", "O_EXEC")),
        reason="platform has no search-only directory open (macOS)",
    )
    def test_search_only_directory_still_opens(self, tmp_path: Path):
        """A directory the server may enter but not list must not block its files.

        Opening intermediate directories with a plain read open needs list
        permission, which a name-based ``open()`` never did.
        """
        from gptme.server.workspace_api import _open_beneath

        search_only = tmp_path / "searchonly"
        search_only.mkdir()
        (search_only / "f.txt").write_text("hi")
        try:
            search_only.chmod(0o111)
            fobj = _open_beneath(tmp_path, search_only / "f.txt")
            assert fobj is not None
            with fobj:
                assert fobj.read() == b"hi"
        finally:
            search_only.chmod(0o755)

    @requires_protected_open
    def test_swapped_root_is_a_missing_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """A root replaced by a symlink after resolve() must not be followed."""
        from gptme.server.workspace_api import _open_beneath

        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "f.txt").write_text("SECRET")
        root = tmp_path / "root"
        root.mkdir()
        (root / "f.txt").write_text("SAFE")

        real_resolve = Path.resolve

        def resolve_then_swap(self: Path, *args, **kwargs):
            resolved = real_resolve(self, *args, **kwargs)
            if self == root and not root.is_symlink():
                root.rename(tmp_path / "root-moved")
                root.symlink_to(outside, target_is_directory=True)
            return resolved

        monkeypatch.setattr(Path, "resolve", resolve_then_swap)
        try:
            fobj = _open_beneath(root, root / "f.txt")
        except FileNotFoundError:
            pass
        else:
            # A returned handle here would be outside/f.txt, i.e. the swapped
            # root was followed. Read it so the failure names the escape.
            assert fobj is not None  # dir_fd/O_NOFOLLOW exist on CI platforms
            try:
                assert fobj.read() != b"SECRET"
            finally:
                fobj.close()
            pytest.fail("swapped root was followed and the outside file opened")

    @requires_protected_open
    def test_swapped_component_is_a_missing_file(self, tmp_path: Path):
        """A symlink where a component is expected (ELOOP) reads as 404."""
        from gptme.server.workspace_api import _open_beneath

        (tmp_path / "real").mkdir()
        (tmp_path / "real" / "f.txt").write_text("SAFE")
        (tmp_path / "dir").symlink_to(tmp_path / "real", target_is_directory=True)
        with pytest.raises(FileNotFoundError):
            _open_beneath(tmp_path, tmp_path / "dir" / "f.txt")

    def test_open_beneath_returns_none_without_dir_fd_support(
        self, tmp_path: Path, monkeypatch
    ):
        """A platform without dir_fd cannot do the protected open at all."""
        from gptme.server import workspace_api

        (tmp_path / "f.txt").write_text("x")
        monkeypatch.setattr(workspace_api.os, "supports_dir_fd", set())
        assert workspace_api._open_beneath(tmp_path, tmp_path / "f.txt") is None

    @requires_protected_open
    def test_open_beneath_refuses_path_outside_root(self, tmp_path: Path):
        """A path outside the root never falls back to a by-name open."""
        from gptme.server.workspace_api import _open_beneath

        root = tmp_path / "root"
        root.mkdir()
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "f.txt").write_text("SECRET")
        with pytest.raises(FileNotFoundError):
            _open_beneath(root.resolve(), outside / "f.txt")

    @requires_protected_open
    def test_open_beneath_refuses_root_itself(self, tmp_path: Path):
        """The root is a directory, not a servable file."""
        from gptme.server.workspace_api import _open_beneath

        root = tmp_path.resolve()
        with pytest.raises(FileNotFoundError):
            _open_beneath(root, root)

    def test_send_raw_falls_back_to_path_open(
        self, client: FlaskClient, workspace_conv, monkeypatch
    ):
        """Without a protected open the checked path is served by name."""
        from gptme.server import workspace_api

        conv_id = workspace_conv["conversation_id"]
        monkeypatch.setattr(workspace_api, "_open_beneath", lambda root, path: None)
        response = client.get(
            f"/api/v2/conversations/{conv_id}/files/workspace/readme.txt"
        )
        assert response.status_code == 200
        assert response.get_data() == b"Hello World"

    def test_send_raw_closes_handle_when_send_file_raises(
        self, client: FlaskClient, tmp_path: Path, monkeypatch
    ):
        """A send failure must not leak the opened handle."""
        from gptme.server import workspace_api

        target = tmp_path / "f.txt"
        target.write_text("hi")
        fobj = open(target, "rb")

        def boom(*args, **kwargs):
            raise RuntimeError("send failed")

        monkeypatch.setattr(workspace_api.flask, "send_file", boom)
        with (
            client.application.test_request_context(),
            pytest.raises(RuntimeError, match="send failed"),
        ):
            workspace_api._send_raw(target, tmp_path, fobj=fobj)
        assert fobj.closed

    def test_open_preview_falls_back_when_protected_open_unavailable(
        self, tmp_path: Path, monkeypatch
    ):
        """Platforms without dir_fd/O_NOFOLLOW still preview regular files."""
        from gptme.server import workspace_api

        (tmp_path / "f.txt").write_text("hi")
        monkeypatch.setattr(workspace_api, "_open_beneath", lambda root, path: None)
        with workspace_api._open_preview(tmp_path, tmp_path / "f.txt") as fobj:
            assert fobj.read() == b"hi"
        with pytest.raises(FileNotFoundError):
            workspace_api._open_preview(tmp_path, tmp_path / "missing.txt")

    def test_is_text_stream_uses_mime_then_sniffs_handle(self, tmp_path: Path):
        """Text detection reads the open handle and rewinds it for the caller."""
        from gptme.server.workspace_api import _is_text_stream

        with open(tmp_path / "empty", "w+b") as fobj:
            assert _is_text_stream(fobj, "text/plain") is True
            assert _is_text_stream(fobj, "application/json") is True
        with open(tmp_path / "binary", "w+b") as fobj:
            fobj.write(b"\xff\xfe\x00\x01")
            fobj.seek(0)
            assert _is_text_stream(fobj, None) is False
            assert fobj.tell() == 0
        with open(tmp_path / "text", "w+b") as fobj:
            fobj.write(b"hej")
            fobj.seek(0)
            assert _is_text_stream(fobj, None) is True
            assert fobj.tell() == 0


class TestPreviewOpensSafely:
    """The preview route must read the file it checked, not a name lookup."""

    def test_preview_extensionless_text_file(self, client: FlaskClient, workspace_conv):
        """Unknown extension falls back to sniffing the protected handle."""
        conv_id = workspace_conv["conversation_id"]
        (workspace_conv["workspace"] / "NOTES").write_text("plain notes")
        response = client.get(
            f"/api/v2/conversations/{conv_id}/workspace/NOTES/preview"
        )
        assert response.status_code == 200
        data = response.get_json()
        assert data["type"] == "text"
        assert data["content"] == "plain notes"

    def test_preview_extensionless_binary_file(
        self, client: FlaskClient, workspace_conv
    ):
        conv_id = workspace_conv["conversation_id"]
        (workspace_conv["workspace"] / "BLOB").write_bytes(b"\xff\xfe\x00\x01")
        response = client.get(f"/api/v2/conversations/{conv_id}/workspace/BLOB/preview")
        assert response.status_code == 200
        assert response.get_json()["type"] == "binary"

    @requires_protected_open
    def test_preview_binary_metadata_describes_the_opened_file(
        self, client: FlaskClient, workspace_conv, monkeypatch, tmp_path: Path
    ):
        """Metadata must come from the opened handle, not a by-name stat.

        A symlink swapped in after the handle closes would otherwise make the
        response report the size of a file outside the workspace.
        """
        from gptme.server import workspace_api

        conv_id = workspace_conv["conversation_id"]
        blob = workspace_conv["workspace"] / "BLOB"
        blob.write_bytes(b"\xff\xfe\x00\x01")
        outside = tmp_path / "outside.bin"
        outside.write_bytes(b"\xff" * 4096)

        real_open = workspace_api._open_preview

        def open_then_swap(root, path):
            fobj = real_open(root, path)
            blob.unlink()
            blob.symlink_to(outside)
            return fobj

        monkeypatch.setattr(workspace_api, "_open_preview", open_then_swap)
        response = client.get(f"/api/v2/conversations/{conv_id}/workspace/BLOB/preview")
        assert response.status_code == 200
        assert response.get_json()["metadata"]["size"] == 4

    def test_preview_model_directory_returns_404_without_protected_open(
        self, client: FlaskClient, workspace_conv, monkeypatch
    ):
        """A directory named like a 3D model is a 404 on every platform.

        Windows has no ``dir_fd``/``O_NOFOLLOW``, so ``_open_beneath`` returns
        ``None`` and ``_send_raw`` falls back to ``flask.send_file``. Without
        the protected open in the model branch, ``send_file`` raises
        ``IsADirectoryError`` and the route answers 500 instead of the 404 the
        old ``is_file()`` guard returned.
        """
        from gptme.server import workspace_api

        conv_id = workspace_conv["conversation_id"]
        (workspace_conv["workspace"] / "scene.gltf").mkdir()
        monkeypatch.setattr(workspace_api, "_open_beneath", lambda root, path: None)
        response = client.get(
            f"/api/v2/conversations/{conv_id}/workspace/scene.gltf/preview"
        )
        assert response.status_code == 404

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs mkfifo")
    def test_preview_fifo_returns_404_without_blocking(
        self, client: FlaskClient, workspace_conv
    ):
        """A FIFO must not be opened: a blocking open() waits for a writer."""
        conv_id = workspace_conv["conversation_id"]
        os.mkfifo(workspace_conv["workspace"] / "pipe")
        response = client.get(f"/api/v2/conversations/{conv_id}/workspace/pipe/preview")
        assert response.status_code == 404

    def test_preview_large_text_is_truncated_from_handle(
        self, client: FlaskClient, workspace_conv, monkeypatch
    ):
        from gptme.server import workspace_api

        conv_id = workspace_conv["conversation_id"]
        (workspace_conv["workspace"] / "big.txt").write_text("abcdefghij")
        monkeypatch.setattr(workspace_api, "MAX_PREVIEW_BYTES", 4)
        response = client.get(
            f"/api/v2/conversations/{conv_id}/workspace/big.txt/preview"
        )
        data = response.get_json()
        assert data["content"] == "abcd"
        assert data["truncated"] is True
        assert data["total_size"] == 10

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs mkfifo")
    def test_preview_fifo_swap_after_check_returns_404(
        self, client: FlaskClient, workspace_conv, monkeypatch
    ):
        """A FIFO swapped in after the containment check must not block a worker.

        The old route sniffed the type with ``WorkspaceFile.is_text``, which
        reopens the path by name; for an extensionless file that read blocks
        forever on a FIFO. The route now sniffs the handle it opened safely, so
        a non-regular file is a 404 (the test timeout catches a regression).
        """
        from gptme.server import workspace_api

        conv_id = workspace_conv["conversation_id"]
        workspace = workspace_conv["workspace"]
        inside = workspace / "NOTES"  # no extension: forces a content sniff
        inside.write_text("INSIDE")

        swapped = False

        class SwappingWorkspaceFile(workspace_api.WorkspaceFile):
            def __init__(self, path, workspace):
                nonlocal swapped
                super().__init__(path, workspace)
                # Swap after the route's pre-checks, before it opens the file.
                if path.name == "NOTES" and not swapped:
                    swapped = True
                    inside.unlink()
                    os.mkfifo(inside)

        monkeypatch.setattr(workspace_api, "WorkspaceFile", SwappingWorkspaceFile)
        response = client.get(
            f"/api/v2/conversations/{conv_id}/workspace/NOTES/preview"
        )
        assert response.status_code == 404
