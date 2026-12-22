"""One hostile symlink must not break the workspace listing or turn a direct request into a 500."""

import os
from pathlib import Path

import pytest

# Skip if flask not installed - MUST be before any imports that use flask
pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from gptme.server.workspace_api import list_directory, safe_workspace_path

pytestmark = pytest.mark.usefixtures("requires_symlinks")


def _loop(ws: Path) -> None:
    (ws / "loopa").symlink_to(ws / "loopb")
    (ws / "loopb").symlink_to(ws / "loopa")


def test_list_directory_skips_looping_symlinks(tmp_path: Path):
    (tmp_path / "plain.txt").write_text("x")
    _loop(tmp_path)
    (tmp_path / "dangling").symlink_to(tmp_path / "nope")
    names = {f["name"] for f in list_directory(tmp_path, tmp_path)}
    assert "plain.txt" in names
    assert not names & {"loopa", "loopb", "dangling"}


def test_list_directory_skips_symlink_into_unsearchable_dir(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "plain.txt").write_text("x")
    locked = tmp_path / "locked"
    locked.mkdir()
    (locked / "f").write_text("x")
    (ws / "tolocked").symlink_to(locked / "f")
    locked.chmod(0)
    try:
        if os.access(locked / "f", os.R_OK):
            pytest.skip("permissions not enforced (root?)")
        names = {f["name"] for f in list_directory(ws, ws)}
    finally:
        locked.chmod(0o700)
    assert names == {"plain.txt"}


@pytest.mark.parametrize("path", ["loopa", "loopa/child"])
def test_safe_workspace_path_symlink_loop_is_value_error(tmp_path: Path, path: str):
    # Lax Path.resolve() stops raising on loops in Python 3.13+, so this guards
    # the strict-resolve detection on every supported version.
    _loop(tmp_path)
    with pytest.raises(ValueError, match="cannot be resolved"):
        safe_workspace_path(tmp_path, path)


def test_safe_workspace_path_keeps_lax_resolution(tmp_path: Path):
    (tmp_path / "dangling").symlink_to(tmp_path / "nope")
    assert safe_workspace_path(tmp_path, "missing/x") == tmp_path / "missing" / "x"
    assert safe_workspace_path(tmp_path, "dangling") == tmp_path / "nope"
