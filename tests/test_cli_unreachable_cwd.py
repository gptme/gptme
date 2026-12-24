"""CLI entry points report a cwd under a non-searchable ancestor cleanly."""

import os
from pathlib import Path

import pytest
from click.testing import CliRunner

from gptme.cli.fatal_error import _report_unreachable_cwd

pytestmark = pytest.mark.skipif(
    os.name != "posix" or os.geteuid() == 0,
    reason="needs POSIX permissions enforced for the current user",
)


@pytest.fixture
def locked_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """chdir into a directory whose parent then loses all permissions."""
    parent = tmp_path / "locked"
    inner = parent / "inner"
    inner.mkdir(parents=True)
    monkeypatch.chdir(inner)
    parent.chmod(0)
    try:
        yield inner
    finally:
        parent.chmod(0o755)


def test_context_manager_keeps_unrelated_permission_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # cwd is reachable, so the error is not about the cwd: propagate it.
    monkeypatch.chdir(tmp_path)
    with pytest.raises(PermissionError), _report_unreachable_cwd():
        raise PermissionError(13, "Permission denied", "/elsewhere")


def test_util_command_reports_unreachable_cwd(locked_cwd: Path):
    from gptme.cli.util import main

    result = CliRunner().invoke(main, ["skills", "list"])
    assert result.exit_code == 1, result.output
    assert "Cannot access the current directory" in result.output
    assert not isinstance(result.exception, PermissionError)


def test_main_command_reports_unreachable_cwd(locked_cwd: Path):
    from gptme.cli.main import main

    result = CliRunner().invoke(main, ["-n", "--non-interactive", "hi"])
    assert result.exit_code == 1, result.output
    assert "Cannot access the current directory" in result.output
    assert not isinstance(result.exception, PermissionError)


def test_workspace_option_reports_unreachable_cwd(locked_cwd: Path):
    """--workspace converts the path before invoke(); that must be covered too.

    Uses the absolute path a real caller passes (``gptme --workspace "$PWD"``),
    which is probed with Path.exists() during option parsing.
    """
    from gptme.cli.main import main

    result = CliRunner().invoke(
        main, ["-n", "--non-interactive", "--workspace", str(locked_cwd), "hi"]
    )
    assert result.exit_code == 1, result.output
    assert "Cannot access the current directory" in result.output
    assert not isinstance(result.exception, PermissionError)


def test_deleted_cwd_propagates_original_error(monkeypatch: pytest.MonkeyPatch):
    """A deleted cwd is a different failure: don't mask the original error."""

    def _raise() -> str:
        raise FileNotFoundError(2, "No such file or directory")

    monkeypatch.setattr(os, "getcwd", _raise)
    with pytest.raises(PermissionError), _report_unreachable_cwd():
        raise PermissionError(13, "Permission denied", "/elsewhere")
