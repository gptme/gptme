"""CLI entry points report a cwd under a non-searchable ancestor cleanly."""

import os
from pathlib import Path

import click
import pytest
from click.testing import CliRunner

from gptme.cli.unreachable_cwd import report_unreachable_cwd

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


def test_context_manager_converts_permission_error(locked_cwd: Path):
    with (
        pytest.raises(click.ClickException, match="parent directory is not"),
        report_unreachable_cwd(),
    ):
        (locked_cwd / "gptme.toml").exists()


def test_context_manager_keeps_unrelated_permission_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # cwd is reachable, so the error is not about the cwd: propagate it.
    monkeypatch.chdir(tmp_path)
    with pytest.raises(PermissionError), report_unreachable_cwd():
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


def test_getcwd_failure_propagates_original_error(monkeypatch: pytest.MonkeyPatch):
    """If os.getcwd() itself fails there is no cwd to name: don't mask it."""
    original = PermissionError(13, "Permission denied")

    def _raise() -> str:
        raise original

    monkeypatch.setattr(os, "getcwd", _raise)
    with pytest.raises(PermissionError), report_unreachable_cwd():
        raise PermissionError(13, "Permission denied", "/elsewhere")
