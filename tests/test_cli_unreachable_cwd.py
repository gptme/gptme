"""CLI entry points report a cwd under a non-searchable ancestor cleanly."""

import os
from pathlib import Path

import pytest
from click.testing import CliRunner

from gptme.cli.fatal_error import _refuse_unreachable_cwd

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


def test_reachable_cwd_is_accepted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    _refuse_unreachable_cwd()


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


def test_workspace_option_fails_without_traceback(locked_cwd: Path):
    """--workspace is checked while parsing, before the cwd check runs.

    Uses the absolute path a real caller passes (``gptme --workspace "$PWD"``).
    It cannot be stat'ed, so option parsing rejects it as a usage error.
    """
    from gptme.cli.main import main

    result = CliRunner().invoke(
        main, ["-n", "--non-interactive", "--workspace", str(locked_cwd), "hi"]
    )
    assert result.exit_code == 2, result.output
    assert not isinstance(result.exception, PermissionError)


@pytest.mark.parametrize("args", [["--version"], ["--version-json"], ["--help"]])
def test_cwd_free_options_still_work(locked_cwd: Path, args: list[str]):
    """Options that never touch the cwd work there, as they do on master."""
    from gptme.cli.main import main

    result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output
    assert "Cannot access the current directory" not in result.output


@pytest.mark.parametrize(
    "args",
    [["skills", "--help"], ["models", "list", "--help"], ["skills", "list", "--help"]],
)
def test_util_subcommand_help_still_works(locked_cwd: Path, args: list[str]):
    """Subcommand help is parsed after the group's invoke, so it must not be refused."""
    from gptme.cli.util import main

    result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output
    assert "Cannot access the current directory" not in result.output


def test_main_forwarded_subcommand_help_still_works(
    locked_cwd: Path, monkeypatch: pytest.MonkeyPatch
):
    """``gptme chats --help`` is forwarded to gptme-util, which prints the help."""
    import gptme.cli.main as cli_main

    calls: list[list[str]] = []

    def fake_call(cmd: list[str], **kw: object) -> int:
        calls.append(cmd)
        return 0

    monkeypatch.setattr(cli_main, "_same_env_executable", lambda name: name)
    monkeypatch.setattr(cli_main.subprocess, "call", fake_call)

    result = CliRunner().invoke(cli_main.main, ["chats", "--help"])
    assert result.exit_code == 0, result.output
    assert calls == [["gptme-util", "chats", "--help"]]


def test_util_help_still_works(locked_cwd: Path):
    from gptme.cli.util import main

    result = CliRunner().invoke(main, ["--help"])
    assert result.exit_code == 0, result.output


def test_deleted_cwd_is_not_reported_as_unreachable(
    monkeypatch: pytest.MonkeyPatch,
):
    """A deleted cwd is a different failure: leave it to the code that hits it."""

    def _raise() -> str:
        raise FileNotFoundError(2, "No such file or directory")

    monkeypatch.setattr(os, "getcwd", _raise)
    _refuse_unreachable_cwd()
