from collections.abc import Generator
from pathlib import Path

import pytest

from gptme.tools.shell import ShellSession


@pytest.fixture
def shell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[ShellSession, None, None]:
    monkeypatch.chdir(tmp_path)
    session = ShellSession(cwd=str(tmp_path))
    session._skip_os_chdir = True
    yield session
    session.close()


@pytest.mark.slow
@pytest.mark.parametrize(
    "command",
    [
        "cp missing.txt backup.txt; rm -rf out",
        "if [ -d out ]; then cp missing.txt backup.txt; rm -rf out; fi",
        "for item in out; do cp missing.txt backup.txt; rm -rf out; done",
        "migrate() { cp missing.txt backup.txt; rm -rf out; }; migrate",
    ],
)
def test_set_e_on_its_own_line_covers_the_rest_of_the_call(
    shell: ShellSession, tmp_path: Path, command: str
) -> None:
    (tmp_path / "out").mkdir()

    status, stdout, stderr = shell.run(f"set -e\n{command}\necho migrated")

    assert (tmp_path / "out").is_dir(), "Bash must stop at the failing cp"
    assert status == 1
    assert "migrated" not in stdout
    assert "missing.txt" in stderr


@pytest.mark.slow
@pytest.mark.parametrize("ending", ["echo done", "false && echo skipped"])
def test_errexit_is_reset_even_when_a_call_stops_early(
    shell: ShellSession, ending: str
) -> None:
    status, _, _ = shell.run(f"builtin set -e\n{ending}\necho last")
    assert status == (1 if ending.startswith("false") else 0)
    process = shell.process

    status, stdout, _ = shell.run("false; echo next_call")

    assert status == 0
    assert stdout == "next_call"
    assert shell.process is process, "Reset must keep the persistent shell alive"


@pytest.mark.slow
def test_errexit_can_be_disabled_within_a_call(shell: ShellSession) -> None:
    status, stdout, _ = shell.run("set -e\nset +e\nfalse; echo continued")

    assert status == 0
    assert stdout == "continued"


@pytest.mark.slow
def test_call_starting_with_a_tty_command_resets_the_persistent_shell(
    shell: ShellSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert shell.run("set -e")[0] == 0
    process = shell.process
    # TTY commands use their own Bash and cannot reset the persistent shell.
    monkeypatch.setattr(shell, "_command_needs_tty", lambda cmd: cmd == "sudo true")
    monkeypatch.setattr(shell, "_run_with_tty", lambda *args, **kwargs: (0, "", ""))

    status, stdout, _ = shell.run("sudo true\nfalse; echo next_call")

    assert status == 0
    assert stdout == "next_call"
    assert shell.process is process


@pytest.mark.slow
@pytest.mark.parametrize("setup", ["set -eo pipefail", "trap 'echo ERR' ERR"])
def test_restoring_pipestatus_is_no_failure_of_its_own(
    shell: ShellSession, setup: str
) -> None:
    """Bringing back a failed pipeline must not end the shell or run a trap."""
    process = shell.process

    result = shell.run(f'{setup}\n: kept; ! (exit 3)\necho "$_ ${{PIPESTATUS[*]}}"')

    assert result == (0, "kept 3", "")
    assert shell.process is process
