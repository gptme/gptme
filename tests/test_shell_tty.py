"""``sudo`` lines run in a second Bash with a terminal, as if the shell ran them."""

from collections.abc import Generator
from pathlib import Path

import pytest

from gptme.tools import shell_tty
from gptme.tools.shell import ShellSession


@pytest.fixture
def shell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[ShellSession, None, None]:
    """A shell at a terminal, with a ``sudo`` that only runs its arguments."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    sudo = bin_dir / "sudo"
    sudo.write_text('#!/bin/sh\nexec "$@"\n')
    sudo.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir), prepend=":")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ShellSession, "_can_use_tty", lambda self: True)
    session = ShellSession(cwd=str(tmp_path))
    session._skip_os_chdir = True
    yield session
    session.close()


@pytest.mark.parametrize(
    "command",
    [
        "sudo apt install vim",
        "sudo -u root ls",
        "sudo -uSam ls",  # the S belongs to the name
        "sudo tail -n 50 /var/log/syslog",
        "sudo ss -tlnp",
        "sudo pacman -S ffmpeg",
        "sudo -- tail -n 50 /var/log/syslog",
        "cd build && sudo make install",
        "command -v ffmpeg || sudo apt install ffmpeg",
        "echo line | sudo tee -a /etc/hosts",
        "if true; then sudo reboot; fi",
        "FOO=1 sudo env",
    ],
)
def test_asks_for_password(command: str) -> None:
    assert shell_tty.asks_for_password(command)


@pytest.mark.parametrize(
    "command",
    [
        "sudo -n true",
        "sudo -u root -n true",
        "sudo -En true",
        "sudo --non-interactive true",
        "echo secret | sudo -S true",
        "sudo --stdin true",
        "echo sudo",
        "echo 'run sudo reboot'",
        "cat <<'EOF'\nsudo reboot\nEOF",
        "ls",
    ],
)
def test_does_not_ask_for_password(command: str) -> None:
    assert not shell_tty.asks_for_password(command)


@pytest.mark.parametrize(
    "setup",
    [
        "DIR='/opt/my app'",
        "export DIR='/opt/my app'",
        "dir() { echo '/opt/my app'; }\nDIR=$(dir)",
        "set -euo pipefail\nDIR='/opt/my app'",
    ],
)
def test_variables_reach_sudo(shell: ShellSession, setup: str) -> None:
    """An empty ``$DIR`` would make this ``rm -rf /cache``."""
    result = shell.run(f'{setup}\nsudo echo rm -rf "$DIR/cache"', output=False)

    assert result == (0, "rm -rf /opt/my app/cache", "")


def test_functions_and_last_argument_reach_sudo(shell: ShellSession) -> None:
    status, stdout, _ = shell.run(
        'name() { echo app; }\n: /opt/last\nsudo echo "$_" "$(name)"', output=False
    )

    assert (status, stdout) == (0, "/opt/last app")


def test_folder_and_variables_come_back(shell: ShellSession, tmp_path: Path) -> None:
    (tmp_path / "build").mkdir()

    shell.run("cd build && V=3 && sudo true", output=False)
    status, stdout, _ = shell.run('echo "$V"; pwd', output=False)

    assert (status, stdout) == (0, f"3\n{(tmp_path / 'build').resolve()}")
    assert shell.get_cwd() == (tmp_path / "build").resolve()


def test_failure_keeps_status_and_state(shell: ShellSession) -> None:
    shell.run("V=3", output=False)

    assert shell.run("sudo sh -c 'exit 7'", output=False)[0] == 7
    assert shell.run("V=4; sudo true; exit 5", output=False)[0] == 5
    assert shell.run('echo "$V"', output=False)[1] == "3"


def test_set_e_covers_the_lines_after_sudo(shell: ShellSession) -> None:
    status, stdout, _ = shell.run(
        "set -e\nsudo true\nfalse; echo went on", output=False
    )

    assert status == 1
    assert "went on" not in stdout


def test_not_run_when_state_cannot_be_saved(
    shell: ShellSession, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shell_tty, "save_state", lambda path: "false")

    status, _, stderr = shell.run("sudo touch ran", output=False)

    assert status != 0
    assert "Not run" in stderr
    assert not (tmp_path / "ran").exists()


def test_state_file_is_removed(
    shell: ShellSession, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It holds every variable, and so perhaps a password."""
    folder = tmp_path / "tmp"
    folder.mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(folder))

    status, stdout, _ = shell.run(f"sudo ls -l {folder}", output=False)

    assert status == 0
    assert "-rw-------" in stdout
    assert list(folder.iterdir()) == []
