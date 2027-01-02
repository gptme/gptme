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
        "sudo -un root ls",  # so does the n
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
        "sudo -nu root true",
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


def test_gptmes_own_environment_stays_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shell: ShellSession
) -> None:
    """What the script unset or stopped exporting must not come back."""
    monkeypatch.setenv("GONE", "old")
    monkeypatch.setenv("KEPT", "old")
    monkeypatch.setenv("LATER", "new")  # the shell started without it
    shell.run("export GONE=old KEPT=old", output=False)
    shell.run("unset GONE LATER; export -n KEPT", output=False)
    show = 'echo "${GONE-unset} ${LATER-unset} $KEPT"; env | grep -c ^KEPT= || true'

    _, in_sudo, _ = shell.run(f"sudo true; {show}", output=False)
    _, after, _ = shell.run(show, output=False)

    assert in_sudo == after == "unset unset old\n0"


def test_removals_in_a_sudo_line_come_back(shell: ShellSession) -> None:
    shell.run("A=1; export B=2; f() { echo f; }", output=False)

    shell.run("unset A && export -n B && unset -f f && sudo true", output=False)
    _, stdout, _ = shell.run(
        'echo "${A-unset} $B"; env | grep -c ^B= || true; type f 2>/dev/null || echo no f',
        output=False,
    )

    assert stdout == "unset 2\n0\nno f"


def test_no_names_of_our_own_are_left(shell: ShellSession) -> None:
    names = "compgen -v | grep -v '^BASH'; compgen -A function"
    before = shell.run(names, output=False)[1].split()

    shell.run("sudo true", output=False)

    assert set(shell.run(names, output=False)[1].split()) - set(before) == set()


def test_memory_limit_holds(shell: ShellSession) -> None:
    shell._memory_limit = 2 * 1024**3

    assert shell.run("sudo true; ulimit -v", output=False)[1] == str(2 * 1024**2)


def test_folder_that_is_missing_stops_the_sudo(
    shell: ShellSession, tmp_path: Path
) -> None:
    (tmp_path / "x").mkdir()

    status, _, _ = shell.run("cd missing && sudo rm -rf ./x", output=False)

    assert status != 0
    assert (tmp_path / "x").is_dir()


def test_timeout_keeps_the_state(shell: ShellSession) -> None:
    shell.run("V=3", output=False)

    assert shell.run("V=4; sudo sleep 30", output=False, timeout=0.5)[0] == -124
    assert shell.run('echo "$V"', output=False)[1] == "3"


def test_output_is_capped(
    shell: ShellSession, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GPTME_SHELL_MAX_OUTPUT_BYTES", "100000")
    shell.run("V=3", output=False)

    status, stdout, _ = shell.run("sudo yes", output=False, timeout=30)

    assert status == -125
    assert "output truncated" in stdout
    assert 100_000 <= len(stdout) < 101_000
    assert shell.run('echo "$V"', output=False)[1] == "3"
    assert shell.get_cwd() == tmp_path.resolve()
