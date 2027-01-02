"""``sudo`` lines run in a second Bash with a terminal, as if the shell ran them."""

import _thread
import os
import subprocess
import tempfile
import threading
import time
from collections.abc import Generator
from pathlib import Path
from types import SimpleNamespace

import pytest

from gptme.tools import shell as shell_module
from gptme.tools import shell_process, shell_tty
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
    assert shell.run('echo "$V"', output=False)[1] == "4"


def test_failure_under_set_e_keeps_folder_and_variables(
    shell: ShellSession, tmp_path: Path
) -> None:
    (tmp_path / "build").mkdir()

    result = shell.run(
        "set -e\ncd build && V=1 && sudo sh -c 'exit 7'; echo went on", output=False
    )

    assert result == (7, "", "")
    assert shell.run('echo "$V"; pwd', output=False)[1] == (
        f"1\n{(tmp_path / 'build').resolve()}"
    )


@pytest.mark.parametrize(
    "command",
    [
        "f() { local V=local; sudo true; exit 7; }; f inner",
        "V=after; trap 'echo bye' EXIT; sudo true; exit 7",
        "V=after; sudo true; exec sh -c 'exit 7'",
    ],
)
def test_says_when_changes_are_lost(shell: ShellSession, command: str) -> None:
    shell.run("V=before; set -- outer", output=False)

    status, _, stderr = shell.run(command, output=False)

    assert status == 7
    assert "what it changed in the shell" in stderr
    assert shell.run('echo "$V $1"', output=False)[1] == "before outer"


def test_trap_of_the_command_runs_once(shell: ShellSession) -> None:
    result = shell.run("V=3; trap 'echo bye' EXIT; sudo true", output=False)

    assert result == (0, "bye", "")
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
    assert "drwx------" in stdout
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
    # Bash itself adds BASH_COMPAT when `shopt` sets a compat option.
    names = "compgen -v | grep -vx BASH_COMPAT; compgen -A function"
    before = shell.run(names, output=False)[1].split()

    shell.run("sudo true", output=False)

    assert set(shell.run(names, output=False)[1].split()) - set(before) == set()


@pytest.mark.parametrize(
    ("option", "expected"),
    [
        ("v", 'sudo echo "$_"'),
        ("x", "++ sudo echo last"),
        ("vx", 'sudo echo "$_"\n++ sudo echo last'),
    ],
)
def test_tracing_shows_only_the_command(
    shell: ShellSession, option: str, expected: str
) -> None:
    shell.run(f"set -{option}; : last", output=False)

    status, stdout, stderr = shell.run('sudo echo "$_"', output=False)

    # `set -v` also shows the line that keeps the result, as it does without sudo.
    lines = [line for line in stderr.splitlines() if "__gptme_rc=$?" not in line]
    assert (status, stdout, "\n".join(lines)) == (0, "last", expected)
    assert "v" in option or "__gptme" not in stderr
    assert set(option) <= set(shell.run("echo $-", output=False)[1])


def test_a_process_that_ended_is_not_stopped(monkeypatch: pytest.MonkeyPatch) -> None:
    """Its number can belong to another process by then."""
    proc = subprocess.Popen(["true"])
    proc.wait()
    killed: list[int] = []
    monkeypatch.setattr(shell_process, "_kill_descendants", killed.append)

    assert shell_process._stop_process_tree(proc) == []
    assert killed == []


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


def test_says_when_the_last_output_is_cut(
    shell: ShellSession, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A background job can pass the limit after the last look at it."""

    class Event(threading.Event):
        def set(self) -> None:
            # Nobody checks the limit from here on, so let the job write now.
            (tmp_path / "go").touch()
            deadline = time.monotonic() + 20
            while not (tmp_path / "written").exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            super().set()

    patched = SimpleNamespace(**{**vars(threading), "Event": Event})
    monkeypatch.setattr(shell_module, "threading", patched)
    monkeypatch.setenv("GPTME_SHELL_MAX_OUTPUT_BYTES", "1000")
    job = "until [ -e go ]; do sleep 0.01; done; printf %02000d 0; touch written"

    status, stdout, _ = shell.run(f"sudo true; ({job}) &", output=False, timeout=30)

    assert (tmp_path / "written").exists()
    assert status == 0
    assert stdout.startswith("0" * 1000 + "\n[output truncated at ")
    assert "process killed" not in stdout


def test_exported_functions_reach_programs_and_come_back(shell: ShellSession) -> None:
    shell.run("f() { echo f; }; g() { echo g; }; export -f f g", output=False)

    in_line = shell.run("bash -c f && sudo true && bash -c g", output=False)[1]
    shell.run("h() { echo h; }; export -f h; export -fn g; sudo true", output=False)

    assert in_line.split() == ["f", "g"]
    after = shell.run("bash -c f; bash -c h; g; declare -Fx", output=False)[1]
    assert after.splitlines() == ["f", "h", "g", "declare -fx f", "declare -fx h"]


def test_interrupt_stops_what_the_line_started(
    shell: ShellSession, tmp_path: Path
) -> None:
    """In the TUI, Ctrl+C is raised in gptme's thread and the command gets no signal."""
    line = "sh -c 'echo started; touch started; sleep 2; touch late'; sudo true"

    def interrupt() -> None:
        deadline = time.monotonic() + 20
        while not (tmp_path / "started").exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        _thread.interrupt_main()

    thread = threading.Thread(target=interrupt)
    thread.start()
    with pytest.raises(KeyboardInterrupt) as interrupted:
        shell.run(line, output=False)
    thread.join()
    time.sleep(2.5)

    assert "started" in interrupted.value.args[0][0]
    assert not (tmp_path / "late").exists()


def test_arguments_reach_sudo_and_come_back(shell: ShellSession) -> None:
    """An empty ``$1`` is as dangerous as an empty ``$DIR``."""
    shell.run("set -- '/opt/my app' b", output=False)

    in_sudo = shell.run('sudo echo "$1/cache" $#', output=False)[1]
    shell.run("shift; sudo true", output=False)
    after = shell.run('echo "$1" $#', output=False)[1]
    shell.run("set --; sudo true", output=False)

    assert (in_sudo, after) == ("/opt/my app/cache 2", "b 1")
    assert shell.run("echo $#", output=False)[1] == "0"


def test_umask_reaches_the_line_and_comes_back(
    shell: ShellSession, tmp_path: Path
) -> None:
    shell.run("umask 077", output=False)
    shell.run("sudo true && touch private", output=False)
    shell.run("umask 027 && sudo true && touch group", output=False)

    assert (tmp_path / "private").stat().st_mode & 0o777 == 0o600
    assert (tmp_path / "group").stat().st_mode & 0o777 == 0o640
    assert shell.run("umask", output=False)[1] == "0027"


@pytest.mark.parametrize(
    ("before", "line", "show", "expected"),
    [
        ("A=(old)", "declare -A A=([key]=new)", 'echo "${!A[@]} ${A[key]}"', "key new"),
        ("declare -A A=([key]=old)", "A=(new)", 'echo "${!A[@]} ${A[0]}"', "0 new"),
        ("A=(old x)", "A=new", 'echo "${#A[@]} $A"', "1 new"),
        ("declare -i A=4", "A=new", 'echo "$A"', "new"),
        ("A=old", "export A", 'echo "${A-unset}"', "unset"),
    ],
)
def test_variable_of_another_type_comes_back(
    shell: ShellSession, before: str, line: str, show: str, expected: str
) -> None:
    shell.run(before, output=False)

    shell.run(f"unset A; {line}; sudo true", output=False)

    assert shell.run(show, output=False)[1] == expected


def test_bash_keeps_its_own_variables(shell: ShellSession) -> None:
    shell.run("sudo true", output=False)

    _, stdout, _ = shell.run(
        'f() { echo "$FUNCNAME"; }; f; [ "$RANDOM" != "$RANDOM" ] && echo random',
        output=False,
    )

    assert stdout == "f\nrandom"


@pytest.mark.parametrize(
    ("write", "timeout", "status"),
    [("yes | head -c 200000", 30, -125), (":", 0.5, -124)],
)
def test_stopped_line_does_not_go_on(
    shell: ShellSession,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write: str,
    timeout: float,
    status: int,
) -> None:
    monkeypatch.setenv("GPTME_SHELL_MAX_OUTPUT_BYTES", "100000")

    result = shell.run(
        f"sudo sh -c '{write}; sleep 1.5; touch inner'; touch outer",
        output=False,
        timeout=timeout,
    )
    time.sleep(2)

    assert result[0] == status
    assert "Still running" not in result[2]
    assert not (tmp_path / "inner").exists()
    assert not (tmp_path / "outer").exists()


@pytest.mark.skipif(not Path("/proc/self/comm").exists(), reason="needs /proc")
def test_says_when_roots_program_goes_on(
    shell: ShellSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stand-in sudo runs as us, so refuse the signals as the kernel would."""
    kill = os.kill

    def refuse(pid: int, sig: int) -> None:
        if Path(f"/proc/{pid}/comm").read_text(encoding="utf-8").strip() == "sleep":
            raise PermissionError
        kill(pid, sig)

    monkeypatch.setattr(os, "kill", refuse)

    status, _, stderr = shell.run("sudo sleep 3", output=False, timeout=0.5)

    assert status == -124
    assert "Still running, because only root can stop it: process " in stderr


@pytest.mark.parametrize(
    ("ending", "timeout", "status"),
    [("echo done", 30, 0), ("exit 7", 30, 7), ("sleep 5", 1, -124)],
)
def test_command_that_empties_tmp_keeps_its_result(
    shell: ShellSession,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ending: str,
    timeout: float,
    status: int,
) -> None:
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp))
    shell.run("V=before", output=False)

    result = shell.run(
        f"V=after; echo ran; sudo rm -rf {tmp}/*; {ending}",
        output=False,
        timeout=timeout,
    )

    assert result[0] == status
    assert "ran" in result[1]
    assert "what it changed in the shell" in result[2]
    assert list(tmp.iterdir()) == []
    assert shell.run('echo "$V"', output=False)[1] == "before"


def test_state_written_again_is_private(
    shell: ShellSession, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cleaner that deletes only files leaves the folder, which nobody else can open."""
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp))

    status, stdout, stderr = shell.run(
        f"umask 022; V=after; sudo find {tmp} -type f -delete; ls -ld {tmp}/*",
        output=False,
    )

    assert (status, stderr) == (0, "")
    assert stdout.startswith("drwx------")
    assert shell.run('echo "$V"', output=False)[1] == "after"


def test_state_is_not_written_through_a_link(
    shell: ShellSession, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp, target = tmp_path / "tmp", tmp_path / "target"
    tmp.mkdir()
    target.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp))

    status, _, stderr = shell.run(
        f'umask 022; d=$(echo {tmp}/*); sudo rm -rf "$d"; ln -s {target} "$d"',
        output=False,
    )

    assert status == 0
    assert "what it changed in the shell" in stderr
    assert list(target.iterdir()) == []


def test_state_file_is_private_whatever_the_umask(tmp_path: Path) -> None:
    state = tmp_path / "state"

    subprocess.run(
        ["bash", "-c", f"umask 022; {shell_tty.save_state(str(state))}"], check=True
    )

    assert state.stat().st_mode & 0o777 == 0o600
    assert "umask 0022" in state.read_text(encoding="utf-8")


def test_state_behind_a_link_is_not_used(tmp_path: Path) -> None:
    folder, link = tmp_path / "folder", tmp_path / "link"
    folder.mkdir()
    link.symlink_to(folder)
    subprocess.run(
        ["bash", "-c", shell_tty.save_state(str(folder / "state"))], check=True
    )

    assert shell_tty.is_complete(str(folder / "state"))
    assert not shell_tty.is_complete(str(link / "state"))


def test_state_of_another_user_is_not_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = tmp_path / "state"
    subprocess.run(["bash", "-c", shell_tty.save_state(str(state))], check=True)
    assert shell_tty.is_complete(str(state))

    monkeypatch.setattr(os, "geteuid", lambda: state.stat().st_uid + 1)

    assert not shell_tty.is_complete(str(state))


@pytest.mark.parametrize("joint", ["\n", None], ids=["next line", "next call"])
@pytest.mark.parametrize(
    ("first", "check", "expected"),
    [
        # Into the sudo line: a failed build must not be installed.
        (
            "(exit 2) | tee log",
            "if [ ${PIPESTATUS[0]} -eq 0 ]; then sudo echo INSTALLED; else echo no; fi",
            "no",
        ),
        ("(exit 2) | true", 'sudo echo "${PIPESTATUS[*]}"', "2 0"),
        # And back from it.
        ("sudo sh -c 'exit 3' | true", 'echo "${PIPESTATUS[*]}"', "3 0"),
        ("sudo sh -c 'exit 3' | true", 'sudo echo "${PIPESTATUS[*]}"', "3 0"),
        ("set -e; sudo sh -c 'exit 3' | true", 'echo "${PIPESTATUS[*]}"', "3 0"),
        ("sudo true | true | true", 'echo "${PIPESTATUS[*]}"', "0 0 0"),
    ],
)
def test_result_of_a_pipe_is_kept(
    shell: ShellSession, joint: str | None, first: str, check: str, expected: str
) -> None:
    if joint is None:
        assert shell.run(first, output=False)[0] == 0
        result = shell.run(check, output=False)
    else:
        result = shell.run(first + joint + check, output=False)

    assert result == (0, expected, "")


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("sudo sh -c 'exit 3' | (exit 4)", "3 4"),
        ("set -e; sudo sh -c 'exit 3' | (exit 4)", "3 4"),
        ("sudo true; exec sh -c 'exit 7'", "7"),  # the state is lost
        ("sudo kill $!", "1"),  # not run
    ],
)
def test_failure_is_still_one_in_the_next_call(
    shell: ShellSession, command: str, expected: str
) -> None:
    assert shell.run(command, output=False)[0] != 0

    assert shell.run('echo "${PIPESTATUS[*]}"', output=False)[1] == expected


def test_timeout_is_a_failure_in_the_next_call(shell: ShellSession) -> None:
    assert shell.run("sudo sleep 30 | cat", output=False, timeout=0.5)[0] == -124

    assert shell.run('echo "${PIPESTATUS[*]}"', output=False)[1] == "124"


def test_long_input(shell: ShellSession, tmp_path: Path) -> None:
    text = "it's a line\n" * 20_000

    result = shell.run(
        f"cat <<'EOF' | sudo tee out >/dev/null\n{text}EOF", output=False
    )

    assert result == (0, "", "")
    assert (tmp_path / "out").read_text(encoding="utf-8") == text


def test_cd_back_fails_without_an_earlier_folder(shell: ShellSession) -> None:
    shell.run("unset OLDPWD; sudo true", output=False)

    assert shell.run("cd -", output=False)[0] != 0


def test_cd_back_after_sudo(shell: ShellSession, tmp_path: Path) -> None:
    (tmp_path / "build").mkdir()
    shell.run("cd build\nsudo true", output=False)

    assert shell.run("cd - >/dev/null; pwd", output=False)[1] == str(tmp_path.resolve())


def test_set_a_exports_only_what_comes_after_it(shell: ShellSession) -> None:
    shell.run("before=1; set -a; after=1", output=False)

    _, inside, _ = shell.run("sudo env", output=False)
    _, later, _ = shell.run("new=1; env", output=False)

    for names in (inside, later):
        assert "\nafter=1" in f"\n{names}"
        assert "\nbefore=1" not in f"\n{names}"
    assert "__gptme_before" not in inside
    assert "\nnew=1" in f"\n{later}"


@pytest.mark.parametrize("pid", ["$!", "${!}", '"$!"'])
def test_background_pid_of_an_earlier_line(shell: ShellSession, pid: str) -> None:
    status, _, stderr = shell.run(f"sleep 0.1 &\nsudo echo {pid}", output=False)

    assert status != 0
    assert "pid=$!" in stderr


def test_background_pid_of_the_same_line(shell: ShellSession) -> None:
    status, stdout, _ = shell.run('sleep 0.1 & sudo echo "$!"', output=False)

    assert status == 0
    assert stdout.isdigit()


@pytest.mark.parametrize(
    "command",
    [
        "sudo sed -i '$!d' file",
        "cat <<'EOF' | sudo tee out\nkill $!\nEOF",
        "sudo test ! -e x",
        "sudo echo \\$!",
    ],
)
def test_not_a_background_pid(command: str) -> None:
    assert not shell_tty.needs_background_pid(command)
