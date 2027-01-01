"""A command returns at once, unless something can still write to its stderr."""

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from gptme.tools import shell_process
from gptme.tools.shell import ShellSession

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX bash transport")


def _see_only(monkeypatch: pytest.MonkeyPatch, *pids: int) -> None:
    """Hide the other tests' processes: one that ends during the scan means "in doubt"."""
    import gptme.tools.shell as shell_module

    running = shell_module._running_processes
    monkeypatch.setattr(
        shell_module,
        "_running_processes",
        lambda: {process for process in running() if process[0] in pids},
    )


def test_stderr_sync_preserves_output_and_large_multichunk_stderr():
    """Stderr across multiple 64 KiB read chunks (without trailing newline) stays intact."""
    shell = ShellSession()
    try:
        rc, out, err = shell.run(
            "printf 'out-no-nl'; printf 'err-no-nl' >&2", output=False
        )
        assert (rc, out, err) == (0, "out-no-nl", "err-no-nl")

        # >128 KiB on stderr without trailing newline exercises multi-chunk reads
        rc, out, err = shell.run(
            "python3 -c 'import sys; sys.stderr.write(\"E\" * 150000)'", output=False
        )
        assert rc == 0
        assert out == ""
        assert len(err) == 150000
        assert err == "E" * 150000
    finally:
        shell.close()


def test_stderr_sync_fallback_on_redirected_fd2(tmp_path: Path):
    """A persistent redirect of fd 2 keeps working."""
    err_file = tmp_path / "redirected_err.log"

    # Case 1: exec 3>&2 2>/tmp/file (keeps pipe open on fd 3 so shell doesn't
    # treat pipe EOF as a closed output pipe).
    shell = ShellSession()
    try:
        rc, out, err = shell.run(
            f"exec 3>&2 2>{err_file}; echo ok; echo to-file >&2", output=False
        )
        assert rc == 0
        assert out == "ok"
        assert err == ""
        file_text = err_file.read_text(encoding="utf-8")
        assert file_text == "to-file\n"
    finally:
        shell.close()

    # Case 2: exec 3>&2 2>&1
    shell = ShellSession()
    try:
        rc, out, err = shell.run(
            "exec 3>&2 2>&1; echo out-line; echo err-merged >&2", output=False
        )
        assert rc == 0
        assert out == "out-line\nerr-merged"
        assert err == ""
    finally:
        shell.close()

    # Case 3: set -e with exec 3>&2 2>/dev/null — protocol must not abort under errexit
    shell = ShellSession()
    try:
        rc, out, err = shell.run(
            "set -e; exec 3>&2 2>/dev/null; echo survived", output=False
        )
        assert rc == 0
        assert out == "survived"
        assert err == ""
    finally:
        shell.close()


def test_stderr_byte_cap_is_exact(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GPTME_SHELL_MAX_OUTPUT_BYTES", "1000")
    shell = ShellSession()
    try:
        # Exactly 1000 bytes on stderr: must succeed
        rc, out, err = shell.run(
            "python3 -c 'import sys; sys.stderr.write(\"x\" * 1000)'", output=False
        )
        assert rc == 0
        assert out == ""
        assert err == "x" * 1000

        # 1001 bytes on stderr: must trip the byte cap (-125)
        rc2, out2, _err2 = shell.run(
            "python3 -c 'import sys; sys.stderr.write(\"y\" * 1001)'", output=False
        )
        assert rc2 == -125
        assert "output truncated" in out2
    finally:
        shell.close()


@pytest.mark.parametrize(
    "command",
    [
        "(sleep 0.05; echo late-error >&2) &",
        "serve() { (sleep 0.05; echo late-error >&2) & }; serve",
        "bash -c 'echo late-error >&2' 2> >(sleep 0.03; cat >&2)",
        "bash -c 'echo late-error >&2' 2> >(sleep 0.03; cat >&2) | cat",
        # Nothing in these commands shows that something keeps running.
        "bash {script}",
        "earlier_job",
        "earlier_filter",
        "python3 {launcher}",
        "setsid -f bash -c 'sleep 0.05; echo late-error >&2'",
    ],
)
def test_stderr_just_after_return_is_still_captured(command: str, tmp_path: Path):
    """A server failing at startup or a stderr filter writes after the command returns."""
    if command.startswith("setsid") and not shutil.which("setsid"):
        pytest.skip("setsid not available")
    script = tmp_path / "start.sh"
    script.write_text("(sleep 0.05; echo late-error >&2) &\n")
    launcher = tmp_path / "launch.py"
    launcher.write_text(
        "import subprocess\n"
        "subprocess.Popen(['sh', '-c', 'sleep 0.05; echo late-error >&2'],"
        " start_new_session=True)\n"
    )
    command = command.replace("{script}", str(script))
    command = command.replace("{launcher}", str(launcher))
    shell = ShellSession()
    try:
        shell.run(
            "earlier_job() { (sleep 0.05; echo late-error >&2) & }\n"
            "earlier_filter() { bash -c 'echo late-error >&2'"
            " 2> >(sleep 0.05; cat >&2); }",
            output=False,
        )
        _rc, _out, err = shell.run(command, output=False)
        assert err == "late-error"
        assert shell.run("echo ok; echo e >&2", output=False) == (0, "ok", "e")
    finally:
        shell.close()


@pytest.mark.skipif(sys.platform != "darwin", reason="needs libproc")
@pytest.mark.parametrize("own_session", [False, True])
def test_late_stderr_of_a_root_process_is_still_captured(
    own_session: bool, tmp_path: Path
):
    """Another user's descriptors can't be read, so its session and coalition tell."""
    if subprocess.run(["sudo", "-n", "true"], check=False).returncode:
        pytest.skip("needs sudo without a password")
    script = tmp_path / "launch.py"
    script.write_text(
        "import subprocess\n"
        "subprocess.Popen(['sh', '-c', 'sleep 0.05; echo late-error >&2; sleep 1'],"
        f" start_new_session={own_session})\n"
    )
    shell = ShellSession()
    try:
        _rc, _out, err = shell.run(f"sudo -n python3 {script}", output=False)
        assert err == "late-error"
    finally:
        shell.close()


@pytest.mark.skipif(
    not sys.platform.startswith(("linux", "darwin")), reason="needs /proc or libproc"
)
def test_foreground_command_skips_the_timed_drain(monkeypatch: pytest.MonkeyPatch):
    """No 0.1s stderr polls when only the shell holds the pipe."""
    import gptme.tools.shell as shell_module

    shell = ShellSession()
    timeouts: list[float | None] = []
    real = shell_module._wait_readable

    def spy(fds: list[int], timeout: float | None) -> list[int]:
        ready = real(fds, timeout)
        if fds == [shell.stderr_fd] and not ready:
            timeouts.append(timeout)
        return ready

    try:
        monkeypatch.setattr(shell_module, "_wait_readable", spy)
        _see_only(monkeypatch, os.getpid(), shell.process.pid)
        assert shell.run("echo hi; echo e >&2", output=False) == (0, "hi", "e")
        assert timeouts.count(0.1) == 0
    finally:
        shell.close()


def test_persistent_stderr_filter(tmp_path: Path):
    log = tmp_path / "filtered.log"
    shell = ShellSession()
    try:
        shell.run(f"exec 3>&2 2> >(cat >{log})", output=False)
        assert shell.run("echo ok; echo e >&2", output=False) == (0, "ok", "")
        shell.run("exec 2>&3 3>&-", output=False)
        assert shell.run("echo e2 >&2", output=False) == (0, "", "e2")
    finally:
        shell.close()
    deadline = time.monotonic() + 5
    while log.read_text(encoding="utf-8") != "e\n" and time.monotonic() < deadline:
        time.sleep(0.01)
    assert log.read_text(encoding="utf-8") == "e\n"


def test_user_printf_function_does_not_break_completion():
    shell = ShellSession()
    try:
        shell.run("printf() { echo hijack >&2; }", output=False)
        assert shell.run("echo ok; echo e >&2", output=False) == (0, "ok", "e")
    finally:
        shell.close()


@pytest.mark.parametrize("name", ["printf", "pwd", "export"])
def test_user_function_does_not_break_restored_state(tmp_path: Path, name: str):
    """The directory and exports survive a shell that dies later."""
    target = tmp_path / "there"
    target.mkdir()
    shell = ShellSession()
    try:
        shell.run(f"cd {target}; export KEPT=yes", output=False)
        shell.run(f"{name}() {{ echo hijack; }}", output=False)
        shell.run("kill -9 $$", output=False)
        _rc, out, _err = shell.run('echo "$KEPT $PWD"', output=False)
        assert out.splitlines()[-1] == f"yes {target.resolve()}"
    finally:
        shell.close()


@pytest.mark.skipif(
    not sys.platform.startswith(("linux", "darwin")), reason="needs /proc or libproc"
)
def test_reused_pid_is_looked_at_again():
    """A pid remembered as harmless can come back as a job holding the pipe."""
    from gptme.tools.shell import _pipe_has_other_holder, _running_processes

    shell = ShellSession()
    try:
        _rc, out, _err = shell.run("sleep 5 & echo $!", output=False)
        # As if an older process with this pid had been cleared before.
        others = {p for p in _running_processes() if p[0] != int(out)}
        shell._cleared_processes = others | {(int(out), 1)}
        assert _pipe_has_other_holder(
            shell.stderr_fd, shell.process.pid, shell._cleared_processes
        )
        shell.run("kill %1", output=False)
    finally:
        shell.close()


@pytest.mark.skipif(
    not sys.platform.startswith(("linux", "darwin")), reason="needs /proc or libproc"
)
def test_gptme_itself_is_not_a_holder(monkeypatch: pytest.MonkeyPatch):
    """gptme reads the pipe, so it holds it too, cleared or not."""
    from gptme.tools.shell import _pipe_has_other_holder, _running_processes

    shell = ShellSession()
    try:
        _see_only(monkeypatch, os.getpid(), shell.process.pid)
        # As if gptme's /proc entry got a new inode and dropped out of the set.
        cleared = {p for p in _running_processes() if p[0] != os.getpid()}
        assert not _pipe_has_other_holder(shell.stderr_fd, shell.process.pid, cleared)
    finally:
        shell.close()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs a Linux /proc")
def test_sandbox_wrappers_are_not_holders(monkeypatch: pytest.MonkeyPatch):
    """Under a sandbox the Popen pid is a wrapper; it and the Bash below hold the pipe."""
    from gptme.tools.shell import _pipe_has_other_holder, _running_processes

    read_end, write_end = os.pipe()
    wrapped = subprocess.Popen(
        ["sh", "-c", "bash -c 'read -t 30; :'; :"],
        stdin=subprocess.PIPE,
        stderr=write_end,
    )
    os.close(write_end)
    try:
        deadline = time.monotonic() + 5
        # The child is there at once, but it takes a moment until it is Bash.
        while shell_process._command_parent_pid(wrapped.pid) == wrapped.pid:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        shell = ShellSession.__new__(ShellSession)
        shell.process, shell._shell_wrapped, shell._command_parent = wrapped, True, None
        chain = shell._shell_chain()
        assert chain == [wrapped.pid, *shell_process._child_pids(wrapped.pid)]
        _see_only(monkeypatch, os.getpid(), *chain)
        cleared = {p for p in _running_processes() if p[0] not in chain}
        assert not _pipe_has_other_holder(read_end, wrapped.pid, set(cleared), chain)
        assert _pipe_has_other_holder(read_end, wrapped.pid, cleared)
    finally:
        wrapped.communicate(b"\n", timeout=5)
        os.close(read_end)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs a Linux /proc")
def test_shell_works_without_proc(monkeypatch: pytest.MonkeyPatch):
    """A chroot or minimal container may not have /proc mounted."""
    import gptme.tools.shell as shell_module

    def no_proc() -> set[tuple[int, int]]:
        raise FileNotFoundError("/proc")

    monkeypatch.setattr(shell_module, "_running_processes", no_proc)
    shell = ShellSession()
    try:
        assert shell.run("echo ok; echo e >&2", output=False) == (0, "ok", "e")
        _rc, _out, err = shell.run("(sleep 0.05; echo late >&2) &", output=False)
        assert err == "late"
    finally:
        shell.close()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs a Linux /proc")
def test_unreadable_process_is_not_remembered_as_harmless(
    monkeypatch: pytest.MonkeyPatch,
):
    """Its descriptors can turn unreadable between listing and reading them."""
    import gptme.tools.shell as shell_module

    shell = ShellSession()
    try:
        _rc, out, _err = shell.run("sleep 5 & echo $!", output=False)
        job = f"/proc/{out}/fd/"
        real = shell_module.os.readlink

        def readlink(path: str) -> str:
            if str(path).startswith(job):
                raise PermissionError(path)
            return real(path)

        with monkeypatch.context() as patch:
            patch.setattr(shell_module.os, "readlink", readlink)
            assert shell_module._pipe_has_other_holder(
                shell.stderr_fd, shell.process.pid, shell._cleared_processes
            )
        assert int(out) not in {pid for pid, _ in shell._cleared_processes}
        shell.run("kill %1", output=False)
    finally:
        shell.close()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs a Linux /proc")
def test_detached_unreadable_process_is_waited_for_once(
    monkeypatch: pytest.MonkeyPatch,
):
    """A daemon that detached and changed user may still report a startup error."""
    import gptme.tools.shell as shell_module

    shell = ShellSession()
    try:
        _rc, out, _err = shell.run("setsid sleep 5 & echo $!", output=False)
        real = shell_module.os.listdir

        def listdir(path: str) -> list[str]:
            if str(path) == f"/proc/{out}/fd":
                raise PermissionError(path)
            return real(path)

        def holder() -> bool:
            return shell_module._pipe_has_other_holder(
                shell.stderr_fd, shell.process.pid, shell._cleared_processes
            )

        with monkeypatch.context() as patch:
            _see_only(patch, shell.process.pid, int(out))
            patch.setattr(shell_module.os, "listdir", listdir)
            assert holder()
            assert int(out) in {pid for pid, _ in shell._cleared_processes}

            # The same process in another cgroup is not from this shell.
            shell._cleared_processes = {
                p for p in shell._cleared_processes if p[0] != int(out)
            }
            read = shell_module.Path.read_bytes
            patch.setattr(
                shell_module.Path,
                "read_bytes",
                lambda path: (
                    b"0::/system.slice/cron.service\n"
                    if str(path) == f"/proc/{out}/cgroup"
                    else read(path)
                ),
            )
            assert not holder()
        shell.run(f"kill {out}", output=False)
    finally:
        shell.close()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs a Linux /proc")
def test_hidepid_proc_mount_returns_unsure(monkeypatch: pytest.MonkeyPatch):
    """When /proc is mounted with hidepid, other users' processes are invisible."""
    import gptme.tools.shell as shell_module

    real_read_text = shell_module.Path.read_text

    def fake_read_text(path: shell_module.Path, *args, **kwargs) -> str:
        if str(path) == "/proc/self/mountinfo":
            return "994 992 0:92 / /proc rw,nosuid,nodev,noexec,relatime - proc proc rw,hidepid=invisible\n"
        return real_read_text(path, *args, **kwargs)

    shell_module._proc_hides_other_users.cache_clear()
    try:
        with monkeypatch.context() as patch:
            patch.setattr(shell_module.Path, "read_text", fake_read_text)
            assert shell_module._proc_hides_other_users()
            assert shell_module._pipe_has_other_holder(0, os.getpid(), set())
    finally:
        shell_module._proc_hides_other_users.cache_clear()
