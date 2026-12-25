"""Foreground shell commands promote to conversation-owned jobs at a soft timeout."""

import _thread
import contextlib
import os
import shlex
import threading
import time
from collections.abc import Generator
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

import gptme.tools.shell as shell_module
from gptme.message import Message
from gptme.tools.shell import (
    PromotedJobProcess,
    ShellSession,
    _get_foreground_timeout,
    _promoted_next_cwd,
    _promoted_next_state,
    _workspace_cwd,
    execute_shell_impl,
    get_shell,
    get_workspace_cwd,
    set_shell,
    set_workspace_cwd,
)
from gptme.tools.shell_background import (
    _current_conversation_id,
    background_job_completion_hook,
    execute_output_command,
    list_background_jobs,
    reset_background_jobs,
)
from gptme.tools.shell_process import _descendant_pids


@pytest.fixture(autouse=True)
def _clean_shell_jobs() -> Generator[None, None, None]:
    ws_token = _workspace_cwd.set(None)
    cwd_token = _promoted_next_cwd.set(None)
    state_token = _promoted_next_state.set(None)
    reset_background_jobs()
    yield
    get_shell().close()
    reset_background_jobs()
    _promoted_next_state.reset(state_token)
    _promoted_next_cwd.reset(cwd_token)
    _workspace_cwd.reset(ws_token)


def test_foreground_timeout_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GPTME_SHELL_FOREGROUND_TIMEOUT", raising=False)
    assert _get_foreground_timeout() == 120.0

    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "0")
    assert _get_foreground_timeout() is None

    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "0.25")
    assert _get_foreground_timeout() == 0.25


@pytest.mark.slow
def test_slow_foreground_command_promotes_without_killing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "0.05")
    shell = ShellSession(cwd=str(tmp_path))
    set_shell(shell)

    started = time.monotonic()
    messages = list(
        execute_shell_impl(
            "printf before; sleep 2; printf after", logdir=None, timeout=4
        )
    )
    elapsed = time.monotonic() - started

    assert elapsed < 1.0
    assert "Promoted to background shell job #1" in messages[-1].content
    assert "before" in messages[-1].content

    jobs = list_background_jobs()
    assert len(jobs) == 1
    job = jobs[0]
    assert job.is_running()
    live_output = list(execute_output_command(str(job.id)))
    assert "before" in live_output[-1].content
    assert "Running" in live_output[-1].content
    job.process.wait(timeout=4)
    completions = _wait_for_completion()
    assert len(completions) == 1
    assert "finished (exit code 0)" in completions[0].content
    assert "before" in completions[0].content
    assert "after" in completions[0].content
    # Output shows as it comes, but not in the prompt once the job is in the background.
    assert "after" not in capsys.readouterr().out


@pytest.mark.slow
def test_promoted_command_releases_a_shell_seeded_with_tracked_cwd(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "0.05")
    workdir = tmp_path / "tracked"
    workdir.mkdir()
    shell = ShellSession(cwd=str(tmp_path))
    set_shell(shell)
    assert shell.run(f"cd {workdir}")[0] == 0

    messages = list(execute_shell_impl("sleep 1", logdir=None, timeout=2))

    assert "Promoted to background shell job" in messages[-1].content
    replacement = get_shell()
    assert replacement is not shell
    assert replacement.get_cwd() == workdir
    returncode, stdout, _ = replacement.run("pwd")
    assert returncode == 0
    assert stdout == str(workdir)


@pytest.mark.slow
def test_promoted_command_seeds_replacement_from_live_cwd(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """In-command cd is visible on the process before the PWD marker lands."""
    # 0.05s is too tight: bash may not have executed `cd` yet. 0.25s is still
    # well under the remaining sleep, and /proc cwd has updated by ~0.10s.
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "0.25")
    dest = tmp_path / "services" / "api"
    dest.mkdir(parents=True)
    shell = ShellSession(cwd=str(tmp_path))
    set_shell(shell)

    messages = list(execute_shell_impl(f"cd {dest}; sleep 1", logdir=None, timeout=2))

    assert "Promoted to background shell job" in messages[-1].content
    replacement = get_shell()
    assert replacement is not shell
    assert replacement.get_cwd() == dest
    returncode, stdout, _ = replacement.run("pwd")
    assert returncode == 0
    assert stdout == str(dest)


@pytest.mark.slow
@pytest.mark.parametrize("workspace", [True, False], ids=["server", "cli"])
def test_file_tools_follow_cwd_before_promoted_shell_is_replaced(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, workspace: bool
) -> None:
    from gptme.tools.base import current_workspace
    from gptme.tools.precommit import _get_repo_root
    from gptme.tools.save import execute_save_impl
    from gptme.tools.shell import _shell_var

    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "0.05")
    monkeypatch.setenv("GPTME_SHELL_MEMORY_GUARD", "0")
    monkeypatch.chdir(tmp_path)
    project = tmp_path / "project"
    project.mkdir()
    if workspace:
        set_workspace_cwd(str(tmp_path))
    shell = ShellSession(cwd=str(tmp_path))
    set_shell(shell)
    assert shell.run(f"cd {shlex.quote(str(project))}; git init -q")[0] == 0
    host_cwd = Path.cwd()

    messages = list(execute_shell_impl("sleep 30", logdir=None, timeout=60))
    assert "Promoted to background shell job" in messages[-1].content
    assert _shell_var.get() is None
    if workspace:
        # A subsequent server step still binds the initial workspace.
        set_workspace_cwd(str(tmp_path))

    list(execute_save_impl("after promotion", Path("result.txt")))
    assert (project / "result.txt").read_text().strip() == "after promotion"
    assert not (tmp_path / "result.txt").exists()
    assert current_workspace() == project.resolve()
    assert _get_repo_root() == project.resolve()
    assert get_workspace_cwd() == (str(project) if workspace else None)
    # Reading the promotion seed must neither consume it nor create a shell.
    assert _shell_var.get() is None
    assert _promoted_next_cwd.get() == str(project)
    assert Path.cwd() == host_cwd
    assert get_shell().get_cwd() == project


@pytest.mark.slow
def test_keyboard_interrupt_before_promotion_terminates_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Ctrl-C during the soft-timeout wait must not leave a busy shell."""
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "0.5")
    shell = ShellSession(cwd=str(tmp_path))
    set_shell(shell)
    real_wait = threading.Event.wait
    interrupted = {"done": False}

    def wait_soft_timeout(self: threading.Event, timeout: float | None = None) -> bool:
        if (
            not interrupted["done"]
            and timeout is not None  # the soft-timeout wait (polled in slices)
            and threading.current_thread() is threading.main_thread()
        ):
            interrupted["done"] = True
            raise KeyboardInterrupt
        return real_wait(self, timeout)

    monkeypatch.setattr(threading.Event, "wait", wait_soft_timeout)

    with pytest.raises(KeyboardInterrupt):
        list(execute_shell_impl("sleep 30", logdir=None, timeout=60))

    assert list_background_jobs() == []
    recovered = get_shell()
    returncode, stdout, _ = recovered.run("printf recovered")
    assert returncode == 0
    assert "recovered" in stdout


@pytest.mark.parametrize("separator", ["; ", " || ", "\n"])
def test_keyboard_interrupt_does_not_run_rest_of_list(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, separator: str
) -> None:
    """Ctrl-C in ``make test; git push`` must not go on to the push."""
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "30")
    set_shell(ShellSession(cwd=str(tmp_path)))
    get_shell().run("export KEPT=yes", output=False)
    real_wait = threading.Event.wait
    interrupted = {"done": False}

    def wait_until_started(self: threading.Event, timeout: float | None = None) -> bool:
        main = threading.current_thread() is threading.main_thread()
        if main and not interrupted["done"] and (tmp_path / "started").exists():
            interrupted["done"] = True
            raise KeyboardInterrupt
        return real_wait(self, timeout)

    monkeypatch.setattr(threading.Event, "wait", wait_until_started)
    command = f"touch started && sleep 30{separator}touch finished"
    messages = []
    with pytest.raises(KeyboardInterrupt):
        for message in execute_shell_impl(command, logdir=None, timeout=60):
            messages.append(message)  # noqa: PERF402

    assert "interrupted" in messages[-1].content
    # The replacement shell works, and keeps the directory and exports.
    returncode, stdout, _ = get_shell().run("echo $KEPT; pwd", output=False)
    assert returncode == 0
    assert stdout.split() == ["yes", str(tmp_path)]
    assert not (tmp_path / "finished").exists()


@pytest.mark.parametrize("next_command_starts", [True, False])
def test_keyboard_interrupt_between_commands_runs_nothing_more(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, next_command_starts: bool
) -> None:
    """A stop that lands while Bash is idle must not run the next command.

    ``commands`` are sent to Bash one by one, so there is a moment after
    ``make test`` returns and before ``git push`` is written.
    """
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "30")
    shell = ShellSession(cwd=str(tmp_path))
    set_shell(shell)
    between, stopped = threading.Event(), threading.Event()
    real_run, real_kill = shell._run, shell.interrupt_list
    real_wait = threading.Event.wait

    def run_then_pause(command: str, **kwargs):
        result = real_run(command, **kwargs)
        if command == "touch first":
            between.set()
            assert stopped.wait(10)
            if not next_command_starts:
                return (1, *result[1:])  # the worker ends with an idle, dead shell
        return result

    def interrupt_list() -> None:
        real_kill()
        stopped.set()

    def wait_until_between(self: threading.Event, timeout: float | None = None) -> bool:
        main = threading.current_thread() is threading.main_thread()
        if main and between.is_set() and not stopped.is_set():
            raise KeyboardInterrupt
        return real_wait(self, timeout)

    monkeypatch.setattr(shell, "_run", run_then_pause)
    monkeypatch.setattr(shell, "interrupt_list", interrupt_list)
    monkeypatch.setattr(threading.Event, "wait", wait_until_between)
    messages = []
    with pytest.raises(KeyboardInterrupt):
        for message in execute_shell_impl(
            "touch first\ntouch second", logdir=None, timeout=60
        ):
            messages.append(message)  # noqa: PERF402

    assert (tmp_path / "first").exists()
    assert not (tmp_path / "second").exists()
    # The restart note belongs to this call, and the next command is unaffected.
    assert "the shell exited" in messages[-1].content
    assert get_shell().run("printf ok", output=False)[:2] == (0, "ok")
    assert shell.consume_restart_notice() is None


@pytest.mark.parametrize(
    "child",
    [
        "touch started; sleep 30",
        # Handles SIGINT and exits 0, as pytest does: Bash would go on.
        "bash -c 'trap \"exit 0\" INT; touch started; while :; do sleep 0.1; done'",
    ],
    ids=["plain", "handles-sigint"],
)
@pytest.mark.parametrize("died_before", [False, True])
def test_interrupt_without_promotion_ends_list_and_replaces_shell(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, child: str, died_before: bool
) -> None:
    """The rest of the list never runs, and the restart note stays with this call.

    The same when Bash had died and this call first had to replace it.
    """
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "0")
    shell = ShellSession(cwd=str(tmp_path))
    set_shell(shell)
    if died_before:
        shell.process.kill()
        shell.process.wait()

    def interrupt_once_started() -> None:
        while not (tmp_path / "started").exists():
            time.sleep(0.02)
        _thread.interrupt_main()  # what Ctrl+C does: raise in the calling thread

    threading.Thread(target=interrupt_once_started, daemon=True).start()
    messages = []
    with pytest.raises(KeyboardInterrupt):
        for message in execute_shell_impl(
            f"{child}; touch finished; sleep 30", logdir=None, timeout=60
        ):
            messages.append(message)  # noqa: PERF402

    assert "the shell exited" in messages[-1].content
    assert get_shell().run("printf ok", output=False)[:2] == (0, "ok")
    assert shell.consume_restart_notice() is None
    assert not (tmp_path / "finished").exists()


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="needs procfs")
@pytest.mark.parametrize("command", ["touch started; sleep 30", "sleep 30.5"])
@pytest.mark.parametrize("foreground_timeout", ["0", "30"])
def test_interrupt_spares_a_job_from_an_earlier_call(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    command: str,
    foreground_timeout: str,
) -> None:
    """Ctrl+C on ``cd web && npm test`` must not kill the dev server before it."""
    if foreground_timeout == "0" and ";" not in command:
        pytest.skip("a single command without promotion interrupts the whole group")
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", foreground_timeout)
    shell = ShellSession(cwd=str(tmp_path))
    set_shell(shell)
    ticks = tmp_path / "ticks"
    # Writes to the shell's own pipe as well: closing that would end the job.
    shell.run(
        "(while :; do echo tick; echo x >> ticks; sleep 0.05; done) & echo $! > pid",
        output=False,
    )
    pid = int((tmp_path / "pid").read_text())

    done = threading.Event()

    def interrupt_once_started() -> None:
        sleeping = f"sleep\0{command.rsplit(maxsplit=1)[-1]}\0".encode()
        while not done.wait(0.05):
            for child in _descendant_pids(shell.process.pid):
                with contextlib.suppress(OSError):
                    if Path(f"/proc/{child}/cmdline").read_bytes() == sleeping:
                        _thread.interrupt_main()
                        return

    watcher = threading.Thread(target=interrupt_once_started, daemon=True)
    watcher.start()
    started = time.monotonic()
    messages = []
    try:
        with pytest.raises(KeyboardInterrupt):
            for message in execute_shell_impl(command, logdir=None, timeout=60):
                messages.append(message)  # noqa: PERF402
    finally:
        done.set()
        watcher.join()
    assert time.monotonic() - started < 10

    try:
        assert get_shell() is shell
        assert shell.run("printf ok", output=False)[0] == 0
        if ";" in command:
            assert "jobs are still running" in messages[-1].content
        before = ticks.stat().st_size
        time.sleep(0.5)
        assert ticks.stat().st_size > before
    finally:
        shell.close()
    time.sleep(0.2)
    with pytest.raises(ProcessLookupError):  # and it ends with the session
        os.kill(pid, 0)


def test_interrupt_waits_for_the_worker_that_replaces_the_shell(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Two threads replacing the shell at once left the call hanging.

    Before Python 3.13 an interrupt inside ``Thread.join()`` marks the running
    worker as finished, so ``is_alive()`` cannot tell whether it is done.
    """
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "30")
    shell = ShellSession(cwd=str(tmp_path))
    set_shell(shell)
    real_restart = shell._restart_after_death
    restarts = []

    def slow_restart(status: int | None, when: str) -> None:
        restarts.append(when)
        time.sleep(0.5)
        real_restart(status, when)

    monkeypatch.setattr(shell, "_restart_after_death", slow_restart)

    def interrupt_once_started() -> None:
        while not (tmp_path / "started").exists():
            time.sleep(0.02)
        time.sleep(0.1)
        _thread.interrupt_main()

    threading.Thread(target=interrupt_once_started, daemon=True).start()
    with pytest.raises(KeyboardInterrupt):
        list(execute_shell_impl("touch started; sleep 30", logdir=None, timeout=60))

    assert restarts == ["during this command"]
    assert get_shell().run("printf ok", output=False)[:2] == (0, "ok")


@pytest.mark.parametrize("foreground_timeout", ["0", "30"])
def test_command_runs_after_an_interrupted_restart(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, foreground_timeout: str
) -> None:
    """A second Ctrl+C during the restart must not swallow the next command."""
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", foreground_timeout)
    shell = ShellSession(cwd=str(tmp_path))
    set_shell(shell)
    shell.interrupt_list()  # ...and nothing replaced the shell
    list(execute_shell_impl("touch ran", logdir=None, timeout=60))
    assert (tmp_path / "ran").exists()


def test_interrupting_a_tty_statement_keeps_the_idle_shell(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Ctrl+C on a TTY-path statement kills its own ``bash -c``, not the idle shell.

    gptme/gptme#7052: the persistent Bash and its background jobs survive, and
    the statements after the interrupted one still never run.
    """
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "0")
    shell = ShellSession(cwd=str(tmp_path))
    set_shell(shell)
    # Stand-in for `sudo ...` on an interactive terminal.
    monkeypatch.setattr(shell, "_can_use_tty", lambda: True)
    monkeypatch.setattr(shell, "_command_needs_tty", lambda c: c.startswith("TTY="))
    _, job_pid, _ = shell.run("sleep 300 & echo $!; kept=yes", output=False)
    bash_pid = shell.process.pid

    def interrupt_once_started() -> None:
        while not (tmp_path / "started").exists():
            time.sleep(0.02)
        _thread.interrupt_main()

    threading.Thread(target=interrupt_once_started, daemon=True).start()
    messages = []
    try:
        with pytest.raises(KeyboardInterrupt):
            for message in execute_shell_impl(
                "TTY=1 sh -c 'touch started; sleep 30'\ntouch finished",
                logdir=None,
                timeout=60,
            ):
                messages.append(message)  # noqa: PERF402

        assert "Command interrupted" in messages[-1].content
        assert "the shell exited" not in messages[-1].content
        assert not (tmp_path / "finished").exists()
        assert get_shell() is shell
        assert shell.process.pid == bash_pid
        assert shell.process.poll() is None
        os.kill(int(job_pid), 0)  # the background job is still running
        assert shell.run("printf %s $kept", output=False)[:2] == (0, "yes")
        assert shell.consume_restart_notice() is None
    finally:
        try:
            os.kill(int(job_pid), 9)
        except ProcessLookupError:
            pass


def test_interrupt_between_statements_keeps_the_idle_shell(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Ctrl+C after one statement returned and before the next starts.

    Bash is idle then: it and its background jobs must survive (gptme/gptme#7052).
    """
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "0")
    shell = ShellSession(cwd=str(tmp_path))
    set_shell(shell)
    _, job_pid, _ = shell.run("sleep 300 & echo $!; kept=yes", output=False)
    bash_pid = shell.process.pid
    needs_tty = shell._command_needs_tty

    def interrupt_at_second(command: str) -> bool:
        if command.startswith("touch finished"):
            raise KeyboardInterrupt
        return needs_tty(command)

    monkeypatch.setattr(shell, "_command_needs_tty", interrupt_at_second)
    try:
        with pytest.raises(KeyboardInterrupt):
            list(execute_shell_impl("true\ntouch finished", logdir=None, timeout=60))
        assert not (tmp_path / "finished").exists()
        assert shell.process.pid == bash_pid
        assert shell.process.poll() is None
        os.kill(int(job_pid), 0)  # the background job is still running
        monkeypatch.setattr(shell, "_command_needs_tty", needs_tty)
        assert shell.run("printf %s $kept", output=False)[:2] == (0, "yes")
        assert shell.consume_restart_notice() is None
    finally:
        try:
            os.kill(int(job_pid), 9)
        except ProcessLookupError:
            pass


@pytest.mark.parametrize("cut", ["before-start", "after-start"])
def test_second_interrupt_during_restart_keeps_the_note(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cut: str
) -> None:
    """A Ctrl+C inside restart() must not lose the note about the lost state.

    gptme/gptme#7052: the flag was cleared before restart(), so the next call
    neither replaced the shell again nor told the model why its state was gone.
    """
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "0")
    shell = ShellSession(cwd=str(tmp_path))
    set_shell(shell)
    real_init = shell._init
    calls = 0

    def init_cut_short() -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            if cut == "after-start":
                real_init()
            raise KeyboardInterrupt  # the second Ctrl+C
        real_init()

    monkeypatch.setattr(shell, "_init", init_cut_short)
    shell.interrupt_list()
    with pytest.raises(KeyboardInterrupt):
        shell.restart_after_interrupt()

    started = time.monotonic()
    messages = list(execute_shell_impl("printf ok", logdir=None, timeout=60))

    assert time.monotonic() - started < 2.0  # no wait on a live replacement
    assert calls == 2
    assert "ok" in messages[-1].content
    assert "when the command was interrupted" in messages[-1].content
    assert shell.consume_restart_notice() is None
    assert shell.run("printf ok", output=False)[:2] == (0, "ok")


def test_interrupt_just_before_the_next_command_starts_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A stop that lands while the next command looks at the shell still counts."""
    shell = ShellSession(cwd=str(tmp_path))
    set_shell(shell)
    process = shell.process
    real_poll = process.poll
    caller = threading.current_thread()
    ran = tmp_path / "ran"

    def poll_after_interrupt() -> int | None:
        # Not for the memory guard, which polls from its own thread.
        if threading.current_thread() is caller and not shell._list_interrupted:
            shell.interrupt_list()
            process.wait(timeout=5)
        return real_poll()

    monkeypatch.setattr(process, "poll", poll_after_interrupt)
    shell.run(f"touch {ran}", output=False)

    assert not ran.exists()
    shell.restart_after_interrupt()
    assert shell.run("printf ok", output=False)[:2] == (0, "ok")


def test_stop_while_parsing_spares_the_jobs_the_previous_call_started(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Call 1 starts `sleep ... &`, call 2 is stopped before its first statement.

    The keep set must be taken when call 2 begins, not left over from call 1's
    start, which does not list the job call 1 itself started.
    """
    shell = ShellSession(cwd=str(tmp_path))
    set_shell(shell)
    code, out, _ = shell.run("sleep 120 & echo $!", output=False)
    assert code == 0
    job = int(out.strip())

    parsing = threading.Event()
    release = threading.Event()
    real_split = shell_module.split_commands

    def slow_split(code: str) -> list[str]:
        parsing.set()
        assert release.wait(10)
        return real_split(code)

    monkeypatch.setattr(shell_module, "split_commands", slow_split)
    ran = tmp_path / "ran"
    worker = threading.Thread(
        target=shell.run, args=(f"touch {ran}; true",), kwargs={"output": False}
    )
    worker.start()
    try:
        assert parsing.wait(5)
        shell.interrupt_list()
        release.set()
        worker.join(10)
        assert not worker.is_alive()
        shell.restart_after_interrupt()

        assert not ran.exists()
        os.kill(job, 0)  # the earlier call's job is still there
    finally:
        release.set()
        with contextlib.suppress(OSError):
            os.kill(job, 9)


def test_next_command_waits_for_a_restart_still_in_progress(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """After a second Ctrl+C the old worker may still be replacing the shell.

    The next command must not start a second restart of the same session.
    """
    shell = ShellSession(cwd=str(tmp_path))
    set_shell(shell)
    real_init = shell._init
    restarting = threading.Event()
    calls = 0

    def slow_init() -> None:
        nonlocal calls
        calls += 1
        restarting.set()
        time.sleep(0.5)
        real_init()

    monkeypatch.setattr(shell, "_init", slow_init)
    worker = threading.Thread(
        target=shell.run, args=("sleep 30; true",), kwargs={"output": False}
    )
    worker.start()
    time.sleep(0.3)
    shell.interrupt_list()
    assert restarting.wait(5)

    messages = list(execute_shell_impl("printf ok", logdir=None, timeout=60))
    worker.join(5)

    assert calls == 1
    assert not worker.is_alive()
    assert "ok" in messages[-1].content


def test_fast_command_is_not_promoted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "1")
    shell = ShellSession(cwd=str(tmp_path))
    set_shell(shell)

    messages = list(execute_shell_impl("printf fast", logdir=None, timeout=2))

    assert "Ran command" in messages[-1].content
    assert "fast" in messages[-1].content
    assert list_background_jobs() == []
    assert get_shell() is shell


def test_hard_timeout_still_finishes_promoted_job(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "0.03")
    shell = ShellSession(cwd=str(tmp_path))
    set_shell(shell)

    messages = list(execute_shell_impl("sleep 1", logdir=None, timeout=0.12))
    assert "Promoted to background shell job" in messages[-1].content

    job = list_background_jobs()[0]
    job.process.wait(timeout=2)
    assert job.process.returncode == -124
    completions = _wait_for_completion()
    assert len(completions) == 1
    assert "exit code -124" in completions[0].content


@pytest.mark.slow
def test_promoted_command_preserves_exported_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Replacement shells must restore exports from the last completed command."""
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "0.05")
    shell = ShellSession(cwd=str(tmp_path))
    set_shell(shell)
    assert shell.run("export GPTME_PROMOTION_TEST=restored")[0] == 0

    messages = list(execute_shell_impl("sleep 1", logdir=None, timeout=2))

    assert "Promoted to background shell job" in messages[-1].content
    replacement = get_shell()
    assert replacement is not shell
    returncode, stdout, _ = replacement.run('printf %s "$GPTME_PROMOTION_TEST"')
    assert returncode == 0
    assert stdout.strip() == "restored"


@pytest.mark.slow
def test_promoted_command_preserves_inflight_exports(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Exports in the promoted command itself must seed the replacement shell."""
    # Same timing as live-cwd: 0.05s can fire before bash reaches `export`.
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "0.25")
    shell = ShellSession(cwd=str(tmp_path))
    set_shell(shell)

    messages = list(
        execute_shell_impl(
            "export GPTME_PROMOTION_TEST=inflight; sleep 1",
            logdir=None,
            timeout=2,
        )
    )

    assert "Promoted to background shell job" in messages[-1].content
    replacement = get_shell()
    assert replacement is not shell
    returncode, stdout, _ = replacement.run('printf %s "$GPTME_PROMOTION_TEST"')
    assert returncode == 0
    assert stdout.strip() == "inflight"


@pytest.mark.slow
def test_detached_promoted_shell_does_not_chdir_process(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A promoted CLI command's later `cd` must not jump the process cwd."""
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "0.05")
    dest = tmp_path / "after"
    dest.mkdir()
    original_cwd = os.getcwd()
    shell = ShellSession(cwd=str(tmp_path))
    set_shell(shell)
    try:
        messages = list(
            execute_shell_impl(f"sleep 0.2; cd {dest}", logdir=None, timeout=2)
        )
        assert "Promoted to background shell job" in messages[-1].content
        assert get_workspace_cwd() is None
        replacement = get_shell()
        assert replacement is not shell
        assert replacement._skip_os_chdir is False
        after_replace = os.getcwd()
        job = list_background_jobs()[0]
        job.process.wait(timeout=4)
        time.sleep(0.1)
        # Replacement may chdir (CLI contract); the detached command must not.
        assert os.getcwd() == after_replace
        assert Path(os.getcwd()).resolve() != dest.resolve()
        assert shell._skip_os_chdir is True
    finally:
        os.chdir(original_cwd)


def test_foreground_promotion_disabled_on_windows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("gptme.tools.shell._is_windows", True)
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "0.05")
    shell = ShellSession(cwd=str(tmp_path))
    set_shell(shell)

    messages = list(execute_shell_impl("sleep 0.2", logdir=None, timeout=2))

    assert "Promoted to background shell job" not in messages[-1].content
    assert list_background_jobs() == []


def test_promoted_job_process_finish_is_first_writer_wins() -> None:
    process = PromotedJobProcess()
    process.finish(0)
    process.finish(-15)
    assert process.returncode == 0
    assert process.poll() == 0


def test_worker_path_preserves_process_cwd_when_workspace_set(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Promotion runs shell.run() on a worker; ContextVars are not copied.

    Server sessions set workspace cwd so ``_set_cwd`` must not ``os.chdir``.
    Force the worker path (foreground timeout < hard timeout) to match CI,
    where GPTME_SHELL_TIMEOUT defaults to 1200s.
    """
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "5")
    monkeypatch.setenv("GPTME_SHELL_TIMEOUT", "30")
    dest = tmp_path / "ws"
    dest.mkdir()
    original_cwd = os.getcwd()
    set_workspace_cwd(original_cwd)
    shell = ShellSession(cwd=original_cwd)
    set_shell(shell)
    try:
        messages = list(execute_shell_impl(f"cd {dest}", logdir=None, timeout=30))
        assert os.getcwd() == original_cwd
        assert shell.get_cwd() == dest
        assert "Ran" in messages[-1].content
    finally:
        os.chdir(original_cwd)


def _wait_for_completion(timeout: float = 2.0) -> list[Message]:
    """Poll the hook using the same conversation id jobs were registered with."""
    manager = Mock(chat_id=_current_conversation_id())
    deadline = time.monotonic() + timeout
    completions: list[Message] = []
    while not completions and time.monotonic() < deadline:
        completions = list(background_job_completion_hook(manager))
        time.sleep(0.01)
    return completions


def _confirmed_shell(command: str) -> list[Message]:
    """Run a whole shell tool call (dispatch + confirmation), auto-confirmed."""
    from unittest.mock import patch

    from gptme.hooks.confirm import ConfirmationResult
    from gptme.tools.shell import execute_shell

    with patch(
        "gptme.hooks.get_confirmation", return_value=ConfirmationResult.confirm()
    ):
        return list(execute_shell(command, [], None))


def test_promotion_message_names_job_control_commands(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "0.05")
    monkeypatch.delenv("GPTME_SANDBOX", raising=False)
    set_shell(ShellSession(cwd=str(tmp_path)))

    # The job calls are named only when `jobs` is callable; pin that rather
    # than rely on the global tool registry (#6421).
    with patch("gptme.tools.has_tool", return_value=True):
        content = _confirmed_shell("sleep 1")[-1].content

    assert "Promoted to background shell job #1" in content
    for call in (
        "`job_output(1)`",
        '`job_wait(1, timeout="10m")`',
        "`job_stop(1)`",
        "`jobs_list()`",
    ):
        assert call in content
    assert "not a PID" in content


@pytest.mark.slow
@pytest.mark.parametrize("background", [False, True])
def test_advertised_stop_terminates_only_the_managed_job(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, background: bool
) -> None:
    from gptme.tools.shell import execute_shell

    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "0.05")
    set_shell(ShellSession(cwd=str(tmp_path)))
    if background:
        # Use the real public entry point, including its confirmation hook.
        from unittest.mock import patch

        from gptme.hooks.confirm import ConfirmationResult

        with patch(
            "gptme.hooks.get_confirmation", return_value=ConfirmationResult.confirm()
        ):
            content = list(execute_shell("sleep 60", [], {"background": "true"}))[
                -1
            ].content
    else:
        content = _confirmed_shell("sleep 60")[-1].content

    assert "`job_stop(1)`" in content
    job = list_background_jobs()[0]
    from gptme.tools.jobs import job_stop

    result = job_stop(1).content
    assert "Terminated job #1" in result
    job.process.wait(timeout=5)
    assert not job.is_running()
    assert "still-alive" in _confirmed_shell("printf still-alive")[-1].content


@pytest.mark.slow
def test_job_output_of_promoted_job(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "0.05")
    set_shell(ShellSession(cwd=str(tmp_path)))
    _confirmed_shell("printf progress; sleep 1")

    from gptme.tools.jobs import job_output

    content = job_output(1).content

    assert "**Job #1** - Running" in content
    assert "progress" in content


@pytest.mark.slow
def test_explicit_timeout_prefix_defers_promotion(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`timeout N cmd` is waited on in the foreground up to its own limit."""
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "0.05")
    shell = ShellSession(cwd=str(tmp_path))
    set_shell(shell)

    messages = list(execute_shell_impl("timeout 5 sleep 0.5", logdir=None, timeout=30))

    assert "Ran command" in messages[-1].content
    assert list_background_jobs() == []
    assert get_shell() is shell


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("timeout 400 python run.py", 400.0),
        ("timeout 5m make test", 300.0),
        ("timeout 1.5h ./train", 5400.0),
        ("timeout -s KILL 30 sleep 60", 30.0),
        ("timeout --signal=INT -k 10 30s sleep 60", 40.0),
        ("timeout --kill-after=1m --preserve-status 2m cmd", 180.0),
        ("/usr/bin/timeout 7 cmd arg", 7.0),
        ("timeout 0 sleep 60", None),
        ("timeout 30", None),
        ("sleep 400", None),
        ("echo timeout 400 cmd", None),
        ("timeout 'unbalanced", None),
        ("timeout 10m make test 2>&1", 600.0),
        ("timeout 5 cmd > log", 5.0),
        ("timeout 5 cmd \\\n  --flag", 5.0),
        # Anything outside the timeout's scope keeps normal promotion.
        ("timeout 10m sleep 1; sleep 500", None),
        ("timeout 10m a && b", None),
        ("timeout 10m a | tee log", None),
        ("timeout 10m a &", None),
        ("timeout 10m a\nb", None),
        ("timeout 10m a;", None),
        ('timeout 400 echo "$(sleep 500)"', None),
        ("timeout 400 diff <(sleep 500) b", None),
        # Quoted scripts run entirely inside the timeout.
        ("timeout 400 bash -c 'sleep 500; do_work' 2>&1", 400.0),
        ("timeout 5 cmd <<EOF\nline; other\nEOF", 5.0),
    ],
)
def test_explicit_timeout_seconds(command: str, expected: float | None) -> None:
    from gptme.tools.shell import _explicit_timeout_seconds

    assert _explicit_timeout_seconds(command) == expected


@pytest.mark.slow
def test_completion_report_includes_output_tail_and_full_log(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "0.05")
    logdir = tmp_path / "log"
    monkeypatch.setattr("gptme.tools.shell_background._current_log_dir", lambda: logdir)
    set_shell(ShellSession(cwd=str(tmp_path)))

    messages = list(
        execute_shell_impl(
            "sleep 0.3; printf '%s%s' FIR ST; head -c 20000 /dev/zero | tr '\\0' x; "
            "printf 'LAST'; printf 'oops' >&2",
            logdir=None,
            timeout=5,
        )
    )
    assert "Promoted to background shell job #1" in messages[-1].content

    completions = _wait_for_completion(timeout=5)
    assert len(completions) == 1
    content = completions[0].content
    assert "finished (exit code 0)" in content
    assert "LAST" in content and "oops" in content
    assert "FIRST" not in content
    assert "truncated, showing last 8000 of 20009 chars" in content
    # The promoted job adopts the foreground capture into the same per-stream
    # spool a direct job uses; no second combined log is written.
    jobs_dir = logdir / "tool-outputs" / "shell-jobs"
    assert not list(jobs_dir.glob("job-1-*.log"))
    (stdout_log,) = jobs_dir.glob("job-1-*.stdout.live")
    (stderr_log,) = jobs_dir.glob("job-1-*.stderr.live")
    assert f"Full output:\nstdout: `{stdout_log}`\nstderr: `{stderr_log}`" in content
    full = stdout_log.read_text()
    assert full.startswith("FIRST") and full.endswith("LAST")
    assert stderr_log.read_text() == "oops"


@pytest.mark.slow
def test_explicit_timeout_beyond_hard_limit_still_promotes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A timeout the hard limit would cut short must not pin the foreground."""
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "0.05")
    set_shell(ShellSession(cwd=str(tmp_path)))

    messages = list(execute_shell_impl("timeout 60 sleep 1", logdir=None, timeout=3))

    assert "Promoted to background shell job #1" in messages[-1].content


@pytest.mark.slow
def test_log_of_trimmed_background_job_keeps_prefix_on_disk(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import sys

    from gptme.tools.shell_background import (
        format_job_output,
        start_background_job,
    )

    monkeypatch.setattr(
        "gptme.tools.shell_background._current_log_dir", lambda: tmp_path
    )
    marker = "BEGIN-MARKER"
    job = start_background_job(
        f'{sys.executable} -c "'
        f"import sys; sys.stdout.write({marker!r} + '\\n' + 'noisy output\\n' * 180000 + 'END-MARKER\\n')\""
    )
    assert job.log_path is not None and job.log_path.exists()
    job.process.wait(timeout=10)
    assert job._reader_thread is not None
    job._reader_thread.join(timeout=5)

    content = format_job_output(job, *job.get_output(), complete=True)

    assert "Full output" in content
    assert "chars were not retained" not in content
    assert job.log_path is not None and marker in job.log_path.read_text()


@pytest.mark.slow
def test_promoted_multiline_completion_preserves_output_boundaries(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Promote during the final command, after both prefix commands finish.
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "1")
    set_shell(ShellSession(cwd=str(tmp_path)))
    messages = list(
        execute_shell_impl(
            "printf 'FIRST\\n\\n'\n"
            "printf 'ERR-FIRST\\n\\n' >&2\n"
            "sleep 2; printf 'LAST'; printf 'ERR-LAST' >&2",
            logdir=None,
            timeout=5,
        )
    )
    assert "Promoted to background shell job #1" in messages[-1].content
    job = list_background_jobs()[0]
    job.process.wait(timeout=5)
    completions = _wait_for_completion()
    assert len(completions) == 1
    assert job.get_output() == ("FIRST\n\nLAST", "ERR-FIRST\n\nERR-LAST")
    assert "FIRST\n\nLAST" in completions[0].content
    assert "ERR-FIRST\n\nERR-LAST" in completions[0].content


def _promote_with_logdir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, command: str, *, soft: str = "1.5"
):
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", soft)
    logdir = tmp_path / "log"
    monkeypatch.setattr("gptme.tools.shell_background._current_log_dir", lambda: logdir)
    set_shell(ShellSession(cwd=str(tmp_path)))
    messages = list(execute_shell_impl(command, logdir=None, timeout=30))
    assert "Promoted to background shell job #1" in messages[-1].content
    return list_background_jobs()[0], messages[-1].content


@pytest.mark.slow
def test_promoted_job_adopts_capture_beyond_ram_buffer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Output from before promotion survives eviction from the 1 Mi-char tail."""
    import json

    # The command blocks on a gate file rather than a fixed sleep: rendering
    # the promotion message for ~2.3M chars can outlast any sleep on a slow
    # runner, and the job must provably still be running when it returns.
    gate = tmp_path / "release-gate"
    job, promoted = _promote_with_logdir(
        monkeypatch,
        tmp_path,
        # ~2.3M chars before promotion, then the tail and a real failure after.
        "printf 'BEGIN-MARKER\\n'; yes 'noisy output' | head -n 180000; "
        f"while [ ! -e {shlex.quote(str(gate))} ]; do sleep 0.1; done; "
        "printf 'END-MARKER\\n'; printf 'ERR-ONLY\\n' >&2; (exit 7)",
    )
    # The live resource exists at promotion, before the command finishes.
    assert job.log_path is not None and job.log_path.name.endswith(".stdout.live")
    assert str(job.log_path) in promoted
    assert job.is_running()
    gate.touch()

    completions = _wait_for_completion(timeout=15)
    assert len(completions) == 1
    assert "exit code 7" in completions[0].content
    assert "Full output" in completions[0].content
    assert "not retained" not in completions[0].content

    saved = job.log_path.read_text()
    assert saved == "BEGIN-MARKER\n" + "noisy output\n" * 180000 + "END-MARKER\n"
    assert job._stdout_buffer_start > 0  # the RAM tail did evict the prefix
    assert job.stderr_log_path is not None
    assert job.stderr_log_path.read_text() == "ERR-ONLY\n"

    assert job.receipt_path is not None
    receipt = json.loads(job.receipt_path.read_text())
    assert receipt["capture_origin"] == "foreground_promotion"
    assert receipt["capture_state"] == "complete"
    assert receipt["exit_code"] == 7
    assert receipt["stdout"]["committed_bytes"] == len(saved)
    # The foreground reader decoded upstream: raw pipe bytes are unknown, not 0.
    assert receipt["stdout"]["raw_observed_bytes"] is None
    assert receipt["stdout"]["raw_accepted_bytes"] is None
    # One capture, one representation: no second combined log.
    assert not list(job.log_path.parent.glob("*.log"))


@pytest.mark.slow
def test_promoted_multi_command_capture_is_exactly_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Commands finished before promotion and the one promoted are each kept once."""
    job, _ = _promote_with_logdir(
        monkeypatch,
        tmp_path,
        "printf 'ONE\\n'; printf 'E-ONE\\n' >&2\n"
        "printf 'TWO\\n'\n"
        "sleep 3; printf 'THREE\\n'; printf 'E-THREE' >&2",
    )
    assert len(_wait_for_completion(timeout=10)) == 1
    assert job.log_path is not None and job.stderr_log_path is not None
    assert job.log_path.read_text() == "ONE\nTWO\nTHREE\n"
    assert job.stderr_log_path.read_text() == "E-ONE\nE-THREE"
    assert job.get_output() == ("ONE\nTWO\nTHREE\n", "E-ONE\nE-THREE")


@pytest.mark.slow
def test_promoted_job_new_output_uses_byte_cursors_and_final_is_immutable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    job, _ = _promote_with_logdir(
        monkeypatch,
        tmp_path,
        "printf 'early\\n'; sleep 3; printf 'late\\n'",
    )
    seen = ""
    deadline = time.monotonic() + 5
    while "early" not in seen and time.monotonic() < deadline:
        seen += job.get_output(incremental=True)[0]
        time.sleep(0.05)
    assert seen == "early\n"
    assert len(_wait_for_completion(timeout=10)) == 1
    # Racing reads after the finish neither repeat nor lose committed output.
    assert job.get_output(incremental=True)[0] == "late\n"
    assert job.get_output(incremental=True) == ("", "")

    assert job.log_path is not None and job.receipt_path is not None
    before = (job.log_path.read_bytes(), job.receipt_path.read_bytes())
    list(execute_output_command("1"))
    list(execute_output_command("1 --new"))
    assert (job.log_path.read_bytes(), job.receipt_path.read_bytes()) == before
    assert not list(job.log_path.parent.glob("*.log"))


@pytest.mark.slow
def test_adopted_feed_is_exactly_once_under_concurrent_polls(tmp_path: Path) -> None:
    """Producer appends, the feeder and racing polls: no duplicate or lost chunk."""
    from gptme.tools.shell_background import (
        BackgroundJob,
        adopt_foreground_capture,
        complete_adopted_job,
    )

    process = PromotedJobProcess()
    job = BackgroundJob(1, "synthetic", process, time.time(), log_dir=tmp_path)
    segments: list[tuple[list[str], list[str]]] = [([], [])]
    expected_out: list[str] = []
    expected_err: list[str] = []
    assert adopt_foreground_capture(job, segments)

    stop = threading.Event()

    def poll() -> None:
        while not stop.is_set():
            job.get_output()

    pollers = [threading.Thread(target=poll, daemon=True) for _ in range(3)]
    for poller in pollers:
        poller.start()
    for seg in range(4):
        if seg:
            segments.append(([], []))
        out, err = segments[-1]
        for i in range(300):
            # Chunks split lines and a multi-byte character boundary.
            chunk = f"s{seg}-o{i}-é" + ("\n" if i % 3 == 0 else "")
            out.append(chunk)
            expected_out.append(chunk)
            if i % 7 == 0:
                err.append(f"s{seg}-e{i}\n")
                expected_err.append(f"s{seg}-e{i}\n")
    process.finish(3)
    complete_adopted_job(job, error_text="worker failed")
    stop.set()
    for poller in pollers:
        poller.join(timeout=5)

    assert job.log_path is not None and job.stderr_log_path is not None
    assert job.log_path.read_text() == "".join(expected_out)
    assert job.stderr_log_path.read_text() == "".join(expected_err) + "worker failed"
    assert job.get_output() == (
        "".join(expected_out),
        "".join(expected_err) + "worker failed",
    )
    assert job._adopted_segments is None  # foreground chunks released


def test_adoption_without_logdir_keeps_callback_path() -> None:
    from gptme.tools.shell_background import BackgroundJob, adopt_foreground_capture

    job = BackgroundJob(
        1, "synthetic", PromotedJobProcess(), 0, _output_callback=lambda: ("a", "b")
    )
    assert not adopt_foreground_capture(job, [([], [])])
    assert job.get_output() == ("a", "b") and job._adopt_thread is None


@pytest.mark.slow
@pytest.mark.parametrize("fails", [False, True])
def test_run_releases_capture_on_return_or_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fails: bool
) -> None:
    shell = ShellSession(cwd=str(tmp_path))
    try:
        if fails:

            def fail_split(_code: str) -> list[str]:
                raise ValueError("parse failed")

            monkeypatch.setattr("gptme.tools.shell.split_commands", fail_split)
            with pytest.raises(ValueError, match="parse failed"):
                shell.run("ignored", output=False)
        else:
            assert (
                shell.run("printf first\nprintf last", output=False)[1] == "firstlast"
            )
        assert shell.capture_segments() is None
    finally:
        monkeypatch.undo()
        shell.close()


@pytest.mark.slow
def test_promotion_during_parsing_keeps_current_capture(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from gptme.tools import shell as shell_module

    shell = ShellSession(cwd=str(tmp_path))
    set_shell(shell)
    shell.run("printf OLD", output=False)
    real_split = shell_module.split_commands
    entered, release = threading.Event(), threading.Event()
    command = "printf NEW"

    def delayed_split(code: str) -> list[str]:
        if (
            code == command
            and threading.current_thread() is not threading.main_thread()
        ):
            entered.set()
            assert release.wait(5)
        return real_split(code)

    monkeypatch.setattr(shell_module, "split_commands", delayed_split)
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "0.05")
    monkeypatch.setattr(
        "gptme.tools.shell_background._current_log_dir", lambda: tmp_path
    )
    try:
        messages = list(execute_shell_impl(command, logdir=None, timeout=10))
        assert entered.is_set()
        assert "Promoted" in messages[-1].content
    finally:
        release.set()
    assert len(_wait_for_completion(10)) == 1
    job = list_background_jobs()[0]
    assert job.log_path is not None
    assert job.log_path.read_text() == "NEW"
    assert shell.capture_segments() is None


@pytest.mark.slow
def test_promotion_after_shell_recovery_keeps_outer_capture(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    gate = tmp_path / "release"
    job, _ = _promote_with_logdir(
        monkeypatch,
        tmp_path,
        "printf 'FIRST\\n'; exit 0\n"
        f"while [ ! -e {shlex.quote(str(gate))} ]; do sleep 0.05; done; printf 'LAST\\n'",
        soft="0.5",
    )
    gate.touch()
    assert len(_wait_for_completion(10)) == 1
    assert job.log_path is not None
    assert job.log_path.read_text() == "FIRST\nLAST\n"


@pytest.mark.slow
def test_kill_promoted_job_during_recovery_prevents_later_commands(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    shell = ShellSession(cwd=str(tmp_path))
    set_shell(shell)
    entered, release = threading.Event(), threading.Event()
    original_init = shell._init
    gate, marker = tmp_path / "exit-gate", tmp_path / "must-not-run"

    def paused_init() -> None:
        entered.set()
        assert release.wait(5)
        original_init()

    monkeypatch.setattr(shell, "_init", paused_init)
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "0.05")
    monkeypatch.setattr(
        "gptme.tools.shell_background._current_log_dir", lambda: tmp_path / "log"
    )
    messages = list(
        execute_shell_impl(
            f"while [ ! -e {shlex.quote(str(gate))} ]; do sleep 0.05; done; exit 0\n"
            f"printf revived > {shlex.quote(str(marker))}",
            logdir=None,
            timeout=10,
        )
    )
    assert "Promoted" in messages[-1].content
    job = list_background_jobs()[0]
    try:
        gate.touch()
        assert entered.wait(5)
        job.kill()
    finally:
        release.set()
    assert len(_wait_for_completion(10)) == 1
    assert shell._closed
    assert shell.process.poll() is not None
    assert not marker.exists()
    assert job.process.returncode == -15
    assert job.is_output_complete()


@pytest.mark.slow
@pytest.mark.parametrize("budget_spill", [False, True])
def test_promoted_worker_error_survives_capture_finalization(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, budget_spill: bool
) -> None:
    import json

    shell = ShellSession(cwd=str(tmp_path))
    set_shell(shell)
    gate = tmp_path / "release"
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "0.2")

    def fail_recovery() -> None:
        # A RuntimeError here is foreseen: it is noted, and the output is kept.
        raise ValueError("synthetic shell recovery failure")

    monkeypatch.setattr(shell, "_init", fail_recovery)
    prefix = "yes 'output line' | head -n 12000; " if budget_spill else ""
    messages = list(
        execute_shell_impl(
            prefix + f"while [ ! -e {shlex.quote(str(gate))} ]; do sleep 0.02; done; "
            "printf 'BEFORE-ERROR\\n'; exit 0",
            logdir=tmp_path,
            timeout=10,
        )
    )
    try:
        assert "Promoted" in messages[-1].content
        job = list_background_jobs()[0]
    finally:
        gate.touch()
    completions = _wait_for_completion(10)
    assert len(completions) == 1
    assert "exit code -1" in completions[0].content
    assert "synthetic shell recovery failure" in completions[0].content
    assert job.stderr_log_path is not None
    assert job.stderr_log_path.read_text() == "synthetic shell recovery failure"
    assert job.log_path is not None
    assert job.log_path.read_text().count("BEFORE-ERROR") == 1
    assert job.receipt_path is not None
    receipt = json.loads(job.receipt_path.read_text())
    assert receipt["exit_code"] == -1
    assert receipt["capture_state"] == "partial"
    assert "foreground_error" in receipt["partial_reasons"]
    before = (job.stderr_log_path.read_bytes(), job.receipt_path.read_bytes())
    assert not list(background_job_completion_hook([], False))
    list(execute_output_command(str(job.id)))
    assert (job.stderr_log_path.read_bytes(), job.receipt_path.read_bytes()) == before


@pytest.mark.slow
def test_promoted_byte_cap_receipt_is_partial(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import json

    monkeypatch.setenv("GPTME_SHELL_MAX_OUTPUT_BYTES", "4096")
    gate = tmp_path / "release"
    job, _ = _promote_with_logdir(
        monkeypatch,
        tmp_path,
        f"while [ ! -e {shlex.quote(str(gate))} ]; do sleep 0.05; done; yes capped",
        soft="0.05",
    )
    gate.touch()
    assert len(_wait_for_completion(10)) == 1
    assert job.receipt_path is not None
    receipt = json.loads(job.receipt_path.read_text())
    assert receipt["exit_code"] == -125
    assert receipt["capture_state"] == "partial"
    assert "foreground_byte_cap" in receipt["partial_reasons"]


@pytest.mark.slow
def test_adopted_reads_do_not_wait_for_feeder_and_completion_is_final(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from gptme.tools.shell_background import (
        BackgroundJob,
        adopt_foreground_capture,
        complete_adopted_job,
    )

    entered, release, read_done = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )
    original_feed = BackgroundJob._feed_adopted_chunk

    def blocked_feed(self: BackgroundJob, is_stdout: bool, text: str) -> None:
        entered.set()
        assert release.wait(5)
        original_feed(self, is_stdout, text)

    monkeypatch.setattr(BackgroundJob, "_feed_adopted_chunk", blocked_feed)
    process = PromotedJobProcess()
    job = BackgroundJob(1, "synthetic", process, time.time(), log_dir=tmp_path)
    assert adopt_foreground_capture(job, [(["last"], [])])
    assert entered.wait(2)

    def read() -> None:
        job.get_output()
        read_done.set()

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    try:
        assert read_done.wait(0.5), "output polling waited for the blocked feeder"
        process.finish(0)
        assert not job.is_output_complete(), "process exit is not capture completion"
    finally:
        release.set()
        reader.join(5)
        complete_adopted_job(job)
    assert job.is_output_complete()
    assert job.receipt_path is not None
    assert job.log_path is not None and job.log_path.read_text() == "last"


@pytest.mark.slow
@pytest.mark.parametrize("soft_timeout", ["0", "10"])
def test_large_foreground_output_spools_before_completion(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, soft_timeout: str
) -> None:
    """A below-timeout command exposes sanitized files before it exits."""
    import json
    import sys

    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", soft_timeout)
    release = tmp_path / "release"
    script = (
        "import pathlib,time,sys; "
        "print('BEGIN-MARKER'); print('line of output\\n'*10000, end=''); "
        "print('API_SECRET=Zq8x7WmK2pL9vR4tY6uN3bH5jC1'); sys.stdout.flush(); "
        f"p=pathlib.Path({str(release)!r}); "
        "exec('while not p.exists(): time.sleep(0.02)'); "
        "print('END-MARKER'); print('ERROR-END', file=sys.stderr); sys.exit(7)"
    )
    messages: list[Message] = []
    errors: list[BaseException] = []

    def execute() -> None:
        shell = ShellSession(cwd=str(tmp_path))
        set_shell(shell)
        try:
            messages.extend(
                execute_shell_impl(
                    f"{shlex.quote(sys.executable)} -c {shlex.quote(script)}",
                    logdir=tmp_path,
                    timeout=15,
                )
            )
        except BaseException as exc:
            errors.append(exc)
        finally:
            shell.close()

    worker = threading.Thread(target=execute)
    worker.start()
    try:
        deadline = time.monotonic() + 5
        live: list[Path] = []
        while time.monotonic() < deadline:
            live = list(tmp_path.glob("tool-outputs/shell-jobs/*.stdout.live"))
            if live and "BEGIN-MARKER" in live[0].read_text():
                break
            time.sleep(0.02)
        assert worker.is_alive()
        assert live, "large foreground output must spill while the command is running"
        assert "BEGIN-MARKER" in live[0].read_text()
        assert "Zq8x7WmK2pL9vR4tY6uN3bH5jC1" not in live[0].read_text()
        # Wait for the secret's sanitized line, not just the earlier prefix.
        while time.monotonic() < deadline and "API_SECRET=" not in live[0].read_text():
            time.sleep(0.02)
        assert "API_SECRET=[REDACTED]" in live[0].read_text()
        assert "Zq8x7WmK2pL9vR4tY6uN3bH5jC1" not in live[0].read_text()
    finally:
        release.touch()
        worker.join(15)
    assert not worker.is_alive()
    assert not errors
    content = messages[-1].content
    assert "Return code: 7" in content
    assert "ERROR-END" in content
    assert "Zq8x7WmK2pL9vR4tY6uN3bH5jC1" not in content
    assert str(live[0]) in content
    assert live[0].read_text().count("BEGIN-MARKER") == 1
    assert live[0].read_text().count("END-MARKER") == 1
    assert not list(tmp_path.glob("tool-outputs/shell/*.txt"))
    receipts = list(tmp_path.glob("tool-outputs/shell-jobs/*.json"))
    assert len(receipts) == 1
    assert json.loads(receipts[0].read_text())["exit_code"] == 7
    assert not list_background_jobs()
    assert not list(background_job_completion_hook([], False))


@pytest.mark.slow
def test_budget_spool_survives_promotion_without_second_capture(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import json

    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "1")
    gate = tmp_path / "release"
    set_shell(ShellSession(cwd=str(tmp_path)))
    messages = list(
        execute_shell_impl(
            "printf 'BEGIN\\n'; yes 'noisy line' | head -n 12000; "
            f"while [ ! -e {shlex.quote(str(gate))} ]; do sleep 0.02; done; "
            "printf 'END\\n'; printf 'ERR-END\\n' >&2; (exit 3)",
            logdir=tmp_path,
            timeout=15,
        )
    )
    try:
        assert "Promoted to background shell job #1" in messages[-1].content
        job = list_background_jobs()[0]
        assert job.log_path is not None
        path = job.log_path
        assert path.name.startswith("foreground-")
        assert path.read_text().count("BEGIN") == 1
        assert len(list(path.parent.glob("*.stdout.live"))) == 1
    finally:
        gate.touch()
    assert len(_wait_for_completion(timeout=10)) == 1
    assert job.log_path == path
    assert path.read_text().count("BEGIN") == 1
    assert path.read_text().count("END") == 1
    assert job.stderr_log_path is not None
    assert job.stderr_log_path.read_text() == "ERR-END\n"
    assert job.receipt_path is not None
    receipt = json.loads(job.receipt_path.read_text())
    assert receipt["capture_origin"] == "foreground_budget"
    assert receipt["exit_code"] == 3
    assert len(list(path.parent.glob("*.json"))) == 1
    assert not list(background_job_completion_hook([], False))


@pytest.mark.slow
def test_small_foreground_output_has_no_spool_or_job(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "5")
    from gptme.tools import shell_syntax

    set_shell(ShellSession(cwd=str(tmp_path)))
    # Patch the defining module: split_commands calls _bash_syntax_error there,
    # so a patch on the gptme.tools.shell re-export would not intercept it.
    check = Mock(wraps=shell_syntax._bash_syntax_error)
    monkeypatch.setattr(shell_syntax, "_bash_syntax_error", check)
    messages = list(execute_shell_impl("printf 'small'", logdir=tmp_path, timeout=10))
    assert "small" in messages[-1].content
    check.assert_called_once()
    assert not list(tmp_path.rglob("*.live"))
    assert not list(tmp_path.rglob("*.json"))
    assert not list_background_jobs()


@pytest.mark.slow
@pytest.mark.parametrize("failure", ["quota", "write"])
def test_foreground_spool_failure_is_partial_without_second_store(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure: str
) -> None:
    import json

    from gptme.tools.shell_background import BackgroundJob

    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "0")
    if failure == "quota":
        monkeypatch.setattr("gptme.tools.shell_background._SPOOL_STREAM_QUOTA", 1024)
    else:

        def fail_write(
            self: BackgroundJob, stream, is_stdout: bool, data: bytes
        ) -> int:
            raise OSError("synthetic write failure")

        monkeypatch.setattr(BackgroundJob, "_write_spool_payload", fail_write)
    set_shell(ShellSession(cwd=str(tmp_path)))
    messages = list(
        execute_shell_impl(
            "yes 'output line' | head -n 12000; printf 'ERR-END' >&2; (exit 2)",
            logdir=tmp_path,
            timeout=10,
        )
    )
    content = messages[-1].content
    assert "Partial output" in content
    assert "Full output" not in content
    assert "full output saved to" not in content
    assert "Return code: 2" in content
    assert "ERR-END" in content
    assert not list(tmp_path.glob("tool-outputs/shell/*.txt"))
    receipts = list(tmp_path.glob("tool-outputs/shell-jobs/*.json"))
    assert len(receipts) == 1
    receipt = json.loads(receipts[0].read_text())
    assert receipt["capture_state"] == "partial"
    assert ("quota" if failure == "quota" else "write_error") in receipt[
        "partial_reasons"
    ]


@pytest.mark.slow
def test_stderr_only_foreground_capture_and_sequential_calls(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import json

    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "0")
    set_shell(ShellSession(cwd=str(tmp_path)))
    for _ in range(2):
        messages = list(
            execute_shell_impl(
                "printf 'BEGIN\\n' >&2; yes 'error line' | head -n 12000 >&2; "
                "printf 'END' >&2; (exit 2)",
                logdir=tmp_path,
                timeout=10,
            )
        )
        assert "Return code: 2" in messages[-1].content
        assert "END" in messages[-1].content
    streams = list(tmp_path.glob("tool-outputs/shell-jobs/*.stderr.live"))
    assert len(streams) == 2
    for stream in streams:
        assert stream.read_text() == "BEGIN\n" + "error line\n" * 12000 + "END"
    receipts = list(tmp_path.glob("tool-outputs/shell-jobs/*.json"))
    assert len(receipts) == 2
    identities = {json.loads(p.read_text())["capture_id"] for p in receipts}
    assert len(identities) == 2


@pytest.mark.slow
def test_foreground_budget_capture_timeout_preserves_partial_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import json

    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "0")
    set_shell(ShellSession(cwd=str(tmp_path)))
    messages = list(
        execute_shell_impl(
            "printf 'BEGIN\\n'; yes 'output line' | head -n 12000; sleep 10",
            logdir=tmp_path,
            timeout=1,
        )
    )
    content = messages[-1].content
    assert "Command timed out" in content
    streams = list(tmp_path.glob("tool-outputs/shell-jobs/*.stdout.live"))
    assert len(streams) == 1
    assert streams[0].read_text().startswith("BEGIN\n")
    receipts = list(tmp_path.glob("tool-outputs/shell-jobs/*.json"))
    assert len(receipts) == 1
    receipt = json.loads(receipts[0].read_text())
    assert receipt["exit_code"] == -124
    assert receipt["capture_state"] == "partial"
    assert "foreground_timeout" in receipt["partial_reasons"]
    assert not list_background_jobs()


@pytest.mark.slow
def test_foreground_conversation_quota_refusal_does_not_bypass_store(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "0")
    monkeypatch.setattr("gptme.tools.shell_background._SPOOL_CONVERSATION_QUOTA", 0)
    set_shell(ShellSession(cwd=str(tmp_path)))
    messages = list(
        execute_shell_impl(
            "yes 'output line' | head -n 12000",
            logdir=tmp_path,
            timeout=10,
        )
    )
    assert "capture unavailable" in messages[-1].content
    assert "quota exhausted" in messages[-1].content
    assert not list(tmp_path.glob("tool-outputs/shell/*.txt"))
    assert not list(tmp_path.glob("tool-outputs/shell-jobs/*.live"))


@pytest.mark.slow
def test_promotion_before_run_setup_keeps_later_budget_spool(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Even promotion before run() creates its segments must not replay a spool."""
    original_run = ShellSession.run
    release = threading.Event()

    def delayed_run(self: ShellSession, code: str, *args, **kwargs):
        if "LATE-BEGIN" in code:
            assert release.wait(5)
        return original_run(self, code, *args, **kwargs)

    monkeypatch.setattr(ShellSession, "run", delayed_run)
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "0.05")
    set_shell(ShellSession(cwd=str(tmp_path)))
    messages = list(
        execute_shell_impl(
            "printf 'LATE-BEGIN\\n'; yes 'output line' | head -n 12000; printf 'LATE-END'",
            logdir=tmp_path,
            timeout=10,
        )
    )
    assert "Promoted" in messages[-1].content
    release.set()
    assert len(_wait_for_completion(timeout=10)) == 1
    job = list_background_jobs()[0]
    assert job.log_path is not None
    assert (
        job.log_path.read_text()
        == "LATE-BEGIN\n" + "output line\n" * 12000 + "LATE-END"
    )
    assert not list(job.log_path.parent.glob("*.log"))


def test_live_capture_never_claims_final_retention(tmp_path: Path) -> None:
    from gptme.tools.shell import _shorten_stdout
    from gptme.tools.shell_background import (
        BackgroundJob,
        adopt_foreground_capture,
        complete_adopted_job,
        format_job_output,
    )

    job = BackgroundJob(
        0, "synthetic", PromotedJobProcess(), time.time(), log_dir=tmp_path
    )
    assert adopt_foreground_capture(job, [(["one\ntwo\nthree\n"], [])])
    try:
        assert job.log_path is not None
        content = format_job_output(job, "", "")
        assert "Live output" in content
        assert "Full output" not in content
        shortened = _shorten_stdout(
            "one\ntwo\nthree",
            pre_lines=1,
            post_lines=1,
            retained_capture=job,
            retained_path=job.log_path,
        )
        assert "full output saved" not in shortened
        assert not list(tmp_path.glob("tool-outputs/shell/*.txt"))
    finally:
        job.process.finish(0)
        complete_adopted_job(job, notify=False)
    assert "Full output" in format_job_output(job, "", "", complete=True)


def test_adoption_keeps_first_capture_origin(tmp_path: Path) -> None:
    from gptme.tools.shell_background import (
        BackgroundJob,
        adopt_foreground_capture,
        complete_adopted_job,
    )

    job = BackgroundJob(
        0, "synthetic", PromotedJobProcess(), time.time(), log_dir=tmp_path
    )
    segments: list[tuple[list[str], list[str]]] = [(["one\n"], [])]
    assert adopt_foreground_capture(job, segments)
    try:
        assert adopt_foreground_capture(job, segments, origin="foreground_budget")
        assert job._capture_origin == "foreground_promotion"
    finally:
        job.process.finish(0)
        complete_adopted_job(job, notify=False)


@pytest.mark.parametrize(
    ("cmd", "expected"),
    [
        ("git log --oneline", "Showing first 20 of 1000 commits."),
        ("gh issue list", "Showing first 10 of 1000 items."),
        ("rg selected .", "Pruned to 1 of 1000 lines"),
    ],
)
def test_budget_capture_keeps_selected_preview(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cmd: str, expected: str
) -> None:
    from gptme.tools.pruner import PrunePlan
    from gptme.tools.shell import _format_shell_output
    from gptme.tools.shell_background import (
        BackgroundJob,
        adopt_foreground_capture,
        complete_adopted_job,
    )

    lines = [f"{i:07x} {'output ' * 15}" for i in range(1000)]
    lines[500] = "SELECTED-MIDDLE-LINE"
    stdout = "\n".join(lines) + "\n"
    assert len(stdout) > 64 * 1024
    capture = BackgroundJob(0, cmd, PromotedJobProcess(), time.time(), log_dir=tmp_path)
    assert adopt_foreground_capture(
        capture, [([stdout], [])], origin="foreground_budget"
    )
    capture.process.finish(0)
    complete_adopted_job(capture, notify=False)
    assert capture.log_path is not None
    plan = PrunePlan(
        ranges=((501, 501),),
        total_lines=1000,
        kept_lines=1,
        original_tokens=30000,
        kept_tokens=10,
        model="mock/echo",
    )
    monkeypatch.setattr(
        "gptme.tools.shell.plan_tool_output_prune", lambda *a, **kw: plan
    )
    content = _format_shell_output(
        cmd, stdout, "", 0, False, False, logdir=tmp_path, capture=capture
    )
    assert expected in content
    assert str(capture.log_path) in content
    assert not list(tmp_path.glob("tool-outputs/shell/*.txt"))
    if cmd.startswith("rg"):
        assert "SELECTED-MIDDLE-LINE" in content
        assert lines[0] not in content


def test_budget_capture_interrupt_is_partial(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An interrupt raised by the pipe reader seals an error receipt, not success."""
    import json
    import sys

    from gptme.tools.shell_background import BackgroundJob

    shell = ShellSession(cwd=str(tmp_path))
    set_shell(shell)
    capture = BackgroundJob(
        0, "interrupted", PromotedJobProcess(), time.time(), log_dir=tmp_path
    )

    def interrupt(
        code: str, output: bool, timeout: float | None
    ) -> tuple[int | None, str, str]:
        stdout: list[str] = []
        assert shell._capture_segments is not None
        shell._capture_segments.append((stdout, []))
        shell._capture_output(
            stdout, "output\n" * 12000, stream=sys.stdout, output=False
        )
        raise KeyboardInterrupt

    monkeypatch.setattr(shell, "_run_commands", interrupt)
    with pytest.raises(KeyboardInterrupt):
        shell.run("interrupted", output=False, capture=capture)
    assert capture.receipt_path is not None
    receipt = json.loads(capture.receipt_path.read_text())
    assert receipt["capture_state"] == "partial"
    assert "foreground_error" in receipt["partial_reasons"]
    assert receipt["exit_code"] == -1
    assert capture.process.poll() == -1


@pytest.mark.parametrize("state", ["live", "partial", "quota_refused"])
def test_selected_preview_does_not_bypass_incomplete_capture(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, state: str
) -> None:
    from gptme.tools.shell import _format_shell_output
    from gptme.tools.shell_background import (
        BackgroundJob,
        adopt_foreground_capture,
        complete_adopted_job,
    )

    stdout = "a commit subject\n" * 5000
    capture = BackgroundJob(
        0, "git log --oneline", PromotedJobProcess(), time.time(), log_dir=tmp_path
    )
    if state == "quota_refused":
        monkeypatch.setattr("gptme.tools.shell_background._SPOOL_CONVERSATION_QUOTA", 0)
        assert not adopt_foreground_capture(capture, [([stdout], [])])
    else:
        assert adopt_foreground_capture(capture, [([stdout], [])])
    try:
        if state == "partial":
            capture.process.finish(0)
            complete_adopted_job(capture, partial_reason="write_error", notify=False)
        content = _format_shell_output(
            "git log --oneline",
            stdout,
            "",
            0,
            False,
            False,
            logdir=tmp_path,
            capture=capture,
        )
        assert "Showing first" not in content
        assert "Full output saved" not in content
        assert "full output saved" not in content
        assert not list(tmp_path.glob("tool-outputs/shell/*.txt"))
    finally:
        if state == "live":
            capture.process.finish(0)
            complete_adopted_job(capture, notify=False)
