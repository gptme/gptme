"""CLI termination must run background-job cleanup without making model calls."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from gptme.tools.subagent.execution import _monitor_subprocess
from gptme.tools.subagent.types import Subagent

pytestmark = pytest.mark.skipif(
    os.name == "nt", reason="POSIX signals and process groups"
)


@pytest.mark.parametrize(
    "mode",
    [
        "terminate",
        "hangup",
        "hangup-again",
        "hangup-thread",
        "hangup-thread-slow-exit",
        "hangup-ignored",
        "python-terminate",
        "python-exit",
        "subagent-timeout",
        "subagent-timeout-shell",
        "default-return",
        "ignore",
        "custom",
    ],
)
def test_cli_sigterm_cleans_background_job(tmp_path: Path, mode: str) -> None:
    ready = tmp_path / "ready"
    script = r"""
import importlib
import os
import signal
import socket
import sys
from pathlib import Path

# Fail closed on accidental network access; all configuration lives in tmp_path.
def no_network(*args, **kwargs):
    raise AssertionError("network access in SIGTERM regression")
socket.socket.connect = no_network

from gptme.tools.shell_background import start_background_job
import gptme.tools
import gptme.prompts
import gptme.telemetry

gptme.tools.init_tools = lambda *args, **kwargs: []
gptme.prompts.get_prompt = lambda *args, **kwargs: []
gptme.telemetry.init_telemetry = lambda *args, **kwargs: None

ready = Path(sys.argv[1])
mode = sys.argv[2]
if mode == "hangup-thread-slow-exit":  # longer than the cleanup may take
    import time
    import gptme.util.interrupt
    gptme.util.interrupt.TERMINATION_CLEANUP_S = 1.0
    gptme.telemetry.shutdown_telemetry = lambda: time.sleep(2)
# SIG_IGN and the signal mask both survive exec; a pytest worker that leaked
# either would make the CLI skip its handler or never see SIGTERM. Start from
# the default disposition, unblocked, regardless of the parent.
signal.signal(signal.SIGTERM, signal.SIG_DFL)
signal.signal(
    signal.SIGHUP, signal.SIG_IGN if mode == "hangup-ignored" else signal.SIG_DFL
)
signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM, signal.SIGHUP})
if mode == "ignore":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
elif mode == "custom":
    signal.signal(signal.SIGTERM, lambda signum, frame: None)
previous_handler = signal.getsignal(signal.SIGTERM)
previous_hangup_handler = signal.getsignal(signal.SIGHUP)
def fake_chat(*args, **kwargs):
    if mode == "subagent-timeout-shell":
        from gptme.tools.shell import ShellSession
        shell = ShellSession()
        code, stdout, stderr = shell.run("sleep 300 & echo $!", output=False)
        assert code == 0, stderr
        child_pid = int(stdout.strip())
    elif mode == "hangup-again":  # a watched command that takes time to stop
        import time
        from gptme.tools.watch import _watch
        pidfile = ready.with_suffix(".pid")
        command = ready.with_suffix(".sh")
        command.write_text(f"trap '' TERM; echo $$ > {pidfile}; exec sleep 300")
        _watch(f"run exec bash {command}", None, None)
        while not (pidfile.exists() and pidfile.read_text().strip()):
            time.sleep(0.02)
        child_pid = int(pidfile.read_text())
    else:
        job = start_background_job("exec sleep 300")
        child_pid = job.process.pid
    temporary = ready.with_suffix(".tmp")
    if mode.startswith("python-"):
        from gptme.tools.python import execute_python
        code = (
            "from pathlib import Path\nimport time\n"
            f"Path({str(temporary)!r}).write_text({f'{child_pid} {os.getpgid(child_pid)}'!r})\n"
            f"Path({str(temporary)!r}).replace({str(ready)!r})\n"
            + ("time.sleep(30)" if mode == "python-terminate" else "raise SystemExit(7)")
        )
        list(execute_python(code, [], None))
        # A user-cell exit is an ordinary tool error. An external SIGTERM must
        # instead escape the cell and run the CLI's finally cleanup.
        assert mode == "python-exit", "CLI resumed after SIGTERM in IPython"
        return
    if mode.startswith("hangup-thread"):  # as the workers of subagent_batch(max_concurrent=...)
        import time
        from concurrent.futures import ThreadPoolExecutor
        ThreadPoolExecutor(1).submit(time.sleep, 300)
        print("so far")  # buffered, because stdout is a pipe
    temporary.write_text(f"{child_pid} {os.getpgid(child_pid)}")
    temporary.replace(ready)
    if mode in {"terminate", "hangup", "hangup-again"} or mode.startswith(("hangup-thread", "subagent-timeout")):
        signal.pause()
    elif mode == "hangup-ignored":  # as under nohup
        os.kill(os.getpid(), signal.SIGHUP)
    elif mode == "default-return":
        assert callable(signal.getsignal(signal.SIGTERM))
    else:
        assert signal.getsignal(signal.SIGTERM) == previous_handler

importlib.import_module("gptme.chat").chat = fake_chat
from gptme.cli.main import main
main(
    ["--non-interactive", "--no-workspace", "--model", "openai/gpt-4o", "hello"],
    standalone_mode=False,
)
assert signal.getsignal(signal.SIGTERM) == previous_handler
assert signal.getsignal(signal.SIGHUP) == previous_hangup_handler
"""
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("GPTME_", "OPENAI_", "ANTHROPIC_", "OPENROUTER_"))
    }
    env.update(
        PYTHONPATH=str(Path(__file__).resolve().parents[1]),
        XDG_CONFIG_HOME=str(tmp_path / "config"),
        XDG_DATA_HOME=str(tmp_path / "data"),
        XDG_STATE_HOME=str(tmp_path / "state"),
        HOME=str(tmp_path / "home"),
        GPTME_IPYTHON_BACKEND="inprocess",
    )
    child_pid = None
    child_pgid = None
    with subprocess.Popen(
        [sys.executable, "-c", script, str(ready), mode],
        cwd=tmp_path,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as process:
        try:
            deadline = time.monotonic() + 20
            while not ready.exists() and process.poll() is None:
                assert time.monotonic() < deadline, "CLI did not start background job"
                time.sleep(0.02)
            if not ready.exists():
                stdout, stderr = process.communicate(timeout=5)
                pytest.fail(f"CLI failed before job start: {stdout}\n{stderr}")
            child_pid, child_pgid = map(int, ready.read_text().split())
            if mode in {"terminate", "python-terminate"}:
                os.kill(child_pid, 0)
                process.send_signal(signal.SIGTERM)
            elif mode == "hangup" or mode.startswith(
                "hangup-thread"
            ):  # the terminal window is closed
                os.kill(child_pid, 0)
                process.send_signal(signal.SIGHUP)
            elif mode == "hangup-again":  # by the kernel, then by the shell
                for pause in (0.05, 0.7, 0):
                    process.send_signal(signal.SIGHUP)
                    time.sleep(pause)
            elif mode.startswith("subagent-timeout"):
                os.kill(child_pid, 0)
                subagent = Subagent(
                    agent_id=f"cli-timeout-cleanup-{mode}",
                    prompt="test",
                    thread=None,
                    logdir=tmp_path,
                    model=None,
                    process=process,
                    execution_mode="subprocess",
                    timeout=2,
                )
                _monitor_subprocess(subagent)
            stdout, stderr = process.communicate(timeout=10)
            with pytest.raises(ProcessLookupError):
                os.kill(child_pid, 0)
            expected_code = (
                128 + signal.SIGHUP
                if mode in {"hangup", "hangup-again"}
                or mode.startswith("hangup-thread")
                else 128 + signal.SIGTERM
                if mode in {"terminate", "python-terminate"}
                or mode.startswith("subagent-timeout")
                else 0
            )
            assert process.returncode == expected_code, (stdout, stderr)
            if mode.startswith("hangup-thread"):
                assert "so far" in stdout
        finally:
            if child_pgid is not None:
                try:
                    os.killpg(child_pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            if process.poll() is None:
                process.kill()
                process.communicate(timeout=5)
