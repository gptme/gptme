"""``--output-format json``: stdout carries JSON objects and nothing else."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


def run_code(code: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=cwd,
        timeout=60,
        check=True,
    )


@pytest.mark.parametrize(
    ("tool", "code"),
    [
        pytest.param(
            "shell",
            "ls",
            marks=pytest.mark.skipif(os.name == "nt", reason="POSIX shell"),
        ),
        ("ipython", "print('a' + '.txt')\nimport os\n_ = os.system('echo b.txt')"),
    ],
)
def test_documented_loop_parses_every_line(tmp_path: Path, tool: str, code: str):
    """The loop in docs/automation.rst, with a tool that prints as it runs."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "a.txt").touch()
    (workspace / "b.txt").touch()
    if tool == "ipython":
        pytest.importorskip("IPython")
    env = {
        **os.environ,
        "HOME": str(tmp_path),
        "USERPROFILE": str(tmp_path),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "GPTME_LOGS_HOME": str(tmp_path / "logs"),
        # mock/echo repeats the tool call: one step is enough to run it.
        "GPTME_MAX_STEPS": "1",
        # CI has a project .venv, so "auto" picks the kernel backend, which
        # does not stream to stderr as the cell runs.
        "GPTME_IPYTHON_BACKEND": "inprocess",
    }

    result = subprocess.run(
        [
            *(sys.executable, "-m", "gptme", "-n", "--output-format", "json"),
            "--profile",  # prints before the first message and at exit
            *("-m", "mock/echo", "--tools", "shell,ipython", "-w", str(workspace)),
            f"Run this:\n```{tool}\n{code}\n```",
        ],
        capture_output=True,
        text=True,
        env=env,
        cwd=workspace,
        stdin=subprocess.DEVNULL,
        timeout=120,
        check=False,
    )

    messages = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        messages.append(json.loads(line))
    assert "assistant" in [m["role"] for m in messages], result.stderr
    # The tool ran: its output is in a message, and was echoed on stderr.
    assert any(m["role"] == "system" and "a.txt" in m["content"] for m in messages)
    assert "a.txt" in result.stderr.splitlines()
    assert "b.txt" in result.stderr.splitlines()


def test_only_events_reach_stdout(tmp_path: Path):
    """Also after the CLI is done: exit handlers and child processes print too."""
    result = run_code(
        """
import atexit, subprocess, sys
from gptme.util.stdio import json_stdout, reserve_json_stdout

print("before")
atexit.register(print, "exit handler")
with reserve_json_stdout():
    print("python")
    subprocess.run([sys.executable, "-c", "print('child')"], check=True)
    with reserve_json_stdout():
        json_stdout().write("event\\n")
print("after")
""",
        tmp_path,
    )
    assert result.stdout.splitlines() == ["before", "event"]
    assert result.stderr.splitlines() == ["python", "child", "after", "exit handler"]


@pytest.mark.skipif(os.name != "posix", reason="closes fd 2 in the child")
def test_only_events_reach_stdout_when_stderr_is_closed(tmp_path: Path):
    """``2>&-``: a copy of stdout must not land on fd 2 and become the target."""
    script = """
import os
from gptme.util.stdio import json_stdout, reserve_json_stdout

with reserve_json_stdout():
    print("printed")
    os.system("echo from a child")
    print("event", file=json_stdout(), flush=True)
"""
    result = subprocess.run(
        ["sh", "-c", 'exec "$0" -c "$1" 2>&-', sys.executable, script],
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        text=True,
        timeout=60,
        check=True,
    )
    assert result.stdout == "event\n"


def test_embedder_with_fd_1_gets_stdout_back(tmp_path: Path):
    """``main(..., standalone_mode=False)`` returns to a host that still prints."""
    result = run_code(
        """
import subprocess, sys
from gptme.util.stdio import json_stdout, reserve_json_stdout

for n in (1, 2):
    with reserve_json_stdout(until_exit=False):
        print("tool output")
        json_stdout().write(f"event {n}\\n")
    print(f"host {n}", flush=True)
    subprocess.run([sys.executable, "-c", "print('child')"], check=True)
""",
        tmp_path,
    )
    assert result.stdout.splitlines() == [
        "event 1",
        "host 1",
        "child",
        "event 2",
        "host 2",
        "child",
    ]
    assert result.stderr.splitlines() == ["tool output", "tool output"]


def test_restarted_process_gets_the_real_stdout(tmp_path: Path):
    result = run_code(
        """
import subprocess, sys
from gptme.util.stdio import json_stdout, release_json_stdout, reserve_json_stdout

release_json_stdout()  # nothing reserved: no effect
with reserve_json_stdout():
    print("tool output")
    json_stdout().write("old\\n")
    release_json_stdout()
    subprocess.run([sys.executable, "-c", "print('new')"], check=True)
""",
        tmp_path,
    )
    assert result.stdout.splitlines() == ["old", "new"]
    assert result.stderr.splitlines() == ["tool output"]


def test_embedded_stdout_is_restored(capsys: pytest.CaptureFixture[str]):
    """In-process callers (``CliRunner``) get their own stdout back."""
    from gptme.util.stdio import json_stdout, release_json_stdout, reserve_json_stdout

    stdout = sys.stdout
    with reserve_json_stdout():
        print("tool output")
        print("event", file=json_stdout())
        release_json_stdout()
    assert sys.stdout is stdout
    assert json_stdout() is stdout
    assert capsys.readouterr() == ("event\n", "tool output\n")


def test_embedded_file_stdout_leaves_fd_1_alone(tmp_path: Path):
    """An embedder's stdout can be a file with an fd of its own."""
    result = run_code(
        """
import os, sys
from gptme.util.stdio import json_stdout, release_json_stdout, reserve_json_stdout

with open("out.log", "w") as sys.stdout:
    with reserve_json_stdout():
        print("event", file=json_stdout())
        release_json_stdout()
os.write(1, b"host\\n")
""",
        tmp_path,
    )
    assert result.stdout == "host\n"
    assert (tmp_path / "out.log").read_text() == "event\n"


def test_embedder_restores_stdout_when_stderr_pipe_breaks(tmp_path: Path):
    """A broken stderr pipe during flush must not leave fd 1 redirected."""
    result = run_code(
        """
import os, sys
from gptme.util.stdio import json_stdout, reserve_json_stdout

r, w = os.pipe()
os.dup2(w, 2)
os.close(w)
os.close(r)

raised = False
try:
    with reserve_json_stdout(until_exit=False):
        sys.stdout.write("buffered tool output")
except BrokenPipeError:
    raised = True

assert raised
assert json_stdout() is sys.stdout
print("host", flush=True)
""",
        tmp_path,
    )
    assert result.stdout == "host\n"
