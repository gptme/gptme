"""Tests for `gptme-wut`."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import Mock

import pytest

from gptme.cli import wut


@pytest.fixture
def run(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """A pane of six rows: one line from above it, four of text, two blank rows."""
    monkeypatch.setenv("TMUX", "/tmp/tmux,1,0")
    monkeypatch.setenv("TMUX_PANE", "%0")
    pane = "above\n$ make\nerror: one\n\nerror: two\n\n\n"
    run = Mock(return_value=subprocess.CompletedProcess([], 0, stdout=pane))
    monkeypatch.setattr(subprocess, "run", run)
    return run


@pytest.mark.parametrize(
    ("lines", "expected"),
    [
        (1, "error: two\n"),
        (3, "error: one\n\nerror: two\n"),
        (50, "above\n$ make\nerror: one\n\nerror: two\n"),
    ],
)
def test_lines_are_counted_from_the_end(run: Mock, lines: int, expected: str) -> None:
    assert wut.get_tmux_content(lines) == expected


@pytest.mark.parametrize("value", ["0", "-3", "x"])
def test_lines_must_be_positive(value: str) -> None:
    with pytest.raises(SystemExit):
        wut.build_parser().parse_args(["--lines", value])


@pytest.mark.skipif(sys.platform == "win32", reason="needs tmux")
def test_starts_this_installs_gptme(run: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["gptme-wut", "-l", "1"])
    with pytest.raises(SystemExit) as exit_info:
        wut.main()
    assert exit_info.value.code == 0
    assert run.call_args.args[0][:4] == [sys.executable, "-P", "-m", "gptme"]
    assert run.call_args.kwargs["input"] == "error: two\n"


@pytest.mark.skipif(sys.platform == "win32", reason="needs tmux")
@pytest.mark.parametrize(
    ("argv", "passed_on"),
    [
        (["-m", "local/x", "why?"], ["-m", "local/x", "why?"]),
        (["why?", "--name", "a", "-l", "1", "-n"], ["why?", "--name", "a", "-n"]),
        (["-l", "1", "--", "-m", "local/x"], ["-m", "local/x"]),
        ([], []),
    ],
)
def test_other_arguments_reach_gptme_in_order(
    run: Mock, monkeypatch: pytest.MonkeyPatch, argv: list[str], passed_on: list[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["gptme-wut", *argv])
    with pytest.raises(SystemExit):
        wut.main()
    assert run.call_args.args[0][5:] == passed_on


@pytest.mark.skipif(sys.platform == "win32", reason="needs tmux")
@pytest.mark.parametrize(("returncode", "status"), [(3, 3), (-9, 137), (-2, 130)])
def test_returns_the_exit_status_of_gptme(
    run: Mock, monkeypatch: pytest.MonkeyPatch, returncode: int, status: int
) -> None:
    monkeypatch.setattr(sys, "argv", ["gptme-wut"])
    pane = run.return_value
    run.side_effect = [pane, subprocess.CompletedProcess([], returncode)]
    with pytest.raises(SystemExit) as exit_info:
        wut.main()
    assert exit_info.value.code == status


@pytest.mark.skipif(sys.platform == "win32", reason="needs tmux")
@pytest.mark.parametrize(("mode", "status"), [("handle", 17), ("die", 130)])
def test_ctrl_c_returns_the_status_gptme_chooses(
    tmp_path: Path, mode: str, status: int
) -> None:
    """Ctrl-C reaches gptme-wut and gptme together.

    ``handle`` is gptme's handler: record the signal, keep running, then
    exit 17. ``die`` is the default disposition, signal 2, status 130.
    The wrapper must not kill a gptme that handles the signal, and the
    status must come from gptme rather than from the wrapper's traceback.
    """
    child = tmp_path / "child.py"
    driver = tmp_path / "driver.py"
    marker = tmp_path / "handled"
    ready = tmp_path / "ready"
    child.write_text(
        "import signal\n"
        "import sys\n"
        "import time\n"
        "\n"
        "marker, ready, mode = sys.argv[1:]\n"
        "\n"
        "def handle(signum, frame):\n"
        "    with open(marker, 'w', encoding='utf-8') as record:\n"
        "        record.write('handled')\n"
        "\n"
        "if mode == 'handle':\n"
        "    signal.signal(signal.SIGINT, handle)\n"
        "else:\n"
        "    signal.signal(signal.SIGINT, signal.SIG_DFL)\n"
        "sys.stdin.read()\n"
        "with open(ready, 'w', encoding='utf-8') as record:\n"
        "    record.write('ready')\n"
        "time.sleep(0.6 if mode == 'handle' else 30)\n"
        "raise SystemExit(17)\n"
    )
    driver.write_text(
        "import sys\n"
        "import subprocess\n"
        "from gptme.cli import wut\n"
        "\n"
        "child, marker, ready, mode = sys.argv[1:]\n"
        "launched = subprocess.run\n"
        "\n"
        "def run(cmd, *args, **kwargs):\n"
        "    if cmd[:4] != [sys.executable, '-P', '-m', 'gptme']:\n"
        "        raise SystemExit('gptme-wut launched ' + repr(cmd))\n"
        "    cmd = [sys.executable, child, marker, ready, mode]\n"
        "    return launched(cmd, *args, **kwargs)\n"
        "\n"
        "wut.get_tmux_content = lambda lines: 'pane\\n'\n"
        "wut.subprocess.run = run\n"
        "sys.argv = ['gptme-wut']\n"
        "wut.main()\n"
    )
    proc = subprocess.Popen(
        [sys.executable, str(driver), str(child), str(marker), str(ready), mode],
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 5
        while not ready.exists():
            if proc.poll() is not None or time.monotonic() > deadline:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                out, err = proc.communicate()
                pytest.fail(f"gptme never started waiting\n{out}\n{err}")
            time.sleep(0.02)
        os.killpg(proc.pid, signal.SIGINT)
        out, err = proc.communicate(timeout=5)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        out, err = proc.communicate()
        pytest.fail(f"wrapper did not return after Ctrl-C\n{out}\n{err}")
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)
    assert proc.returncode == status, err
    assert "Traceback" not in err
    if mode == "handle":
        assert marker.read_text(encoding="utf-8") == "handled"
