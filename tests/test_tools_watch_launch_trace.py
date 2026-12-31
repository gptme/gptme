"""``watch run`` / ``watch stream`` record agent launches through gptme-sessions.

A stand-in ``gptme-sessions`` on PATH logs how it is called and then runs the
command, so the tests need neither the real package nor an agent binary.
"""

import shlex
import stat
import time
from pathlib import Path

import pytest

from gptme.logmanager.manager import _current_log_var
from gptme.tools import watch as watch_mod
from gptme.tools.watch import _traced_command, _watches

_STUB = """#!/bin/sh
if [ "$1" = launch ] && [ "$2" = --help ]; then
  echo "{help_text}"
  exit 0
fi
printf '%s\\n' "$@" > "{log}"
while [ "$1" != -- ]; do shift; done
shift
exec "$@"
"""


class _Manager:
    def __init__(self, logdir: Path):
        self.logdir = logdir


@pytest.fixture(autouse=True)
def _fresh_tracer_probe():
    watch_mod._launch_tracer.cache_clear()
    yield
    watch_mod._launch_tracer.cache_clear()
    for w in list(_watches.values()):
        w.cancelled = True
        w.cancel_event.set()
        watch_mod._kill_proc(w.proc)
    _watches.clear()


def _install_stub(
    tmp_path: Path, monkeypatch, help_text: str = "--only-agents"
) -> Path:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "calls.txt"
    script = bin_dir / "gptme-sessions"
    script.write_text(_STUB.format(help_text=help_text, log=log), encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")
    return log


def _wait_fired(w, seconds: float = 10.0) -> None:
    deadline = time.time() + seconds
    while not w.fired and time.time() < deadline:
        time.sleep(0.05)
    assert w.fired


def test_run_is_traced_under_the_conversation(tmp_path: Path, monkeypatch):
    log = _install_stub(tmp_path, monkeypatch)
    logdir = tmp_path / "2026-12-31-chat one"
    logdir.mkdir()
    token = _current_log_var.set(_Manager(logdir))  # type: ignore[arg-type]
    try:
        watch_mod._watch("run echo hello", None, None)
    finally:
        _current_log_var.reset(token)
    w = next(iter(_watches.values()))
    _wait_fired(w)
    assert "hello" in w.events[-1]
    assert w.description == "echo hello"  # the plain command, not the wrapper
    args = log.read_text(encoding="utf-8").splitlines()
    assert args[:6] == [
        "launch",
        "--only-agents",
        "--caller-harness",
        "gptme",
        "--caller-session-id",
        logdir.name,
    ]
    assert args[6:] == ["--", "echo", "hello"]


def test_stream_is_traced_too(tmp_path: Path, monkeypatch):
    log = _install_stub(tmp_path, monkeypatch)
    watch_mod._watch("stream echo line-one", None, None)
    w = next(iter(_watches.values()))
    _wait_fired(w)
    assert any("line-one" in e for e in w.events)
    assert "--only-agents" in log.read_text(encoding="utf-8")


def test_no_tracer_leaves_the_command_alone(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    assert _traced_command("claude -p hi", tmp_path / "chat") == "claude -p hi"


def test_old_tracer_without_only_agents_is_not_used(tmp_path: Path, monkeypatch):
    _install_stub(tmp_path, monkeypatch, help_text="Usage: gptme-sessions launch")
    assert _traced_command("claude -p hi", None) == "claude -p hi"


def test_prefix_quotes_the_session_id_and_keeps_the_command_verbatim(
    tmp_path: Path, monkeypatch
):
    _install_stub(tmp_path, monkeypatch)
    traced = _traced_command("ssh gordon 'claude -p hi'", tmp_path / "a b;c")
    prefix, _, rest = traced.partition(" -- ")
    assert rest == "ssh gordon 'claude -p hi'"
    words = shlex.split(prefix)
    assert words[words.index("--caller-session-id") + 1] == "a b;c"
