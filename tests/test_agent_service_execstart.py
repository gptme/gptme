"""The generated systemd unit must name the run script as one argument."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest

from gptme.agent.service import SystemdManager, systemd_exec_path

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@pytest.fixture
def manager(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SystemdManager:
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    return SystemdManager()


def _install(manager: SystemdManager, workspace: Path) -> str:
    workspace.mkdir(parents=True)
    with patch.object(manager, "_run_systemctl", return_value=MagicMock(returncode=0)):
        assert manager.install("test", workspace, schedule="*:00/30")
    return manager._service_path("test").read_text()


def test_manager_uses_temporary_home(manager: SystemdManager, tmp_path: Path):
    assert manager.user_dir == tmp_path / ".config/systemd/user"
    assert manager.user_dir.is_dir()


def test_execstart_quotes_a_workspace_path_with_a_space(
    manager: SystemdManager, tmp_path: Path
):
    workspace = tmp_path / "My Projects" / "bob"
    content = _install(manager, workspace)
    script = workspace / "scripts/runs/autonomous/autonomous-run.sh"
    assert f'ExecStart="{script}"\n' in content


@pytest.mark.parametrize("folder", ["100%", "100%u"])
def test_working_directory_escapes_specifiers(
    manager: SystemdManager, tmp_path: Path, folder: str
):
    workspace = tmp_path / folder / "bob"
    content = _install(manager, workspace)
    escaped = str(workspace).replace("%", "%%")
    assert f"WorkingDirectory={escaped}/\n" in content


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("/a b/c", '"/a b/c"'),
        ("/100%/x", '"/100%%/x"'),
        ("/$HOME/x", '"/$HOME/x"'),
        ('/a"b/x', '"/a\\"b/x"'),
        ("/a\\b/x", '"/a\\\\b/x"'),
    ],
)
def test_systemd_exec_path_escapes_what_systemd_reads(word: str, expected: str):
    assert systemd_exec_path(word) == expected


@pytest.fixture
def systemd_runtime(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    # pytest/xdist paths can exceed the user manager's Unix-socket path limit.
    # TemporaryDirectory supplies a private mode-0700 directory and cleans it up.
    with tempfile.TemporaryDirectory(prefix="gptme-", dir="/tmp") as runtime:
        monkeypatch.setenv("XDG_RUNTIME_DIR", runtime)
        yield runtime


@pytest.mark.slow
@pytest.mark.skipif(not shutil.which("systemd-analyze"), reason="needs systemd")
@pytest.mark.parametrize(
    "folder", ["My Projects", "100%", "100%u", "a$b", "bob ", "bob\\"]
)
def test_systemd_accepts_the_generated_unit(
    manager: SystemdManager,
    tmp_path: Path,
    folder: str,
    systemd_runtime: str,
):
    # systemd's user sockets must fit Linux's 108-byte sockaddr_un.sun_path.
    assert len(os.fsencode(f"{systemd_runtime}/systemd/io.systemd.AskPassword")) < 108
    workspace = tmp_path / folder
    content = _install(manager, workspace)
    script = workspace / "scripts/runs/autonomous/autonomous-run.sh"
    script.parent.mkdir(parents=True)
    script.write_text("#!/bin/sh\n")
    script.chmod(0o755)
    unit = manager._service_path("test")
    result = subprocess.run(
        ["systemd-analyze", "--user", "verify", str(unit)],
        capture_output=True,
        text=True,
        check=False,
    )
    if folder.endswith("\\"):
        # systemd forbids backslashes in executable names, even when escaped.
        # Isolate WorkingDirectory with a script outside that workspace; this
        # does not claim the original unit can execute a backslash-named path.
        assert result.returncode != 0
        # systemd versions differ in whether this diagnostic says name or path.
        assert re.search(
            r"Executable (name|path) contains special characters", result.stderr
        )
        executable = tmp_path / "run.sh"
        executable.write_text("#!/bin/sh\n")
        executable.chmod(0o755)
        content = content.replace(
            f"ExecStart={systemd_exec_path(str(script))}",
            f"ExecStart={systemd_exec_path(str(executable))}",
        )
        unit.write_text(content)
    else:
        assert result.returncode == 0, (result.stderr, content)
        # Invalid settings can be ignored with only a warning and exit status zero.
        assert not result.stderr, (result.stderr, content)

    # Valid specifiers (e.g. %u) expand silently: syntax checks alone miss them.
    parsed = subprocess.run(
        ["systemd-analyze", "--user", "verify", str(unit)],
        env={**os.environ, "SYSTEMD_LOG_LEVEL": "debug"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert parsed.returncode == 0, parsed.stderr
    assert f"WorkingDirectory: {workspace}\n" in parsed.stdout, parsed.stdout


@pytest.mark.parametrize("reinstall", [False, True])
def test_install_fails_when_systemd_rejects_the_service(
    manager: SystemdManager,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    reinstall: bool,
):
    unit, timer = manager._service_path("test"), manager._timer_path("test")
    if reinstall:
        unit.write_text("old service")
        timer.write_text("old timer")
    calls: list[tuple[str, ...]] = []

    def systemctl(*args: str) -> subprocess.CompletedProcess:
        # systemd reloads and starts the timer, whatever is wrong with the service
        calls.append(args)
        out = "LoadState=bad-setting\n" if args[0] == "show" else ""
        return subprocess.CompletedProcess(args, 0, stdout=out, stderr="")

    workspace = tmp_path / "a\\b"
    with patch.object(manager, "_run_systemctl", side_effect=systemctl):
        assert not manager.install("test", workspace, schedule="daily")

    assert str(workspace) in caplog.text
    assert not [c for c in calls if c[0] in ("enable", "start")]
    if reinstall:
        assert unit.read_text() == "old service"
        assert timer.read_text() == "old timer"
    else:
        assert not unit.exists()
        assert not timer.exists()
