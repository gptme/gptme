"""Probe verdicts after following init's timer-disable instructions."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="POSIX systemctl fixture"
)


def _run_init(tmp_path: Path, *args: str) -> str:
    """Use the installed CLI entry point to generate real units and probes."""
    proc = subprocess.run(
        [
            str(Path(sys.executable).with_name("gptme-service")),
            "init",
            "--name",
            "testagent",
            "--work-dir",
            str(tmp_path),
            "--output-dir",
            str(tmp_path / "systemd"),
            "--platform",
            "linux",
            *args,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc.stdout + proc.stderr


@pytest.mark.slow
@pytest.mark.parametrize("disable_timer", [False, True])
@pytest.mark.parametrize("service_state", ["inactive success", "failed exit-code"])
@pytest.mark.parametrize("probe_schedule", ["on-demand", "daily"])
def test_on_demand_health_after_disabling_preserved_timer(
    tmp_path: Path, disable_timer: bool, service_state: str, probe_schedule: str
) -> None:
    _run_init(tmp_path)
    timer = tmp_path / "systemd" / "testagent.timer"
    original_timer = timer.read_text()
    output = _run_init(
        tmp_path, "--timer-schedule", "on-demand", "--enable-health-check"
    )
    assert timer.read_text() == original_timer
    disable_command = next(
        line.strip()
        for line in output.splitlines()
        if line.strip().startswith("systemctl --user disable --now")
    )

    if probe_schedule == "daily":
        _run_init(
            tmp_path,
            "--timer-schedule",
            "daily",
            "--enable-health-check",
            "--force",
        )

    # Model systemd's retained, loaded timer after following init's instructions.
    # An enabled but stopped timer must still be unhealthy.
    state_file = tmp_path / "timer-state"
    state_file.write_text("enabled")
    systemctl = tmp_path / "bin" / "systemctl"
    systemctl.parent.mkdir()
    systemctl.write_text(
        "#!/bin/sh\n"
        f"state={shlex.quote(str(state_file))}\n"
        'if [ "$2" = disable ]; then echo disabled > "$state"; exit 0; fi\n'
        'case "$3" in\n'
        '  *.timer) printf "LoadState=loaded\\nActiveState=inactive\\n"; '
        'case "$*" in *--property=UnitFileState*) '
        'printf "UnitFileState=%s\\n" "$(cat "$state")";; esac;;\n'
        f"  *) set -- {service_state}; "
        "printf 'LoadState=loaded\\nActiveState=%s\\nResult=%s\\n' \"$@\";;\nesac\n"
    )
    systemctl.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{systemctl.parent}{os.pathsep}{os.environ['PATH']}",
    }
    if disable_timer:
        subprocess.run(shlex.split(disable_command), env=env, check=True)
    proc = subprocess.run(
        [str(tmp_path / "health-check.py")],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    healthy = (
        probe_schedule == "on-demand"
        and disable_timer
        and service_state == "inactive success"
    )
    payload = json.loads(proc.stdout)
    assert payload["status"] == ("healthy" if healthy else "unhealthy")
    assert proc.returncode == (0 if healthy else 1)
    assert payload["timer_state"] == "inactive"
    assert timer.read_text() == original_timer


@pytest.mark.slow
@pytest.mark.parametrize("probe_schedule", ["on-demand", "daily"])
def test_missing_timer_matches_probe_schedule(
    tmp_path: Path, probe_schedule: str
) -> None:
    _run_init(tmp_path, "--timer-schedule", probe_schedule, "--enable-health-check")
    systemctl = tmp_path / "bin" / "systemctl"
    systemctl.parent.mkdir()
    systemctl.write_text(
        '#!/bin/sh\ncase "$3" in\n'
        "  *.timer) printf 'LoadState=not-found\\nActiveState=inactive\\n';;\n"
        "  *) printf 'LoadState=loaded\\nActiveState=inactive\\nResult=success\\n';;\n"
        "esac\n"
    )
    systemctl.chmod(0o755)
    proc = subprocess.run(
        [str(tmp_path / "health-check.py")],
        env={
            **os.environ,
            "PATH": f"{systemctl.parent}{os.pathsep}{os.environ['PATH']}",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    healthy = probe_schedule == "on-demand"
    payload = json.loads(proc.stdout)
    assert payload["status"] == ("healthy" if healthy else "unhealthy")
    assert proc.returncode == (0 if healthy else 1)
    assert payload["timer_state"] == "none"
