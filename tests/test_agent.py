"""Tests for gptme.agent module."""

import os
import plistlib
import re
import shlex
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from gptme.agent.cli import main
from gptme.agent.service import (
    LaunchdManager,
    ServiceStatus,
    SystemdManager,
    _build_launchd_plist,
    detect_service_manager,
    parse_schedule,
    service_path,
)
from gptme.agent.workspace import (
    DetectedWorkspace,
    _reset_git_history,
    detect_workspaces,
    get_workspace_name,
    init_conversation,
    is_agent_workspace,
)
from gptme.hooks.workspace_agents import AgentInfo

# Agent creation commits for real (the fork script, _reset_git_history); the
# developer's signing settings must not decide whether those commits work.
pytestmark = pytest.mark.usefixtures("git_signing_off")


def _make_scanned_agent(
    pid: int = 1234,
    runtime: str = "claude-code",
    cwd: str = "/home/user/project",
    model: str = "opus",
    mode: str = "autonomous",
    branch: str = "master",
    uptime_seconds: int = 300,
    stale: bool = False,
    stale_reason: str | None = None,
) -> AgentInfo:
    return AgentInfo(
        pid=pid,
        runtime=runtime,
        cwd=cwd,
        model=model,
        mode=mode,
        branch=branch,
        uptime_seconds=uptime_seconds,
        stale=stale,
        stale_reason=stale_reason,
    )


class TestDetectServiceManager:
    """Tests for service manager detection."""

    def test_detect_linux_systemd(self):
        """Test detection on Linux with systemd."""
        with (
            patch("platform.system", return_value="Linux"),
            patch("pathlib.Path.exists", return_value=True),
        ):
            result = detect_service_manager()
            assert result == "systemd"

    def test_detect_linux_no_systemd(self):
        """Test detection on Linux without systemd."""
        with (
            patch("platform.system", return_value="Linux"),
            patch("pathlib.Path.exists", return_value=False),
        ):
            result = detect_service_manager()
            assert result == "none"

    def test_detect_macos(self):
        """Test detection on macOS."""
        with patch("platform.system", return_value="Darwin"):
            result = detect_service_manager()
            assert result == "launchd"

    def test_detect_windows(self):
        """Test detection on Windows (unsupported)."""
        with patch("platform.system", return_value="Windows"):
            result = detect_service_manager()
            assert result == "none"


class TestServiceStatus:
    """Tests for ServiceStatus dataclass."""

    def test_service_status_creation(self):
        """Test creating a ServiceStatus."""
        status = ServiceStatus(
            name="test-agent",
            running=True,
            enabled=True,
            pid=1234,
        )
        assert status.name == "test-agent"
        assert status.running is True
        assert status.enabled is True
        assert status.pid == 1234
        assert status.uptime is None


class TestParseSchedule:
    """Tests for schedule parsing (systemd -> launchd conversion)."""

    def test_interval_every_30_minutes(self):
        result = parse_schedule("*:00/30")
        assert result == {"StartInterval": 1800}

    def test_interval_every_15_minutes(self):
        result = parse_schedule("*:00/15")
        assert result == {"StartInterval": 900}

    def test_hourly(self):
        result = parse_schedule("*:00")
        assert result == {"StartCalendarInterval": [{"Minute": 0}]}

    def test_hourly_at_minute_30(self):
        result = parse_schedule("*:30")
        assert result == {"StartCalendarInterval": [{"Minute": 30}]}

    def test_daily_at_time(self):
        result = parse_schedule("*-*-* 06:00")
        assert result == {"StartCalendarInterval": [{"Hour": 6, "Minute": 0}]}

    def test_daily_at_specific_time(self):
        result = parse_schedule("*-*-* 14:30")
        assert result == {"StartCalendarInterval": [{"Hour": 14, "Minute": 30}]}

    def test_weekday_hourly(self):
        result = parse_schedule("Mon *:00")
        assert result == {"StartCalendarInterval": [{"Weekday": 1, "Minute": 0}]}

    def test_weekday_at_time(self):
        result = parse_schedule("Fri 09:00")
        assert result == {
            "StartCalendarInterval": [{"Weekday": 5, "Hour": 9, "Minute": 0}]
        }

    def test_sunday_maps_to_zero(self):
        result = parse_schedule("Sun 10:00")
        assert result == {
            "StartCalendarInterval": [{"Weekday": 0, "Hour": 10, "Minute": 0}]
        }

    def test_unrecognized_defaults_to_hourly(self):
        result = parse_schedule("some-weird-format")
        assert result == {"StartCalendarInterval": [{"Minute": 0}]}

    def test_whitespace_stripped(self):
        result = parse_schedule("  *:00/30  ")
        assert result == {"StartInterval": 1800}


class TestBuildLaunchdPlist:
    """Tests for plist generation using plistlib."""

    def test_basic_plist_structure(self, tmp_path):
        workspace = tmp_path / "agent"
        log_path = tmp_path / "agent.log"

        plist_bytes = _build_launchd_plist("test", workspace, log_path)
        plist = plistlib.loads(plist_bytes)

        assert plist["Label"] == "org.gptme.agent.test"
        assert plist["WorkingDirectory"] == str(workspace)
        assert plist["StandardOutPath"] == str(log_path)
        assert plist["StandardErrorPath"] == str(log_path)
        assert plist["RunAtLoad"] is False
        assert (
            str(workspace / "scripts" / "runs" / "autonomous" / "autonomous-run.sh")
            in plist["ProgramArguments"]
        )

    def test_plist_with_interval_schedule(self, tmp_path):
        workspace = tmp_path / "agent"
        log_path = tmp_path / "agent.log"

        plist_bytes = _build_launchd_plist(
            "test", workspace, log_path, schedule="*:00/30"
        )
        plist = plistlib.loads(plist_bytes)

        assert plist["StartInterval"] == 1800
        assert "StartCalendarInterval" not in plist

    def test_plist_with_calendar_schedule(self, tmp_path):
        workspace = tmp_path / "agent"
        log_path = tmp_path / "agent.log"

        plist_bytes = _build_launchd_plist("test", workspace, log_path, schedule="*:00")
        plist = plistlib.loads(plist_bytes)

        assert "StartInterval" not in plist
        assert plist["StartCalendarInterval"] == [{"Minute": 0}]

    def test_plist_with_env(self, tmp_path):
        workspace = tmp_path / "agent"
        log_path = tmp_path / "agent.log"

        plist_bytes = _build_launchd_plist(
            "test", workspace, log_path, env={"FOO": "bar", "BAZ": "qux"}
        )
        plist = plistlib.loads(plist_bytes)

        env = plist["EnvironmentVariables"]
        assert {k: v for k, v in env.items() if k != "PATH"} == {
            "FOO": "bar",
            "BAZ": "qux",
        }

    def test_plist_escapes_special_characters(self, tmp_path):
        """Verify plistlib properly escapes XML-special characters."""
        workspace = tmp_path / "agent"
        log_path = tmp_path / "agent.log"

        plist_bytes = _build_launchd_plist(
            "test&<agent>", workspace, log_path, env={"KEY": "val<ue>&"}
        )
        # Should produce valid XML that can be parsed back
        plist = plistlib.loads(plist_bytes)
        assert plist["Label"] == "org.gptme.agent.test&<agent>"
        assert plist["EnvironmentVariables"]["KEY"] == "val<ue>&"

    def test_plist_no_schedule(self, tmp_path):
        workspace = tmp_path / "agent"
        log_path = tmp_path / "agent.log"

        plist_bytes = _build_launchd_plist("test", workspace, log_path)
        plist = plistlib.loads(plist_bytes)

        assert "StartInterval" not in plist
        assert "StartCalendarInterval" not in plist


class TestSystemdManager:
    """Tests for SystemdManager."""

    @pytest.fixture
    def manager(self, tmp_path):
        """Create a SystemdManager with temporary directory."""
        manager = SystemdManager()
        manager.user_dir = tmp_path / "systemd" / "user"
        manager.user_dir.mkdir(parents=True)
        return manager

    def test_service_path(self, manager):
        """Test service path generation."""
        path = manager._service_path("test")
        assert path.name == "gptme-agent-test.service"

    def test_timer_path(self, manager):
        """Test timer path generation."""
        path = manager._timer_path("test")
        assert path.name == "gptme-agent-test.timer"

    def test_list_agents_empty(self, manager):
        """Test listing agents when none installed."""
        agents = manager.list_agents()
        assert agents == []

    def test_list_agents_with_services(self, manager):
        """Test listing agents with installed services."""
        # Create fake service files
        (manager.user_dir / "gptme-agent-alice.service").touch()
        (manager.user_dir / "gptme-agent-bob.service").touch()
        (manager.user_dir / "other.service").touch()

        agents = manager.list_agents()
        assert set(agents) == {"alice", "bob"}

    def test_install_creates_service_and_timer(self, manager, tmp_path):
        """Test that install writes service and timer files."""
        workspace = tmp_path / "my-agent"
        workspace.mkdir()

        with patch.object(
            manager, "_run_systemctl", return_value=MagicMock(returncode=0)
        ):
            result = manager.install("test", workspace, schedule="*:00/30")

        assert result is True
        service_path = manager._service_path("test")
        timer_path = manager._timer_path("test")
        assert service_path.exists()
        assert timer_path.exists()

        service_content = service_path.read_text()
        assert str(workspace) in service_content
        assert "autonomous-run.sh" in service_content
        assert "Type=oneshot" in service_content
        # The template's run script allows a session 3000 s, plus its setup
        limit = re.search(r"^TimeoutStartSec=(\d+)$", service_content, re.MULTILINE)
        assert limit and int(limit[1]) > 3000

        timer_content = timer_path.read_text()
        assert "OnCalendar=*:00/30" in timer_content
        assert "Persistent=true" in timer_content
        # Would start a run with the timer (install, start, every boot), and
        # stop the timer whenever somebody stops a run
        assert "Requires=" not in timer_content

    def test_install_puts_gptme_on_path(self, manager, tmp_path, monkeypatch):
        """A server's user manager has no ~/.local/bin on its PATH."""
        workspace = tmp_path / "my-agent"
        workspace.mkdir()
        odd = tmp_path / 'a 100% "odd" dir'
        local_bin = tmp_path / ".local" / "bin"
        for directory in (odd, local_bin):
            directory.mkdir(parents=True)
        gptme = local_bin / "gptme"
        gptme.write_text("#!/bin/sh\n")
        gptme.chmod(0o755)
        monkeypatch.setenv("PATH", os.pathsep.join([str(odd), str(local_bin), "a\nb"]))

        with patch.object(
            manager, "_run_systemctl", return_value=MagicMock(returncode=0)
        ):
            manager.install("test", workspace, env={"PATH": "/mine"})

        lines = manager._service_path("test").read_text().splitlines()
        env = [line for line in lines if line.startswith("Environment=")]
        assert len(env) == 2
        [assignment] = shlex.split(env[0].partition("=")[2])
        dirs = assignment.removeprefix("PATH=").replace("%%", "%").split(":")
        assert dirs[:2] == [str(odd), str(local_bin)]  # the shell's order
        assert "/usr/bin" in dirs
        assert "%%" in env[0]
        # systemd uses the last assignment, so the caller's PATH wins
        assert env[1] == "Environment=PATH=/mine"

    def test_install_finds_gptme_run_by_full_path(self, tmp_path, monkeypatch):
        """Right after `uv tool install`, ~/.local/bin may not be on PATH yet."""
        (tmp_path / "gptme").touch()
        monkeypatch.setattr("sys.executable", str(tmp_path / "python"))
        monkeypatch.setenv("PATH", "/nonexistent")
        assert service_path("/usr/bin").split(":") == [
            "/nonexistent",
            "/usr/bin",
            str(tmp_path),
        ]

    def test_install_with_env(self, manager, tmp_path):
        """Test that install includes environment variables."""
        workspace = tmp_path / "my-agent"
        workspace.mkdir()

        with patch.object(
            manager, "_run_systemctl", return_value=MagicMock(returncode=0)
        ):
            manager.install("test", workspace, env={"API_KEY": "secret"})

        service_content = manager._service_path("test").read_text()
        assert "Environment=API_KEY=secret" in service_content

    @pytest.mark.parametrize("failing", ["daemon-reload", "enable", "start"])
    def test_install_fails_when_systemctl_fails(
        self, manager, tmp_path, caplog, failing
    ):
        """An agent whose timer isn't running must not be reported as installed."""

        def mock_systemctl(*args):
            if args[0] == failing:
                return MagicMock(returncode=1, stderr="Failed to connect to bus\n")
            return MagicMock(returncode=0)

        with patch.object(manager, "_run_systemctl", side_effect=mock_systemctl):
            result = manager.install("test", tmp_path, schedule="*:00/30")

        assert result is False
        assert "Failed to connect to bus" in caplog.text
        assert manager.list_agents() == []
        assert not manager._timer_path("test").exists()

    def test_failed_reinstall_keeps_the_agent_that_was_there(self, manager, tmp_path):
        """A failed change of schedule must not remove or change a working agent."""
        with patch.object(
            manager, "_run_systemctl", return_value=MagicMock(returncode=0)
        ):
            assert manager.install("test", tmp_path, schedule="*:00/30")
        paths = (manager._service_path("test"), manager._timer_path("test"))
        before = [path.read_text() for path in paths]

        with patch.object(
            manager,
            "_run_systemctl",
            return_value=MagicMock(returncode=1, stderr="Failed to connect to bus\n"),
        ) as systemctl:
            assert not manager.install("test", tmp_path / "other", schedule="*:00")

        assert [path.read_text() for path in paths] == before
        assert "disable" not in [call.args[0] for call in systemctl.call_args_list]

    @pytest.mark.parametrize("state", ["disabled", "enabled"])
    def test_failed_reinstall_keeps_a_paused_agent_paused(
        self, manager, tmp_path, state
    ):
        """If start fails after enable, a paused agent must not come back by itself."""
        with patch.object(
            manager, "_run_systemctl", return_value=MagicMock(returncode=0)
        ):
            assert manager.install("test", tmp_path, schedule="*:00/30")

        calls = []

        def mock_systemctl(*args):
            calls.append(args[0])
            return MagicMock(
                returncode=1 if args[0] == "start" else 0,
                stdout=f"{state}\n" if args[0] == "is-enabled" else "",
                stderr="",
            )

        with patch.object(manager, "_run_systemctl", side_effect=mock_systemctl):
            assert not manager.install("test", tmp_path, schedule="*:00")

        assert ("disable" in calls) == (state == "disabled")

    def test_start_enables_and_starts_timer(self, manager):
        """Test that start both enables and starts the timer."""
        calls = []

        def mock_systemctl(*args):
            calls.append(args)
            return MagicMock(returncode=0)

        with patch.object(manager, "_run_systemctl", side_effect=mock_systemctl):
            result = manager.start("test")

        assert result is True
        assert ("enable", "gptme-agent-test.timer") in calls
        assert ("start", "gptme-agent-test.timer") in calls

    def test_stop_disables_and_stops_timer(self, manager):
        """Test that stop both stops and disables the timer."""
        calls = []

        def mock_systemctl(*args):
            calls.append(args)
            return MagicMock(returncode=0)

        with patch.object(manager, "_run_systemctl", side_effect=mock_systemctl):
            result = manager.stop("test")

        assert result is True
        assert ("stop", "gptme-agent-test.timer") in calls
        assert ("disable", "gptme-agent-test.timer") in calls

    def test_run_starts_service_not_timer(self, manager):
        """Test that run starts the service directly (not the timer)."""
        calls = []

        def mock_systemctl(*args):
            calls.append(args)
            return MagicMock(returncode=0)

        with patch.object(manager, "_run_systemctl", side_effect=mock_systemctl):
            result = manager.run("test")

        assert result is True
        # Without --no-block, systemctl waits for the whole run and times out.
        assert ("start", "--no-block", "gptme-agent-test.service") in calls

    def test_launcher(self, manager):
        """The output of systemctl show, with a script from a drop-in."""
        shown = MagicMock(
            returncode=0,
            stdout="ExecStart={ path=/home/ann/ada/run cc.sh ; argv[]=/home/ann/ada/run"
            " cc.sh ; ignore_errors=no ; pid=0 ; code=(null) ; status=0/0 }\n"
            "WorkingDirectory=/home/ann/ada\n",
        )
        with patch.object(manager, "_run_systemctl", return_value=shown):
            assert manager.launcher("ada") == (
                Path("/home/ann/ada"),
                Path("/home/ann/ada/run cc.sh"),
            )

        unknown = MagicMock(returncode=0, stdout="WorkingDirectory=\n")
        with patch.object(manager, "_run_systemctl", return_value=unknown):
            assert manager.launcher("nobody") is None

    @pytest.mark.parametrize(
        ("state", "running"),
        [("activating", True), ("active", True), ("inactive", False)],
    )
    def test_status_of_a_oneshot_run(self, manager, state, running):
        """A oneshot service stays "activating" until its run is over."""
        shown = MagicMock(returncode=0, stdout=f"ActiveState={state}\nMainPID=0\n")
        with patch.object(manager, "_run_systemctl", return_value=shown):
            status = manager.status("test")

        assert status is not None
        assert status.running is running

    @pytest.mark.parametrize(
        ("service_end", "expected"),
        [("Sat 15:42", "Sat 15:42"), ("", "Fri 06:00")],
        ids=["run by hand", "after a reboot"],
    )
    def test_status_last_run(self, manager, service_end, expected):
        known = {
            "service": {"ExecMainExitTimestamp": service_end},
            "timer": {"LastTriggerUSec": "Fri 06:00"},
        }

        def show(command, unit, *args):
            """Like systemctl: says nothing about a property it doesn't know."""
            asked = args[0].removeprefix("--property=").split(",") if args else []
            props = known[unit.rsplit(".", 1)[1]]
            lines = [f"{key}={props[key]}" for key in asked if key in props]
            return MagicMock(returncode=0, stdout="\n".join(lines))

        with patch.object(manager, "_run_systemctl", side_effect=show):
            status = manager.status("test")

        assert status is not None
        assert status.last_run == expected

    def test_uninstall_removes_files(self, manager, tmp_path):
        """Test that uninstall removes service and timer files."""
        # Create fake files
        manager._service_path("test").write_text("[Unit]\n")
        manager._timer_path("test").write_text("[Unit]\n")

        with patch.object(
            manager, "_run_systemctl", return_value=MagicMock(returncode=0)
        ):
            result = manager.uninstall("test")

        assert result is True
        assert not manager._service_path("test").exists()
        assert not manager._timer_path("test").exists()


class TestSystemdUnknownAgent:
    def test_status_is_none(self, tmp_path, monkeypatch):
        """systemctl show succeeds for a unit that doesn't exist."""
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        manager = SystemdManager()
        answer = subprocess.CompletedProcess(
            [], 0, stdout="LoadState=not-found\nActiveState=inactive\nMainPID=0\n"
        )
        monkeypatch.setattr(manager, "_run_systemctl", lambda *args: answer)
        assert manager.status("nosuch") is None


class TestLaunchdManager:
    """Tests for LaunchdManager."""

    @pytest.fixture
    def manager(self, tmp_path):
        """Create a LaunchdManager with temporary directory."""
        manager = LaunchdManager()
        manager.agents_dir = tmp_path / "LaunchAgents"
        manager.agents_dir.mkdir(parents=True)
        manager.logs_dir = tmp_path / "Logs" / "gptme"
        manager.logs_dir.mkdir(parents=True)
        return manager

    def test_plist_path(self, manager):
        """Test plist path generation."""
        path = manager._plist_path("test")
        assert path.name == "org.gptme.agent.test.plist"

    def test_label(self, manager):
        """Test label generation."""
        assert manager._label("test") == "org.gptme.agent.test"

    def test_list_agents_empty(self, manager):
        """Test listing agents when none installed."""
        agents = manager.list_agents()
        assert agents == []

    def test_list_agents_with_plists(self, manager):
        """Test listing agents with installed plists."""
        # Create fake plist files
        (manager.agents_dir / "org.gptme.agent.alice.plist").touch()
        (manager.agents_dir / "org.gptme.agent.bob.plist").touch()
        (manager.agents_dir / "other.plist").touch()

        agents = manager.list_agents()
        assert set(agents) == {"alice", "bob"}

    def test_install_creates_valid_plist(self, manager, tmp_path):
        """Test that install creates a valid plist file."""
        workspace = tmp_path / "my-agent"
        workspace.mkdir()

        with (
            patch.object(
                manager, "_run_launchctl", return_value=MagicMock(returncode=0)
            ),
            patch.object(manager, "_is_loaded", return_value=False),
        ):
            result = manager.install("test", workspace, schedule="*:00/30")

        assert result is True
        plist_path = manager._plist_path("test")
        assert plist_path.exists()

        # Verify it's valid XML that plistlib can parse
        plist = plistlib.loads(plist_path.read_bytes())
        assert plist["Label"] == "org.gptme.agent.test"
        assert plist["StartInterval"] == 1800

    def test_agent_finds_gptme_and_homebrew(self, manager, tmp_path, monkeypatch):
        """launchd's own PATH has neither ~/.local/bin nor /opt/homebrew/bin."""
        local_bin = tmp_path / ".local" / "bin"
        local_bin.mkdir(parents=True)
        (local_bin / "gptme").write_text("#!/bin/sh\n")
        (local_bin / "gptme").chmod(0o755)
        monkeypatch.setenv("PATH", os.pathsep.join(["relative", str(local_bin)]))
        with (
            patch.object(
                manager, "_run_launchctl", return_value=MagicMock(returncode=0)
            ),
            patch.object(manager, "_is_loaded", return_value=False),
        ):
            manager.install("test", tmp_path, schedule="*:00", env={"A": "b"})

        env = plistlib.loads(manager._plist_path("test").read_bytes())[
            "EnvironmentVariables"
        ]
        assert env["A"] == "b"
        dirs = env["PATH"].split(":")
        assert dirs[0] == str(local_bin)
        assert "relative" not in dirs
        assert {"/opt/homebrew/bin", "/usr/bin", "/bin"} <= set(dirs)

    def test_install_unloads_existing(self, manager, tmp_path):
        """Test that install unloads existing agent before reinstalling."""
        workspace = tmp_path / "my-agent"
        workspace.mkdir()
        calls = []

        def mock_launchctl(*args):
            calls.append(args)
            return MagicMock(returncode=0)

        with (
            patch.object(manager, "_run_launchctl", side_effect=mock_launchctl),
            patch.object(manager, "_is_loaded", return_value=True),
        ):
            manager.install("test", workspace)

        # Should unload before loading
        unload_calls = [c for c in calls if c[0] == "unload"]
        load_calls = [c for c in calls if c[0] == "load"]
        assert len(unload_calls) == 1
        assert len(load_calls) == 1

    def test_start_when_already_loaded(self, manager, tmp_path):
        """Test that start returns True when already loaded."""
        # Create a plist file
        plist_path = manager._plist_path("test")
        plist_path.write_bytes(plistlib.dumps({"Label": "org.gptme.agent.test"}))

        with patch.object(manager, "_is_loaded", return_value=True):
            result = manager.start("test")

        assert result is True

    def test_start_loads_plist(self, manager, tmp_path):
        """Test that start loads the plist when not loaded."""
        plist_path = manager._plist_path("test")
        plist_path.write_bytes(plistlib.dumps({"Label": "org.gptme.agent.test"}))

        with (
            patch.object(manager, "_is_loaded", return_value=False),
            patch.object(
                manager, "_run_launchctl", return_value=MagicMock(returncode=0)
            ) as mock_ctl,
        ):
            result = manager.start("test")

        assert result is True
        mock_ctl.assert_called_once_with("load", str(plist_path))

    def test_start_fails_without_plist(self, manager):
        """Test that start fails if plist doesn't exist."""
        result = manager.start("nonexistent")
        assert result is False

    def test_stop_when_already_unloaded(self, manager, tmp_path):
        """Test that stop returns True when already unloaded."""
        plist_path = manager._plist_path("test")
        plist_path.write_bytes(plistlib.dumps({"Label": "org.gptme.agent.test"}))

        with patch.object(manager, "_is_loaded", return_value=False):
            result = manager.stop("test")

        assert result is True

    def test_stop_unloads_plist(self, manager, tmp_path):
        """Test that stop unloads the plist when loaded."""
        plist_path = manager._plist_path("test")
        plist_path.write_bytes(plistlib.dumps({"Label": "org.gptme.agent.test"}))

        with (
            patch.object(manager, "_is_loaded", return_value=True),
            patch.object(
                manager, "_run_launchctl", return_value=MagicMock(returncode=0)
            ) as mock_ctl,
        ):
            result = manager.stop("test")

        assert result is True
        mock_ctl.assert_called_once_with("unload", str(plist_path))

    def test_run_ensures_loaded_first(self, manager, tmp_path):
        """Test that run loads the plist before starting."""
        plist_path = manager._plist_path("test")
        plist_path.write_bytes(plistlib.dumps({"Label": "org.gptme.agent.test"}))
        calls = []

        def mock_launchctl(*args):
            calls.append(args)
            return MagicMock(returncode=0)

        with (
            patch.object(manager, "_is_loaded", return_value=False),
            patch.object(manager, "_run_launchctl", side_effect=mock_launchctl),
        ):
            result = manager.run("test")

        assert result is True
        # Should load first, then start
        assert ("load", str(plist_path)) in calls
        assert ("start", "org.gptme.agent.test") in calls

    def test_run_fails_without_plist(self, manager):
        """Test that run fails if plist doesn't exist."""
        with patch.object(manager, "_is_loaded", return_value=False):
            result = manager.run("nonexistent")

        assert result is False

    def test_launcher(self, manager, tmp_path):
        with patch.object(
            manager, "_run_launchctl", return_value=MagicMock(returncode=0)
        ):
            manager.install("ada", tmp_path)

        script = tmp_path / "scripts/runs/autonomous/autonomous-run.sh"
        assert manager.launcher("ada") == (tmp_path.resolve(), script.resolve())
        assert manager.launcher("nobody") is None

    def test_uninstall_removes_plist(self, manager, tmp_path):
        """Test that uninstall removes the plist file."""
        plist_path = manager._plist_path("test")
        plist_path.write_bytes(plistlib.dumps({"Label": "org.gptme.agent.test"}))

        with (
            patch.object(manager, "_is_loaded", return_value=True),
            patch.object(
                manager, "_run_launchctl", return_value=MagicMock(returncode=0)
            ),
        ):
            result = manager.uninstall("test")

        assert result is True
        assert not plist_path.exists()

    def test_status_not_installed(self, manager):
        """Test status for agent with no plist."""
        result = manager.status("nonexistent")
        assert result is None

    def test_status_installed_not_loaded(self, manager, tmp_path):
        """Test status for agent with plist but not loaded."""
        plist_path = manager._plist_path("test")
        plist_path.write_bytes(plistlib.dumps({"Label": "org.gptme.agent.test"}))

        mock_result = MagicMock(returncode=1, stdout="")
        with patch.object(manager, "_run_launchctl", return_value=mock_result):
            result = manager.status("test")

        assert result is not None
        assert result.name == "test"
        assert result.running is False
        assert result.enabled is False

    @pytest.mark.parametrize("status", [-1, 127])
    def test_status_with_an_exit_status_that_is_no_wait_status(self, manager, status):
        """It is shown as it is, instead of crashing."""
        plist_path = manager._plist_path("test")
        plist_path.write_bytes(plistlib.dumps({"Label": "org.gptme.agent.test"}))
        stdout = f'{{\n\t"LastExitStatus" = {status};\n}};\n'
        mock_result = MagicMock(returncode=0, stdout=stdout)
        with patch.object(manager, "_run_launchctl", return_value=mock_result):
            result = manager.status("test")
        assert result is not None
        assert result.exit_code == status

    def test_status_running(self, manager, tmp_path):
        """Test status for running agent."""
        plist_path = manager._plist_path("test")
        plist_path.write_bytes(plistlib.dumps({"Label": "org.gptme.agent.test"}))

        stdout = """{
\t"StandardOutPath" = "/Users/ann/Library/Logs/gptme/agent-test.log";
\t"LimitLoadToSessionType" = "Aqua";
\t"Label" = "org.gptme.agent.test";
\t"OnDemand" = true;
\t"LastExitStatus" = 768;
\t"PID" = 1234;
\t"ProgramArguments" = (
\t\t"/Users/ann/agent/scripts/runs/autonomous/autonomous-run.sh";
\t);
};
"""
        mock_result = MagicMock(returncode=0, stdout=stdout)
        with patch.object(manager, "_run_launchctl", return_value=mock_result):
            result = manager.status("test")

        assert result is not None
        assert result.running is True
        assert result.pid == 1234
        assert result.exit_code == 3
        assert result.enabled is True

    def test_logs_missing_file(self, manager):
        """Test logs when log file doesn't exist."""
        result = manager.logs("nonexistent")
        assert "No logs found" in result

    def test_logs_reads_file(self, manager, tmp_path):
        """Test logs reads from log file."""
        log_path = manager._log_path("test")
        log_path.write_text("line1\nline2\nline3\n")

        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(stdout="line1\nline2\nline3\n")
            result = manager.logs("test", lines=50)

        assert result == "line1\nline2\nline3\n"


class TestCLI:
    """Tests for CLI commands."""

    @pytest.fixture
    def runner(self):
        """Create a CLI runner."""
        return CliRunner()

    def test_help(self, runner):
        """Test --help option."""
        result = runner.invoke(main, ["--help"])
        assert result.exit_code == 0
        assert "Manage gptme autonomous agents" in result.output

    def test_status_help(self, runner):
        """Test status command help."""
        result = runner.invoke(main, ["status", "--help"])
        assert result.exit_code == 0
        assert "Show status of agent(s)" in result.output

    def test_scan_help(self, runner):
        """Test scan command help."""
        result = runner.invoke(main, ["scan", "--help"])
        assert result.exit_code == 0
        assert "live agent processes" in result.output
        # Must clarify scan is about live processes, NOT persistent identities/workspaces
        assert "NOT about persistent agents" in result.output

    def test_create_help(self, runner):
        """Test create command help."""
        result = runner.invoke(main, ["create", "--help"])
        assert result.exit_code == 0
        assert "Create a new persistent agent workspace" in result.output
        # Must reference gptme-agent-template with URL
        assert "gptme-agent-template" in result.output
        assert "github.com/gptme/gptme-agent-template" in result.output
        # Must cross-reference the lightweight alternative
        assert "gptme service init" in result.output

    def test_install_help(self, runner):
        """Test install command help."""
        result = runner.invoke(main, ["install", "--help"])
        assert result.exit_code == 0
        assert "Install agent services" in result.output

    def test_logs_help(self, runner):
        """Test logs command help."""
        result = runner.invoke(main, ["logs", "--help"])
        assert result.exit_code == 0
        assert "View agent logs" in result.output

    def test_create_creates_workspace(self, runner, tmp_path):
        """Test create command creates workspace structure (minimal mode)."""
        workspace = tmp_path / "test-agent"

        # Use --no-template to test minimal create without network dependency
        result = runner.invoke(main, ["create", "--no-template", str(workspace)])
        assert result.exit_code == 0, f"Create failed: {result.output}"
        assert "Workspace created" in result.output

        # Verify structure created
        assert workspace.exists()
        assert (workspace / "journal").is_dir()
        assert (workspace / "tasks").is_dir()
        assert (workspace / "knowledge").is_dir()
        assert (workspace / "lessons").is_dir()  # Also created in minimal mode
        assert (workspace / "people").is_dir()  # Also created in minimal mode
        assert (workspace / "gptme.toml").is_file()
        assert (workspace / "README.md").is_file()
        assert (
            workspace / "scripts" / "runs" / "autonomous" / "autonomous-run.sh"
        ).is_file()

    @pytest.mark.slow
    @pytest.mark.timeout(
        240
    )  # clones from GitHub + submodules; 120s was too tight in CI
    @pytest.mark.skipif(
        os.environ.get("GITHUB_EVENT_NAME") in ("pull_request", "merge_group"),
        reason="needs github.com; required checks must not (runs nightly)",
    )
    def test_create_template_mode_e2e(self, runner, tmp_path, monkeypatch):
        """Test full `gptme-agent create` using the real gptme-agent-template repo.

        This exercises the actual critical path: clone real template, run real
        fork.sh, verify real workspace structure and name substitution.
        Marked slow because it clones from GitHub.
        ``test_create_workspace_leaves_no_clone_behind`` covers a local template.
        """
        # Set git identity for CI environments where it's not configured
        monkeypatch.setenv("GIT_AUTHOR_NAME", "Test")
        monkeypatch.setenv("GIT_AUTHOR_EMAIL", "test@test.com")
        monkeypatch.setenv("GIT_COMMITTER_NAME", "Test")
        monkeypatch.setenv("GIT_COMMITTER_EMAIL", "test@test.com")
        # fork.sh links the agent's memory into ~/.claude/projects
        home = tmp_path / "home"
        home.mkdir()
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)

        workspace = tmp_path / "test-agent-e2e"
        # an exported CLAUDE_HOME would get the memory link of fork.sh
        monkeypatch.delenv("CLAUDE_HOME", raising=False)
        result = runner.invoke(
            main,
            [
                "create",
                str(workspace),
                "--name",
                "test-agent-e2e",
            ],
        )

        assert result.exit_code == 0, f"Create failed: {result.output}"
        assert "Template cloned and customized" in result.output
        assert "Workspace created" in result.output

        # Verify workspace exists and has core structure from the real template
        assert workspace.exists()
        assert (workspace / "gptme.toml").is_file()
        assert (workspace / "README.md").is_file()
        assert (workspace / "ABOUT.md").is_file()
        assert (workspace / "ARCHITECTURE.md").is_file()
        assert (workspace / "TASKS.md").is_file()
        assert (workspace / "journal").is_dir()
        assert (workspace / "tasks").is_dir()
        assert (workspace / "knowledge").is_dir()
        assert (workspace / "lessons").is_dir()
        assert (workspace / "people").is_dir()
        assert (
            workspace / "scripts" / "runs" / "autonomous" / "autonomous-run.sh"
        ).is_file()

        # Verify agent name substitution worked
        gptme_toml = (workspace / "gptme.toml").read_text()
        assert 'name = "test-agent-e2e"' in gptme_toml
        # Template placeholder should be replaced
        assert "gptme-agent" not in gptme_toml

        # Verify it's a git repo with clean history
        git_result = subprocess.run(
            ["git", "log", "--oneline"],
            cwd=workspace,
            capture_output=True,
            text=True,
            check=False,
        )
        assert git_result.returncode == 0
        # Should have at least one commit (the fork init commit)
        assert len(git_result.stdout.strip().splitlines()) >= 1

    def test_list_no_agents(self, runner):
        """Test list command with no agents."""
        with patch("gptme.agent.cli.get_service_manager") as mock_get:
            mock_manager = mock_get.return_value
            mock_manager.list_agents.return_value = []

            result = runner.invoke(main, ["list"])
            assert result.exit_code == 0
            assert "No agents installed" in result.output

    def test_scan_shows_active_agents(self, runner, monkeypatch):
        """Test scan command exposes the shared live-agent scanner."""
        agent = _make_scanned_agent()
        monkeypatch.setattr(
            "gptme.hooks.workspace_agents.scan_agents", lambda **_: [agent]
        )

        result = runner.invoke(main, ["scan"])

        assert result.exit_code == 0
        assert "claude-code" in result.output
        assert "1234" in result.output

    def test_uninstall_help(self, runner):
        """Test uninstall command help."""
        result = runner.invoke(main, ["uninstall", "--help"])
        assert result.exit_code == 0
        assert "Uninstall an agent's services" in result.output

    def test_status_shows_detected_workspaces(self, runner, tmp_path):
        """Test that status --all shows detected workspaces."""
        # Create a fake workspace
        workspace = tmp_path / "test-agent"
        workspace.mkdir()
        (workspace / "gptme.toml").write_text('[agent]\nname = "test-agent"\n')

        with (
            patch("gptme.agent.cli.get_service_manager") as mock_get,
            patch("gptme.agent.cli.detect_workspaces") as mock_detect,
        ):
            mock_manager = mock_get.return_value
            mock_manager.list_agents.return_value = []

            mock_detect.return_value = [
                DetectedWorkspace(path=workspace, name="test-agent", installed=False)
            ]

            result = runner.invoke(main, ["status", "--all"])
            assert result.exit_code == 0
            assert "test-agent" in result.output
            assert "Detected workspaces" in result.output

    def test_status_specific_agent_not_installed(self, runner, tmp_path):
        """Test status for specific agent that is detected but not installed."""
        workspace = tmp_path / "my-agent"
        workspace.mkdir()
        (workspace / "gptme.toml").write_text('[agent]\nname = "my-agent"\n')

        with (
            patch("gptme.agent.cli.get_service_manager") as mock_get,
            patch("gptme.agent.cli.detect_workspaces") as mock_detect,
        ):
            mock_manager = mock_get.return_value
            mock_manager.list_agents.return_value = []
            mock_manager.status.return_value = None

            mock_detect.return_value = [
                DetectedWorkspace(path=workspace, name="my-agent", installed=False)
            ]

            result = runner.invoke(main, ["status", "my-agent"])
            assert result.exit_code == 0
            assert "my-agent" in result.output
            assert "To install:" in result.output

    def test_uninstall_agent(self, runner):
        """Test uninstall command calls service manager."""
        with patch("gptme.agent.cli.get_service_manager") as mock_get:
            mock_manager = mock_get.return_value
            mock_manager.uninstall.return_value = True

            result = runner.invoke(main, ["uninstall", "test-agent", "--yes"])
            assert result.exit_code == 0
            assert "uninstalled" in result.output
            mock_manager.uninstall.assert_called_once_with("test-agent")

    def test_uninstall_agent_fails(self, runner):
        """Test uninstall command handles failure."""
        with patch("gptme.agent.cli.get_service_manager") as mock_get:
            mock_manager = mock_get.return_value
            mock_manager.uninstall.return_value = False

            result = runner.invoke(main, ["uninstall", "test-agent", "--yes"])
            assert result.exit_code == 1
            assert "Failed to uninstall" in result.output

    def test_uninstall_unknown_agent_says_so(self, runner):
        """A mistyped name must not look like the agent is gone."""
        with patch("gptme.agent.cli.get_service_manager") as mock_get:
            mock_manager = mock_get.return_value
            mock_manager.status.return_value = None
            mock_manager.list_agents.return_value = ["bob"]

            result = runner.invoke(main, ["uninstall", "bbo", "--yes"])
        assert result.exit_code == 1
        assert "No agent 'bbo' is installed" in result.output
        mock_manager.uninstall.assert_not_called()

    @staticmethod
    def _workspace(path: Path) -> Path:
        script = path / "scripts/runs/autonomous/autonomous-run.sh"
        script.parent.mkdir(parents=True)
        script.touch()
        return path

    def test_install_keeps_another_workspace_s_agent(self, runner, tmp_path):
        """Two folders called "agent": the second must not replace the first."""
        first = self._workspace(tmp_path / "one" / "agent")
        second = self._workspace(tmp_path / "two" / "agent")
        with patch("gptme.agent.cli.get_service_manager") as mock_get:
            mock_manager = mock_get.return_value
            mock_manager.launcher.return_value = (first, first / "run.sh")

            result = runner.invoke(main, ["install", "-w", str(second)])
            assert result.exit_code == 1
            assert "already installed for another workspace" in result.output
            assert str(first) in result.output
            mock_manager.install.assert_not_called()

            # The same workspace again (a new schedule), or one that was moved
            assert runner.invoke(main, ["install", "-w", str(first)]).exit_code == 0
            first.rename(tmp_path / "moved")
            assert runner.invoke(main, ["install", "-w", str(second)]).exit_code == 0

    @pytest.mark.parametrize(
        ("manager", "name", "ok"),
        [
            ("systemd", "a/b", False),
            ("systemd", "My Helper", False),
            ("systemd", "my.helper_2-x", True),
            ("launchd", "a/b", False),
            ("launchd", "My Helper", True),
        ],
    )
    def test_install_refuses_a_name_no_service_can_have(
        self, runner, tmp_path, manager, name, ok
    ):
        workspace = self._workspace(tmp_path / "ws")
        with (
            patch("gptme.agent.cli.get_service_manager") as mock_get,
            patch("gptme.agent.cli.detect_service_manager", return_value=manager),
        ):
            mock_get.return_value.launcher.return_value = None
            result = runner.invoke(main, ["install", "-w", str(workspace), "-n", name])
        assert (result.exit_code == 0) is ok
        assert mock_get.return_value.install.called is ok
        assert ("--name" in result.output) is not ok

    def test_install_detects_existing_workspace(self, runner, tmp_path):
        """Test install command validates workspace has run script."""
        workspace = tmp_path / "incomplete-agent"
        workspace.mkdir()
        (workspace / "gptme.toml").write_text('[agent]\nname = "incomplete"\n')
        # No scripts/runs/autonomous/autonomous-run.sh

        result = runner.invoke(
            main, ["install", "--workspace", str(workspace)], catch_exceptions=False
        )
        assert result.exit_code == 1
        assert "No autonomous run script found" in result.output


class TestRunCommand:
    """`gptme-agent run` tells what became of the run."""

    @pytest.fixture
    def invoke(self, tmp_path, monkeypatch):
        """Run the command against an agent whose launcher does `on_start`."""
        monkeypatch.setattr("gptme.agent.cli.RUN_WATCH_SECONDS", 0.8)
        request = tmp_path / "state" / "run-requested"

        def _invoke(
            on_start, *, running=(False,), exit_code=None, started=True, start_seconds=1
        ):
            states = list(running)

            def status(name):
                now = states.pop(0) if len(states) > 1 else states[0]
                if now is None:
                    return None
                return ServiceStatus(
                    name=name, running=now, enabled=True, exit_code=exit_code
                )

            def run(name):
                on_start(request)
                return started

            manager = MagicMock(start_seconds=start_seconds)
            manager.status.side_effect = status
            manager.run.side_effect = run
            manager.launcher.return_value = (tmp_path, tmp_path / "launcher.sh")
            manager.logs.return_value = "the last log line\n"
            with patch("gptme.agent.cli.get_service_manager", return_value=manager):
                result = CliRunner().invoke(main, ["run", "ada"])
            assert not request.exists(), "a later scheduled run would take it"
            return result, manager

        return _invoke

    def test_running(self, invoke):
        result, _ = invoke(lambda request: request.unlink(), running=(False, True))
        assert result.exit_code == 0
        assert "is running" in result.output
        assert "--follow" in result.output
        assert "FORCE_SESSION" not in result.output

    def test_older_launcher_still_deciding(self, invoke):
        """Its checks can take longer than we watch, and then skip the run."""
        result, _ = invoke(lambda request: None, running=(False, True))
        assert result.exit_code == 0
        assert "can still end early" in result.output
        assert "FORCE_SESSION=1" in result.output

    def test_starts_late(self, invoke):
        """launchd delays a second start: that is no run that ended."""
        result, _ = invoke(
            lambda request: None,
            running=(False, False, False, True),
            exit_code=1,
            start_seconds=5,
        )
        assert result.exit_code == 0
        assert "is running" in result.output

    def test_no_answer(self, invoke):
        result, _ = invoke(lambda request: request.unlink(), running=(False, None))
        assert result.exit_code == 0
        assert "Run triggered" in result.output
        assert "is running" not in result.output

    def test_older_launcher_skips(self, invoke, tmp_path):
        """It ignores the request, finds nothing new and ends without an error."""
        result, _ = invoke(lambda request: None)
        assert result.exit_code == 0
        assert "already over" in result.output
        assert "the last log line" in result.output
        assert f"FORCE_SESSION=1 {tmp_path}/launcher.sh" in result.output

    def test_ends_at_once_though_requested(self, invoke):
        """FORCE_SESSION would change nothing here, so don't suggest it."""
        result, _ = invoke(lambda request: request.unlink())
        assert "the last log line" in result.output
        assert "FORCE_SESSION" not in result.output

    def test_fails_at_once(self, invoke):
        result, _ = invoke(lambda request: request.unlink(), exit_code=203)
        assert result.exit_code == 1
        assert "exit code 203" in result.output
        assert "the last log line" in result.output

    def test_service_does_not_start(self, invoke):
        result, _ = invoke(lambda request: None, started=False)
        assert result.exit_code == 1
        assert "Failed to trigger run" in result.output

    def test_already_running(self, invoke):
        result, manager = invoke(lambda request: None, running=(True,))
        assert result.exit_code == 0
        assert "already running" in result.output
        manager.run.assert_not_called()


class TestWorkspaceDetection:
    """Tests for workspace detection functions."""

    def test_is_agent_workspace_valid(self, tmp_path):
        """Test detection of valid agent workspace."""
        workspace = tmp_path / "agent"
        workspace.mkdir()
        (workspace / "gptme.toml").write_text('[agent]\nname = "test"\n')

        assert is_agent_workspace(workspace) is True

    def test_is_agent_workspace_no_config(self, tmp_path):
        """Test detection with missing config."""
        workspace = tmp_path / "agent"
        workspace.mkdir()

        assert is_agent_workspace(workspace) is False

    def test_is_agent_workspace_no_agent_section(self, tmp_path):
        """Test detection with config but no agent section."""
        workspace = tmp_path / "agent"
        workspace.mkdir()
        (workspace / "gptme.toml").write_text('files = ["README.md"]\n')

        assert is_agent_workspace(workspace) is False

    def test_get_workspace_name_valid(self, tmp_path):
        """Test getting name from valid workspace."""
        workspace = tmp_path / "agent"
        workspace.mkdir()
        (workspace / "gptme.toml").write_text('[agent]\nname = "bob"\n')

        assert get_workspace_name(workspace) == "bob"

    def test_get_workspace_name_invalid(self, tmp_path):
        """Test getting name from invalid workspace."""
        workspace = tmp_path / "agent"
        workspace.mkdir()

        assert get_workspace_name(workspace) is None

    def test_detect_workspaces_finds_agents(self, tmp_path):
        """Test that detect_workspaces finds agent directories."""
        # Create test workspaces
        agent1 = tmp_path / "agent1"
        agent1.mkdir()
        (agent1 / "gptme.toml").write_text('[agent]\nname = "agent1"\n')

        agent2 = tmp_path / "subdir" / "agent2"
        agent2.mkdir(parents=True)
        (agent2 / "gptme.toml").write_text('[agent]\nname = "agent2"\n')

        # Non-agent directory
        other = tmp_path / "other"
        other.mkdir()
        (other / "gptme.toml").write_text('files = ["README.md"]\n')

        # Detect
        workspaces = detect_workspaces(search_paths=[tmp_path])
        names = {ws.name for ws in workspaces}

        assert "agent1" in names
        # agent2 is nested deeper than 1 level from tmp_path
        # detect_workspaces only checks 1 level deep from search paths
        # But tmp_path/subdir is checked, so agent2 should be found
        assert "agent2" not in names  # It's 2 levels deep

    def test_detect_workspaces_marks_installed(self, tmp_path):
        """Test that installed agents are marked correctly."""
        agent = tmp_path / "my-agent"
        agent.mkdir()
        (agent / "gptme.toml").write_text('[agent]\nname = "my-agent"\n')

        # Detect with my-agent marked as installed
        workspaces = detect_workspaces(
            search_paths=[tmp_path], installed_agents=["my-agent"]
        )

        assert len(workspaces) == 1
        assert workspaces[0].name == "my-agent"
        assert workspaces[0].installed is True

    def test_detected_workspace_has_run_script(self, tmp_path):
        """Test has_run_script property."""
        workspace = tmp_path / "agent"
        workspace.mkdir()
        (workspace / "gptme.toml").write_text('[agent]\nname = "agent"\n')

        detected = DetectedWorkspace(path=workspace, name="agent", installed=False)
        assert detected.has_run_script is False

        # Add run script
        scripts_dir = workspace / "scripts" / "runs" / "autonomous"
        scripts_dir.mkdir(parents=True)
        (scripts_dir / "autonomous-run.sh").write_text("#!/bin/bash\n")

        assert detected.has_run_script is True

    def test_detect_workspaces_no_duplicates(self, tmp_path):
        """Test that same agent isn't detected twice from different paths."""
        agent = tmp_path / "agent"
        agent.mkdir()
        (agent / "gptme.toml").write_text('[agent]\nname = "unique-agent"\n')

        # Search same path twice
        workspaces = detect_workspaces(search_paths=[tmp_path, tmp_path])
        names = [ws.name for ws in workspaces]

        assert names.count("unique-agent") == 1


class TestResetGitHistory:
    """Tests for _reset_git_history function."""

    @staticmethod
    def _git(args, cwd):
        """Run git with hooks disabled (avoids global hook interference)."""
        import subprocess

        return subprocess.run(
            [
                "git",
                "-c",
                "core.hooksPath=/dev/null",
                "-c",
                "user.email=test@gptme.org",
                "-c",
                "user.name=gptme-test",
                *args,
            ],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
        )

    def test_replaces_existing_history(self, tmp_path):
        """Test that existing git history is replaced with a single commit."""
        workspace = tmp_path / "agent"
        workspace.mkdir()

        # Create a repo with multiple commits
        self._git(["init"], workspace)
        (workspace / "file1.txt").write_text("first")
        self._git(["add", "."], workspace)
        self._git(["commit", "-m", "first commit"], workspace)
        (workspace / "file2.txt").write_text("second")
        self._git(["add", "."], workspace)
        self._git(["commit", "-m", "second commit"], workspace)

        # Verify 2 commits exist
        result = self._git(["log", "--oneline"], workspace)
        assert len(result.stdout.strip().split("\n")) == 2

        # Reset history
        _reset_git_history(workspace, "test-agent")

        # Verify single commit with correct message
        result = self._git(["log", "--oneline"], workspace)
        lines = result.stdout.strip().split("\n")
        assert len(lines) == 1
        assert "initialize test-agent agent workspace" in lines[0]

        # Verify all files are still present
        assert (workspace / "file1.txt").exists()
        assert (workspace / "file2.txt").exists()

    def test_works_without_existing_git(self, tmp_path):
        """Test that it works on a directory without .git."""
        workspace = tmp_path / "agent"
        workspace.mkdir()
        (workspace / "file.txt").write_text("content")

        _reset_git_history(workspace, "new-agent")

        result = self._git(["log", "--oneline"], workspace)
        assert len(result.stdout.strip().split("\n")) == 1
        assert "initialize new-agent agent workspace" in result.stdout


class TestInitConversation:
    def test_writes_log_via_deferred_imports(self, tmp_path):
        """prompts/tools/logmanager load here, not at gptme.agent.cli import."""
        from gptme.dirs import get_logs_dir

        cid = init_conversation(tmp_path)
        logdir = get_logs_dir() / cid
        assert (logdir / "conversation.jsonl").is_file()
        assert (logdir / "config.toml").is_file()
