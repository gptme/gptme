"""
Service manager abstraction for agent management.

Provides a unified interface over systemd (Linux) and launchd (macOS)
for managing gptme agent services.
"""

import contextlib
import logging
import os
import platform
import plistlib
import re
import shutil
import subprocess
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from xml.parsers.expat import ExpatError

logger = logging.getLogger(__name__)

ServiceManagerType = Literal["systemd", "launchd", "none"]


@dataclass
class ServiceStatus:
    """Status of an agent service."""

    name: str
    running: bool
    enabled: bool
    pid: int | None = None
    uptime: str | None = None
    last_run: str | None = None
    next_run: str | None = None
    exit_code: int | None = None


def detect_service_manager() -> ServiceManagerType:
    """Detect the available service manager on the current system."""
    system = platform.system()

    if system == "Linux":
        # Check if systemd is available
        if Path("/run/systemd/system").exists():
            return "systemd"
    elif system == "Darwin":
        # macOS uses launchd
        return "launchd"

    return "none"


class ServiceManager(ABC):
    """Abstract base class for service managers."""

    # How long a run that was asked for may take to start.
    start_seconds = 1.0

    @abstractmethod
    def install(
        self,
        name: str,
        workspace: Path,
        schedule: str | None = None,
        env: dict[str, str] | None = None,
    ) -> bool:
        """Install agent service files."""
        ...

    @abstractmethod
    def uninstall(self, name: str) -> bool:
        """Remove agent service files."""
        ...

    @abstractmethod
    def start(self, name: str) -> bool:
        """Start the agent service."""
        ...

    @abstractmethod
    def stop(self, name: str) -> bool:
        """Stop the agent service."""
        ...

    @abstractmethod
    def restart(self, name: str) -> bool:
        """Restart the agent service."""
        ...

    @abstractmethod
    def run(self, name: str) -> bool:
        """Trigger an immediate one-time run of the agent."""
        ...

    @abstractmethod
    def launcher(self, name: str) -> tuple[Path, Path] | None:
        """The agent's workspace and the script its service starts."""
        ...

    @abstractmethod
    def status(self, name: str) -> ServiceStatus | None:
        """Get status of the agent service."""
        ...

    @abstractmethod
    def logs(self, name: str, lines: int = 50, follow: bool = False) -> str:
        """Get logs from the agent service."""
        ...

    @abstractmethod
    def list_agents(self) -> list[str]:
        """List all installed gptme agents."""
        ...


def service_path(*system_dirs: str) -> str:
    """PATH for a scheduled agent: the installing shell's, plus ``system_dirs``.

    launchd and a server's systemd user manager start agents without the user's
    shell setup, so ~/.local/bin, where uv and pipx put gptme, is not on their PATH.
    """
    on_path = shutil.which("gptme")
    own_bin = Path(sys.executable).parent
    dirs = [
        *os.environ.get("PATH", "").split(os.pathsep),
        *system_dirs,
        # Run by its full path, before the install directory is on PATH. Last, so
        # the Python in there doesn't replace the system's.
        *([str(own_bin)] if not on_path and (own_bin / "gptme").exists() else []),
    ]
    return ":".join(dict.fromkeys(d for d in dirs if os.path.isabs(d)))


def systemd_path_line() -> str:
    """The ``Environment=`` line that gives a systemd unit ``service_path()``."""
    path = service_path(
        "/usr/local/sbin",
        "/usr/local/bin",
        "/usr/sbin",
        "/usr/bin",
        "/sbin",
        "/bin",
        "/snap/bin",
    )
    # A directory with a line break in its name can't be written in a unit file
    path = ":".join(d for d in path.split(":") if d.isprintable())
    for char, escaped in (("\\", "\\\\"), ('"', '\\"'), ("%", "%%")):
        path = path.replace(char, escaped)
    return f'Environment="PATH={path}"'


def systemd_exec_path(path: str) -> str:
    """``path`` as the quoted program of an ``ExecStart=`` line.

    systemd splits the line at spaces and expands ``%`` itself. A ``$`` in the
    program name is left alone (``$$`` would name a folder with two).
    """
    for char, escaped in (("\\", "\\\\"), ('"', '\\"'), ("%", "%%")):
        path = path.replace(char, escaped)
    return f'"{path}"'


class SystemdManager(ServiceManager):
    """Systemd service manager for Linux."""

    def __init__(self):
        self.user_dir = Path.home() / ".config" / "systemd" / "user"
        self.user_dir.mkdir(parents=True, exist_ok=True)

    def _service_path(self, name: str) -> Path:
        return self.user_dir / f"gptme-agent-{name}.service"

    def _timer_path(self, name: str) -> Path:
        return self.user_dir / f"gptme-agent-{name}.timer"

    def _run_systemctl(self, *args: str) -> subprocess.CompletedProcess:
        """Run systemctl with user flag."""
        cmd = ["systemctl", "--user", *args]
        try:
            return subprocess.run(
                cmd, check=False, capture_output=True, text=True, timeout=30
            )
        except subprocess.TimeoutExpired:
            logger.warning(f"systemctl timed out: {' '.join(args)}")
            return subprocess.CompletedProcess(cmd, returncode=1, stdout="", stderr="")

    def install(
        self,
        name: str,
        workspace: Path,
        schedule: str | None = None,
        env: dict[str, str] | None = None,
    ) -> bool:
        """Install systemd service and timer files."""
        workspace = workspace.resolve()

        # Environment variables; a PATH in env comes later, so it wins
        env_lines = "\n".join(
            [
                systemd_path_line(),
                *(f"Environment={k}={v}" for k, v in (env or {}).items()),
            ]
        )

        # A trailing slash keeps whitespace or a backslash in the workspace name
        # away from the end of WorkingDirectory's line (trimmed or continued).
        # Service file content. The template's run script stops a session itself
        # after 50 minutes and records it; systemd must not kill it before that.
        service_content = f"""[Unit]
Description=gptme agent: {name}
After=network.target

[Service]
Type=oneshot
WorkingDirectory={str(workspace).replace("%", "%%")}/
ExecStart={systemd_exec_path(str(workspace / "scripts/runs/autonomous/autonomous-run.sh"))}
{env_lines}
TimeoutStartSec=3600

[Install]
WantedBy=default.target
"""

        # What is there now, to put back if systemd refuses the new files
        service_path = self._service_path(name)
        timer_path = self._timer_path(name)
        previous = {
            path: path.read_text(encoding="utf-8") if path.exists() else None
            for path in (service_path, timer_path)
        }
        # Only a clear answer counts: if systemd can't say, leave the timer alone.
        timer = f"gptme-agent-{name}.timer"
        was_disabled = previous[timer_path] is None or (
            self._run_systemctl("is-enabled", timer).stdout.strip() == "disabled"
        )

        # Write service file
        service_path.write_text(service_content, encoding="utf-8")
        logger.info(f"Created service file: {service_path}")

        # Timer file (if schedule provided)
        if schedule:
            timer_content = f"""[Unit]
Description=Timer for gptme agent: {name}

[Timer]
OnCalendar={schedule}
Persistent=true

[Install]
WantedBy=timers.target
"""
            timer_path.write_text(timer_content, encoding="utf-8")
            logger.info(f"Created timer file: {timer_path}")

        # Reload systemd, then enable and start the timer if there is a schedule.
        # Without a user session (su, containers, some SSH logins) every one of
        # these fails, and the agent would never run.
        commands: list[tuple[str, ...]] = [("daemon-reload",)]
        if schedule:
            commands += [
                ("enable", f"gptme-agent-{name}.timer"),
                ("start", f"gptme-agent-{name}.timer"),
            ]
        for command in commands:
            result = self._run_systemctl(*command)
            if result.returncode != 0:
                logger.error(
                    "systemctl --user %s failed: %s",
                    " ".join(command),
                    (result.stderr or "").strip() or f"exit code {result.returncode}",
                )
                self._undo_install(name, previous, was_disabled)
                return False
            if command == ("daemon-reload",) and self._is_rejected(name):
                logger.error(
                    "systemd can't run a script at this path: %s. A backslash, a "
                    "quote or a tab in a folder's name does that; rename the folder.",
                    workspace,
                )
                self._undo_install(name, previous, was_disabled)
                return False

        return True

    def _is_rejected(self, name: str) -> bool:
        """Whether systemd refuses the service file. The timer starts all the same."""
        shown = self._run_systemctl(
            "show", f"gptme-agent-{name}.service", "--property=LoadState"
        )
        return shown.stdout.strip() == "LoadState=bad-setting"

    def _undo_install(
        self, name: str, previous: dict[Path, str | None], was_disabled: bool
    ) -> None:
        """Put back the unit files, and a new or paused agent's disabled timer."""
        if was_disabled:
            self._run_systemctl("disable", f"gptme-agent-{name}.timer")
        for path, content in previous.items():
            if content is None:
                path.unlink(missing_ok=True)
            else:
                path.write_text(content, encoding="utf-8")
        self._run_systemctl("daemon-reload")

    def uninstall(self, name: str) -> bool:
        """Remove systemd service and timer files."""
        # Stop and disable
        self._run_systemctl("stop", f"gptme-agent-{name}.timer")
        self._run_systemctl("disable", f"gptme-agent-{name}.timer")
        self._run_systemctl("stop", f"gptme-agent-{name}.service")
        self._run_systemctl("disable", f"gptme-agent-{name}.service")

        # Remove files
        service_path = self._service_path(name)
        timer_path = self._timer_path(name)

        if service_path.exists():
            service_path.unlink()
        if timer_path.exists():
            timer_path.unlink()

        self._run_systemctl("daemon-reload")
        return True

    def start(self, name: str) -> bool:
        """Enable and start the agent timer (resume scheduled runs)."""
        self._run_systemctl("enable", f"gptme-agent-{name}.timer")
        result = self._run_systemctl("start", f"gptme-agent-{name}.timer")
        return result.returncode == 0

    def stop(self, name: str) -> bool:
        """Stop and disable the agent timer (pause scheduled runs)."""
        self._run_systemctl("stop", f"gptme-agent-{name}.timer")
        result = self._run_systemctl("disable", f"gptme-agent-{name}.timer")
        return result.returncode == 0

    def restart(self, name: str) -> bool:
        """Restart the agent timer."""
        self.stop(name)
        return self.start(name)

    def run(self, name: str) -> bool:
        """Trigger an immediate one-time run of the agent service."""
        # A oneshot service only counts as started when the whole run is over.
        result = self._run_systemctl(
            "start", "--no-block", f"gptme-agent-{name}.service"
        )
        return result.returncode == 0

    def launcher(self, name: str) -> tuple[Path, Path] | None:
        """Ask systemd, because a drop-in can name another script."""
        output = self._run_systemctl(
            "show",
            f"gptme-agent-{name}.service",
            "--property=WorkingDirectory,ExecStart",
        ).stdout
        workspace = re.search(r"^WorkingDirectory=(/.*)$", output, re.MULTILINE)
        script = re.search(r"^ExecStart=\{ path=(.*?) ; ", output, re.MULTILINE)
        if not workspace or not script:
            return None
        return Path(workspace[1]), Path(script[1])

    def status(self, name: str) -> ServiceStatus | None:
        """Get status of the agent service."""
        # Check service
        result = self._run_systemctl(
            "show",
            f"gptme-agent-{name}.service",
            "--property=LoadState,ActiveState,SubState,MainPID,"
            "ExecMainExitTimestamp,ExecMainStatus",
        )
        if result.returncode != 0:
            return None

        props = dict(
            line.split("=", 1)
            for line in result.stdout.strip().split("\n")
            if "=" in line
        )
        # `systemctl show` succeeds for a unit that doesn't exist, too
        if props.get("LoadState") == "not-found":
            return None

        # Check timer
        timer_result = self._run_systemctl(
            "show",
            f"gptme-agent-{name}.timer",
            "--property=ActiveState,NextElapseUSecRealtime,LastTriggerUSec",
        )
        timer_props = {}
        if timer_result.returncode == 0:
            timer_props = dict(
                line.split("=", 1)
                for line in timer_result.stdout.strip().split("\n")
                if "=" in line
            )

        # A oneshot service is "activating" for as long as it runs.
        running = props.get("ActiveState") in ("active", "activating")
        enabled = (
            self._run_systemctl("is-enabled", f"gptme-agent-{name}.timer").returncode
            == 0
        )

        return ServiceStatus(
            name=name,
            running=running,
            enabled=enabled,
            pid=int(props.get("MainPID", 0)) or None,
            # Runs by hand count too; only the timer's time survives a reboot
            last_run=props.get("ExecMainExitTimestamp")
            or timer_props.get("LastTriggerUSec"),
            next_run=timer_props.get("NextElapseUSecRealtime"),
            exit_code=int(props.get("ExecMainStatus", 0)) or None,
        )

    def logs(self, name: str, lines: int = 50, follow: bool = False) -> str:
        """Get logs from journalctl."""
        cmd = [
            "journalctl",
            "--user",
            "-u",
            f"gptme-agent-{name}.service",
            "-n",
            str(lines),
            "--no-pager",
            "-o",
            "cat",
        ]
        if follow:
            cmd.append("-f")
            # For follow mode, we need to exec
            os.execvp("journalctl", cmd)

        try:
            result = subprocess.run(
                cmd, check=False, capture_output=True, text=True, timeout=30
            )
        except subprocess.TimeoutExpired:
            return "Error: journalctl timed out"
        return result.stdout

    def list_agents(self) -> list[str]:
        """List all installed gptme agents."""
        agents = []
        for path in self.user_dir.glob("gptme-agent-*.service"):
            name = path.stem.replace("gptme-agent-", "")
            agents.append(name)
        return agents


def parse_schedule(schedule: str) -> dict:
    """Parse a systemd OnCalendar schedule string into launchd config.

    Supports common patterns:
    - ``*:00/30``     -> every 30 minutes (StartInterval)
    - ``*:00``        -> every hour on the hour (StartCalendarInterval)
    - ``*-*-* HH:MM`` -> daily at HH:MM
    - ``Mon *:00``    -> every hour on Mondays

    Returns a dict with either ``StartInterval`` (int seconds) or
    ``StartCalendarInterval`` (list of dicts).
    """
    schedule = schedule.strip()

    # Interval pattern: *:00/N or *:N/M  -> every N minutes
    m = re.match(r"^\*:\d+/(\d+)$", schedule)
    if m:
        interval_minutes = int(m.group(1))
        return {"StartInterval": interval_minutes * 60}

    # Hourly: *:00 or *:MM
    m = re.match(r"^\*:(\d+)$", schedule)
    if m:
        minute = int(m.group(1))
        return {"StartCalendarInterval": [{"Minute": minute}]}

    # Daily: *-*-* HH:MM
    m = re.match(r"^\*-\*-\*\s+(\d+):(\d+)$", schedule)
    if m:
        hour, minute = int(m.group(1)), int(m.group(2))
        return {"StartCalendarInterval": [{"Hour": hour, "Minute": minute}]}

    # Day of week: Mon/Tue/Wed/Thu/Fri/Sat/Sun HH:MM or *:MM
    day_map = {"mon": 1, "tue": 2, "wed": 3, "thu": 4, "fri": 5, "sat": 6, "sun": 0}
    m = re.match(r"^(\w+)\s+\*:(\d+)$", schedule, re.IGNORECASE)
    if m and m.group(1).lower() in day_map:
        weekday = day_map[m.group(1).lower()]
        minute = int(m.group(2))
        return {"StartCalendarInterval": [{"Weekday": weekday, "Minute": minute}]}

    m = re.match(r"^(\w+)\s+(\d+):(\d+)$", schedule, re.IGNORECASE)
    if m and m.group(1).lower() in day_map:
        weekday = day_map[m.group(1).lower()]
        hour, minute = int(m.group(2)), int(m.group(3))
        return {
            "StartCalendarInterval": [
                {"Weekday": weekday, "Hour": hour, "Minute": minute}
            ]
        }

    logger.warning(f"Unrecognized schedule format '{schedule}', defaulting to hourly")
    return {"StartCalendarInterval": [{"Minute": 0}]}


def launchd_path() -> str:
    """PATH for a launchd agent, which would get /usr/bin:/bin:/usr/sbin:/sbin."""
    return service_path(
        "/opt/homebrew/bin",
        "/usr/local/bin",
        "/usr/bin",
        "/bin",
        "/usr/sbin",
        "/sbin",
    )


def _build_launchd_plist(
    name: str,
    workspace: Path,
    log_path: Path,
    schedule: str | None = None,
    env: dict[str, str] | None = None,
) -> bytes:
    """Build a launchd plist as bytes using plistlib.

    Uses plistlib for safe XML generation (proper escaping of all values).
    """
    plist: dict = {
        "Label": f"org.gptme.agent.{name}",
        "ProgramArguments": [
            str(workspace / "scripts" / "runs" / "autonomous" / "autonomous-run.sh"),
        ],
        "WorkingDirectory": str(workspace),
        "StandardOutPath": str(log_path),
        "StandardErrorPath": str(log_path),
        "RunAtLoad": False,
    }

    if schedule:
        schedule_config = parse_schedule(schedule)
        if "StartInterval" in schedule_config:
            plist["StartInterval"] = schedule_config["StartInterval"]
        elif "StartCalendarInterval" in schedule_config:
            plist["StartCalendarInterval"] = schedule_config["StartCalendarInterval"]

    plist["EnvironmentVariables"] = {"PATH": launchd_path(), **(env or {})}

    return plistlib.dumps(plist, sort_keys=False)


class LaunchdManager(ServiceManager):
    """Launchd service manager for macOS."""

    # launchd leaves ten seconds between two starts of a job.
    start_seconds = 11.0

    def __init__(self):
        self.agents_dir = Path.home() / "Library" / "LaunchAgents"
        self.agents_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir = Path.home() / "Library" / "Logs" / "gptme"
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    def _label(self, name: str) -> str:
        return f"org.gptme.agent.{name}"

    def _plist_path(self, name: str) -> Path:
        return self.agents_dir / f"org.gptme.agent.{name}.plist"

    def _log_path(self, name: str) -> Path:
        return self.logs_dir / f"agent-{name}.log"

    def _run_launchctl(self, *args: str) -> subprocess.CompletedProcess:
        """Run launchctl command."""
        cmd = ["launchctl", *args]
        try:
            return subprocess.run(
                cmd, check=False, capture_output=True, text=True, timeout=30
            )
        except subprocess.TimeoutExpired:
            logger.warning(f"launchctl timed out: {' '.join(args)}")
            return subprocess.CompletedProcess(cmd, returncode=1, stdout="", stderr="")

    def _is_loaded(self, name: str) -> bool:
        """Check if the agent plist is currently loaded."""
        result = self._run_launchctl("list", self._label(name))
        return result.returncode == 0

    def _ensure_loaded(self, name: str) -> bool:
        """Ensure the agent plist is loaded. Returns False if plist doesn't exist."""
        if self._is_loaded(name):
            return True
        plist_path = self._plist_path(name)
        if not plist_path.exists():
            return False
        result = self._run_launchctl("load", str(plist_path))
        return result.returncode == 0

    def install(
        self,
        name: str,
        workspace: Path,
        schedule: str | None = None,
        env: dict[str, str] | None = None,
    ) -> bool:
        """Install launchd plist file."""
        workspace = workspace.resolve()
        log_path = self._log_path(name)

        # Unload existing if present (so we can overwrite)
        if self._is_loaded(name):
            self._run_launchctl("unload", str(self._plist_path(name)))

        # Build plist using plistlib for safe XML generation
        plist_bytes = _build_launchd_plist(
            name=name,
            workspace=workspace,
            log_path=log_path,
            schedule=schedule,
            env=env,
        )

        # Write plist file
        plist_path = self._plist_path(name)
        plist_path.write_bytes(plist_bytes)
        logger.info(f"Created plist file: {plist_path}")

        # Load the agent
        result = self._run_launchctl("load", str(plist_path))
        if result.returncode != 0:
            logger.error(f"Failed to load plist: {result.stderr}")
            return False

        return True

    def uninstall(self, name: str) -> bool:
        """Remove launchd plist file."""
        plist_path = self._plist_path(name)

        # Unload first
        if self._is_loaded(name):
            self._run_launchctl("unload", str(plist_path))

        # Remove file
        if plist_path.exists():
            plist_path.unlink()

        return True

    def start(self, name: str) -> bool:
        """Start the agent (load plist to enable scheduled runs)."""
        plist_path = self._plist_path(name)
        if not plist_path.exists():
            return False
        if self._is_loaded(name):
            # Already loaded/started
            return True
        result = self._run_launchctl("load", str(plist_path))
        return result.returncode == 0

    def stop(self, name: str) -> bool:
        """Stop the agent (unload plist to disable scheduled runs)."""
        plist_path = self._plist_path(name)
        if not plist_path.exists():
            return False
        if not self._is_loaded(name):
            # Already stopped
            return True
        result = self._run_launchctl("unload", str(plist_path))
        return result.returncode == 0

    def restart(self, name: str) -> bool:
        """Restart the agent (reload plist to pick up changes)."""
        self.stop(name)
        return self.start(name)

    def run(self, name: str) -> bool:
        """Trigger an immediate one-time run of the agent.

        Ensures the plist is loaded first, then kicks off an immediate run.
        """
        if not self._ensure_loaded(name):
            return False
        result = self._run_launchctl("start", self._label(name))
        return result.returncode == 0

    def launcher(self, name: str) -> tuple[Path, Path] | None:
        """Read both from the plist."""
        try:
            plist = plistlib.loads(self._plist_path(name).read_bytes())
            return Path(plist["WorkingDirectory"]), Path(plist["ProgramArguments"][0])
        except (OSError, ValueError, ExpatError, LookupError):
            return None

    def status(self, name: str) -> ServiceStatus | None:
        """Get status of the agent."""
        plist_path = self._plist_path(name)
        if not plist_path.exists():
            return None

        result = self._run_launchctl("list", self._label(name))
        if result.returncode != 0:
            return ServiceStatus(name=name, running=False, enabled=False)
        pid = None
        exit_code = None

        # `launchctl list LABEL` prints a dictionary, unlike the table of `list`:
        #     "LastExitStatus" = 256;
        #     "PID" = 1234;
        values = dict(re.findall(r'"(\w+)" = (-?\d+);', result.stdout))
        if "PID" in values:
            pid = int(values["PID"])
        if "LastExitStatus" in values:
            exit_code = int(values["LastExitStatus"])
            with contextlib.suppress(ValueError, OverflowError):  # not a wait status
                exit_code = os.waitstatus_to_exitcode(exit_code)

        return ServiceStatus(
            name=name,
            running=pid is not None and pid > 0,
            enabled=True,
            pid=pid,
            exit_code=exit_code,
        )

    def logs(self, name: str, lines: int = 50, follow: bool = False) -> str:
        """Get logs from log file."""
        log_path = self._log_path(name)

        if not log_path.exists():
            return f"No logs found at {log_path}"

        if follow:
            # For follow mode, exec tail
            os.execvp("tail", ["tail", "-f", str(log_path)])

        # Get last N lines
        try:
            result = subprocess.run(
                ["tail", "-n", str(lines), str(log_path)],
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
            )
        except subprocess.TimeoutExpired:
            return f"Error: reading logs timed out ({log_path})"
        return result.stdout

    def list_agents(self) -> list[str]:
        """List all installed gptme agents."""
        agents = []
        for path in self.agents_dir.glob("org.gptme.agent.*.plist"):
            name = path.stem.replace("org.gptme.agent.", "")
            agents.append(name)
        return agents


def get_service_manager() -> ServiceManager | None:
    """Get the appropriate service manager for the current system."""
    manager_type = detect_service_manager()

    if manager_type == "systemd":
        return SystemdManager()
    if manager_type == "launchd":
        return LaunchdManager()
    return None
