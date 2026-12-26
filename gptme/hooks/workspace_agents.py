"""Parallel agent awareness via process scanning.

Detects other agent instances (gptme, claude, codex, aider, goose, opencode,
amp, etc.) running in the same workspace by scanning processes and their CWDs. Warns the user on
session start if parallel agents are found.

No lock files — process-based detection is cleaner, richer, and self-healing:
  - No stale locks on crash/SIGKILL
  - Detects all agent runtimes, not just gptme
  - Extracts rich metadata (model, mode, branch, conversation ID)
  - Works cross-platform (Linux /proc, macOS ps+lsof)

See: https://github.com/gptme/gptme/issues/1505
See: https://github.com/gptme/gptme/issues/554
"""

from __future__ import annotations

import json
import logging
import os
import platform
import re
import shlex
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from ..dirs import (
    _claude_config_dir,
    _claude_project_dirname,
    claude_config_dir_rejected,
)
from ..hooks import HookType, StopPropagation, register_hook
from ..message import Message
from ..util.git_cmd import GIT_CMD

if TYPE_CHECKING:
    from collections.abc import Generator

    from ..logmanager import LogManager


logger = logging.getLogger(__name__)


# --- Supported agent runtimes ---
# Binary name → runtime key.  Add new runtimes here.
AGENT_BINARIES: dict[str, str] = {
    "claude": "claude-code",
    "codex": "codex",
    "gptme": "gptme",
    "aider": "aider",
    "goose": "goose",  # Block's open-source AI agent (Rust CLI)
    "goosed": "goose",  # goose backend/server process
    "opencode": "opencode",  # OpenCode terminal AI agent (Go CLI)
    "amp": "amp",  # Sourcegraph Amp coding agent (Node.js CLI)
    # Not yet: "cline", "continue", "cursor" (VS Code extensions / desktop apps, harder to detect)
}

# Fallback patterns for interpreter-wrapped invocations (e.g. ``python3 /path/to/gptme``).
# Matched against the program and the interpreter's script only (``_program_args``).
AGENT_CMDLINE_PATTERNS: list[tuple[str, str]] = [
    # Only the entry points that run an agent. ``gptme\b`` would also match every
    # ``gptme-*`` helper, e.g. the gptme-codegraph-mcp server gptme itself starts.
    (r"/bin/gptme-(tui|server|acp|eval(-swebench|-tbench)?)(\.exe)?(\s|$)", "gptme"),
    (r"/bin/claude\b", "claude-code"),
    (r"/bin/codex\b", "codex"),
    (r"/bin/aider\b", "aider"),
    (r"/bin/goose\b", "goose"),
    (r"/bin/goosed\b", "goose"),
    (r"/bin/opencode\b", "opencode"),
    (r"/bin/amp\b", "amp"),
]

# Exclude these even if they match a runtime binary (background services, wrappers).
EXCLUDE_CMDLINE_PATTERNS: list[str] = [
    r"\.claude/shell-snapshots/",  # CC's bash subprocesses
    r"server\.py\b",  # gptme-webui server.py
    r"twitter-loop",  # twitter automation loop
    r"discord_bot",  # discord bot
    r"^(/usr)?/bin/sh -c ",  # shell wrappers (child is the real agent)
    r"^(/usr)?/bin/timeout \d",  # timeout wrappers
    r"^(/usr)?/bin/tee\b",  # tee pipes alongside agents
]

# Staleness thresholds (seconds).
# Processes exceeding these with low CPU activity are flagged as potentially stale.
STALE_THRESHOLDS: dict[str | None, int | None] = {
    "autonomous": 7200,  # 2h
    "interactive": 86400,  # 24h
    "server": None,  # servers are expected to be long-running
    "unknown": 3600,  # 1h
}

# Minimum CPU ratio (cpu_time / uptime) to consider a process "active".
MIN_CPU_RATIO = 0.001  # 0.1%

_CLAUDE_SESSION_INDEX: dict[
    str,
    tuple[int, int, list[tuple[float, str, str | None]]],
] = {}
_CLAUDE_SESSION_MAX_DELTA_SECONDS = 15 * 60
_CLAUDE_SESSION_MIN_UNIQUENESS_SECONDS = 15
_CLAUDE_SESSION_SCAN_LIMIT = 256


# ---------------------------------------------------------------------------
#  Data model
# ---------------------------------------------------------------------------


@dataclass
class AgentInfo:
    """Metadata about a detected agent process."""

    pid: int
    runtime: str  # e.g. "claude-code", "gptme", "codex"
    cwd: str
    model: str | None = None
    mode: str | None = None  # "interactive", "autonomous", "server", "unknown"
    branch: str | None = None
    conversation_id: str | None = None
    log_dir: str | None = None
    cmdline_summary: str = ""
    uptime_seconds: int | None = None
    cpu_seconds: float | None = None
    process_state: str | None = None  # S=sleeping, R=running, T=stopped, Z=zombie
    memory_mb: float | None = None  # resident set size in MB
    stale: bool = False
    stale_reason: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
#  Cross-platform process introspection
# ---------------------------------------------------------------------------


def _split_windows_cmdline(raw_cmdline: str) -> list[str]:
    """Split a Windows command-line string into argv."""
    try:
        import ctypes

        shell32 = ctypes.WinDLL("shell32")  # type: ignore[attr-defined]
        shell32.CommandLineToArgvW.restype = ctypes.POINTER(ctypes.c_wchar_p)
        shell32.CommandLineToArgvW.argtypes = [
            ctypes.c_wchar_p,
            ctypes.POINTER(ctypes.c_int),
        ]
        kernel32 = ctypes.WinDLL("kernel32")  # type: ignore[attr-defined]

        argc = ctypes.c_int()
        argv = shell32.CommandLineToArgvW(raw_cmdline, ctypes.byref(argc))
        if not argv:
            raise OSError("CommandLineToArgvW returned null")
        try:
            return [argv[i] for i in range(argc.value)]
        finally:
            kernel32.LocalFree(argv)
    except (AttributeError, OSError, TypeError, ValueError):
        try:
            return shlex.split(raw_cmdline)
        except ValueError:
            return [raw_cmdline]


def _configure_windows_kernel32_process_functions(
    kernel32: Any, ctypes_module: Any, wintypes_module: Any
) -> None:
    """Set Win32 function signatures used for process handles."""
    kernel32.OpenProcess.argtypes = [
        wintypes_module.DWORD,
        wintypes_module.BOOL,
        wintypes_module.DWORD,
    ]
    kernel32.OpenProcess.restype = wintypes_module.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes_module.HANDLE]
    kernel32.CloseHandle.restype = wintypes_module.BOOL


def _get_windows_process_strings(pid: int) -> tuple[str | None, str | None]:
    """Return ``(cwd, command_line)`` for a Windows process."""
    try:
        import ctypes
        from ctypes import wintypes
    except ImportError:
        return None, None

    PROCESS_QUERY_INFORMATION = 0x0400
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    PROCESS_VM_READ = 0x0010
    process_query_access = (
        PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ,
        PROCESS_QUERY_INFORMATION | PROCESS_VM_READ,
    )

    class PROCESS_BASIC_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("Reserved1", ctypes.c_void_p),
            ("PebBaseAddress", ctypes.c_void_p),
            ("Reserved2_0", ctypes.c_void_p),
            ("Reserved2_1", ctypes.c_void_p),
            ("UniqueProcessId", ctypes.c_void_p),
            ("Reserved3", ctypes.c_void_p),
        ]

    class UNICODE_STRING(ctypes.Structure):
        _fields_ = [
            ("Length", wintypes.USHORT),
            ("MaximumLength", wintypes.USHORT),
            ("Buffer", ctypes.c_void_p),
        ]

    class CURDIR(ctypes.Structure):
        _fields_ = [
            ("DosPath", UNICODE_STRING),
            ("Handle", ctypes.c_void_p),
        ]

    class RTL_USER_PROCESS_PARAMETERS(ctypes.Structure):
        _fields_ = [
            ("MaximumLength", wintypes.ULONG),
            ("Length", wintypes.ULONG),
            ("Flags", wintypes.ULONG),
            ("DebugFlags", wintypes.ULONG),
            ("ConsoleHandle", ctypes.c_void_p),
            ("ConsoleFlags", wintypes.ULONG),
            ("StandardInput", ctypes.c_void_p),
            ("StandardOutput", ctypes.c_void_p),
            ("StandardError", ctypes.c_void_p),
            ("CurrentDirectory", CURDIR),
            ("DllPath", UNICODE_STRING),
            ("ImagePathName", UNICODE_STRING),
            ("CommandLine", UNICODE_STRING),
        ]

    class PEB(ctypes.Structure):
        _fields_ = [
            ("Reserved1", ctypes.c_ubyte * 2),
            ("BeingDebugged", ctypes.c_ubyte),
            ("Reserved2", ctypes.c_ubyte),
            ("Reserved3", ctypes.c_void_p * 2),
            ("Ldr", ctypes.c_void_p),
            ("ProcessParameters", ctypes.c_void_p),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    ntdll = ctypes.WinDLL("ntdll")  # type: ignore[attr-defined]
    _configure_windows_kernel32_process_functions(kernel32, ctypes, wintypes)

    handle = None
    for access in process_query_access:
        handle = kernel32.OpenProcess(access, False, pid)
        if handle:
            break
    if not handle:
        return None, None

    def _read_process_bytes(address: int, size: int) -> bytes | None:
        if not address or size <= 0:
            return None
        buffer = ctypes.create_string_buffer(size)
        bytes_read = ctypes.c_size_t()
        ok = kernel32.ReadProcessMemory(
            handle,
            ctypes.c_void_p(address),
            buffer,
            size,
            ctypes.byref(bytes_read),
        )
        if not ok:
            return None
        return buffer.raw[: bytes_read.value]

    def _read_process_struct(address: int, struct_type: type[Any]) -> Any | None:
        raw = _read_process_bytes(address, ctypes.sizeof(struct_type))
        if raw is None or len(raw) < ctypes.sizeof(struct_type):
            return None
        return struct_type.from_buffer_copy(raw)

    def _read_process_unicode(value: UNICODE_STRING) -> str | None:
        if not value.Buffer or value.Length == 0:
            return None
        raw = _read_process_bytes(int(value.Buffer), int(value.Length))
        if raw is None:
            return None
        return raw.decode("utf-16-le", errors="replace").rstrip("\x00")

    try:
        pbi = PROCESS_BASIC_INFORMATION()
        return_length = wintypes.ULONG()
        status = ntdll.NtQueryInformationProcess(
            handle,
            0,  # ProcessBasicInformation
            ctypes.byref(pbi),
            ctypes.sizeof(pbi),
            ctypes.byref(return_length),
        )
        if status != 0 or not pbi.PebBaseAddress:
            return None, None

        peb = cast(PEB | None, _read_process_struct(int(pbi.PebBaseAddress), PEB))
        if peb is None or not peb.ProcessParameters:
            return None, None

        proc_params = cast(
            RTL_USER_PROCESS_PARAMETERS | None,
            _read_process_struct(
                int(peb.ProcessParameters), RTL_USER_PROCESS_PARAMETERS
            ),
        )
        if proc_params is None:
            return None, None

        cwd = _read_process_unicode(proc_params.CurrentDirectory.DosPath)
        cmdline = _read_process_unicode(proc_params.CommandLine)
        return cwd, cmdline
    finally:
        kernel32.CloseHandle(handle)


def _get_windows_pids() -> list[int]:
    """Enumerate process IDs on Windows."""
    try:
        import ctypes
        from ctypes import wintypes
    except ImportError:
        return []

    psapi = ctypes.WinDLL("psapi")  # type: ignore[attr-defined]
    capacity = 1024

    while True:
        buffer = (wintypes.DWORD * capacity)()
        bytes_needed = wintypes.DWORD()
        ok = psapi.EnumProcesses(
            ctypes.byref(buffer),
            ctypes.sizeof(buffer),
            ctypes.byref(bytes_needed),
        )
        if not ok:
            return []
        count = bytes_needed.value // ctypes.sizeof(wintypes.DWORD)
        if count < capacity:
            return [pid for pid in buffer[:count] if pid]
        capacity *= 2


def _get_windows_process_timing(
    pid: int,
) -> tuple[int | None, float | None, str | None]:
    """Get Windows process uptime and CPU time."""
    try:
        import ctypes
        from ctypes import wintypes
    except ImportError:
        return None, None, None

    PROCESS_QUERY_INFORMATION = 0x0400
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    access = PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_QUERY_INFORMATION

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    _configure_windows_kernel32_process_functions(kernel32, ctypes, wintypes)
    handle = kernel32.OpenProcess(access, False, pid)
    if not handle:
        return None, None, None

    def _filetime_to_seconds(filetime: wintypes.FILETIME) -> float:
        ticks = (filetime.dwHighDateTime << 32) | filetime.dwLowDateTime
        return ticks / 10_000_000.0

    def _filetime_to_unix(filetime: wintypes.FILETIME) -> float:
        return _filetime_to_seconds(filetime) - 11_644_473_600.0

    try:
        creation = wintypes.FILETIME()
        exit_time = wintypes.FILETIME()
        kernel_time = wintypes.FILETIME()
        user_time = wintypes.FILETIME()
        ok = kernel32.GetProcessTimes(
            handle,
            ctypes.byref(creation),
            ctypes.byref(exit_time),
            ctypes.byref(kernel_time),
            ctypes.byref(user_time),
        )
        if not ok:
            return None, None, None

        creation_unix = _filetime_to_unix(creation)
        uptime = max(0, int(time.time() - creation_unix))
        cpu = _filetime_to_seconds(kernel_time) + _filetime_to_seconds(user_time)
        return uptime, cpu, None
    finally:
        kernel32.CloseHandle(handle)


def _get_windows_process_memory_mb(pid: int) -> float | None:
    """Get Windows process resident memory in MB."""
    try:
        import ctypes
        from ctypes import wintypes
    except ImportError:
        return None

    PROCESS_QUERY_INFORMATION = 0x0400
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    PROCESS_VM_READ = 0x0010
    access = (
        PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_QUERY_INFORMATION | PROCESS_VM_READ
    )

    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    psapi = ctypes.WinDLL("psapi")  # type: ignore[attr-defined]
    _configure_windows_kernel32_process_functions(kernel32, ctypes, wintypes)
    handle = kernel32.OpenProcess(access, False, pid)
    if not handle:
        return None

    try:
        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        ok = psapi.GetProcessMemoryInfo(
            handle,
            ctypes.byref(counters),
            counters.cb,
        )
        if not ok:
            return None
        return counters.WorkingSetSize / (1024.0 * 1024.0)
    finally:
        kernel32.CloseHandle(handle)


def _get_process_cwd(pid: int) -> str | None:
    """Get process CWD, cross-platform."""
    system = platform.system()
    if system == "Linux":
        try:
            return os.readlink(f"/proc/{pid}/cwd")
        except OSError:
            return None
    elif system == "Darwin":
        try:
            out = subprocess.check_output(
                ["lsof", "-a", "-p", str(pid), "-d", "cwd", "-Fn"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=10,
            )
            for line in out.splitlines():
                if line.startswith("n"):
                    return line[1:]
        except (
            subprocess.CalledProcessError,
            subprocess.TimeoutExpired,
            FileNotFoundError,
        ):
            return None
    elif system == "Windows":
        try:
            cwd, _ = _get_windows_process_strings(pid)
            return cwd
        except (AttributeError, OSError, TypeError, ValueError):
            return None
    return None


def _get_process_cwds(pids: list[int]) -> dict[int, str]:
    """Get CWDs for multiple processes, batched where supported.

    On macOS this issues a single ``lsof`` call for all PIDs instead of one
    per PID (~50ms each), which dominated session-start agent scans on
    machines with several agent processes running.
    """
    if not pids:
        return {}
    if platform.system() == "Darwin":
        try:
            # No check=True: lsof exits non-zero when any PID is gone but
            # still prints results for the live ones.
            proc = subprocess.run(
                ["lsof", "-a", "-p", ",".join(map(str, pids)), "-d", "cwd", "-Fpn"],
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=10,
            )
        except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
            return {}
        cwds: dict[int, str] = {}
        current: int | None = None
        for line in proc.stdout.splitlines():
            if line.startswith("p"):
                try:
                    current = int(line[1:])
                except ValueError:
                    current = None
            elif line.startswith("n") and current is not None:
                cwds[current] = line[1:]
        return cwds
    # Linux/Windows: per-PID paths are cheap (procfs) or already per-PID APIs.
    return {pid: cwd for pid in pids if (cwd := _get_process_cwd(pid))}


def _get_process_cmdline(pid: int) -> list[str]:
    """Get process command-line args, cross-platform."""
    system = platform.system()
    if system == "Linux":
        try:
            raw = Path(f"/proc/{pid}/cmdline").read_bytes()
            return [a for a in raw.decode("utf-8", errors="replace").split("\0") if a]
        except OSError:
            return []
    elif system == "Darwin":
        try:
            out = subprocess.check_output(
                ["ps", "-p", str(pid), "-o", "args="],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=10,
            ).strip()
            return _split_ps_args(out) if out else []
        except (
            subprocess.CalledProcessError,
            subprocess.TimeoutExpired,
            FileNotFoundError,
            ValueError,
        ):
            return []
    elif system == "Windows":
        try:
            _, raw_cmdline = _get_windows_process_strings(pid)
        except (AttributeError, OSError, TypeError, ValueError):
            return []
        if not raw_cmdline:
            return []
        return _split_windows_cmdline(raw_cmdline)
    return []


def _get_all_pids() -> list[int]:
    """Get all accessible PIDs, cross-platform."""
    system = platform.system()
    if system == "Linux":
        return [int(e) for e in os.listdir("/proc") if e.isdigit()]
    if system == "Darwin":
        try:
            out = subprocess.check_output(
                ["ps", "-eo", "pid="], stderr=subprocess.DEVNULL, text=True, timeout=10
            )
            return [int(line.strip()) for line in out.splitlines() if line.strip()]
        except (
            subprocess.CalledProcessError,
            subprocess.TimeoutExpired,
            FileNotFoundError,
        ):
            return []
    if system == "Windows":
        return _get_windows_pids()
    return []


def _split_ps_args(line: str) -> list[str]:
    """Split the arguments ``ps`` prints without quotes.

    Claude's desktop app on macOS runs from ``~/Library/Application Support/...``:
    a program path with spaces is put together again if that file exists.
    """
    args = shlex.split(line)
    if args and args[0].startswith("/") and not os.path.isfile(args[0]):
        for end in range(2, min(len(args), 6) + 1):
            if os.path.isfile(program := " ".join(args[:end])):
                args = [program, *args[end:]]
                break
    programs = _program_args(args)
    if len(programs) == 2 and programs[1].startswith("/"):
        start = args.index(programs[1], 1)
        if not os.path.isfile(args[start]):
            for end in range(start + 2, min(len(args), start + 6) + 1):
                if os.path.isfile(script := " ".join(args[start:end])):
                    args = [*args[:start], script, *args[end:]]
                    break
    return args


def _get_all_cmdlines() -> dict[int, list[str]] | None:
    """Get cmdlines for all processes in a single batched call, cross-platform.

    Returns a ``{pid: cmdline}`` mapping, or ``None`` if batching isn't
    supported on this platform (callers should then fall back to per-PID
    ``_get_process_cmdline``).

    This avoids spawning one ``ps`` subprocess per PID on macOS, which made
    the workspace-agents scan take 10+ seconds on busy machines.
    """
    system = platform.system()
    if system == "Linux":
        cmdlines: dict[int, list[str]] = {}
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            args = _get_process_cmdline(int(entry))
            if args:
                cmdlines[int(entry)] = args
        return cmdlines
    if system == "Darwin":
        try:
            out = subprocess.check_output(
                ["ps", "-eo", "pid=,args="],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=10,
            )
        except (
            subprocess.CalledProcessError,
            subprocess.TimeoutExpired,
            FileNotFoundError,
        ):
            return None
        result: dict[int, list[str]] = {}
        for line in out.splitlines():
            line = line.strip()
            if not line:
                continue
            pid_str, sep, args_str = line.partition(" ")
            if not sep or not pid_str.isdigit():
                continue
            try:
                args = _split_ps_args(args_str)
            except ValueError:
                args = [args_str]
            if args:
                result[int(pid_str)] = args
        return result
    # Windows: no cheap batch path; fall back to per-PID.
    return None


def _get_process_timing(pid: int) -> tuple[int | None, float | None, str | None]:
    """Get process uptime, CPU time, and state.

    Returns:
        (uptime_seconds, cpu_seconds, state_char)
    """

    system = platform.system()
    if system == "Linux":
        try:
            stat_raw = Path(f"/proc/{pid}/stat").read_text(
                encoding="utf-8", errors="replace"
            )
            # Parse /proc/pid/stat — comm (field 2) can contain spaces/parens
            right = stat_raw[stat_raw.rfind(")") + 2 :]
            fields = right.split()
            state = fields[0]
            utime = int(fields[11])
            stime = int(fields[12])
            starttime = int(fields[19])

            clk_tck = os.sysconf("SC_CLK_TCK")

            boot_time = None
            for line in Path("/proc/stat").read_text(encoding="utf-8").splitlines():
                if line.startswith("btime "):
                    boot_time = int(line.split()[1])
                    break
            if boot_time is None:
                return None, None, state

            start_sec = boot_time + starttime // clk_tck
            uptime_s = int(time.time()) - start_sec
            cpu_s = (utime + stime) / clk_tck
            return max(0, uptime_s), cpu_s, state
        except (OSError, IndexError, ValueError):
            return None, None, None
    elif system == "Darwin":
        try:
            out = subprocess.check_output(
                ["ps", "-p", str(pid), "-o", "etime=,cputime=,stat="],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=10,
            ).strip()
            if not out:
                return None, None, None
            parts = out.split()
            mac_uptime: int | None = _parse_etime(parts[0]) if parts else None
            mac_cpu: int | None = _parse_etime(parts[1]) if len(parts) > 1 else None
            mac_state: str | None = parts[2][0] if len(parts) > 2 and parts[2] else None
            return (
                mac_uptime,
                float(mac_cpu) if mac_cpu is not None else None,
                mac_state,
            )
        except (
            subprocess.CalledProcessError,
            subprocess.TimeoutExpired,
            FileNotFoundError,
        ):
            return None, None, None
    elif system == "Windows":
        try:
            return _get_windows_process_timing(pid)
        except (AttributeError, OSError, TypeError, ValueError):
            return None, None, None
    return None, None, None


def _get_process_memory_mb(pid: int) -> float | None:
    """Get process resident memory in MB, cross-platform.

    Linux reads ``/proc/<pid>/status`` (``VmRSS``); macOS falls back to
    ``ps -o rss=``. Returns ``None`` if the value can't be determined (e.g.
    the process exited, or the kernel doesn't expose VmRSS for it).
    """
    system = platform.system()
    if system == "Linux":
        try:
            for line in (
                Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines()
            ):
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    # Format: "VmRSS:\t  12345 kB"
                    if len(parts) >= 2:
                        return int(parts[1]) / 1024.0
            return None
        except (OSError, ValueError):
            return None
    elif system == "Darwin":
        try:
            out = subprocess.check_output(
                ["ps", "-p", str(pid), "-o", "rss="],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=10,
            ).strip()
            if not out:
                return None
            return int(out) / 1024.0
        except (
            subprocess.CalledProcessError,
            subprocess.TimeoutExpired,
            FileNotFoundError,
            ValueError,
        ):
            return None
    elif system == "Windows":
        try:
            return _get_windows_process_memory_mb(pid)
        except (AttributeError, OSError, TypeError, ValueError):
            return None
    return None


def _parse_etime(s: str) -> int | None:
    """Parse ps etime/cputime format: ``[[DD-]HH:]MM:SS[.xx]`` → seconds."""
    if not s:
        return None
    try:
        days = 0
        if "-" in s:
            days_str, s = s.split("-", 1)
            days = int(days_str)
        parts = s.split(":")
        if len(parts) == 3:
            h, m, sec = int(parts[0]), int(parts[1]), int(float(parts[2]))
        elif len(parts) == 2:
            h, m, sec = 0, int(parts[0]), int(float(parts[1]))
        else:
            return int(float(parts[0]))
        return days * 86400 + h * 3600 + m * 60 + sec
    except ValueError:
        return None


def _format_duration(seconds: int) -> str:
    """Format seconds as human-readable duration."""
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m"
    if seconds < 86400:
        h = seconds // 3600
        m = (seconds % 3600) // 60
        return f"{h}h{m:02d}m"
    d = seconds // 86400
    h = (seconds % 86400) // 3600
    return f"{d}d{h}h"


# ---------------------------------------------------------------------------
#  Runtime detection & metadata extraction
# ---------------------------------------------------------------------------


def _get_git_branch(cwd: str) -> str | None:
    """Get the current git branch for a directory."""
    try:
        return (
            subprocess.check_output(
                [GIT_CMD, "-C", cwd, "rev-parse", "--abbrev-ref", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=10,
            ).strip()
            or None
        )
    except (
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
        FileNotFoundError,
    ):
        return None


def cwd_in_workspace(cwd: str, workspace: str) -> bool:
    """Whether ``cwd`` is ``workspace`` or below it (both resolved)."""
    ws_norm = os.path.realpath(workspace).rstrip("/") + "/"
    cwd_norm = os.path.realpath(cwd).rstrip("/") + "/"
    return cwd_norm.startswith(ws_norm) or cwd_norm.rstrip("/") == ws_norm.rstrip("/")


# Programs whose first argument is the script they run. Case-insensitive because
# macOS runs framework builds as ``.../MacOS/Python``.
_INTERPRETER_RE = re.compile(
    r"((python|pypy)[\d.]*w?|node|nodejs|bun|deno|go|bash|dash|sh|zsh)(\.exe)?",
    re.IGNORECASE,
)
# Interpreter flags that take the next argument as their value.
_INTERPRETER_VALUE_FLAGS = {
    "-X",
    "-W",
    "-r",
    "--require",
    "--import",
    "--loader",
    "--check-hash-based-pycs",
}
# The same for a shell: ``bash -o pipefail script``, ``--rcfile FILE script``.
# A shell's -r is a switch (restricted), unlike node's -r.
_SHELL_VALUE_FLAGS = {"-o", "+o", "-O", "+O", "--rcfile", "--init-file"}
# Python takes the value of -m and -c attached too, after other switches: ``-Imgptme``.
_ATTACHED_MODULE_RE = re.compile(r"-[bBdEiIOPqsSuvx]*m([\w.]+)")
_ATTACHED_CODE_RE = re.compile(r"-[bBdEiIOPqsSuvx]*c.+", re.DOTALL)


def _program_args(cmdline: list[str]) -> list[str]:
    """The arguments that say which program runs: argv[0], and an interpreter's script.

    Every other argument is data. ``tail -f ~/gptme`` or an editor opened on a
    checkout named ``gptme`` is not an agent.
    """
    if cmdline and os.path.basename(cmdline[0]) == "env":  # env -S A=1 python3 script
        start = (
            i for i, a in enumerate(cmdline) if i and a[0:1] != "-" and "=" not in a
        )
        cmdline = cmdline[next(start, 0) :]
    if not cmdline or not _INTERPRETER_RE.fullmatch(os.path.basename(cmdline[0])):
        return cmdline[:1]

    # A shell's -e and -m are switches (``#!/bin/bash -e``), only its -c is code.
    shell = re.search(r"sh(\.exe)?$", cmdline[0], re.IGNORECASE)
    rest = iter(cmdline[1:])
    for arg in rest:
        if arg.startswith(("-W", "-X")) and len(arg) > 2:
            continue  # Python warning / implementation option with an attached value
        if not shell and re.fullmatch(r"-\w*m", arg):
            return [cmdline[0], *islice(rest, 1)]  # python -m gptme
        if not shell and (module := _ATTACHED_MODULE_RE.fullmatch(arg)):
            return [cmdline[0], module[1]]  # python -mgptme
        if not shell and _ATTACHED_CODE_RE.fullmatch(arg):
            break
        if re.fullmatch(
            r"-\w*[cs]\w*" if shell else r"-|-\w*[cep]|--eval|--print", arg
        ):
            break  # inline code or a program on stdin, no script
        if arg in (_SHELL_VALUE_FLAGS if shell else _INTERPRETER_VALUE_FLAGS) or (
            shell and re.fullmatch(r"-\w*[oO]", arg)  # -euo pipefail
        ):
            next(rest, None)
        elif not arg.startswith("-"):
            return [cmdline[0], arg]
    return cmdline[:1]


def detect_runtime(cmdline: list[str]) -> str | None:
    """Identify which agent runtime a cmdline belongs to."""
    full = " ".join(cmdline)

    # Check exclusion patterns first
    for pattern in EXCLUDE_CMDLINE_PATTERNS:
        if re.search(pattern, full):
            return None

    # Skip shell wrappers
    if len(cmdline) >= 2 and os.path.basename(cmdline[0]) in ("bash", "sh", "zsh"):
        if cmdline[1] == "-c":
            return None

    program_args = _program_args(cmdline)
    for arg in program_args:
        basename = re.sub(r"\.exe$", "", os.path.basename(arg))
        if basename in AGENT_BINARIES:
            return AGENT_BINARIES[basename]

    for arg in program_args:
        for pattern, runtime in AGENT_CMDLINE_PATTERNS:
            if re.search(pattern, arg):
                return runtime

    return None


def _extract_flag(cmdline: list[str], *flags: str) -> str | None:
    """Extract the value of a flag from cmdline (e.g. ``--model opus`` → ``opus``)."""
    for i, arg in enumerate(cmdline):
        for flag in flags:
            if arg == flag and i + 1 < len(cmdline):
                return cmdline[i + 1]
            if arg.startswith(f"{flag}="):
                return arg.split("=", 1)[1]
    return None


def _has_flag(cmdline: list[str], *flags: str) -> bool:
    """Check if any of the given flags are present."""
    return any(arg in flags for arg in cmdline)


def _positionals_after_flags(cmdline: list[str], *, value_flags: set[str]) -> list[str]:
    """Return positional args, skipping values consumed by known flags."""
    positionals: list[str] = []
    skip_next = False

    for arg in cmdline[1:]:
        if skip_next:
            skip_next = False
            continue
        if arg == "--":
            break
        if arg.startswith("-"):
            if "=" in arg:
                continue
            if arg in value_flags:
                skip_next = True
            continue
        positionals.append(arg)

    return positionals


def _runtime_cmdline(cmdline: list[str], *runtime_binaries: str) -> list[str]:
    """Trim interpreter prefixes so parsers start at the actual runtime binary."""
    for idx, arg in enumerate(cmdline[:3]):
        basename = re.sub(r"\.exe$", "", os.path.basename(arg))
        if basename in runtime_binaries:
            return cmdline[idx:]
    return cmdline


def _normalize_prompt_excerpt(text: str | None) -> str | None:
    """Normalize prompt text for loose matching."""
    if not text:
        return None
    normalized = re.sub(r"\s+", " ", text).strip()
    if len(normalized) < 12:
        return None
    return normalized


def _read_claude_session_metadata(
    session_file: Path,
) -> tuple[float | None, str | None]:
    """Read a Claude session file's start timestamp and initial prompt excerpt."""
    session_start: float | None = None
    initial_prompt: str | None = None

    try:
        with session_file.open(encoding="utf-8", errors="replace") as handle:
            for _ in range(16):
                line = handle.readline()
                if not line:
                    break
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue

                if session_start is None:
                    raw_timestamp = record.get("timestamp")
                    if isinstance(raw_timestamp, str):
                        try:
                            session_start = datetime.fromisoformat(
                                raw_timestamp.replace("Z", "+00:00")
                            ).timestamp()
                        except ValueError:
                            pass

                if initial_prompt is None:
                    prompt_text: str | None = None
                    if record.get("type") == "queue-operation":
                        content = record.get("content")
                        if isinstance(content, str):
                            prompt_text = content
                    elif record.get("type") == "user":
                        message = record.get("message")
                        if isinstance(message, dict):
                            content = message.get("content")
                            if isinstance(content, str):
                                prompt_text = content
                            elif isinstance(content, list):
                                for block in content:
                                    if (
                                        isinstance(block, dict)
                                        and block.get("type") == "text"
                                    ):
                                        prompt_text = block.get("text")
                                        break
                    initial_prompt = _normalize_prompt_excerpt(prompt_text)

                if session_start is not None and initial_prompt is not None:
                    break
    except OSError:
        return None, None

    return session_start, initial_prompt


def _claude_session_mtime_ns(session_file: Path) -> int:
    """Best-effort mtime lookup for transcript ordering."""
    try:
        return session_file.stat().st_mtime_ns
    except OSError:
        return -1


def _get_claude_project_sessions(
    project_dir: Path,
) -> list[tuple[float, str, str | None]]:
    """Index recent Claude sessions for a workspace project dir.

    Large workspaces can accumulate tens of thousands of Claude transcripts.
    Scanning every file on every agent scan makes ``gptme-util agents scan``
    unusably slow, so only the most recently touched transcripts are indexed.
    Older sessions simply resolve to ``None`` when they fall outside the
    bounded recent window.
    """
    try:
        session_files = list(project_dir.glob("*.jsonl"))
        dir_mtime_ns = project_dir.stat().st_mtime_ns
    except OSError:
        return []

    total_sessions = len(session_files)
    if total_sessions > _CLAUDE_SESSION_SCAN_LIMIT:
        session_files = sorted(
            session_files,
            key=_claude_session_mtime_ns,
            reverse=True,
        )[:_CLAUDE_SESSION_SCAN_LIMIT]

    cache_key = str(project_dir)
    cache_signature = (dir_mtime_ns, total_sessions)
    cached = _CLAUDE_SESSION_INDEX.get(cache_key)
    if cached and cached[:2] == cache_signature:
        return cached[2]

    sessions: list[tuple[float, str, str | None]] = []
    for session_file in session_files:
        session_start, initial_prompt = _read_claude_session_metadata(session_file)
        if session_start is None:
            continue
        sessions.append((session_start, session_file.stem, initial_prompt))

    sessions.sort(key=lambda item: item[0])
    _CLAUDE_SESSION_INDEX[cache_key] = (
        cache_signature[0],
        cache_signature[1],
        sessions,
    )
    return sessions


def _resolve_claude_conversation_id(
    project_dir: Path,
    prompt_summary: str,
    uptime_seconds: int | None,
) -> str | None:
    """Resolve a Claude session ID from prompt text and process start time.

    Returns ``None`` when the match is not credible. That's better than assigning
    the newest workspace session to every concurrent Claude process.
    """
    if uptime_seconds is None:
        return None

    sessions = _get_claude_project_sessions(project_dir)
    if not sessions:
        return None

    process_start = time.time() - uptime_seconds
    normalized_prompt = _normalize_prompt_excerpt(prompt_summary)

    prompt_matches: list[tuple[float, str]] = []
    for session_start, session_id, initial_prompt in sessions:
        if not normalized_prompt or not initial_prompt:
            continue
        if normalized_prompt in initial_prompt or initial_prompt in normalized_prompt:
            prompt_matches.append((abs(session_start - process_start), session_id))

    if prompt_matches:
        best_delta, best_session = min(prompt_matches, key=lambda item: item[0])
        if best_delta <= _CLAUDE_SESSION_MAX_DELTA_SECONDS:
            return best_session
        return None

    nearest = sorted(
        (abs(session_start - process_start), session_id)
        for session_start, session_id, _ in sessions
    )
    best_delta, best_session = nearest[0]
    if best_delta > _CLAUDE_SESSION_MAX_DELTA_SECONDS:
        return None
    if (
        len(nearest) > 1
        and nearest[1][0] - best_delta <= _CLAUDE_SESSION_MIN_UNIQUENESS_SECONDS
    ):
        return None
    return best_session


# ---------------------------------------------------------------------------
#  Per-runtime metadata parsers
# ---------------------------------------------------------------------------


def _parse_claude_code(pid: int, cmdline: list[str], cwd: str) -> AgentInfo:
    """Extract metadata from a Claude Code process."""
    runtime_cmdline = _runtime_cmdline(cmdline, "claude")
    model = _extract_flag(runtime_cmdline, "--model", "-m")
    is_pipe = _has_flag(runtime_cmdline, "-p", "--print")
    mode = "autonomous" if is_pipe else "interactive"

    log_dir = None
    # Claude Code derives its per-project dir name from cwd by replacing *every*
    # non-alphanumeric char with "-" (plus a hash for overlong paths); replicate
    # that exactly instead of a naive "/" → "-" that drops "_", ".", ":" and is
    # a no-op on Windows paths. See gptme.dirs._claude_project_dirname.
    if not claude_config_dir_rejected(os.environ.get("CLAUDE_CONFIG_DIR")):
        project_hash = _claude_project_dirname(cwd)
        project_dir = _claude_config_dir() / "projects" / project_hash
        if project_dir.is_dir():
            log_dir = str(project_dir)

    positionals = _positionals_after_flags(
        runtime_cmdline,
        value_flags={
            "--append-system-prompt-file",
            "--model",
            "--output-format",
            "--resume",
            "-m",
        },
    )
    prompt_summary = " ".join(positionals[:12]).strip()[:120]

    return AgentInfo(
        pid=pid,
        runtime="claude-code",
        cwd=cwd,
        model=model,
        mode=mode,
        log_dir=log_dir,
        cmdline_summary=prompt_summary or " ".join(cmdline[:5]),
    )


def _parse_gptme(pid: int, cmdline: list[str], cwd: str) -> AgentInfo:
    """Extract metadata from a gptme process."""
    # ``python -m gptme``: that -m is Python's, not the model's.
    # Search only through the interpreter prefix, never through prompt text.
    programs = _program_args(cmdline)
    # An attached module (``-mgptme``) is no argument of its own, nor a model.
    prefix_end = (
        cmdline.index(programs[-1]) if programs and programs[-1] in cmdline else 0
    )
    for i, (flag, module) in enumerate(
        zip(cmdline[:prefix_end], cmdline[1 : prefix_end + 1], strict=False)
    ):
        if module == "gptme" and re.fullmatch(r"-\w*m", flag):
            cmdline = cmdline[i + 1 :]
            break
    model = _extract_flag(cmdline, "--model", "-m")
    is_non_interactive = _has_flag(cmdline, "--non-interactive", "-n")
    mode = "autonomous" if is_non_interactive else "interactive"

    conversation_name = _extract_flag(cmdline, "--name")
    log_dir = None
    conversation_id = conversation_name

    if conversation_name:
        candidate = Path.home() / ".cache" / "gptme" / "logs" / conversation_name
        if candidate.is_dir():
            log_dir = str(candidate)

    if _has_flag(cmdline, "serve"):
        return AgentInfo(
            pid=pid,
            runtime="gptme",
            cwd=cwd,
            model=model,
            mode="server",
            cmdline_summary="gptme-server",
            extra={"is_server": True},
        )

    prompt_summary = ""
    if is_non_interactive:
        for arg in cmdline:
            if arg.endswith(".txt"):
                # Resolve relative to the agent's CWD, not ours
                file_path = os.path.join(cwd, arg) if not os.path.isabs(arg) else arg
                if os.path.isfile(file_path):
                    try:
                        with open(file_path, encoding="utf-8") as f:
                            prompt_summary = f.readline().strip()[:120]
                    except (OSError, UnicodeDecodeError):
                        pass
                break

    return AgentInfo(
        pid=pid,
        runtime="gptme",
        cwd=cwd,
        model=model,
        mode=mode,
        conversation_id=conversation_id,
        log_dir=log_dir,
        cmdline_summary=prompt_summary or " ".join(cmdline[:6]),
    )


def _parse_codex(pid: int, cmdline: list[str], cwd: str) -> AgentInfo:
    """Extract metadata from a Codex process."""
    runtime_cmdline = _runtime_cmdline(cmdline, "codex")
    model = _extract_flag(runtime_cmdline, "--model", "-m")
    autonomous_commands = {"exec", "e", "review"}
    server_commands = {"mcp-server", "app-server"}
    interactive_commands = {"resume", "fork", "cloud"}
    known_commands = (
        autonomous_commands
        | server_commands
        | interactive_commands
        | {
            "login",
            "logout",
            "mcp",
            "completion",
            "sandbox",
            "debug",
            "apply",
            "a",
            "features",
            "help",
        }
    )
    positionals = _positionals_after_flags(
        runtime_cmdline,
        value_flags={
            "-a",
            "-c",
            "-C",
            "-i",
            "-m",
            "-p",
            "-s",
            "--add-dir",
            "--ask-for-approval",
            "--cd",
            "--config",
            "--disable",
            "--enable",
            "--image",
            "--local-provider",
            "--model",
            "--profile",
            "--sandbox",
        },
    )
    subcommand = positionals[0] if positionals else None

    if subcommand in autonomous_commands:
        mode = "autonomous"
        summary_parts = positionals[1:]
    elif subcommand in server_commands:
        mode = "server"
        summary_parts = positionals[1:]
    elif subcommand is None or subcommand not in known_commands:
        mode = "interactive"
        summary_parts = positionals
    elif subcommand in interactive_commands:
        mode = "interactive"
        summary_parts = positionals[1:]
    else:
        mode = "unknown"
        summary_parts = positionals[1:]

    summary = " ".join(summary_parts[:6]).strip()

    return AgentInfo(
        pid=pid,
        runtime="codex",
        cwd=cwd,
        model=model,
        mode=mode,
        cmdline_summary=summary or " ".join(runtime_cmdline[:5]),
    )


def _parse_aider(pid: int, cmdline: list[str], cwd: str) -> AgentInfo:
    """Extract metadata from an aider process."""
    model = _extract_flag(cmdline, "--model")
    return AgentInfo(
        pid=pid,
        runtime="aider",
        cwd=cwd,
        model=model,
        mode="unknown",
        cmdline_summary=" ".join(cmdline[:5]),
    )


def _parse_goose(pid: int, cmdline: list[str], cwd: str) -> AgentInfo:
    """Extract metadata from a Goose (Block) process."""
    model = _extract_flag(cmdline, "--model", "-m")
    provider = _extract_flag(cmdline, "--provider", "-p")

    # goosed is the backend server, goose CLI is the agent
    is_server = any(os.path.basename(arg) == "goosed" for arg in cmdline[:2])
    mode = "server" if is_server else "unknown"

    return AgentInfo(
        pid=pid,
        runtime="goose",
        cwd=cwd,
        model=model,
        mode=mode,
        cmdline_summary=" ".join(cmdline[:5]),
        extra={"provider": provider} if provider else {},
    )


def _parse_opencode(pid: int, cmdline: list[str], cwd: str) -> AgentInfo:
    """Extract metadata from an OpenCode process."""
    model = _extract_flag(cmdline, "--model", "-m")
    return AgentInfo(
        pid=pid,
        runtime="opencode",
        cwd=cwd,
        model=model,
        mode="unknown",
        cmdline_summary=" ".join(cmdline[:5]),
    )


def _parse_amp(pid: int, cmdline: list[str], cwd: str) -> AgentInfo:
    """Extract metadata from a Sourcegraph Amp process."""
    model = _extract_flag(cmdline, "--model", "-m")
    return AgentInfo(
        pid=pid,
        runtime="amp",
        cwd=cwd,
        model=model,
        mode="unknown",
        cmdline_summary=" ".join(cmdline[:5]),
    )


_RUNTIME_PARSERS = {
    "claude-code": _parse_claude_code,
    "gptme": _parse_gptme,
    "codex": _parse_codex,
    "aider": _parse_aider,
    "goose": _parse_goose,
    "opencode": _parse_opencode,
    "amp": _parse_amp,
}


# ---------------------------------------------------------------------------
#  Staleness heuristics
# ---------------------------------------------------------------------------


def assess_staleness(agent: AgentInfo) -> None:
    """Determine if an agent process is likely stale/stuck."""
    if agent.uptime_seconds is None:
        return

    if agent.process_state in ("Z", "T"):
        agent.stale = True
        state_name = "zombie" if agent.process_state == "Z" else "stopped"
        agent.stale_reason = f"process is {state_name}"
        return

    threshold = STALE_THRESHOLDS.get(agent.mode, STALE_THRESHOLDS["unknown"])
    if threshold is None:
        return  # servers — no staleness check

    if agent.uptime_seconds < threshold:
        return

    if agent.cpu_seconds is not None and agent.uptime_seconds > 0:
        cpu_ratio = agent.cpu_seconds / agent.uptime_seconds
        if cpu_ratio < MIN_CPU_RATIO:
            agent.stale = True
            agent.stale_reason = (
                f"running {_format_duration(agent.uptime_seconds)} "
                f"with {agent.cpu_seconds:.0f}s CPU "
                f"({cpu_ratio:.4%} utilization)"
            )
            return

    if agent.uptime_seconds > threshold * 3:
        agent.stale = True
        agent.stale_reason = (
            f"running {_format_duration(agent.uptime_seconds)} "
            f"(3x beyond {_format_duration(threshold)} threshold)"
        )


# ---------------------------------------------------------------------------
#  Core scan function
# ---------------------------------------------------------------------------


def scan_agents(
    workspace: str | None = None, *, deduplicate: bool = True
) -> list[AgentInfo]:
    """Scan all processes for known agent runtimes in the given workspace.

    Args:
        workspace: Only return agents whose CWD is under this path.
                   If None, return all detected agents.
        deduplicate: Collapse same-runtime/workspace/mode processes for warnings.
            Disable for peer discovery, where each process is a separate peer.
    """
    agents: list[AgentInfo] = []
    my_pid = os.getpid()

    # Fetch all cmdlines in one batched call where supported (macOS/Linux).
    # This avoids spawning a ``ps`` subprocess per PID, which made scans take
    # 10+ seconds on busy macOS machines. Falls back to per-PID on platforms
    # without a cheap batch path (e.g. Windows).
    cmdlines = _get_all_cmdlines()
    pids = sorted(cmdlines) if cmdlines is not None else _get_all_pids()

    # First pass: find candidate agent processes by cmdline (no subprocesses).
    candidates: list[tuple[int, list[str], str]] = []
    for pid in pids:
        if pid == my_pid:
            continue

        cmdline = (
            cmdlines.get(pid, []) if cmdlines is not None else _get_process_cmdline(pid)
        )
        if not cmdline:
            continue

        runtime = detect_runtime(cmdline)
        if not runtime:
            continue

        candidates.append((pid, cmdline, runtime))

    # Second pass: fetch all candidate CWDs in one batched call.
    cwds = _get_process_cwds([pid for pid, _, _ in candidates])

    for pid, cmdline, runtime in candidates:
        cwd = cwds.get(pid)
        if not cwd:
            continue

        # Filter by workspace
        if workspace and not cwd_in_workspace(cwd, workspace):
            continue

        parser = _RUNTIME_PARSERS.get(runtime)
        info = (
            parser(pid, cmdline, cwd)
            if parser
            else AgentInfo(
                pid=pid,
                runtime=runtime,
                cwd=cwd,
                cmdline_summary=" ".join(cmdline[:5]),
            )
        )

        info.branch = _get_git_branch(cwd)

        timing_uptime, timing_cpu, timing_state = _get_process_timing(pid)
        info.uptime_seconds = timing_uptime
        info.cpu_seconds = timing_cpu
        info.process_state = timing_state
        info.memory_mb = _get_process_memory_mb(pid)
        assess_staleness(info)
        if info.runtime == "claude-code" and info.log_dir and not info.stale:
            info.conversation_id = _resolve_claude_conversation_id(
                Path(info.log_dir),
                info.cmdline_summary,
                timing_uptime,
            )
        agents.append(info)

    if not deduplicate:
        return sorted(agents, key=lambda a: a.pid)

    # Deduplicate: for same runtime+cwd, keep distinct modes; within same mode keep highest PID
    by_runtime_cwd: dict[tuple[str, str], list[AgentInfo]] = {}
    for a in agents:
        by_runtime_cwd.setdefault((a.runtime, a.cwd), []).append(a)

    deduped: list[AgentInfo] = []
    for group in by_runtime_cwd.values():
        if len(group) == 1:
            deduped.append(group[0])
        else:
            by_mode: dict[str | None, list[AgentInfo]] = {}
            for a in group:
                by_mode.setdefault(a.mode, []).append(a)
            deduped.extend(
                max(mode_group, key=lambda a: a.pid) for mode_group in by_mode.values()
            )

    return sorted(deduped, key=lambda a: a.pid)


def _format_agent_line(agent: AgentInfo) -> str:
    """Format a single agent for the warning message."""
    parts = [f"PID {agent.pid}: {agent.runtime}"]

    details = []
    if agent.model:
        details.append(f"model={agent.model}")
    if agent.mode and agent.mode != "unknown":
        details.append(agent.mode)
    if agent.branch:
        details.append(f"branch={agent.branch}")
    if agent.conversation_id:
        details.append(f"conv={agent.conversation_id}")
    if details:
        parts.append(f"({', '.join(details)})")

    if agent.stale:
        parts.append("[STALE]")
    elif agent.uptime_seconds is not None:
        parts.append(f"up {_format_duration(agent.uptime_seconds)}")

    if agent.memory_mb is not None:
        parts.append(f"mem={agent.memory_mb:.0f}MB")

    return " ".join(parts)


# ---------------------------------------------------------------------------
#  Hook implementation
# ---------------------------------------------------------------------------


def session_start_agents(
    logdir: Path,
    workspace: Path | None,
    initial_msgs: list[Message],
) -> Generator[Message | StopPropagation, None, None]:
    """Detect other agent processes in the workspace on session start.

    Scans for known agent runtimes (gptme, claude, codex, aider, etc.)
    whose CWD matches this workspace. If found, warns the user with
    rich metadata about each detected agent.
    """
    if workspace is None:
        return
        yield  # make generator

    try:
        agents = scan_agents(workspace=str(workspace))
    except Exception as e:
        logger.debug(f"Agent scan failed: {e}")
        _init_tracking(str(workspace), [])
        return
        yield

    # Seed the periodic tracker with initial scan results
    _init_tracking(str(workspace), agents)

    if not agents:
        return
        yield

    active = [a for a in agents if not a.stale]
    stale = [a for a in agents if a.stale]

    lines = []
    if active:
        lines.append(f"⚠️  {len(active)} other agent(s) detected in this workspace:")
        lines.extend(f"   {_format_agent_line(a)}" for a in active)
        lines.append("   Consider using a git worktree to avoid conflicts:")
        lines.append("   git worktree add /tmp/worktrees/my-feature")
    if stale:
        lines.append(f"   ({len(stale)} stale process(es) also found, likely harmless)")

    if lines:
        warning = "\n".join(lines)
        yield Message(
            "system",
            f"<workspace-agents-warning>\n{warning}\n</workspace-agents-warning>",
            hide=True,
        )
        for a in active:
            logger.warning(
                f"Parallel agent detected: {a.runtime} PID {a.pid} "
                f"({a.mode}, model={a.model})"
            )


# ---------------------------------------------------------------------------
#  Periodic monitoring (detect arrivals/departures during a session)
# ---------------------------------------------------------------------------

# Module-level state for tracking known agents between scans
_known_agents: dict[int, AgentInfo] = {}  # pid → AgentInfo
_workspace_path: str | None = None
_last_scan_time: float = 0.0
_SCAN_INTERVAL = 60.0  # seconds between periodic scans


def _init_tracking(workspace: str, agents: list[AgentInfo]) -> None:
    """Initialize tracking state from the initial session_start scan."""
    global _known_agents, _workspace_path, _last_scan_time

    _workspace_path = workspace
    _known_agents = {a.pid: a for a in agents}
    _last_scan_time = time.time()


def step_pre_agents(
    manager: LogManager,
) -> Generator[Message | StopPropagation, None, None]:
    """Periodic scan for new/departed agents during the session.

    Runs on each LLM step but throttled to scan at most once per
    ``_SCAN_INTERVAL`` seconds.  Yields messages when agents arrive
    or depart from the workspace.
    """

    global _known_agents, _last_scan_time

    if _workspace_path is None:
        return
        yield

    now = time.time()
    if now - _last_scan_time < _SCAN_INTERVAL:
        return
        yield

    _last_scan_time = now

    try:
        current = scan_agents(workspace=_workspace_path)
    except Exception as e:
        logger.debug(f"Periodic agent scan failed: {e}")
        return
        yield

    current_by_pid = {a.pid: a for a in current}
    current_pids = set(current_by_pid)
    known_pids = set(_known_agents)

    arrived = current_pids - known_pids
    departed = known_pids - current_pids

    if arrived:
        for pid in arrived:
            a = current_by_pid[pid]
            _known_agents[pid] = a
            if not a.stale:
                logger.info(f"New agent arrived: {a.runtime} PID {a.pid}")
                yield Message(
                    "system",
                    f"<workspace-agent-arrived>\n"
                    f"New agent in workspace: {_format_agent_line(a)}\n"
                    f"</workspace-agent-arrived>",
                )

    if departed:
        for pid in departed:
            a = _known_agents.pop(pid)
            logger.info(f"Agent departed: {a.runtime} PID {a.pid}")
            yield Message(
                "system",
                f"<workspace-agent-departed>\n"
                f"Agent left workspace: {a.runtime} PID {a.pid}\n"
                f"</workspace-agent-departed>",
            )


# ---------------------------------------------------------------------------
#  Registration
# ---------------------------------------------------------------------------


def register() -> None:
    """Register workspace agent awareness hooks."""
    register_hook(
        "workspace_agents.session_start",
        HookType.SESSION_START,
        session_start_agents,
        priority=100,  # High priority — run before other session start hooks
    )
    register_hook(
        "workspace_agents.step_pre",
        HookType.STEP_PRE,
        step_pre_agents,
        priority=10,  # Low priority — don't delay other hooks
    )
    logger.debug("Registered workspace agent awareness hooks")
