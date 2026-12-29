"""Read-only external session catalog/transcript integration for the server."""

from __future__ import annotations

import hashlib
import heapq
import inspect
import json
import logging
import os
import re
import shutil
import stat
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Generic, TypeVar

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger(__name__)


class ExternalSessionScanError(RuntimeError):
    """Discovery failed, so an empty result would misreport "no history"."""


@dataclass(frozen=True)
class ExternalSessionCatalogItem:
    """Normalized catalog item for an external session transcript."""

    id: str
    session_id: str
    harness: str
    session_name: str | None
    project: str | None
    model: str | None
    started_at: str | None
    last_activity: str | None
    capabilities: list[str]
    trajectory_path: str

    @classmethod
    def from_transcript_dict(cls, transcript: dict) -> ExternalSessionCatalogItem:
        path = str(transcript["trajectory_path"])
        return cls(
            id=_make_external_session_id(path),
            session_id=str(transcript["session_id"]),
            harness=str(transcript["harness"]),
            session_name=transcript.get("session_name"),
            project=transcript.get("project"),
            model=transcript.get("model"),
            started_at=transcript.get("started_at"),
            last_activity=transcript.get("last_activity"),
            capabilities=_with_adapter_capabilities(
                list(transcript.get("capabilities") or []), path
            ),
            trajectory_path=path,
        )

    @property
    def activity_timestamp(self) -> float:
        """Activity instant for selecting the newest rows before capping."""
        for value in (self.last_activity, self.started_at):
            if value:
                try:
                    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
                    return (
                        parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
                    ).timestamp()
                except (ValueError, OverflowError, OSError):
                    continue
        return float("-inf")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "session_id": self.session_id,
            "harness": self.harness,
            "session_name": self.session_name,
            "project": self.project,
            "model": self.model,
            "started_at": self.started_at,
            "last_activity": self.last_activity,
            "capabilities": self.capabilities,
            "trajectory_path": self.trajectory_path,
        }


def _adapters_can_steer() -> bool:
    """Steering goes through installed session adapters (``gptme.session_adapters``)."""
    from ..session_adapters import get_adapters

    return bool(get_adapters())


def _with_adapter_capabilities(capabilities: list[str], path: str) -> list[str]:
    """``steer_inject`` comes only from the adapter lookup the steer route uses:
    present when an installed session adapter has a live session that owns this
    transcript, and stripped otherwise (whatever the transcript reader claimed),
    so the catalog, detail view and WebUI steer box match what the route accepts."""
    from ..session_adapters import peer_for_transcript

    caps = [c for c in capabilities if c != "steer_inject"]
    return caps + ["steer_inject"] if peer_for_transcript(path) else caps


def _make_external_session_id(path: str) -> str:
    digest = hashlib.sha256(path.encode("utf-8")).hexdigest()
    return digest[:16]


def _path_is_under(path: str | None, parent: Path) -> bool:
    """Whether ``path`` (resolved) is inside ``parent``. False on any error."""
    if not path:
        return False
    try:
        return Path(path).resolve().is_relative_to(parent)
    except OSError:
        return False


def _own_logs_dir() -> Path | None:
    """This server's own conversation logs dir (resolved), or None on error.

    Used to exclude the server's native conversations from external-session
    discovery — the gptme harness discovery scans the same logs directory the
    server already serves, so without this filter every local conversation
    shows up twice in the webui (once native, once "external").
    """
    try:
        from ..dirs import get_logs_dir

        return get_logs_dir().resolve()
    except Exception:
        return None


T = TypeVar("T")


class SessionScan(list[T], Generic[T]):
    """Scan items with safe diagnostics bound to this specific scan."""

    def __init__(self) -> None:
        super().__init__()
        self.errors: list[str] = []
        self.truncated = False


def _raise_if_no_transcript_readable(
    candidates: int, items: list[ExternalSessionCatalogItem]
) -> None:
    """Fail loudly when discovery found sessions but none could be read.

    Individual unreadable transcripts are skipped when other rows are usable.
    If every attempted path fails, an empty list would misreport existing
    history as "no sessions". This can be one corrupt file or unrelated per-file
    failures; it does not establish a shared provider failure. Pathless discovery
    records are not transcript-read attempts.
    """
    if candidates and not items:
        raise ExternalSessionScanError(
            f"Found {candidates} external session(s) but none could be read"
        )


def _latest_possible_activity(path: str) -> float:
    """A bound on a transcript's last activity that needs no reading.

    A transcript file is written after the events in it. A session directory
    gives no bound: appending to a file inside leaves its time unchanged.
    """
    try:
        info = os.stat(path)
    except OSError:
        return float("inf")
    return info.st_mtime if stat.S_ISREG(info.st_mode) else float("inf")


def _read_newest(
    paths: list[str],
    read: Callable[[str], dict | None],
    limit: int,
    workers: int = 1,
) -> tuple[list[ExternalSessionCatalogItem], bool]:
    """Read transcripts until no unread one can be among the ``limit`` newest.

    Returns the items read and whether paths were left unread. ``paths`` should
    be newest first; the result is right in any order, only slower.
    """

    def item(path: str) -> ExternalSessionCatalogItem | None:
        try:
            transcript = read(path)
            if transcript is None:
                return None
            # Canonicalize to the discovered path: get_session() derives the ID
            # from this exact string, while the transcript may report a
            # differently-normalized trajectory_path (unresolved symlinks,
            # session dir vs file). Any mismatch makes listed sessions 404 on
            # detail lookup.
            transcript["trajectory_path"] = path
            return ExternalSessionCatalogItem.from_transcript_dict(transcript)
        except Exception:
            logger.debug(
                "Skipping unreadable external session transcript during catalog listing: %s",
                path,
            )
            return None

    limit = max(limit, 1)  # read one, so that "none readable" stays detectable
    # newest_unread[i]: the latest activity that any of paths[i:] can have.
    newest_unread = [_latest_possible_activity(path) for path in paths]
    for i in range(len(paths) - 2, -1, -1):
        newest_unread[i] = max(newest_unread[i], newest_unread[i + 1])

    items: list[ExternalSessionCatalogItem] = []
    newest: list[float] = []  # min-heap of the ``limit`` latest activities
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(paths), workers):
            if len(newest) == limit and newest[0] >= newest_unread[start]:
                return items, True
            for found in pool.map(item, paths[start : start + workers]):
                if found is None:
                    continue
                items.append(found)
                heapq.heappush(newest, found.activity_timestamp)
                if len(newest) > limit:
                    heapq.heappop(newest)
    return items, False


class ExternalSessionProvider:
    """Optional provider backed by ``gptme-sessions`` discovery/transcript APIs.

    It lists transcript *history*; which sessions are running, and steering
    them, come from installed session adapters (``gptme.session_adapters``):
    see ``_with_adapter_capabilities`` and the steer route.

    TODO(follow-up): discovery is still hard-coded to gptme-sessions' per-harness
    discover_* functions. Move it behind the adapter registry (an optional
    adapter ``discover(start, end)``) so a harness is added in one place.
    """

    # Missing in an older gptme-sessions; set in __init__ when available.
    _cc_takes_newest: bool = False
    _list_cc_transcripts: Callable[[date], list[Path]] | None = None

    def __init__(self) -> None:
        from gptme_sessions.discovery import (  # type: ignore[import-not-found]
            discover_cc_sessions,
            discover_codex_sessions,
            discover_copilot_sessions,
            discover_gptme_sessions,
        )
        from gptme_sessions.transcript import (  # type: ignore[import-not-found]
            read_transcript,
        )

        self._discover_gptme_sessions = discover_gptme_sessions
        self._discover_cc_sessions = discover_cc_sessions
        self._discover_codex_sessions = discover_codex_sessions
        self._discover_copilot_sessions = discover_copilot_sessions
        self._read_transcript = read_transcript
        # Newer harnesses: optional so an older gptme-sessions still works.
        from gptme_sessions import discovery  # type: ignore[import-not-found]

        self._cc_takes_newest = (
            "newest" in inspect.signature(discover_cc_sessions).parameters
        )
        self._list_cc_transcripts = getattr(discovery, "list_cc_transcripts", None)
        self._optional_discoverers = [
            fn
            for fn in (
                getattr(discovery, "discover_agy_sessions", None),
                getattr(discovery, "discover_pi_sessions", None),
            )
            if fn is not None
        ]

    @property
    def capabilities(self) -> dict[str, bool]:
        caps: dict[str, bool] = {
            "external_session_catalog": True,
            "external_session_transcript": True,
        }
        if _adapters_can_steer():
            caps["external_session_steer"] = True
        return caps

    def _discover_cc(
        self, start: date, end: date, cc_newest: int | None, cc_undated: bool
    ) -> list[Path]:
        if cc_undated and self._list_cc_transcripts is not None:
            return self._list_cc_transcripts(start)
        if cc_newest is not None and self._cc_takes_newest:
            return self._discover_cc_sessions(start, end, newest=cc_newest)
        return self._discover_cc_sessions(start, end)

    def _discover_paths(
        self, days: int, cc_newest: int | None = None, cc_undated: bool = False
    ) -> list[Path]:
        """Find session transcripts of the last *days* days.

        Discovery opens every Claude Code transcript in the window to read its
        start date. *cc_newest* stops after that many of the most recently
        written ones. *cc_undated* opens none, so sessions that started before
        the window but were written in it are included. An older gptme-sessions
        without these options returns the full list.
        """
        end = datetime.now(timezone.utc).date()
        start = end - timedelta(days=max(days - 1, 0))

        paths: SessionScan[Path] = SessionScan()
        # gptme discovery returns session *directories*; resolve to the
        # conversation.jsonl file inside so IDs are consistent everywhere.
        # Sessions under this server's own logs dir are excluded: they are
        # already served as native conversations, and listing them again as
        # "external" duplicates every conversation in the webui.
        own_logs_dir = _own_logs_dir()
        for p in self._discover_gptme_sessions(start, end):
            jsonl = p / "conversation.jsonl"
            if not jsonl.exists():
                logger.debug(
                    "gptme session dir has no conversation.jsonl, skipping: %s", p
                )
                continue
            resolved = jsonl.resolve()
            if own_logs_dir and resolved.is_relative_to(own_logs_dir):
                continue
            paths.append(resolved)
        paths.extend(
            p.resolve() for p in self._discover_cc(start, end, cc_newest, cc_undated)
        )
        paths.extend(p.resolve() for p in self._discover_codex_sessions(start, end))
        paths.extend(p.resolve() for p in self._discover_copilot_sessions(start, end))
        for discover in self._optional_discoverers:
            try:
                paths.extend(p.resolve() for p in discover(start, end))
            except Exception as e:
                paths.errors.append(f"{discover.__name__}: {type(e).__name__}")
                logger.warning(
                    "External session discovery failed for %s",
                    getattr(discover, "__name__", discover),
                    exc_info=True,
                )
        return paths

    def list_sessions(
        self, limit: int = 100, days: int = 30
    ) -> SessionScan[ExternalSessionCatalogItem]:
        items: SessionScan[ExternalSessionCatalogItem] = SessionScan()
        # Process at most limit * 3 paths to allow for unreadable/failed
        # transcripts while still hitting the target count. This prevents
        # the endpoint from hanging when there are 30k+ sessions on disk.
        max_paths = max(limit * 3, 500)
        # Sort recently-active paths first so the most relevant sessions appear
        # even under the cap. One path more than the cap shows truncation.
        paths = self._discover_paths(days, cc_newest=max_paths + 1)
        items.errors = list(getattr(paths, "errors", []))
        paths.sort(key=self._mtime, reverse=True)
        items.truncated = len(paths) > max_paths
        candidates = paths[:max_paths]
        found, unread = _read_newest(
            [str(path) for path in candidates],
            lambda path: self._read_transcript(Path(path)).to_dict(),
            limit,
        )
        items.extend(found)
        items.truncated |= unread
        _raise_if_no_transcript_readable(len(candidates), items)
        items.sort(key=lambda item: item.activity_timestamp, reverse=True)
        items.truncated |= len(items) > limit
        del items[limit:]
        return items

    @staticmethod
    def _mtime(path: Path) -> float:
        """Get mtime of a Path, returning 0 on any filesystem error."""
        try:
            return path.stat().st_mtime
        except OSError:
            return 0

    def get_session(self, external_id: str, days: int = 30) -> dict | None:
        # The ID is a hash of the path, so only the matching transcript is read.
        for path in self._discover_paths(days, cc_undated=True):
            path_str = str(path)
            if _make_external_session_id(path_str) != external_id:
                continue
            try:
                transcript = self._read_transcript(path).to_dict()
            except Exception:
                logger.warning(
                    "Skipping unreadable external session transcript during detail lookup: %s",
                    path,
                    exc_info=True,
                )
                continue
            # Keep trajectory_path consistent with the catalog listing (the ID
            # is derived from this string in both places).
            transcript["trajectory_path"] = path_str
            transcript["capabilities"] = _with_adapter_capabilities(
                list(transcript.get("capabilities") or []), path_str
            )
            return {
                "id": _make_external_session_id(path_str),
                "transcript": transcript,
            }
        return None


# Discovery parses every recent transcript header. On hosts with thousands of
# sessions it takes minutes even for a 1-day window (148s measured,
# gptme/gptme#5726). It runs once per catalog cache window, so allow it the
# same order of time the in-process provider takes, while still bounding a
# hung CLI.
_CLI_DISCOVER_TIMEOUT_SECONDS = 600
# Transcripts read at the same time through the gptme-sessions command.
_CLI_READERS = 4
# How long a failed ``discover --help`` is remembered before it is tried again.
_CLI_HELP_RETRY_SECONDS = 300.0


# Runs a command that the kernel ends when the server dies, even by SIGKILL: a
# scan of a long history otherwise keeps reading the disk for nobody. Set in the
# child after exec, because preexec_fn can deadlock in a threaded server.
# argv: server PID, command...
_RUN_TIED_TO_PARENT = """
import ctypes, os, signal, sys
ctypes.CDLL(None).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
if os.getppid() == int(sys.argv[1]):  # else the server died before prctl
    os.execvp(sys.argv[2], sys.argv[2:])
"""


def _tied_to_server(cmd: list[str]) -> list[str]:
    """Wrap *cmd* so that it does not outlive this process (Linux only)."""
    if not sys.executable or sys.platform != "linux" or getattr(sys, "frozen", False):
        # No interpreter to wrap with (embedded hosts report "" or None), no
        # prctl, or sys.executable is gptme itself.
        return cmd
    if shutil.which(cmd[0]) is None:
        return cmd  # let the caller see FileNotFoundError
    wrapper = [sys.executable, "-I", "-S", "-c", _RUN_TIED_TO_PARENT]
    return [*wrapper, str(os.getpid()), *cmd]


class CLIExternalSessionProvider:
    """Fallback provider that shells out to the ``gptme-sessions`` CLI.

    Used when the ``gptme_sessions`` Python package is not importable from
    gptme's environment (e.g. installed via ``uv tool install`` which creates
    an isolated venv), but the CLI binary *is* available in PATH.

    Requires ``gptme-sessions`` >= 0.1.0 with the ``transcript`` subcommand.
    """

    def __init__(self) -> None:
        self._discover_help: str | None = None
        self._help_retry_at = 0.0
        self._help_lock = threading.Lock()

    @property
    def capabilities(self) -> dict[str, bool]:
        caps: dict[str, bool] = {
            "external_session_catalog": True,
            "external_session_transcript": True,
        }
        if _adapters_can_steer():
            caps["external_session_steer"] = True
        return caps

    def _run_cli(self, args: list[str], timeout: int = 60) -> str | None:
        """Run a gptme-sessions CLI command and return stdout, or None on failure."""
        try:
            result = subprocess.run(
                _tied_to_server(["gptme-sessions", *args]),
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            if result.returncode != 0:
                logger.warning(
                    "gptme-sessions %s failed (exit %d): %s",
                    " ".join(args),
                    result.returncode,
                    result.stderr.strip()[:200],
                )
                return None
            return result.stdout
        except subprocess.TimeoutExpired:
            logger.warning(
                "gptme-sessions %s timed out after %ds", " ".join(args), timeout
            )
            return None
        except FileNotFoundError:
            logger.warning("gptme-sessions not found in PATH")
            return None

    def _discover_supports(self, option: str) -> bool:
        """Whether the installed CLI's ``discover`` has *option*."""
        with self._help_lock:  # requests that arrive together share one call
            if self._discover_help is None and time.monotonic() >= self._help_retry_at:
                self._discover_help = self._run_cli(["discover", "--help"], timeout=10)
                # Try again later: without the options a scan reads the whole history.
                self._help_retry_at = time.monotonic() + _CLI_HELP_RETRY_SECONDS
            return option in (self._discover_help or "")

    def _discover_paths(
        self, days: int, cc_newest: int | None = None, cc_undated: bool = False
    ) -> list[dict]:
        """Discover sessions via CLI, returning raw session dicts with path+harness.

        See :meth:`ExternalSessionProvider._discover_paths` for the options.
        """
        args = ["discover", "--since", f"{days}d", "--json"]
        if cc_undated and self._discover_supports("--cc-undated"):
            args.append("--cc-undated")
        elif cc_newest is not None and self._discover_supports("--cc-newest"):
            args += ["--cc-newest", str(cc_newest)]
        output = self._run_cli(args, timeout=_CLI_DISCOVER_TIMEOUT_SECONDS)
        if not output:
            raise ExternalSessionScanError(
                "gptme-sessions discovery failed or returned no output"
            )
        try:
            data = json.loads(output)
            if not isinstance(data, dict) or not isinstance(data.get("sessions"), list):
                raise ValueError("expected a sessions list")
            sessions = data["sessions"]
            if not all(isinstance(s, dict) for s in sessions):
                raise ValueError("expected session objects")
        except ValueError as e:
            raise ExternalSessionScanError(
                "Invalid gptme-sessions discovery response"
            ) from e
        # Exclude sessions under this server's own logs dir — they are already
        # served as native conversations (see ExternalSessionProvider._discover_paths).
        own_logs_dir = _own_logs_dir()
        if own_logs_dir:
            sessions = [
                s for s in sessions if not _path_is_under(s.get("path"), own_logs_dir)
            ]
        # gptme discovery reports session *directories*, but the `transcript`
        # subcommand only accepts files — resolve to the conversation.jsonl
        # inside (mirrors ExternalSessionProvider._discover_paths). Without
        # this every remaining gptme session logs a CLI usage error and is
        # skipped.
        normalized: list[dict] = []
        for s in sessions:
            path = s.get("path")
            if path and Path(path).is_dir():
                jsonl = Path(path) / "conversation.jsonl"
                if not jsonl.exists():
                    logger.debug(
                        "gptme session dir has no conversation.jsonl, skipping: %s",
                        path,
                    )
                    continue
                s = {**s, "path": str(jsonl)}
            normalized.append(s)
        return normalized

    def _read_transcript_cli(self, path: str) -> dict | None:
        """Read a transcript via CLI, returning the full JSON dict."""
        output = self._run_cli(["transcript", str(path), "--json"], timeout=10)
        if not output:
            return None
        try:
            return json.loads(output)
        except json.JSONDecodeError:
            logger.warning("Failed to parse transcript JSON for %s", path)
            return None

    @staticmethod
    def _cli_mtime(s: dict) -> float:
        """Get mtime from a session dict, returning 0 on any filesystem error."""
        path = s.get("path")
        if not path:
            return 0
        try:
            return os.path.getmtime(str(path))
        except OSError:
            return 0

    def list_sessions(
        self, limit: int = 100, days: int = 30
    ) -> SessionScan[ExternalSessionCatalogItem]:
        items: SessionScan[ExternalSessionCatalogItem] = SessionScan()
        # Cap the number of sessions we process to avoid hanging on 30k+ sessions.
        # Process at most limit * 3 paths to allow for unreadable transcripts
        # while still hitting the target count.
        max_paths = max(limit * 3, 500)
        # One path more than the cap shows truncation.
        sessions = self._discover_paths(days, cc_newest=max_paths + 1)

        # Sort by mtime descending (most recent first) so the most relevant
        # sessions are processed early under the cap. _cli_mtime handles
        # missing files internally so the sort always completes.
        sessions.sort(key=self._cli_mtime, reverse=True)
        items.truncated = len(sessions) > max_paths
        candidates = sessions[:max_paths]
        paths = [str(s["path"]) for s in candidates if s.get("path")]
        if candidates and not paths:
            raise ExternalSessionScanError(
                "External session discovery returned no transcript paths"
            )
        # Each read is a process of its own, so a few run side by side.
        found, unread = _read_newest(
            paths, self._read_transcript_cli, limit, workers=_CLI_READERS
        )
        items.extend(found)
        items.truncated |= unread
        _raise_if_no_transcript_readable(len(paths), items)
        items.sort(key=lambda item: item.activity_timestamp, reverse=True)
        items.truncated |= len(items) > limit
        del items[limit:]
        return items

    def get_session(self, external_id: str, days: int = 30) -> dict | None:
        # The ID is a hash of the path, so only the matching transcript is read.
        for session in self._discover_paths(days, cc_undated=True):
            path = session.get("path")
            if not path:
                continue
            if _make_external_session_id(path) != external_id:
                continue
            try:
                transcript = self._read_transcript_cli(path)
                if transcript is None:
                    continue
            except Exception:
                logger.warning(
                    "Skipping unreadable external session transcript (CLI) during detail lookup: %s",
                    path,
                    exc_info=True,
                )
                continue
            # Keep trajectory_path consistent with the catalog listing (the ID
            # is derived from this string in both places).
            transcript["trajectory_path"] = str(path)
            transcript["capabilities"] = _with_adapter_capabilities(
                list(transcript.get("capabilities") or []), str(path)
            )
            return {
                "id": _make_external_session_id(path),
                "transcript": transcript,
            }
        return None


_MISSING_MODULE_RE = re.compile(r"No module named '([\w.]+)'")


def _missing_module_from_text(text: str) -> str | None:
    match = _MISSING_MODULE_RE.search(text)
    return match.group(1) if match else None


def _probe_cli_transcript_command() -> tuple[bool, str | None, str | None]:
    """Probe the installed CLI for the ``transcript`` subcommand.

    Returns ``(ok, reason, diagnostic)``. On failure, ``reason`` is
    ``cli_broken`` (the CLI crashes on startup, e.g. a missing dependency) or
    ``cli_outdated`` (it runs but lacks ``transcript``). ``diagnostic`` only
    ever contains a module name or exit code, never environment values.
    """
    try:
        result = subprocess.run(
            ["gptme-sessions", "transcript", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, "cli_broken", "gptme-sessions CLI timed out"
    except FileNotFoundError:
        return False, "not_installed", None
    if result.returncode == 0:
        return True, None, None
    stderr = result.stderr or ""
    missing = _missing_module_from_text(stderr)
    if missing or "Traceback" in stderr:
        if missing:
            return (
                False,
                "cli_broken",
                f"gptme-sessions CLI cannot import module '{missing}'",
            )
        return (
            False,
            "cli_broken",
            f"gptme-sessions CLI failed to start (exit {result.returncode})",
        )
    return False, "cli_outdated", "gptme-sessions CLI lacks the 'transcript' command"


def _cli_has_transcript_command() -> bool:
    """Check if the installed gptme-sessions CLI has the ``transcript`` subcommand."""
    return _probe_cli_transcript_command()[0]


#: gptme-sessions ships from gptme-contrib and is not published on PyPI, so
#: hints must name the git source; a bare ``gptme-sessions`` spec cannot resolve.
GPTME_SESSIONS_SOURCE = (
    "git+https://github.com/gptme/gptme-contrib#subdirectory=packages/gptme-sessions"
)

#: Safe, user-facing setup hints per unavailability reason.
_UNAVAILABLE_HINTS: dict[str, str] = {
    "not_installed": (
        "Install gptme-sessions into gptme's Python environment "
        f'(e.g. pip install "{GPTME_SESSIONS_SOURCE}"), or put a gptme-sessions '
        f'CLI on the server\'s PATH (e.g. uv tool install "{GPTME_SESSIONS_SOURCE}"), '
        "then retry."
    ),
    "import_failed": (
        "gptme-sessions is installed in gptme's Python environment but cannot "
        "be imported. Reinstall it with its dependencies "
        f'(e.g. pip install --force-reinstall "{GPTME_SESSIONS_SOURCE}"), then retry.'
    ),
    "cli_broken": (
        "The gptme-sessions CLI on the server's PATH fails to start. Reinstall "
        f'it (e.g. uv tool install --reinstall "{GPTME_SESSIONS_SOURCE}"), then retry.'
    ),
    "cli_outdated": (
        "The gptme-sessions CLI on the server's PATH is too old. Upgrade it "
        "(e.g. uv tool upgrade gptme-sessions), then retry."
    ),
}


@dataclass(frozen=True)
class ExternalSessionProviderStatus:
    """Outcome of external-session provider detection.

    ``reason``/``diagnostics`` explain an absent provider so clients can tell
    "provider missing or broken" apart from "no history". Diagnostics hold
    only module names, exit codes and fixed text — no environment values.
    """

    provider: ExternalSessionProvider | CLIExternalSessionProvider | None
    kind: str | None = None  # "python" | "cli" when available
    reason: str | None = None  # unavailability code when provider is None
    diagnostics: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Project detection into the unified session catalog's provider contract."""
        return {
            "name": "gptme-sessions",
            "status": "available" if self.provider is not None else "unavailable",
            "mode": self.kind,
            "reason": self.reason,
        }

    def unavailable_error(self) -> dict:
        reason = self.reason or "provider_unavailable"
        return {
            "code": reason,
            "message": "External session provider unavailable",
            "hint": _UNAVAILABLE_HINTS.get(
                reason, "Install gptme-sessions on the server, then retry."
            ),
            "diagnostics": list(self.diagnostics),
        }


def _detect_external_session_provider() -> ExternalSessionProviderStatus:
    diagnostics: list[str] = []

    # Preferred: direct Python import
    python_reason = "not_installed"
    try:
        return ExternalSessionProviderStatus(ExternalSessionProvider(), kind="python")
    except ImportError as e:
        missing = getattr(e, "name", None) or _missing_module_from_text(str(e))
        if missing == "gptme_sessions":
            diagnostics.append("gptme_sessions is not importable by the server")
        else:
            # The package exists but one of its dependencies is missing/broken
            # (e.g. yaml) — a different fix than "not installed".
            python_reason = "import_failed"
            diagnostics.append(
                f"gptme_sessions import failed: missing module '{missing}'"
                if missing
                else f"gptme_sessions import failed ({type(e).__name__})"
            )

    # Fallback: CLI-based provider
    if not shutil.which("gptme-sessions"):
        diagnostics.append("gptme-sessions CLI not found on the server's PATH")
        return ExternalSessionProviderStatus(
            None, reason=python_reason, diagnostics=diagnostics
        )

    ok, cli_reason, cli_diagnostic = _probe_cli_transcript_command()
    if ok:
        logger.info(
            "gptme_sessions Python package not importable, but gptme-sessions CLI found "
            "in PATH with transcript support — using CLI-based external session provider. "
            "For better performance, install gptme-sessions into gptme's Python environment."
        )
        return ExternalSessionProviderStatus(CLIExternalSessionProvider(), kind="cli")

    if cli_diagnostic:
        diagnostics.append(cli_diagnostic)
    logger.warning("External session provider unavailable: %s", "; ".join(diagnostics))
    # A broken Python install is the more specific problem to report first.
    reason = (
        python_reason if python_reason == "import_failed" else cli_reason
    ) or python_reason
    return ExternalSessionProviderStatus(None, reason=reason, diagnostics=diagnostics)


#: How long a *failed* detection is reused before re-probing. Successful
#: detection is cached for the process lifetime; failures expire so that
#: installing/repairing gptme-sessions is picked up without a restart.
UNAVAILABLE_DETECTION_TTL_SECONDS = 30.0

#: Guards the cache fields below; never held while a probe runs.
_status_lock = threading.Lock()
#: Serializes detection. The CLI fallback can take ~10 s, so callers that
#: already hold a (stale) failed detection must not queue behind it.
_probe_lock = threading.Lock()
#: (probe sequence number, probe start time, status) of the last cached probe.
_status_cache: tuple[int, float, ExternalSessionProviderStatus] | None = None
_probe_seq = 0  # probes started
_reset_gen = 0  # cache resets; a probe that straddles a reset is not cached


def _cached_status_is_fresh(
    cached: tuple[int, float, ExternalSessionProviderStatus], now: float
) -> bool:
    _, cached_at, status = cached
    return (
        status.provider is not None
        or now - cached_at < UNAVAILABLE_DETECTION_TTL_SECONDS
    )


def reset_external_session_provider_cache() -> None:
    """Forget the cached detection so the next lookup re-probes."""
    global _status_cache, _reset_gen
    with _status_lock:
        _status_cache = None
        _reset_gen += 1


def get_external_session_provider_status(
    refresh: bool = False,
) -> ExternalSessionProviderStatus:
    """Detect (or reuse the cached detection of) the external session provider.

    Detection order:
    1. Python import (``gptme_sessions`` package in gptme's env) — fastest, no subprocess overhead
    2. CLI fallback (``gptme-sessions`` binary in PATH with ``transcript`` subcommand)
    3. Unavailable — with a reason code and safe diagnostics

    Only one probe runs at a time. While it runs, a caller holding an expired
    failed detection gets that detection back immediately instead of waiting;
    a caller with no detection yet waits and reuses the result, and ``refresh``
    waits for a probe that started after its request.
    """
    global _status_cache, _probe_seq
    with _status_lock:
        cached = _status_cache
        seq_at_request = _probe_seq
    if (
        not refresh
        and cached is not None
        and _cached_status_is_fresh(cached, time.monotonic())
    ):
        return cached[2]
    if not refresh and cached is not None:
        if not _probe_lock.acquire(blocking=False):
            return cached[2]
    else:
        _probe_lock.acquire()
    try:
        with _status_lock:
            current = _status_cache
            # Reuse what another caller probed while we waited: any fresh
            # detection, or for ``refresh`` one that started after the request.
            if current is not None and (
                current[0] > seq_at_request
                if refresh
                else _cached_status_is_fresh(current, time.monotonic())
            ):
                return current[2]
            _probe_seq += 1
            my_seq = _probe_seq
            reset_gen = _reset_gen
        started = time.monotonic()
        status = _detect_external_session_provider()
        with _status_lock:
            if _reset_gen == reset_gen:
                _status_cache = (my_seq, started, status)
        return status
    finally:
        _probe_lock.release()


def get_external_session_provider() -> (
    ExternalSessionProvider | CLIExternalSessionProvider | None
):
    """Return the external session provider, or ``None`` when unavailable.

    See :func:`get_external_session_provider_status` for detection details
    and the reason a provider is missing.
    """
    return get_external_session_provider_status().provider
