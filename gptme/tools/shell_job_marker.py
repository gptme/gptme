"""A file per running background job, so that a restart does not lose the job silently.

A server tells the user when a background job ends, but it knows its jobs only in
memory. Each job of a server conversation therefore leaves a small file while it
runs. A file from before this process started is a job that nobody reports any more.
"""

import json
import logging
import threading
from pathlib import Path

from ..util.output_storage import (
    TOOL_OUTPUTS_DIRNAME,
    UnsafeOutputPathError,
    _write_private_output,
)

logger = logging.getLogger(__name__)

_PREFIX = "running-job-"
_MAX_COMMAND = 500

_lock = threading.Lock()
# (logdir, job id) of the jobs that run in this process
_markers: dict[tuple[Path, int], Path] = {}


def _jobs_dir(logdir: Path) -> Path:
    return logdir / TOOL_OUTPUTS_DIRNAME / "shell-jobs"


def mark_running(logdir: Path | None, job_id: int, command: str, branch: str) -> None:
    """Note on disk that this job runs. Best effort: the job matters more."""
    if logdir is None:
        return
    if len(command) > _MAX_COMMAND:
        command = command[:_MAX_COMMAND] + " …"
    data = json.dumps({"id": job_id, "command": command, "branch": branch}).encode()
    try:
        path = _write_private_output(
            logdir, _jobs_dir(logdir) / f"{_PREFIX}{job_id}.json", data
        )
    except (OSError, UnsafeOutputPathError):
        logger.warning("Could not note that job #%s is running", job_id, exc_info=True)
        return
    with _lock:
        _markers[logdir, job_id] = path


def mark_ended(logdir: Path | None, job_id: int) -> None:
    """The job ended, and this process will say so."""
    if logdir is None:
        return
    with _lock:
        path = _markers.pop((logdir, job_id), None)
    if path is not None:
        _remove(path)


def _remove(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.warning("Could not remove %s", path, exc_info=True)


def lost_jobs(logdir: Path) -> list[tuple[Path, dict]]:
    """The jobs that ran in an earlier process and were never reported, by id."""
    with _lock:
        ours = set(_markers.values())
    jobs = []
    for path in _jobs_dir(logdir).glob(f"{_PREFIX}*.json"):
        if path in ours or path.is_symlink():
            continue
        try:
            job = json.loads(path.read_bytes())
            jobs.append(
                (
                    path,
                    {
                        "id": int(job["id"]),
                        "command": str(job["command"]),
                        "branch": str(job["branch"]),
                    },
                )
            )
        except (OSError, ValueError, KeyError, TypeError):
            logger.warning("Ignoring unreadable %s", path, exc_info=True)
    return sorted(jobs, key=lambda item: item[1]["id"])


def forget_lost_job(path: Path) -> None:
    """It has been reported."""
    _remove(path)
