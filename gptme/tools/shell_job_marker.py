"""A file per unreported background job, so that a restart does not lose it silently.

A server tells the user when a background job ends, but it knows its jobs only in
memory. Each job of a server conversation therefore leaves a small file until its
result is in the conversation, locked by the server. The lock goes with the process, however that ends, so
a file that nobody locks is a job that nobody reports any more.
"""

import json
import logging
import threading
from collections.abc import Iterator
from io import FileIO
from pathlib import Path

from ..util.output_storage import (
    TOOL_OUTPUTS_DIRNAME,
    PrivateOutputFile,
    UnsafeOutputPathError,
    open_private_output_file,
)

logger = logging.getLogger(__name__)

_OUTPUT_TYPE = "shell-jobs"
_PREFIX = "running-job-"
_MAX_COMMAND = 500

_lock = threading.Lock()
# (logdir, job id) of the jobs that run in this process, with their locked files
_markers: dict[tuple[Path, int], PrivateOutputFile] = {}


def mark_running(logdir: Path | None, job_id: int, command: str, branch: str) -> None:
    """Note on disk that this job runs. Best effort: the job matters more."""
    if logdir is None:
        return
    if len(command) > _MAX_COMMAND:
        command = command[:_MAX_COMMAND] + " …"
    from ..logmanager import LogManager

    data = json.dumps(
        {
            "id": job_id,
            "command": command,
            "branch": branch,
            "conversation": logdir.name,
        }
    ).encode()
    try:
        mark = open_private_output_file(logdir, _OUTPUT_TYPE, f"{_PREFIX}{job_id}.json")
        try:
            # Locked before it has content: another server never reads it as lost.
            LogManager._platform_lock(FileIO(mark.fileno(), closefd=False))
            mark.append(data)
        except OSError:
            mark.close()
            _remove(mark.path)
            raise
    except (OSError, UnsafeOutputPathError):
        logger.warning("Could not note that job #%s is running", job_id, exc_info=True)
        return
    with _lock:
        _markers[logdir, job_id] = mark


def mark_ended(logdir: Path | None, job_id: int) -> None:
    """The conversation has the job's result, or no longer waits for it."""
    if logdir is None:
        return
    with _lock:
        mark = _markers.pop((logdir, job_id), None)
    if mark is not None:
        try:
            mark.close()  # Windows does not remove an open file
        except OSError:  # the final fsync; the descriptor is closed regardless
            logger.warning("Could not sync %s", mark.path, exc_info=True)
        _remove(mark.path)


def _remove(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.warning("Could not remove %s", path, exc_info=True)


def has_marks(logdir: Path) -> bool:
    """Whether any job of the conversation, lost or not, is unreported."""
    return any(_marks(logdir))


def _marks(logdir: Path) -> Iterator[Path]:
    return (logdir / TOOL_OUTPUTS_DIRNAME / _OUTPUT_TYPE).glob(f"{_PREFIX}*.json")


def lost_jobs(logdir: Path) -> list[tuple[Path, dict]]:
    """The jobs whose server ended before it could report them, by id."""
    from ..logmanager import LogManager

    jobs = []
    for path in _marks(logdir):
        if path.is_symlink():
            continue
        try:
            with path.open("rb", buffering=0) as file:
                try:
                    LogManager._platform_lock(file)
                except OSError:
                    continue  # its server, this one or another, still runs
                LogManager._platform_unlock(file)
                job = json.loads(file.read())
            if job["conversation"] != logdir.name:
                continue  # copied by /fork; the job belongs to the original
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
