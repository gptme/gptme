"""A file per unreported background job, so that a restart does not lose it silently.

A server tells the user when a background job ends, but it knows its jobs only in
memory. Each job of a server conversation therefore leaves a small file until its
result is in the conversation, locked by the server. The lock goes with the process, however that ends, so
a file that nobody locks is a job that nobody reports any more.
"""

import json
import logging
import os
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
# Who started each of them. A job ID is reused once its conversation is reset, so
# a late ``mark_ended`` for the old job must not take the new job's file.
_owners: dict[tuple[Path, int], object] = {}
# Reported lost jobs whose file could not be removed: not reported again.
_reported: set[Path] = set()


def mark_running(
    logdir: Path | None,
    job_id: int,
    command: str,
    branch: str,
    owner: object = None,
) -> None:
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
            _discard(mark)
            raise
    except (OSError, UnsafeOutputPathError):
        logger.warning("Could not note that job #%s is running", job_id, exc_info=True)
        return
    with _lock:
        _markers[logdir, job_id] = mark
        _owners[logdir, job_id] = owner


def mark_ended(logdir: Path | None, job_id: int, owner: object = None) -> None:
    """The conversation has the job's result, or no longer waits for it.

    With ``owner``, only the file that this job left is taken.
    """
    if logdir is None:
        return
    key = (logdir, job_id)
    with _lock:
        if owner is not None and _owners.get(key) is not owner:
            return
        mark = _markers.pop(key, None)
        _owners.pop(key, None)
    if mark is not None:
        _discard(mark)


def _discard(mark: PrivateOutputFile) -> None:
    # Emptied first: a file that cannot be removed then reads as one that nobody can
    # complete, which no server reports, whichever process reads it later.
    try:
        mark.replace(b"")
    except OSError:
        logger.warning("Could not empty %s", mark.path, exc_info=True)
    # Gone before it is unlocked, or another server takes the job for lost.
    # Windows does not remove an open file, so there it has to go after.
    removed = os.name == "nt" or _remove(mark.path)
    try:
        mark.close()
    except OSError:  # the final fsync; the descriptor is closed regardless
        logger.warning("Could not sync %s", mark.path, exc_info=True)
    if os.name == "nt":
        removed = _remove(mark.path)
    if not removed:
        # Its result is in the conversation; the file must not be taken for a lost job.
        _reported.add(mark.path)


def _remove(path: Path) -> bool:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.warning("Could not remove %s", path, exc_info=True)
        return False
    return True


def has_marks(logdir: Path) -> bool:
    """Whether any job of the conversation, lost or not, is unreported."""
    return any(_marks(logdir))


def _marks(logdir: Path) -> Iterator[Path]:
    directory = logdir / TOOL_OUTPUTS_DIRNAME / _OUTPUT_TYPE
    # open_private_output_file refuses a symlinked directory; so does reading here.
    if directory.parent.is_symlink() or directory.is_symlink():
        return iter(())
    return (
        path for path in directory.glob(f"{_PREFIX}*.json") if path not in _reported
    )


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
                data = file.read()
            if not path.exists():
                continue  # reported while we opened it
            job = json.loads(data)
            if job["conversation"] != logdir.name:
                _remove(path)  # copied by /fork; the job belongs to the original
                continue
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
        except OSError:
            logger.warning("Could not read %s", path, exc_info=True)
        except (ValueError, KeyError, TypeError):
            # Its server ended while writing it. Nobody can complete it now.
            logger.warning("Removing unreadable %s", path, exc_info=True)
            _remove(path)
    return sorted(jobs, key=lambda item: item[1]["id"])


def forget_lost_job(path: Path) -> None:
    """It has been reported. If its file stays, this process does not report it again."""
    if _remove(path):
        return
    _reported.add(path)
    # Emptied, as _discard does, so that no later process reports it again.
    try:
        if not path.is_symlink():
            with path.open("r+b", buffering=0) as file:
                file.truncate(0)
    except OSError:
        logger.warning("Could not empty %s", path, exc_info=True)
