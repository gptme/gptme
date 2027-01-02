"""Get a bash on Windows computers that have none.

An ordinary Windows computer has no bash, so the shell tool could not run a
single command until the user installed Git for Windows. Instead, gptme asks once
and downloads the portable edition of Git for Windows into its own data directory.
Nothing else on the computer changes: no PATH entry, no registry key, no admin
rights. The desktop app's ``.exe`` uninstaller removes the directory again
(``tauri/src-tauri/windows/hooks.nsh``); the ``.msi`` has no such step.

Why this edition: MinGit is smaller (52 instead of 70 MB) but lacks everyday
programs such as ``sleep``, ``tee``, ``chmod`` and ``which``, and MinGit-busybox
has ``ash`` instead of bash. It is downloaded from the Git for Windows project
rather than shipped in the installer, which it would double in size.
"""

import contextlib
import hashlib
import logging
import os
import platform
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import NamedTuple

from platformdirs import user_data_dir

logger = logging.getLogger(__name__)


class _Download(NamedTuple):
    url: str
    sha256: str
    megabytes: int


_VERSION = "2.56.1.2"
_BASE_URL = "https://github.com/git-for-windows/git/releases/download/v2.56.1.windows.2"
# To update: take the version, sizes and digests from the release's asset list.
_DOWNLOADS = {
    "AMD64": _Download(
        f"{_BASE_URL}/PortableGit-{_VERSION}-64-bit.7z.exe",
        "61c3b2828a05e801c8b0f70abfd6df3d8af8c25dfd117d96aadb28f6f326f391",
        70,
    ),
    "ARM64": _Download(
        f"{_BASE_URL}/PortableGit-{_VERSION}-arm64.7z.exe",
        "6f417e0941afd7fb2db81ffea2984bb77b8df23e595cb183bc38fb3b6d43e30e",
        67,
    ),
}
_UNPACKED_MEGABYTES = 440
_IN_USE = "in-use"

_install_lock = threading.Lock()
_declined = False


def _install_root() -> Path:
    # Not get_data_dir(): the uninstaller has to know the place without asking.
    return Path(user_data_dir("gptme")) / "git-bash"


def installed_bash() -> str | None:
    """Return the path of the bash that gptme downloaded, if there is one."""
    # A finished install only: unpacking happens in a directory of another name.
    # Any version: an update of gptme must not ask for the download again.
    found = sorted(_install_root().glob("[0-9]*/bin/bash.exe"))
    return str(found[-1]) if found else None


def _fetch(download: _Download, target: Path) -> None:
    import requests

    digest = hashlib.sha256()
    with requests.get(download.url, stream=True, timeout=60) as response:
        response.raise_for_status()
        with target.open("wb") as file:
            for chunk in response.iter_content(1024 * 1024):
                digest.update(chunk)
                file.write(chunk)
    if digest.hexdigest() != download.sha256:
        raise RuntimeError("the downloaded file is not the expected one (checksum)")


def _run(command: list[str], timeout: float) -> int:
    # No pipes: a grandchild that keeps one open would outlast the timeout, as
    # subprocess.run() on Windows then waits for the end of the output.
    return subprocess.run(
        command,
        check=False,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=timeout,
    ).returncode


def _unpack(archive: Path, target: Path) -> None:
    """Run the self-extracting archive and check that its bash works."""
    # It knows no other options, and exits with an error for any.
    if code := _run([str(archive), "-y", f"-o{target}"], timeout=600):
        raise RuntimeError(f"unpacking failed (exit code {code})")
    trial = 'test "$(echo $((40 + 2)) | cat)" = 42'
    if code := _run([str(target / "bin" / "bash.exe"), "-c", trial], timeout=60):
        raise RuntimeError(f"the unpacked bash does not run (exit code {code})")


def _move_into_place(source: Path, target: Path) -> None:
    # A virus scanner may still hold the new files open for a moment.
    for attempt in range(20):
        try:
            source.rename(target)
            return
        except OSError:
            if target.exists():  # another gptme was faster
                return
            if attempt == 19:
                raise
            time.sleep(0.5)


def _discard(work: Path) -> None:
    """Remove a download directory, or mark what is left for the next attempt."""
    shutil.rmtree(work, ignore_errors=True)
    if work.exists():  # a virus scanner holds a file open; see _move_into_place
        with contextlib.suppress(OSError):
            (work / _IN_USE).touch()


def _remove_leftovers(root: Path) -> None:
    """Remove what a gptme that was closed during the download left behind."""
    for in_use in root.glob(f"unpack-*/{_IN_USE}"):
        try:
            # Windows refuses this while the gptme that opened the file runs.
            in_use.unlink()
        except OSError:
            continue
        _discard(in_use.parent)


def install_bash(download: _Download) -> None:
    """Download, check and unpack bash.

    What a failed attempt cannot remove yet goes with the next one.
    """
    root = _install_root()
    with _install_lock:
        if installed_bash():
            return
        root.mkdir(parents=True, exist_ok=True)
        _remove_leftovers(root)
        free = shutil.disk_usage(root).free // 1_000_000
        needed = download.megabytes + _UNPACKED_MEGABYTES
        if free < needed:
            raise RuntimeError(f"it needs {needed} MB of disk space, {free} MB is free")
        work = Path(tempfile.mkdtemp(prefix="unpack-", dir=root))
        try:
            with (work / _IN_USE).open("wb"):  # see _remove_leftovers
                archive = work / "git.exe"
                _fetch(download, archive)
                _unpack(archive, work / "git")
                _move_into_place(work / "git", root / _VERSION)
        finally:
            _discard(work)


def offer_bash() -> str | None:
    """Ask whether to download bash, and do it.

    Returns None when bash is there now, or else a message that says why not.
    """
    from ..config import get_config  # fmt: skip
    from ..hooks.elicitation import ElicitationRequest, elicit  # fmt: skip

    global _declined
    # Another conversation may be downloading it: wait for that, don't ask again.
    with _install_lock:
        if installed_bash():
            return None
    manual = (
        "The shell tool needs bash, which this computer does not have. The user can"
        " install Git for Windows (https://git-scm.com/download/win), which includes it"
    )
    download = _DOWNLOADS.get(platform.machine().upper())
    chat = get_config().chat
    if download is None or (chat is not None and not chat.interactive):
        return f"{manual}."
    if _declined:
        return f"{manual}, or restart gptme to be asked about the download again."

    response = elicit(
        ElicitationRequest(
            type="confirmation",
            prompt=f"Download Bash ({download.megabytes} MB) so that gptme can run commands?",
            description=(
                "gptme runs commands in Bash, which this computer does not have yet."
                " It comes from the Git for Windows project on github.com, takes"
                f" {_UNPACKED_MEGABYTES} MB on disk and is used by gptme only."
                " You are asked once; it can take a few minutes."
            ),
        )
    )
    if response.unavailable:
        return f"{manual}."
    if response.cancelled:  # Stop or Ctrl+C, which is not a "no"
        return f"The question about downloading bash was cancelled. {manual}."
    if response.value != "yes":
        _declined = True
        return f"The user did not want to download bash. {manual}, or restart gptme to be asked again."

    logger.info("Downloading bash from %s", download.url)
    try:
        install_bash(download)
    except (OSError, RuntimeError, subprocess.SubprocessError) as e:
        logger.warning("Could not install bash: %s", e)
        return f"Bash could not be downloaded: {e}. Running a command again asks again. {manual}."
    return None


def bash_missing() -> bool:
    """Whether this is a Windows computer without a bash that gptme can run."""
    if os.name != "nt":
        return False
    from .bash_cmd import find_bash

    return find_bash() is None
