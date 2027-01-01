"""A sign-in survives a read error that turns into missing or denied."""

from __future__ import annotations

import asyncio
import errno
import os
import pathlib
import shutil
from typing import TYPE_CHECKING

import pytest
from test_mcp_oauth_refresh import URL, Session

if TYPE_CHECKING:
    from pathlib import Path

from gptme.mcp.oauth import (
    OAuthLoginUnavailable,
    close_oauth_provider,
    token_storage_path,
)


class _ReadFaults:
    """Reading the token file raises ``errors`` in turn, then ``then`` while set.

    Every read of the file counts, whichever reader makes it, as when the disk
    or mount under it fails.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch, path: Path) -> None:
        self.errors: list[OSError] = []
        self.then: OSError | None = None
        self.failed = 0
        real = pathlib.Path.read_text

        def read_text(p: pathlib.Path, *args, **kwargs) -> str:
            if p == path and (self.errors or self.then is not None):
                self.failed += 1
                raise self.errors.pop(0) if self.errors else self.then  # type: ignore[misc]
            return real(p, *args, **kwargs)

        monkeypatch.setattr(pathlib.Path, "read_text", read_text)


def _eio() -> OSError:
    return OSError(errno.EIO, "Input/output error")


def _missing_or_denied(kind: str, path: Path) -> OSError:
    if kind == "missing":
        return FileNotFoundError(errno.ENOENT, "No such file or directory", str(path))
    return PermissionError(errno.EACCES, "Permission denied", str(path))


@pytest.mark.parametrize("then", ["missing", "denied"])
@pytest.mark.parametrize("can_prompt", [True, False])
@pytest.mark.parametrize("running", [True, False])
def test_read_error_that_turns_into_missing_or_denied_keeps_the_sign_in(
    server, session, tmp_path: Path, monkeypatch, running, can_prompt, then
):
    """EIO, then ENOENT or EACCES, is a failing disk, not a missing sign-in."""

    async def run() -> None:
        first = session()
        assert await first.call() == 200
        path = token_storage_path("srv", URL, config_dir=tmp_path)
        saved = path.read_bytes()
        faults = _ReadFaults(monkeypatch, path)
        if running:
            first.expire()
            s = first
        else:
            close_oauth_provider(first.handler)
            server.access.clear()
            s = session(can_prompt)
        faults.errors = [_eio()]
        faults.then = _missing_or_denied(then, path)

        with pytest.raises(OSError, match="could not be read") as failed:
            await s.call()
        assert not isinstance(
            failed.value, (FileNotFoundError, PermissionError, OAuthLoginUnavailable)
        )
        assert "Input/output error" in str(failed.value)
        assert "no new sign-in was started" in str(failed.value)
        assert s.handler.last_error is failed.value
        assert faults.failed > 2  # read again after the change, too
        assert path.read_bytes() == saved
        assert server.sent_refresh == []
        assert (server.browser, server.registered) == (1, 1)

        # The original file is back: the same session renews what it kept.
        faults.then = None
        assert await s.call() == 200
        assert server.sent_refresh == ["r1"]
        assert server.misdelivered == []
        assert (server.browser, server.registered) == (1, 1)

    asyncio.run(run())


@pytest.mark.parametrize("then", ["missing", "denied"])
def test_file_back_within_the_retries_is_used(
    server, session, tmp_path: Path, monkeypatch, then
):
    """EIO, then missing or denied, then the file: no error and no new sign-in."""

    async def run() -> None:
        first = session()
        assert await first.call() == 200
        close_oauth_provider(first.handler)
        server.access.clear()
        path = token_storage_path("srv", URL, config_dir=tmp_path)
        # A new session, which has only the file to go by.
        s = session(can_prompt=False)
        faults = _ReadFaults(monkeypatch, path)
        faults.errors = [_eio(), _missing_or_denied(then, path)]

        assert await s.call() == 200
        assert s.handler.last_error is None
        assert faults.failed == 2
        assert server.sent_refresh == ["r1"]
        assert (server.browser, server.registered) == (1, 1)

    asyncio.run(run())


@pytest.mark.parametrize("then", ["missing", "denied"])
def test_missing_or_denied_on_its_own_still_means_sign_in_again(
    server, session, tmp_path: Path, monkeypatch, then
):
    """Without an earlier I/O error, the answer is final, as before."""

    async def run() -> None:
        first = session()
        assert await first.call() == 200
        path = token_storage_path("srv", URL, config_dir=tmp_path)
        faults = _ReadFaults(monkeypatch, path)
        close_oauth_provider(first.handler)
        server.access.clear()
        faults.then = _missing_or_denied(then, path)

        # Treated as no sign-in: registering is what a first use does.
        with pytest.raises(OAuthLoginUnavailable):
            await session(can_prompt=False).call()
        assert server.sent_refresh == []
        assert (server.browser, server.registered) == (1, 2)

    asyncio.run(run())


class _Mount:
    """Pretend ``root`` is a mounted filesystem that can be unmounted.

    While unmounted, every folder at or under ``root`` reports another device,
    as the folder a filesystem was mounted on does once it is uncovered.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
        self.unmounted = False
        real = os.stat

        def stat(p, *args, **kwargs):
            result = real(p, *args, **kwargs)
            if (
                self.unmounted
                and isinstance(p, (str, os.PathLike))
                and pathlib.Path(p).is_relative_to(root)
            ):
                fields = list(result[:10])
                fields[2] += 1  # st_dev
                return os.stat_result(fields)
            return result

        monkeypatch.setattr(os, "stat", stat)


@pytest.mark.parametrize("what", ["file", "folder"])
def test_sign_in_on_an_unmounted_filesystem_is_kept_until_it_is_back(
    server, session, tmp_path: Path, monkeypatch, what
):
    """A file the session used, gone with its filesystem, is not "no sign-in"."""

    async def run() -> None:
        s = session()
        assert await s.call() == 200
        path = token_storage_path("srv", URL, config_dir=tmp_path)
        folder = path.parent
        aside = tmp_path.parent / f"{tmp_path.name}-aside"
        mount = _Mount(monkeypatch, tmp_path)

        # Unmount: the file, or its whole folder, disappears with it.
        if what == "file":
            aside.mkdir()
            path.rename(aside / path.name)
        else:
            folder.rename(aside)
        mount.unmounted = True
        s.expire()
        with pytest.raises(OSError, match="could not be read") as failed:
            await s.call()
        assert "filesystem holding it is not available" in str(failed.value)
        assert not isinstance(failed.value, OAuthLoginUnavailable)
        assert server.sent_refresh == []
        assert (server.browser, server.registered) == (1, 1)
        assert not path.exists()  # nothing was written in its place

        # Mounted again: the same session renews what it kept.
        if what == "file":
            (aside / path.name).rename(path)
            aside.rmdir()
        else:
            # Locking recreated the folder on the uncovered mount point.
            assert {p.name for p in folder.iterdir()} <= {
                f".{path.name}.sign-in.lock",
                f".{path.name}.lock",
            }
            shutil.rmtree(folder)
            aside.rename(folder)
        mount.unmounted = False
        assert await s.call() == 200
        assert server.sent_refresh == ["r1"]
        assert server.misdelivered == []
        assert (server.browser, server.registered) == (1, 1)

    asyncio.run(run())


@pytest.mark.parametrize("what", ["file", "folder"])
@pytest.mark.parametrize("can_prompt", [True, False])
def test_deleted_sign_in_still_means_sign_in_again(
    server, tmp_path: Path, monkeypatch, what, can_prompt
):
    """Deleting the file or its folder on a filesystem that is still there."""

    async def run() -> None:
        s = Session(server, tmp_path, can_prompt)
        try:
            if can_prompt:
                assert await s.call() == 200
            else:
                # A first use with nothing saved: no sign-in to keep.
                with pytest.raises(OAuthLoginUnavailable):
                    await s.call()
                close_oauth_provider(s.handler)
                first = Session(server, tmp_path)
                assert await first.call() == 200
                close_oauth_provider(first.handler)
                s = Session(server, tmp_path, can_prompt)
                assert await s.call() == 200  # reads the saved token
            path = token_storage_path("srv", URL, config_dir=tmp_path)
            if what == "file":
                path.unlink()
            else:
                for child in path.parent.iterdir():
                    child.unlink()
                path.parent.rmdir()
            s.expire()
            if can_prompt:
                assert await s.call() == 200
                assert server.browser == 2
            else:
                with pytest.raises(OAuthLoginUnavailable):
                    await s.call()
                assert (server.browser, server.registered) == (1, 1)
            assert server.sent_refresh == []
        finally:
            close_oauth_provider(s.handler)

    asyncio.run(run())


@pytest.mark.parametrize("then", ["missing", "denied"])
def test_read_only_cache_read_error_then_missing_or_denied(
    server, session, read_only_cache, tmp_path: Path, monkeypatch, then
):
    """A read-only cache keeps its contract: it fails, then serves its token."""

    async def run() -> None:
        running = session()
        assert await running.call() == 200
        server.access.clear()
        assert await session(can_prompt=False).call() == 200  # saves a2
        read_only_cache("kept")
        path = token_storage_path("srv", URL, config_dir=tmp_path)
        saved = path.read_bytes()
        reader = session(can_prompt=False)
        faults = _ReadFaults(monkeypatch, path)
        faults.errors = [_eio()]
        faults.then = _missing_or_denied(then, path)
        with pytest.raises(OSError, match="could not be read"):
            await reader.call()
        assert path.read_bytes() == saved

        faults.then = None
        assert await reader.call() == 200
        assert path.read_bytes() == saved
        assert server.sent_refresh == ["r1"]
        assert (server.browser, server.registered) == (1, 1)

    asyncio.run(run())
