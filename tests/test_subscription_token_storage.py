"""Subscription OAuth token files are written privately and atomically.

Regression for #5218 item 6: ``write_text`` then ``chmod`` left the refresh
token at 0644 until the chmod ran, and a failed write truncated the previous
login after the server-side refresh token was already spent.
"""

import errno
import json
import os
import stat
from pathlib import Path

import pytest

from gptme.llm import llm_grok_subscription as grok
from gptme.llm import llm_openai_subscription as oai


def _oai_auth(tag: str):
    return oai.SubscriptionAuth(
        access_token=f"access-{tag}",
        refresh_token=f"refresh-{tag}",
        account_id="acct",
        expires_at=9_999_999_999.0,
    )


def _grok_auth(tag: str):
    return grok.SubscriptionAuth(
        access_token=f"access-{tag}",
        refresh_token=f"refresh-{tag}",
        expires_at=9_999_999_999.0,
    )


CASES = [
    pytest.param(oai, _oai_auth, "openai_subscription.json", id="openai"),
    pytest.param(grok, _grok_auth, "grok_subscription.json", id="grok"),
]


def _token_dir(tmp_path):
    return tmp_path / "gptme" / "oauth"


@pytest.mark.skipif(os.name != "posix", reason="st_mode is not an ACL on Windows")
@pytest.mark.parametrize(("mod", "make", "fname"), CASES)
def test_token_bytes_are_never_wider_than_0600(tmp_path, monkeypatch, mod, make, fname):
    """Every file holding the refresh token is 0600 while the bytes are on disk."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    old_umask = os.umask(0o022)
    observed: list[int] = []
    real_fdopen = os.fdopen

    class Spy:
        def __init__(self, stream):
            self._stream = stream

        def write(self, data):
            n = self._stream.write(data)
            self._stream.flush()
            observed.append(stat.S_IMODE(os.fstat(self._stream.fileno()).st_mode))
            return n

        def flush(self):
            self._stream.flush()

        def fileno(self):
            return self._stream.fileno()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self._stream.close()
            return False

    real_write_text = Path.write_text

    def spy_write_text(self, data, *a, **k):
        n = real_write_text(self, data, *a, **k)
        observed.append(stat.S_IMODE(self.stat().st_mode))
        return n

    monkeypatch.setattr(os, "fdopen", lambda fd, *a, **k: Spy(real_fdopen(fd, *a, **k)))
    monkeypatch.setattr(Path, "write_text", spy_write_text)
    try:
        mod._save_tokens(make("new"))
    finally:
        os.umask(old_umask)

    path = _token_dir(tmp_path) / fname
    assert json.loads(path.read_text())["refresh_token"] == "refresh-new"
    assert observed, "token bytes were never written"
    assert all(mode & 0o077 == 0 for mode in observed), [oct(m) for m in observed]
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


@pytest.mark.parametrize(("mod", "make", "fname"), CASES)
def test_failed_write_keeps_previous_token_file(
    tmp_path, monkeypatch, mod, make, fname
):
    """ENOSPC mid-save must leave the previous token file intact and no temp file."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    mod._save_tokens(make("old"))
    path = _token_dir(tmp_path) / fname

    real_fdopen = os.fdopen

    class FullDisk:
        # The file is already open (and, for write_text, truncated); writing fails.
        def __init__(self, stream):
            self._stream = stream

        def write(self, _data):
            raise OSError(28, "No space left on device")

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self._stream.close()
            return False

    def full_disk_write_text(self, _data, *a, **k):
        with self.open("w"):  # truncates, like the real write_text
            raise OSError(28, "No space left on device")

    monkeypatch.setattr(
        os, "fdopen", lambda fd, *a, **k: FullDisk(real_fdopen(fd, *a, **k))
    )
    monkeypatch.setattr(Path, "write_text", full_disk_write_text)
    with pytest.raises(OSError, match="No space"):
        mod._save_tokens(make("new"))
    monkeypatch.undo()

    assert json.loads(path.read_text())["refresh_token"] == "refresh-old"
    assert sorted(p.name for p in _token_dir(tmp_path).iterdir()) == [fname]


@pytest.mark.skipif(os.name != "posix", reason="symlinks need privileges on Windows")
@pytest.mark.parametrize(("mod", "make", "fname"), CASES)
def test_save_follows_a_symlinked_token_file(tmp_path, monkeypatch, mod, make, fname):
    """A user's symlinked token file stays a link and its target gets the tokens."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    target = tmp_path / "elsewhere" / fname
    target.parent.mkdir()
    target.write_text("{}")
    link = _token_dir(tmp_path) / fname
    link.parent.mkdir(parents=True)
    link.symlink_to(target)

    mod._save_tokens(make("new"))

    assert link.is_symlink()
    assert json.loads(target.read_text())["refresh_token"] == "refresh-new"
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    assert [p.name for p in target.parent.iterdir()] == [fname]


def test_write_private_text_closes_fd_and_leaves_no_temp_on_fdopen_failure(
    tmp_path, monkeypatch
):
    """If os.fdopen fails, the raw fd is closed and no temp file is left behind."""
    from gptme.util import file_write

    target = tmp_path / "secret.json"
    real_fdopen = os.fdopen
    opened: list[int] = []

    def failing_fdopen(fd, *a, **k):
        opened.append(fd)
        raise RuntimeError("fdopen failed")

    monkeypatch.setattr(os, "fdopen", failing_fdopen)
    try:
        with pytest.raises(RuntimeError, match="fdopen failed"):
            file_write.write_private_text(target, "{}")
    finally:
        monkeypatch.setattr(os, "fdopen", real_fdopen)

    assert opened, "os.fdopen was never reached"
    # The descriptor handed to fdopen must have been closed, not leaked.
    with pytest.raises(OSError, match="Bad file descriptor"):
        os.fstat(opened[0])
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("stage", ["mkstemp", "replace"])
@pytest.mark.parametrize("err", [errno.EBUSY, errno.EACCES])
def test_write_private_text_overwrites_in_place_when_replace_is_impossible(
    tmp_path, monkeypatch, stage, err
):
    """A bind-mounted token file (EBUSY) or a link into an unwritable dir
    (EACCES) cannot be replaced, but must still be updated, privately."""
    import tempfile

    from gptme.util import file_write

    target = tmp_path / "secret.json"
    target.write_text('{"refresh_token": "old-and-longer-than-new"}')
    target.chmod(0o644)

    def fail(*a, **k):
        raise OSError(err, os.strerror(err))

    if stage == "mkstemp":
        monkeypatch.setattr(tempfile, "mkstemp", fail)
    else:
        monkeypatch.setattr(os, "replace", fail)

    file_write.write_private_text(target, '{"refresh_token": "new"}')

    assert json.loads(target.read_text()) == {"refresh_token": "new"}
    if os.name == "posix":
        # os.chmod does not set POSIX permission bits on Windows.
        assert stat.S_IMODE(target.stat().st_mode) == 0o600
    assert [p.name for p in tmp_path.iterdir()] == ["secret.json"]


def test_overwrite_in_place_restores_original_after_partial_write(
    tmp_path, monkeypatch
):
    """A write that fails partway must not leave the token file as invalid JSON.

    The in-place fallback cannot be atomic, but it keeps the old bytes and
    restores them, because the provider has already spent the old refresh token
    by the time the save runs.
    """
    from gptme.util import file_write

    target = tmp_path / "secret.json"
    original = '{"refresh_token": "old-and-longer-than-new"}'
    target.write_text(original)

    def cannot_replace(*a, **k):
        raise OSError(errno.EBUSY, os.strerror(errno.EBUSY))

    monkeypatch.setattr(os, "replace", cannot_replace)

    real_write = os.write
    state = {"failed": False}

    def partial_write(fd, data):
        if not state["failed"]:
            state["failed"] = True
            real_write(fd, bytes(data[:20]))
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_write(fd, data)

    monkeypatch.setattr(file_write.os, "write", partial_write)

    with pytest.raises(OSError, match="No space left"):
        file_write.write_private_text(target, '{"refresh_token": "new"}')

    assert target.read_text() == original


def test_write_private_text_syncs_staged_bytes_before_replace(tmp_path, monkeypatch):
    """The new token reaches the staged file before its name is published."""
    from gptme.util import file_write

    target = tmp_path / "secret.json"
    target.write_text('{"refresh_token": "old"}')
    content = '{"refresh_token": "new"}'
    synced: list[int] = []
    real_fsync = os.fsync
    real_replace = os.replace

    def sync(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            return real_fsync(fd)  # the directory sync after the replace
        # flush must precede fsync, not just close after the rename.
        assert os.fstat(fd).st_size == len(content.encode("utf-8"))
        synced.append(os.fstat(fd).st_ino)
        real_fsync(fd)

    def replace(src, dst):
        assert os.stat(src).st_ino in synced
        return real_replace(src, dst)

    monkeypatch.setattr(file_write.os, "fsync", sync)
    monkeypatch.setattr(file_write.os, "replace", replace)
    file_write.write_private_text(target, content)
    assert target.read_text() == content


@pytest.mark.parametrize(
    "can_sync",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                os.name == "nt", reason="Windows cannot open a directory for fsync"
            ),
        ),
    ],
)
def test_write_private_text_syncs_directory_after_replace(
    tmp_path, monkeypatch, can_sync
):
    """Power loss must not revert the published name to the spent token."""
    from gptme.util import file_write

    target = tmp_path / "secret.json"
    target.write_text('{"refresh_token": "old"}')
    events: list[str] = []
    real_fsync = os.fsync
    real_replace = os.replace

    def sync(fd):
        info = os.fstat(fd)
        if stat.S_ISDIR(info.st_mode):
            assert info.st_ino == tmp_path.stat().st_ino
            events.append("dir")
        else:
            events.append("file")
        real_fsync(fd)

    def replace(src, dst):
        events.append("replace")
        return real_replace(src, dst)

    monkeypatch.setattr(file_write, "_CAN_FSYNC_DIRECTORY", can_sync)
    monkeypatch.setattr(file_write.os, "fsync", sync)
    monkeypatch.setattr(file_write.os, "replace", replace)
    file_write.write_private_text(target, '{"refresh_token": "new"}')
    assert events == (["file", "replace", "dir"] if can_sync else ["file", "replace"])
    assert json.loads(target.read_text()) == {"refresh_token": "new"}


def test_fsync_directory_is_skipped_where_unsupported(tmp_path, monkeypatch):
    """Windows cannot sync a directory, and some filesystems refuse to."""
    from gptme.util import file_write

    opened: list[object] = []
    closed: list[int] = []

    def track_open(path, *args, **kwargs):
        opened.append(path)
        return 123  # synthetic directory fd: portable to Windows too

    def refuse(fd):
        raise OSError(errno.EINVAL, "Invalid argument")

    with monkeypatch.context() as patch:
        patch.setattr(file_write.os, "open", track_open)
        patch.setattr(file_write.os, "close", closed.append)
        patch.setattr(file_write, "_CAN_FSYNC_DIRECTORY", False)
        file_write.fsync_directory(tmp_path)
        assert opened == []

        patch.setattr(file_write, "_CAN_FSYNC_DIRECTORY", True)
        patch.setattr(file_write.os, "fsync", refuse)
        file_write.fsync_directory(tmp_path)  # best effort: no error
    assert opened == [tmp_path]
    assert closed == [123]


@pytest.mark.parametrize("stage", ["open", "fsync", "close"])
def test_fsync_directory_ignores_oserrors(tmp_path, monkeypatch, stage):
    """Best-effort durability must not report a published file as a failed save."""
    from gptme.util import file_write

    events: list[str] = []

    def operation(name):
        def run(*args):
            events.append(name)
            if name == stage:
                raise OSError(errno.EIO, "I/O error")
            return 123

        return run

    with monkeypatch.context() as patch:
        patch.setattr(file_write, "_CAN_FSYNC_DIRECTORY", True)
        for name in ("open", "fsync", "close"):
            patch.setattr(file_write.os, name, operation(name))

        file_write.fsync_directory(tmp_path)
    assert events == (["open"] if stage == "open" else ["open", "fsync", "close"])


def test_write_private_text_keeps_old_file_on_disk_full(tmp_path, monkeypatch):
    """ENOSPC is not a fallback case: the previous login must stay intact."""
    from gptme.util import file_write

    target = tmp_path / "secret.json"
    target.write_text('{"refresh_token": "old"}')

    def fail(*a, **k):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="No space left"):
        file_write.write_private_text(target, '{"refresh_token": "new"}')
    assert json.loads(target.read_text()) == {"refresh_token": "old"}
