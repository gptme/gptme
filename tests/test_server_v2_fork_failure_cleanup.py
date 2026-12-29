"""POST /fork writes the forked transcript, then copies config.toml. A failure
at any step used to leave a listed fork: with the default config (workspace no
longer the source's project directory), or half-copied attachments/log."""

import errno
from pathlib import Path

import pytest

pytest.importorskip("flask")

from gptme.config import ChatConfig
from gptme.dirs import get_logs_dir
from gptme.logmanager import LogManager
from gptme.server import api_v2


def _fail_config_save(monkeypatch):
    real_save = ChatConfig.save

    def save(self):
        if self.name and self.name.startswith("Fork of"):
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_save(self)

    monkeypatch.setattr(ChatConfig, "save", save)


def _fail_log_write(monkeypatch):
    real_write = LogManager.write

    def write(self, *args, **kwargs):
        # The fork's log dir is created and the write fails part-way through.
        self.logdir.mkdir(parents=True, exist_ok=True)
        (self.logdir / "conversation.jsonl").write_text('{"partial":')
        if self.logdir.name != _SRC:
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_write(self, *args, **kwargs)

    monkeypatch.setattr(LogManager, "write", write)


def _fail_attachment_copy(monkeypatch):
    def copy(msgs, src_logdir, new_logdir):
        # Attachments are copied into the new dir before the failure.
        (new_logdir / "attachments").mkdir(parents=True)
        (new_logdir / "attachments" / "a.txt").write_text("copied")
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(api_v2, "_copy_messages_for_fork", copy)


_SRC = "hunt2a11-fork-src"


@pytest.mark.parametrize(
    "inject", [_fail_config_save, _fail_log_write, _fail_attachment_copy]
)
def test_failed_fork_leaves_no_partial_conversation(
    client, monkeypatch, tmp_path, inject
):
    project = tmp_path / "project"
    project.mkdir()
    r = client.put(
        f"/api/v2/conversations/{_SRC}",
        json={
            "config": {"chat": {"workspace": str(project)}},
            "messages": [{"role": "user", "content": "hello"}],
        },
    )
    assert r.status_code == 200, r.get_json()
    before = {p.name for p in get_logs_dir().iterdir()}
    n = len(client.get(f"/api/v2/conversations/{_SRC}").get_json()["log"])
    api_v2._invalidate_conversations_cache()
    client.get("/api/v2/conversations?limit=1")
    assert api_v2._conversations_listing or api_v2._conversations_cache

    with monkeypatch.context() as m:
        inject(m)
        r = client.post(f"/api/v2/conversations/{_SRC}/fork?after_message={n - 1}")
    assert r.status_code == 507

    new = {p.name for p in get_logs_dir().iterdir()} - before
    assert not new, f"failed fork left conversation(s) behind: {new}"
    # A concurrent listing that scanned the half-made fork must not publish it.
    assert api_v2._conversations_listing is None
    assert api_v2._conversations_cache is None


@pytest.mark.parametrize("probe_errno", [None, errno.EACCES, errno.EIO])
def test_failed_fork_logs_warning_when_cleanup_leaves_directory(
    client, monkeypatch, tmp_path, caplog, probe_errno
):
    project = tmp_path / "project"
    project.mkdir()
    r = client.put(
        f"/api/v2/conversations/{_SRC}",
        json={
            "config": {"chat": {"workspace": str(project)}},
            "messages": [{"role": "user", "content": "hello"}],
        },
    )
    assert r.status_code == 200, r.get_json()
    before = {p.name for p in get_logs_dir().iterdir()}
    n = len(client.get(f"/api/v2/conversations/{_SRC}").get_json()["log"])

    api_v2._invalidate_conversations_cache()
    client.get("/api/v2/conversations?limit=1")
    assert api_v2._conversations_listing or api_v2._conversations_cache

    real_exists = Path.exists
    cleanup_attempted = False

    def fail_cleanup(*args, **kwargs):
        nonlocal cleanup_attempted
        cleanup_attempted = True

    def exists(path):
        if cleanup_attempted and probe_errno is not None:
            if path.parent == get_logs_dir() and path.name != _SRC:
                raise OSError(probe_errno, "Cannot stat partial fork directory")
        return real_exists(path)

    # Simulate shutil.rmtree failing to remove the partial fork directory
    # (e.g. open file handle on Windows or permission/I/O error).
    with (
        caplog.at_level("WARNING", logger=api_v2.logger.name),
        monkeypatch.context() as m,
    ):
        _fail_config_save(m)
        m.setattr(api_v2.shutil, "rmtree", fail_cleanup)
        m.setattr(Path, "exists", exists)
        r = client.post(f"/api/v2/conversations/{_SRC}/fork?after_message={n - 1}")

    assert r.status_code == 507, r.get_json()
    assert api_v2._conversations_listing is None
    assert api_v2._conversations_cache is None
    leftover = {p.name for p in get_logs_dir().iterdir()} - before
    assert len(leftover) == 1
    leftover_name = next(iter(leftover))
    warning = (
        "Failed to clean up partial fork directory"
        if probe_errno is None
        else "Could not verify cleanup of partial fork directory"
    )
    assert any(
        warning in rec.message and leftover_name in rec.message
        for rec in caplog.records
    ), [rec.message for rec in caplog.records]
