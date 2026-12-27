"""Tests for malformed project-trust.toml handling and atomic/locked persistence."""

from __future__ import annotations

import concurrent.futures
import errno
import json
import logging
import os
import threading
from typing import TYPE_CHECKING

import pytest
import tomllib

if TYPE_CHECKING:
    from pathlib import Path

from gptme.config import trust as trust_mod
from gptme.config import user as user_mod
from gptme.config.models import ProjectConfig
from gptme.config.trust import (
    _is_denied,
    _record,
    _save_db,
    check_project_trust,
    compute_project_hash,
    compute_shell_hash,
    is_trusted,
)


@pytest.fixture(autouse=True)
def _exercise_trust_gate(monkeypatch):
    """Test the gate itself — do not inherit the suite-wide bypass."""
    monkeypatch.delenv("GPTME_TRUST_PROJECT_SHELL", raising=False)
    monkeypatch.setattr(trust_mod, "_launcher_trusts_all", False)
    trust_mod._session_decisions.clear()
    yield
    trust_mod._session_decisions.clear()


def _toml_key(path: Path) -> str:
    """Quote a resolved path as a TOML key (Windows backslashes need escaping)."""
    return json.dumps(str(path.resolve()), ensure_ascii=False)


def _write_db(text: str) -> Path:
    db_path = trust_mod._trust_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.write_text(text, encoding="utf-8")
    return db_path


@pytest.mark.parametrize(
    "approved_toml",
    [
        '"false"',
        '"no"',
        '"0"',
        "1",
        "[false]",
        "{ value = false }",
    ],
)
def test_is_trusted_rejects_non_bool_approved(tmp_path, approved_toml):
    """Non-boolean truthy values for approved must fail closed, not open."""
    ws = tmp_path / "repo"
    ws.mkdir()

    project = ProjectConfig(_workspace=ws, context_cmd="echo hi")
    h = compute_project_hash(project)
    ws_key = _toml_key(ws)
    _write_db(
        f'[workspaces.{ws_key}]\n"{h}" = {{ approved = {approved_toml} }}\n',
    )

    assert is_trusted(h, ws) is False
    assert _is_denied(h, ws) is False
    assert check_project_trust(project, ws, interactive=False) is False


@pytest.mark.parametrize(
    "db_template",
    [
        'workspaces = "bad"\n',
        "workspaces = []\n",
        "workspaces = 42\n",
        '[workspaces]\n{ws} = "bad"\n',
        "[workspaces]\n{ws} = []\n",
        '[workspaces.{ws}]\n"{h}" = true\n',
        '[workspaces.{ws}]\n"{h}" = "yes"\n',
    ],
)
def test_malformed_db_structure_fails_closed(tmp_path, db_template):
    """Malformed table shapes in project-trust.toml must fail closed, not raise."""
    ws = tmp_path / "repo"
    ws.mkdir()

    project = ProjectConfig(_workspace=ws, context_cmd="echo hi")
    h = compute_project_hash(project)
    ws_key = _toml_key(ws)
    _write_db(db_template.format(ws=ws_key, h=h))

    assert is_trusted(h, ws) is False
    assert _is_denied(h, ws) is False
    assert check_project_trust(project, ws, interactive=False) is False


def test_record_recovers_from_malformed_workspaces_table(tmp_path, caplog):
    """Recording a decision replaces a non-table [workspaces] instead of crashing."""
    ws = tmp_path / "repo"
    ws.mkdir()
    _write_db('workspaces = "bad"\n')

    h = compute_shell_hash("echo hi", [])
    with caplog.at_level(logging.WARNING, logger="gptme.config.trust"):
        _record(h, approved=False, workspace=ws)

    assert _is_denied(h, ws) is True
    assert is_trusted(h, ws) is False
    assert any("malformed [workspaces]" in rec.message for rec in caplog.records)


def test_record_recovers_from_malformed_workspace_entry_preserving_siblings(
    tmp_path, caplog
):
    """Replacing one malformed workspace entry must preserve other workspaces."""
    ws_bad = tmp_path / "repo-bad"
    ws_ok = tmp_path / "repo-ok"
    ws_bad.mkdir()
    ws_ok.mkdir()

    h_bad = compute_shell_hash("echo bad", [])
    h_ok = compute_shell_hash("echo ok", [])
    _write_db(
        f"[workspaces]\n"
        f'{_toml_key(ws_bad)} = "corrupt"\n'
        f"[workspaces.{_toml_key(ws_ok)}]\n"
        f'"{h_ok}" = {{ approved = true }}\n',
    )

    with caplog.at_level(logging.WARNING, logger="gptme.config.trust"):
        _record(h_bad, approved=False, workspace=ws_bad)

    assert _is_denied(h_bad, ws_bad) is True
    assert is_trusted(h_ok, ws_ok) is True
    assert any("malformed workspace entry" in rec.message for rec in caplog.records)


def test_save_db_is_atomic_on_replace_failure(tmp_path, monkeypatch):
    """A failed atomic publish must leave the existing trust db intact and clean up."""
    ws = tmp_path / "repo"
    ws.mkdir()

    h1 = compute_shell_hash("echo keep", [])
    _record(h1, approved=True, workspace=ws)
    db_path = trust_mod._trust_db_path()
    before = db_path.read_bytes()

    def _boom(src: Path, dst: Path) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(user_mod, "_replace_with_retry", _boom)
    _save_db({"workspaces": {}}, records_denial=False)

    assert db_path.read_bytes() == before
    assert is_trusted(h1, ws) is True
    leftovers = [p for p in db_path.parent.iterdir() if p.name.endswith(".tmp")]
    assert leftovers == []


def test_concurrent_record_does_not_lose_updates(tmp_path):
    """Concurrent _record() calls must serialize rather than dropping entries."""
    ws = tmp_path / "repo"
    ws.mkdir()

    items = [(compute_shell_hash(f"echo {i}", []), i % 2 == 0) for i in range(16)]

    def _worker(item: tuple[str, bool]) -> None:
        trust_hash, approved = item
        _record(trust_hash, approved=approved, workspace=ws)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_worker, items))

    for trust_hash, approved in items:
        assert is_trusted(trust_hash, ws) is approved
        assert _is_denied(trust_hash, ws) is (not approved)


@pytest.mark.skipif(
    os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="chmod 0555 does not block writes on Windows or for root",
)
def test_record_logs_without_raising_on_readonly_config_dir(
    tmp_path, monkeypatch, caplog
):
    """Read-only config parent must not raise out of _record when taking the lock."""
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    ws = tmp_path / "repo"
    ws.mkdir()
    monkeypatch.setattr(
        trust_mod, "_trust_db_path", lambda: cfg_dir / "gptme" / "project-trust.toml"
    )

    h = compute_shell_hash("echo hi", [])
    cfg_dir.chmod(0o555)
    try:
        with caplog.at_level(logging.ERROR, logger="gptme.config.trust"):
            _record(h, approved=False, workspace=ws)
    finally:
        cfg_dir.chmod(0o755)

    assert any("Could not save your denial" in rec.message for rec in caplog.records)


@pytest.mark.skipif(
    os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="chmod 0555 does not block writes on Windows or for root",
)
def test_denial_overwrites_earlier_approval_when_config_dir_is_read_only(
    tmp_path, monkeypatch
):
    """A denial must displace an earlier approval even if the dir cannot be staged in.

    The file is writable but its directory is not (a managed ~/.config/gptme),
    so the temp-file-and-rename write fails. An in-place write still works, and
    dropping the denial would let the next unattended run use the old approval.
    """
    cfg_dir = tmp_path / "cfg"
    db_dir = cfg_dir / "gptme"
    db_dir.mkdir(parents=True)
    ws = tmp_path / "repo"
    ws.mkdir()
    monkeypatch.setattr(
        trust_mod, "_trust_db_path", lambda: db_dir / "project-trust.toml"
    )

    h = compute_shell_hash("echo hi", [])
    _record(h, approved=True, workspace=ws)
    assert is_trusted(h, ws) is True

    db_dir.chmod(0o555)
    try:
        _record(h, approved=False, workspace=ws)
    finally:
        db_dir.chmod(0o755)

    assert is_trusted(h, ws) is False
    assert _is_denied(h, ws) is True


@pytest.mark.skipif(
    os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="chmod 0555 does not block writes on Windows or for root",
)
def test_approval_persists_when_config_dir_is_read_only(tmp_path, monkeypatch):
    """An approval is written in place too when the dir blocks the atomic rename."""
    db_dir = tmp_path / "cfg" / "gptme"
    db_dir.mkdir(parents=True)
    ws = tmp_path / "repo"
    ws.mkdir()
    monkeypatch.setattr(
        trust_mod, "_trust_db_path", lambda: db_dir / "project-trust.toml"
    )

    h = compute_shell_hash("echo hi", [])
    h_other = compute_shell_hash("echo other", [])
    _record(h_other, approved=True, workspace=ws)  # creates the file

    db_dir.chmod(0o555)
    try:
        _record(h, approved=True, workspace=ws)
    finally:
        db_dir.chmod(0o755)

    assert is_trusted(h, ws) is True
    assert is_trusted(h_other, ws) is True


def _read_only_dir_without_lock(tmp_path, monkeypatch):
    """A writable trust db in a read-only dir that has no sidecar lock to open."""
    db_dir = tmp_path / "cfg" / "gptme"
    db_dir.mkdir(parents=True)
    ws = tmp_path / "repo"
    ws.mkdir()
    monkeypatch.setattr(
        trust_mod, "_trust_db_path", lambda: db_dir / "project-trust.toml"
    )
    return db_dir, ws


@pytest.mark.skipif(
    os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="chmod 0555 does not block writes on Windows or for root",
)
def test_approval_not_written_in_place_without_a_lock(tmp_path, monkeypatch):
    """No lock means no in-place approval write: it could overwrite a denial.

    Two processes read the same db; one records a denial in place, the other
    then saves an unrelated approval from its stale copy. With no lock held the
    approval is dropped instead, so the denial on disk survives.
    """
    db_dir, ws = _read_only_dir_without_lock(tmp_path, monkeypatch)
    h = compute_shell_hash("echo hi", [])
    h_other = compute_shell_hash("echo other", [])
    _record(h, approved=True, workspace=ws)
    (db_dir / ".project-trust.toml.lock").unlink()
    before = (db_dir / "project-trust.toml").read_bytes()

    db_dir.chmod(0o555)
    try:
        _record(h_other, approved=True, workspace=ws)
    finally:
        db_dir.chmod(0o755)

    assert (db_dir / "project-trust.toml").read_bytes() == before
    assert is_trusted(h_other, ws) is False


@pytest.mark.skipif(
    os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="chmod 0555 does not block writes on Windows or for root",
)
def test_approval_not_written_in_place_when_the_fs_cannot_lock(tmp_path, monkeypatch):
    """A lock that degraded to unlocked (flock unsupported) is not a held lock."""
    if user_mod.fcntl is None:
        pytest.skip("flock is POSIX-only")
    db_dir, ws = _read_only_dir_without_lock(tmp_path, monkeypatch)
    h = compute_shell_hash("echo hi", [])
    h_other = compute_shell_hash("echo other", [])
    _record(h, approved=True, workspace=ws)
    before = (db_dir / "project-trust.toml").read_bytes()

    def no_flock(fd, operation):
        raise OSError(errno.ENOLCK, "locking unsupported")

    monkeypatch.setattr(user_mod.fcntl, "flock", no_flock)
    db_dir.chmod(0o555)
    try:
        _record(h_other, approved=True, workspace=ws)
    finally:
        db_dir.chmod(0o755)

    assert (db_dir / "project-trust.toml").read_bytes() == before


@pytest.mark.skipif(
    os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="chmod 0555 does not block writes on Windows or for root",
)
def test_denial_still_written_in_place_without_a_lock(tmp_path, monkeypatch):
    """A denial is written in place even with no lock: losing it fails open."""
    db_dir, ws = _read_only_dir_without_lock(tmp_path, monkeypatch)
    h = compute_shell_hash("echo hi", [])
    _record(h, approved=True, workspace=ws)
    (db_dir / ".project-trust.toml.lock").unlink()

    db_dir.chmod(0o555)
    try:
        _record(h, approved=False, workspace=ws)
    finally:
        db_dir.chmod(0o755)

    assert is_trusted(h, ws) is False
    assert _is_denied(h, ws) is True


def test_torn_in_place_write_fails_closed(tmp_path, monkeypatch):
    """A write cut off mid-way must not leave valid TOML with a stale approval."""
    ws = tmp_path / "repo"
    ws.mkdir()
    db = tmp_path / "project-trust.toml"
    monkeypatch.setattr(trust_mod, "_trust_db_path", lambda: db)

    h = compute_shell_hash("echo hi", [])
    _record(h, approved=True, workspace=ws)
    assert is_trusted(h, ws) is True

    # The denial's in-place write dies right after the body is on disk, before
    # the first byte is restored. Its body is a complete db that still carries
    # the earlier approval, so a plain truncate-and-write would leave it valid.
    body = db.read_text(encoding="utf-8")
    assert "approved = true" in body

    def _die(fd: int) -> None:
        raise OSError(errno.EIO, "simulated crash")

    monkeypatch.setattr(trust_mod.os, "fsync", _die)
    with pytest.raises(OSError, match="simulated crash"):
        trust_mod._write_in_place(db, body)
    monkeypatch.undo()
    monkeypatch.setattr(trust_mod, "_trust_db_path", lambda: db)

    assert db.read_bytes().startswith(b"\x00")
    with pytest.raises(tomllib.TOMLDecodeError):
        tomllib.loads(db.read_text(encoding="utf-8"))
    assert is_trusted(h, ws) is False
    assert _is_denied(h, ws) is False


@pytest.mark.parametrize("pause_at", ["truncated", "poisoned"])
def test_read_during_in_place_write_waits_for_the_writer(
    tmp_path, monkeypatch, pause_at
):
    """A reader must not see the db as empty while it is being written in place."""
    ws = tmp_path / "repo"
    ws.mkdir()
    db = tmp_path / "project-trust.toml"
    monkeypatch.setattr(trust_mod, "_trust_db_path", lambda: db)
    h = compute_shell_hash("echo hi", [])
    _record(h, approved=True, workspace=ws)
    body = db.read_text(encoding="utf-8")

    torn = threading.Event()
    finish = threading.Event()

    def _slow_write() -> None:
        with user_mod._config_write_lock(db):
            db.write_bytes(
                b"" if pause_at == "truncated" else b"\x00" + body.encode()[1:]
            )
            torn.set()
            finish.wait(10)
            db.write_text(body, encoding="utf-8")

    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        writer = pool.submit(_slow_write)
        assert torn.wait(10)
        reader = pool.submit(is_trusted, h, ws)
        done, _ = concurrent.futures.wait([reader], timeout=0.3)
        finish.set()
        writer.result(10)
        assert reader.result(10) is True
    assert not done, "the read returned before the write finished"


def test_read_only_trust_db_is_not_overwritten_in_place(tmp_path, monkeypatch):
    """A db an operator made 0444 stays frozen, even for a user who could open it.

    ``_write_config_text`` refuses it with a PermissionError; that refusal is a
    policy (root could still open the file), not a blocked rename, so the
    in-place fallback must not run.
    """
    db = tmp_path / "project-trust.toml"
    monkeypatch.setattr(trust_mod, "_trust_db_path", lambda: db)
    ws = tmp_path / "repo"
    ws.mkdir()
    h = compute_shell_hash("echo hi", [])
    _record(h, approved=True, workspace=ws)
    db.chmod(0o444)
    before = db.read_bytes()
    opened: list[object] = []
    real = trust_mod._write_in_place

    def spy(*a):
        opened.append(a)
        return real(*a)

    monkeypatch.setattr(trust_mod, "_write_in_place", spy)
    try:
        _record(h, approved=False, workspace=ws)
    finally:
        db.chmod(0o644)
    assert opened == []
    assert db.read_bytes() == before
