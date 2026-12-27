"""Sibling transcripts are parsed on first use, with the same results as before."""

import json
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from gptme.logmanager import Log, LogManager
from gptme.logmanager.manager import UnreadableConversationError
from gptme.message import Message

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _rows(name: str, n: int = 6) -> str:
    return "".join(
        json.dumps(
            {
                "role": "user" if i % 2 == 0 else "assistant",
                "content": f"{name} {i}",
                "timestamp": (T0 + timedelta(seconds=i)).isoformat(),
            }
        )
        + "\n"
        for i in range(n)
    )


@pytest.fixture
def logdir(tmp_path: Path) -> Path:
    d = tmp_path / "conv"
    files = {
        "conversation.jsonl": "main",
        "lossless.jsonl": "lossless",
        "branches/dev.jsonl": "dev",
        "branches/main-undo-0.jsonl": "undo",
        "branch-archives/dev.jsonl": "dev-archive",
        "branches/old/lossless.jsonl": "old-archive",
        "branches/old.jsonl": "old",
        "views/compacted-001.jsonl": "view1",
        "views/compacted-002.jsonl": "view2",
    }
    for rel, name in files.items():
        path = d / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_rows(name))
    (d / "branches" / "broken.jsonl").write_text("not json\n")
    return d


def _load(logdir: Path, branch: str = "main", *, eager: bool = False) -> LogManager:
    manager = LogManager.load(logdir, branch=branch, lock=False)
    if eager:
        for logs in (
            manager._branches,
            manager._main_lossless,
            manager._branch_lossless_logs,
            manager._views,
        ):
            dict(logs)
    return manager


def _transcripts(logdir: Path) -> dict[str, str]:
    # A .lineage marker hashes the inode, so only its presence is comparable.
    return {
        str(p.relative_to(logdir)): "" if p.suffix == ".lineage" else p.read_text()
        for p in sorted(logdir.rglob("*"))
        if p.is_file() and p.name != "events.jsonl"
    }


def _msg() -> Message:
    return Message("user", "new", timestamp=T0 + timedelta(days=1), quiet=True)


OPERATIONS = {
    "read": lambda m: None,
    "write": lambda m: m.write(sync=True),
    "append": lambda m: m.append(_msg()),
    "undo": lambda m: m.undo(2, quiet=True),
    "edit": lambda m: m.edit(Log(m.log.messages[:3])),
    "branch": lambda m: m.branch("old"),
    "new-branch": lambda m: (m.branch("fresh"), m.append(_msg())),
    "view": lambda m: (m.switch_view("compacted-001"), m.append(_msg())),
    "revise": lambda m: m.revise(lambda msg: msg.content.endswith("2"), "revised"),
    "archive": lambda m: m.preserve_lossless_log(),
}


@pytest.mark.parametrize("branch", ["main", "dev"])
@pytest.mark.parametrize("operation", OPERATIONS)
def test_same_result_as_parsing_everything(logdir, tmp_path, branch, operation):
    results = []
    for eager in (False, True):
        copy = tmp_path / f"eager-{eager}" / "conv"
        shutil.copytree(logdir, copy)
        manager = _load(copy, branch, eager=eager)
        OPERATIONS[operation](manager)
        state = manager.to_dict(branches=True)
        state.pop("logfile")
        full = [m.to_dict() for m in manager.full_log]
        results.append((state, full, manager.get_next_view_name(), _transcripts(copy)))
    assert results[0] == results[1]


def test_load_and_append_parse_only_the_active_branch(logdir, monkeypatch):
    (logdir / "lossless.jsonl").unlink()
    read: list[str] = []
    original = vars(Log)["read_jsonl"].__func__

    def spy(cls, path, limit=None, *, raw=None):
        read.append(Path(path).name)
        return original(cls, path, limit, raw=raw)

    monkeypatch.setattr(Log, "read_jsonl", classmethod(spy))
    manager = _load(logdir)
    assert set(manager._branches) == {"main", "dev", "main-undo-0", "old", "broken"}
    assert manager.get_next_view_name() == "compacted-003"
    assert read == ["conversation.jsonl"]

    manager.append(_msg())
    # Only the archive still in the legacy layout is read, to migrate it.
    assert read == ["conversation.jsonl", "lossless.jsonl"]
    assert (logdir / "branch-archives" / "old.jsonl").read_text() == _rows(
        "old-archive"
    )

    assert manager._branches["dev"] is manager._branches["dev"]
    assert read[2:] == ["dev.jsonl"]


def test_write_keeps_rows_another_manager_added_to_an_unread_branch(logdir):
    manager = _load(logdir)
    _load(logdir, "dev").append(_msg())
    before = (logdir / "branches" / "dev.jsonl").read_text()
    manager.append(_msg())
    assert (logdir / "branches" / "dev.jsonl").read_text() == before


SIBLINGS = [
    "branches/dev.jsonl",
    "views/compacted-001.jsonl",
    "branch-archives/dev.jsonl",
]


@pytest.mark.parametrize("damage", ["truncate", "delete"])
@pytest.mark.parametrize("rel", SIBLINGS)
def test_write_repairs_a_damaged_unread_sibling(logdir, rel, damage):
    path = logdir / rel
    original = path.read_text()
    manager = _load(logdir)
    if damage == "truncate":
        path.write_text("")
    else:
        path.unlink()
    manager.write(sync=True)
    assert path.read_text() == original


def test_unread_sibling_is_the_version_from_load_time(logdir):
    manager = _load(logdir)
    _load(logdir, "dev").append(_msg())
    assert manager._branches["dev"][-1].content == "dev 5"


def test_unread_unreadable_branch_is_still_refused(logdir):
    manager = _load(logdir)
    with pytest.raises(UnreadableConversationError):
        manager.branch("broken")
    manager.write()
    assert (logdir / "branches" / "broken.jsonl").read_text() == "not json\n"


def test_fork_copies_unread_siblings(logdir, tmp_path, monkeypatch):
    monkeypatch.setattr(
        "gptme.logmanager.manager.get_logs_dir", lambda: tmp_path / "logs"
    )
    (tmp_path / "logs").mkdir()
    manager = _load(logdir)
    manager.fork("copy")
    forked = tmp_path / "logs" / "copy"
    for rel in ("branches/dev.jsonl", "views/compacted-002.jsonl", "lossless.jsonl"):
        assert (forked / rel).read_text() == (logdir / rel).read_text()


def test_changes_on_a_branch_do_not_parse_mains_archive(logdir):
    manager = _load(logdir, "dev")
    manager.append(_msg())
    manager.insert_after(lambda m: m.content == "dev 1", _msg())
    manager.revise(lambda m: m.content == "dev 2", "revised")
    assert manager._main_lossless.nothing_to_write("main", logdir / "lossless.jsonl")
