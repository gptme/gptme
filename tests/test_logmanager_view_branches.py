"""Which branch a stored compacted view belongs to."""

from pathlib import Path

import pytest

from gptme.logmanager.manager import Log, LogManager, _is_backup_branch
from gptme.message import Message


def _tag_q0(messages: list[Message]) -> list[Message]:
    return [m.replace(content="tagged") if m.content == "q0" else m for m in messages]


def _view_contents(manager: LogManager, name: str) -> list[str]:
    return [m.content for m in manager._views[name]]


@pytest.mark.parametrize("reload", [False, True])
def test_map_logs_on_main_does_not_update_backup_branch_views(
    tmp_path: Path, monkeypatch, reload: bool
):
    """A view created while on an edit backup belongs to it, not to main."""
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    logdir = tmp_path / "logs" / "test-conv"
    manager = LogManager(logdir=logdir)
    q0 = Message("user", "q0")
    manager.append(q0)
    manager.create_view("compacted-001", Log([Message("system", "main"), q0]))
    manager.edit(list(manager.log.messages))
    backup = next(
        name for name in manager._branches if _is_backup_branch(name, manager._branches)
    )
    manager.branch(backup)
    manager.create_view("compacted-002", Log([Message("system", "backup"), q0]))
    manager.branch("main")
    if reload:
        manager.write()
        manager = LogManager.load(logdir, lock=False)

    assert manager.map_logs(_tag_q0)

    assert _view_contents(manager, "compacted-001") == ["main", "tagged"]
    assert _view_contents(manager, "compacted-002") == ["backup", "q0"]


def test_map_logs_updates_own_inactive_views_beside_named_branch(
    tmp_path: Path, monkeypatch
):
    """A recorded owner lets main's and a named branch's views update separately."""
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    manager = LogManager(logdir=tmp_path / "logs" / "test-conv")
    q0 = Message("user", "q0")
    manager.append(q0)
    manager.create_view("compacted-001", Log([Message("system", "main"), q0]))
    manager.branch("other")
    manager.create_view("compacted-002", Log([Message("system", "other"), q0]))

    assert manager.map_logs(_tag_q0)
    assert _view_contents(manager, "compacted-001") == ["main", "q0"]
    assert _view_contents(manager, "compacted-002") == ["other", "tagged"]

    manager.branch("main")
    assert manager.map_logs(_tag_q0)
    assert _view_contents(manager, "compacted-001") == ["main", "tagged"]


@pytest.mark.parametrize("content", [None, "not json", "[]", '{"compacted-001": 1}'])
def test_map_logs_without_recorded_view_owner(
    tmp_path: Path, monkeypatch, content: str | None
):
    """Views stored before owners were recorded still update on a sole main."""
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    logdir = tmp_path / "logs" / "test-conv"
    manager = LogManager(logdir=logdir)
    q0 = Message("user", "q0")
    manager.append(q0)
    manager.create_view("compacted-001", Log([Message("system", "main"), q0]))
    manager.write()
    owners = logdir / "views" / ".branches.json"
    if content is None:
        owners.unlink()
    else:
        owners.write_text(content)

    manager = LogManager.load(logdir, lock=False)
    assert manager.map_logs(_tag_q0)
    assert _view_contents(manager, "compacted-001") == ["main", "tagged"]

    manager.branch("other")
    manager.branch("main")
    manager.map_logs(
        lambda msgs: [
            m.replace(content="again") if m.content == "tagged" else m for m in msgs
        ]
    )
    assert _view_contents(manager, "compacted-001") == ["main", "tagged"]


def test_stale_manager_keeps_other_managers_view_owners(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    logdir = tmp_path / "logs" / "test-conv"
    first = LogManager(logdir=logdir)
    first.append(Message("user", "q0"))
    stale = LogManager.load(logdir, lock=False)

    first.branch("other")
    first.create_view("compacted-001", list(first.log.messages))
    stale.create_view("compacted-002", list(stale.log.messages))

    assert LogManager.load(logdir, lock=False)._view_branches == {
        "compacted-001": "other",
        "compacted-002": "main",
    }
