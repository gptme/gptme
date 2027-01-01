"""Seeing and taking back over the server what gptme's file tools changed."""

from pathlib import Path

import pytest

from gptme.logmanager import LogManager, _current_log_var
from gptme.message import Message
from gptme.util import file_history
from gptme.util.file_write import write_text_preserving_original

pytest.importorskip("flask", reason="flask not installed, install server extras")


@pytest.fixture
def conversation(tmp_path, monkeypatch):
    """A conversation whose one turn changed ``a.txt`` and created ``new.txt``."""
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    logdir = tmp_path / "logs" / "conv"
    token = _current_log_var.set(None)
    manager = LogManager([], logdir=logdir)
    manager.append(Message("user", "change it"))
    changed, created = tmp_path / "a.txt", tmp_path / "new.txt"
    changed.write_text("before\n")
    write_text_preserving_original(changed, "after\n", newline="\n")
    write_text_preserving_original(created, "new\n", newline="\n")
    manager.append(Message("assistant", "Done."))
    turn = file_history.turn_id(manager)
    _current_log_var.reset(token)
    return "conv", turn, changed, created


def url(conversation_id, *parts):
    return "/".join(["/api/v2/conversations", conversation_id, "file-changes", *parts])


def statuses(response):
    (turn,) = response.get_json()["turns"]
    return sorted(f["status"] for f in turn["files"])


def test_lists_takes_back_and_puts_back(client, conversation):
    conversation_id, turn, changed, created = conversation

    listed = client.get(url(conversation_id) + f"?diff={turn}")
    assert statuses(listed) == ["changed", "created"]
    (entry,) = listed.get_json()["turns"]
    assert not entry["prompt_compacted"]
    assert entry["message_timestamp"].startswith(f"{turn[:4]}-{turn[4:6]}-")
    diffs = "".join(f["diff"] for f in entry["files"])
    assert "-before" in diffs and "+after" in diffs

    for _ in range(2):  # it can be done again after putting back
        done = client.post(url(conversation_id, turn, "take-back"), json={})
        assert done.status_code == 200, done.get_json()
        assert len(done.get_json()["done"]) == 2
        assert changed.read_text() == "before\n" and not created.exists()
        assert statuses(client.get(url(conversation_id))) == [
            "taken_back",
            "taken_back",
        ]

        done = client.post(url(conversation_id, turn, "put-back"), json={})
        assert len(done.get_json()["done"]) == 2
        assert changed.read_text() == "after\n" and created.read_text() == "new\n"
        assert statuses(client.get(url(conversation_id))) == ["changed", "created"]

    history = changed.parent / "logs" / "conv" / file_history.HISTORY_DIR
    assert [p.name for p in history.iterdir()] == [turn]  # nothing piles up
    changed.write_text("mine\n")
    created.write_text("mine\n")
    client.post(url(conversation_id, turn, "take-back"), json={})  # restores nothing
    assert [p.name for p in history.iterdir()] == [turn]


def test_a_file_changed_since_needs_force(client, conversation):
    conversation_id, turn, changed, _ = conversation
    changed.write_text("mine\n")

    done = client.post(url(conversation_id, turn, "take-back"), json={}).get_json()
    assert len(done["changed_since"]) == 1 and changed.read_text() == "mine\n"

    client.post(url(conversation_id, turn, "take-back"), json={"force": True})
    assert changed.read_text() == "before\n"


def test_a_lost_copy_does_not_hide_the_other_files(client, conversation):
    conversation_id, turn, changed, created = conversation
    turn_dir = changed.parent / "logs" / "conv" / file_history.HISTORY_DIR / turn
    kept = file_history._load(turn_dir)["files"][str(changed)]
    (turn_dir / kept["blob"]).unlink()

    listed = client.get(url(conversation_id) + f"?diff={turn}")
    assert statuses(listed) == ["changed", "created"]
    (entry,) = listed.get_json()["turns"]
    diffs = {Path(f["path"]).name: f["diff"] for f in entry["files"]}
    assert diffs[changed.name] is None and "+new" in diffs[created.name]


def test_put_back_keeps_what_was_changed_after_taking_back(client, conversation):
    conversation_id, turn, changed, created = conversation
    client.post(url(conversation_id, turn, "take-back"), json={})
    changed.write_text("mine\n")

    done = client.post(url(conversation_id, turn, "put-back"), json={}).get_json()
    assert len(done["changed_since"]) == 1 and changed.read_text() == "mine\n"
    assert created.read_text() == "new\n"

    client.post(url(conversation_id, turn, "put-back"), json={"force": True})
    assert changed.read_text() == "after\n"
    assert statuses(client.get(url(conversation_id))) == ["changed", "created"]


@pytest.mark.parametrize(
    "busy",
    ["conversation_generating", "conversation_executing_tools", "command_is_active"],
)
def test_nothing_is_restored_while_gptme_works(client, conversation, monkeypatch, busy):
    from gptme.server.session_models import SessionManager

    conversation_id, turn, changed, _ = conversation
    monkeypatch.setattr(SessionManager, busy, lambda _: True)
    done = client.post(url(conversation_id, turn, "take-back"), json={})
    assert done.status_code == 409
    assert changed.read_text() == "after\n"


def test_no_step_can_start_during_a_restore(client, conversation, monkeypatch):
    import threading

    from gptme.server.session_models import SessionManager

    conversation_id, turn, *_ = conversation
    lock = SessionManager.conversation_lock(conversation_id)
    free: list[bool] = []
    restore = file_history.take_back

    def step_tries_the_lock():
        free.append(lock.acquire(blocking=False))

    def take_back(*args, **kwargs):
        step = threading.Thread(target=step_tries_the_lock)
        step.start()
        step.join()
        return restore(*args, **kwargs)

    monkeypatch.setattr(file_history, "take_back", take_back)
    client.post(url(conversation_id, turn, "take-back"), json={})
    assert free == [False]


def test_refuses_what_it_did_not_keep(client, conversation):
    conversation_id, turn, *_ = conversation
    bad = client.post(url(conversation_id, f"{turn}-back-1", "take-back"), json={})
    assert bad.status_code == 400, "only a turn id, never another folder name"
    assert (
        client.post(
            url(conversation_id, "20000101T000000000000", "take-back"), json={}
        ).status_code
        == 404
    )
    assert client.post(url("nobody", turn, "take-back"), json={}).status_code == 404
    # A form post from another page carries no JSON body.
    assert client.post(url(conversation_id, turn, "take-back")).status_code == 400


def test_take_back_is_refused_while_a_terminal_owns_the_chat(
    client, conversation, monkeypatch
):
    from contextlib import contextmanager

    from gptme.logmanager.manager import ConversationLockedError

    conversation_id, turn, changed, created = conversation

    @contextmanager
    def owned_elsewhere(logdir):
        raise ConversationLockedError(f"Another gptme instance is using {logdir}")
        yield

    monkeypatch.setattr(
        "gptme.server.file_history_api.hold_conversation", owned_elsewhere
    )
    for action in ("take-back", "put-back"):
        refused = client.post(url(conversation_id, turn, action), json={})
        assert refused.status_code == 409, refused.get_json()
    assert changed.read_text() == "after\n" and created.exists()


@pytest.mark.parametrize(
    "written_by_gptme",
    [{"compaction_checkpoint_view": ""}, {"harness_nudge": True}],
    ids=["checkpoint", "nudge"],
)
def test_a_prompt_gptme_wrote_mid_turn_does_not_split_the_turn(
    client, conversation, written_by_gptme
):
    conversation_id, turn, changed, created = conversation
    token = _current_log_var.set(None)
    manager = LogManager.load(conversation_id, lock=False)
    manager.append(Message("user", "Write a checkpoint.", metadata=written_by_gptme))
    write_text_preserving_original(changed, "after that\n", newline="\n")
    manager.append(Message("assistant", "```shell\ntouch made-by-shell\n```"))
    manager.write()
    _current_log_var.reset(token)

    listed = client.get(url(conversation_id))
    assert statuses(listed) == ["changed", "created"]
    assert listed.get_json()["turns"][0]["commands"] == ["touch made-by-shell"]

    client.post(url(conversation_id, turn, "take-back"), json={})
    assert changed.read_text() == "before\n" and not created.exists()


def test_compaction_during_a_turn_loses_no_file(client, conversation, tmp_path):
    # The compacted view no longer has the message that started the turn.
    conversation_id, turn, changed, created = conversation
    later = tmp_path / "later.txt"
    later.write_text("precious\n")
    token = _current_log_var.set(None)
    manager = LogManager.load(conversation_id, lock=False)
    manager.create_view("compacted-001", [Message("system", "Summary so far.")])
    manager.switch_view("compacted-001")
    manager.append(Message("assistant", "```shell\ntouch made-by-shell\n```"))
    assert all(m.role != "user" for m in manager.log.messages)
    write_text_preserving_original(later, "changed\n", newline="\n")
    manager.write()
    _current_log_var.reset(token)

    listed = client.get(url(conversation_id))
    assert statuses(listed) == ["changed", "changed", "created"]
    (entry,) = listed.get_json()["turns"]
    assert entry["commands"] == ["touch made-by-shell"]
    assert entry["prompt_compacted"]  # the web UI can't find it by its message

    taken = client.post(url(conversation_id, turn, "take-back"), json={})
    assert taken.status_code == 200, taken.get_json()
    assert later.read_text() == "precious\n"
    assert changed.read_text() == "before\n" and not created.exists()
