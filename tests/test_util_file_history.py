"""Keeping and taking back what gptme's own file tools changed in a turn."""

import errno
import os
import sys
import time
from datetime import datetime, timezone

import pytest

from gptme.logmanager import LogManager, _current_log_var
from gptme.message import Message, MessageMetadata
from gptme.util import file_history
from gptme.util.file_write import write_text_preserving_original


@pytest.fixture
def manager(tmp_path):
    token = _current_log_var.set(None)
    m = LogManager([Message("user", "first")], logdir=tmp_path / "log")
    yield m
    _current_log_var.reset(token)


def write(path, text):
    write_text_preserving_original(path, text, newline="\n")


def current_turn(manager) -> str:
    turn = file_history.turn_id(manager)
    assert turn is not None
    return turn


def test_keeps_the_version_from_before_the_turn(manager, tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("before\n")
    write(f, "one\n")
    write(f, "two\n")  # a second write in the same turn keeps nothing new
    new = tmp_path / "new.txt"
    write(new, "created\n")

    turn = current_turn(manager)
    found = file_history.changes(manager.logdir, turn)
    assert found is not None
    assert found.changed == [f.resolve()]
    assert found.created == [new.resolve()]

    done = file_history.take_back(manager.logdir, turn)
    assert f.read_text() == "before\n"
    assert not new.exists()
    assert done.changed == [f.resolve()] and done.created == [new.resolve()]
    # Taken back once: nothing left to offer.
    assert file_history.changes(manager.logdir, turn) is None


def test_each_turn_is_kept_separately(manager, tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("v0\n")
    write(f, "v1\n")
    first = current_turn(manager)
    time.sleep(0.001)
    manager.append(Message("user", "second"))
    write(f, "v2\n")
    second = current_turn(manager)
    assert first != second

    file_history.take_back(manager.logdir, second)
    assert f.read_text() == "v1\n"


def test_a_file_changed_since_is_not_overwritten_without_force(manager, tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("before\n")
    write(f, "gptme\n")
    f.write_text("mine\n")
    turn = current_turn(manager)

    found = file_history.changes(manager.logdir, turn)
    assert found is not None and found.changed_since == [f.resolve()]
    done = file_history.take_back(manager.logdir, turn)
    assert done.changed_since == [f.resolve()]
    assert f.read_text() == "mine\n"

    file_history.take_back(manager.logdir, turn, force=True)
    assert f.read_text() == "before\n"


def test_taking_back_can_be_taken_back(manager, tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("before\n")
    write(f, "after\n")
    turn = current_turn(manager)
    file_history.take_back(manager.logdir, turn)
    (back,) = [
        p.name
        for p in (manager.logdir / file_history.HISTORY_DIR).iterdir()
        if "-back-" in p.name
    ]
    file_history.take_back(manager.logdir, back)
    assert f.read_text() == "after\n"


def test_append_is_kept(manager, tmp_path, monkeypatch):
    from gptme.tools.save import execute_append_impl

    f = tmp_path / "a.txt"
    f.write_text("line\n")
    monkeypatch.chdir(tmp_path)
    list(execute_append_impl("more\n", f))
    file_history.take_back(manager.logdir, current_turn(manager))
    assert f.read_text() == "line\n"


def test_nothing_is_kept_outside_a_conversation(tmp_path):
    token = _current_log_var.set(None)
    try:
        f = tmp_path / "a.txt"
        write(f, "x\n")
        assert f.read_text() == "x\n"
        assert not any(tmp_path.rglob(file_history.HISTORY_DIR))
    finally:
        _current_log_var.reset(token)


def test_large_files_are_named_but_not_kept(manager, tmp_path, monkeypatch):
    monkeypatch.setattr(file_history, "MAX_FILE_BYTES", 4)
    f = tmp_path / "big.txt"
    f.write_text("0123456789\n")
    write(f, "small\n")
    turn = current_turn(manager)
    found = file_history.changes(manager.logdir, turn)
    assert found is not None and found.not_kept == [f.resolve()]
    file_history.take_back(manager.logdir, turn)
    assert f.read_text() == "small\n"


def test_prune_drops_old_turns_but_keeps_the_newest(tmp_path):
    history = tmp_path / file_history.HISTORY_DIR
    for name in ("20260101T000000000000", "20260102T000000000000"):
        (history / name).mkdir(parents=True)
        (history / name / "manifest.json").write_text("{}")
    old = time.time() - file_history.MAX_AGE_SECONDS - 10
    os.utime(history / "20260101T000000000000", (old, old))
    file_history.prune(history)
    assert sorted(p.name for p in history.iterdir()) == ["20260102T000000000000"]


def test_put_back_leaves_a_file_written_again_since(manager, tmp_path):
    files = [tmp_path / name for name in ("a.txt", "b.txt")]
    for f in files:
        f.write_text("before\n")
        write(f, "after\n")
    turn = current_turn(manager)
    file_history.take_back(manager.logdir, turn)
    write(files[0], "newer\n")  # still the same turn

    done = file_history.put_back(manager.logdir, turn, force=True)
    assert done.changed == [files[1].resolve()] and not done.changed_since
    assert [f.read_text() for f in files] == ["newer\n", "after\n"]
    found = file_history.changes(manager.logdir, turn)
    assert found and len(found.changed) == 2 and not found.changed_since
    history = manager.logdir / file_history.HISTORY_DIR
    assert [p.name for p in history.iterdir()] == [turn]


def test_what_a_take_back_replaced_goes_only_with_its_turn(
    manager, tmp_path, monkeypatch
):
    files = [tmp_path / name for name in ("a.txt", "b.txt")]
    for f in files:
        f.write_text("before\n" * 100)
        write(f, "after\n" * 100)
    files[1].write_text("mine\n" * 100)
    turn = current_turn(manager)
    # A later turn, so that size alone could drop this one's directories.
    later = tmp_path / "log" / file_history.HISTORY_DIR / "29990101T000000000000"
    later.mkdir()
    monkeypatch.setattr(file_history, "MAX_CONVERSATION_BYTES", 1000)

    file_history.take_back(tmp_path / "log", turn)  # a.txt only: b.txt was changed
    file_history.take_back(tmp_path / "log", turn, force=True)  # then b.txt
    done = file_history.put_back(tmp_path / "log", turn)
    assert len(done.changed) == 2
    assert files[0].read_text() == "after\n" * 100
    assert files[1].read_text() == "mine\n" * 100

    file_history.prune(later.parent)
    assert [p.name for p in later.parent.iterdir()] == [later.name]


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
@pytest.mark.timeout(20)
def test_a_pipe_in_place_of_the_file_does_not_hang(manager, tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("before\n")
    write(f, "after\n")
    f.unlink()
    os.mkfifo(f)
    turn = current_turn(manager)
    found = file_history.changes(tmp_path / "log", turn)
    assert found and found.changed_since == [f.resolve()]
    assert file_history.take_back(tmp_path / "log", turn, force=True).failed == [
        f.resolve()
    ]


def test_undo_names_the_files_without_a_terminal(
    manager, tmp_path, capsys, monkeypatch
):
    from gptme.commands.base import CommandContext
    from gptme.commands.session import cmd_undo

    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    f = tmp_path / "a.txt"
    f.write_text("before\n")
    write(f, "after\n")
    manager.append(Message("assistant", "Done."))
    cmd_undo(CommandContext(args=["2"], full_args="2", manager=manager))
    out = capsys.readouterr().out
    assert str(f.resolve()) in out
    assert "were not taken back" in out
    assert "takes it back" not in out  # the whole turn went: no /undo N hint
    assert f.read_text() == "after\n"


def test_undo_names_commands_that_may_have_changed_files(manager, capsys, monkeypatch):
    from gptme.commands.base import CommandContext
    from gptme.commands.session import cmd_undo

    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    manager.append(Message("assistant", "```shell\nsed -i s/a/b/ notes.txt\n```"))
    manager.append(Message("assistant", "```shell\nls\n```"))
    cmd_undo(CommandContext(args=["3"], full_args="3", manager=manager))
    out = capsys.readouterr().out
    assert "sed -i s/a/b/ notes.txt" in out
    assert out.count("may have changed files") == 1


def test_undo_of_part_of_a_turn_leaves_its_files(
    manager, tmp_path, capsys, monkeypatch
):
    from gptme.commands.base import CommandContext
    from gptme.commands.session import cmd_undo

    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    asked: list[str] = []

    def answer(question):
        asked.append(question)
        return "y"

    monkeypatch.setattr("gptme.util.prompt.prompt_alert", answer)
    f = tmp_path / "a.txt"
    f.write_text("before\n")
    manager.append(Message("assistant", "saving"))
    write(f, "after\n")
    manager.append(Message("system", "Saved"))
    cmd_undo(CommandContext(args=[], full_args="", manager=manager))
    assert f.read_text() == "after\n"
    assert not asked
    assert "/undo 2 takes it back" in capsys.readouterr().out


def test_a_failed_write_leaves_no_record(manager, tmp_path, monkeypatch):
    import gptme.util.file_write as fw

    def fail(*args, **kwargs):
        raise ValueError("refused")

    monkeypatch.setattr(fw, "_write_text_preserving_original", fail)
    f = tmp_path / "a.txt"
    f.write_text("before\n")
    with pytest.raises(ValueError, match="refused"):
        write(f, "after\n")
    turn = current_turn(manager)
    assert turn is not None
    assert file_history.changes(manager.logdir, turn) is None


def test_a_failed_append_keeps_the_earlier_bytes(manager, tmp_path, monkeypatch):
    from gptme.tools.save import execute_append_impl

    f = tmp_path / "a.txt"
    f.write_text("line\n")
    real_open = open

    class _FullDisk:
        """A disk that fills up after the first bytes reach the file."""

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def write(self, content):
            raise OSError(errno.ENOSPC, "No space left on device")

    def open_and_fail(path, *args, **kwargs):
        # Append is not staged like a whole-file write: the bytes stay behind.
        with real_open(path, "ab") as fh:
            fh.write(b"par")
        return _FullDisk()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("gptme.tools.save.open", open_and_fail, raising=False)
    with pytest.raises(OSError, match="No space left"):
        list(execute_append_impl("more\n", f))
    monkeypatch.undo()

    assert f.read_text() == "line\npar"
    turn = current_turn(manager)
    found = file_history.changes(manager.logdir, turn)
    assert found is not None
    # gptme wrote part of it, so taking it back asks before overwriting.
    assert found.changed_since == [f.resolve()]
    file_history.take_back(manager.logdir, turn, force=True)
    assert f.read_text() == "line\n"


def test_undo_names_commands_in_the_removed_part_of_a_turn(
    manager, capsys, monkeypatch
):
    from gptme.commands.base import CommandContext
    from gptme.commands.session import cmd_undo

    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    manager.append(Message("assistant", "```shell\nsed -i s/a/b/ kept.txt\n```"))
    manager.append(Message("assistant", "```shell\ntouch removed.txt\n```"))
    manager.append(Message("user", "next"))
    manager.append(Message("assistant", "ok"))
    # Removes the second command, the "next" message and its answer; the turn
    # stays because its first command is still in the conversation.
    cmd_undo(CommandContext(args=["3"], full_args="3", manager=manager))
    out = capsys.readouterr().out
    named = [line for line in out.splitlines() if "may have changed files" in line]
    assert named == [
        "Not taken back, this command may have changed files: touch removed.txt"
    ]


def test_undo_prints_no_escape_sequence_of_the_model(
    manager, tmp_path, capsys, monkeypatch
):
    """Commands and file names in the notes are the model's: they must not drive the
    terminal, nor add a line that looks like gptme's own."""
    from gptme.commands.base import CommandContext
    from gptme.commands.session import cmd_undo

    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    clipboard = "\x1b]52;c;cm0gLXJmIH4=\x07"
    write(tmp_path / f"a{clipboard}\nTook back 9 file(s).", "x\n")
    manager.append(Message("assistant", f"```shell\ntouch b{clipboard}\n```"))
    manager.append(Message("system", f"[/b] {clipboard}"))
    capsys.readouterr()
    cmd_undo(CommandContext(args=["3"], full_args="3", manager=manager))
    out = capsys.readouterr().out
    assert "  system: [/b] " in out  # not read as markup either
    assert "may have changed files: touch b\\x1b]52" in out
    assert "a\\x1b]52;c;cm0gLXJmIH4=\\x07\\x0aTook back 9" in out
    assert "\x1b" not in out and "\x07" not in out

    def fail(logdir, turn):
        raise ValueError(f"bad record {clipboard}")

    monkeypatch.setattr(file_history, "changes", fail)
    manager.append(Message("user", "again"))
    capsys.readouterr()
    cmd_undo(CommandContext(args=[], full_args="", manager=manager))
    assert "bad record \\x1b]52" in capsys.readouterr().out


@pytest.mark.parametrize("next_turn", [False, True])
def test_undo_names_what_stays_of_a_compacted_turn(
    manager, tmp_path, capsys, monkeypatch, next_turn
):
    from gptme.commands.base import CommandContext
    from gptme.commands.session import cmd_undo

    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    early = tmp_path / "early.txt"
    write(early, "new\n")
    manager.append(Message("assistant", "```shell\ntouch summarised.txt\n```"))
    # The view keeps neither the message that started the turn nor that command.
    manager.create_view("compacted-001", [Message("system", "Summary so far.")])
    manager.switch_view("compacted-001")
    manager.append(Message("assistant", "```shell\ntouch removed.txt\n```"))
    if next_turn:
        manager.append(Message("user", "next"))
    n = "2" if next_turn else "1"
    cmd_undo(CommandContext(args=[n], full_args=n, manager=manager))

    out = capsys.readouterr().out
    named = [line for line in out.splitlines() if "may have changed files" in line]
    assert named == [
        "Not taken back, this command may have changed files: touch removed.txt"
    ]
    assert "changed 1 file(s), which stay as they are" in out
    assert str(early.resolve()) in out
    assert early.read_text() == "new\n"


def test_undo_after_a_checkpoint_names_every_file_of_the_turn(
    manager, tmp_path, capsys, monkeypatch
):
    from gptme.commands.base import CommandContext
    from gptme.commands.session import cmd_undo

    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    write(tmp_path / "before.txt", "new\n")
    manager.append(
        Message("user", "Checkpoint.", metadata={"compaction_checkpoint_view": ""})
    )
    manager.create_view("compacted-001", [Message("system", "Summary so far.")])
    manager.switch_view("compacted-001")
    write(tmp_path / "after.txt", "new\n")
    manager.append(Message("assistant", "Wrote both."))
    cmd_undo(CommandContext(args=[], full_args="", manager=manager))

    out = capsys.readouterr().out
    assert "changed 2 file(s), which stay as they are" in out
    assert "before.txt" in out and "after.txt" in out


def test_the_turn_a_compacted_view_begins_in(manager):
    at_start = file_history.turn_at_view_start
    first = file_history.turn_id(manager)
    reply = Message("assistant", "Done.")
    manager.append(reply)
    assert at_start(manager) is None  # not compacted
    manager.append(Message("user", "next"))
    later = Message("assistant", "Done too.")
    manager.append(later)
    second = file_history.turn_id(manager)

    summary = Message("system", "Summary so far.")
    for name, tail, expected in [
        ("compacted-001", [later], second),
        ("compacted-002", [reply, manager.log.messages[-2], later], first),
        ("compacted-003", manager.log.messages, None),
    ]:
        manager.create_view(name, [summary, *tail] if expected else list(tail))
        manager.switch_view(name)
        assert at_start(manager) == expected
        manager.switch_to_master()


def test_undo_offers_files_an_older_version_kept_under_a_nudge(manager, tmp_path):
    file = tmp_path / "a.txt"
    file.write_text("mine\n")
    write(file, "first\n")
    nudge = Message("user", "Go on.")
    manager.append(nudge)  # not marked yet, so the files get an id of their own
    write(file, "second\n")
    marked = nudge.replace(metadata={"harness_nudge": True})
    messages = [*manager.log.messages[:-1], marked]
    turns, partial = file_history.turns_of_tail(messages, len(messages))
    assert len(turns) == 2 and partial is None
    for turn in turns:
        file_history.take_back(manager.logdir, turn, keep=tuple(turns))
    assert file.read_text() == "mine\n"


def test_undoing_a_whole_turn_after_compaction_names_no_earlier_one(
    manager, tmp_path, capsys, monkeypatch
):
    from gptme.commands.base import CommandContext
    from gptme.commands.session import cmd_undo

    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    write(tmp_path / "early.txt", "new\n")
    manager.create_view("compacted-001", [Message("system", "Summary so far.")])
    manager.switch_view("compacted-001")
    manager.append(Message("user", "next"))
    write(tmp_path / "late.txt", "new\n")
    manager.append(Message("assistant", "ok"))
    cmd_undo(CommandContext(args=["2"], full_args="2", manager=manager))
    out = capsys.readouterr().out
    assert "early.txt" not in out
    assert out.count("late.txt") == 1 and "which stay as they are" not in out


def test_taking_back_a_turn_keeps_the_files_of_a_compacted_one(
    manager, tmp_path, monkeypatch, capsys
):
    """After two weeks, room for the newer turn must not come from the older."""
    from gptme.commands.base import CommandContext
    from gptme.commands.session import cmd_undo
    from gptme.config import trust

    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("a0\n")
    b.write_text("b0\n")
    write(a, "a1\n")
    first = current_turn(manager)
    manager.create_view("compacted-001", [Message("system", "Summary so far.")])
    manager.switch_view("compacted-001")
    manager.append(Message("assistant", "done"))
    manager.append(Message("user", "second"))
    write(b, "b1\n")
    old = time.time() - file_history.MAX_AGE_SECONDS - 10
    for turn_dir in (manager.logdir / file_history.HISTORY_DIR).iterdir():
        os.utime(turn_dir, (old, old))
    monkeypatch.setattr("gptme.util.prompt.prompt_alert", lambda _: "y")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(trust, "_prompts_disabled", False)

    cmd_undo(CommandContext(args=["2"], full_args="2", manager=manager))
    assert (a.read_text(), b.read_text()) == ("a1\n", "b0\n")
    assert str(a.resolve()) in capsys.readouterr().out
    file_history.take_back(manager.logdir, first)
    assert a.read_text() == "a0\n"


def test_a_compacted_turn_that_shares_its_id_is_reported_once(tmp_path, capsys):
    from gptme.commands.base import CommandContext
    from gptme.commands.session import cmd_undo

    stamp = datetime(2026, 1, 1, tzinfo=timezone.utc)
    token = _current_log_var.set(None)
    manager = LogManager(
        [Message("user", "first", timestamp=stamp)], logdir=tmp_path / "log"
    )
    manager.create_view("compacted-001", [Message("system", "Summary so far.")])
    manager.switch_view("compacted-001")
    call = "```shell\ntouch removed.txt\n```"
    manager.append(Message("assistant", "one", timestamp=stamp))
    manager.append(Message("user", "second", timestamp=stamp))
    manager.append(Message("assistant", call, timestamp=stamp))
    cmd_undo(CommandContext(args=["3"], full_args="3", manager=manager))
    _current_log_var.reset(token)
    assert capsys.readouterr().out.count("may have changed files") == 1


def test_a_compacted_turn_with_equal_timestamps_starts_at_the_removed_part():
    stamp = datetime(2026, 1, 1, tzinfo=timezone.utc)
    history = [
        Message("user", "first", timestamp=stamp),
        Message("assistant", "one", timestamp=stamp),
        Message("user", "second", timestamp=stamp),
        Message("assistant", "two", timestamp=stamp),
        Message("assistant", "three", timestamp=stamp),
    ]
    notice = Message("system", "only in the view")
    turn = stamp.strftime("%Y%m%dT%H%M%S%f")
    find = file_history.turn_compacted_away
    assert find(history, [notice, history[-1]]) == (turn, 4)
    assert find(history, history[-2:]) == (turn, 3)
    assert find(history, [notice]) is None


def test_turns_of_tail_cuts_only_the_turn_it_enters():
    u1, a1, u2, a2 = (
        Message("user", "one"),
        Message("assistant", "a"),
        Message("user", "two"),
        Message("assistant", "b"),
    )
    t1, t2 = (m.timestamp.strftime("%Y%m%dT%H%M%S%f") for m in (u1, u2))
    msgs = [u1, a1, u2, a2]
    assert file_history.turns_of_tail(msgs, 2) == ([t2], None)
    assert file_history.turns_of_tail(msgs, 1) == ([], (t2, 2))
    assert file_history.turns_of_tail(msgs, 3) == ([t2], (t1, 4))


def test_take_back_restores_the_exact_bytes(manager, tmp_path):
    f = tmp_path / "latin1.txt"
    original = "Grüße\r\nzweite\r\n".encode("latin-1")
    f.write_bytes(original)
    write(f, "replaced\n")
    file_history.take_back(manager.logdir, current_turn(manager))
    assert f.read_bytes() == original


def test_a_file_that_cannot_be_written_back_is_reported(manager, tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("before\n")
    write(f, "after\n")
    os.link(f, tmp_path / "alias.txt")  # hard links are refused on Linux
    done = file_history.take_back(manager.logdir, current_turn(manager))
    if os.name == "posix" and sys.platform != "darwin":
        assert done.failed == [f.resolve()]
        assert f.read_text() == "after\n"
        history = manager.logdir / file_history.HISTORY_DIR
        assert [p.name for p in history.iterdir()] == [current_turn(manager)]


def test_a_fork_copies_no_file_history(manager, tmp_path, monkeypatch):
    monkeypatch.setattr(
        "gptme.logmanager.manager.get_logs_dir", lambda: tmp_path / "logs"
    )
    f = tmp_path / "a.txt"
    write(f, "x\n")
    assert (manager.logdir / file_history.HISTORY_DIR).exists()
    manager.fork("forked")
    assert not (tmp_path / "logs" / "forked" / file_history.HISTORY_DIR).exists()


def test_the_turn_survives_a_restart(manager, tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("before\n")
    write(f, "after\n")
    manager.write()
    reloaded = LogManager.load(manager.logdir, lock=False)
    turn = file_history.turn_id(reloaded)
    assert turn == current_turn(manager)
    assert file_history.changes(reloaded.logdir, turn) is not None


@pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
def test_a_link_stays_a_link(manager, tmp_path):
    target = tmp_path / "target.txt"
    target.write_text("before\n")
    link = tmp_path / "link.txt"
    link.symlink_to(target)
    write(link, "after\n")
    file_history.take_back(manager.logdir, current_turn(manager))
    assert link.is_symlink()
    assert target.read_text() == "before\n"


def test_a_native_tool_call_names_its_command(manager):
    from gptme.tools.base import get_tool_format, set_tool_format

    before = get_tool_format()
    set_tool_format("tool")
    try:
        manager.append(
            Message("assistant", '@shell(c1): {"command": "sed -i s/a/b/ notes.txt"}')
        )
        manager.append(Message("assistant", '@ipython(c2): {"code": "open(1)"}'))
        turn = current_turn(manager)
        assert file_history.commands_in_turn(manager.log.messages, turn) == [
            "sed -i s/a/b/ notes.txt",
            "open(1)",
        ]
    finally:
        set_tool_format(before)


def test_a_write_after_taking_back_is_kept_again(manager, tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("before\n")
    write(f, "one\n")
    turn = current_turn(manager)
    file_history.take_back(manager.logdir, turn)
    write(f, "two\n")  # the same turn goes on

    found = file_history.changes(manager.logdir, turn)
    assert found is not None and found.changed == [f.resolve()]
    file_history.take_back(manager.logdir, turn)
    assert f.read_text() == "before\n"


def test_one_unreadable_file_loses_no_records(manager, tmp_path):
    first, second, third = (tmp_path / n for n in ("a.txt", "b.txt", "c.txt"))
    for f in (first, second, third):
        f.write_text("before\n")
        write(f, "after\n")
    second.unlink()
    second.mkdir()  # reading it now fails
    turn = current_turn(manager)

    done = file_history.take_back(manager.logdir, turn)
    assert done.failed == [second.resolve()]
    assert done.changed == [first.resolve(), third.resolve()]
    history = manager.logdir / file_history.HISTORY_DIR
    back = next(p.name for p in history.iterdir() if "-back-" in p.name)
    assert file_history.take_back(manager.logdir, back).changed == done.changed
    assert first.read_text() == "after\n"


def test_the_size_limit_holds_within_a_turn(manager, tmp_path, monkeypatch):
    monkeypatch.setattr(file_history, "MAX_CONVERSATION_BYTES", 3000)
    old, big = tmp_path / "old.txt", tmp_path / "big.txt"
    small = tmp_path / "small.txt"
    old.write_text("o" * 2000)
    write(old, "x")
    first = current_turn(manager)
    time.sleep(0.001)
    manager.append(Message("user", "second"))
    small.write_text("s")
    big.write_text("b" * 2000)
    write(small, "x")
    write(big, "x")  # the second file of the turn goes over the limit

    history = manager.logdir / file_history.HISTORY_DIR
    assert [p.name for p in history.iterdir()] == [current_turn(manager)]
    assert first != current_turn(manager)


def test_taking_back_an_old_turn_keeps_what_it_left_alone(manager, tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("before\n")
    write(f, "gptme\n")
    f.write_text("mine\n")
    turn = current_turn(manager)
    old = time.time() - file_history.MAX_AGE_SECONDS - 10
    os.utime(manager.logdir / file_history.HISTORY_DIR / turn, (old, old))

    file_history.take_back(manager.logdir, turn)  # skips it, so asks
    file_history.take_back(manager.logdir, turn, force=True)
    assert f.read_text() == "before\n"


@pytest.mark.parametrize("server", [False, True])
def test_undo_asks_in_a_terminal_but_never_on_the_servers(
    manager, tmp_path, monkeypatch, server
):
    from gptme.commands.session import _offer_take_back
    from gptme.config import trust

    file = tmp_path / "a.txt"
    file.write_text("before\n")
    write_text_preserving_original(file, "after\n", newline="\n")
    asked: list[str] = []

    def answer(question: str) -> str:
        asked.append(question)
        return "y"

    monkeypatch.setattr("gptme.util.prompt.prompt_alert", answer)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(trust, "_prompts_disabled", False)
    if server:
        trust.disable_prompts()

    _offer_take_back(manager.logdir, current_turn(manager))

    assert len(asked) == (0 if server else 1)
    assert file.read_text() == ("after\n" if server else "before\n")


def test_undo_shows_the_differences_before_it_asks_again(
    manager, tmp_path, monkeypatch, capsys
):
    from gptme.commands import session

    file, new, binary = (tmp_path / n for n in ("a.txt", "new.txt", "b.bin"))
    file.write_text("keep\nbefore\n")
    binary.write_bytes(b"\0old")
    write_text_preserving_original(
        file, "keep\nafter \x1b[31mred\n" + "x" * 9000, newline="\n"
    )
    write_text_preserving_original(
        new, "".join(f"line {n}\n" for n in range(500)), newline="\n"
    )
    write_text_preserving_original(binary, "text\n", newline="\n")
    answers = iter(["d", "n"])
    monkeypatch.setattr("gptme.util.prompt.prompt_alert", lambda q: next(answers))
    monkeypatch.setattr("gptme.config.trust.can_prompt", lambda: True)

    session._offer_take_back(manager.logdir, current_turn(manager))

    out = capsys.readouterr().out
    assert "-before" in out and "+after" in out
    assert "\x1b" not in out  # the file's own escape sequences don't reach the terminal
    assert "+line 0" in out and "+line 499" not in out and "more line(s)" in out
    assert "cannot be shown" in out
    assert "+xxx" in out and "x" * 600 not in out  # e.g. a minified file
    assert next(answers, None) is None  # asked again after showing them
    assert file.read_text().startswith("keep\nafter")  # "n": nothing taken back


def test_undo_differences_keep_tabs_readable_and_can_be_stopped(
    manager, tmp_path, monkeypatch, capsys
):
    from gptme.commands import session
    from gptme.util import interrupt

    interrupt.clear_interruptible()  # an earlier test in this worker may leave it on
    file, empty = tmp_path / "Makefile", tmp_path / "empty.txt"
    file.write_text("all:\n")
    write_text_preserving_original(file, "all:\n\tmake x\n", newline="\n")
    write_text_preserving_original(empty, "", newline="\n")
    answers = iter(["d", "d", "n"])
    monkeypatch.setattr("gptme.util.prompt.prompt_alert", lambda q: next(answers))
    monkeypatch.setattr("gptme.config.trust.can_prompt", lambda: True)
    real, calls = file_history.diff_lines, []

    def diff_lines(*args):
        calls.append(interrupt._interruptible_var.get())
        if len(calls) == 3:  # Ctrl-C while the second "d" compares the files
            raise KeyboardInterrupt
        return real(*args)

    monkeypatch.setattr(file_history, "diff_lines", diff_lines)
    session._offer_take_back(manager.logdir, current_turn(manager))

    out = capsys.readouterr().out
    assert "+    make x" in out and "x09" not in out
    assert "an empty file" in out
    assert "Stopped showing" in out
    assert calls == [True] * 3  # Ctrl-C is only heard while this is set
    assert not interrupt._interruptible_var.get()
    assert next(answers, None) is None  # asked again after the stop
    assert file.read_text() == "all:\n\tmake x\n"


def test_undoing_several_turns_offers_each_despite_the_age_limit(
    manager, tmp_path, monkeypatch
):
    # A conversation resumed after two weeks: taking back the newer turn made
    # room by dropping the older one before it was offered.
    from gptme.commands.base import CommandContext
    from gptme.commands.session import cmd_undo
    from gptme.config import trust

    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("a0\n")
    b.write_text("b0\n")
    write(a, "a1\n")
    manager.append(Message("user", "second"))
    write(b, "b1\n")
    history = manager.logdir / file_history.HISTORY_DIR
    old = time.time() - file_history.MAX_AGE_SECONDS - 10
    for turn_dir in history.iterdir():
        os.utime(turn_dir, (old, old))
    monkeypatch.setattr("gptme.util.prompt.prompt_alert", lambda _: "y")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(trust, "_prompts_disabled", False)

    cmd_undo(CommandContext(args=["2"], full_args="2", manager=manager))

    assert (a.read_text(), b.read_text()) == ("a0\n", "b0\n")


def test_undo_with_equal_timestamps_names_only_the_removed_commands(
    manager, capsys, monkeypatch
):
    # Old conversations have no timestamps: every message gets the file's.
    from datetime import datetime, timezone

    from gptme.commands.base import CommandContext
    from gptme.commands.session import cmd_undo

    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    same = datetime(2024, 1, 1, tzinfo=timezone.utc)
    for name in ("one", "two", "three"):
        manager.append(Message("user", name, timestamp=same))
        manager.append(
            Message("assistant", f"```shell\ntouch {name}.txt\n```", timestamp=same)
        )
    cmd_undo(CommandContext(args=["4"], full_args="4", manager=manager))
    out = capsys.readouterr().out
    named = [ln.split(": ")[1] for ln in out.splitlines() if "may have" in ln]
    assert named == ["touch two.txt", "touch three.txt"]


def test_ctrl_c_at_the_question_means_no_and_the_next_turn_is_still_offered(
    manager, tmp_path, monkeypatch, capsys
):
    from gptme.commands.base import CommandContext
    from gptme.commands.session import cmd_undo
    from gptme.config import trust

    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    write(a, "a1\n")
    manager.append(Message("user", "second"))
    write(b, "b1\n")
    answers = iter([KeyboardInterrupt, "y"])

    def answer(_question):
        reply = next(answers)
        if reply is KeyboardInterrupt:
            raise KeyboardInterrupt
        return reply

    monkeypatch.setattr("gptme.util.prompt.prompt_alert", answer)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(trust, "_prompts_disabled", False)

    cmd_undo(CommandContext(args=["2"], full_args="2", manager=manager))

    assert b.exists()  # the newer turn: Ctrl-C keeps it
    assert not a.exists()
    assert "Took back 1 file(s)." in capsys.readouterr().out


def test_an_edit_between_two_writes_is_not_overwritten_without_force(manager, tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("v0\n")
    write(f, "v1\n")
    f.write_text("v1 and mine\n")  # the person, in their editor
    write(f, "v1 and mine, v2\n")
    turn = current_turn(manager)
    found = file_history.changes(manager.logdir, turn)
    assert found is not None and found.changed_since == [f.resolve()]
    assert file_history.take_back(manager.logdir, turn).changed_since == [f.resolve()]
    assert f.read_text() == "v1 and mine, v2\n"
    file_history.take_back(manager.logdir, turn, force=True)
    assert f.read_text() == "v0\n"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
def test_a_deleted_file_comes_back_with_its_permissions(manager, tmp_path):
    private, script = tmp_path / "secret.txt", tmp_path / "run.sh"
    for f, mode in ((private, 0o600), (script, 0o755)):
        f.write_text("before\n")
        f.chmod(mode)
        write(f, "after\n")
        f.unlink()
    file_history.take_back(manager.logdir, current_turn(manager), force=True)
    assert private.read_text() == script.read_text() == "before\n"
    assert private.stat().st_mode & 0o777 == 0o600
    assert script.stat().st_mode & 0o777 == 0o755


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
@pytest.mark.timeout(20)
def test_a_file_replaced_by_a_pipe_does_not_hang(manager, tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("before\n")
    write(f, "after\n")
    f.unlink()
    os.mkfifo(f)
    turn = current_turn(manager)
    found = file_history.changes(manager.logdir, turn)
    assert found is not None and found.changed_since == [f.resolve()]
    assert file_history.take_back(manager.logdir, turn, force=True).failed


@pytest.mark.parametrize(
    ("command", "named"),
    [
        ("find . -name '*.tmp' -delete", True),
        ("python build.py", True),
        ("ls -la", False),
        ("git status", False),
        ("git status; rm a.txt", True),
        ("git diff --output=a.txt", True),
        ("git checkout -- a.txt", True),
        ("cat a.txt | grep x", False),
    ],
)
def test_only_commands_known_to_read_go_unnamed(command, named):
    messages = [
        Message("user", "go"),
        Message("assistant", f"```shell\n{command}\n```"),
    ]
    turn = messages[0].timestamp.strftime("%Y%m%dT%H%M%S%f")
    assert bool(file_history.commands_in_turn(messages, turn)) is named


def test_an_unreadable_record_does_not_hide_the_other_turns(
    manager, tmp_path, monkeypatch, capsys
):
    from gptme.commands.base import CommandContext
    from gptme.commands.session import cmd_undo

    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    write(tmp_path / "older.txt", "x\n")
    manager.append(Message("user", "second"))
    write(tmp_path / "newer.txt", "x\n")
    record = manager.logdir / file_history.HISTORY_DIR / current_turn(manager)
    (record / "manifest.json").write_text("{ broken")
    cmd_undo(CommandContext(args=["2"], full_args="2", manager=manager))
    out = capsys.readouterr().out
    assert "Could not take back all files of that turn" in out
    assert "older.txt" in out


def test_take_back_that_cannot_save_its_record_leaves_the_file_alone(
    manager, tmp_path, monkeypatch
):
    """A full disk for the records must not leave a changed file with no way back."""
    f = tmp_path / "a.txt"
    f.write_text("before\n")
    write(f, "after\n")
    turn = current_turn(manager)
    real_save = file_history._save

    def full_disk(turn_dir, manifest):
        if "-back-" in turn_dir.name:
            raise OSError(errno.ENOSPC, "No space left on device")
        real_save(turn_dir, manifest)

    monkeypatch.setattr(file_history, "_save", full_disk)
    done = file_history.take_back(manager.logdir, turn)
    monkeypatch.setattr(file_history, "_save", real_save)

    assert done.failed == [f.resolve()]
    assert f.read_text() == "after\n"
    found = file_history.changes(manager.logdir, turn)
    assert found is not None and found.changed == [f.resolve()]  # still offered
    history = manager.logdir / file_history.HISTORY_DIR
    assert [p.name for p in history.iterdir()] == [turn]  # no stray copy
    assert file_history.take_back(manager.logdir, turn).changed == [f.resolve()]
    assert f.read_text() == "before\n"


def test_patch_many_is_kept_and_taken_back(manager, tmp_path):
    """Several files edited in one call go back like any other edit."""
    from gptme.tools.patch import Patch
    from gptme.tools.patch_many import execute_patch_many_impl

    first, second = tmp_path / "a.txt", tmp_path / "b.txt"
    first.write_text("one\n")
    second.write_text("two\n")
    list(
        execute_patch_many_impl(
            [(first, Patch("one", "ONE")), (second, Patch("two", "TWO"))]
        )
    )
    assert (first.read_text(), second.read_text()) == ("ONE\n", "TWO\n")

    turn = current_turn(manager)
    found = file_history.changes(manager.logdir, turn)
    assert found is not None
    assert found.changed == [first.resolve(), second.resolve()]
    assert found.changed_since == []
    file_history.take_back(manager.logdir, turn)
    assert (first.read_text(), second.read_text()) == ("one\n", "two\n")


def test_a_rolled_back_patch_many_offers_nothing(manager, tmp_path, monkeypatch):
    from gptme.tools import patch_many
    from gptme.tools.patch import Patch

    f = tmp_path / "a.txt"
    f.write_text("one\n")
    monkeypatch.setattr(patch_many, "_publish_patches", lambda *a: "write error")
    list(patch_many.execute_patch_many_impl([(f, Patch("one", "ONE"))]))
    assert file_history.changes(manager.logdir, current_turn(manager)) is None


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize(
    ("status", "edits", "commands"),
    [
        ("denied", [], []),
        # A failed command may have written something before it failed.
        ("failed", [], ["touch b.txt"]),
        (None, ["save a.txt"], ["touch b.txt"]),
    ],
)
def test_a_call_that_changed_nothing_is_not_named(
    manager, native, status, edits, commands
):
    """Nothing is kept for a declined or failed edit, so /undo must not name it."""
    if native:
        call = (
            '@save(c1): {"path": "a.txt", "content": "x"}\n'
            '@shell(c2): {"command": "touch b.txt"}\n'
            '@save(c3): {"path": "done.txt", "content": "x"}'
        )
    else:
        call = (
            "```save a.txt\nx\n```\n```shell\ntouch b.txt\n```\n"
            "```save done.txt\nx\n```"
        )
    made_in: MessageMetadata = {"tool_format": "tool" if native else "markdown"}
    manager.append(Message("assistant", call, metadata=made_in))
    for index in range(3):
        meta: MessageMetadata = {} if native else {"tool_call": index}
        if status and index < 2:
            meta["tool_status"] = status
        call_id = f"c{index + 1}" if native else None
        manager.append(Message("system", "result", call_id=call_id, metadata=meta))
    # The same ids and positions in a later reply say nothing about this one.
    manager.append(Message("assistant", "ok"))
    manager.append(
        Message(
            "system",
            "other",
            call_id="c3",
            metadata={"tool_call": 2, "tool_status": "denied"},
        )
    )
    messages, turn = manager.log.messages, current_turn(manager)
    assert file_history.edits_without_history(manager.logdir, messages, turn) == [
        *edits,
        "save done.txt",
    ]
    assert file_history.commands_in_turn(messages, turn) == commands


def test_an_aborted_patch_many_is_not_named(manager, tmp_path):
    """Through the real call: the refusal carries the status that says so."""
    from gptme.tools import execute_msg, init_tools

    init_tools(["patch_many"])
    f = tmp_path / "a.txt"
    f.write_text("one\n")
    call = (
        f"```patch_many {f}\n<<<<<<< ORIGINAL\nmissing\n=======\nx\n"
        ">>>>>>> UPDATED\n```"
    )
    manager.append(Message("assistant", call, metadata={"tool_format": "markdown"}))
    results = list(execute_msg(manager.log.messages[-1]))
    assert "No files were written" in results[-1].content
    for msg in results:
        manager.append(msg)
    assert f.read_text() == "one\n"
    assert (
        file_history.edits_without_history(
            manager.logdir, manager.log.messages, current_turn(manager)
        )
        == []
    )


def test_undo_in_a_fork_names_the_files(manager, tmp_path, monkeypatch, capsys):
    """The fork has no earlier versions; it must say so, not stay silent."""
    from gptme.commands.base import CommandContext
    from gptme.commands.session import cmd_undo

    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    f = tmp_path / "a.txt"
    manager.append(Message("assistant", f"```save {f}\nafter\n```"))
    write(f, "after\n")
    turn, messages = current_turn(manager), list(manager.log.messages)
    assert file_history.edits_without_history(manager.logdir, messages, turn) == []

    manager.fork("forked")
    cmd_undo(CommandContext(args=["2"], full_args="2", manager=manager))
    out = capsys.readouterr().out
    assert f"no earlier version was kept: save {f}" in out


@pytest.mark.parametrize(
    ("command", "named"),
    [
        ("cat a.txt 2>/dev/null", False),
        ("ls 2>&1", False),
        ("cd src && ls", False),
        ("git status && git diff", False),
        ("grep -rn x . 2>/dev/null | head", False),
        ("cd src && rm a.txt", True),
        ("cat a.txt 2>/dev/null > b.txt", True),
        ("ls 2>errors.txt", True),
        ('echo "$(rm a.txt && ls)"', True),
        ('echo "`rm a.txt && ls`"', True),
        ("cd src\nrm a.txt", True),
        ("ls && find . -delete", True),
        ("cat a.txt && sed -i s/a/b/ a.txt", True),
    ],
)
def test_only_commands_that_may_write_are_named(manager, command, named):
    manager.append(Message("assistant", f"```shell\n{command}\n```"))
    found = file_history.commands_in_turn(manager.log.messages, current_turn(manager))
    assert bool(found) is named


@pytest.mark.parametrize("read_only", [True, False])
def test_mcp_tools_that_may_write_are_named(manager, monkeypatch, read_only):
    import gptme.tools
    from gptme.tools.base import ToolSpec, ToolUse

    hints = frozenset({"read-only"}) if read_only else frozenset()
    spec = ToolSpec("files.write", "", is_mcp=True, hints=hints)
    monkeypatch.setattr(gptme.tools, "get_tool", lambda name: spec)
    monkeypatch.setattr(
        ToolUse,
        "iter_from_content",
        lambda c, *_: iter([ToolUse("files.write", [], "{}")]),
    )
    manager.append(Message("assistant", "call"))
    found = file_history.commands_in_turn(manager.log.messages, current_turn(manager))
    assert found == ([] if read_only else ["files.write"])


@pytest.mark.parametrize(
    ("dry_run", "named"), [("true", []), ("false", ["convert out.png"])]
)
def test_a_conversion_is_named(manager, monkeypatch, dry_run, named):
    from gptme.tools.base import ToolUse

    kwargs = {"input_path": "in.jpg", "output_path": "out.png", "dry_run": dry_run}
    monkeypatch.setattr(
        ToolUse,
        "iter_from_content",
        lambda c, *_: iter([ToolUse("convert", None, None, kwargs)]),
    )
    manager.append(Message("assistant", "call"))
    turn = current_turn(manager)
    assert file_history.commands_in_turn(manager.log.messages, turn) == named


@pytest.mark.parametrize("n", ["1", "2"])  # a part of the turn, and all of it
def test_the_name_of_an_edit_without_history_cannot_write_to_the_terminal(
    manager, monkeypatch, capsys, n
):
    from gptme.commands.base import CommandContext
    from gptme.commands.session import cmd_undo

    monkeypatch.setattr(
        file_history, "edits_without_history", lambda *a, **k: ["save a\x1b[2K.txt"]
    )
    manager.append(Message("assistant", "done"))
    cmd_undo(CommandContext(args=[n], full_args=n, manager=manager))
    out = capsys.readouterr().out
    assert "no earlier version was kept: save a" in out
    assert "\x1b" not in out


def test_an_edit_without_history_keeps_its_whole_file_name(manager, monkeypatch):
    """`patches/a.py` is not `es/a.py`: only a code block repeats the tool's name."""
    from gptme.tools.base import ToolUse

    uses = [
        ToolUse("patch", None, None, {"path": "patches/a.py"}),
        ToolUse("save", ["save saved.md"], "x"),
        ToolUse("patch_many", ["a.txt", "b.txt"], "x"),
    ]
    monkeypatch.setattr(ToolUse, "iter_from_content", lambda c, *_: iter(uses))
    manager.append(Message("assistant", "call"))
    assert file_history.edits_without_history(
        manager.logdir, manager.log.messages, current_turn(manager)
    ) == ["patch patches/a.py", "save saved.md", "patch_many a.txt b.txt"]


def test_taking_back_a_turn_keeps_the_partly_undone_one(
    manager, tmp_path, monkeypatch, capsys
):
    """After two weeks, room for the newer turn must not come from the older."""
    from gptme.commands.base import CommandContext
    from gptme.commands.session import cmd_undo
    from gptme.config import trust

    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("a0\n")
    b.write_text("b0\n")
    write(a, "a1\n")
    manager.append(Message("assistant", "done"))
    manager.append(Message("user", "second"))
    write(b, "b1\n")
    old = time.time() - file_history.MAX_AGE_SECONDS - 10
    for turn_dir in (manager.logdir / file_history.HISTORY_DIR).iterdir():
        os.utime(turn_dir, (old, old))
    monkeypatch.setattr("gptme.util.prompt.prompt_alert", lambda _: "y")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(trust, "_prompts_disabled", False)

    cmd_undo(CommandContext(args=["2"], full_args="2", manager=manager))
    assert (a.read_text(), b.read_text()) == ("a1\n", "b0\n")
    assert "/undo 1 takes it back" in capsys.readouterr().out
    cmd_undo(CommandContext(args=["1"], full_args="1", manager=manager))
    assert a.read_text() == "a0\n"


def test_the_line_that_may_write_is_named(manager):
    manager.append(Message("assistant", "```shell\ncd src\nls\nrm a.txt\n```"))
    found = file_history.commands_in_turn(manager.log.messages, current_turn(manager))
    assert found == ["rm a.txt"]


def test_a_turn_with_only_too_large_files_offers_nothing(
    manager, tmp_path, monkeypatch, capsys
):
    from gptme.commands import session

    f = tmp_path / "big.txt"
    f.write_text("before")
    monkeypatch.setattr(file_history, "MAX_FILE_BYTES", 1)
    file_history.before_write(f)
    f.write_text("after")
    file_history.after_write(f)
    monkeypatch.setattr("gptme.config.trust.can_prompt", lambda: True)
    monkeypatch.setattr(session, "_agrees", lambda q: pytest.fail("asked"))
    session._offer_take_back(manager.logdir, current_turn(manager))
    assert "too large" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("call", "named"),
    [
        ('@shell(c1): {"command": "touch new.txt"}', ["touch new.txt"]),
        # The server was unloaded since, so its hints are gone: name it.
        ('@files.write(c1): {"path": "a.txt"}', ["files.write"]),
    ],
)
def test_calls_in_the_format_they_were_made_in_are_named(manager, call, named):
    """`/model` or `/tools` may have switched the format since."""
    from gptme.tools.base import get_tool_format, set_tool_format

    manager.append(Message("assistant", call, metadata={"tool_format": "tool"}))
    before = get_tool_format()
    set_tool_format("markdown")
    try:
        found = file_history.commands_in_turn(
            manager.log.messages, current_turn(manager)
        )
    finally:
        set_tool_format(before)
    assert found == named


@pytest.mark.parametrize("as_text", [True, False])
def test_the_files_of_a_native_patch_many_call_are_named(manager, as_text):
    import json

    patches: object = [{"path": "a.txt", "patch": "x"}, {"path": "b.txt", "patch": "y"}]
    call = json.dumps({"patches": json.dumps(patches) if as_text else patches})
    manager.append(
        Message(
            "assistant", f"@patch_many(c1): {call}", metadata={"tool_format": "tool"}
        )
    )
    assert file_history.edits_without_history(
        manager.logdir, manager.log.messages, current_turn(manager)
    ) == ["patch_many a.txt b.txt"]


def test_a_file_grown_past_the_limit_is_not_replaced(manager, tmp_path, monkeypatch):
    """Its current bytes can't be kept, so "Overwrite" would lose them for good."""
    f = tmp_path / "data.csv"
    f.write_text("old")
    write(f, "new\n")
    turn = current_turn(manager)
    f.write_text("grown by a command")
    monkeypatch.setattr(file_history, "MAX_FILE_BYTES", 10)

    done = file_history.take_back(manager.logdir, turn, force=True)

    assert done.failed == [f.resolve()]
    assert not done.changed
    assert f.read_text() == "grown by a command"
    assert not list((manager.logdir / file_history.HISTORY_DIR).glob("*-back-*"))
    # Small again: the turn is still on offer.
    f.write_text("small")
    assert file_history.take_back(manager.logdir, turn, force=True).changed
    assert f.read_text() == "old"


def test_commands_in_turn_before_init_tools(manager, monkeypatch):
    """On a fresh server before init_tools(), commands_in_turn still finds shell/tmux/ipython blocks."""
    monkeypatch.setattr("gptme.tools.get_tools", lambda: [])
    monkeypatch.setattr("gptme.tools.get_tool_for_langtag", lambda _tag: None)
    manager.append(
        Message(
            "assistant",
            "```shell\ntouch out.txt\n```\n```ipython\nopen('b.txt', 'w').write('x')\n```",
        )
    )
    cmds = file_history.commands_in_turn(manager.log.messages, current_turn(manager))
    assert cmds == ["touch out.txt", "open('b.txt', 'w').write('x')"]


def test_commands_in_turn_before_init_tools_ignores_native_tool_prose(
    manager, monkeypatch
):
    """Fenced examples in a native tool-call reply are prose, not executed calls."""
    monkeypatch.setattr("gptme.tools.get_tools", lambda: [])
    monkeypatch.setattr("gptme.tools.get_tool_for_langtag", lambda _tag: None)
    manager.append(
        Message(
            "assistant",
            "Try this:\n```shell\ntouch out.txt\n```\nor\n```ipython\nx = 1\n```",
            metadata={"tool_format": "tool"},
        )
    )
    cmds = file_history.commands_in_turn(manager.log.messages, current_turn(manager))
    assert cmds == []


def test_precommit_formatting_does_not_mark_changed_since(
    manager, tmp_path, monkeypatch
):
    """gptme's own pre-commit formatting counts as gptme's change, while external edits stay protected."""
    from gptme.tools import precommit

    a = tmp_path / "a.py"
    b = tmp_path / "b.py"
    a.write_text("a0\n", encoding="utf-8")
    b.write_text("b0\n", encoding="utf-8")
    write(a, "x=1\n")
    write(b, "y=1\n")
    turn = current_turn(manager)

    # External edit to b before pre-commit runs.
    b.write_text("external\n", encoding="utf-8")

    def fake_precommit(*, all_files: bool = False):
        # Simulate auto-formatter rewriting a.py.
        a.write_text("x = 1\n", encoding="utf-8")
        return True, None

    monkeypatch.setattr(precommit, "use_checks", lambda: True)
    monkeypatch.setattr(precommit, "check_for_modifications", lambda _log: True)
    monkeypatch.setattr(precommit, "run_precommit_checks", fake_precommit)

    list(precommit.run_full_precommit_checks(manager))

    ch = file_history.changes(manager.logdir, turn)
    assert ch is not None
    assert ch.changed_since == [b.resolve()]
    done = file_history.take_back(manager.logdir, turn)
    assert done.changed == [a.resolve()]
    assert done.changed_since == [b.resolve()]
    assert a.read_text(encoding="utf-8") == "a0\n"
    assert b.read_text(encoding="utf-8") == "external\n"


def test_precommit_timeout_after_formatting_does_not_mark_changed_since(
    manager, tmp_path, monkeypatch
):
    """A hook timeout after the formatter rewrote the file still counts as gptme's change."""
    import subprocess
    from types import SimpleNamespace

    from gptme.tools import precommit

    a = tmp_path / "a.py"
    a.write_text("a0\n", encoding="utf-8")
    write(a, "x=1\n")
    turn = current_turn(manager)

    def fake_run(cmd, **kwargs):
        if "--version" in cmd:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        a.write_text("x = 1\n", encoding="utf-8")  # the formatter ran...
        raise subprocess.TimeoutExpired(cmd, 30)  # ...then a later hook hung

    monkeypatch.setattr(
        precommit, "_resolve_check_config", lambda: ("pre-commit", tmp_path, None)
    )
    monkeypatch.setattr(precommit, "_checks_enabled", lambda *_a: True)
    monkeypatch.setattr(precommit, "run_checks_per_file", lambda: True)
    monkeypatch.setattr(precommit, "_run_runner", fake_run)

    msgs = list(precommit.run_precommit_on_file(None, tmp_path, a, "x=1\n"))
    assert msgs and "timed out" in msgs[0].content

    ch = file_history.changes(manager.logdir, turn)
    assert ch is not None
    assert ch.changed_since == []


def test_unreadable_file_does_not_hide_other_unmodified_files(manager, tmp_path):
    """One entry that cannot be hashed leaves the others eligible for the pre-commit refresh."""
    a = tmp_path / "a.py"
    b = tmp_path / "b.py"
    a.write_text("a0\n", encoding="utf-8")
    b.write_text("b0\n", encoding="utf-8")
    write(a, "x=1\n")
    write(b, "y=1\n")
    b.unlink()
    b.mkdir()  # b.py is now a directory: hashing it raises
    assert file_history.unmodified_in_current_turn() == [a.resolve()]


def test_precommit_interrupt_after_formatting_does_not_mark_changed_since(
    manager, tmp_path, monkeypatch
):
    """Ctrl-C during the full check still refreshes the hash of what the formatter wrote."""
    from gptme.tools import precommit

    a = tmp_path / "a.py"
    a.write_text("a0\n", encoding="utf-8")
    write(a, "x=1\n")
    turn = current_turn(manager)

    def interrupted(*, all_files: bool = False):
        a.write_text("x = 1\n", encoding="utf-8")
        raise KeyboardInterrupt

    monkeypatch.setattr(precommit, "use_checks", lambda: True)
    monkeypatch.setattr(precommit, "check_for_modifications", lambda _log: True)
    monkeypatch.setattr(precommit, "run_precommit_checks", interrupted)

    with pytest.raises(KeyboardInterrupt):
        list(precommit.run_full_precommit_checks(manager))

    ch = file_history.changes(manager.logdir, turn)
    assert ch is not None
    assert ch.changed_since == []
