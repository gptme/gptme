"""A corrupt conversation.jsonl must degrade to skipped lines, not crash readers."""

import os
from pathlib import Path

import pytest
from click.testing import CliRunner

from gptme.cli.cmd_resume import resume
from gptme.dirs import get_logs_dir
from gptme.logmanager import Log, LogManager, list_conversations
from gptme.message import Message

GOOD = b'{"role": "user", "content": "hello", "timestamp": "2026-10-05T10:00:00"}\n'

# Rows whose metadata is the wrong shape: valid JSON, so they pass the JSONL
# reader, but the listing scan must not call ``.get`` on them.
BAD_METADATA = (
    b'{"role": "system", "content": "note", "metadata": 5}\n'
    b'{"role": "system", "content": "note", "metadata": "oops"}\n'
    b'{"role": "system", "content": "note", "metadata": ["x"]}\n'
    b'{"role": "system", "content": "note", "metadata": {"usage": "oops"}}\n'
)


def _write(tmp_path: Path, *chunks: bytes) -> Path:
    conv = tmp_path / "conversation.jsonl"
    conv.parent.mkdir(parents=True, exist_ok=True)
    conv.write_bytes(b"".join(chunks))
    return conv


def test_read_jsonl_skips_unusable_lines(tmp_path: Path):
    conv = _write(
        tmp_path,
        b"[]\n",
        b"5\n",
        b'"str"\n',
        b'{"role": "user", "content": "x", "timestamp": "notadate"}\n',
        b'{"role": "user"}\n',
        b'{"role": 5, "content": ["x"]}\n',
        b'{"role": "assistant", "content": null}\n',
        GOOD,
    )
    messages = Log.read_jsonl(conv).messages
    assert [m.content for m in messages] == ["hello"]


def test_read_jsonl_survives_invalid_utf8(tmp_path: Path):
    conv = _write(tmp_path, b"\xff\xfe\x80\n", GOOD)
    messages = Log.read_jsonl(conv).messages
    assert [m.content for m in messages] == ["hello"]


def test_resume_list_survives_corrupt_session(tmp_path: Path, monkeypatch):
    logs = tmp_path / "logs"
    bad = logs / "2026-10-05-bad"
    bad.mkdir(parents=True)
    (bad / "conversation.jsonl").write_bytes(b"\xff\xfe\x80\n[]\n" + GOOD)
    (bad / "config.toml").write_bytes(b"\xff\xfe")
    monkeypatch.setattr("gptme.cli.cmd_resume._get_logs_dir", lambda: logs)
    for args in (["--list"], ["--session", str(bad)]):
        result = CliRunner().invoke(resume, args)
        assert result.exit_code == 0, (args, result.output, result.exception)


@pytest.mark.parametrize("large_file", [False, True])
def test_list_conversations_survives_corrupt_metadata(
    tmp_path: Path, monkeypatch, large_file: bool
):
    """A row with a non-object ``metadata``/``usage`` must be skipped.

    The full scan aggregates cost and token metadata, but a wrong-typed field
    used to abort the scan and with it every listing that reads this file —
    including ``gptme-util chats list`` and the recent-chats prompt. Above the
    8 KiB tail window the fast scan reads the same rows through a second code
    path, so both are exercised.
    """
    logs = tmp_path / "logs"
    conv = logs / "2026-10-05-badmeta" / "conversation.jsonl"
    conv.parent.mkdir(parents=True)
    padding = GOOD * 120 if large_file else b""
    # The corrupt rows come last so the tail scan meets them first.
    conv.write_bytes(padding + GOOD + BAD_METADATA)
    assert large_file == (conv.stat().st_size > 8192)
    monkeypatch.setattr("gptme.logmanager.conversations.get_logs_dir", lambda: logs)

    for detail in (True, False):
        convs = list_conversations(limit=5, include_test=True, detail=detail)
        assert [c.id for c in convs] == ["2026-10-05-badmeta"], detail
        assert convs[0].messages == (padding + GOOD + BAD_METADATA).count(b"\n")


@pytest.mark.parametrize("kind", ["directory", "mode000"])
def test_list_conversations_skips_unreadable_entry(
    tmp_path: Path, monkeypatch, kind: str
):
    """One unreadable conversation must not make the whole listing raise."""
    if kind == "mode000" and (os.name == "nt" or os.geteuid() == 0):
        pytest.skip("needs POSIX permissions enforced for this user")
    logs = tmp_path / "logs"
    for name in ("2026-10-05-good-1", "2026-10-05-good-2"):
        _write(logs / name, GOOD)
    bad = logs / "2026-10-05-bad" / "conversation.jsonl"
    if kind == "directory":
        bad.mkdir(parents=True)
    else:
        _write(bad.parent, GOOD)
        bad.chmod(0)
    monkeypatch.setattr("gptme.logmanager.conversations.get_logs_dir", lambda: logs)

    try:
        for detail in (True, False):
            convs = list_conversations(limit=10, include_test=True, detail=detail)
            assert sorted(c.id for c in convs) == [
                "2026-10-05-good-1",
                "2026-10-05-good-2",
            ], detail
    finally:
        if kind == "mode000":
            bad.chmod(0o644)


# A JSONL row from a different schema, and a malformed row with no final
# newline. Neither can be safely treated as an empty conversation.
UNREADABLE = b'{"role":"user","content":[{"type":"text","text":"original"}]}\n\xffbad'


@pytest.mark.parametrize("branch", ["main", "feature"])
def test_load_refuses_nonempty_transcript_without_valid_messages(
    tmp_path: Path, branch: str
) -> None:
    logfile = (
        tmp_path / "conversation.jsonl"
        if branch == "main"
        else tmp_path / "branches" / f"{branch}.jsonl"
    )
    logfile.parent.mkdir(parents=True, exist_ok=True)
    logfile.write_bytes(UNREADABLE)
    assert Log.read_jsonl(logfile).messages == []

    with pytest.raises(ValueError, match="No valid messages"):
        manager = LogManager.load(
            tmp_path,
            branch=branch,
            create=True,
            lock=False,
            initial_msgs=[Message("system", "fresh initial prompt")],
        )
        manager.append(Message("user", "first new message"))

    assert logfile.read_bytes() == UNREADABLE


def test_plain_unlocked_load_can_read_but_not_write_unreadable_transcript(
    tmp_path: Path,
) -> None:
    logfile = _write(tmp_path, UNREADABLE)
    manager = LogManager.load(tmp_path, lock=False)

    assert manager.log.messages == []
    with pytest.raises(ValueError, match="No valid messages"):
        manager.append(Message("user", "first new message"))
    with pytest.raises(ValueError, match="No valid messages"):
        manager.write()
    with pytest.raises(ValueError, match="No valid messages"):
        manager.preserve_lossless_log()
    with pytest.raises(ValueError, match="No valid messages"):
        manager.create_view("empty", [])

    assert not (tmp_path / "lossless.jsonl").exists()
    assert not (tmp_path / "views").exists()
    assert manager.log.messages == []
    assert logfile.read_bytes() == UNREADABLE


@pytest.mark.parametrize(
    ("readable_branch", "unreadable_branch"),
    [
        ("main", "feature"),
        ("feature", "main"),
    ],
)
def test_switching_to_unreadable_transcript_does_not_rewrite_it(
    tmp_path: Path, readable_branch: str, unreadable_branch: str
) -> None:
    main = _write(tmp_path, GOOD if readable_branch == "main" else UNREADABLE)
    feature = tmp_path / "branches" / "feature.jsonl"
    feature.parent.mkdir()
    feature.write_bytes(GOOD if readable_branch == "feature" else UNREADABLE)
    readable, unreadable = (
        (main, feature) if readable_branch == "main" else (feature, main)
    )
    empty = feature.with_name("empty.jsonl")
    empty.touch()

    manager = LogManager.load(tmp_path, branch=readable_branch, lock=False)
    manager.append(Message("user", "before switch", quiet=True))

    with pytest.raises(ValueError, match="No valid messages") as exc:
        manager.branch(unreadable_branch)

    assert str(unreadable) in str(exc.value)
    assert manager.current_branch == readable_branch
    assert unreadable.read_bytes() == UNREADABLE

    manager.branch("empty")
    manager.append(Message("user", "new history", quiet=True))
    manager.branch(readable_branch)
    manager.append(Message("user", "after switch", quiet=True))

    assert [msg.content for msg in Log.read_jsonl(readable)] == [
        "hello",
        "before switch",
        "after switch",
    ]
    assert [msg.content for msg in Log.read_jsonl(empty)] == ["new history"]
    assert unreadable.read_bytes() == UNREADABLE


@pytest.mark.parametrize(
    ("readable_branch", "unreadable_branch"),
    [
        ("main", "feature"),
        ("feature", "main"),
    ],
)
def test_writing_healthy_branch_leaves_unreadable_sibling_alone(
    tmp_path: Path, readable_branch: str, unreadable_branch: str
) -> None:
    def transcript(branch: str) -> Path:
        return tmp_path / (
            "conversation.jsonl" if branch == "main" else f"branches/{branch}.jsonl"
        )

    good = transcript(readable_branch)
    bad = transcript(unreadable_branch)
    (tmp_path / "branches").mkdir()
    good.write_bytes(GOOD)
    bad.write_bytes(UNREADABLE)
    manager = LogManager.load(tmp_path, branch=readable_branch, lock=False)

    # Shrinking the unreadable file in place must not trigger a rewrite from
    # the stale empty parse while the manager writes a different branch.
    bad.write_bytes(UNREADABLE[:-1])
    manager.append(Message("user", "keep working", quiet=True))

    assert [msg.content for msg in Log.read_jsonl(good)] == ["hello", "keep working"]
    assert bad.read_bytes() == UNREADABLE[:-1]


@pytest.mark.parametrize("initial", [b"", GOOD, b"[]\n" + GOOD])
def test_load_keeps_empty_and_recoverable_transcripts_resumable(
    tmp_path: Path, initial: bytes
) -> None:
    logfile = _write(tmp_path, initial)
    manager = LogManager.load(
        tmp_path,
        create=True,
        lock=False,
        initial_msgs=[Message("system", "fresh initial prompt")],
    )
    manager.append(Message("user", "first new message"))

    assert [m.content for m in Log.read_jsonl(logfile)] == [
        "hello" if initial else "fresh initial prompt",
        "first new message",
    ]
    assert logfile.read_bytes().startswith(initial)


def test_load_does_not_treat_io_error_as_invalid_transcript(tmp_path: Path) -> None:
    logfile = tmp_path / "conversation.jsonl"
    logfile.mkdir()

    with pytest.raises((PermissionError, IsADirectoryError)):
        LogManager.load(tmp_path, create=True, lock=False)

    assert logfile.is_dir()


def test_cli_resume_refuses_to_modify_unreadable_transcript(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib

    from gptme.cli.main import main

    chat = importlib.import_module("gptme.chat")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(chat, "init", lambda *args, **kwargs: None)
    # The CLI's logging setup replaces the process-wide handlers. Keep this
    # resume regression from changing logging for later tests.
    monkeypatch.setattr("gptme.init.init_logging", lambda *args, **kwargs: None)
    logfile = _write(get_logs_dir() / "corrupt-resume", UNREADABLE)
    sent: list[str] = []

    def send_without_model(
        manager: LogManager,
        prompt_queue: list[Message],
        *args: object,
        **kwargs: object,
    ) -> None:
        sent.append(prompt_queue[0].content)
        manager.append(prompt_queue[0])

    monkeypatch.setattr(chat, "_run_chat_loop", send_without_model)

    for _ in range(2):
        result = CliRunner().invoke(
            main,
            [
                "--resume",
                "--name",
                "corrupt-resume",
                "--non-interactive",
                "--model",
                "openai/gpt-4o-mini",
                "first new message",
            ],
        )
        assert result.exit_code == 1, (result.output, result.exception)
        assert "No valid messages" in result.stderr
        assert "restore" in result.stderr.lower()
        assert logfile.read_bytes() == UNREADABLE

    assert sent == []


def test_rewrite_keeps_skipped_rows_in_a_sidecar(tmp_path: Path):
    """gptme/gptme#5987: a full rewrite (undo/edit/fork) erased unreadable rows."""
    bad = [
        b'{"role": "assistant", "content": "reply B", "metadata": ["oops"]}',
        b'{"role": "user", "content": "text C", "timestamp": null}',
        b'{"role": "user", "content": "trailing comma",}',
        b'{"role": "user", "content": "bad \xff byte", "files": null}',
    ]
    conv = _write(tmp_path, GOOD, *(row + b"\n" for row in bad))
    conv.chmod(0o600)
    log = Log.read_jsonl(conv)
    assert [m.content for m in log.messages] == ["hello"]

    log.write_jsonl(conv)  # full rewrite, as undo/edit/fork do
    # Put the same damaged rows back: without them a second rewrite returns
    # before reading the sidecar and never exercises cross-rewrite dedup.
    with conv.open("ab") as file:
        file.writelines(row + b"\n" for row in bad)
    log.write_jsonl(conv)  # a second rewrite must not duplicate rows

    assert [m.content for m in Log.read_jsonl(conv).messages] == ["hello"]
    sidecar = tmp_path / "conversation.jsonl.skipped"
    assert sidecar.read_bytes().splitlines() == bad
    assert sidecar.stat().st_mode & 0o777 == conv.stat().st_mode & 0o777
    assert list(tmp_path.glob("*.jsonl")) == [conv]


@pytest.mark.skipif(os.name == "nt", reason="POSIX shared file permissions")
@pytest.mark.parametrize("mode", [0o600, 0o640, 0o660])
def test_skipped_rows_sidecar_preserves_transcript_permissions(
    tmp_path: Path, mode: int
):
    conv = _write(tmp_path, GOOD, b"broken row\n")
    conv.chmod(mode)
    log = Log.read_jsonl(conv)

    # Like the replacement transcript, a new sidecar must preserve explicit
    # sharing even when the writer's umask would remove group access.
    old_umask = os.umask(0o077)
    try:
        log.write_jsonl(conv)
    finally:
        os.umask(old_umask)

    sidecar = conv.with_name(conv.name + ".skipped")
    assert sidecar.read_bytes() == b"broken row\n"
    assert sidecar.stat().st_mode & 0o777 == mode
    assert conv.stat().st_mode & 0o777 == mode


@pytest.mark.parametrize("tail", [b"broken", b"broken row"])
def test_skipped_rows_retry_after_partial_sidecar_write(tmp_path: Path, tail: bytes):
    """An interrupted append must not glue the next recovery row to its tail."""
    conv = _write(tmp_path, GOOD, b"broken row\nanother broken row\n")
    sidecar = conv.with_name(conv.name + ".skipped")
    sidecar.write_bytes(b"previous row\n" + tail)
    log = Log.read_jsonl(conv)

    log.write_jsonl(conv)

    expected = b"previous row\n" + tail + b"\n"
    if tail != b"broken row":
        expected += b"broken row\n"
    expected += b"another broken row\n"
    assert sidecar.read_bytes() == expected
    assert [m.content for m in Log.read_jsonl(conv).messages] == ["hello"]
    with conv.open("ab") as file:
        file.write(b"broken row\nanother broken row\n")
    log.write_jsonl(conv)
    assert sidecar.read_bytes() == expected


def test_skipped_rows_directory_sync_failure_keeps_transcript(
    tmp_path: Path, monkeypatch
):
    """The recovery namespace must be durable before dropping the original rows."""
    conv = _write(tmp_path, GOOD, b"broken row\n")
    original = conv.read_bytes()
    log = Log.read_jsonl(conv)

    def fail_sync(path: Path) -> None:
        assert path == tmp_path
        raise OSError("directory sync failed")

    monkeypatch.setattr("gptme.logmanager.manager.sync_directory", fail_sync)
    for _ in range(2):  # Retry also needs the barrier when all rows are known.
        with pytest.raises(OSError, match="directory sync failed"):
            log.write_jsonl(conv)
        assert conv.read_bytes() == original
        assert conv.with_name(conv.name + ".skipped").read_bytes() == b"broken row\n"


@pytest.mark.skipif(os.name == "nt", reason="POSIX link fixtures")
@pytest.mark.parametrize("kind", ["symlink", "hardlink", "directory"])
def test_skipped_rows_refuses_unsafe_recovery_file(tmp_path: Path, kind: str):
    """An unsafe recovery name must abort before changing either file."""
    conv = _write(tmp_path, GOOD, b"broken row\n")
    original = conv.read_bytes()
    sidecar = conv.with_name(conv.name + ".skipped")
    other = tmp_path / "other"
    other.write_bytes(b"unchanged\n")
    if kind == "symlink":
        sidecar.symlink_to(other)
    elif kind == "hardlink":
        os.link(other, sidecar)
    else:
        sidecar.mkdir()
    with pytest.raises(ValueError, match="Unsafe recovery file"):
        Log.read_jsonl(conv).write_jsonl(conv)
    assert conv.read_bytes() == original
    assert other.read_bytes() == b"unchanged\n"


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_skipped_rows_refuses_more_public_existing_sidecar(tmp_path: Path):
    conv = _write(tmp_path, GOOD, b"private broken row\n")
    conv.chmod(0o600)
    original = conv.read_bytes()
    sidecar = conv.with_name(conv.name + ".skipped")
    sidecar.write_bytes(b"old row\n")
    sidecar.chmod(0o644)
    with pytest.raises(ValueError, match="permissions"):
        Log.read_jsonl(conv).write_jsonl(conv)
    assert conv.read_bytes() == original
    assert sidecar.read_bytes() == b"old row\n"


@pytest.mark.parametrize("navigation", ["branch", "switch_view", "switch_to_master"])
def test_unlocked_load_can_navigate_away_from_unreadable_branch(
    tmp_path: Path, navigation: str
) -> None:
    _write(tmp_path, GOOD)
    feature = tmp_path / "branches" / "feature.jsonl"
    feature.parent.mkdir()
    feature.write_bytes(UNREADABLE)
    view = tmp_path / "views" / "compacted.jsonl"
    view.parent.mkdir()
    view.write_bytes(GOOD)

    manager = LogManager.load(tmp_path, branch="feature", lock=False)
    if navigation == "branch":
        manager.branch("main")
        assert manager.current_branch == "main"
        assert [msg.content for msg in manager.log] == ["hello"]
    elif navigation == "switch_view":
        manager.switch_view("compacted")
        assert manager.current_view == "compacted"
    else:
        manager.switch_to_master()
        assert manager.current_view is None

    assert feature.read_bytes() == UNREADABLE
    if navigation != "branch":
        # Still on the unreadable branch: writes to it stay refused.
        with pytest.raises(ValueError, match="No valid messages"):
            manager.write()
        assert feature.read_bytes() == UNREADABLE


@pytest.mark.parametrize(
    "operation",
    ["insert_after", "map_logs", "map_logs_deferred", "revise", "edit", "undo"],
)
def test_rejected_mutation_does_not_leak_after_leaving_unreadable_branch(
    tmp_path: Path, operation: str
) -> None:
    _write(tmp_path, GOOD)
    feature = tmp_path / "branches" / "feature.jsonl"
    feature.parent.mkdir()
    feature.write_bytes(UNREADABLE)
    view = tmp_path / "views" / "compacted.jsonl"
    view.parent.mkdir()
    view.write_bytes(GOOD)
    archive = tmp_path / "branch-archives" / "feature.jsonl"
    archive.parent.mkdir()
    archive.write_bytes(GOOD)

    manager = LogManager.load(tmp_path, branch="feature", lock=False)
    manager.switch_view("compacted")
    branches = dict(manager._branches)
    views = dict(manager._views)
    archives = dict(manager._branch_lossless_logs)
    rejected = Message("user", "rejected mutation", quiet=True)

    with pytest.raises(ValueError, match="No valid messages"):
        if operation == "insert_after":
            manager.insert_after(lambda msg: True, rejected)
        elif operation.startswith("map_logs"):
            manager.map_logs(
                lambda messages: [*messages, rejected], write=operation == "map_logs"
            )
        elif operation == "revise":
            manager.revise(lambda msg: True, rejected.content)
        elif operation == "edit":
            manager.edit([rejected])
        else:
            manager.undo(quiet=True)

    manager.branch("main")
    manager.append(Message("user", "accepted append", quiet=True))

    assert feature.read_bytes() == UNREADABLE
    assert view.read_bytes() == GOOD
    assert archive.read_bytes() == GOOD
    assert set(manager._branches) == set(branches)
    assert all(manager._views[name] is log for name, log in views.items())
    assert all(
        manager._branch_lossless_logs[name] is log for name, log in archives.items()
    )
    assert list(feature.parent.glob("*.jsonl")) == [feature]
    assert list(archive.parent.glob("*.jsonl")) == [archive]
    assert [msg.content for msg in Log.read_jsonl(tmp_path / "conversation.jsonl")] == [
        "hello",
        "accepted append",
    ]


def test_resume_ignores_current_view_without_readable_rows(tmp_path: Path) -> None:
    _write(tmp_path, GOOD)
    view = tmp_path / "views" / "compacted-001.jsonl"
    view.parent.mkdir()
    view.write_bytes(UNREADABLE)
    (tmp_path / "views" / ".current").write_text("compacted-001")

    manager = LogManager.load(tmp_path, lock=False)

    assert manager.current_view is None
    assert [msg.content for msg in manager.log] == ["hello"]
    manager.append(Message("user", "next", quiet=True))
    assert [msg.content for msg in Log.read_jsonl(tmp_path / "conversation.jsonl")] == [
        "hello",
        "next",
    ]
    assert view.read_bytes() == UNREADABLE


@pytest.mark.parametrize("navigation", ["switch_view", "switch_to_master"])
def test_unreadable_main_navigation_preserves_saved_view(
    tmp_path: Path, navigation: str
) -> None:
    main = _write(tmp_path, GOOD)
    manager = LogManager.load(tmp_path, lock=False)
    manager.create_view("compacted-001", [Message("system", "saved summary")])
    manager.create_view("compacted-002", [Message("system", "other summary")])
    manager.switch_view("compacted-001")
    marker = tmp_path / "views" / ".current"
    original_marker = marker.read_bytes()
    main.write_bytes(UNREADABLE)

    inspector = LogManager.load(tmp_path, lock=False)
    assert inspector.current_view == "compacted-001"
    if navigation == "switch_view":
        inspector.switch_view("compacted-002")
        assert inspector.current_view == "compacted-002"
    else:
        inspector.switch_to_master()
        assert inspector.current_view is None

    assert marker.read_bytes() == original_marker
    assert main.read_bytes() == UNREADABLE
    main.write_bytes(GOOD)  # Simulate the user restoring the transcript.
    resumed = LogManager.load(tmp_path, lock=False)
    assert resumed.current_view == "compacted-001"
    assert [msg.content for msg in resumed.log] == ["saved summary"]


@pytest.mark.parametrize("branch", ["main", "feature"])
@pytest.mark.parametrize("with_view", [False, True])
def test_cannot_create_branch_from_unreadable_history(
    tmp_path: Path, branch: str, with_view: bool
) -> None:
    main = _write(tmp_path, GOOD if branch == "feature" else UNREADABLE)
    feature = tmp_path / "branches" / "feature.jsonl"
    feature.parent.mkdir()
    feature.write_bytes(UNREADABLE if branch == "feature" else GOOD)
    view = tmp_path / "views" / "compacted.jsonl"
    view.parent.mkdir()
    view.write_bytes(GOOD)
    manager = LogManager.load(tmp_path, branch=branch, lock=False)
    if with_view:
        manager.switch_view("compacted")
    original_view = manager.current_view

    with pytest.raises(ValueError, match="No valid messages"):
        manager.branch("new-branch")

    assert manager.current_branch == branch
    assert manager.current_view == original_view
    assert "new-branch" not in manager._branches
    assert "new-branch" not in manager._branch_lossless_logs
    assert not (tmp_path / "branches" / "new-branch.jsonl").exists()
    assert not (tmp_path / "branch-archives" / "new-branch.jsonl").exists()
    assert view.read_bytes() == GOOD
    assert (main if branch == "main" else feature).read_bytes() == UNREADABLE

    # Leaving for an existing healthy branch still works and does not inherit
    # the damaged source (or the inspected view).
    manager.branch("feature" if branch == "main" else "main")
    manager.append(Message("user", "healthy append", quiet=True))
    assert [msg.content for msg in manager.full_log] == ["hello", "healthy append"]
    assert (main if branch == "main" else feature).read_bytes() == UNREADABLE
