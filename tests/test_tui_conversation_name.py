"""TUI conversation names: auto-naming, statusline payload, terminal title (#4878)."""

import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("textual")

from gptme.config import ChatConfig
from gptme.logmanager import LogManager
from gptme.message import Message
from gptme.tui.app import GptmeApp, _CommandResult
from gptme.tui.statusline import LogStats, build_payload
from gptme.util.terminal import POP_TITLE, PUSH_TITLE, app_title, title_sequence

# the package re-exports the chat() function under the module's name
chat_module = sys.modules["gptme.chat"]


def _payload(name: str | None) -> dict:
    return build_payload(
        session="2026-11-12-flying-sleepy-mermaid",
        name=name,
        logdir=Path("/tmp/s"),
        workspace=Path("/tmp"),
        model=None,
        context_size=None,
        tokens=None,
        cost=0.0,
        duration_ms=0,
        state="idle",
        queued=0,
        stats=LogStats(),
    )


def test_statusline_session_name_is_conversation_name():
    payload = _payload("fix-tui-titles")
    assert payload["session_name"] == "fix-tui-titles"
    assert payload["session_id"] == "2026-11-12-flying-sleepy-mermaid"


def test_statusline_session_name_falls_back_to_id():
    payload = _payload(None)
    assert payload["session_name"] == "2026-11-12-flying-sleepy-mermaid"
    assert payload["session_id"] == "2026-11-12-flying-sleepy-mermaid"


def test_title_has_stable_prefix_and_strips_control_chars():
    assert app_title("fix-tui-titles") == "gptme: fix-tui-titles"
    assert app_title(None) == "gptme"
    # a model-generated name must not end the OSC early and inject sequences
    assert title_sequence("evil\x07\x1b]0;pwned\x9b2J") == "\x1b]0;evil]0;pwned2J\x07"


def _named_logdir(tmp_path: Path, name: str | None) -> Path:
    logdir = tmp_path / "2026-11-12-flying-sleepy-mermaid"
    logdir.mkdir(parents=True)
    if name:
        config = ChatConfig.from_logdir(logdir)
        config.name = name
        config.save()
    return logdir


def _save_name(logdir: Path, name: str) -> None:
    config = ChatConfig.from_logdir(logdir)
    config.name = name
    config.save()


def _spy_driver(monkeypatch) -> list[str]:
    from textual.drivers.headless_driver import HeadlessDriver

    writes: list[str] = []

    def write(self, data: str) -> None:
        if "\x1b]0;" in data or PUSH_TITLE in data or POP_TITLE in data:
            writes.append(data)

    monkeypatch.setattr(HeadlessDriver, "write", write)
    return writes


@pytest.mark.asyncio
async def test_resumed_named_conversation_shows_name_and_restores_title(
    tmp_path, monkeypatch
):
    """A named conversation shows its name at once: in the statusline payload
    and the terminal title, pushed on start and popped on exit."""
    logdir = _named_logdir(tmp_path, "fix-tui-titles")
    app = GptmeApp(LogManager([], logdir=logdir, lock=False), workspace=tmp_path)
    app._statusline_cmd = "true"
    payloads: list[dict] = []
    monkeypatch.setattr(app, "_request_statusline", payloads.append)
    writes = _spy_driver(monkeypatch)

    async with app.run_test() as pilot:
        await pilot.pause()
        assert writes[0] == PUSH_TITLE + title_sequence("gptme: fix-tui-titles")
        assert payloads[-1]["session_name"] == "fix-tui-titles"
        assert payloads[-1]["session_id"] == logdir.name

        # /rename (or any command changing config.toml) updates both
        _save_name(logdir, "renamed")
        app._finish_command("rename", [], _CommandResult(handled=True))
        assert writes[-1] == title_sequence("gptme: renamed")
        assert payloads[-1]["session_name"] == "renamed"
    assert writes[-1] == POP_TITLE


@pytest.mark.asyncio
async def test_unnamed_conversation_titles_with_id_until_named(tmp_path, monkeypatch):
    logdir = _named_logdir(tmp_path, None)
    app = GptmeApp(LogManager([], logdir=logdir, lock=False), workspace=tmp_path)
    app._statusline_cmd = None
    writes = _spy_driver(monkeypatch)

    async with app.run_test() as pilot:
        await pilot.pause()
        assert writes == [PUSH_TITLE + title_sequence(f"gptme: {logdir.name}")]
        _save_name(logdir, "fix-tui-titles")
        app._apply_auto_name(logdir)
        assert writes[-1] == title_sequence("gptme: fix-tui-titles")
        n = len(writes)
        app._refresh_conversation_name()  # unchanged: no rewrite
        assert len(writes) == n
    # a name landing after exit (naming thread) is not written
    _save_name(logdir, "late")
    app._apply_auto_name(logdir)
    assert writes[-1] == POP_TITLE


@pytest.mark.asyncio
async def test_auto_name_shows_saved_name_not_a_stale_one(tmp_path, monkeypatch):
    """A /rename that lands while the naming callback is in flight wins: the
    UI shows config.toml, not the name the worker generated."""
    logdir = _named_logdir(tmp_path, None)
    app = GptmeApp(LogManager([], logdir=logdir, lock=False), workspace=tmp_path)
    app._statusline_cmd = None
    writes = _spy_driver(monkeypatch)

    async with app.run_test() as pilot:
        await pilot.pause()
        _save_name(logdir, "renamed")  # generated name was saved, then renamed
        app._apply_auto_name(logdir)
        assert writes[-1] == title_sequence("gptme: renamed")


@pytest.mark.asyncio
async def test_fork_retitles_and_ignores_parent_auto_name(tmp_path, monkeypatch):
    """/fork switches logdir in place: the title follows the fork even when
    both are unnamed, and a late auto-name for the parent doesn't reach it."""
    logdir = _named_logdir(tmp_path, None)
    manager = LogManager([], logdir=logdir, lock=False)
    app = GptmeApp(manager, workspace=tmp_path)
    app._statusline_cmd = None
    writes = _spy_driver(monkeypatch)

    async with app.run_test() as pilot:
        await pilot.pause()
        fork = tmp_path / "forked"
        fork.mkdir()
        manager.logdir = fork  # what LogManager.fork does
        app._finish_command("fork", [], _CommandResult(handled=True))
        assert writes[-1] == title_sequence("gptme: forked")

        _save_name(logdir, "parent-name")
        n = len(writes)
        app._apply_auto_name(logdir)  # the parent's naming thread finishes
        assert len(writes) == n
        assert app._conversation_name is None


def test_tui_turn_triggers_shared_auto_naming(tmp_path, monkeypatch):
    """The TUI step loop auto-names via the CLI's shared trigger and hands the
    name to the UI thread."""
    logdir = _named_logdir(tmp_path, None)
    manager = LogManager([Message("user", "fix the titles")], logdir=logdir, lock=False)
    app = GptmeApp(manager, workspace=tmp_path)

    named: list[tuple] = []
    done = threading.Event()

    def try_auto_name(config, messages, model):
        assert model == "test/model"
        assert [m.role for m in messages] == ["user", "assistant"]
        config.name = "fix-tui-titles"
        config.save()
        done.set()
        return config.name

    def call_from_thread(callback, *args, **kwargs):
        # not mounted: record what reaches the UI thread instead of running it
        if callback == app._apply_auto_name:
            named.append(args)

    monkeypatch.setattr(chat_module, "try_auto_name", try_auto_name)
    monkeypatch.setattr(
        chat_module,
        "get_default_model",
        lambda: SimpleNamespace(full="test/model"),
    )
    chat_module._naming_threads.clear()
    monkeypatch.setattr(app, "call_from_thread", call_from_thread)
    monkeypatch.setattr(app, "_restore_terminal", lambda: None)
    monkeypatch.setattr("gptme.tui.app.trigger_hook", lambda *a, **kw: [])
    monkeypatch.delenv("GPTME_MAX_STEPS", raising=False)
    monkeypatch.setattr(
        "gptme.tui.app.step", lambda *a, **kw: iter([Message("assistant", "Done.")])
    )

    app._generation_body()

    assert done.wait(5)
    thread = chat_module._naming_threads.get(logdir)
    if thread is not None:
        thread.join(5)
    assert ChatConfig.from_logdir(logdir).name == "fix-tui-titles"
    assert named == [(logdir,)]


def test_auto_naming_skipped_outside_window_or_when_named(tmp_path, monkeypatch):
    """No thread once named or after MAX_ASSISTANT_MSGS_FOR_NAMING replies."""
    from gptme.util.auto_naming import MAX_ASSISTANT_MSGS_FOR_NAMING

    started: list[Path] = []
    monkeypatch.setattr(
        chat_module,
        "_start_auto_naming_thread",
        lambda logdir, *a, **kw: started.append(logdir),
    )
    monkeypatch.setattr(
        chat_module, "get_default_model", lambda: SimpleNamespace(full="test/model")
    )
    user = Message("user", "hi")
    reply = Message("assistant", "hello")

    unnamed = _named_logdir(tmp_path / "a", None)
    chat_module.maybe_start_auto_naming(unnamed, [user])  # no reply yet
    late = [user] + [reply] * (MAX_ASSISTANT_MSGS_FOR_NAMING + 1)
    chat_module.maybe_start_auto_naming(unnamed, late)
    named = _named_logdir(tmp_path / "b", "already")
    chat_module.maybe_start_auto_naming(named, [user, reply])
    assert started == []

    chat_module.maybe_start_auto_naming(unnamed, [user, reply])
    assert started == [unnamed]


@pytest.mark.asyncio
async def test_rename_by_another_process_reaches_the_running_tui(tmp_path, monkeypatch):
    """`gptme chats rename ID NAME` shows up without a restart or a new ID, and
    not in another conversation with the same title (#7858)."""
    from gptme.logmanager import rename_conversation

    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path))
    logdir = _named_logdir(tmp_path, "same title")
    twin = tmp_path / "twin"
    twin.mkdir()
    _save_name(twin, "same title")
    for path in (logdir, twin):
        (path / "conversation.jsonl").write_text("")
    app = GptmeApp(LogManager([], logdir=logdir, lock=False), workspace=tmp_path)
    app._statusline_cmd = "true"
    payloads: list[dict] = []
    monkeypatch.setattr(app, "_request_statusline", payloads.append)
    writes = _spy_driver(monkeypatch)

    async with app.run_test() as pilot:
        await pilot.pause()
        focused = app.focused
        n = len(writes)
        assert rename_conversation(twin.name, "other")
        app._poll_conversation_name()
        assert len(writes) == n

        assert rename_conversation(logdir.name, "from the sidebar")
        for _ in range(100):  # the app's own timer picks it up
            if len(writes) > n:
                break
            await pilot.pause(0.1)
        assert writes[n:] == [title_sequence("gptme: from the sidebar")]
        assert payloads[-1]["session_name"] == "from the sidebar"
        assert payloads[-1]["session_id"] == logdir.name
        assert app.focused is focused


@pytest.mark.asyncio
async def test_fork_reports_the_new_conversation_id(tmp_path, monkeypatch):
    from textual.drivers.headless_driver import HeadlessDriver

    logdir = _named_logdir(tmp_path, "same title")
    manager = LogManager([], logdir=logdir, lock=False)
    app = GptmeApp(manager, workspace=tmp_path)
    app._statusline_cmd = None
    monkeypatch.delenv("GPTME_PROGRAM_STATUS", raising=False)
    reports: list[str] = []
    monkeypatch.setattr(
        HeadlessDriver,
        "write",
        lambda self, data: reports.append(data) if "7501;" in data else None,
    )
    async with app.run_test() as pilot:
        await pilot.pause()
        assert f":conversation={logdir.name}\x1b" in reports[-1]
        fork = tmp_path / "forked"
        fork.mkdir()
        _save_name(fork, "same title")  # a fork keeps the title
        manager.logdir = fork
        app._finish_command("fork", [], _CommandResult(handled=True))
        assert ":conversation=forked\x1b" in reports[-1]


@pytest.mark.asyncio
async def test_name_is_shown_after_an_unreadable_config_is_readable_again(
    tmp_path, monkeypatch
):
    """chmod changes neither mtime, size nor inode: the poll must not cache the
    stat of a config it could not read."""
    logdir = _named_logdir(tmp_path, "old name")
    app = GptmeApp(LogManager([], logdir=logdir, lock=False), workspace=tmp_path)
    app._statusline_cmd = None
    _spy_driver(monkeypatch)
    config = logdir / "config.toml"

    async with app.run_test() as pilot:
        await pilot.pause()
        _save_name(logdir, "new name")
        config.chmod(0o000)
        try:
            if config.open("rb"):  # root ignores the mode: nothing to test
                pytest.skip("config.toml is readable despite chmod 000")
        except PermissionError:
            pass
        try:
            app._poll_conversation_name()  # unreadable: shows what it showed
            assert app._conversation_name == "old name"
            time.sleep(0.05)  # file times have the kernel's tick as resolution
        finally:
            config.chmod(0o644)
        app._poll_conversation_name()
        assert app._conversation_name == "new name"


@pytest.mark.asyncio
async def test_fork_reports_the_new_id_even_if_following_the_workspace_fails(
    tmp_path, monkeypatch
):
    from gptme.commands import session
    from gptme.util import program_status

    logdir = _named_logdir(tmp_path, "same title")
    manager = LogManager([], logdir=logdir, lock=False)
    seen: list[str] = []
    monkeypatch.setattr(program_status, "set_conversation", seen.append)

    def broken(source: Path, dest: Path) -> None:
        raise BrokenPipeError

    monkeypatch.setattr(session, "_follow_fork", broken)
    ctx = SimpleNamespace(args=["forked"], manager=manager)
    with pytest.raises(BrokenPipeError):
        session.cmd_fork(ctx)  # type: ignore[arg-type]
    assert seen == ["forked"]


@pytest.mark.asyncio
async def test_a_failed_read_is_tried_again_without_the_file_changing(
    tmp_path, monkeypatch
):
    """A transient failure (a sharing violation on Windows) leaves the file's
    stat as it was: the poll must not take that as 'already read'."""
    logdir = _named_logdir(tmp_path, "old name")
    app = GptmeApp(LogManager([], logdir=logdir, lock=False), workspace=tmp_path)
    app._statusline_cmd = None
    _spy_driver(monkeypatch)
    real = ChatConfig.from_logdir
    fail = [True]

    def flaky(path, **kwargs):
        if fail[0]:
            raise PermissionError("sharing violation")
        return real(path, **kwargs)

    async with app.run_test() as pilot:
        await pilot.pause()
        _save_name(logdir, "new name")
        monkeypatch.setattr(ChatConfig, "from_logdir", staticmethod(flaky))
        app._poll_conversation_name()
        assert app._conversation_name == "old name"
        fail[0] = False
        app._poll_conversation_name()  # the retry is rate limited ...
        assert app._conversation_name == "old name"
        app._name_failed = (app._name_failed[0], 0.0)  # ... for a few seconds
        app._poll_conversation_name()
        assert app._conversation_name == "new name"
