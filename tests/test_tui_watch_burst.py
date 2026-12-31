"""One row for the events one watch delivers together (gptme/gptme#7870)."""

import threading
import time
from collections.abc import Callable, Generator, Iterable
from pathlib import Path

import pytest

pytest.importorskip("textual")

from textual.pilot import Pilot
from textual.widgets import Collapsible, Static

from gptme.config import ChatConfig, get_config
from gptme.logmanager import LogManager
from gptme.message import Message
from gptme.tools import watch
from gptme.tui.app import (
    ChatInput,
    GptmeApp,
    SystemMessage,
    WatchBurst,
    message_widget,
    renderables_for_message,
)

URL = "https://github.com/gptme/gptme/pull/7858#discussion_r"
REVIEW = [f"IC_{n} review comment on gptme/gptme#7858 {URL}{n}" for n in range(5)]


@pytest.fixture(autouse=True)
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    monkeypatch.setenv("GPTME_USER_CONFIG", str(tmp_path / "no-config.toml"))
    monkeypatch.setattr("gptme.tui.app.maybe_start_auto_naming", lambda *a, **kw: None)
    monkeypatch.setattr(
        "gptme.server.session_models.SessionManager.request_watch_wake",
        lambda *a, **kw: False,
    )
    monkeypatch.setattr(get_config(), "chat", ChatConfig(watch_autowake=True))

    def reset() -> None:
        for w in list(watch._watches.values()):
            w.cancelled = True
            w.cancel_event.set()
        watch._watches.clear()
        watch._pending_deliveries.clear()

    reset()
    yield
    reset()


@pytest.fixture
def manager(tmp_path: Path) -> LogManager:
    return LogManager([], logdir=tmp_path / "parent", lock=False)


def stream(manager: LogManager, watch_id: str) -> watch.Watch:
    monitor = watch.Watch(
        watch_id,
        "stream",
        "PR stream",
        time.time(),
        logdir=manager.logdir,
        branch=manager.current_branch,
    )
    watch._register(monitor)
    return monitor


def emit(monitor: watch.Watch, *lines: str) -> None:
    for line in lines:
        watch._fire(monitor, line, once=False)


Turns = list[list[str]]


@pytest.fixture
def turns(manager: LogManager, monkeypatch: pytest.MonkeyPatch) -> Turns:
    seen: Turns = []

    def model(log: Iterable[Message], **kwargs: object) -> Iterable[Message]:
        seen.append([m.content for m in log])
        return [Message("assistant", "noted")]

    monkeypatch.setattr("gptme.tui.app.step", model)
    return seen


async def settle(app: GptmeApp, pilot: Pilot[None]) -> None:
    for _ in range(4):
        await pilot.pause()
        await app.workers.wait_for_complete()
    await app.wait_rendered()


def rows(app: GptmeApp) -> list[str]:
    """Each system row as shown: a burst's or message's title, or its line."""
    shown = []
    for row in app.query(".message.system"):
        titles = list(row.query(Collapsible))
        shown.append(
            str(titles[0].title)
            if titles
            else str(row.query_one(".system-line", Static).render())
        )
    return shown


def body(burst: WatchBurst) -> str:
    return str(burst.query_one("Contents > Static", Static).render())


@pytest.mark.asyncio
async def test_idle_burst_is_one_row_that_expands_to_every_event(
    manager: LogManager, turns: Turns, tmp_path: Path
) -> None:
    app = GptmeApp(manager, workspace=tmp_path)
    async with app.run_test(size=(120, 40)) as pilot:
        await settle(app, pilot)
        field = app.query_one("#input", ChatInput)
        field.text = "unsent draft"
        field.move_cursor((0, 3))
        selection = field.selection

        emit(stream(manager, "w9"), *REVIEW)
        await settle(app, pilot)

        (title,) = rows(app)
        assert title.startswith("Watch w9 · 5 events · IC_0 review comment")
        assert len(title) <= 80
        burst = app.query_one(WatchBurst)
        row = burst.query_one(Collapsible)
        assert row.collapsed
        assert body(burst).splitlines() == [f"• {line}" for line in REVIEW]
        await pilot.click("WatchBurst CollapsibleTitle")
        await pilot.pause()
        assert not row.collapsed
        assert burst.query_one("Contents > Static").size.height >= 5

        # one wake, every event its own message for the model and the log
        contents = [f"Watch w9 fired: {line}" for line in REVIEW]
        assert turns == [contents]
        assert [m.content for m in manager.log if m.role == "system"] == contents
        assert field.text == "unsent draft" and field.selection == selection
        assert app.focused is field

        # a rebuilt chat, and one resumed from disk, group the same way
        app._rebuild_chat()
        await settle(app, pilot)
        assert rows(app) == [title]
        assert len(turns) == 1
    manager.write()
    resumed = GptmeApp(LogManager.load(manager.logdir, lock=False), workspace=tmp_path)
    async with resumed.run_test(size=(120, 40)) as pilot:
        await settle(resumed, pilot)
        assert rows(resumed) == [title]


@pytest.mark.asyncio
async def test_only_adjacent_events_of_one_batch_share_a_row(
    manager: LogManager,
    turns: Turns,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = GptmeApp(manager, workspace=tmp_path)
    async with app.run_test(size=(120, 40)) as pilot:
        await settle(app, pilot)
        a, b = stream(manager, "wa"), stream(manager, "wb")
        emit(a, "a1", "a2")
        emit(b, "b1")
        emit(a, "a3", "a4", "a5")
        await settle(app, pilot)
        first = [
            "Watch wa · 2 events · a1",
            "Watch wb fired: b1",
            "Watch wa · 3 events · a3",
        ]
        assert rows(app) == first
        assert len(turns) == 1

        # a later delivery starts a row of its own
        emit(a, "a6", "a7")
        await settle(app, pilot)
        assert rows(app) == [*first, "Watch wa · 2 events · a6"]
        assert len(turns) == 2

        # also with nothing shown between the two deliveries
        monkeypatch.setattr(get_config(), "chat", ChatConfig(watch_autowake=False))
        for lines in (("a8", "a9"), ("a10", "a11")):
            emit(a, *lines)
            await settle(app, pilot)
        assert rows(app)[-2:] == [
            "Watch wa · 2 events · a8",
            "Watch wa · 2 events · a10",
        ]
        assert len(turns) == 2

        # text that only looks like a watch event is an ordinary message
        for text in ("Watch wa fired: quoted", "Watch wa fired: quoted again"):
            app._show_message(Message("system", text))
        await settle(app, pilot)
        assert rows(app)[-2:] == [
            "Watch wa fired: quoted",
            "Watch wa fired: quoted again",
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("end", "shown"),
    [
        (lambda w: watch._expire(w, "expired without event"), "Watch w1 expired: "),
        (lambda w: watch._fire(w, "stream ended (rc=1)"), "Watch w1 fired: stream "),
        (lambda w: watch._fire(w, "watch errored: x"), "Watch w1 fired: watch err"),
    ],
    ids=["expired", "ended", "errored"],
)
async def test_the_end_of_a_watch_stays_visible(
    manager: LogManager,
    turns: Turns,
    tmp_path: Path,
    end: Callable[[watch.Watch], None],
    shown: str,
) -> None:
    app = GptmeApp(manager, workspace=tmp_path)
    async with app.run_test(size=(120, 40)) as pilot:
        await settle(app, pilot)
        monitor = stream(manager, "w1")
        emit(monitor, "one", "two")
        end(monitor)
        await settle(app, pilot)
        burst, outcome = rows(app)
        assert burst == "Watch w1 · 2 events · one"
        assert outcome.startswith(shown)
        assert len(app.query(SystemMessage)) == 1
        assert len(turns) == 1


@pytest.mark.asyncio
async def test_burst_of_a_real_stream_during_a_turn(
    manager: LogManager, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Lines of a real command, drained by the step hook of a running turn."""
    release, started = threading.Event(), threading.Event()
    calls = []

    def step(log: Iterable[Message], **kwargs: object) -> Generator[Message]:
        calls.append(1)
        started.set()
        assert release.wait(20)
        yield from watch._watch_drain_hook(
            manager, notification_branch=manager.current_branch
        )
        yield Message("assistant", "noted")

    monkeypatch.setattr("gptme.tui.app.step", step)
    source = tmp_path / "lines.txt"
    source.write_text("".join(f"{line}\n" for line in REVIEW))
    app = GptmeApp(manager, workspace=tmp_path)
    async with app.run_test(size=(120, 40)) as pilot:
        try:
            await pilot.pause()
            app._start_generation()
            while not started.is_set():
                await pilot.pause(0.01)
            monitor = stream(manager, "w9")
            proc = watch.subprocess.Popen(
                ["cat", str(source)], stdout=watch.subprocess.PIPE, text=True
            )
            thread = threading.Thread(target=watch._poll_stream, args=(monitor, proc))
            thread.start()
            while thread.is_alive():
                await pilot.pause(0.01)
            assert rows(app) == []
        finally:
            release.set()
        await settle(app, pilot)
        title, ended = rows(app)
        assert title.startswith("Watch w9 · 5 events · IC_0")
        assert ended == "Watch w9 fired: stream ended (rc=0)"
        burst = app.query_one(WatchBurst)
        assert body(burst).splitlines() == [f"• {line}" for line in REVIEW]
        assert calls == [1]


def test_inline_mode_and_child_view_show_every_event(manager: LogManager) -> None:
    """Printed scrollback can't be expanded later, so nothing is folded away."""
    emit(stream(manager, "w9"), "one", "two", "three")
    messages = watch.take_queued_watch_messages(manager.logdir)
    printed = [str(renderables_for_message(msg)[0]) for msg in messages]
    assert printed == [f"Watch w9 fired: {n}" for n in ("one", "two", "three")]
    # the child view tracks one widget per message
    assert all(isinstance(message_widget(msg), SystemMessage) for msg in messages)


def test_events_put_back_by_a_failed_server_wake_still_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.server.session_models import SessionManager

    monkeypatch.setattr("gptme.dirs.get_logs_dir", lambda: tmp_path)
    manager = LogManager([], logdir=tmp_path / "conv", lock=False)
    monitor = stream(manager, "w9")
    monitor.logdir = logdir = (tmp_path / "conv").resolve()
    emit(monitor, "one", "two")
    # request_watch_wake refuses (see isolated), so both events go back
    SessionManager.retry_deferred_watch_wakes("conv")
    emit(monitor, "three")
    messages = watch.take_queued_watch_messages(logdir)
    assert [m.content[-5:].split()[-1] for m in messages] == ["one", "two", "three"]
    bursts = [(m.metadata or {})["watch_event"].get("burst") for m in messages]
    assert bursts[0] and len(set(bursts)) == 1
