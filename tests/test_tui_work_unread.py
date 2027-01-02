"""Work visibility and user acknowledgement, independent of model delivery."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("textual")

from textual.widgets import Static
from tui_overview import overview_loaded

from gptme.logmanager import LogManager
from gptme.message import Message
from gptme.tools.subagent.api import SubagentSnapshot
from gptme.tools.watch import Watch
from gptme.tui.app import GptmeApp, WorkOverviewScreen
from gptme.tui.child_view import ChildView
from gptme.tui.work import load_viewed, save_viewed, work_key


def _manager(tmp_path: Path) -> LogManager:
    return LogManager([], logdir=tmp_path / "parent", lock=False)


def _child(tmp_path: Path) -> SubagentSnapshot:
    logdir = tmp_path / "child"
    logdir.mkdir()
    (logdir / "conversation.jsonl").write_text(
        json.dumps(Message("assistant", "Finished the investigation").to_dict()) + "\n"
    )
    return SubagentSnapshot(
        run_id=str(logdir),
        agent_id="researcher",
        status="running",
        started_at=100.0,
        elapsed_s=12,
        execution_mode="thread",
        prompt_preview="Investigate the bug",
        logdir=logdir,
    )


@pytest.mark.slow
@pytest.mark.asyncio
@pytest.mark.parametrize("inline", [False, True])
async def test_indicator_and_completion_acknowledgement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, inline: bool
) -> None:
    """Only inspecting a finished child acknowledges it, not polling or model delivery."""
    manager = _manager(tmp_path)
    child = _child(tmp_path)
    children = [child]
    watch = Watch(id="deadline", kind="until", description="Wait for CI", created=100.0)
    monkeypatch.setattr(
        "gptme.tools.subagent.subagent_snapshots", lambda *a, **kw: list(children)
    )
    monkeypatch.setattr("gptme.tools.watch.watch_snapshots", lambda *a, **kw: [watch])
    app = GptmeApp(manager, workspace=tmp_path, inline=inline)
    async with app.run_test() as pilot:
        indicator = app.query_one("#work-indicator", Static)
        assert indicator.display
        assert "1 running" in str(indicator.render())
        assert "1 armed" in str(indicator.render())
        assert "Ctrl+T" in str(indicator.render())
        # A configured statusline must not hide the independent work indicator.
        app._show_statusline("custom status")
        assert "custom status" in str(app.query_one("#status", Static).render())
        app.action_show_work()
        await overview_loaded(pilot)
        parent = app.screen_stack[0]
        overview = app.screen
        assert isinstance(overview, WorkOverviewScreen)
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app._child_view, ChildView)
        assert app.screen is parent
        assert overview not in app.screen_stack
        # Looking at a running child does not acknowledge its future completion.
        children[:] = [replace(child, status="success", elapsed_s=14)]
        watch.expired = True
        watch.fired = True
        await pilot.pause(1.2)
        assert "unread" not in str(indicator.render())
        assert "attention" not in str(indicator.render())
        assert not indicator.display
        await pilot.press("escape")
        await pilot.pause()
        assert app.screen is parent
        assert app._child_view is None
        app.action_show_work()
        await overview_loaded(pilot)
        overview = app.screen
        assert isinstance(overview, WorkOverviewScreen)
        overview._refresh_summary()
        assert "unviewed" in str(
            overview.query_one("#work-overview-content", Static).render()
        )
        # Closing/reopening the overview alone does not acknowledge anything.
        await pilot.press("escape")
        app.action_show_work()
        await overview_loaded(pilot)
        assert "unviewed" in str(
            app.screen.query_one("#work-overview-content", Static).render()
        )
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app._child_view, ChildView)
        assert app.screen is parent
        await pilot.press("escape")
        await pilot.pause()
        assert app.screen is parent
        assert app._child_view is None
        app.action_show_work()
        await overview_loaded(pilot)
        assert isinstance(app.screen, WorkOverviewScreen)
        app.screen._refresh_summary()
        content = str(app.screen.query_one("#work-overview-content", Static).render())
        assert "researcher" in content
        assert "unviewed" not in content
        assert "unread" not in str(indicator.render())
        assert not indicator.display
        # The same transcript path can contain another planner run.
        children[:] = [replace(children[0], started_at=200.0)]
        await pilot.pause(1.2)
        assert not indicator.display
        overview = app.screen
        overview._refresh_summary()
        assert "unviewed" in str(
            overview.query_one("#work-overview-content", Static).render()
        )
        await pilot.press("escape")


@pytest.mark.slow
@pytest.mark.asyncio
async def test_acknowledgement_does_not_cross_parent_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = _manager(tmp_path)
    child = replace(_child(tmp_path), status="failure")
    monkeypatch.setattr(
        "gptme.tools.subagent.subagent_snapshots", lambda *a, **kw: [child]
    )
    app = GptmeApp(manager, workspace=tmp_path)
    async with app.run_test() as pilot:
        parent = app.screen
        await app._update_work_indicator()
        indicator = parent.query_one("#work-indicator", Static)
        assert "1 attention" in str(indicator.render())
        app.push_screen(WorkOverviewScreen(manager.logdir, "main"))
        await overview_loaded(pilot)
        await pilot.press("enter", "escape")
        await pilot.pause()
        assert app.screen is parent
        assert app._child_view is None
        app.push_screen(WorkOverviewScreen(manager.logdir, "main"))
        await overview_loaded(pilot)
        assert isinstance(app.screen, WorkOverviewScreen)
        app.screen._refresh_summary()
        content = str(app.screen.query_one("#work-overview-content", Static).render())
        assert "researcher" in content
        assert "unviewed" not in content
        # The failure has been seen: it must not stay in the footer for good.
        await app._update_work_indicator()
        assert not indicator.display
        await pilot.press("escape")
        app.push_screen(WorkOverviewScreen(manager.logdir, "other"))
        await overview_loaded(pilot)
        assert "unviewed" in str(
            app.screen.query_one("#work-overview-content", Static).render()
        )
        await pilot.press("escape")


@pytest.mark.asyncio
async def test_empty_indicator_is_hidden(tmp_path: Path) -> None:
    app = GptmeApp(_manager(tmp_path), workspace=tmp_path)
    async with app.run_test():
        assert not app.query_one("#work-indicator", Static).display


@pytest.mark.asyncio
async def test_real_snapshots_keep_unread_and_progress_after_model_delivery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Progress/completion queue drains cannot acknowledge the user's work view."""
    import threading
    from types import SimpleNamespace
    from typing import cast

    from gptme.tools.subagent.hooks import (
        notify_completion,
        notify_progress,
        take_queued_completions,
        take_queued_progress,
    )
    from gptme.tools.subagent.types import ReturnType, Subagent

    manager = _manager(tmp_path)
    child = _child(tmp_path)
    live = cast(threading.Thread, SimpleNamespace(is_alive=lambda: True))
    agents = [
        Subagent(
            agent_id=agent_id,
            prompt="Investigate",
            logdir=tmp_path / agent_id,
            thread=live,
            model=None,
            parent_logdir=owner,
            parent_branch=branch,
        )
        for agent_id, owner, branch in (
            ("child", manager.logdir, manager.current_branch),
            ("second", manager.logdir, manager.current_branch),
            ("decoy", tmp_path / "foreign", manager.current_branch),
            ("branch-decoy", manager.logdir, "side"),
        )
    ]
    for module in ("api", "hooks"):
        monkeypatch.setattr(f"gptme.tools.subagent.{module}._subagents", agents)
    results: dict[str, ReturnType] = {}
    for module in ("api", "hooks", "types"):
        monkeypatch.setattr(f"gptme.tools.subagent.{module}._subagent_results", results)
    monkeypatch.setattr(
        "gptme.tools.subagent.api._maybe_rehydrate_registry", lambda: None
    )
    monkeypatch.setattr(
        "gptme.tools.subagent.hooks._notify_server", lambda *a, **kw: False
    )
    app = GptmeApp(manager, workspace=tmp_path)
    # Hold a modal while injecting notifications so no real model generation starts.
    async with app.run_test() as pilot:
        app.action_show_work()
        await overview_loaded(pilot)
        assert isinstance(app.screen, WorkOverviewScreen)
        owner = manager.logdir
        branch = manager.current_branch
        from gptme.tools.subagent.hooks import _remember_progress

        _remember_progress(
            "child",
            "Checked [queue]\nwithout consuming it",
            owner,
            branch,
            run=agents[0],
        )
        notify_progress(
            "child",
            "Checked [queue]\nwithout consuming it",
            parent_logdir=owner,
            parent_branch=branch,
        )
        assert take_queued_progress(owner, branch=branch) == [
            ("child", "Checked [queue]\nwithout consuming it")
        ]
        app.screen._refresh_summary()
        assert "Checked [queue] without consuming it" in str(
            app.screen.query_one("#work-overview-content", Static).render()
        )
        from gptme.tools.subagent.hooks import _subagent_results

        _subagent_results["child"] = ReturnType("success", "done", duration_s=14)
        notify_completion(
            "child", "success", "done", parent_logdir=owner, parent_branch=branch
        )
        assert len(take_queued_completions(owner, branch=branch)) == 1
        await app._update_work_indicator()
        indicator = app.screen_stack[0].query_one("#work-indicator", Static)
        assert "1 running" in str(indicator.render())
        assert "unread" not in str(indicator.render())
        assert "attention" not in str(indicator.render())
        app.screen._refresh_summary()
        summary = str(app.screen.query_one("#work-overview-content", Static).render())
        assert "decoy" not in summary
        assert "[success] 14s · unviewed" in summary
        assert child.logdir == agents[0].logdir
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app._child_view, ChildView)
        assert not isinstance(app.screen, WorkOverviewScreen)
        await pilot.press("escape")
        await pilot.pause()
        assert app._child_view is None
        assert "unread" not in str(indicator.render())
        assert "1 running" in str(indicator.render())
        assert take_queued_completions(owner, branch=branch) == []


@pytest.mark.slow
@pytest.mark.asyncio
@pytest.mark.parametrize("inline", [False, True])
async def test_parent_can_finish_while_child_transcript_is_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, inline: bool
) -> None:
    import asyncio
    import threading
    from collections.abc import Generator, Iterable

    from gptme.tui.app import ChatInput

    started, release = threading.Event(), threading.Event()
    child = _child(tmp_path)
    children = [child]
    manager = _manager(tmp_path)
    monkeypatch.setattr(
        "gptme.tools.subagent.subagent_snapshots", lambda *a, **kw: list(children)
    )

    def step(
        messages: Iterable[Message], **kwargs: object
    ) -> Generator[Message, None, None]:
        started.set()
        assert release.wait(10)
        yield Message("assistant", "Parent finished independently")

    monkeypatch.setattr("gptme.tui.app.step", step)
    app = GptmeApp(manager, workspace=tmp_path, inline=inline)
    try:
        async with app.run_test() as pilot:
            parent = app.screen
            field = app.query_one("#input", ChatInput)
            field.text = "unsent draft"
            app._start_generation()
            assert await asyncio.to_thread(started.wait, 5)
            app.action_show_work()
            await overview_loaded(pilot)
            await pilot.press("enter")
            assert app.screen is parent
            child_view = app._child_view
            assert isinstance(child_view, ChildView)
            children[:] = [replace(child, status="success", elapsed_s=23)]
            release.set()
            await app.workers.wait_for_complete()
            await pilot.pause(1.2)
            assert not app.generating
            assert app.manager is manager
            assert field.text == "unsent draft"
            footer = str(
                app.screen_stack[0].query_one("#work-indicator", Static).render()
            )
            assert "unread" not in footer
            assert "attention" not in footer
            assert not app.screen_stack[0].query_one("#work-indicator", Static).display
            assert app._child_view is child_view
            assert "idle" in str(
                child_view.query_one("#child-parent-status", Static).render()
            )
            assert "1 new messages" in str(
                child_view.query_one("#child-parent-status", Static).render()
            )
            await pilot.press("escape")
            await pilot.pause()
            assert app._child_view is None
            assert app.screen is parent
            assert field.text == "unsent draft"
    finally:
        release.set()


@pytest.mark.asyncio
async def test_indicator_snapshot_read_is_off_ui_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    ui_thread = threading.current_thread()
    observed: list[threading.Thread] = []

    def snapshots(*args: object, **kwargs: object) -> list[SubagentSnapshot]:
        observed.append(threading.current_thread())
        return []

    monkeypatch.setattr("gptme.tools.subagent.subagent_snapshots", snapshots)
    app = GptmeApp(_manager(tmp_path), workspace=tmp_path)
    async with app.run_test():
        await app._update_work_indicator()
    assert observed
    assert all(thread is not ui_thread for thread in observed)


@pytest.mark.asyncio
@pytest.mark.parametrize("inline", [False, True])
@pytest.mark.parametrize("draft", ["", "a half-written prompt\nwith two lines"])
async def test_indicator_sits_below_input_above_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, inline: bool, draft: str
) -> None:
    """The Work indicator lives between the composer and the statusline (#4897)."""
    from gptme.tui.app import ChatInput

    manager = _manager(tmp_path)
    children: list[SubagentSnapshot] = []
    monkeypatch.setattr(
        "gptme.tools.subagent.subagent_snapshots", lambda *a, **kw: list(children)
    )
    monkeypatch.setattr("gptme.tools.watch.watch_snapshots", lambda *a, **kw: [])
    app = GptmeApp(manager, workspace=tmp_path, inline=inline)
    async with app.run_test(size=(40, 30)) as pilot:
        chat_input = app.query_one("#input", ChatInput)
        chat_input.text = draft
        await pilot.pause()
        indicator = app.query_one("#work-indicator", Static)
        input_row = app.query_one("#input-row")
        status_row = app.query_one("#status-row")
        assert not indicator.display

        # no work -> work: the indicator appears between input and statusline
        children.append(_child(tmp_path))
        await app._update_work_indicator()
        await pilot.pause()
        assert indicator.display
        assert input_row.region.bottom <= indicator.region.y
        assert indicator.region.bottom <= status_row.region.y
        # compact: one line, even when the terminal is too narrow for the text
        assert indicator.region.height == 1

        # count changes while visible do not move the composer
        input_y = input_row.region.y
        children[:] = [replace(children[0], status="clarification_needed")]
        await app._update_work_indicator()
        await pilot.pause()
        assert "1 attention" in str(indicator.render())
        assert "unread" not in str(indicator.render())
        assert input_row.region.y == input_y
        assert indicator.region.height == 1
        assert chat_input.text == draft

        # work -> no work hides it again without disturbing the draft
        children.clear()
        app._work_viewed.clear()
        await app._update_work_indicator()
        await pilot.pause()
        assert not indicator.display
        assert chat_input.text == draft


@pytest.mark.slow
@pytest.mark.asyncio
async def test_clarification_stays_attention_after_opening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Opening a transcript is not resolving a pending clarification."""
    manager = _manager(tmp_path)
    child = replace(_child(tmp_path), status="clarification_needed", elapsed_s=9)
    children = [child]
    monkeypatch.setattr(
        "gptme.tools.subagent.subagent_snapshots", lambda *a, **kw: list(children)
    )
    monkeypatch.setattr("gptme.tools.watch.watch_snapshots", lambda *a, **kw: [])
    app = GptmeApp(manager, workspace=tmp_path)
    async with app.run_test() as pilot:
        indicator = app.query_one("#work-indicator", Static)
        assert "1 attention" in str(indicator.render())
        assert "unread" not in str(indicator.render())
        app.action_show_work()
        await overview_loaded(pilot)
        assert "unviewed" in str(
            app.screen.query_one("#work-overview-content", Static).render()
        )
        await pilot.press("enter")
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        assert "1 attention" in str(indicator.render())
        app.action_show_work()
        await overview_loaded(pilot)
        for _ in range(50):
            content = str(
                app.screen.query_one("#work-overview-content", Static).render()
            )
            if "researcher" in content:
                break
            await pilot.pause()
        assert "researcher" in content
        assert "[clarification_needed]" in content
        assert "unviewed" not in content


@pytest.mark.slow
@pytest.mark.asyncio
async def test_invalid_utf8_viewed_markers_do_not_break_tui(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Corrupt cosmetic markers must not break startup or opening a child."""
    manager = _manager(tmp_path)
    child = replace(_child(tmp_path), status="success", elapsed_s=14)
    monkeypatch.setattr(
        "gptme.tools.subagent.subagent_snapshots", lambda *a, **kw: [child]
    )
    monkeypatch.setattr("gptme.tools.watch.watch_snapshots", lambda *a, **kw: [])
    marker = manager.logdir / "tui-work-viewed.json"
    marker.write_bytes(b"\xff\xfe")
    app = GptmeApp(manager, workspace=tmp_path)
    async with app.run_test() as pilot:
        assert not app.query_one("#work-indicator", Static).display
        app.action_show_work()
        await overview_loaded(pilot)
        for _ in range(50):
            content = str(
                app.screen.query_one("#work-overview-content", Static).render()
            )
            if "researcher" in content:
                break
            await pilot.pause()
        assert "researcher" in content
        assert "unviewed" in content
        # Corruption after mount also exercises the key handler's reload path.
        marker.write_bytes(b"\xff\xfe")
        await pilot.press("enter")
        await pilot.pause()
        await app.workers.wait_for_complete()
        assert isinstance(app._child_view, ChildView)
        assert work_key(manager.logdir, manager.current_branch, child) in load_viewed(
            manager.logdir
        )


@pytest.mark.slow
@pytest.mark.asyncio
async def test_open_child_remains_responsive_while_viewed_save_waits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real Enter handler must not wait on another process's lifecycle gate."""
    import asyncio
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from gptme.logmanager.locking import conversation_lifecycle_lock

    manager = _manager(tmp_path)
    child = replace(_child(tmp_path), status="success", elapsed_s=14)
    monkeypatch.setattr(
        "gptme.tools.subagent.subagent_snapshots", lambda *a, **kw: [child]
    )
    monkeypatch.setattr("gptme.tools.watch.watch_snapshots", lambda *a, **kw: [])
    held = threading.Event()
    release = threading.Event()
    unlocked = threading.Event()

    def hold_gate() -> None:
        with conversation_lifecycle_lock(manager.logdir):
            held.set()
            release.wait(2)  # Bound the pre-fix UI freeze so the test can fail.
        unlocked.set()

    app = GptmeApp(manager, workspace=tmp_path)
    async with app.run_test() as pilot:
        app.action_show_work()
        await overview_loaded(pilot)
        assert isinstance(app.screen, WorkOverviewScreen)
        app.screen._refresh_summary()
        with ThreadPoolExecutor(max_workers=1) as pool:
            holder = pool.submit(hold_gate)
            assert await asyncio.to_thread(held.wait, 2)
            responsive = []
            timer = asyncio.get_running_loop().call_later(
                0.1, lambda: responsive.append(not unlocked.is_set())
            )
            try:
                await pilot.press("enter")
                await pilot.pause()
                assert isinstance(app._child_view, ChildView)
                assert responsive == [True], (
                    "Enter blocked the UI until the gate released"
                )
                assert not unlocked.is_set()
                assert work_key(manager.logdir, None, child) in app._work_viewed
            finally:
                release.set()
                timer.cancel()
            holder.result(timeout=2)
        await app.workers.wait_for_complete()
        assert work_key(manager.logdir, None, child) in load_viewed(manager.logdir)


@pytest.mark.slow
@pytest.mark.asyncio
async def test_mark_viewed_merges_markers_from_another_tui(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Marking one child must not drop markers another TUI already saved."""
    manager = _manager(tmp_path)
    base = _child(tmp_path)
    other = replace(base, run_id="other-run", status="success")
    other_key = work_key(manager.logdir, None, other)

    child = replace(base, status="success", elapsed_s=14)
    monkeypatch.setattr(
        "gptme.tools.subagent.subagent_snapshots", lambda *a, **kw: [child]
    )
    monkeypatch.setattr("gptme.tools.watch.watch_snapshots", lambda *a, **kw: [])
    app = GptmeApp(manager, workspace=tmp_path)
    async with app.run_test():
        assert other_key not in app._work_viewed
        assert save_viewed(manager.logdir, {other_key})
        app._mark_child_viewed(manager.logdir, None, child)
        await app.workers.wait_for_complete()

    loaded = load_viewed(manager.logdir)
    assert other_key in loaded
    assert work_key(manager.logdir, None, child) in loaded


@pytest.mark.slow
@pytest.mark.asyncio
async def test_indicator_picks_up_markers_saved_by_another_tui(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure opened in TUI A stops counting as attention in TUI B."""
    manager = _manager(tmp_path)
    child = replace(_child(tmp_path), status="failure", elapsed_s=14)
    monkeypatch.setattr(
        "gptme.tools.subagent.subagent_snapshots", lambda *a, **kw: [child]
    )
    monkeypatch.setattr("gptme.tools.watch.watch_snapshots", lambda *a, **kw: [])
    app = GptmeApp(manager, workspace=tmp_path)
    async with app.run_test():
        await app._update_work_indicator()
        assert "attention" in str(
            app.screen_stack[0].query_one("#work-indicator", Static).render()
        )
        assert save_viewed(manager.logdir, {work_key(manager.logdir, None, child)})
        await app._update_work_indicator()
        assert "attention" not in str(
            app.screen_stack[0].query_one("#work-indicator", Static).render()
        )


@pytest.mark.slow
@pytest.mark.asyncio
async def test_viewed_marker_survives_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = _manager(tmp_path)
    child = replace(_child(tmp_path), status="success", elapsed_s=14)
    children = [child]
    monkeypatch.setattr(
        "gptme.tools.subagent.subagent_snapshots", lambda *a, **kw: list(children)
    )
    monkeypatch.setattr("gptme.tools.watch.watch_snapshots", lambda *a, **kw: [])
    app = GptmeApp(manager, workspace=tmp_path)
    async with app.run_test() as pilot:
        app.action_show_work()
        await overview_loaded(pilot)
        await pilot.press("enter")
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        await app.workers.wait_for_complete()
        assert (manager.logdir / "tui-work-viewed.json").exists()

    app2 = GptmeApp(manager, workspace=tmp_path)
    async with app2.run_test() as pilot:
        indicator = app2.query_one("#work-indicator", Static)
        assert not indicator.display
        app2.action_show_work()
        await overview_loaded(pilot)
        # Wait for the overview's off-loop first read to land, then assert the
        # child row is actually rendered before checking it is not "unviewed":
        # an empty or still-loading panel would pass a bare negative assertion.
        content = ""
        for _ in range(50):
            content = str(
                app2.screen.query_one("#work-overview-content", Static).render()
            )
            if "[success]" in content and "researcher" in content:
                break
            await pilot.pause()
        assert "[success]" in content
        assert "researcher" in content
        assert "unviewed" not in content


@pytest.mark.asyncio
async def test_running_background_job_is_in_indicator_and_overview(
    tmp_path: Path,
) -> None:
    """A running shell job shows in the footer and Work overview, then leaves."""
    from types import SimpleNamespace
    from typing import cast

    from gptme.tools import shell_background

    manager = _manager(tmp_path)
    conv = manager.logdir.name
    running = True
    job = SimpleNamespace(
        id=3,
        command="npm run dev",
        branch=manager.current_branch,
        is_running=lambda: running,
        elapsed_time=lambda: 5.0,
    )
    with shell_background._job_lock:
        shell_background._background_jobs.setdefault(conv, {})[3] = cast(
            "shell_background.BackgroundJob", job
        )
    try:
        app = GptmeApp(manager, workspace=tmp_path)
        async with app.run_test() as pilot:
            indicator = app.query_one("#work-indicator", Static)
            await app._update_work_indicator()
            assert indicator.display
            assert "1 job" in str(indicator.render())
            app.action_show_work()
            await overview_loaded(pilot)
            overview = app.screen
            assert isinstance(overview, WorkOverviewScreen)
            monitors = overview.query_one("#work-overview-monitors", Static)
            # The screen refreshes itself too, and a refresh returns at once while
            # another read is in flight, so poll instead of trusting one call.
            for _ in range(100):
                await overview._refresh_off_loop()
                text = str(monitors.render())
                if "Job #3 [running]" in text:
                    break
                await pilot.pause(0.05)
            assert "Job #3 [running]" in text
            assert "npm run dev" in text
            running = False
            for _ in range(100):
                await overview._refresh_off_loop()
                if not monitors.display:
                    break
                await pilot.pause(0.05)
            assert not monitors.display
            await pilot.press("escape")
            await app._update_work_indicator()
            assert not indicator.display
    finally:
        with shell_background._job_lock:
            shell_background._background_jobs.pop(conv, None)
