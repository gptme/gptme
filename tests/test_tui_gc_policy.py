"""The TUI keeps full garbage collections out of a turn (gptme/gptme#7857)."""

from __future__ import annotations

import gc
import json
import subprocess
import sys

import pytest

from gptme.tui.gc_policy import TURN_THRESHOLD2, TurnGC


@pytest.fixture(autouse=True)
def _restore_gc():
    saved = gc.get_threshold()
    enabled = gc.isenabled()
    gc.enable()
    yield
    gc.set_threshold(*saved)
    # Both ways: some tests here disable it, and that must not outlive them.
    if enabled:
        gc.enable()
    else:
        gc.disable()


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def _full_collections() -> int:
    return gc.get_stats()[2]["collections"]


def test_turn_keeps_threshold_raised_until_collection():
    before = gc.get_threshold()
    policy = TurnGC()
    policy.turn_started()
    assert gc.get_threshold()[:2] == before[:2]  # young generations unchanged
    assert gc.get_threshold()[2] >= TURN_THRESHOLD2
    policy.turn_ended()
    assert not policy.deferring
    assert gc.get_threshold()[2] >= TURN_THRESHOLD2
    policy.collect_if_idle()
    assert gc.get_threshold() == before


@pytest.mark.slow
def test_surviving_allocations_collect_without_policy_but_wait_for_idle_with_it():
    """Alice's 300k history + 200k turn: observe real GC, not only thresholds.

    Isolate the heap from pytest's objects. Both runs retain identical objects;
    continuous input after turn end must not trigger an automatic collection.
    """
    script = """
import gc
import json
import sys
from gptme.tui.gc_policy import TurnGC

gc.set_threshold(700, 10, 10)
history = [[] for _ in range(300_000)]
gc.collect()
phase = "turn"
full = []
def record(event, info):
    if event == "stop" and info["generation"] == 2:
        full.append(phase)
gc.callbacks.append(record)
now = [100.0]
policy = TurnGC(clock=lambda: now[0]) if sys.argv[1] == "policy" else None
if policy:
    policy.turn_started()
during = [[] for _ in range(200_000)]
if policy:
    policy.note_input()
    policy.turn_ended()
phase = "typing"
after = []
for i in range(20_000):
    if policy:
        now[0] += 0.00001
        policy.note_input()
    after.append([])
while_typing = list(full)
if policy:
    assert policy.collect_if_idle() > 0
    phase = "idle"
    now[0] += 4
    policy.collect_if_idle()
print(json.dumps({"typing": while_typing, "all": full, "threshold": gc.get_threshold()}))
"""
    results = {}
    for mode in ("baseline", "policy"):
        result = subprocess.run(
            [sys.executable, "-c", script, mode],
            capture_output=True,
            text=True,
            check=True,
        )
        results[mode] = json.loads(result.stdout)
    assert results["baseline"]["typing"]  # control really exercises full GC
    assert results["policy"]["typing"] == []
    assert results["policy"]["all"] == ["idle"]
    assert results["policy"]["threshold"] == [700, 10, 10]


def test_collection_waits_for_idle_then_runs_once():
    clock = Clock()
    policy = TurnGC(idle=3.0, clock=clock)
    policy.turn_started()
    policy.turn_ended()
    policy.note_input()
    clock.now += 1.0
    start = _full_collections()
    assert policy.collect_if_idle() == pytest.approx(2.0)
    assert _full_collections() == start
    clock.now += 2.5
    assert policy.collect_if_idle() is None
    assert _full_collections() == start + 1
    assert policy.collect_if_idle() is None  # nothing owed any more
    assert _full_collections() == start + 1


def test_new_turn_postpones_but_does_not_drop_owed_collection():
    clock = Clock()
    policy = TurnGC(idle=0.0, clock=clock)
    policy.turn_started()
    policy.turn_ended()
    policy.turn_started()
    start = _full_collections()
    assert policy.collect_if_idle() is None
    assert _full_collections() == start
    policy.turn_ended()
    policy.collect_if_idle()
    assert _full_collections() == start + 1


def test_chained_turns_collect_at_boundary_after_five_minutes():
    clock = Clock()
    policy = TurnGC(clock=clock)
    before = gc.get_threshold()
    policy.turn_started()
    start = _full_collections()
    for _ in range(4):
        clock.now += 60
        policy.note_input()
        policy.turn_ended()
        assert _full_collections() == start
        policy.turn_started()
    clock.now += 60
    policy.note_input()
    # Never interrupt an active turn, even when overdue.
    assert policy.collect_if_idle() is None
    assert _full_collections() == start
    policy.turn_ended()
    assert _full_collections() == start + 1
    assert gc.get_threshold() == before
    assert policy.collect_if_idle() is None
    assert _full_collections() == start + 1


def test_continuous_typing_cannot_extend_idle_wait_past_five_minutes():
    clock = Clock()
    policy = TurnGC(clock=clock)
    policy.turn_started()
    policy.turn_ended()
    start = _full_collections()
    clock.now += 299
    policy.note_input()
    assert policy.collect_if_idle() == pytest.approx(1.0)
    clock.now += 1
    policy.note_input()
    assert policy.collect_if_idle() is None
    assert _full_collections() == start + 1


def test_disabled_collector_is_left_alone():
    gc.disable()
    policy = TurnGC()
    before = gc.get_threshold()
    start = _full_collections()
    policy.turn_started()
    assert gc.get_threshold() == before
    policy.turn_ended()
    assert not policy.deferring
    policy.collect_if_idle()
    assert _full_collections() == start


def test_close_restores_thresholds_without_collecting():
    before = gc.get_threshold()
    policy = TurnGC()
    policy.turn_started()
    policy.close()
    assert gc.get_threshold() == before
    start = _full_collections()
    assert policy.collect_if_idle() is None
    assert _full_collections() == start


@pytest.mark.asyncio
async def test_tui_input_and_timer_preserve_gc_debt_across_turns(tmp_path):
    """Exercise the mounted app's generating setter, key handler and timer."""
    pytest.importorskip("textual")
    from gptme.logmanager import LogManager
    from gptme.tui.app import ChatInput, GptmeApp

    clock = Clock()
    app = GptmeApp(
        LogManager([], logdir=tmp_path / "conversation", lock=False),
        workspace=tmp_path,
    )
    app._turn_gc = TurnGC(idle=0.03, clock=clock)
    before = gc.get_threshold()
    async with app.run_test() as pilot:
        app.generating = True
        start = _full_collections()
        await pilot.press("x")
        assert app.query_one(ChatInput).text == "x"
        app.generating = False
        await pilot.pause(0.06)  # real timer fires, input is not yet idle
        assert _full_collections() == start
        assert gc.get_threshold()[2] >= TURN_THRESHOLD2
        app.generating = True  # queued generation takes over the owed GC
        clock.now += 300
        await pilot.press("y")
        await pilot.pause(0.06)
        assert _full_collections() == start  # not during this next turn
        app.generating = False
        assert _full_collections() == start + 1
        assert gc.get_threshold() == before
        await pilot.pause(0.06)  # no second idle collection
        assert _full_collections() == start + 1
    assert gc.get_threshold() == before


def test_disabling_collector_after_turn_start_does_not_force_collection():
    policy = TurnGC()
    before = gc.get_threshold()
    policy.turn_started()
    gc.disable()
    policy.turn_ended()
    start = _full_collections()
    policy.collect_if_idle()
    assert _full_collections() == start
    assert gc.get_threshold() == before
    assert not gc.isenabled()
