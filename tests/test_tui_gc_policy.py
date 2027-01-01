"""The TUI keeps full garbage collections out of a turn (gptme/gptme#7857)."""

from __future__ import annotations

import gc

import pytest

from gptme.tui.gc_policy import TURN_THRESHOLD2, TurnGC


@pytest.fixture(autouse=True)
def _restore_gc():
    saved = gc.get_threshold()
    enabled = gc.isenabled()
    gc.enable()
    yield
    gc.set_threshold(*saved)
    if not enabled:
        gc.disable()


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def _full_collections() -> int:
    return gc.get_stats()[2]["collections"]


def test_turn_pushes_full_collection_out_of_reach_and_restores():
    before = gc.get_threshold()
    policy = TurnGC()
    policy.turn_started()
    assert gc.get_threshold()[:2] == before[:2]  # young generations unchanged
    assert gc.get_threshold()[2] >= TURN_THRESHOLD2
    policy.turn_ended()
    assert gc.get_threshold() == before


def test_no_full_collection_while_turn_allocates_cycles():
    policy = TurnGC()
    gc.collect()
    policy.turn_started()
    start = _full_collections()
    for _ in range(200_000):
        a: list = []
        a.append(a)  # cyclic garbage: only the collector frees it
    assert _full_collections() == start
    policy.turn_ended()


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


def test_new_turn_cancels_owed_collection():
    clock = Clock()
    policy = TurnGC(idle=0.0, clock=clock)
    policy.turn_started()
    policy.turn_ended()
    policy.turn_started()
    start = _full_collections()
    assert policy.collect_if_idle() is None
    assert _full_collections() == start
    policy.turn_ended()


def test_disabled_collector_is_left_alone():
    gc.disable()
    policy = TurnGC()
    before = gc.get_threshold()
    policy.turn_started()
    assert gc.get_threshold() == before
    policy.turn_ended()
    assert not policy.deferring


def test_close_restores_thresholds_without_collecting():
    before = gc.get_threshold()
    policy = TurnGC()
    policy.turn_started()
    policy.close()
    assert gc.get_threshold() == before
    start = _full_collections()
    assert policy.collect_if_idle() is None
    assert _full_collections() == start
