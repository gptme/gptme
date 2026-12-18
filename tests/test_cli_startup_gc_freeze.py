"""CLI-owned startup GC freeze: lifecycle checks against the real collector.

Each case runs in a fresh interpreter, since gc.freeze() is process-global and
would otherwise leak into the test runner's own heap.
"""

import subprocess
import sys
import textwrap

import pytest

PRELUDE = textwrap.dedent(
    """
    import gc, weakref
    import gptme.cli.main as m

    class Node:
        pass

    def make_cycle():
        a, b = Node(), Node()
        a.other, b.other = b, a
        ref = weakref.ref(a)
        del a, b
        return ref
    """
)


def _run(body: str) -> None:
    code = PRELUDE + textwrap.dedent(body)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]


def test_owner_collects_startup_garbage_then_freezes():
    _run(
        """
        gc.disable()  # keep the startup cycle alive until the helper runs
        startup_cycle = make_cycle()
        gc.enable()
        m._owns_process_gc = True
        m._freeze_startup_heap()
        assert startup_cycle() is None, "startup cycle frozen instead of collected"
        assert gc.get_freeze_count() > 0
        assert gc.isenabled()

        # Garbage created after startup stays collectable.
        later = make_cycle()
        gc.collect()
        assert later() is None
        """
    )


def test_freezes_only_once():
    _run(
        """
        m._owns_process_gc = True
        m._freeze_startup_heap()
        frozen = gc.get_freeze_count()
        keep = [Node() for _ in range(1000)]
        m._freeze_startup_heap()
        assert gc.get_freeze_count() == frozen
        """
    )


@pytest.mark.parametrize(
    "setup",
    [
        pytest.param("", id="library-caller-not-owner"),
        pytest.param("m._owns_process_gc = True; gc.disable()", id="gc-disabled"),
    ],
)
def test_noop_when_process_gc_is_not_ours(setup: str):
    _run(
        f"""
        {setup}
        enabled = gc.isenabled()
        frozen = gc.get_freeze_count()
        m._freeze_startup_heap()
        assert gc.isenabled() == enabled
        assert gc.get_freeze_count() == frozen
        """
    )


def test_preserves_existing_frozen_objects():
    _run(
        """
        gc.disable()
        frozen_cycle = make_cycle()
        gc.freeze()
        gc.enable()
        before = gc.get_freeze_count()
        m._owns_process_gc = True
        m._freeze_startup_heap()
        assert frozen_cycle() is not None, "already-frozen cycle was collected"
        assert gc.get_freeze_count() >= before
        """
    )


def test_only_calling_the_command_object_claims_process_gc():
    _run(
        """
        from click.testing import CliRunner

        CliRunner().invoke(m.main, ["--help"])
        assert m._owns_process_gc is False, "CliRunner must not claim process GC"
        try:
            m.main(["--help"])  # console-script / python -m gptme path
        except SystemExit:
            pass
        assert m._owns_process_gc is False, "ownership must not leak after exit"
        """
    )


@pytest.mark.parametrize("previous_owner", [False, True])
@pytest.mark.parametrize("positional", [False, True])
def test_nonstandalone_command_does_not_claim_process_gc(
    monkeypatch, previous_owner, positional
):
    import click

    import gptme.cli.main as m

    ownership = []
    monkeypatch.setattr(
        click.Command,
        "__call__",
        lambda self, *a, **kw: ownership.append(m._owns_process_gc),
    )
    monkeypatch.setattr(m, "_owns_process_gc", previous_owner)
    if positional:
        m.main([], "embedded", None, False)
    else:
        m.main([], standalone_mode=False)
    assert ownership == [False]
    assert m._owns_process_gc is previous_owner


def test_interactive_run_does_not_freeze():
    _run(
        """
        m._owns_process_gc = True
        frozen = gc.get_freeze_count()
        m._freeze_startup_heap(interactive=True)
        assert gc.get_freeze_count() == frozen
        assert not m._startup_heap_frozen
        """
    )


# In-process variants with gc.collect/gc.freeze faked, so the test runner's own
# heap is never frozen (and coverage sees the lines).
def test_in_process_collects_before_freezing(monkeypatch):
    import gc

    import gptme.cli.main as m

    calls: list[str] = []
    monkeypatch.setattr(gc, "collect", lambda: calls.append("collect"))
    monkeypatch.setattr(gc, "freeze", lambda: calls.append("freeze"))
    monkeypatch.setattr(m, "_owns_process_gc", True)
    monkeypatch.setattr(m, "_startup_heap_frozen", False)
    m._freeze_startup_heap()
    m._freeze_startup_heap()
    assert calls == ["collect", "freeze"]

    monkeypatch.setattr(m, "_startup_heap_frozen", False)
    monkeypatch.setattr(gc, "isenabled", lambda: False)
    m._freeze_startup_heap()
    assert calls == ["collect", "freeze"]


def test_in_process_command_call_claims_process_gc(monkeypatch):
    import click

    import gptme.cli.main as m

    ownership = []
    monkeypatch.setattr(
        click.Command,
        "__call__",
        lambda self, *a, **kw: ownership.append(m._owns_process_gc),
    )
    monkeypatch.setattr(m, "_owns_process_gc", False)
    m.main()
    assert ownership == [True]
    assert m._owns_process_gc is False
