"""Stop and Ctrl+C must end the sub-agents of the turn, not only the waiting cell."""

import importlib
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Generator
from pathlib import Path

import pytest

from gptme.logmanager import LogManager
from gptme.message import Message
from gptme.tools import execute_msg, init_tools
from gptme.tools import python as python_tool
from gptme.tools.subagent import api
from gptme.tools.subagent.types import (
    Subagent,
    _subagents,
    _subagents_lock,
    ended_now,
    set_subagent_result_if_absent,
)
from gptme.util.interrupt import handle_keyboard_interrupt

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="uses POSIX shell commands and signals"
)


def _wait_for(condition, timeout: float = 20) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.05)
    return False


@pytest.fixture(autouse=True)
def _inprocess_python(monkeypatch):
    monkeypatch.setattr(python_tool, "_IPYTHON_BACKEND", "inprocess")
    init_tools(["shell", "ipython", "subagent"])
    with _subagents_lock:
        before = list(_subagents)
    yield
    with _subagents_lock:
        _subagents[:] = before


def _delegate_and_wait(tmp_path: Path) -> tuple[str, Path, Path]:
    """A cell that waits for a sub-agent whose command runs for five seconds."""
    started, finished = tmp_path / "started", tmp_path / "finished"
    pid = shlex.quote(f"{started}.tmp")
    command = (
        f"echo $BASHPID > {pid}; mv {pid} {shlex.quote(str(started))}; sleep 5; "
        f"touch {shlex.quote(str(finished))}"
    )
    # mock/echo repeats the prompt, so the child runs this command.
    prompt = f"run\n\n```shell\n{command}\n```"
    cell = (
        "from gptme.tools.subagent import subagent, subagent_wait\n"
        f"subagent('w', {prompt!r}, model='mock/echo')\nsubagent_wait('w', timeout=30)"
    )
    return f"```ipython\n{cell}\n```", started, finished


def _reaped(into: list, sa: Subagent, process: object) -> None:
    into.append(process)
    sa._pipeline_reap_done.set()


def _run(agent_id: str) -> Subagent:
    with _subagents_lock:
        return next(s for s in reversed(_subagents) if s.agent_id == agent_id)


def _is_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _assert_child_stopped(started_at: float, finished: Path) -> None:
    child = _run("w")
    assert _wait_for(lambda: child.status().status == "cancelled", 3)
    assert child.status().result == "Stopped by the user"
    assert child.thread is not None
    assert _wait_for(lambda: not child.thread.is_alive(), 4), "child kept running"
    # The marker is renamed into place only after its complete PID is written.
    # That shell runs sleep/touch sequentially, so it cannot create `finished`
    # after it exits. Require exit even when the wait budget is already spent.
    shell = int(finished.with_name("started").read_text())
    _wait_for(lambda: not _is_running(shell), 6 - (time.monotonic() - started_at))
    assert not _is_running(shell), "the child shell survived Stop"
    assert not finished.exists(), "the child's command ran to its end"


@pytest.mark.slow
@pytest.mark.parametrize("timeout", [0, -1])
@pytest.mark.parametrize("running", [False, True])
def test_stop_assertion_checks_the_shell_even_after_its_wait_budget(
    tmp_path: Path, timeout: float, running: bool
) -> None:
    release = threading.Event()
    release.set()
    child = _add_child(tmp_path, "w", release, tmp_path / "parent")
    assert child.thread is not None
    child.thread.join(1)
    set_subagent_result_if_absent(
        "w",
        ended_now("cancelled", "Stopped by the user", child.started_at),
        attempt=child,
    )
    # Match the caller's PID marker, but model a stopped shell with a reaped
    # process and a survivor with this process (which cannot finish mid-check).
    with subprocess.Popen(["true"]) as process:
        process.wait()
        pid = os.getpid() if running else process.pid
    (tmp_path / "started").write_text(str(pid))
    started_at = time.monotonic() - 6 + timeout
    if running:
        with pytest.raises(AssertionError, match="shell survived Stop"):
            _assert_child_stopped(started_at, tmp_path / "finished")
    else:
        _assert_child_stopped(started_at, tmp_path / "finished")


def test_ctrl_c_stops_the_subagent_and_ends_the_turn(tmp_path, monkeypatch, request):
    chat = importlib.import_module("gptme.chat")  # gptme.chat is also a function

    reply, started, finished = _delegate_and_wait(tmp_path)
    replies: list[str] = []
    real_step = chat.step

    def step(log, *args, **kwargs):
        if threading.current_thread() is not threading.main_thread():
            yield from real_step(log, *args, **kwargs)  # the child's own steps
            return
        replies.append(reply)
        msg = Message("assistant", reply if len(replies) == 1 else "It failed.")
        yield msg
        yield from execute_msg(msg, log, kwargs.get("workspace"))

    monkeypatch.setattr(chat, "step", step)
    # As the command line does.
    before = signal.signal(signal.SIGINT, handle_keyboard_interrupt)
    request.addfinalizer(lambda: signal.signal(signal.SIGINT, before))
    manager = LogManager(
        [Message("user", "delegate it")], logdir=tmp_path / "log", lock=False
    )
    times: list[float] = []

    def press_ctrl_c():
        if _wait_for(started.exists):
            times.append(time.monotonic())
            os.kill(os.getpid(), signal.SIGINT)

    threading.Thread(target=press_ctrl_c, daemon=True).start()
    assert chat._process_message_conversation(manager, False, "markdown", "mock/echo")

    assert times, "the child's command did not start"
    assert len(replies) == 1, "the turn went on after Ctrl+C"
    _assert_child_stopped(times[0], finished)


def test_server_stop_stops_the_subagent(client, tmp_path):
    from gptme.server.session_models import SessionManager

    reply, started, finished = _delegate_and_wait(tmp_path)
    url = f"/api/v2/conversations/test-stop-subagent-{time.time_ns()}"
    response = client.put(
        url,
        json={
            "prompt": "none",
            "config": {"chat": {"model": "mock/echo"}},
            "messages": [
                {"role": "user", "content": "delegate it"},
                {"role": "assistant", "content": reply},
            ],
        },
    )
    assert response.status_code == 200
    body = {"session_id": response.get_json()["session_id"]}
    session = SessionManager.get_session(body["session_id"])
    assert session is not None
    # Started after the user's last message, but before this rerun.
    release = threading.Event()
    logdir = LogManager.load(url.rsplit("/", 1)[1], lock=False).logdir
    earlier = _add_child(tmp_path, "earlier", release, logdir, parent_branch="main")
    time.sleep(0.01)
    tool_id = client.post(f"{url}/rerun", json=body).get_json()["tool_ids"][0]
    client.post(
        f"{url}/tool/confirm", json={**body, "tool_id": tool_id, "action": "confirm"}
    )
    assert _wait_for(started.exists), "the child's command did not start"
    started_at = time.monotonic()

    assert client.post(f"{url}/interrupt", json=body).status_code == 200

    assert _wait_for(lambda: not session._executing_tools, 3)
    _assert_child_stopped(started_at, finished)
    assert earlier.status().status == "running"
    release.set()


@pytest.mark.slow
def test_stop_while_waiting_on_a_child_inside_a_python_cell(client, tmp_path):
    """The child's own in-process cell holds the cwd lock the waiting cell needs back."""
    from gptme.server.session_models import SessionManager

    started = tmp_path / "started"
    work = (
        f"import pathlib, time\npathlib.Path({str(started)!r}).touch()\ntime.sleep(20)"
    )
    prompt = f"run\n\n```ipython\n{work}\n```"
    cell = (
        "from gptme.tools.subagent import subagent, subagent_wait\n"
        f"subagent('w', {prompt!r}, model='mock/echo')\n"
        "subagent_wait('w', timeout=30)"
    )
    url = f"/api/v2/conversations/test-stop-python-child-{time.time_ns()}"
    response = client.put(
        url,
        json={
            "prompt": "none",
            "config": {"chat": {"model": "mock/echo"}},
            "messages": [
                {"role": "user", "content": "delegate it"},
                {"role": "assistant", "content": f"```ipython\n{cell}\n```"},
            ],
        },
    )
    body = {"session_id": response.get_json()["session_id"]}
    session = SessionManager.get_session(body["session_id"])
    assert session is not None
    tool_id = client.post(f"{url}/rerun", json=body).get_json()["tool_ids"][0]
    child = None
    try:
        client.post(
            f"{url}/tool/confirm",
            json={**body, "tool_id": tool_id, "action": "confirm"},
        )
        assert _wait_for(started.exists), "the child's cell did not start"
        child = _run("w")
        assert client.post(f"{url}/interrupt", json=body).status_code == 200
        assert child.thread is not None
        assert _wait_for(lambda: not child.thread.is_alive(), 5), "child kept running"
        assert _wait_for(lambda: not session._executing_tools, 5), "Stop hung"
        assert child.status().status == "cancelled"
    finally:
        client.post(f"{url}/interrupt", json=body)
        if child is not None:
            api._cancel_run(child)
        # No assert here: a failure in the try body must not be masked.
        _wait_for(lambda: not session._executing_tools, 5)


@pytest.mark.slow
@pytest.mark.parametrize("how", ["stop", "cancel", "timeout"])
@pytest.mark.parametrize("continued", [False, True, "through-finished-middle"])
def test_a_nested_subagent_that_runs_python_is_stopped(
    client, tmp_path, how, continued
):
    """The waiting cell in between needs the cwd lock, which the inner cell holds."""
    from gptme.server.session_models import SessionManager

    started = tmp_path / "started"
    work = (
        f"import pathlib, time\npathlib.Path({str(started)!r}).touch()\ntime.sleep(20)"
    )

    def delegate(agent_id: str, cell: str) -> str:
        prompt = f"run\n\n```ipython\n{cell}\n```"
        return (
            "from gptme.tools.subagent import subagent, subagent_wait\n"
            f"subagent({agent_id!r}, {prompt!r}, model='mock/echo')\n"
            f"subagent_wait({agent_id!r}, timeout=30)"
        )

    if continued:
        # Leave inner running after outer's first attempt. Hold it in a shell
        # until the continuation is waiting, so it cannot take the cwd lock
        # while the original outer cell is still ending.
        ready = tmp_path / "continuation-ready"
        inner_prompt = (
            f"run\n\n```shell\nwhile [ ! -e {shlex.quote(str(ready))} ]; do sleep 0.05; done\n```"
            f"\n\n```ipython\n{work}\n```"
        )
        first = (
            "from gptme.tools.subagent import subagent\n"
            f"subagent('inner', {inner_prompt!r}, model='mock/echo')"
        )
        if continued == "through-finished-middle":
            middle_prompt = (
                f"run\n\n```ipython\n{first}\n```\n\n```complete\nStarted inner\n```"
            )
            first = (
                "from gptme.tools.subagent import subagent, subagent_wait\n"
                f"subagent('middle', {middle_prompt!r}, model='mock/echo')\n"
                "subagent_wait('middle', timeout=30)"
            )
        first_prompt = (
            f"run\n\n```ipython\n{first}\n```\n\n```complete\nStarted inner\n```"
        )
        followup = (
            "from pathlib import Path\n"
            "from gptme.tools.subagent import subagent_wait\n"
            f"Path({str(ready)!r}).touch()\nsubagent_wait('inner', timeout=30)"
        )
        followup_prompt = f"run\n\n```ipython\n{followup}\n```"
        cell = (
            "from gptme.tools.subagent import subagent, subagent_wait, subagent_continue\n"
            f"subagent('outer', {first_prompt!r}, model='mock/echo')\n"
            "subagent_wait('outer', timeout=30)\n"
            f"subagent_continue('outer', {followup_prompt!r})\n"
            "subagent_wait('outer', timeout=30)"
        )
    else:
        cell = delegate("outer", delegate("inner", work))
    reply = f"```ipython\n{cell}\n```"
    url = f"/api/v2/conversations/test-stop-nested-{time.time_ns()}"
    response = client.put(
        url,
        json={
            "prompt": "none",
            "config": {"chat": {"model": "mock/echo"}},
            "messages": [
                {"role": "user", "content": "delegate it"},
                {"role": "assistant", "content": reply},
            ],
        },
    )
    body = {"session_id": response.get_json()["session_id"]}
    session = SessionManager.get_session(body["session_id"])
    assert session is not None
    tool_id = client.post(f"{url}/rerun", json=body).get_json()["tool_ids"][0]
    client.post(
        f"{url}/tool/confirm", json={**body, "tool_id": tool_id, "action": "confirm"}
    )
    assert _wait_for(started.exists), "the inner cell did not start"
    outer, inner = _run("outer"), _run("inner")
    if continued:
        assert inner.started_at < outer.started_at
        if continued == "through-finished-middle":
            middle = _run("middle")
            assert not middle.is_running()
            assert middle.parent_logdir == outer.logdir
            assert inner.parent_logdir == middle.logdir
        else:
            assert inner.parent_logdir == outer.logdir

    try:
        if how == "stop":
            assert client.post(f"{url}/interrupt", json=body).status_code == 200
        elif how == "cancel":
            api._cancel_run(outer)
        else:
            api._timeout_subagent("outer", 1, outer)

        # Cells run on these threads, so they end this soon only if the cell was stopped.
        for sa in (inner, outer):
            assert sa.thread is not None
            assert _wait_for(lambda sa=sa: not sa.thread.is_alive(), 5), sa.agent_id
        assert inner.status().status == "cancelled"
        assert outer.status().status == ("timeout" if how == "timeout" else "cancelled")
    finally:
        # Also clean up on failure: a stranded inner cell holds the process cwd
        # lock and would prevent the next parametrized case from starting.
        api._cancel_run(inner)
        api._cancel_run(outer)
        # End the turn, which goes on by itself after a cancel or a timeout.
        client.post(f"{url}/interrupt", json=body)
        assert _wait_for(lambda: not session._executing_tools, 5)


@pytest.mark.slow
def test_cancel_does_not_stop_a_new_continuations_children(tmp_path, monkeypatch):
    """A continuation can start after stop_worker_tool ends the old worker."""
    from gptme.tools.subagent.stop import stop_subagents_of

    started = tmp_path / "resumed-child-started"
    original_started = tmp_path / "original-started"
    original_prompt = (
        f"run\n\n```shell\ntouch {shlex.quote(str(original_started))}; sleep 30\n```"
    )
    api.subagent("outer", original_prompt, model="mock/echo")
    outer = _run("outer")
    assert _wait_for(original_started.exists)
    original_stop = api.stop_worker_tool
    resumed = []

    def stop_and_continue(thread):
        original_stop(thread)
        thread.join(5)
        assert not thread.is_alive()
        prompt = f"run\n\n```shell\ntouch {shlex.quote(str(started))}; sleep 30\n```"
        code = (
            "from gptme.tools.subagent import subagent, subagent_wait\n"
            f"subagent('resumed-child', {prompt!r}, model='mock/echo')\n"
            "subagent_wait('resumed-child', timeout=40)"
        )
        api.subagent_continue(
            "outer", f"run\n\n```ipython\n{code}\n```", allow_cancelled=True
        )
        resumed.append(_run("outer"))
        assert _wait_for(started.exists)

    monkeypatch.setattr(api, "stop_worker_tool", stop_and_continue)
    try:
        api._cancel_run(outer)
        child = _run("resumed-child")
        assert resumed[0] is not outer
        assert child.is_running()
        assert child.status().status == "running"
    finally:
        monkeypatch.setattr(api, "stop_worker_tool", original_stop)
        if resumed:
            stop_subagents_of(resumed[0], "Test cleanup")
            api._cancel_run(resumed[0])
            for run in (resumed[0], _run("resumed-child")):
                assert run.thread is not None
                run.thread.join(5)
                assert not run.thread.is_alive()
        api._cancel_run(outer)


@pytest.fixture
def press_ctrl_c() -> Generator[Callable[[], None], None, None]:
    # Use the CLI's actual main-thread interrupt path. Under Python 3.15 coverage,
    # SetAsyncExc can land in a weakref callback and be discarded as unraisable.
    before = signal.signal(signal.SIGINT, handle_keyboard_interrupt)
    try:
        yield lambda: os.kill(os.getpid(), signal.SIGINT)
    finally:
        signal.signal(signal.SIGINT, before)


def test_a_wait_that_is_interrupted_leaves_the_subagent_running(
    tmp_path: Path, press_ctrl_c: Callable[[], None]
) -> None:
    """An interrupt in Thread.join() marked the child as finished (Python < 3.13)."""
    release = threading.Event()
    worker = threading.Thread(target=release.wait, daemon=True)
    worker.start()
    sa = Subagent("waited", "p", worker, tmp_path / "child", None)
    with _subagents_lock:
        _subagents.append(sa)
    timer = threading.Timer(0.5, press_ctrl_c)
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            api.subagent_wait("waited", timeout=5)
        assert worker.is_alive()
        assert sa.is_running()
    finally:
        timer.cancel()
        timer.join()
        release.set()
        worker.join(5)


def _add_child(
    tmp_path: Path, agent_id: str, release: threading.Event, parent: Path, **kwargs
) -> Subagent:
    worker = threading.Thread(target=release.wait, daemon=True)
    worker.start()
    child = tmp_path / agent_id
    child.mkdir()
    sa = Subagent(agent_id, "p", worker, child, None, parent_logdir=parent, **kwargs)
    with _subagents_lock:
        _subagents.append(sa)
    return sa


def _nested_tree(tmp_path: Path, release: threading.Event):
    """outer -> middle (finished) -> inner (running), as registered."""
    from gptme.tools.subagent.types import _shadowed_subagents

    outer = _add_child(tmp_path, "outer", release, tmp_path / "chat")
    middle = _add_child(tmp_path, "middle", release, outer.logdir)
    inner = _add_child(tmp_path, "inner", release, middle.logdir)
    # A finished run another conversation's "middle" took the ID from.
    with _subagents_lock:
        _subagents.remove(middle)
        _shadowed_subagents.append(middle)
    return outer, middle, inner


def test_stop_reaches_a_child_of_a_shadowed_intermediate_run(tmp_path):
    from gptme.tools.subagent.stop import stop_subagents_of
    from gptme.tools.subagent.types import _shadowed_subagents

    release = threading.Event()
    outer, middle, inner = _nested_tree(tmp_path, release)
    try:
        stop_subagents_of(outer, "Stopped")
        assert inner.status().status == "cancelled"
    finally:
        release.set()
        with _subagents_lock:
            _shadowed_subagents.remove(middle)


def test_a_continuation_published_before_dispatch_keeps_its_children(
    tmp_path, monkeypatch
):
    """The conversation changes hands after the tree was collected."""
    from gptme.tools.subagent import stop

    release = threading.Event()
    outer = _add_child(tmp_path, "outer", release, tmp_path / "chat")
    child = _add_child(tmp_path, "child", release, outer.logdir)
    original = stop._cancel_all

    def publish_then_cancel(runs, reason, **kwargs):
        worker = threading.Thread(target=release.wait, daemon=True)
        worker.start()
        replacement = Subagent("outer", "p", worker, outer.logdir, None)
        with _subagents_lock:
            _subagents.append(replacement)
        original(runs, reason, **kwargs)

    monkeypatch.setattr(stop, "_cancel_all", publish_then_cancel)
    try:
        stop.stop_subagents_of(outer, "Stopped")
        assert child.status().status == "running"
    finally:
        release.set()


def test_stop_spares_other_turns_and_conversations(tmp_path, monkeypatch):
    """Also in a reply that starts by itself: no user message opens that turn."""
    chat = importlib.import_module("gptme.chat")
    release = threading.Event()
    manager = LogManager(
        [Message("user", "first"), Message("assistant", "ok")],
        logdir=tmp_path / "log",
        lock=False,
    )
    earlier = _add_child(tmp_path, "earlier", release, manager.logdir)
    time.sleep(0.01)
    this_turn: list[Subagent] = []

    def step(log, *args, **kwargs):
        this_turn.append(_add_child(tmp_path, "now", release, manager.logdir))
        this_turn.append(_add_child(tmp_path, "foreign", release, tmp_path / "other"))
        raise KeyboardInterrupt
        yield

    monkeypatch.setattr(chat, "step", step)
    try:
        assert chat._process_message_conversation(
            manager, False, "markdown", "mock/echo"
        )
        now, foreign = this_turn
        assert now.status().status == "cancelled"
        assert earlier.status().status == "running"
        assert foreign.status().status == "running"
    finally:
        release.set()


@pytest.mark.parametrize("ctrl_c", [False, True])
def test_a_decline_spares_the_subagents_unless_ctrl_c_came_with_it(
    tmp_path, monkeypatch, ctrl_c
):
    """A step that declines one call and consumes Ctrl+C ends the turn's sub-agents."""
    chat = importlib.import_module("gptme.chat")
    release = threading.Event()
    manager = LogManager(
        [Message("user", "go"), Message("assistant", "calling tools")],
        logdir=tmp_path / "log",
        lock=False,
    )
    started: list[Subagent] = []

    def step(log, *args, **kwargs):
        started.append(_add_child(tmp_path, "now", release, manager.logdir))
        yield Message("system", chat.DECLINED_CONTENT)
        if ctrl_c:
            yield Message(
                "system", chat.INTERRUPT_CONTENT, metadata={"interrupt_marker": True}
            )

    monkeypatch.setattr(chat, "step", step)
    try:
        chat._process_message_conversation(manager, False, "markdown", "mock/echo")
        assert started[0].status().status == ("cancelled" if ctrl_c else "running")
    finally:
        release.set()


def test_steering_and_hook_prompts_do_not_start_a_turn():
    from gptme.tools.subagent.stop import last_prompt_at

    prompt = Message("user", "delegate it")
    messages = [
        prompt,
        Message("assistant", "ok"),
        Message("user", "nudge", metadata={"harness_nudge": True}),
        Message("user", "steer", metadata={"steer": True}),
    ]
    assert last_prompt_at(messages) == prompt.timestamp.timestamp()


@pytest.mark.parametrize("woken", [False, True])
def test_server_stop_while_generating_on_another_branch(client, tmp_path, woken):
    """Nothing pending or running: only the reservation names the branch."""
    from gptme.server.session_models import SessionManager

    url = f"/api/v2/conversations/test-stop-branch-{time.time_ns()}"
    response = client.put(
        url,
        json={
            "prompt": "none",
            "config": {"chat": {"model": "mock/echo"}},
            "messages": [{"role": "user", "content": "delegate it"}],
        },
    )
    body = {"session_id": response.get_json()["session_id"]}
    session = SessionManager.get_session(body["session_id"])
    assert session is not None
    logdir = LogManager.load(url.rsplit("/", 1)[1], lock=False).logdir
    (logdir / "branches").mkdir(exist_ok=True)
    (logdir / "branches" / "other.jsonl").write_bytes(
        (logdir / "conversation.jsonl").read_bytes()
    )
    release = threading.Event()
    child = _add_child(tmp_path, "b", release, logdir, parent_branch="other")
    session.generating = True
    session.generating_branch = "other"
    if woken:  # by background work, after the child had been started
        session.woken_at = time.time()
    try:
        assert client.post(f"{url}/interrupt", json=body).status_code == 200
        stopped = _wait_for(lambda: child.status().status == "cancelled", 2)
        assert stopped is not woken
    finally:
        release.set()


def test_server_stop_dates_each_branch_by_its_own_session(client, tmp_path):
    """A session that woke later on another branch does not move this cutoff."""
    from gptme.server.session_models import SessionManager

    url = f"/api/v2/conversations/test-stop-two-sessions-{time.time_ns()}"
    response = client.put(
        url,
        json={
            "prompt": "none",
            "config": {"chat": {"model": "mock/echo"}},
            "messages": [{"role": "user", "content": "delegate it"}],
        },
    )
    body = {"session_id": response.get_json()["session_id"]}
    session = SessionManager.get_session(body["session_id"])
    assert session is not None
    conversation_id = url.rsplit("/", 1)[1]
    logdir = LogManager.load(conversation_id, lock=False).logdir
    (logdir / "branches").mkdir(exist_ok=True)
    (logdir / "branches" / "other.jsonl").write_bytes(
        (logdir / "conversation.jsonl").read_bytes()
    )
    release = threading.Event()
    child = _add_child(tmp_path, "b", release, logdir, parent_branch="other")
    session.generating = True
    session.generating_branch = "other"
    session.woken_at = child.started_at - 1  # before the child started
    sibling = SessionManager.create_session(conversation_id)
    sibling.generating = True
    sibling.generating_branch = "main"
    sibling.woken_at = child.started_at + 60  # a later wake on another branch
    try:
        assert client.post(f"{url}/interrupt", json=body).status_code == 200
        assert _wait_for(lambda: child.status().status == "cancelled", 5)
    finally:
        release.set()


def test_cancel_reaches_a_subprocess_that_is_just_starting(tmp_path):
    """The launcher reads the event under the lock when it publishes the process."""
    release = threading.Event()
    child = _add_child(
        tmp_path, "starting", release, tmp_path, execution_mode="subprocess"
    )
    try:
        with child._cancel_lock:
            canceller = threading.Thread(target=api._cancel_run, args=(child,))
            canceller.start()
            canceller.join(0.3)
            assert canceller.is_alive(), "it decided without the launcher's lock"
        canceller.join(5)
        assert child.cancel_event.is_set()
        assert child.status().status == "cancelled"
    finally:
        release.set()


def test_a_process_published_after_the_cancel_is_ended(tmp_path):
    """Launch and continuation publish through the same function."""
    import subprocess

    release = threading.Event()
    child = _add_child(
        tmp_path, "launching", release, tmp_path, execution_mode="subprocess"
    )
    with subprocess.Popen(["sleep", "30"], start_new_session=True) as process:
        try:
            api._cancel_run(child)
            api._publish_process(child, process)
            assert process.wait(5) != 0
        finally:
            process.kill()
            release.set()


def test_cancel_waits_for_a_launching_process_to_be_ended(tmp_path):
    """A headless Stop returns only once the process it caught mid-launch is gone."""
    import subprocess

    release = threading.Event()
    child = _add_child(
        tmp_path, "launching2", release, tmp_path, execution_mode="subprocess"
    )
    object.__setattr__(child, "_launch_ready", threading.Event())
    with subprocess.Popen(["sleep", "30"], start_new_session=True) as process:
        try:
            canceller = threading.Thread(target=api._cancel_run, args=(child,))
            canceller.start()
            assert _wait_for(child.cancel_event.is_set, 5)
            canceller.join(0.3)
            assert canceller.is_alive(), "returned before the launcher ended it"
            api._publish_process(child, process, child._launch_ready)
            canceller.join(10)
            assert not canceller.is_alive()
            assert process.poll() is not None
        finally:
            process.kill()
            release.set()


def test_max_time_ends_a_process_that_was_still_launching(tmp_path, monkeypatch):
    """The watchdog fires before there is a process; the late one must not run on."""
    import subprocess

    from gptme.tools.subagent import execution

    processes: list[subprocess.Popen] = []
    notices: list[str] = []

    def slow_launch(**kwargs):
        assert _wait_for(lambda: child_status() == "timeout", 10)
        processes.append(subprocess.Popen(["sleep", "30"], start_new_session=True))
        return processes[0]

    def child_status() -> str | None:
        with _subagents_lock:
            child = next((s for s in _subagents if s.agent_id == "late"), None)
        return child.status().status if child else None

    monkeypatch.setattr(
        importlib.import_module("gptme.cli.main"),
        "get_logdir",
        lambda name: tmp_path / name,
    )
    monkeypatch.setattr(execution, "_run_subagent_subprocess", slow_launch)

    def notice(_id, status, *args, **kwargs):
        notices.append(status)

    # The watchdog uses the name in api, the process monitor the one in execution.
    monkeypatch.setattr(api, "notify_completion", notice)
    monkeypatch.setattr(execution, "notify_completion", notice)
    child = api._spawn_subagent(
        "late", "p", model="mock/echo", use_subprocess=True, max_time=0.2
    )
    assert child is not None
    assert child.thread is not None
    try:
        child.thread.join(10)
        assert not child.thread.is_alive()
        assert processes[0].poll() is not None, "the late process kept running"
        assert child.status().status == "timeout"
        # The watchdog reports after it set the event, maybe after the launcher ended.
        assert _wait_for(lambda: "timeout" in notices, 5)
        assert notices == ["timeout"]
    finally:
        for process in processes:
            process.kill()
            process.wait(5)


def test_max_time_keeps_a_queued_continuation_from_starting(tmp_path, monkeypatch):
    from gptme.tools.subagent import execution

    release = threading.Event()
    release.set()
    finished = _add_child(
        tmp_path,
        "queued",
        release,
        tmp_path,
        execution_mode="subprocess",
        max_time=0.2,
    )
    assert finished.thread is not None
    finished.thread.join(5)
    (finished.logdir / "conversation.jsonl").write_text(
        '{"role":"assistant","content":"done"}\n'
    )
    slot = threading.BoundedSemaphore(1)
    slot.acquire()
    launches: list[object] = []

    def launch(**kwargs):
        launches.append(kwargs)
        raise RuntimeError("must not start")

    monkeypatch.setattr(api, "get_slot_sem", lambda: slot)
    monkeypatch.setattr(execution, "_run_subagent_subprocess", launch)
    api.subagent_continue("queued", "more")
    with _subagents_lock:
        continued = next(s for s in reversed(_subagents) if s.agent_id == "queued")
    assert continued is not finished
    assert continued.thread is not None
    try:
        assert _wait_for(continued.cancel_event.is_set, 5)
    finally:
        slot.release()
    continued.thread.join(5)
    assert not continued.thread.is_alive()
    assert launches == []
    assert continued.status().status == "timeout"


@pytest.mark.parametrize("pipeline_first", [False, True])
def test_stop_and_a_pipeline_cancel_reap_a_process_once(
    tmp_path, monkeypatch, pipeline_first
):
    """Two reaps would signal the process and its shells twice."""
    import subprocess

    from gptme.tools.subagent import execution

    reaps: list[object] = []
    release = threading.Event()
    child = _add_child(
        tmp_path, "piped", release, tmp_path, execution_mode="subprocess"
    )

    def reap(sa, process):
        reaps.append(process)
        if not pipeline_first:
            # The pipeline cancels the same run while Stop is reaping it.
            api._cancel_pipeline_attempt(sa)
        process.kill()
        process.wait(5)
        sa._pipeline_reap_done.set()

    monkeypatch.setattr(execution, "_reap_pipeline_subprocess", reap)
    with subprocess.Popen(["sleep", "30"], start_new_session=True) as process:
        try:
            api._publish_process(child, process)
            if pipeline_first:
                object.__setattr__(child, "_reap_started", True)
                threading.Timer(0.3, reap, args=(child, process)).start()
            api._cancel_run(child)
            assert process.poll() is not None, "returned while the process ran"
            assert reaps == [process]
        finally:
            process.kill()
            release.set()


@pytest.mark.parametrize("shadowed", [False, True])
def test_continuation_stopped_while_launching_ends_its_process(
    tmp_path, monkeypatch, shadowed
):
    """``shadowed``: another run with the same ID sorts first while it launches."""
    from gptme.tools.subagent import execution

    launching, launch = threading.Event(), threading.Event()
    published: list[object] = []

    def slow_launch(**kwargs):
        launching.set()
        if shadowed:
            decoy = Subagent(
                "continued", "p", finished, tmp_path, None, execution_mode="subprocess"
            )
            with _subagents_lock:
                _subagents.insert(0, decoy)
        assert launch.wait(10)
        return "process"

    monkeypatch.setattr(execution, "_run_subagent_subprocess", slow_launch)
    monkeypatch.setattr(execution, "_monitor_subprocess", lambda sa: None)
    monkeypatch.setattr(
        execution,
        "_reap_pipeline_subprocess",
        lambda sa, process: _reaped(published, sa, process),
    )
    logdir = tmp_path / "continued"
    logdir.mkdir()
    LogManager(
        [Message("user", "p"), Message("assistant", "done")], logdir=logdir, lock=False
    ).write()
    finished = threading.Thread(target=lambda: None)
    finished.start()
    finished.join()
    child = Subagent(
        "continued",
        "p",
        finished,
        logdir,
        None,
        execution_mode="subprocess",
        workdir=tmp_path,
    )
    with _subagents_lock:
        _subagents.append(child)
    api.subagent_continue("continued", "go on")
    canceller = threading.Thread(target=api._cancel_run, args=(_run("continued"),))
    try:
        assert launching.wait(10)
        canceller.start()
        canceller.join(0.5)
        # A headless Stop must not return before the process it caught is gone.
        assert canceller.is_alive(), "returned before the launcher ended the process"
    finally:
        launch.set()
    canceller.join(10)
    assert not canceller.is_alive()
    assert published == ["process"]


def test_partial_output_of_a_stopped_cell_is_kept(
    tmp_path: Path, press_ctrl_c: Callable[[], None]
) -> None:
    printed = tmp_path / "printed"

    def stop_once_printed():
        if _wait_for(printed.exists):
            press_ctrl_c()

    threading.Thread(target=stop_once_printed, daemon=True).start()
    code = (
        "import time; from pathlib import Path\n"
        f"print('PARTIAL'); Path({str(printed)!r}).touch(); time.sleep(9)"
    )
    outputs = []
    with pytest.raises(KeyboardInterrupt):
        for message in python_tool.execute_python(code, [], None):
            outputs.append(message.content)  # noqa: PERF401 - keep partial output
    assert len(outputs) == 1
    assert "PARTIAL" in outputs[0]


@pytest.mark.slow
@pytest.mark.asyncio
async def test_tui_ctrl_c_stops_the_subagent(tmp_path, monkeypatch, request):
    pytest.importorskip("textual")
    from gptme.hooks import HookType, register_hook, unregister_hook
    from gptme.tui.app import GptmeApp

    reply, started, finished = _delegate_and_wait(tmp_path)
    replies: list[str] = []
    child_status_at_check: list[str] = []

    def check(manager, **kwargs):
        if manager.logdir == tmp_path / "log":
            # Autocommit must not race a child that is still executing tools.
            child_status_at_check.append(_run("w").status().status)
            yield Message("system", "checked after stopping children")

    register_hook("test.child-stopped-before-check", HookType.TURN_POST, check)
    request.addfinalizer(
        lambda: unregister_hook("test.child-stopped-before-check", HookType.TURN_POST)
    )

    def step(log, *args, **kwargs):
        replies.append(reply)
        msg = Message("assistant", reply if len(replies) == 1 else "It failed.")
        yield msg
        yield from execute_msg(msg, log, kwargs.get("workspace"))

    monkeypatch.setattr("gptme.tui.app.step", step)
    manager = LogManager(
        [Message("system", "prompt")], logdir=tmp_path / "log", lock=False
    )
    app = GptmeApp(manager, workspace=tmp_path, auto_confirm=True)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.query_one("#input").text = "delegate it"  # type: ignore[attr-defined]
        await pilot.press("enter")
        for _ in range(100):
            if started.exists():
                break
            await pilot.pause(0.1)
        assert started.exists(), "the child's command did not start"
        started_at = time.monotonic()
        app.action_interrupt()
        await app.workers.wait_for_complete()
        assert time.monotonic() - started_at < 4
        assert len(replies) == 1, "the turn went on after Ctrl+C"
    assert child_status_at_check == ["cancelled"]
    _assert_child_stopped(started_at, finished)


def test_a_cell_that_raises_keyboard_interrupt_itself_is_an_ordinary_error():
    outputs = list(python_tool.execute_python("raise KeyboardInterrupt", [], None))
    assert "KeyboardInterrupt" in outputs[-1].content


def test_server_step_starts_a_turn(client):
    """Also without a new message, e.g. when the user asks to go on."""
    from gptme.server.session_models import SessionManager

    url = f"/api/v2/conversations/test-stop-step-{time.time_ns()}"
    response = client.put(
        url,
        json={"prompt": "none", "messages": [{"role": "user", "content": "hi"}]},
    )
    body = {"session_id": response.get_json()["session_id"], "model": "mock/echo"}
    before = time.time()
    assert client.post(f"{url}/step", json=body).status_code == 200
    session = SessionManager.get_session(body["session_id"])
    assert session is not None
    assert session.woken_at >= before
    assert _wait_for(lambda: not session.generating)


@pytest.mark.slow
def test_cell_timeout_is_not_a_user_stop(monkeypatch):
    monkeypatch.setenv("GPTME_IPYTHON_TIMEOUT", "0.2")
    outputs = list(python_tool.execute_python("import time; time.sleep(0.5)", [], None))
    assert "Execution timed out after 0.2s" in outputs[-1].content
    assert "Stopped before it finished" not in outputs[-1].content


@pytest.mark.slow
def test_stop_reaps_subprocesses_in_parallel(tmp_path):
    """Stop three SIGTERM-ignoring children before the headless parent exits."""
    import subprocess

    from gptme.tools.subagent.stop import stop_turn_subagents

    manager = LogManager([], logdir=tmp_path / "parent", lock=False)
    release = threading.Event()
    processes = []
    try:
        for index in range(3):
            ready = tmp_path / f"ready-{index}"
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    (
                        "import signal, time; from pathlib import Path; "
                        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                        f"Path({str(ready)!r}).touch(); time.sleep(60)"
                    ),
                ],
                start_new_session=True,
            )
            processes.append(process)
            assert _wait_for(ready.exists, 5)
            child = _add_child(
                tmp_path,
                f"parallel-{index}",
                release,
                manager.logdir,
                execution_mode="subprocess",
                process=process,
            )
            api.persist_subagent_meta(child)
        started = time.monotonic()
        stop_turn_subagents(manager, 0)
        assert all(p.poll() is not None for p in processes), "a child survived Stop"
        assert time.monotonic() - started < 8, "shutdown serialized on the registry"
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
            process.wait(5)
        release.set()


@pytest.mark.slow
def test_server_stop_after_a_compaction_checkpoint(client, tmp_path):
    from gptme.server.session_models import SessionManager

    url = f"/api/v2/conversations/test-stop-checkpoint-{time.time_ns()}"
    response = client.put(
        url,
        json={"prompt": "none", "messages": [{"role": "user", "content": "go"}]},
    )
    body = {"session_id": response.get_json()["session_id"]}
    session = SessionManager.get_session(body["session_id"])
    assert session is not None
    session.generating = True
    session.generating_branch = "main"
    session.woken_at = time.time()
    manager = LogManager.load(url.rsplit("/", 1)[1], lock=False)
    release = threading.Event()
    child = _add_child(tmp_path, "checkpoint-child", release, manager.logdir)
    manager.append(
        Message("user", "checkpoint", metadata={"compaction_checkpoint_view": "main"})
    )
    manager.write()
    try:
        assert client.post(f"{url}/interrupt", json=body).status_code == 200
        assert _wait_for(lambda: child.status().status == "cancelled", 2)
    finally:
        release.set()


@pytest.mark.slow
def test_stop_waits_for_thread_child_process_escalation(tmp_path):
    import subprocess

    from gptme.tools.subagent.stop import stop_turn_subagents
    from gptme.util.interrupt import _hook_popen, stoppable_worker

    manager = LogManager([], logdir=tmp_path / "parent", lock=False)
    ready = tmp_path / "ready"
    processes: list[subprocess.Popen] = []

    def run():
        try:
            with stoppable_worker():
                code = (
                    "import subprocess, sys\n"
                    "subprocess.run([sys.executable, '-c', "
                    + repr(
                        "import signal, time; from pathlib import Path; "
                        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                        f"Path({str(ready)!r}).touch(); time.sleep(60)"
                    )
                    + "])"
                )
                message = Message("assistant", f"```ipython\n{code}\n```")
                list(execute_msg(message, manager.log))
        except KeyboardInterrupt:
            pass

    # Install gptme's own hook first, or it would wrap the patch below and be
    # lost with it, leaving later tests without process tracking.
    _hook_popen()
    # Keep the actual Popen handle so poll() also reaps a killed child.
    real_popen = subprocess.Popen.__init__

    def record(process, *args, **kwargs):
        real_popen(process, *args, **kwargs)
        if threading.current_thread() is worker:
            processes.append(process)

    from contextvars import copy_context
    from unittest.mock import patch

    context = copy_context()
    worker = threading.Thread(target=lambda: context.run(run), daemon=True)
    child_dir = tmp_path / "child"
    child_dir.mkdir()
    child = Subagent(
        "escalate", "p", worker, child_dir, None, parent_logdir=manager.logdir
    )
    with _subagents_lock:
        _subagents.append(child)
    with patch.object(subprocess.Popen, "__init__", record):
        worker.start()
        try:
            assert _wait_for(ready.exists, 5)
            stop_turn_subagents(manager, 0)
            assert processes
            # SIGKILL has been sent; allow the kernel to schedule and reap it.
            # This is shorter than the asynchronous SIGTERM grace period.
            processes[0].wait(timeout=0.1)
            with pytest.raises(ProcessLookupError):
                os.kill(processes[0].pid, 0)
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()
                process.wait(5)
            worker.join(5)


def test_a_tool_run_by_a_tool_leaves_its_caller_stoppable():
    from gptme.util.interrupt import (
        enter_tool_window,
        stop_worker_tool,
        stoppable_worker,
    )

    nested_done = threading.Event()
    stopped = threading.Event()

    def run():
        with stoppable_worker():
            outer = enter_tool_window()
            assert outer is not None
            try:
                inner = enter_tool_window()
                if inner is not None:
                    inner.end()
                nested_done.set()
                _wait_for(lambda: False, 5)
            except KeyboardInterrupt:
                stopped.set()
            finally:
                outer.end()

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    assert nested_done.wait(5)
    stop_worker_tool(worker)
    assert stopped.wait(2)
    worker.join(5)


def test_a_sequential_wait_does_not_use_thread_join():
    """Thread.join() hit by Ctrl+C marks the waited-for thread finished (< 3.13)."""
    from gptme.tools.subagent import execution

    release = threading.Event()
    worker = threading.Thread(target=release.wait, daemon=True)
    worker.start()
    waiter = threading.Thread(target=execution._wait_while_alive, args=(worker,))
    waiter.start()
    waiter.join(0.3)
    assert waiter.is_alive()
    release.set()
    waiter.join(5)
    assert not waiter.is_alive()


def test_planner_executor_stopped_while_launching_ends_its_process(
    tmp_path, monkeypatch
):
    """A planner's subprocess executor publishes its process like any launcher."""
    import gptme.cli.main as cli_main
    import gptme.util.git_worktree as git_worktree
    from gptme.tools.subagent import execution

    launching, launch = threading.Event(), threading.Event()
    reaped: list[object] = []

    def slow_launch(**kwargs):
        launching.set()
        assert launch.wait(10)
        return "process"

    monkeypatch.setattr(cli_main, "get_logdir", lambda name: tmp_path / name)
    monkeypatch.setattr(git_worktree, "get_git_root", lambda ws: tmp_path)
    monkeypatch.setattr(
        git_worktree,
        "create_worktree",
        lambda root, branch_name: tmp_path / branch_name,
    )
    monkeypatch.setattr(execution, "_run_subagent_subprocess", slow_launch)
    monkeypatch.setattr(execution, "_monitor_subprocess", lambda sa: None)
    monkeypatch.setattr(
        execution,
        "_reap_pipeline_subprocess",
        lambda sa, process: _reaped(reaped, sa, process),
    )
    execution._run_planner(
        "plan-stop",
        "ctx",
        [{"id": "t1", "description": "do t1", "role": "verify"}],
        execution_mode="parallel",
    )
    canceller = threading.Thread(target=api._cancel_run, args=(_run("plan-stop-t1"),))
    try:
        assert launching.wait(10)
        canceller.start()
        canceller.join(0.5)
        assert canceller.is_alive(), "returned before the executor's process ended"
    finally:
        launch.set()
    canceller.join(10)
    assert not canceller.is_alive()
    assert reaped == ["process"]


def test_stop_waits_for_a_pipeline_cancel_that_is_still_ending_the_process(tmp_path):
    """The pipeline cached the cancel first; Stop must still wait for the process."""
    import subprocess

    from gptme.tools.subagent.types import ended_now, set_subagent_result_if_absent

    release = threading.Event()
    child = _add_child(
        tmp_path, "pipe-first", release, tmp_path, execution_mode="subprocess"
    )
    with subprocess.Popen(["sleep", "30"], start_new_session=True) as process:
        try:
            object.__setattr__(child, "process", process)
            object.__setattr__(child, "_reap_started", True)
            assert set_subagent_result_if_absent(
                "pipe-first",
                ended_now("cancelled", "pipeline", child.started_at),
                attempt=child,
            )
            canceller = threading.Thread(target=api._cancel_run, args=(child,))
            canceller.start()
            canceller.join(0.5)
            assert canceller.is_alive(), (
                "returned while the pipeline was still ending it"
            )
            child._pipeline_reap_done.set()
            canceller.join(5)
            assert not canceller.is_alive()
        finally:
            process.kill()
            release.set()


def test_stop_waits_for_a_launch_the_pipeline_already_cancelled(tmp_path):
    """The pipeline cached the cancel while the process was still launching."""
    from gptme.tools.subagent.types import ended_now, set_subagent_result_if_absent

    release = threading.Event()
    child = _add_child(
        tmp_path, "pipe-launch", release, tmp_path, execution_mode="subprocess"
    )
    object.__setattr__(child, "_launch_ready", threading.Event())
    child.cancel_event.set()
    assert set_subagent_result_if_absent(
        "pipe-launch",
        ended_now("cancelled", "pipeline", child.started_at),
        attempt=child,
    )
    canceller = threading.Thread(target=api._cancel_run, args=(child,))
    try:
        canceller.start()
        canceller.join(0.5)
        assert canceller.is_alive(), "returned while the launcher had no process ended"
        child._pipeline_reap_done.set()
        canceller.join(5)
        assert not canceller.is_alive()
    finally:
        release.set()
