"""Stop (/interrupt) must end a tool that is already running, not only later ones."""

import sys
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from flask.testing import FlaskClient

from gptme.message import Message
from gptme.server import session_models
from gptme.server.session_models import ToolStopped, run_stoppable, stop_running_tools


def _wait_for(condition, timeout: float = 15) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.05)
    return False


@pytest.mark.skipif(sys.platform == "win32", reason="uses POSIX shell commands")
@pytest.mark.parametrize(
    ("tool", "backend"),
    [("shell", None), ("ipython", "inprocess"), ("ipython", "kernel")],
)
def test_interrupt_stops_running_tool(
    client: FlaskClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tool: str,
    backend: str | None,
):
    from gptme.server.session_models import SessionManager
    from gptme.tools import init_tools
    from gptme.tools import python as python_tool

    if backend == "kernel":
        pytest.importorskip("jupyter_client")
        pytest.importorskip("ipykernel")
    if backend:
        monkeypatch.setattr(python_tool, "_IPYTHON_BACKEND", backend)
    init_tools(["shell", "ipython"])  # both: loaded tools outlive this test
    started, finished = tmp_path / "started", tmp_path / "finished"
    code = {
        "shell": f"echo PARTIAL; touch {started}; sleep 4; touch {finished}",
        "ipython": (
            "import time, pathlib\n"
            "print('PARTIAL')\n"
            f"pathlib.Path({str(started)!r}).touch()\n"
            "for _ in range(40): time.sleep(0.1)\n"
            f"pathlib.Path({str(finished)!r}).touch()"
        ),
    }[tool]
    name = f"test-stop-{tool}-{backend}-{time.time_ns()}"
    url = f"/api/v2/conversations/{name}"
    response = client.put(
        url,
        json={
            "prompt": "none",
            "messages": [
                {"role": "user", "content": "run it"},
                {"role": "assistant", "content": f"```{tool}\n{code}\n```"},
            ],
        },
    )
    assert response.status_code == 200
    session_id = response.get_json()["session_id"]
    session = SessionManager.get_session(session_id)
    assert session is not None
    body = {"session_id": session_id}
    tool_id = client.post(f"{url}/rerun", json=body).get_json()["tool_ids"][0]
    response = client.post(
        f"{url}/tool/confirm", json={**body, "tool_id": tool_id, "action": "confirm"}
    )
    assert response.status_code == 200
    assert _wait_for(started.exists), "tool did not start"
    started_at = time.monotonic()

    assert client.post(f"{url}/interrupt", json=body).status_code == 200

    assert _wait_for(lambda: not session._executing_tools)
    assert time.monotonic() - started_at < 3.5, "tool ran on after the interrupt"
    time.sleep(max(0, 4.5 - (time.monotonic() - started_at)))
    assert not finished.exists()
    assert not session.generating
    log = client.get(url).get_json()["log"]
    assert "PARTIAL" in log[-1]["content"], "partial output was lost"
    assert not session_models._running_tools


def _run_in_thread(messages, conversation_id="conv", stopped=frozenset()):
    result: list = []

    def target():
        try:
            result.append(run_stoppable(conversation_id, messages, set(stopped), "t"))
        except BaseException as e:
            result.append(e)

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    return thread, result


def test_stop_only_reaches_its_own_conversation():
    release = threading.Event()

    def messages():
        yield Message("system", "first")
        while not release.wait(0.02):
            pass
        yield Message("system", "second")

    stopped, stopped_result = _run_in_thread(messages(), "a")
    other, other_result = _run_in_thread(messages(), "b")
    assert _wait_for(lambda: len(session_models._running_tools) == 2)
    time.sleep(0.1)
    stop_running_tools("a")
    stopped.join(5)
    release.set()
    other.join(5)

    outputs, was_stopped = stopped_result[0]
    assert was_stopped
    assert [m.content for m in outputs] == ["first"]
    outputs, was_stopped = other_result[0]
    assert not was_stopped
    assert [m.content for m in outputs] == ["first", "second"]


def test_tool_stopped_before_it_starts_does_not_run():
    ran = []

    def messages():
        ran.append(True)
        yield Message("system", "ran")

    thread, result = _run_in_thread(messages(), stopped={"t"})
    thread.join(5)
    assert isinstance(result[0], ToolStopped)
    assert not ran
    assert not session_models._running_tools


def test_stop_marks_tools_that_have_not_registered_yet(client: FlaskClient):
    """Even if the interrupt could not close the call in the log."""
    from gptme.server.session_models import SessionManager

    name = f"test-stop-early-{time.time_ns()}"
    response = client.put(
        f"/api/v2/conversations/{name}", json={"prompt": "none", "messages": []}
    )
    session = SessionManager.get_session(response.get_json()["session_id"])
    assert session is not None
    session._executing_tools.add("claimed")
    try:
        stop_running_tools(name)
        assert session._stopped_tools == {"claimed"}
        assert not session._revoked_tools
    finally:
        session._executing_tools.clear()


def test_stop_racing_with_completion_never_escapes():
    """The raise may land at any point, including while the worker cleans up."""
    for _ in range(300):
        thread, result = _run_in_thread(iter([Message("system", "done")]), "race")
        stop_running_tools("race")
        thread.join(5)
        assert not thread.is_alive()
        assert isinstance(result[0], ToolStopped | tuple), result
    assert not session_models._running_tools
