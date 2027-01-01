"""An ACP conversation must apply a model switch after its first turn.

Regression test for gptme/gptme#6182.
"""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("flask")


def _make_v2_conversation(client, name=None) -> dict:
    import uuid

    convname = name or f"test-acp-{uuid.uuid4().hex[:12]}"
    resp = client.put(
        f"/api/v2/conversations/{convname}",
        json={"prompt": "You are a test assistant."},
    )
    assert resp.status_code == 200
    return {"conversation_id": convname, "session_id": resp.get_json()["session_id"]}


class _Client:
    def __init__(self, workspace, **kwargs: Any) -> None:
        self._on_update = kwargs.get("on_update")
        self.set_model_calls: list[tuple[str, str]] = []
        self.prompts: list[str] = []
        # Ordered ("model", id) / ("prompt", message) events, so the test can
        # tell which model was active when each prompt was sent.
        self.events: list[tuple[str, str]] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return None

    async def new_session(self, cwd=None, **kwargs: Any) -> str:
        return "sess-1"

    async def set_session_model(self, session_id: str, model_id: str) -> None:
        self.set_model_calls.append((session_id, model_id))
        self.events.append(("model", model_id))

    async def prompt(self, session_id, message, max_tokens=None):
        self.prompts.append(message)
        self.events.append(("prompt", message))
        return SimpleNamespace(output=[SimpleNamespace(text=f"echo:{message}")])

    def set_on_update(self, on_update):
        self._on_update = on_update


@pytest.mark.usefixtures("no_step_startup_wait")
def test_acp_step_model_switch_reaches_the_agent(monkeypatch, client):
    import gptme.server.acp_session_runtime as rt_mod
    import gptme.server.session_step as step_mod
    from gptme.server.api_v2_sessions import SessionManager

    created: list[_Client] = []

    def _factory(*a, **kw):
        c = _Client(*a, **kw)
        created.append(c)
        return c

    monkeypatch.setattr(rt_mod, "GptmeAcpClient", _factory)
    monkeypatch.setattr(step_mod, "trigger_hook", lambda *a, **kw: [])

    conv = _make_v2_conversation(client)
    cid, sid = conv["conversation_id"], conv["session_id"]
    session = SessionManager.get_session(sid)
    assert session is not None

    def step(content: str, model: str) -> None:
        before = len([e for e in session.events if e["type"] == "step_complete"])
        assert (
            client.post(
                f"/api/v2/conversations/{cid}",
                json={"role": "user", "content": content},
            ).status_code
            == 200
        )
        resp = client.post(
            f"/api/v2/conversations/{cid}/step",
            json={"session_id": sid, "use_acp": True, "model": model},
        )
        assert resp.status_code == 200, resp.get_json()
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            done = len([e for e in session.events if e["type"] == "step_complete"])
            if done > before and not session.generating:
                return
            time.sleep(0.05)
        raise AssertionError("step did not complete")

    try:
        step("first", "openai/gpt-4o-mini")
        step("second", "openai/gpt-4o")
    finally:
        if session.acp_runtime is not None:
            session.acp_runtime.terminate_subprocess_sync(timeout=1.0)
            session.acp_runtime._stop_loop()

    # The switch was accepted and saved: config says gpt-4o, runtime says gpt-4o.
    cfg = client.get(f"/api/v2/conversations/{cid}/config").get_json()
    assert cfg["chat"]["model"] == "openai/gpt-4o"
    assert session.acp_runtime is not None
    assert session.acp_runtime.model == "openai/gpt-4o"

    # The ACP agent heard about the switch *before* the second prompt was sent,
    # and both prompts ran, so each turn ran on the model its step requested.
    events = [e for c in created for e in c.events]
    assert events == [
        ("model", "openai/gpt-4o-mini"),
        ("prompt", "first"),
        ("model", "openai/gpt-4o"),
        ("prompt", "second"),
    ], events


@pytest.mark.parametrize(
    ("mid_session", "level"), [(True, "WARNING"), (False, "DEBUG")]
)
def test_unsupported_set_session_model_is_visible_only_mid_session(
    caplog, mid_session, level
):
    """A mid-session switch the client cannot apply must not pass silently.

    At session start the agent resolves the model itself; once the session is
    live nothing re-sends it, so the runtime has to say the switch was lost.
    """
    import asyncio
    import logging

    from gptme.server.acp_session_runtime import AcpSessionRuntime

    class _NoSwitch:
        async def set_session_model(self, session_id: str, model_id: str) -> None:
            raise NotImplementedError

    with caplog.at_level(logging.DEBUG, logger="gptme.server.acp_session_runtime"):
        applied = asyncio.run(
            AcpSessionRuntime._apply_session_model(
                _NoSwitch(),  # type: ignore[arg-type]
                "sess-1",
                "openai/gpt-4o",
                mid_session=mid_session,
            )
        )
    levels = {r.levelname for r in caplog.records if "set_session_model" in r.message}
    assert levels == {level}
    assert applied is False


def test_unsupported_start_model_is_not_recorded_as_applied(
    monkeypatch, caplog, tmp_path
):
    """A start-time model the client could not apply must not count as applied.

    Otherwise a later switch back to that model is skipped silently, and the
    agent keeps whatever model it resolved itself.
    """
    import asyncio
    import logging

    import gptme.server.acp_session_runtime as rt_mod
    from gptme.server.acp_session_runtime import AcpSessionRuntime

    class _NoSwitchClient(_Client):
        async def set_session_model(self, session_id: str, model_id: str) -> None:
            self.set_model_calls.append((session_id, model_id))
            raise NotImplementedError

    monkeypatch.setattr(rt_mod, "GptmeAcpClient", _NoSwitchClient)
    runtime = AcpSessionRuntime(workspace=tmp_path, model="openai/gpt-4o")

    async def _run() -> None:
        await runtime.start()
        # Switch away and back; both must be attempted, none skipped.
        for model in ("openai/gpt-4o-mini", "openai/gpt-4o", "openai/gpt-4o"):
            runtime.model = model
            await runtime.prompt("hi")

    try:
        with caplog.at_level(
            logging.WARNING, logger="gptme.server.acp_session_runtime"
        ):
            asyncio.run(_run())
    finally:
        runtime.terminate_subprocess_sync(timeout=1.0)
        runtime._stop_loop()

    assert runtime._session_model is None
    warned = [
        r.getMessage() for r in caplog.records if "set_session_model" in r.getMessage()
    ]
    # One warning per requested model change (-mini, then back to gpt-4o); the
    # repeated gpt-4o turn does not warn again.
    assert len(warned) == 2, warned


def test_refused_model_warns_again_after_returning_to_the_applied_one(
    monkeypatch, caplog, tmp_path
):
    """A: applied at start, B: refused. B -> A -> B must warn for both Bs.

    A stale refused-model memory would skip the second B silently, running that
    turn on A while the caller asked for B.
    """
    import asyncio
    import logging

    import gptme.server.acp_session_runtime as rt_mod
    from gptme.server.acp_session_runtime import AcpSessionRuntime

    class _OnlyGpt4oClient(_Client):
        async def set_session_model(self, session_id: str, model_id: str) -> None:
            self.set_model_calls.append((session_id, model_id))
            if model_id != "openai/gpt-4o":
                raise NotImplementedError

    monkeypatch.setattr(rt_mod, "GptmeAcpClient", _OnlyGpt4oClient)
    runtime = AcpSessionRuntime(workspace=tmp_path, model="openai/gpt-4o")

    async def _run() -> None:
        await runtime.start()
        for model in (
            "openai/gpt-4o-mini",
            "openai/gpt-4o",
            "openai/gpt-4o-mini",
        ):
            runtime.model = model
            await runtime.prompt("hi")

    try:
        with caplog.at_level(
            logging.WARNING, logger="gptme.server.acp_session_runtime"
        ):
            asyncio.run(_run())
    finally:
        runtime.terminate_subprocess_sync(timeout=1.0)
        runtime._stop_loop()

    assert runtime._session_model == "openai/gpt-4o"
    warned = [
        r.getMessage() for r in caplog.records if "set_session_model" in r.getMessage()
    ]
    assert len(warned) == 2, warned
