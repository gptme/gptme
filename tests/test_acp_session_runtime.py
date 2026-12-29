"""Tests for ACP server session runtime wrapper and server-side integration."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import json
import sys
import threading
import time
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal, cast

import pytest
from pydantic import BaseModel

pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

if TYPE_CHECKING:
    from pathlib import Path

    from flask.testing import FlaskClient


def _run(coro: Any) -> Any:
    return asyncio.run(coro)


@pytest.fixture(autouse=True)
def _stop_acp_runtime_loops(monkeypatch):
    """Stop the dedicated event-loop thread of every runtime a test creates.

    Many tests never close their runtime; without this each would leak an
    ``acp-runtime-loop`` daemon thread, and a runtime whose test failed before
    its ``finally`` would also leave a real ACP subprocess running.
    """
    from gptme.server.acp_session_runtime import AcpSessionRuntime

    runtimes: list[AcpSessionRuntime] = []
    orig_init = AcpSessionRuntime.__init__

    def _tracking_init(self, *args: Any, **kwargs: Any) -> None:
        orig_init(self, *args, **kwargs)
        runtimes.append(self)

    monkeypatch.setattr(AcpSessionRuntime, "__init__", _tracking_init)
    yield
    for rt in runtimes:
        # terminate_subprocess_sync closes the client (when the loop is still
        # alive) and stops the loop, so a subprocess started by a test that
        # failed early does not outlive the suite.
        try:
            rt.terminate_subprocess_sync(timeout=1.0)
        except Exception:
            pass
        finally:
            # terminate_subprocess_sync returns early when there is no client,
            # so always stop the loop explicitly.
            rt._stop_loop()


class _DummyBlock:
    def __init__(self, text: str):
        self.text = text


class _DummyClient:
    def __init__(self, workspace: Path, **kwargs: Any) -> None:
        self.workspace = workspace
        self.kwargs = kwargs
        self.started = False
        self.closed = False
        self.prompt_calls: list[tuple[str, str]] = []
        self.prompt_max_tokens: list[int | None] = []
        self.set_model_calls: list[tuple[str, str]] = []
        self._on_update = kwargs.get("on_update")

    async def __aenter__(self):
        self.started = True
        return self

    async def __aexit__(self, exc_type, exc, tb):
        self.closed = True

    async def new_session(self, cwd: str | Path | None = None, **kwargs: Any) -> str:
        return "sess-test"

    async def prompt(
        self, session_id: str, message: str, max_tokens: int | None = None
    ):
        self.prompt_calls.append((session_id, message))
        self.prompt_max_tokens.append(max_tokens)
        if self._on_update is not None:
            await self._on_update(session_id, {"text": "hello world"})
        return SimpleNamespace(output=[_DummyBlock("hello"), _DummyBlock(" world")])

    async def set_session_model(self, session_id: str, model_id: str) -> None:
        self.set_model_calls.append((session_id, model_id))

    def set_on_update(self, on_update):
        self._on_update = on_update


@pytest.mark.parametrize(
    ("resp", "expected"),
    [
        ({"output": [{"text": "abc"}, {"text": "123"}]}, "abc123"),
        (SimpleNamespace(output=[_DummyBlock("a"), _DummyBlock("b")]), "ab"),
        ({"text": "fallback"}, "fallback"),
        (SimpleNamespace(text="fallback2"), "fallback2"),
        ({"output": [{"no_text": True}]}, ""),
    ],
)
def test_extract_text_from_prompt_response(resp, expected):
    from gptme.server.acp_session_runtime import extract_text_from_prompt_response

    assert extract_text_from_prompt_response(resp) == expected


def test_runtime_lifecycle_and_prompt(monkeypatch, tmp_path):
    import gptme.server.acp_session_runtime as mod

    created: list[_DummyClient] = []

    def _factory(*args, **kwargs):
        c = _DummyClient(*args, **kwargs)
        created.append(c)
        return c

    monkeypatch.setattr(mod, "GptmeAcpClient", _factory)

    runtime = mod.AcpSessionRuntime(workspace=tmp_path)

    # Explicit start + prompt
    _run(runtime.start())
    assert runtime.session_id == "sess-test"
    assert len(created) == 1
    assert created[0].started is True

    text, raw = _run(runtime.prompt("hi there"))
    assert text == "hello world"
    assert created[0].prompt_calls == [("sess-test", "hi there")]
    assert raw is not None

    # Idempotent start should not create additional clients
    _run(runtime.start())
    assert len(created) == 1

    _run(runtime.close())
    assert created[0].closed is True
    assert runtime.session_id is None


class _StreamingOnlyClient(_DummyClient):
    """Mimics the default ACP client: text streams, the response has no text."""

    def __init__(self, workspace: Path, **kwargs: Any) -> None:
        super().__init__(workspace, **kwargs)
        self.during_prompt: Any = None

    async def prompt(
        self, session_id: str, message: str, max_tokens: int | None = None
    ):
        self.prompt_calls.append((session_id, message))
        if self._on_update is not None:
            await self._on_update(session_id, {"text": "hello"})
        if self.during_prompt is not None:
            self.during_prompt()
        if self._on_update is not None:
            await self._on_update(session_id, {"text": " world"})
        return SimpleNamespace(stop_reason="end_turn")


def test_runtime_prompt_returns_streamed_text_when_response_has_none(
    monkeypatch, tmp_path
):
    """The default ACP client returns only ``stop_reason``; the reply arrives
    as streaming updates, so ``prompt()`` must return what was streamed."""
    import gptme.server.acp_session_runtime as mod

    created: list[_StreamingOnlyClient] = []

    def _factory(*args, **kwargs):
        c = _StreamingOnlyClient(*args, **kwargs)
        created.append(c)
        return c

    monkeypatch.setattr(mod, "GptmeAcpClient", _factory)
    runtime = mod.AcpSessionRuntime(workspace=tmp_path)

    text, raw = _run(runtime.prompt("hi there"))
    assert text == "hello world"
    assert raw.stop_reason == "end_turn"


class _TextBlock(BaseModel):  # shape of acp.schema.TextContentBlock
    type: Literal["text"] = "text"
    text: str


class _AgentMessageChunk(BaseModel):  # shape of acp.schema.AgentMessageChunk
    session_update: Literal["agent_message_chunk"] = "agent_message_chunk"
    content: _TextBlock


@pytest.mark.parametrize(
    "update",
    [
        # What GptmeAcpClient delivers for gptme's own agent
        # (``update_agent_message(text_block(...))``): one content block object.
        _AgentMessageChunk(content=_TextBlock(text="hello")),
        # The same update as plain JSON.
        {
            "sessionUpdate": "agent_message_chunk",
            "content": {"type": "text", "text": "hello"},
        },
    ],
    ids=["object", "dict"],
)
def test_iter_text_reads_single_content_block(update):
    from gptme.server.acp_session_runtime import iter_text_from_acp_update

    assert list(iter_text_from_acp_update(update)) == ["hello"]


@pytest.mark.parametrize(
    "update",
    [
        _AgentMessageChunk.model_construct(
            session_update="agent_thought_chunk", content=_TextBlock(text="hmm")
        ),
        {
            "sessionUpdate": "user_message_chunk",
            "content": {"type": "text", "text": "hi"},
        },
        {
            "session_update": "agent_thought_chunk",  # model_dump() without by_alias
            "content": {"type": "text", "text": "private thought"},
        },
    ],
    ids=["thought-object", "user-dict", "thought-dict-snake-case"],
)
def test_iter_text_skips_non_reply_chunks(update):
    from gptme.server.acp_session_runtime import iter_text_from_acp_update

    assert list(iter_text_from_acp_update(update)) == []


def test_iter_text_reads_real_acp_agent_message_chunk():
    schema = pytest.importorskip("acp.schema")
    from gptme.server.acp_session_runtime import iter_text_from_acp_update

    update = schema.AgentMessageChunk(
        session_update="agent_message_chunk",
        content=schema.TextContentBlock(type="text", text="hello"),
    )
    assert list(iter_text_from_acp_update(update)) == ["hello"]


def test_runtime_prompt_returns_agent_message_chunk_text(monkeypatch, tmp_path):
    """A reply streamed as AgentMessageChunk objects must not be saved empty."""
    import gptme.server.acp_session_runtime as mod

    class _ChunkClient(_StreamingOnlyClient):
        async def prompt(self, session_id, message, max_tokens=None):
            assert self._on_update is not None
            await self._on_update(
                session_id, _AgentMessageChunk(content=_TextBlock(text="REPLY"))
            )
            return SimpleNamespace(stop_reason="end_turn")

    monkeypatch.setattr(mod, "GptmeAcpClient", _ChunkClient)
    runtime = mod.AcpSessionRuntime(workspace=tmp_path)

    text, _ = _run(runtime.prompt("hi"))
    assert text == "REPLY"


def test_runtime_prompt_text_survives_callback_replacement(monkeypatch, tmp_path):
    """A replacement step swaps ``on_update`` mid-prompt; the interrupted
    prompt still returns its full text, but its tail is not forwarded to the
    new callback, where it would read as the replacement's own progress."""
    import gptme.server.acp_session_runtime as mod

    created: list[_StreamingOnlyClient] = []
    forwarded: list[str] = []
    replacement_calls: list[str] = []

    def _factory(*args, **kwargs):
        c = _StreamingOnlyClient(*args, **kwargs)
        created.append(c)
        return c

    async def first_callback(_session_id: str, update: Any) -> None:
        forwarded.append(update["text"])

    async def replacement_callback(_session_id: str, update: Any) -> None:
        replacement_calls.append(update["text"])

    monkeypatch.setattr(mod, "GptmeAcpClient", _factory)
    runtime = mod.AcpSessionRuntime(workspace=tmp_path, on_update=first_callback)
    _run(runtime.start())
    created[0].during_prompt = lambda: runtime.set_on_update(replacement_callback)

    text, _raw = _run(runtime.prompt("hi there"))
    assert text == "hello world"
    # The pre-replacement update reached the original callback; the rest stays
    # in the prompt's own buffer and never reaches the replacement.
    assert forwarded == ["hello"]
    assert replacement_calls == []


class _OverlappedClient(_DummyClient):
    """An agent still answering an interrupted prompt while the replacement
    step sends its own: q0 streams, blocks, then streams its tail."""

    def __init__(self, workspace: Path, **kwargs: Any) -> None:
        super().__init__(workspace, **kwargs)
        self.q0_started = threading.Event()
        self.release_q0 = threading.Event()

    async def prompt(
        self, session_id: str, message: str, max_tokens: int | None = None
    ):
        self.prompt_calls.append((session_id, message))
        assert self._on_update is not None
        if message == "q0":
            await self._on_update(session_id, {"text": "head "})
            self.q0_started.set()
            # Wait off the loop: the replacement must be free to run meanwhile.
            assert await asyncio.to_thread(self.release_q0.wait, 5)
            await self._on_update(session_id, {"text": "tail"})
        else:
            await self._on_update(session_id, {"text": "one"})
        return SimpleNamespace(stop_reason="end_turn")


def test_runtime_serializes_concurrent_prompts(monkeypatch, tmp_path):
    """A replacement step can call prompt() while the interrupted prompt is
    still awaiting. ACP session updates carry no prompt id, so the runtime
    must serialize prompts: the replacement's reply may never contain the
    interrupted prompt's tail, and the interrupted prompt keeps its own."""
    import gptme.server.acp_session_runtime as mod

    created: list[_OverlappedClient] = []

    def _factory(*args, **kwargs):
        c = _OverlappedClient(*args, **kwargs)
        created.append(c)
        return c

    monkeypatch.setattr(mod, "GptmeAcpClient", _factory)
    runtime = mod.AcpSessionRuntime(workspace=tmp_path)
    _run(runtime.start())

    loop = runtime._ensure_loop()
    f0 = asyncio.run_coroutine_threadsafe(runtime.prompt("q0"), loop)
    assert created[0].q0_started.wait(timeout=5)
    f1 = asyncio.run_coroutine_threadsafe(runtime.prompt("q1"), loop)
    done, _ = concurrent.futures.wait([f1], timeout=0.5)
    assert not done, "replacement prompt returned while q0 still in flight"

    created[0].release_q0.set()
    text0, _raw0 = f0.result(timeout=5)
    text1, _raw1 = f1.result(timeout=5)
    assert text0 == "head tail"
    assert text1 == "one"
    # The replacement was not even sent until the interrupted prompt returned.
    assert [m for _, m in created[0].prompt_calls] == ["q0", "q1"]


class _QuietStartClient(_OverlappedClient):
    """Like ``_OverlappedClient``, but q0 streams nothing before it blocks."""

    async def prompt(
        self, session_id: str, message: str, max_tokens: int | None = None
    ):
        self.prompt_calls.append((session_id, message))
        assert self._on_update is not None
        self.q0_started.set()
        assert await asyncio.to_thread(self.release_q0.wait, 5)
        await self._on_update(session_id, {"text": "late"})
        return SimpleNamespace(stop_reason="end_turn")


def test_runtime_cancelled_waiter_keeps_running_prompt_buffer(monkeypatch, tmp_path):
    """Cancelling a prompt still waiting for the lock must not remove the
    running prompt's buffer, even while both buffers are still empty."""
    import gptme.server.acp_session_runtime as mod

    created: list[_QuietStartClient] = []

    def _factory(*args, **kwargs):
        c = _QuietStartClient(*args, **kwargs)
        created.append(c)
        return c

    monkeypatch.setattr(mod, "GptmeAcpClient", _factory)
    runtime = mod.AcpSessionRuntime(workspace=tmp_path)
    _run(runtime.start())

    loop = runtime._ensure_loop()
    f0 = asyncio.run_coroutine_threadsafe(runtime.prompt("q0"), loop)
    assert created[0].q0_started.wait(timeout=5)
    f1 = asyncio.run_coroutine_threadsafe(runtime.prompt("q1"), loop)
    done, _ = concurrent.futures.wait([f1], timeout=0.2)
    assert not done
    f1.cancel()
    with pytest.raises(concurrent.futures.CancelledError):
        f1.result(timeout=5)

    created[0].release_q0.set()
    text0, _raw0 = f0.result(timeout=5)
    assert text0 == "late"
    assert [m for _, m in created[0].prompt_calls] == ["q0"]


def test_runtime_lazy_start_on_prompt(monkeypatch, tmp_path):
    import gptme.server.acp_session_runtime as mod

    created: list[_DummyClient] = []

    def _factory(*args, **kwargs):
        c = _DummyClient(*args, **kwargs)
        created.append(c)
        return c

    monkeypatch.setattr(mod, "GptmeAcpClient", _factory)

    runtime = mod.AcpSessionRuntime(workspace=tmp_path)
    text, _ = _run(runtime.prompt("start lazily"))

    assert text == "hello world"
    assert runtime.session_id == "sess-test"
    assert len(created) == 1


def test_runtime_sets_session_model_on_start(monkeypatch, tmp_path):
    import gptme.server.acp_session_runtime as mod

    created: list[_DummyClient] = []

    def _factory(*args, **kwargs):
        c = _DummyClient(*args, **kwargs)
        created.append(c)
        return c

    monkeypatch.setattr(mod, "GptmeAcpClient", _factory)

    runtime = mod.AcpSessionRuntime(workspace=tmp_path, model="openai/gpt-4o-mini")
    _run(runtime.start())

    assert runtime.session_id == "sess-test"
    assert len(created) == 1
    assert created[0].set_model_calls == [("sess-test", "openai/gpt-4o-mini")]


# ---------------------------------------------------------------------------
# Server-side integration: _acp_step + ConversationSession.use_acp routing
# ---------------------------------------------------------------------------


def _make_v2_conversation(client: FlaskClient, name: str | None = None) -> dict:
    """Create a V2 conversation and return {conversation_id, session_id}."""
    convname = name or f"test-acp-{uuid.uuid4().hex[:12]}"
    resp = client.put(
        f"/api/v2/conversations/{convname}",
        json={"prompt": "You are a test assistant."},
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data is not None
    return {"conversation_id": convname, "session_id": data["session_id"]}


@pytest.mark.parametrize("stop", [False, True])
def test_acp_step_emits_events(
    monkeypatch, client: FlaskClient, tmp_path, stop: bool
) -> None:
    """_acp_step() should emit generation_started + generation_complete events."""
    import gptme.server.acp_session_runtime as rt_mod
    import gptme.server.session_step as sessions_mod

    created: list[_DummyClient] = []

    def _factory(*args, **kwargs):
        c = _DummyClient(*args, **kwargs)
        created.append(c)
        return c

    monkeypatch.setattr(rt_mod, "GptmeAcpClient", _factory)

    from gptme.logmanager import LogManager
    from gptme.server.acp_session_runtime import AcpSessionRuntime
    from gptme.server.api_v2_sessions import ConversationSession, SessionManager

    # Create a conversation via the API so LogManager can find it
    conv = _make_v2_conversation(client)
    conversation_id = conv["conversation_id"]

    # Append a user message via the API
    resp = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "hello from acp test"},
    )
    assert resp.status_code == 200

    # Create a session backed by the dummy ACP runtime
    session = ConversationSession(id="sid-evt", conversation_id=conversation_id)
    session.use_acp = True
    session.acp_runtime = AcpSessionRuntime(workspace=tmp_path)
    with SessionManager._lock:
        SessionManager._sessions["sid-evt"] = session
        SessionManager._conversation_sessions[conversation_id].add("sid-evt")

    turns = []
    names = []
    monkeypatch.setattr(
        sessions_mod, "_try_auto_name_and_notify", lambda *args: names.append(args[-1])
    )
    if stop:
        from gptme.hooks import HookType
        from gptme.tools.complete import SessionCompleteException

        def trigger(kind, *args, **kwargs):
            if kind == HookType.STEP_POST:
                raise SessionCompleteException("done")
            if kind == HookType.TURN_POST:
                turns.append(kind)
            return []

        monkeypatch.setattr(sessions_mod, "get_hooks", lambda kind: [trigger])
        monkeypatch.setattr(sessions_mod, "trigger_hook", trigger)

    try:
        _run(sessions_mod._acp_step(conversation_id, session, tmp_path))

        event_types = [e["type"] for e in session.events]
        assert "generation_started" in event_types
        assert event_types.count("generation_complete") == 1
        assert event_types.count("step_complete") == 1
        assert event_types.index("generation_complete") < event_types.index(
            "step_complete"
        )
        assert "error" not in event_types and session.last_error is None
        if stop:
            assert turns == [HookType.TURN_POST]
            assert names == [conversation_id]

        # The ACP runtime should have been called with the user message
        assert len(created) == 1
        assert created[0].prompt_calls == [("sess-test", "hello from acp test")]

        # Assistant message should have been persisted
        manager = LogManager.load(conversation_id)
        assistant_msgs = [m for m in manager.log.messages if m.role == "assistant"]
        assert len(assistant_msgs) == 1
        assert assistant_msgs[0].content == "hello world"
    finally:
        with SessionManager._lock:
            SessionManager._sessions.pop("sid-evt", None)
            SessionManager._conversation_sessions[conversation_id].discard("sid-evt")


def test_use_acp_step_rejects_non_boolean_flag(client: FlaskClient):
    """/step should reject non-boolean use_acp values with 400."""
    conv = _make_v2_conversation(client)
    conversation_id = conv["conversation_id"]
    session_id = conv["session_id"]

    # Send a user message first
    resp = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "hello"},
    )
    assert resp.status_code == 200

    # Non-boolean use_acp should fail validation
    resp = client.post(
        f"/api/v2/conversations/{conversation_id}/step",
        json={"session_id": session_id, "use_acp": "false"},
    )
    assert resp.status_code == 400

    data = resp.get_json()
    assert data is not None
    assert data.get("error") == "Invalid 'use_acp' value"


def test_step_rejects_invalid_auto_confirm_type(client: FlaskClient):
    """/step should reject non-bool/non-int auto_confirm values with 400."""
    conv = _make_v2_conversation(client)
    conversation_id = conv["conversation_id"]
    session_id = conv["session_id"]

    # Send a user message first
    resp = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "hello"},
    )
    assert resp.status_code == 200

    # Non-bool/non-int auto_confirm should fail validation
    resp = client.post(
        f"/api/v2/conversations/{conversation_id}/step",
        json={"session_id": session_id, "auto_confirm": "true"},
    )
    assert resp.status_code == 400

    data = resp.get_json()
    assert data is not None
    assert data.get("error") == "Invalid 'auto_confirm' value"


@pytest.mark.timeout(10)
def test_use_acp_flag_in_step_request(monkeypatch, client: FlaskClient, tmp_path):
    """Posting use_acp=True to /step should create an ACP runtime and route through it."""
    import gptme.server.acp_session_runtime as rt_mod

    created: list[_DummyClient] = []

    def _factory(*args, **kwargs):
        c = _DummyClient(*args, **kwargs)
        created.append(c)
        return c

    monkeypatch.setattr(rt_mod, "GptmeAcpClient", _factory)

    conv = _make_v2_conversation(client)
    conversation_id = conv["conversation_id"]
    session_id = conv["session_id"]

    # Send a user message first
    resp = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "hi from step test"},
    )
    assert resp.status_code == 200

    # Trigger a step with use_acp=True
    resp = client.post(
        f"/api/v2/conversations/{conversation_id}/step",
        json={"session_id": session_id, "use_acp": True},
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data is not None
    assert data.get("status") == "ok"

    # Verify the session now has use_acp=True and an ACP runtime attached
    from gptme.server.api_v2_sessions import SessionManager

    sess = SessionManager.get_session(session_id)
    assert sess is not None
    assert sess.use_acp is True
    assert sess.acp_runtime is not None


def test_use_acp_step_forwards_model_to_runtime(
    monkeypatch, client: FlaskClient, tmp_path
):
    """When ACP mode is active, /step should update runtime model from request."""
    import gptme.server.acp_session_runtime as rt_mod

    created: list[_DummyClient] = []

    def _factory(*args, **kwargs):
        c = _DummyClient(*args, **kwargs)
        created.append(c)
        return c

    monkeypatch.setattr(rt_mod, "GptmeAcpClient", _factory)

    conv = _make_v2_conversation(client)
    conversation_id = conv["conversation_id"]
    session_id = conv["session_id"]

    resp = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "model me"},
    )
    assert resp.status_code == 200

    # First call enables ACP and sets model from request
    resp = client.post(
        f"/api/v2/conversations/{conversation_id}/step",
        json={
            "session_id": session_id,
            "use_acp": True,
            "model": "openai/gpt-4o-mini",
        },
    )
    assert resp.status_code == 200

    from gptme.server.api_v2_sessions import SessionManager

    sess = SessionManager.get_session(session_id)
    assert sess is not None
    assert sess.acp_runtime is not None
    assert sess.acp_runtime.model == "openai/gpt-4o-mini"


def test_use_acp_step_forwards_max_tokens_to_runtime(
    monkeypatch, client: FlaskClient, tmp_path
):
    """ACP steps must forward the request-scoped max_tokens override to prompt()."""
    import gptme.server.acp_session_runtime as rt_mod

    created: list[_DummyClient] = []

    def _factory(*args, **kwargs):
        c = _DummyClient(*args, **kwargs)
        created.append(c)
        return c

    monkeypatch.setattr(rt_mod, "GptmeAcpClient", _factory)

    conv = _make_v2_conversation(client)
    conversation_id = conv["conversation_id"]
    session_id = conv["session_id"]

    resp = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "limit me"},
    )
    assert resp.status_code == 200

    resp = client.post(
        f"/api/v2/conversations/{conversation_id}/step",
        json={
            "session_id": session_id,
            "use_acp": True,
            "max_tokens": 64,
        },
    )
    assert resp.status_code == 200

    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        if created and created[0].prompt_calls:
            break
        time.sleep(0.01)

    assert created, "ACP client was never created"
    assert created[0].prompt_calls, "ACP prompt was never called"
    assert created[0].prompt_max_tokens == [64]


def test_acp_step_rejects_duplicate_without_new_user_message(
    monkeypatch, client: FlaskClient, tmp_path
):
    """Calling ACP /step twice without a new user message should not re-send prompt."""
    import gptme.server.acp_session_runtime as rt_mod
    import gptme.server.session_step as sessions_mod

    created: list[_DummyClient] = []

    def _factory(*args, **kwargs):
        c = _DummyClient(*args, **kwargs)
        created.append(c)
        return c

    monkeypatch.setattr(rt_mod, "GptmeAcpClient", _factory)
    monkeypatch.setattr(sessions_mod, "trigger_hook", lambda *args, **kwargs: [])

    from gptme.server.acp_session_runtime import AcpSessionRuntime
    from gptme.server.api_v2_sessions import ConversationSession, SessionManager

    conv = _make_v2_conversation(client)
    conversation_id = conv["conversation_id"]

    # Add one user message
    resp = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "hello once"},
    )
    assert resp.status_code == 200

    session = ConversationSession(id="sid-dupe", conversation_id=conversation_id)
    session.use_acp = True
    session.acp_runtime = AcpSessionRuntime(workspace=tmp_path)
    with SessionManager._lock:
        SessionManager._sessions["sid-dupe"] = session
        SessionManager._conversation_sessions[conversation_id].add("sid-dupe")

    try:
        # First run consumes pending user message(s)
        _run(sessions_mod._acp_step(conversation_id, session, tmp_path))

        prompt_calls_before = sum(len(c.prompt_calls) for c in created)

        # Second run with no new user message should fail fast and send no prompt
        _run(sessions_mod._acp_step(conversation_id, session, tmp_path))

        prompt_calls_after = sum(len(c.prompt_calls) for c in created)
        assert prompt_calls_after == prompt_calls_before
        # The error is followed by step_complete so strict clients see the release.
        assert session.events[-1]["type"] == "step_complete"
        assert not session.generating
        err = session.events[-2]
        assert err["type"] == "error"
        assert "No new user message" in str(err)
    finally:
        with SessionManager._lock:
            SessionManager._sessions.pop("sid-dupe", None)
            SessionManager._conversation_sessions[conversation_id].discard("sid-dupe")


def test_acp_step_processes_all_pending_user_messages(
    monkeypatch, client: FlaskClient, tmp_path
):
    """ACP step should process all pending user messages in order."""
    import gptme.server.acp_session_runtime as rt_mod
    import gptme.server.session_step as sessions_mod

    created: list[_DummyClient] = []

    def _factory(*args, **kwargs):
        c = _DummyClient(*args, **kwargs)
        created.append(c)
        return c

    monkeypatch.setattr(rt_mod, "GptmeAcpClient", _factory)

    from gptme.server.acp_session_runtime import AcpSessionRuntime
    from gptme.server.api_v2_sessions import ConversationSession, SessionManager

    conv = _make_v2_conversation(client)
    conversation_id = conv["conversation_id"]

    # Two user messages should both be processed in one ACP step call
    for content in ["first question", "second question"]:
        resp = client.post(
            f"/api/v2/conversations/{conversation_id}",
            json={"role": "user", "content": content},
        )
        assert resp.status_code == 200

    session = ConversationSession(id="sid-pending", conversation_id=conversation_id)
    session.use_acp = True
    session.acp_runtime = AcpSessionRuntime(workspace=tmp_path)
    with SessionManager._lock:
        SessionManager._sessions["sid-pending"] = session
        SessionManager._conversation_sessions[conversation_id].add("sid-pending")

    try:
        _run(sessions_mod._acp_step(conversation_id, session, tmp_path))

        all_calls = [call for c in created for call in c.prompt_calls]
        question_calls = [
            call
            for call in all_calls
            if call[1] in {"first question", "second question"}
        ]
        assert question_calls == [
            ("sess-test", "first question"),
            ("sess-test", "second question"),
        ]
        # Cursor should now point at the second user message index
        assert session.acp_last_user_msg_index == 1

        # A second run without a new user message should fail fast
        _run(sessions_mod._acp_step(conversation_id, session, tmp_path))
        assert session.events[-1]["type"] == "step_complete"
        assert session.events[-2]["type"] == "error"
        assert "No new user message" in str(session.events[-2])
    finally:
        with SessionManager._lock:
            SessionManager._sessions.pop("sid-pending", None)
            SessionManager._conversation_sessions[conversation_id].discard(
                "sid-pending"
            )


def test_acp_step_runs_session_start_step_pre_and_turn_post_hooks(
    monkeypatch, client: FlaskClient, tmp_path
):
    """ACP step should preserve key server-side hook semantics."""
    import gptme.server.acp_session_runtime as rt_mod
    import gptme.server.session_step as sessions_mod

    created: list[_DummyClient] = []

    def _factory(*args, **kwargs):
        c = _DummyClient(*args, **kwargs)
        created.append(c)
        return c

    monkeypatch.setattr(rt_mod, "GptmeAcpClient", _factory)

    from gptme.hooks import HookType, current_conversation_id, current_session_id
    from gptme.message import Message
    from gptme.server.acp_session_runtime import AcpSessionRuntime
    from gptme.server.api_v2_sessions import ConversationSession, SessionManager

    hook_contexts: list[tuple[HookType, str | None, str | None]] = []

    def _fake_trigger_hook(hook_type: HookType, **kwargs):
        hook_contexts.append(
            (
                hook_type,
                current_conversation_id.get(),
                current_session_id.get(),
            )
        )
        if hook_type == HookType.SESSION_START:
            return [Message("system", "HOOK_SESSION_START")]
        if hook_type == HookType.STEP_PRE:
            return [Message("system", "HOOK_STEP_PRE")]
        if hook_type == HookType.TURN_POST:
            return [Message("system", "HOOK_TURN_POST")]
        return []

    monkeypatch.setattr(sessions_mod, "trigger_hook", _fake_trigger_hook)

    conv = _make_v2_conversation(client)
    conversation_id = conv["conversation_id"]

    # One user message to trigger one ACP prompt
    resp = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "hello hooks"},
    )
    assert resp.status_code == 200

    session = ConversationSession(id="sid-hooks", conversation_id=conversation_id)
    session.use_acp = True
    session.acp_runtime = AcpSessionRuntime(workspace=tmp_path)
    with SessionManager._lock:
        SessionManager._sessions["sid-hooks"] = session
        SessionManager._conversation_sessions[conversation_id].add("sid-hooks")

    try:
        _run(sessions_mod._acp_step(conversation_id, session, tmp_path))

        assert len(created) == 1
        assert created[0].prompt_calls == [("sess-test", "hello hooks")]

        from gptme.logmanager import LogManager

        manager = LogManager.load(conversation_id)
        contents = [m.content for m in manager.log.messages]
        assert "HOOK_SESSION_START" in contents
        assert "HOOK_STEP_PRE" in contents
        assert "HOOK_TURN_POST" in contents
        assert hook_contexts == [
            (HookType.SESSION_START, conversation_id, "sid-hooks"),
            (HookType.STEP_PRE, conversation_id, "sid-hooks"),
            (HookType.TURN_POST, conversation_id, "sid-hooks"),
        ]
        assert current_conversation_id.get() is None
        assert current_session_id.get() is None
    finally:
        with SessionManager._lock:
            SessionManager._sessions.pop("sid-hooks", None)
            SessionManager._conversation_sessions[conversation_id].discard("sid-hooks")


def test_start_acp_step_thread_propagates_contextvars(monkeypatch, tmp_path):
    import gptme.server.session_step as sessions_mod
    from gptme.hooks import current_conversation_id, current_session_id
    from gptme.server.api_v2_sessions import ConversationSession

    caller_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
        "caller_var", default=None
    )
    seen: dict[str, str | None] = {}
    done = threading.Event()

    async def _fake_acp_step(
        conversation_id: str,
        session,
        workspace,
        step_seq: int | None = None,
        max_tokens: int | None = None,
        **_kwargs: object,
    ) -> None:
        seen["caller_var"] = caller_var.get()
        seen["conversation_id"] = current_conversation_id.get()
        seen["session_id"] = current_session_id.get()
        session.generating = False
        session.generating_since = None
        done.set()

    monkeypatch.setattr(sessions_mod, "_acp_step", _fake_acp_step)

    session = ConversationSession(id="sid-thread", conversation_id="conv-thread")

    token = caller_var.set("copied")
    try:
        sessions_mod._start_acp_step_thread("conv-thread", session, tmp_path)
        assert done.wait(timeout=2), "ACP thread did not complete"
    finally:
        caller_var.reset(token)

    assert seen == {
        "caller_var": "copied",
        "conversation_id": "conv-thread",
        "session_id": "sid-thread",
    }


def test_start_acp_step_thread_does_not_inherit_loaded_agent_files(
    monkeypatch, tmp_path
):
    """gptme/gptme#5982: the ACP worker must not share the request thread's set."""
    import gptme.server.session_step as sessions_mod
    from gptme.prompts import _loaded_agent_files_var
    from gptme.server.api_v2_sessions import ConversationSession

    seen: list[set[str] | None] = []
    done = threading.Event()

    async def _fake_acp_step(conversation_id, session, workspace, **_kwargs):
        seen.append(_loaded_agent_files_var.get())
        session.generating = False
        session.generating_since = None
        done.set()

    monkeypatch.setattr(sessions_mod, "_acp_step", _fake_acp_step)
    session = ConversationSession(id="sid-fresh", conversation_id="conv-fresh")

    token = _loaded_agent_files_var.set({"/conversation-a/AGENTS.md"})
    try:
        sessions_mod._start_acp_step_thread("conv-fresh", session, tmp_path)
        assert done.wait(timeout=2), "ACP thread did not complete"
    finally:
        _loaded_agent_files_var.reset(token)

    assert seen == [None]


def test_iter_text_from_acp_update_shapes():
    import gptme.server.session_step as sessions_mod

    assert list(sessions_mod._iter_text_from_acp_update("abc")) == ["abc"]
    assert list(sessions_mod._iter_text_from_acp_update({"text": "abc"})) == ["abc"]
    assert list(
        sessions_mod._iter_text_from_acp_update(
            {"message": {"content": [{"text": "a"}, {"text": "b"}]}}
        )
    ) == ["a", "b"]
    assert list(
        sessions_mod._iter_text_from_acp_update({"content": [{"text": "x"}]})
    ) == ["x"]


def test_acp_step_bridges_generation_progress_events(
    monkeypatch, client: FlaskClient, tmp_path
):
    """ACP session_update text should be bridged to generation_progress SSE events."""
    import gptme.server.acp_session_runtime as rt_mod
    import gptme.server.session_step as sessions_mod

    created: list[_DummyClient] = []

    def _factory(*args, **kwargs):
        c = _DummyClient(*args, **kwargs)
        created.append(c)
        return c

    monkeypatch.setattr(rt_mod, "GptmeAcpClient", _factory)

    from gptme.server.acp_session_runtime import AcpSessionRuntime
    from gptme.server.api_v2_sessions import ConversationSession, SessionManager

    conv = _make_v2_conversation(client)
    conversation_id = conv["conversation_id"]

    resp = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "hello stream bridge"},
    )
    assert resp.status_code == 200

    session = ConversationSession(id="sid-stream", conversation_id=conversation_id)
    session.use_acp = True
    session.acp_runtime = AcpSessionRuntime(workspace=tmp_path)
    with SessionManager._lock:
        SessionManager._sessions["sid-stream"] = session
        SessionManager._conversation_sessions[conversation_id].add("sid-stream")

    try:
        _run(sessions_mod._acp_step(conversation_id, session, tmp_path))

        progress_tokens: list[str] = []
        for event in session.events:
            if event.get("type") != "generation_progress":
                continue
            token = cast(dict[str, Any], event).get("token")
            if isinstance(token, str):
                progress_tokens.append(token)

        assert "".join(progress_tokens) == "hello world"
        # Each SSE token should be a complete text chunk, not individual characters.
        # The dummy client sends one {"text": "hello world"} update, so we expect
        # exactly one progress token — not 11 single-character tokens.
        assert progress_tokens == ["hello world"], (
            f"Expected chunk-level tokens, got character-level: {progress_tokens}"
        )

        completion_events = [
            e for e in session.events if e.get("type") == "generation_complete"
        ]
        assert completion_events
        completion = cast(dict[str, Any], completion_events[-1])
        message_dict = cast(dict[str, Any], completion["message"])
        final_content = message_dict["content"]
        if isinstance(final_content, list):
            final_text = "".join(
                block.get("text", "")
                for block in final_content
                if isinstance(block, dict)
            )
        else:
            final_text = str(final_content)
        assert final_text == "hello world"
    finally:
        with SessionManager._lock:
            SessionManager._sessions.pop("sid-stream", None)
            SessionManager._conversation_sessions[conversation_id].discard("sid-stream")


@pytest.mark.timeout(15)
def test_acp_step_last_error_set_on_failure(monkeypatch, client: FlaskClient, tmp_path):
    """ACP failures should set session.last_error and clear generating."""
    import gptme.server.acp_session_runtime as rt_mod
    from gptme.server.api_v2_sessions import SessionManager

    class _FailingClient(_DummyClient):
        async def prompt(
            self, session_id: str, message: str, max_tokens: int | None = None
        ):
            raise RuntimeError("ACP runtime exploded")

    monkeypatch.setattr(rt_mod, "GptmeAcpClient", _FailingClient)

    conv = _make_v2_conversation(client)
    conversation_id = conv["conversation_id"]
    session_id = conv["session_id"]

    resp = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "trigger acp failure"},
    )
    assert resp.status_code == 200

    resp = client.post(
        f"/api/v2/conversations/{conversation_id}/step",
        json={"session_id": session_id, "use_acp": True},
    )
    assert resp.status_code == 500
    data = resp.get_json()
    assert data is not None
    assert data["status"] == "error"
    assert "ACP runtime exploded" in data["error"]

    deadline = time.time() + 2.0
    while time.time() < deadline:
        sess = SessionManager.get_session(session_id)
        if sess is not None and not sess.generating:
            break
        time.sleep(0.05)

    sess = SessionManager.get_session(session_id)
    assert sess is not None
    assert sess.last_error == "ACP runtime exploded"
    assert not sess.generating


# ---------------------------------------------------------------------------
# GPTME_USE_ACP_DEFAULT config tests
# ---------------------------------------------------------------------------


def test_use_acp_default_env_var_enables_acp(
    monkeypatch, client: FlaskClient, tmp_path
):
    """GPTME_USE_ACP_DEFAULT=true should cause ACP mode by default (no use_acp in request)."""
    import gptme.server.acp_session_runtime as rt_mod

    created: list[_DummyClient] = []

    def _factory(*args, **kwargs):
        c = _DummyClient(*args, **kwargs)
        created.append(c)
        return c

    monkeypatch.setattr(rt_mod, "GptmeAcpClient", _factory)
    monkeypatch.setenv("GPTME_USE_ACP_DEFAULT", "true")

    conv = _make_v2_conversation(client)
    conversation_id = conv["conversation_id"]
    session_id = conv["session_id"]

    # Send a user message
    resp = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "hello default acp"},
    )
    assert resp.status_code == 200

    # Step WITHOUT explicit use_acp — should default to True from env var
    resp = client.post(
        f"/api/v2/conversations/{conversation_id}/step",
        json={"session_id": session_id},
    )
    assert resp.status_code == 200

    from gptme.server.api_v2_sessions import SessionManager

    sess = SessionManager.get_session(session_id)
    assert sess is not None
    assert sess.use_acp is True
    assert sess.acp_runtime is not None


def test_explicit_use_acp_false_overrides_default(
    monkeypatch, client: FlaskClient, tmp_path
):
    """Explicit use_acp=False in request should override GPTME_USE_ACP_DEFAULT=true."""
    monkeypatch.setenv("GPTME_USE_ACP_DEFAULT", "true")

    conv = _make_v2_conversation(client)
    conversation_id = conv["conversation_id"]
    session_id = conv["session_id"]

    # Send a user message
    resp = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "hello override"},
    )
    assert resp.status_code == 200

    # Step with explicit use_acp=False — should NOT enable ACP despite env var
    resp = client.post(
        f"/api/v2/conversations/{conversation_id}/step",
        json={"session_id": session_id, "use_acp": False, "model": "openai/gpt-4o"},
    )
    # May return 500 if no API key (LLM errors are now surfaced).
    # This test verifies use_acp config, not the step response code.
    assert resp.status_code in (200, 500)

    from gptme.server.api_v2_sessions import SessionManager

    sess = SessionManager.get_session(session_id)
    assert sess is not None
    assert sess.use_acp is False


def test_without_env_var_default_remains_false(
    monkeypatch, client: FlaskClient, tmp_path
):
    """Without GPTME_USE_ACP_DEFAULT, use_acp should default to False (non-ACP)."""
    monkeypatch.delenv("GPTME_USE_ACP_DEFAULT", raising=False)
    monkeypatch.delenv("USE_ACP_DEFAULT", raising=False)
    conv = _make_v2_conversation(client)
    conversation_id = conv["conversation_id"]
    session_id = conv["session_id"]

    # Send a user message
    resp = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "hello no env"},
    )
    assert resp.status_code == 200

    # Step without use_acp and no env var — should use non-ACP path
    # Note: may return 500 if no API key is available (LLM error is now surfaced
    # in the HTTP response instead of being swallowed), but that's fine — this test
    # only checks that use_acp defaults to False.
    resp = client.post(
        f"/api/v2/conversations/{conversation_id}/step",
        json={"session_id": session_id, "model": "openai/gpt-4o"},
    )
    assert resp.status_code in (200, 500)

    from gptme.server.api_v2_sessions import SessionManager

    sess = SessionManager.get_session(session_id)
    assert sess is not None
    assert sess.use_acp is False


@pytest.mark.parametrize("hosts", [["docs.python.org"], []])
@pytest.mark.parametrize(
    ("requested", "env_default", "sticky"),
    [
        (True, False, False),
        (True, False, True),
        (None, True, False),
        (None, False, True),
        (False, False, True),
    ],
    ids=[
        "requested",
        "acp-session-requested",
        "server-default",
        "acp-session",
        "acp-session-opt-out",
    ],
)
def test_host_allowlist_never_runs_through_acp(
    monkeypatch, client: FlaskClient, hosts, requested, env_default, sticky
):
    """The ACP subprocess can't see the allowlist, so such a chat must not use it."""
    import gptme.server.acp_session_runtime as rt_mod
    from gptme.config import ChatConfig
    from gptme.dirs import get_logs_dir
    from gptme.server.api_v2_sessions import SessionManager

    created: list[_DummyClient] = []

    def _factory(*args, **kwargs):
        created.append(_DummyClient(*args, **kwargs))
        return created[-1]

    monkeypatch.setattr(rt_mod, "GptmeAcpClient", _factory)
    monkeypatch.setenv("GPTME_USE_ACP_DEFAULT", "true" if env_default else "false")

    conv = _make_v2_conversation(client)
    url = f"/api/v2/conversations/{conv['conversation_id']}"
    resp = client.post(url, json={"role": "user", "content": "hello"})
    assert resp.status_code == 200
    config = ChatConfig.from_logdir(get_logs_dir() / conv["conversation_id"])
    config.allow_hosts = hosts
    config.save()
    session = SessionManager.get_session(conv["session_id"])
    assert session is not None
    closed: list[Any] = []
    if sticky:
        # ACP was in use before the list was set.
        session.use_acp = True
        session.acp_runtime = runtime = cast(Any, SimpleNamespace())
        monkeypatch.setattr(
            "gptme.server.api_v2_sessions.close_acp_runtime_bg", closed.append
        )

    step = {"session_id": conv["session_id"], "model": "openai/gpt-4o"}
    if requested is not None:
        step["use_acp"] = requested
    resp = client.post(f"{url}/step", json=step)

    if requested:
        assert resp.status_code == 403
        assert "host allowlist" in resp.get_json()["error"]
    else:
        # The client didn't insist on ACP: run in the server, which has the list.
        assert resp.status_code in (200, 500)
    assert session.use_acp is False
    assert session.acp_runtime is None
    assert closed == ([runtime] if sticky else [])
    assert not created


# ---------------------------------------------------------------------------
# ACP Health Monitoring Tests
# ---------------------------------------------------------------------------


def test_runtime_is_subprocess_alive(monkeypatch, tmp_path):
    """is_subprocess_alive reports False when no client / dead subprocess."""
    import gptme.server.acp_session_runtime as mod

    runtime = mod.AcpSessionRuntime(workspace=tmp_path)

    # No client yet → not alive
    assert runtime.is_subprocess_alive() is False
    assert runtime.process_pid is None

    # Mock a client with a process that has poll() returning None (alive)
    class _MockProcess:
        pid = 12345

        def poll(self):
            return None  # Still running

    class _MockClient:
        _process = _MockProcess()

    runtime._client = _MockClient()  # type: ignore[assignment]
    assert runtime.is_subprocess_alive() is True
    assert runtime.process_pid == 12345

    # Process died (poll returns exit code)
    class _DeadProcess:
        pid = 12345

        def poll(self) -> int:
            return 1

    class _DeadClient:
        _process = _DeadProcess()

    runtime._client = _DeadClient()  # type: ignore[assignment]
    assert runtime.is_subprocess_alive() is False


def test_health_check_cleans_dead_subprocess(monkeypatch, tmp_path):
    """_run_health_check removes sessions with dead ACP subprocesses."""
    import gptme.server.acp_session_runtime as rt_mod
    from gptme.server.api_v2_sessions import (
        ConversationSession,
        SessionManager,
        _run_health_check,
    )

    # Create a session with a dead ACP runtime
    session = ConversationSession(id="dead-session", conversation_id="conv-dead")
    session.use_acp = True
    runtime = rt_mod.AcpSessionRuntime(workspace=tmp_path)

    # Mock client with dead process
    runtime._client = type(
        "C",
        (),
        {"_process": type("P", (), {"pid": 99, "poll": lambda self: 1})()},
    )()
    session.acp_runtime = runtime

    with SessionManager._lock:
        SessionManager._sessions["dead-session"] = session
        SessionManager._conversation_sessions["conv-dead"].add("dead-session")

    try:
        _run_health_check()

        # Session should have been removed
        assert "dead-session" not in SessionManager._sessions
    finally:
        # Cleanup in case test failed
        with SessionManager._lock:
            SessionManager._sessions.pop("dead-session", None)
            SessionManager._conversation_sessions.pop("conv-dead", None)


def test_health_check_skips_generating_sessions(monkeypatch, tmp_path):
    """_run_health_check should not disturb sessions that are generating."""
    import gptme.server.acp_session_runtime as rt_mod
    from gptme.server.api_v2_sessions import (
        ConversationSession,
        SessionManager,
        _run_health_check,
    )

    session = ConversationSession(id="gen-session", conversation_id="conv-gen")
    session.use_acp = True
    session.generating = True  # Actively generating
    runtime = rt_mod.AcpSessionRuntime(workspace=tmp_path)

    # Even with dead process, should not be cleaned while generating
    runtime._client = type(
        "C",
        (),
        {"_process": type("P", (), {"pid": 88, "poll": lambda self: 1})()},
    )()
    session.acp_runtime = runtime

    with SessionManager._lock:
        SessionManager._sessions["gen-session"] = session
        SessionManager._conversation_sessions["conv-gen"].add("gen-session")

    try:
        _run_health_check()

        # Session should still be present (generating flag protects it)
        assert "gen-session" in SessionManager._sessions
    finally:
        with SessionManager._lock:
            SessionManager._sessions.pop("gen-session", None)
            SessionManager._conversation_sessions.pop("conv-gen", None)


def test_health_monitor_start_stop():
    """start/stop_session_health_monitor should be safe to call."""
    from gptme.server.api_v2_sessions import (
        start_session_health_monitor,
        stop_session_health_monitor,
    )

    # Start with short interval for testing
    start_session_health_monitor(interval=1)
    try:
        # Starting again should be a no-op
        start_session_health_monitor(interval=1)
    finally:
        # Stop should clean up; always run so the thread never leaks on failure
        stop_session_health_monitor()


# ---------------------------------------------------------------------------
# Regression: runtime must survive across per-step asyncio.run loops (#5177)
# ---------------------------------------------------------------------------

_ECHO_AGENT = (
    "import sys\n"
    "for line in sys.stdin:\n"
    "    sys.stdout.write('echo:' + line)\n"
    "    sys.stdout.flush()\n"
)


class _LoopBoundClient:
    """Fake ACP client whose transport is bound to the loop that started it.

    Mirrors ``acp.stdio.spawn_agent_process``: an asyncio subprocess held open
    by an async-generator context manager. Using it from a different (or
    closed) event loop than the one that entered it breaks, like the real one.
    """

    def __init__(self, workspace: Path, **kwargs: Any) -> None:
        self._on_update = kwargs.get("on_update")
        self._ctx: Any = None
        self._process: Any = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self.closed = False

    async def __aenter__(self):
        import sys
        from contextlib import asynccontextmanager

        @asynccontextmanager
        async def _spawn():
            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                "-c",
                _ECHO_AGENT,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
            )
            try:
                yield proc
            finally:
                if proc.returncode is None:
                    proc.terminate()
                    await proc.wait()

        self.loop = asyncio.get_running_loop()
        self._ctx = _spawn()
        self._process = await self._ctx.__aenter__()
        return self

    async def __aexit__(self, exc_type, exc, tb):
        if self._ctx is not None:
            await self._ctx.__aexit__(exc_type, exc, tb)
        self._ctx = None
        self.closed = True

    async def new_session(self, cwd: str | Path | None = None, **kwargs: Any) -> str:
        return "sess-loop"

    async def prompt(
        self, session_id: str, message: str, max_tokens: int | None = None
    ):
        assert asyncio.get_running_loop() is self.loop, "used from foreign loop"
        assert self._process.stdin is not None
        assert self._process.stdout is not None
        self._process.stdin.write(message.replace("\n", " ").encode() + b"\n")
        await self._process.stdin.drain()
        line = await asyncio.wait_for(self._process.stdout.readline(), 10)
        if not line:
            raise ConnectionError("Connection closed")
        return {"text": line.decode().rstrip("\n")}

    async def set_session_model(self, session_id: str, model_id: str) -> None:
        pass

    def set_on_update(self, on_update):
        self._on_update = on_update


def test_runtime_survives_across_event_loops(monkeypatch, tmp_path):
    """Each server step runs in its own asyncio.run(); the ACP subprocess and
    its transport must outlive those loops (#5177)."""
    import gptme.server.acp_session_runtime as mod

    created: list[_LoopBoundClient] = []

    def _factory(*args, **kwargs):
        c = _LoopBoundClient(*args, **kwargs)
        created.append(c)
        return c

    monkeypatch.setattr(mod, "GptmeAcpClient", _factory)

    runtime = mod.AcpSessionRuntime(workspace=tmp_path)
    try:
        for i in range(3):
            text, _ = _run(runtime.prompt(f"turn {i}"))
            assert text == f"echo:turn {i}"
            assert runtime.is_subprocess_alive()

        # One subprocess served all turns.
        assert len(created) == 1
        proc = created[0]._process
        loop_thread = runtime._loop_thread
    finally:
        _run(runtime.close())

    assert created[0].closed is True
    assert proc.returncode is not None
    assert not runtime.is_subprocess_alive()
    # The dedicated loop thread is stopped (joined, not just forgotten) on close.
    assert runtime._loop_thread is None
    assert loop_thread is not None and not loop_thread.is_alive()


def test_runtime_terminate_sync_closes_gracefully(monkeypatch, tmp_path):
    """terminate_subprocess_sync() closes the client on the runtime loop."""
    import gptme.server.acp_session_runtime as mod

    created: list[_LoopBoundClient] = []

    def _factory(*args, **kwargs):
        c = _LoopBoundClient(*args, **kwargs)
        created.append(c)
        return c

    monkeypatch.setattr(mod, "GptmeAcpClient", _factory)

    runtime = mod.AcpSessionRuntime(workspace=tmp_path)
    _run(runtime.start())
    proc = created[0]._process
    loop_thread = runtime._loop_thread
    assert runtime.is_subprocess_alive()

    runtime.terminate_subprocess_sync()

    assert created[0].closed is True
    assert proc.returncode is not None
    assert runtime.session_id is None
    assert runtime._loop_thread is None
    assert loop_thread is not None and not loop_thread.is_alive()


def test_health_check_releases_loop_thread_of_dead_runtime(monkeypatch, tmp_path):
    """A dead ACP subprocess must not leave the runtime's loop thread running."""
    import gptme.server.acp_session_runtime as rt_mod
    from gptme.server.api_v2_sessions import (
        ConversationSession,
        SessionManager,
        _run_health_check,
    )

    session = ConversationSession(id="dead-loop", conversation_id="conv-dead-loop")
    session.use_acp = True
    runtime = rt_mod.AcpSessionRuntime(workspace=tmp_path)
    runtime._ensure_loop()
    loop_thread = runtime._loop_thread
    assert loop_thread is not None and loop_thread.is_alive()
    runtime._client = type(
        "C",
        (),
        {"_process": type("P", (), {"pid": 99, "poll": lambda self: 1})()},
    )()
    session.acp_runtime = runtime

    with SessionManager._lock:
        SessionManager._sessions["dead-loop"] = session
        SessionManager._conversation_sessions["conv-dead-loop"].add("dead-loop")
    try:
        _run_health_check()
        assert "dead-loop" not in SessionManager._sessions
        loop_thread.join(timeout=5)
        assert not loop_thread.is_alive()
    finally:
        with SessionManager._lock:
            SessionManager._sessions.pop("dead-loop", None)
            SessionManager._conversation_sessions.pop("conv-dead-loop", None)
        runtime._stop_loop()


def test_health_check_releases_runtime_when_session_removal_fails(
    monkeypatch, tmp_path
):
    """A failing remove_session() must not leave the detached runtime running."""
    import gptme.server.acp_session_runtime as rt_mod
    from gptme.server.api_v2_sessions import (
        ConversationSession,
        SessionManager,
        _run_health_check,
    )

    session = ConversationSession(id="dead-rm", conversation_id="conv-dead-rm")
    session.use_acp = True
    runtime = rt_mod.AcpSessionRuntime(workspace=tmp_path)
    runtime._ensure_loop()
    loop_thread = runtime._loop_thread
    assert loop_thread is not None and loop_thread.is_alive()
    runtime._client = type(
        "C",
        (),
        {"_process": type("P", (), {"pid": 99, "poll": lambda self: 1})()},
    )()
    session.acp_runtime = runtime

    def failing_remove(session_id):
        raise OSError("cannot recreate logs dir")

    monkeypatch.setattr(SessionManager, "remove_session", failing_remove)
    with SessionManager._lock:
        SessionManager._sessions["dead-rm"] = session
        SessionManager._conversation_sessions["conv-dead-rm"].add("dead-rm")
    try:
        with pytest.raises(OSError, match="cannot recreate logs dir"):
            _run_health_check()
        loop_thread.join(timeout=5)
        assert not loop_thread.is_alive()
    finally:
        with SessionManager._lock:
            SessionManager._sessions.pop("dead-rm", None)
            SessionManager._conversation_sessions.pop("conv-dead-rm", None)
        runtime._stop_loop()


def test_call_on_stopped_loop_raises_instead_of_hanging(tmp_path):
    """A caller that obtained the loop just before shutdown gets an error."""
    import gptme.server.acp_session_runtime as mod

    runtime = mod.AcpSessionRuntime(workspace=tmp_path)
    stale = runtime._ensure_loop_calls()
    loop_thread = runtime._loop_thread
    runtime._stop_loop()
    assert loop_thread is not None and not loop_thread.is_alive()
    runtime._ensure_loop_calls = lambda: stale  # type: ignore[method-assign]

    async def work() -> int:
        return 1

    with pytest.raises(RuntimeError):
        _run(asyncio.wait_for(runtime._run_on_loop(work), 5))


@pytest.mark.timeout(20)
@pytest.mark.parametrize("sync_close", [False, True])
@pytest.mark.parametrize("resume_before_cancel", [False, True])
def test_stop_loop_releases_queued_call_before_loop_thread_exits(
    monkeypatch, tmp_path, sync_close, resume_before_cancel
):
    """A blocked transport callback must not keep a queued caller waiting."""
    import gptme.server.acp_session_runtime as mod

    runtime = mod.AcpSessionRuntime(workspace=tmp_path)
    loop = runtime._ensure_loop()
    loop_thread = runtime._loop_thread
    blocked = threading.Event()
    release = threading.Event()
    submitted = threading.Event()
    completed = threading.Event()
    ran = threading.Event()
    errors: list[BaseException] = []
    submit = asyncio.run_coroutine_threadsafe
    drained = threading.Event()

    def block_loop() -> None:
        blocked.set()
        release.wait(15)

    def track_submit(coro, target_loop):
        future = submit(coro, target_loop)
        cancel = future.cancel

        def cancel_after_loop_resumes():
            # Force the loop to resume after admission closes but before the
            # concurrent future's cancellation reaches its queued task.
            release.set()
            loop.call_soon_threadsafe(loop.call_soon, drained.set)
            assert drained.wait(5)
            return cancel()

        if resume_before_cancel:
            monkeypatch.setattr(future, "cancel", cancel_after_loop_resumes)
        submitted.set()
        return future

    async def work() -> None:
        ran.set()

    monkeypatch.setattr(runtime, "_close_impl", work)

    def caller() -> None:
        try:
            if sync_close:
                if not runtime._close_on_loop_sync(timeout=60):
                    raise ConnectionError("close cancelled; process fallback required")
            else:
                _run(runtime._run_on_loop(work))
        except BaseException as exc:
            errors.append(exc)
        finally:
            completed.set()

    loop.call_soon_threadsafe(block_loop)
    thread = threading.Thread(target=caller, daemon=True)
    try:
        assert blocked.wait(5)
        monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", track_submit)
        thread.start()
        assert submitted.wait(5)
        runtime._stop_loop(join_timeout=0)
        assert completed.wait(2), "Caller waits for the blocked runtime thread to exit"
        if not resume_before_cancel:
            assert loop_thread is not None and loop_thread.is_alive()
        assert len(errors) == 1 and isinstance(errors[0], ConnectionError)
        assert not ran.is_set()
    finally:
        release.set()
        thread.join(5)
        if loop_thread is not None:
            loop_thread.join(5)
        runtime._stop_loop()
    assert loop_thread is not None and not loop_thread.is_alive()
    assert not ran.is_set(), "Rejected work ran after the runtime loop resumed"


def test_runtime_call_from_own_loop(monkeypatch, tmp_path):
    """A callback already on the transport loop can await another runtime call."""
    import gptme.server.acp_session_runtime as mod

    monkeypatch.setattr(mod, "GptmeAcpClient", _DummyClient)
    runtime = mod.AcpSessionRuntime(workspace=tmp_path)

    async def nested_prompt():
        return await runtime.prompt("nested")

    text, _ = _run(asyncio.wait_for(runtime._run_on_loop(nested_prompt), 5))
    assert text == "hello world"
    _run(runtime.close())


@pytest.mark.timeout(15)
def test_failed_close_on_runtime_loop_does_not_join_itself(monkeypatch, tmp_path):
    """The own-loop close fallback signals the child without a self-join."""
    import gptme.server.acp_session_runtime as mod

    class _FailingExitClient(_DummyClient):
        _process = object()

        async def __aexit__(self, exc_type, exc, tb):
            raise OSError("broken transport")

    monkeypatch.setattr(mod, "GptmeAcpClient", _FailingExitClient)
    signalled: list[Any] = []
    monkeypatch.setattr(
        mod,
        "_terminate_asyncio_process_sync",
        lambda proc, timeout: signalled.append(proc),
    )
    runtime = mod.AcpSessionRuntime(workspace=tmp_path)
    _run(runtime.start())
    loop = runtime._ensure_loop()
    loop_thread = runtime._loop_thread
    completed = threading.Event()
    errors: list[BaseException] = []

    async def close_from_runtime() -> None:
        try:
            await runtime.close()
        except BaseException as exc:
            errors.append(exc)
        finally:
            completed.set()

    asyncio.run_coroutine_threadsafe(close_from_runtime(), loop)
    assert completed.wait(5)
    assert loop_thread is not None
    loop_thread.join(5)
    assert not loop_thread.is_alive()
    assert errors == []
    assert signalled == [_FailingExitClient._process]
    assert runtime._client is None


def test_runtime_rejected_submission_closes_coroutine(monkeypatch, tmp_path):
    """A loop closed during submission must not leave an unawaited coroutine."""
    import inspect

    import gptme.server.acp_session_runtime as mod

    runtime = mod.AcpSessionRuntime(workspace=tmp_path)
    submitted = []

    def reject(coro, loop):
        submitted.append(coro)
        raise RuntimeError("Event loop is closed")

    monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", reject)
    with pytest.raises(RuntimeError, match="Event loop is closed"):
        _run(runtime.start())

    assert len(submitted) == 1
    assert inspect.getcoroutinestate(submitted[0]) == inspect.CORO_CLOSED
    assert runtime.session_id is None


@pytest.mark.timeout(15)
def test_runtime_cancelled_sync_close_uses_process_fallback(monkeypatch, tmp_path):
    """Cancelling graceful close must release its waiter and still signal the child."""
    import gptme.server.acp_session_runtime as mod

    closing = threading.Event()

    class _BlockingCloseClient(_DummyClient):
        _process = object()

        async def __aexit__(self, exc_type, exc, tb):
            closing.set()
            await asyncio.Future()

    monkeypatch.setattr(mod, "GptmeAcpClient", _BlockingCloseClient)
    fallback = []
    monkeypatch.setattr(
        mod,
        "_terminate_asyncio_process_sync",
        lambda proc, timeout: fallback.append(proc),
    )
    runtime = mod.AcpSessionRuntime(workspace=tmp_path)
    _run(runtime.start())
    loop_thread = runtime._loop_thread
    errors = []
    close_futures = []
    submit = asyncio.run_coroutine_threadsafe

    def track_close(coro, loop):
        future = submit(coro, loop)
        close_futures.append(future)
        return future

    monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", track_close)

    def terminate():
        try:
            # Longer than the test's entire deadline: timeout must not be what
            # releases this thread after the runtime loop is stopped.
            runtime.terminate_subprocess_sync(timeout=60)
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=terminate, daemon=True)
    thread.start()
    try:
        assert closing.wait(5), "Graceful close never started"
        runtime._stop_loop()
    finally:
        runtime._stop_loop()
        thread.join(5)

    assert not thread.is_alive()
    assert loop_thread is not None and not loop_thread.is_alive()
    assert errors == []
    assert len(close_futures) == 1
    assert close_futures[0].cancelled()
    assert fallback == [_BlockingCloseClient._process]
    assert runtime._client is None
    assert runtime.session_id is None


@pytest.mark.timeout(15)
def test_start_entry_failure_stops_loop_and_leaves_no_child(monkeypatch, tmp_path):
    """A failed client entry must not leak the dedicated loop thread (#5360)."""
    import gptme.server.acp_session_runtime as mod

    class _MissingAgentClient(_DummyClient):
        async def __aenter__(self):
            raise FileNotFoundError("ACP agent command not found: 'missing-acp'")

    monkeypatch.setattr(mod, "GptmeAcpClient", _MissingAgentClient)
    runtime = mod.AcpSessionRuntime(workspace=tmp_path, command="missing-acp")
    runtime._ensure_loop()
    loop_thread = runtime._loop_thread
    assert loop_thread is not None and loop_thread.is_alive()

    with pytest.raises(FileNotFoundError, match="missing-acp"):
        _run(runtime.start())

    assert runtime._client is None
    assert runtime.session_id is None
    assert not runtime.is_subprocess_alive()
    assert runtime._loop_thread is None
    assert not loop_thread.is_alive()


@pytest.mark.timeout(15)
def test_failed_start_keeps_child_when_cleanup_raises(monkeypatch, tmp_path):
    """A raising __aexit__ after failed setup must not drop the child handle."""
    import gptme.server.acp_session_runtime as mod

    class _FailingSetupClient(_DummyClient):
        _process = object()

        async def set_session_model(self, session_id: str, model_id: str) -> None:
            raise RuntimeError("model rejected")

        async def __aexit__(self, exc_type, exc, tb):
            raise OSError("broken transport")

    monkeypatch.setattr(mod, "GptmeAcpClient", _FailingSetupClient)
    fallback: list[Any] = []
    monkeypatch.setattr(
        mod,
        "_terminate_asyncio_process_sync",
        lambda proc, timeout: fallback.append(proc),
    )
    runtime = mod.AcpSessionRuntime(workspace=tmp_path, model="openai/gpt-4o-mini")
    runtime._ensure_loop()
    loop_thread = runtime._loop_thread

    with pytest.raises(RuntimeError, match="model rejected"):
        _run(runtime.start())

    assert fallback == [_FailingSetupClient._process]
    assert runtime._client is None
    assert runtime.session_id is None
    assert runtime._loop_thread is None
    assert loop_thread is not None and not loop_thread.is_alive()


@pytest.mark.timeout(20)
def test_overlapping_successful_starts_create_one_session(monkeypatch, tmp_path):
    """Overlapping starts share one session instead of orphaning the first.

    A step resent after an interrupt can call ``start()`` while the first start
    is still entering. Both must succeed, but only the first subprocess may be
    published: a second one would be orphaned and its session id would replace
    the live one.
    """
    import gptme.server.acp_session_runtime as mod

    clients: list[Any] = []
    # Set when a second client is constructed: without serialization the
    # second start enters alongside the first, so the first can stop waiting.
    second_entered = threading.Event()

    class _GatedClient(_DummyClient):
        def __init__(self, workspace: Path, **kwargs: Any) -> None:
            super().__init__(workspace, **kwargs)
            self.index = len(clients)
            clients.append(self)
            if self.index == 1:
                second_entered.set()

        async def __aenter__(self):
            if self.index == 0:
                await asyncio.to_thread(second_entered.wait, 0.5)
            return self

        async def new_session(
            self, cwd: str | Path | None = None, **kwargs: Any
        ) -> str:
            return f"sess-{self.index}"

    monkeypatch.setattr(mod, "GptmeAcpClient", _GatedClient)
    runtime = mod.AcpSessionRuntime(workspace=tmp_path)

    async def _scenario() -> None:
        first = asyncio.create_task(runtime.start())
        await asyncio.sleep(0)
        second = asyncio.create_task(runtime.start())
        await asyncio.wait([first, second])

        assert first.result() is None
        assert second.result() is None
        # One subprocess, one session: the second start reused the first.
        assert len(clients) == 1
        assert runtime._client is clients[0]
        assert runtime.session_id == "sess-0"

    asyncio.run(_scenario())


async def _signal_and_wait(entered: threading.Event, release: threading.Event) -> None:
    """Set ``entered`` once this task is suspended, then wait for ``release``.

    Setting it directly lets the test cancel and release before the wait is
    reached. The wait then finishes without suspending, so the start completes
    before its cancellation is delivered.
    """
    asyncio.get_running_loop().call_soon(entered.set)
    await asyncio.to_thread(release.wait, 10)


@pytest.mark.timeout(20)
def test_cancelled_start_does_not_wedge_the_runtime(monkeypatch, tmp_path):
    """A cancelled start releases the loop so a later start still succeeds."""
    import gptme.server.acp_session_runtime as mod

    clients: list[Any] = []
    entered = threading.Event()
    release = threading.Event()

    class _GatedClient(_DummyClient):
        def __init__(self, workspace: Path, **kwargs: Any) -> None:
            super().__init__(workspace, **kwargs)
            self.index = len(clients)
            clients.append(self)

        async def __aenter__(self):
            if self.index == 0:
                await _signal_and_wait(entered, release)
            return self

        async def new_session(
            self, cwd: str | Path | None = None, **kwargs: Any
        ) -> str:
            return f"sess-{self.index}"

    monkeypatch.setattr(mod, "GptmeAcpClient", _GatedClient)
    runtime = mod.AcpSessionRuntime(workspace=tmp_path)

    async def _scenario() -> None:
        task = asyncio.create_task(runtime.start())
        assert await asyncio.to_thread(entered.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        release.set()

        await runtime.start()
        assert runtime.session_id == "sess-1"

    asyncio.run(_scenario())


@pytest.mark.timeout(20)
def test_cancelled_start_releases_its_loop(monkeypatch, tmp_path):
    """A cancelled start does not leave its dedicated loop thread running.

    The cancelled caller gets its own ``CancelledError`` and returns before the
    runtime-side coroutine settles, so the release has to happen from the loop
    after the counter drops rather than from the caller's ``except`` block.
    """
    import gptme.server.acp_session_runtime as mod

    clients: list[Any] = []
    entered = threading.Event()
    release = threading.Event()

    class _GatedClient(_DummyClient):
        def __init__(self, workspace: Path, **kwargs: Any) -> None:
            super().__init__(workspace, **kwargs)
            self.index = len(clients)
            clients.append(self)

        async def __aenter__(self):
            if self.index == 0:
                await _signal_and_wait(entered, release)
            return self

        async def new_session(
            self, cwd: str | Path | None = None, **kwargs: Any
        ) -> str:
            return f"sess-{self.index}"

    monkeypatch.setattr(mod, "GptmeAcpClient", _GatedClient)
    runtime = mod.AcpSessionRuntime(workspace=tmp_path)

    async def _scenario() -> None:
        task = asyncio.create_task(runtime.start())
        assert await asyncio.to_thread(entered.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        release.set()

        for _ in range(500):
            if runtime._loop_thread is None and runtime._client is None:
                break
            await asyncio.sleep(0.01)
        assert runtime._loop_thread is None
        assert runtime._client is None

        await runtime.start()
        assert runtime.session_id == "sess-1"
        assert runtime._loop_thread is not None and runtime._loop_thread.is_alive()

    asyncio.run(_scenario())


@pytest.mark.timeout(20)
def test_cancelled_start_with_failed_cleanup_leaves_runtime_usable(
    monkeypatch, tmp_path
):
    """A cancelled start whose cleanup also fails must not block later starts.

    The abandoned-loop release reaps the child by pid; it must also drop the
    stale ``_client`` handle, or ``_ensure_loop_calls`` refuses to start a new
    loop and every later start fails with "bound to a stopped loop".
    """
    import gptme.server.acp_session_runtime as mod

    clients: list[Any] = []
    entered = threading.Event()
    release = threading.Event()

    class _BrokenCleanupClient(_DummyClient):
        def __init__(self, workspace: Path, **kwargs: Any) -> None:
            super().__init__(workspace, **kwargs)
            self.index = len(clients)
            self._process = object()
            clients.append(self)

        async def __aenter__(self):
            if self.index == 0:
                await _signal_and_wait(entered, release)
            return self

        async def __aexit__(self, exc_type, exc, tb):
            if self.index == 0:
                raise OSError("broken transport")

        async def new_session(
            self, cwd: str | Path | None = None, **kwargs: Any
        ) -> str:
            return f"sess-{self.index}"

    monkeypatch.setattr(mod, "GptmeAcpClient", _BrokenCleanupClient)
    monkeypatch.setattr(
        mod, "_terminate_asyncio_process_sync", lambda proc, timeout: None
    )
    runtime = mod.AcpSessionRuntime(workspace=tmp_path)

    async def _scenario() -> None:
        task = asyncio.create_task(runtime.start())
        assert await asyncio.to_thread(entered.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        release.set()

        for _ in range(500):
            if runtime._loop_thread is None and runtime._client is None:
                break
            await asyncio.sleep(0.01)
        assert runtime._loop_thread is None
        assert runtime._client is None

        await runtime.start()
        assert runtime.session_id == "sess-1"

    asyncio.run(_scenario())


@pytest.mark.timeout(20)
def test_cancelled_start_keeps_a_waiting_start_alive(monkeypatch, tmp_path):
    """Cancelling one caller must not stop the loop a waiting start needs."""
    import gptme.server.acp_session_runtime as mod

    clients: list[Any] = []
    entered = threading.Event()
    release = threading.Event()

    class _GatedClient(_DummyClient):
        def __init__(self, workspace: Path, **kwargs: Any) -> None:
            super().__init__(workspace, **kwargs)
            self.index = len(clients)
            clients.append(self)

        async def __aenter__(self):
            if self.index == 0:
                await _signal_and_wait(entered, release)
            return self

        async def new_session(
            self, cwd: str | Path | None = None, **kwargs: Any
        ) -> str:
            return f"sess-{self.index}"

    monkeypatch.setattr(mod, "GptmeAcpClient", _GatedClient)
    runtime = mod.AcpSessionRuntime(workspace=tmp_path)

    async def _scenario() -> None:
        first = asyncio.create_task(runtime.start())
        assert await asyncio.to_thread(entered.wait, 5)
        second = asyncio.create_task(runtime.start())
        for _ in range(500):
            if runtime._starts_entering == 2:
                break
            await asyncio.sleep(0.01)
        assert runtime._starts_entering == 2

        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        release.set()

        await second
        assert second.result() is None
        assert runtime._client is clients[1]
        assert runtime.session_id == "sess-1"
        # Neither start's bookkeeping leaked: the counter is balanced and the
        # surviving start cleared the cancelled one's pending release.
        assert runtime._starts_entering == 0
        assert runtime._release_pending is False

    asyncio.run(_scenario())


@pytest.mark.slow
@pytest.mark.timeout(20)
def test_cancelled_start_release_cannot_interleave_loop_finally(monkeypatch, tmp_path):
    """The caller-side release and the loop-side ``finally`` are serialized.

    A cancelled caller runs ``_release_after_failed_start`` on its own thread
    while ``_start_impl`` may still be unwinding on the loop thread. If the
    caller reads ``_starts_entering > 0`` and the loop then decrements the
    counter and checks ``_release_pending`` before the caller sets it, neither
    side stops the loop and its thread leaks. The read is stalled here until
    the loop thread has had the chance to finish its ``finally``.
    """
    import gptme.server.acp_session_runtime as mod

    entered = threading.Event()
    release = threading.Event()
    caller_in_read = threading.Event()
    decremented = threading.Event()
    armed = threading.Event()
    gate_reached: list[bool] = []
    decrements: list[tuple[int, int]] = []
    caller_ident = threading.get_ident()

    class _StallingCounter:
        """Data descriptor stalling the caller thread's counter read."""

        def __get__(self, obj: Any, objtype: Any = None) -> Any:
            if obj is None:
                return self
            value = obj.__dict__["_starts_entering_value"]
            if armed.is_set() and value > 0 and threading.get_ident() == caller_ident:
                # Announce the read so the loop thread is released into its
                # ``finally`` only now, then give it its window. With the state
                # lock held it cannot take it, so this times out and the read
                # stays fresh.
                caller_in_read.set()
                decremented.wait(1.0)
            return value

        def __set__(self, obj: Any, value: int) -> None:
            previous = obj.__dict__.get("_starts_entering_value", 0)
            obj.__dict__["_starts_entering_value"] = value
            if value < previous:
                # Recorded unconditionally: the decrement can land after the
                # test has disarmed the descriptor.
                decrements.append((previous, value))
                decremented.set()

    class _GatedClient(_DummyClient):
        async def __aenter__(self):
            await _signal_and_wait(entered, release)
            return self

        async def __aexit__(self, exc_type, exc, tb):
            # Hold the loop thread *before* its ``finally`` decrements the
            # counter until the caller is provably inside its read. Without
            # this handshake the loop can win the whole race: the caller then
            # reads zero, skips the stall, and the test would pass without ever
            # exercising the interleaving it claims to cover.
            gate_reached.append(await asyncio.to_thread(caller_in_read.wait, 5))
            await super().__aexit__(exc_type, exc, tb)

    monkeypatch.setattr(
        mod.AcpSessionRuntime, "_starts_entering", _StallingCounter(), raising=False
    )
    monkeypatch.setattr(mod, "GptmeAcpClient", _GatedClient)
    runtime = mod.AcpSessionRuntime(workspace=tmp_path)

    async def _scenario() -> None:
        task = asyncio.create_task(runtime.start())
        assert await asyncio.to_thread(entered.wait, 5)
        armed.set()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        armed.clear()

        thread = None
        for _ in range(500):
            thread = runtime._loop_thread
            if thread is None:
                break
            await asyncio.sleep(0.01)
        assert thread is None, "abandoned runtime loop was never stopped"
        # The handshake actually ran: the caller was inside its read before the
        # loop-side ``finally`` decremented, so the interleaving was exercised.
        assert gate_reached == [True], "caller never reached the counter read"
        assert decrements == [(1, 0)], "loop-side finally never decremented"
        assert runtime._starts_entering == 0
        assert runtime._release_pending is False
        assert runtime._client is None

    try:
        asyncio.run(_scenario())
    finally:
        release.set()


@pytest.mark.timeout(20)
def test_failed_start_reaps_child_while_another_start_waits(monkeypatch, tmp_path):
    """A failed start reaps its child even when another start is entering.

    ``_release_unstarted`` skips the loop stop while another start is waiting,
    but it must still terminate the client the failed start could not close.
    """
    import gptme.server.acp_session_runtime as mod

    clients: list[Any] = []
    gate = threading.Event()

    class _BrokenCleanupClient(_DummyClient):
        def __init__(self, workspace: Path, **kwargs: Any) -> None:
            super().__init__(workspace, **kwargs)
            self.index = len(clients)
            self._process = object()
            clients.append(self)

        async def __aenter__(self):
            if self.index == 0:
                await asyncio.to_thread(gate.wait, 10)
                raise OSError("entry failed")
            return self

        async def __aexit__(self, exc_type, exc, tb):
            raise OSError("broken transport")

        async def new_session(
            self, cwd: str | Path | None = None, **kwargs: Any
        ) -> str:
            return f"sess-{self.index}"

    monkeypatch.setattr(mod, "GptmeAcpClient", _BrokenCleanupClient)
    reaped: list[Any] = []
    monkeypatch.setattr(
        mod,
        "_terminate_asyncio_process_sync",
        lambda proc, timeout: reaped.append(proc),
    )
    runtime = mod.AcpSessionRuntime(workspace=tmp_path)

    async def _scenario() -> None:
        first = asyncio.create_task(runtime.start())
        for _ in range(500):
            if runtime._starts_entering == 1 and clients:
                break
            await asyncio.sleep(0.01)
        second = asyncio.create_task(runtime.start())
        for _ in range(500):
            if runtime._starts_entering == 2:
                break
            await asyncio.sleep(0.01)
        assert runtime._starts_entering == 2

        gate.set()
        await asyncio.wait([first, second])

        with pytest.raises(OSError, match="entry failed"):
            first.result()
        assert second.result() is None
        # The failed start's child was reaped even though the loop stayed up.
        assert reaped == [clients[0]._process]
        assert runtime._client is clients[1]
        assert runtime.session_id == "sess-1"

    asyncio.run(_scenario())


@pytest.mark.timeout(15)
def test_start_after_failed_start_reaches_a_live_session(monkeypatch, tmp_path):
    """A failed start leaves the runtime usable for the next start."""
    import gptme.server.acp_session_runtime as mod

    attempts: list[Any] = []

    class _FlakyClient(_DummyClient):
        async def __aenter__(self):
            attempts.append(self)
            if len(attempts) == 1:
                raise OSError("entry failed")
            return self

        async def new_session(
            self, cwd: str | Path | None = None, **kwargs: Any
        ) -> str:
            return f"sess-{len(attempts)}"

    monkeypatch.setattr(mod, "GptmeAcpClient", _FlakyClient)
    runtime = mod.AcpSessionRuntime(workspace=tmp_path)

    with pytest.raises(OSError, match="entry failed"):
        asyncio.run(runtime.start())
    assert runtime.session_id is None

    asyncio.run(runtime.start())
    assert runtime.session_id == "sess-2"
    assert runtime._loop_thread is not None and runtime._loop_thread.is_alive()


@pytest.mark.slow
@pytest.mark.skipif(
    sys.platform == "win32", reason="needs POSIX signals and os.WNOHANG"
)
@pytest.mark.timeout(20)
def test_cancelled_close_kills_term_ignoring_child(monkeypatch, tmp_path):
    """Cancelled close() still SIGKILLs a SIGTERM-ignoring child (#5360)."""
    import os

    import gptme.server.acp_session_runtime as mod

    waiting = threading.Event()

    class _TermIgnoringClient(_DummyClient):
        def __init__(self, workspace: Path, **kwargs: Any) -> None:
            super().__init__(workspace, **kwargs)
            self._process: Any = None

        async def __aenter__(self):
            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                "-c",
                (
                    "import signal, sys, time; "
                    "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                    "print('ready', flush=True); time.sleep(30)"
                ),
                stdout=asyncio.subprocess.PIPE,
            )
            assert proc.stdout is not None
            await proc.stdout.readline()
            self._process = proc
            self.started = True
            return self

        async def __aexit__(self, exc_type, exc, tb):
            if self._process is not None and self._process.returncode is None:
                self._process.terminate()
                waiting.set()
                await self._process.wait()
            self.closed = True

    monkeypatch.setattr(mod, "GptmeAcpClient", _TermIgnoringClient)
    runtime = mod.AcpSessionRuntime(workspace=tmp_path)
    _run(runtime.start())
    pid = runtime.process_pid
    loop_thread = runtime._loop_thread
    assert isinstance(pid, int)
    assert runtime.is_subprocess_alive()

    result: list[BaseException] = []

    async def _main() -> None:
        task = asyncio.create_task(runtime.close())
        await asyncio.get_running_loop().run_in_executor(None, waiting.wait, 5)
        assert waiting.is_set(), "Graceful close never started waiting on the child"
        task.cancel()
        try:
            await task
        except BaseException as exc:
            result.append(exc)

    try:
        asyncio.run(_main())

        # Assert before the safety-net cleanup below, which would kill the
        # child itself and hide a close() that never signalled it.
        assert len(result) == 1
        assert isinstance(result[0], asyncio.CancelledError)
        assert runtime._client is None
        assert runtime.session_id is None
        assert loop_thread is not None and not loop_thread.is_alive()
        with pytest.raises(ChildProcessError):
            os.waitpid(pid, os.WNOHANG)
    finally:
        runtime.terminate_subprocess_sync(graceful=False)


def test_loop_calls_cancels_pending_futures_on_close():
    """Calls accepted but never started are cancelled when the loop closes."""
    import concurrent.futures

    from gptme.server.acp_session_runtime import _LoopCalls

    calls = _LoopCalls()
    fut: concurrent.futures.Future[int] = concurrent.futures.Future()
    calls.futures.add(fut)
    calls.close_and_cancel()
    assert fut.cancelled()
    assert calls.closed


@pytest.mark.skipif(
    sys.platform == "win32", reason="needs POSIX signals and os.WNOHANG"
)
def test_terminate_asyncio_process_sync_kills_term_ignoring_child():
    """Fallback termination outside the owning loop escalates to SIGKILL."""
    import subprocess

    from gptme.server.acp_session_runtime import _terminate_asyncio_process_sync

    popen = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                "print('ready', flush=True); time.sleep(30)"
            ),
        ],
        stdout=subprocess.PIPE,
    )
    assert popen.stdout is not None
    popen.stdout.readline()

    class _AsyncioLike:
        """Mimics asyncio.subprocess.Process: no blocking wait(timeout=)."""

        pid = popen.pid
        returncode = None

        def terminate(self) -> None:
            popen.send_signal(15)

        def kill(self) -> None:
            popen.kill()

    try:
        _terminate_asyncio_process_sync(_AsyncioLike(), timeout=0.3)
        # Reaped by pid: the child is gone, not a zombie we still own.
        import os

        with pytest.raises(ChildProcessError):
            os.waitpid(popen.pid, os.WNOHANG)
    finally:
        if popen.poll() is None:
            popen.kill()


def test_acp_step_second_turn_reuses_live_runtime(
    monkeypatch, client: FlaskClient, tmp_path
):
    """A server-hosted ACP conversation must handle more than one turn (#5177)."""
    import gptme.server.acp_session_runtime as rt_mod
    import gptme.server.session_step as sessions_mod

    created: list[_LoopBoundClient] = []

    def _factory(*args, **kwargs):
        c = _LoopBoundClient(*args, **kwargs)
        created.append(c)
        return c

    monkeypatch.setattr(rt_mod, "GptmeAcpClient", _factory)
    monkeypatch.setattr(sessions_mod, "trigger_hook", lambda *args, **kwargs: [])

    from gptme.logmanager import LogManager
    from gptme.server.acp_session_runtime import AcpSessionRuntime
    from gptme.server.api_v2_sessions import ConversationSession, SessionManager

    conv = _make_v2_conversation(client)
    conversation_id = conv["conversation_id"]

    session = ConversationSession(id="sid-2turn", conversation_id=conversation_id)
    session.use_acp = True
    runtime = AcpSessionRuntime(workspace=tmp_path)
    session.acp_runtime = runtime
    with SessionManager._lock:
        SessionManager._sessions["sid-2turn"] = session
        SessionManager._conversation_sessions[conversation_id].add("sid-2turn")

    try:
        for content in ["first turn", "second turn"]:
            resp = client.post(
                f"/api/v2/conversations/{conversation_id}",
                json={"role": "user", "content": content},
            )
            assert resp.status_code == 200
            # Like _start_acp_step_thread: one asyncio.run() per step.
            _run(sessions_mod._acp_step(conversation_id, session, tmp_path))
            assert runtime.is_subprocess_alive()

        errors = [e for e in session.events if e["type"] == "error"]
        assert errors == []
        assert session.last_error is None
        assert len(created) == 1

        manager = LogManager.load(conversation_id)
        assistant_msgs = [
            m.content for m in manager.log.messages if m.role == "assistant"
        ]
        assert assistant_msgs == ["echo:first turn", "echo:second turn"]
    finally:
        _run(runtime.close())
        with SessionManager._lock:
            SessionManager._sessions.pop("sid-2turn", None)
            SessionManager._conversation_sessions[conversation_id].discard("sid-2turn")


def test_runtime_stop_loop_releases_inflight_prompt(monkeypatch, tmp_path):
    """Stopping the runtime loop mid-prompt fails the call instead of hanging."""
    import gptme.server.acp_session_runtime as mod

    started = threading.Event()

    class _HangingClient(_DummyClient):
        async def prompt(self, session_id, message, max_tokens=None):
            started.set()
            await asyncio.sleep(3600)

    monkeypatch.setattr(mod, "GptmeAcpClient", _HangingClient)
    runtime = mod.AcpSessionRuntime(workspace=tmp_path)

    result: list[BaseException] = []

    def _caller() -> None:
        try:
            asyncio.run(runtime.prompt("hang"))
        except BaseException as e:
            result.append(e)

    t = threading.Thread(target=_caller, daemon=True)
    t.start()
    assert started.wait(5)
    runtime._stop_loop()
    t.join(5)
    assert not t.is_alive()
    assert len(result) == 1
    # Not CancelledError: the caller's task was never cancelled, so a
    # BaseException would escape every ``except Exception`` error path.
    assert isinstance(result[0], ConnectionError)
    assert "runtime loop stopped" in str(result[0])


def test_prompt_cancellation_propagates_to_caller(monkeypatch, tmp_path):
    """A caller cancelling its own task still sees CancelledError."""
    import gptme.server.acp_session_runtime as mod

    started = threading.Event()

    class _HangingClient(_DummyClient):
        async def prompt(self, session_id, message, max_tokens=None):
            started.set()
            await asyncio.sleep(3600)

    monkeypatch.setattr(mod, "GptmeAcpClient", _HangingClient)
    runtime = mod.AcpSessionRuntime(workspace=tmp_path)

    result: list[BaseException] = []

    async def _main() -> None:
        task = asyncio.create_task(runtime.prompt("hang"))
        await asyncio.get_running_loop().run_in_executor(None, started.wait, 5)
        task.cancel()
        try:
            await task
        except BaseException as e:
            result.append(e)

    try:
        asyncio.run(_main())
    finally:
        runtime._stop_loop()
    assert len(result) == 1
    assert isinstance(result[0], asyncio.CancelledError)


def test_prompt_cancelled_inside_runtime_is_an_error(monkeypatch, tmp_path):
    """A call cancelled inside the runtime loop is an error, not caller cancellation."""
    import gptme.server.acp_session_runtime as mod

    class _SelfCancellingClient(_DummyClient):
        async def prompt(self, session_id, message, max_tokens=None):
            raise asyncio.CancelledError

    monkeypatch.setattr(mod, "GptmeAcpClient", _SelfCancellingClient)
    runtime = mod.AcpSessionRuntime(workspace=tmp_path)

    with pytest.raises(RuntimeError, match="cancelled before it completed"):
        _run(runtime.prompt("cancel"))
    _run(runtime.close())


@pytest.mark.timeout(15)
def test_stop_loop_does_not_hang_on_task_that_ignores_cancellation(
    monkeypatch, tmp_path
):
    """A task that swallows CancelledError must not block loop shutdown."""
    import gptme.server.acp_session_runtime as mod

    monkeypatch.setattr(mod, "_SHUTDOWN_GRACE_S", 0.2)
    started = threading.Event()

    class _StubbornClient(_DummyClient):
        async def prompt(self, session_id, message, max_tokens=None):
            started.set()
            while True:
                try:
                    await asyncio.sleep(3600)
                except asyncio.CancelledError:
                    continue

    monkeypatch.setattr(mod, "GptmeAcpClient", _StubbornClient)
    runtime = mod.AcpSessionRuntime(workspace=tmp_path)

    result: list[BaseException] = []

    def _caller() -> None:
        try:
            asyncio.run(runtime.prompt("stubborn"))
        except BaseException as e:
            result.append(e)

    t = threading.Thread(target=_caller, daemon=True)
    t.start()
    assert started.wait(5)
    loop_thread = runtime._loop_thread
    began = time.monotonic()
    runtime._stop_loop()
    assert time.monotonic() - began < 10
    assert loop_thread is not None and not loop_thread.is_alive()
    t.join(5)
    assert not t.is_alive()
    # The caller is released with an error rather than hanging on the loop.
    assert len(result) == 1
    assert isinstance(result[0], ConnectionError)


@pytest.mark.timeout(60)
def test_acp_step_thread_two_turns_reuse_live_runtime(
    monkeypatch, client: FlaskClient, tmp_path
):
    """The production thread-spawned step path keeps one runtime across turns."""
    import gptme.server.acp_session_runtime as rt_mod
    import gptme.server.session_step as sessions_mod

    created: list[_LoopBoundClient] = []

    def _factory(*args, **kwargs):
        c = _LoopBoundClient(*args, **kwargs)
        created.append(c)
        return c

    monkeypatch.setattr(rt_mod, "GptmeAcpClient", _factory)
    monkeypatch.setattr(sessions_mod, "trigger_hook", lambda *args, **kwargs: [])

    from gptme.logmanager import LogManager
    from gptme.server.acp_session_runtime import AcpSessionRuntime
    from gptme.server.api_v2_sessions import ConversationSession, SessionManager

    conv = _make_v2_conversation(client)
    conversation_id = conv["conversation_id"]

    session = ConversationSession(
        id="sid-thread-2turn", conversation_id=conversation_id
    )
    session.use_acp = True
    runtime = AcpSessionRuntime(workspace=tmp_path)
    session.acp_runtime = runtime
    with SessionManager._lock:
        SessionManager._sessions["sid-thread-2turn"] = session
        SessionManager._conversation_sessions[conversation_id].add("sid-thread-2turn")

    def _wait_step_complete(before: int) -> int:
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            count = len([e for e in session.events if e["type"] == "step_complete"])
            if count > before and not session.generating:
                return count
            time.sleep(0.05)
        raise AssertionError("ACP step thread did not complete")

    try:
        completions = 0
        for content in ["first turn", "second turn"]:
            resp = client.post(
                f"/api/v2/conversations/{conversation_id}",
                json={"role": "user", "content": content},
            )
            assert resp.status_code == 200
            assert sessions_mod._start_acp_step_thread(
                conversation_id, session, tmp_path
            )
            completions = _wait_step_complete(completions)
            assert runtime.is_subprocess_alive()

        errors = [e for e in session.events if e["type"] == "error"]
        assert errors == []
        assert session.last_error is None
        assert len(created) == 1

        manager = LogManager.load(conversation_id)
        assistant_msgs = [
            m.content for m in manager.log.messages if m.role == "assistant"
        ]
        assert assistant_msgs == ["echo:first turn", "echo:second turn"]
    finally:
        _run(runtime.close())
        with SessionManager._lock:
            SessionManager._sessions.pop("sid-thread-2turn", None)
            SessionManager._conversation_sessions[conversation_id].discard(
                "sid-thread-2turn"
            )


@pytest.mark.timeout(15)
def test_failed_close_keeps_client_handle_for_sync_terminate(monkeypatch, tmp_path):
    """A raising __aexit__ must not drop the only handle to the subprocess."""
    import gptme.server.acp_session_runtime as mod

    class _FailingExitClient(_DummyClient):
        _process = object()

        async def __aexit__(self, exc_type, exc, tb):
            raise ConnectionError("transport already gone")

    monkeypatch.setattr(mod, "GptmeAcpClient", _FailingExitClient)
    fallback: list[Any] = []
    monkeypatch.setattr(
        mod,
        "_terminate_asyncio_process_sync",
        lambda proc, timeout: fallback.append(proc),
    )
    runtime = mod.AcpSessionRuntime(workspace=tmp_path)
    _run(runtime.start())

    # close() keeps the handle while __aexit__ runs, so a failing close still
    # reaches the subprocess through the synchronous fallback.
    _run(runtime.close())
    assert fallback == [_FailingExitClient._process]
    assert runtime._client is None


@pytest.mark.timeout(15)
def test_failed_close_signals_process_even_if_a_second_exit_would_succeed(
    monkeypatch, tmp_path
):
    """A finished context manager "exits" cleanly on retry without cleaning up."""
    from contextlib import asynccontextmanager

    import gptme.server.acp_session_runtime as mod

    class _ExhaustedExitClient(_DummyClient):
        _process = object()

        async def __aenter__(self):
            @asynccontextmanager
            async def _transport():
                yield
                raise OSError("shutdown failed before the process was stopped")

            self._ctx = _transport()
            await self._ctx.__aenter__()
            return self

        async def __aexit__(self, exc_type, exc, tb):
            # First call raises; the second finds the generator exhausted and
            # returns normally.
            await self._ctx.__aexit__(exc_type, exc, tb)

    monkeypatch.setattr(mod, "GptmeAcpClient", _ExhaustedExitClient)
    fallback: list[Any] = []
    monkeypatch.setattr(
        mod,
        "_terminate_asyncio_process_sync",
        lambda proc, timeout: fallback.append(proc),
    )
    runtime = mod.AcpSessionRuntime(workspace=tmp_path)
    _run(runtime.start())

    _run(runtime.close())

    assert fallback == [_ExhaustedExitClient._process]
    assert runtime._client is None


@pytest.mark.timeout(15)
def test_runtime_refuses_to_reuse_a_transport_on_a_stopped_loop(monkeypatch, tmp_path):
    """A runtime whose loop was stopped externally must not run the old client."""
    import gptme.server.acp_session_runtime as mod

    class _StaticClient(_DummyClient):
        _process = object()

    monkeypatch.setattr(mod, "GptmeAcpClient", _StaticClient)
    fallback: list[Any] = []
    monkeypatch.setattr(
        mod,
        "_terminate_asyncio_process_sync",
        lambda proc, timeout: fallback.append(proc),
    )
    runtime = mod.AcpSessionRuntime(workspace=tmp_path)
    _run(runtime.start())

    runtime._stop_loop()

    with pytest.raises(ConnectionError, match="stopped loop"):
        _run(runtime.prompt("after stop"))

    # close() still terminates the orphaned subprocess instead of raising.
    _run(runtime.close())
    assert fallback == [_StaticClient._process]
    assert runtime._client is None


def test_acp_step_fresh_session_skips_already_answered_history(
    monkeypatch, client: FlaskClient, tmp_path
):
    """A new session (reconnect, restart, second tab) must not re-prompt answered turns."""
    import gptme.server.acp_session_runtime as rt_mod
    import gptme.server.session_step as sessions_mod

    created: list[_DummyClient] = []

    def _factory(*args, **kwargs):
        c = _DummyClient(*args, **kwargs)
        created.append(c)
        return c

    monkeypatch.setattr(rt_mod, "GptmeAcpClient", _factory)

    from gptme.server.acp_session_runtime import AcpSessionRuntime
    from gptme.server.api_v2_sessions import ConversationSession, SessionManager

    conv = _make_v2_conversation(client)
    conversation_id = conv["conversation_id"]

    for role, content in [
        ("user", "old question"),
        ("assistant", "old answer"),
        ("user", "new question"),
    ]:
        resp = client.post(
            f"/api/v2/conversations/{conversation_id}",
            json={"role": role, "content": content},
        )
        assert resp.status_code == 200

    session = ConversationSession(id="sid-fresh", conversation_id=conversation_id)
    session.use_acp = True
    session.acp_runtime = AcpSessionRuntime(workspace=tmp_path)
    with SessionManager._lock:
        SessionManager._sessions["sid-fresh"] = session
        SessionManager._conversation_sessions[conversation_id].add("sid-fresh")

    try:
        _run(sessions_mod._acp_step(conversation_id, session, tmp_path))

        all_calls = [call for c in created for call in c.prompt_calls]
        question_calls = [
            call for call in all_calls if call[1] in {"old question", "new question"}
        ]
        assert question_calls == [("sess-test", "new question")]
    finally:
        with SessionManager._lock:
            SessionManager._sessions.pop("sid-fresh", None)
            SessionManager._conversation_sessions[conversation_id].discard("sid-fresh")


def _acp_session_over_log(
    monkeypatch, client, tmp_path, sid, log, *, seed_prompt_ids: bool = True
):
    """Build a conversation with ``log`` (role, content, metadata) and a fresh ACP session.

    Timestamps are explicit (one second apart unless ``metadata["ts"]`` pins
    one), so tests never depend on ``datetime.now()`` resolution.
    """
    from dataclasses import replace
    from datetime import datetime, timedelta, timezone

    import gptme.server.acp_session_runtime as rt_mod
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.server.acp_session_runtime import AcpSessionRuntime
    from gptme.server.api_v2_sessions import ConversationSession, SessionManager
    from gptme.server.session_step import _acp_prompt_ids

    created: list[_DummyClient] = []

    def _factory(*args, **kwargs):
        c = _DummyClient(*args, **kwargs)
        created.append(c)
        return c

    monkeypatch.setattr(rt_mod, "GptmeAcpClient", _factory)
    conversation_id = _make_v2_conversation(client)["conversation_id"]
    manager = LogManager.load(conversation_id, lock=False)
    prompts: dict[str, Message] = {}
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for i, (role, content, metadata) in enumerate(log):
        metadata = dict(metadata) if metadata else None
        ts = (metadata or {}).pop("ts", base + timedelta(seconds=i))
        if metadata and "answers" in metadata:
            # Tag a reply with the ID of the prompt it answers.
            prompt_list = list(prompts.values())
            answered = prompt_list.index(prompts[metadata["answers"]])
            metadata = {"acp_answered_user_id": _acp_prompt_ids(prompt_list)[answered]}
        msg = Message(role, content, timestamp=ts, metadata=metadata or None)
        if role == "user":
            if seed_prompt_ids:
                # A prompt's identity is persisted before it is first answered,
                # as ``_acp_step`` does, so later edits and deletes keep it
                # stable.
                prompt_list = [*prompts.values(), msg]
                prompt_id = _acp_prompt_ids(prompt_list)[-1]
                msg = replace(
                    msg, metadata={**(msg.metadata or {}), "acp_prompt_id": prompt_id}
                )
            prompts[content] = msg
        manager.append(msg)
    manager.write()

    session = ConversationSession(id=sid, conversation_id=conversation_id)
    session.use_acp = True
    session.acp_runtime = AcpSessionRuntime(workspace=tmp_path)
    with SessionManager._lock:
        SessionManager._sessions[sid] = session
        SessionManager._conversation_sessions[conversation_id].add(sid)
    return conversation_id, session, created


def _questions_prompted(created, questions):
    return [call[1] for c in created for call in c.prompt_calls if call[1] in questions]


def test_acp_skips_ui_only_user_messages_in_saved_conversation(
    monkeypatch: pytest.MonkeyPatch, client: FlaskClient, tmp_path: Path
) -> None:
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.server.api_v2_sessions import SessionManager
    from gptme.server.session_step import _acp_step

    sid = "sid-display-only-user"
    conversation_id, session, created = _acp_session_over_log(
        monkeypatch,
        client,
        tmp_path,
        sid,
        [],
        seed_prompt_ids=False,
    )
    manager = LogManager.load(conversation_id, lock=False)
    manager.append(Message("user", "first UI notice", ui_only=True))
    manager.append(Message("user", "old question"))
    manager.append(Message("assistant", "old answer"))
    manager.append(Message("user", "second UI notice", ui_only=True))
    manager.append(Message("user", "next question"))
    manager.write()

    try:
        _run(_acp_step(conversation_id, session, tmp_path))
        assert [text for c in created for _, text in c.prompt_calls] == [
            "next question"
        ]
        saved = LogManager.load(conversation_id, lock=False).log.messages
        notices = [m for m in saved if m.role == "user" and m.ui_only]
        assert [m.content for m in notices] == ["first UI notice", "second UI notice"]
        assert all("acp_prompt_id" not in (m.metadata or {}) for m in notices)
    finally:
        with SessionManager._lock:
            SessionManager._sessions.pop(sid, None)
            SessionManager._conversation_sessions[conversation_id].discard(sid)


def test_acp_step_fresh_session_retries_prompt_whose_reply_failed(
    monkeypatch, client: FlaskClient, tmp_path
):
    """Two queued prompts, only the first answered: the reply sits after both
    prompts in the log, but it answers only the first, so the second is retried."""
    import gptme.server.session_step as sessions_mod
    from gptme.server.api_v2_sessions import SessionManager

    conversation_id, session, created = _acp_session_over_log(
        monkeypatch,
        client,
        tmp_path,
        "sid-queued",
        [
            ("user", "first question", None),
            ("user", "second question", None),
            ("assistant", "first answer", {"answers": "first question"}),
        ],
    )
    try:
        _run(sessions_mod._acp_step(conversation_id, session, tmp_path))
        assert _questions_prompted(created, {"first question", "second question"}) == [
            "second question"
        ]
    finally:
        with SessionManager._lock:
            SessionManager._sessions.pop("sid-queued", None)
            SessionManager._conversation_sessions[conversation_id].discard("sid-queued")


def test_acp_step_stale_session_skips_prompt_answered_by_another_tab(
    monkeypatch, client: FlaskClient, tmp_path
):
    """A tab whose cursor is behind the shared log must not resend a prompt
    another tab already answered."""
    import gptme.server.session_step as sessions_mod
    from gptme.server.api_v2_sessions import SessionManager

    conversation_id, session, created = _acp_session_over_log(
        monkeypatch,
        client,
        tmp_path,
        "sid-stale",
        [
            ("user", "q0", None),
            ("assistant", "a0", {"answers": "q0"}),
            ("user", "q1", None),
            ("assistant", "a1", {"answers": "q1"}),
            ("user", "q2", None),
        ],
    )
    session.acp_last_user_msg_index = 0  # this tab only saw the first answer
    try:
        _run(sessions_mod._acp_step(conversation_id, session, tmp_path))
        assert _questions_prompted(created, {"q0", "q1", "q2"}) == ["q2"]
    finally:
        with SessionManager._lock:
            SessionManager._sessions.pop("sid-stale", None)
            SessionManager._conversation_sessions[conversation_id].discard("sid-stale")


def test_acp_step_answered_marker_survives_deleting_an_older_message(
    monkeypatch, client: FlaskClient, tmp_path
):
    """The reply marks its prompt by a stable ID, so deleting an earlier
    message cannot shift a still-pending prompt into the answered slot."""
    import gptme.server.session_step as sessions_mod
    from gptme.logmanager import LogManager
    from gptme.server.api_v2_sessions import SessionManager

    conversation_id, session, created = _acp_session_over_log(
        monkeypatch,
        client,
        tmp_path,
        "sid-deleted",
        [
            ("user", "old question", None),
            ("assistant", "old answer", None),
            ("user", "first question", None),
            ("user", "second question", None),
            ("assistant", "first answer", {"answers": "first question"}),
        ],
    )
    manager = LogManager.load(conversation_id, lock=False)
    manager.edit([m for m in manager.log.messages if m.content != "old question"])
    manager.write()
    try:
        _run(sessions_mod._acp_step(conversation_id, session, tmp_path))
        assert _questions_prompted(
            created, {"old question", "first question", "second question"}
        ) == ["second question"]
    finally:
        with SessionManager._lock:
            SessionManager._sessions.pop("sid-deleted", None)
            SessionManager._conversation_sessions[conversation_id].discard(
                "sid-deleted"
            )


def test_acp_step_voice_call_reply_does_not_answer_text_prompt(
    monkeypatch, client: FlaskClient, tmp_path
):
    """A saved voice transcript answers its own call turns, not an earlier
    text prompt whose ACP reply failed; the transcript is never re-prompted."""
    import gptme.server.session_step as sessions_mod
    from gptme.server.api_v2_sessions import SessionManager

    call = {"voice_call": {"call_sid": "CA123", "source": "twilio"}}
    conversation_id, session, created = _acp_session_over_log(
        monkeypatch,
        client,
        tmp_path,
        "sid-voice",
        [
            ("user", "typed question", None),
            ("user", "spoken question", call),
            ("assistant", "spoken answer", call),
        ],
    )
    try:
        _run(sessions_mod._acp_step(conversation_id, session, tmp_path))
        assert _questions_prompted(created, {"typed question", "spoken question"}) == [
            "typed question"
        ]
    finally:
        with SessionManager._lock:
            SessionManager._sessions.pop("sid-voice", None)
            SessionManager._conversation_sessions[conversation_id].discard("sid-voice")


def test_acp_step_same_timestamp_prompts_are_answered_separately(
    monkeypatch, client: FlaskClient, tmp_path
):
    """Two prompts sharing a timestamp (client-supplied, back-to-back
    ``datetime.now()``, second-resolution imports): answering the first must
    not mark the second answered."""
    from datetime import datetime, timezone

    import gptme.server.session_step as sessions_mod
    from gptme.server.api_v2_sessions import SessionManager

    same = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    conversation_id, session, created = _acp_session_over_log(
        monkeypatch,
        client,
        tmp_path,
        "sid-same-ts",
        [
            ("user", "first question", {"ts": same}),
            ("user", "second question", {"ts": same}),
            ("assistant", "first answer", {"answers": "first question"}),
        ],
    )
    try:
        _run(sessions_mod._acp_step(conversation_id, session, tmp_path))
        assert _questions_prompted(created, {"first question", "second question"}) == [
            "second question"
        ]
        # The reply this step wrote carries the second prompt's own ID, so a
        # fresh cursor re-derived from the log sees both prompts answered.
        session.acp_last_user_msg_index = -1
        _run(sessions_mod._acp_step(conversation_id, session, tmp_path))
        assert _questions_prompted(created, {"first question", "second question"}) == [
            "second question"
        ]
    finally:
        with SessionManager._lock:
            SessionManager._sessions.pop("sid-same-ts", None)
            SessionManager._conversation_sessions[conversation_id].discard(
                "sid-same-ts"
            )


def test_acp_step_live_session_cursor_does_not_outrank_log_after_delete(
    monkeypatch, client: FlaskClient, tmp_path
):
    """A live tab answered q0 and q1 (positional cursor 1). Deleting q0 shifts
    positions, so the stale in-session cursor must not hide the new q2."""
    import gptme.server.session_step as sessions_mod
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.server.api_v2_sessions import SessionManager

    conversation_id, session, created = _acp_session_over_log(
        monkeypatch,
        client,
        tmp_path,
        "sid-live-delete",
        [
            ("user", "q0", None),
            ("assistant", "a0", {"answers": "q0"}),
            ("user", "q1", None),
            ("assistant", "a1", {"answers": "q1"}),
        ],
    )
    session.acp_last_user_msg_index = 1  # this tab answered q0 and q1 itself
    manager = LogManager.load(conversation_id, lock=False)
    manager.edit([m for m in manager.log.messages if m.content != "q0"])
    manager.append(Message("user", "q2"))
    manager.write()
    try:
        _run(sessions_mod._acp_step(conversation_id, session, tmp_path))
        assert _questions_prompted(created, {"q0", "q1", "q2"}) == ["q2"]
    finally:
        with SessionManager._lock:
            SessionManager._sessions.pop("sid-live-delete", None)
            SessionManager._conversation_sessions[conversation_id].discard(
                "sid-live-delete"
            )


def test_acp_step_deleting_same_timestamp_prompt_keeps_later_pending(
    monkeypatch, client: FlaskClient, tmp_path
):
    """p0, p1 and p2 share a timestamp; p0 and p1 were answered. Deleting p0
    must not renumber p1's or p2's identity, so p2 is still prompted."""
    from datetime import datetime, timezone

    import gptme.server.session_step as sessions_mod
    from gptme.logmanager import LogManager
    from gptme.server.api_v2_sessions import SessionManager

    same = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    conversation_id, session, created = _acp_session_over_log(
        monkeypatch,
        client,
        tmp_path,
        "sid-same-ts-delete",
        [
            ("user", "p0", {"ts": same}),
            ("user", "p1", {"ts": same}),
            ("user", "p2", {"ts": same}),
            ("assistant", "a0", {"answers": "p0"}),
            ("assistant", "a1", {"answers": "p1"}),
        ],
    )
    manager = LogManager.load(conversation_id, lock=False)
    manager.edit([m for m in manager.log.messages if m.content != "p0"])
    manager.write()
    session.acp_last_user_msg_index = -1
    try:
        _run(sessions_mod._acp_step(conversation_id, session, tmp_path))
        assert _questions_prompted(created, {"p0", "p1", "p2"}) == ["p2"]
    finally:
        with SessionManager._lock:
            SessionManager._sessions.pop("sid-same-ts-delete", None)
            SessionManager._conversation_sessions[conversation_id].discard(
                "sid-same-ts-delete"
            )


def test_acp_step_editing_an_answered_prompt_does_not_replay_it(
    monkeypatch, client: FlaskClient, tmp_path
):
    """Save (without re-run) keeps the reply but rewrites the prompt text. The
    prompt's identity must survive that edit, or ACP re-prompts an answered
    prompt and repeats its side effects."""
    from dataclasses import replace

    import gptme.server.session_step as sessions_mod
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.server.api_v2_sessions import SessionManager

    # Start with an untagged prompt and let the step answer it, so the test
    # fails if the step stops persisting prompt IDs.
    conversation_id, session, created = _acp_session_over_log(
        monkeypatch,
        client,
        tmp_path,
        "sid-edit",
        [("user", "deploy prod", None)],
        seed_prompt_ids=False,
    )
    _run(sessions_mod._acp_step(conversation_id, session, tmp_path))
    assert _questions_prompted(created, {"deploy prod"}) == ["deploy prod"]
    sent_before = sum(len(c.prompt_calls) for c in created)

    persisted = LogManager.load(conversation_id, lock=False)
    prompt_index = next(
        i for i, m in enumerate(persisted.log.messages) if m.content == "deploy prod"
    )
    assert (persisted.log.messages[prompt_index].metadata or {}).get("acp_prompt_id"), (
        "the prompt identity must be persisted when the reply is written"
    )

    manager = LogManager.load(conversation_id, lock=False)
    msgs = list(manager.log.messages)
    manager.edit(
        [
            replace(m, content="deploy production") if i == prompt_index else m
            for i, m in enumerate(msgs)
        ]
    )
    manager.append(Message("user", "now check logs"))
    manager.write()
    session.acp_last_user_msg_index = -1
    try:
        _run(sessions_mod._acp_step(conversation_id, session, tmp_path))
        sent = [call[1] for c in created for call in c.prompt_calls]
        assert [
            q
            for q in sent[sent_before:]
            if q.startswith("deploy") or q == "now check logs"
        ] == ["now check logs"]
    finally:
        with SessionManager._lock:
            SessionManager._sessions.pop("sid-edit", None)
            SessionManager._conversation_sessions[conversation_id].discard("sid-edit")


def test_acp_step_surrogate_prompt_does_not_stick_generating(
    monkeypatch, client: FlaskClient, tmp_path
):
    """A stored message with an unpaired surrogate round-trips through the log
    but cannot be UTF-8 encoded. It must not break the answered-cursor scan:
    the step prompts the next message and the reservation is released."""
    import gptme.server.session_step as sessions_mod
    from gptme.server.api_v2_sessions import SessionManager

    bad = "\ud83d"  # truncated emoji, accepted by JSON parsing
    conversation_id, session, created = _acp_session_over_log(
        monkeypatch,
        client,
        tmp_path,
        "sid-surrogate",
        [
            ("user", bad, None),
            ("assistant", "answered", {"answers": bad}),
            ("user", "next question", None),
        ],
    )
    session.generating = True
    session.generating_since = None
    try:
        _run(sessions_mod._acp_step(conversation_id, session, tmp_path))
        assert _questions_prompted(created, {bad, "next question"}) == ["next question"]
        assert not session.generating
    finally:
        with SessionManager._lock:
            SessionManager._sessions.pop("sid-surrogate", None)
            SessionManager._conversation_sessions[conversation_id].discard(
                "sid-surrogate"
            )


def test_acp_step_cursor_failure_releases_reservation(
    monkeypatch, client: FlaskClient, tmp_path
):
    """An unexpected failure while deriving the answered cursor must release
    the generating reservation and emit step_complete, not escape the cleanup
    boundary and leave the conversation marked as generating."""
    import gptme.server.session_step as sessions_mod
    from gptme.server.api_v2_sessions import SessionManager

    conversation_id, session, created = _acp_session_over_log(
        monkeypatch,
        client,
        tmp_path,
        "sid-cursor-boom",
        [
            ("user", "q0", None),
            ("assistant", "a0", {"answers": "q0"}),
            ("user", "q1", None),
        ],
    )

    def _boom(_messages):
        raise RuntimeError("cursor scan failed")

    monkeypatch.setattr(sessions_mod, "_acp_answered_cursor", _boom)
    session.generating = True
    session.generating_since = None
    try:
        _run(sessions_mod._acp_step(conversation_id, session, tmp_path))
        assert not session.generating
        assert session.events[-1]["type"] == "step_complete"
    finally:
        with SessionManager._lock:
            SessionManager._sessions.pop("sid-cursor-boom", None)
            SessionManager._conversation_sessions[conversation_id].discard(
                "sid-cursor-boom"
            )


@pytest.mark.parametrize("interrupted", [False, True])
def test_acp_step_rechecks_ownership_and_prompts_after_locked_reload(
    monkeypatch, client: FlaskClient, tmp_path, interrupted
):
    """A deletion between loads must not replay a surviving answered prompt.

    An interrupted worker must also leave a replacement step's log and
    generating reservation alone, even when new prompts need IDs.
    """
    from contextlib import contextmanager

    import gptme.server.session_step as sessions_mod
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.server.api_v2_sessions import SessionManager

    sid = "sid-reload-race"
    conversation_id, session, created = _acp_session_over_log(
        monkeypatch,
        client,
        tmp_path,
        sid,
        [
            ("user", "q0", None),
            ("assistant", "a0", {"answers": "q0"}),
            ("user", "q1", None),
            ("assistant", "a1", {"answers": "q1"}),
        ],
    )
    original_lock = SessionManager.conversation_lock
    changed = False

    @contextmanager
    def _delete_before_reload(cid):
        nonlocal changed
        with original_lock(cid):
            if not changed:
                changed = True
                manager = LogManager.load(cid, lock=False)
                manager.edit([m for m in manager.log.messages if m.content != "q0"])
                if interrupted:
                    with session.step_lock:
                        session.step_seq += 1
                        session.generating = True
                    manager.append(Message("user", "replacement question"))
                manager.write()
            yield

    monkeypatch.setattr(SessionManager, "conversation_lock", _delete_before_reload)
    try:
        _run(sessions_mod._acp_step(conversation_id, session, tmp_path))
        assert changed
        assert _questions_prompted(created, {"q0", "q1", "replacement question"}) == []
        if interrupted:
            assert session.generating
            assert not any(e["type"] == "step_complete" for e in session.events)
            messages = LogManager.load(conversation_id, lock=False).log.messages
            replacement = next(
                m for m in messages if m.content == "replacement question"
            )
            assert not (replacement.metadata or {}).get("acp_prompt_id")
    finally:
        with SessionManager._lock:
            SessionManager._sessions.pop(sid, None)
            SessionManager._conversation_sessions[conversation_id].discard(sid)


def test_acp_step_new_identical_prompt_does_not_reuse_surviving_id(
    monkeypatch, client: FlaskClient, tmp_path
):
    """Deleting a duplicate must not make its survivor's ID available again."""
    from dataclasses import replace

    import gptme.server.session_step as sessions_mod
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.server.api_v2_sessions import SessionManager

    sid = "sid-reused-id"
    conversation_id, session, created = _acp_session_over_log(
        monkeypatch, client, tmp_path, sid, [("user", "same question", None)]
    )
    manager = LogManager.load(conversation_id, lock=False)
    first = sessions_mod._acp_prompts(manager.log.messages)[0]
    second = replace(first, metadata=None)
    second_id = sessions_mod._acp_prompt_ids([first, second])[1]
    second = replace(second, metadata={"acp_prompt_id": second_id})
    manager.append(second)
    manager.append(
        Message("assistant", "answered", metadata={"acp_answered_user_id": second_id})
    )
    manager.write()
    manager.edit([m for m in manager.log.messages if m is not first])
    manager.append(replace(first, metadata=None))
    manager.write()
    try:
        _run(sessions_mod._acp_step(conversation_id, session, tmp_path))
        assert _questions_prompted(created, {"same question"}) == ["same question"]
        prompts = sessions_mod._acp_prompts(
            LogManager.load(conversation_id, lock=False).log.messages
        )
        ids = sessions_mod._acp_prompt_ids(prompts)
        assert ids[0] == second_id
        assert len(set(ids)) == len(ids) == 2
    finally:
        with SessionManager._lock:
            SessionManager._sessions.pop(sid, None)
            SessionManager._conversation_sessions[conversation_id].discard(sid)


def _drop_acp_session(conversation_id, sid):
    from gptme.server.api_v2_sessions import SessionManager

    with SessionManager._lock:
        SessionManager._sessions.pop(sid, None)
        SessionManager._conversation_sessions[conversation_id].discard(sid)


def test_acp_step_replacement_prompt_does_not_reuse_reply_referenced_id(
    monkeypatch, client: FlaskClient, tmp_path
):
    """A deleted prompt's ID stays taken while a reply still references it.

    Replacing the prompt with one of the same text and timestamp used to give
    the new prompt the deleted prompt's ID, so the old reply marked it
    answered and ACP never sent it, wherever the reply sat in the log.
    """
    from dataclasses import replace

    import gptme.server.session_step as sessions_mod
    from gptme.logmanager import LogManager

    sid = "sid-reply-referenced-id"
    conversation_id, session, created = _acp_session_over_log(
        monkeypatch,
        client,
        tmp_path,
        sid,
        [
            ("user", "same question", None),
            ("assistant", "answered", {"answers": "same question"}),
        ],
    )
    manager = LogManager.load(conversation_id, lock=False)
    old = sessions_mod._acp_prompts(manager.log.messages)[0]
    old_id = (old.metadata or {}).get("acp_prompt_id")
    assert old_id
    manager.edit([m for m in manager.log.messages if m is not old])
    manager.append(replace(old, metadata=None))
    manager.write()
    try:
        _run(sessions_mod._acp_step(conversation_id, session, tmp_path))
        assert _questions_prompted(created, {"same question"}) == ["same question"]
        prompts = sessions_mod._acp_prompts(
            LogManager.load(conversation_id, lock=False).log.messages
        )
        assert (prompts[0].metadata or {}).get("acp_prompt_id") not in (None, old_id)
    finally:
        _drop_acp_session(conversation_id, sid)


def test_acp_answered_cursor_ignores_ui_only_assistant_messages():
    """A ``ui_only`` status message is not a reply and answers nothing."""
    from gptme.message import Message
    from gptme.server.session_step import _acp_answered_cursor

    messages = [
        Message("user", "run task"),
        Message("assistant", "Working...", ui_only=True),
    ]
    assert _acp_answered_cursor(messages) == -1
    assert _acp_answered_cursor([*messages, Message("assistant", "done")]) == 0


def test_acp_step_stale_worker_keeps_replacement_update_callback(
    monkeypatch, client: FlaskClient, tmp_path
):
    """An interrupted step must not clear the callback its replacement installed."""
    import gptme.server.session_step as sessions_mod

    sid = "sid-callback-owner"
    conversation_id, session, created = _acp_session_over_log(
        monkeypatch, client, tmp_path, sid, [("user", "first question", None)]
    )

    async def replacement_callback(session_id, update):
        return None

    original_prompt = _DummyClient.prompt

    async def interrupted_prompt(self, session_id, message, max_tokens=None):
        # Interrupt + /step while this prompt is in flight: the replacement
        # reserves a new step and installs its own streaming callback.
        session.step_seq += 1
        session.acp_runtime.set_on_update(replacement_callback)
        return await original_prompt(self, session_id, message, max_tokens)

    monkeypatch.setattr(_DummyClient, "prompt", interrupted_prompt)
    try:
        _run(sessions_mod._acp_step(conversation_id, session, tmp_path))
        assert _questions_prompted(created, {"first question"}) == ["first question"]
        assert session.acp_runtime._on_update is replacement_callback
    finally:
        _drop_acp_session(conversation_id, sid)


@pytest.mark.parametrize("delete_reply", [False, True])
def test_acp_step_retries_gap_before_answered_prompt(
    monkeypatch, client: FlaskClient, tmp_path, delete_reply
):
    """A tagged answer to q1 must not hide an unanswered q0."""
    import gptme.server.session_step as sessions_mod
    from gptme.logmanager import LogManager

    sid = "sid-answer-gap"
    log: list[tuple[str, str, dict[str, str] | None]] = [
        ("user", "q0", None),
        ("user", "q1", None),
    ]
    if delete_reply:
        log.append(("assistant", "a0", {"answers": "q0"}))
    log.append(("assistant", "a1", {"answers": "q1"}))
    conversation_id, session, created = _acp_session_over_log(
        monkeypatch, client, tmp_path, sid, log
    )
    if delete_reply:
        manager = LogManager.load(conversation_id, lock=False)
        manager.edit([m for m in manager.log.messages if m.content != "a0"])
        manager.write()
    try:
        _run(sessions_mod._acp_step(conversation_id, session, tmp_path))
        assert _questions_prompted(created, {"q0", "q1"}) == ["q0"]
        # The gap is now answered; a reconnect must not replay either prompt.
        session.acp_last_user_msg_index = -1
        _run(sessions_mod._acp_step(conversation_id, session, tmp_path))
        assert _questions_prompted(created, {"q0", "q1"}) == ["q0"]
    finally:
        _drop_acp_session(conversation_id, sid)


def test_acp_step_interrupted_reply_is_saved_but_not_followed_by_next_prompt(
    monkeypatch, client: FlaskClient, tmp_path
):
    """A revoked step keeps the reply its prompt produced, starts nothing else,
    and the next step neither re-runs that prompt nor skips the unsent one."""
    import gptme.server.session_step as sessions_mod
    from gptme.logmanager import LogManager

    sid = "sid-revoked-reply"
    conversation_id, session, created = _acp_session_over_log(
        monkeypatch,
        client,
        tmp_path,
        sid,
        [("user", "q0", None), ("user", "q1", None)],
    )
    original_prompt = _DummyClient.prompt

    async def interrupted_prompt(self, session_id, message, max_tokens=None):
        # The default ACP client returns only ``stop_reason``; the reply text
        # arrives as streaming updates. A text-bearing response here would hide
        # a fix that falls back to an empty extraction.
        await original_prompt(self, session_id, message, max_tokens)
        with session.step_lock:
            session.step_seq += 1
            session.generating = True
        return SimpleNamespace(stop_reason="end_turn")

    monkeypatch.setattr(_DummyClient, "prompt", interrupted_prompt)
    try:
        _run(sessions_mod._acp_step(conversation_id, session, tmp_path))
        messages = LogManager.load(conversation_id, lock=False).log.messages
        q0_id = next(
            (m.metadata or {}).get("acp_prompt_id")
            for m in messages
            if m.role == "user" and m.content == "q0"
        )
        replies = [
            m for m in messages if (m.metadata or {}).get("acp_answered_user_id")
        ]
        assert len(replies) == 1
        assert (replies[0].metadata or {}).get("acp_answered_user_id") == q0_id
        assert (replies[0].metadata or {}).get("acp_interrupted") is True
        # The reply the agent produced is kept, not an empty placeholder.
        assert replies[0].content == "hello world"
        assert not any((m.metadata or {}).get("acp_prompt_sent") for m in messages)
        assert _questions_prompted(created, {"q0", "q1"}) == ["q0"]
        # The replacement owns the reservation and the completion events.
        assert session.generating
        assert not any(
            e["type"] in {"generation_complete", "step_complete"}
            for e in session.events
        )
        assert any(e["type"] == "message_added" for e in session.events)
        assert session.acp_runtime._on_update is None
        # A subsequent owner runs only the prompt that was never sent.
        monkeypatch.setattr(_DummyClient, "prompt", original_prompt)
        _run(sessions_mod._acp_step(conversation_id, session, tmp_path))
        assert _questions_prompted(created, {"q0", "q1"}) == ["q0", "q1"]
    finally:
        _drop_acp_session(conversation_id, sid)


def test_acp_step_revoked_while_queued_leaves_prompt_unsent(
    monkeypatch, client: FlaskClient, tmp_path
):
    """A replacement step interrupted while its prompt waits behind the
    interrupted one never sends it, and leaves it unmarked for the next step."""
    import asyncio

    import gptme.server.session_step as sessions_mod
    from gptme.logmanager import LogManager

    sid = "sid-revoked-queued"
    conversation_id, session, created = _acp_session_over_log(
        monkeypatch,
        client,
        tmp_path,
        sid,
        [("user", "q0", None), ("user", "q1", None)],
    )

    async def scenario() -> list[str]:
        first_started = threading.Event()
        first_may_finish = threading.Event()
        sent: list[str] = []

        async def slow_prompt(self, session_id, message, max_tokens=None):
            sent.append(message)
            first_started.set()
            while not first_may_finish.is_set():
                await asyncio.sleep(0.01)
            return SimpleNamespace(output=[_DummyBlock("zero")])

        monkeypatch.setattr(_DummyClient, "prompt", slow_prompt)
        first = asyncio.create_task(
            sessions_mod._acp_step(conversation_id, session, tmp_path)
        )
        while not first_started.is_set():
            await asyncio.sleep(0.01)
        with session.step_lock:
            session.step_seq += 1
            session.generating = True
        second = asyncio.create_task(
            sessions_mod._acp_step(conversation_id, session, tmp_path)
        )
        await asyncio.sleep(0.1)
        # A second interrupt revokes the replacement while it is queued.
        with session.step_lock:
            session.step_seq += 1
        first_may_finish.set()
        await first
        await second
        return sent

    sent = _run(scenario())
    assert sent == ["q0"]
    messages = LogManager.load(conversation_id, lock=False).log.messages
    q1 = next(m for m in messages if m.role == "user" and m.content == "q1")
    assert not (q1.metadata or {}).get("acp_prompt_sent")
    assert not any(
        m.role == "assistant"
        and (m.metadata or {}).get("acp_answered_user_id")
        == (q1.metadata or {}).get("acp_prompt_id")
        for m in messages
    )


def test_acp_step_replacement_reply_excludes_interrupted_prompt_tail(
    monkeypatch, client: FlaskClient, tmp_path
):
    """A revoked prompt's stream tail arrives after the replacement step has
    installed its callback. The replacement must still save only its own reply.

    Prompts are serialized on the runtime, so the replacement's prompt is only
    sent once the interrupted one returns; its step callback is installed
    earlier, while the interrupted prompt is still streaming."""
    import asyncio

    import gptme.server.session_step as sessions_mod
    from gptme.logmanager import LogManager

    sid = "sid-revoked-tail"
    conversation_id, session, created = _acp_session_over_log(
        monkeypatch,
        client,
        tmp_path,
        sid,
        [("user", "q0", None), ("user", "q1", None)],
    )

    async def wait_for(event: threading.Event) -> None:
        # The client's prompt coroutine runs on the runtime's own loop thread,
        # so the gates must be thread-safe, not loop-bound.
        while not event.is_set():
            await asyncio.sleep(0.01)

    async def scenario() -> None:
        first_started = threading.Event()
        first_may_finish = threading.Event()
        second_started = threading.Event()
        second_may_finish = threading.Event()

        async def two_turn_prompt(self, session_id, message, max_tokens=None):
            self.prompt_calls.append((session_id, message))
            if message == "q0":
                if self._on_update is not None:
                    await self._on_update(session_id, {"text": "zero "})
                first_started.set()
                await wait_for(first_may_finish)
                # This tail arrives after the replacement step installed its
                # callback, so it is forwarded to the replacement step.
                if self._on_update is not None:
                    await self._on_update(session_id, {"text": "tail"})
                return SimpleNamespace(stop_reason="end_turn")
            second_started.set()
            await wait_for(second_may_finish)
            # The replacement's own reply, carried by the response.
            return SimpleNamespace(output=[_DummyBlock("one")])

        monkeypatch.setattr(_DummyClient, "prompt", two_turn_prompt)

        first = asyncio.create_task(
            sessions_mod._acp_step(conversation_id, session, tmp_path)
        )
        await wait_for(first_started)
        # Interrupt + /step: the replacement reserves a new epoch.
        with session.step_lock:
            session.step_seq += 1
            session.generating = True
        second = asyncio.create_task(
            sessions_mod._acp_step(conversation_id, session, tmp_path)
        )
        # The replacement's prompt waits behind the interrupted one: the
        # agent still runs that turn, and updates carry no prompt id.
        await asyncio.sleep(0.1)
        assert not second_started.is_set()
        # Queued is not sent: a restart now must still send q1 later.
        queued = LogManager.load(conversation_id, lock=False).log.messages
        assert not any(
            (m.metadata or {}).get("acp_prompt_sent")
            for m in queued
            if m.content == "q1"
        )
        first_may_finish.set()
        await first
        await wait_for(second_started)
        second_may_finish.set()
        await second

    try:
        _run(scenario())
        messages = LogManager.load(conversation_id, lock=False).log.messages
        q0_id = next(
            (m.metadata or {}).get("acp_prompt_id")
            for m in messages
            if m.role == "user" and m.content == "q0"
        )
        q1_id = next(
            (m.metadata or {}).get("acp_prompt_id")
            for m in messages
            if m.role == "user" and m.content == "q1"
        )
        replies = {
            (m.metadata or {}).get("acp_answered_user_id"): m
            for m in messages
            if (m.metadata or {}).get("acp_answered_user_id")
        }
        # The revoked step keeps the reply its prompt streamed, including the
        # tail it produced after the callback swap.
        assert replies[q0_id].content == "zero tail"
        assert (replies[q0_id].metadata or {}).get("acp_interrupted") is True
        # The replacement's answer is its own reply, not that tail again.
        assert replies[q1_id].content == "one"
        # q1 already followed q0, so the revoked reply sits directly after its
        # own prompt instead of being appended after q1.
        assert [m.content for m in messages if m.role in ("user", "assistant")] == [
            "q0",
            "zero tail",
            "q1",
            "one",
        ]
    finally:
        _drop_acp_session(conversation_id, sid)


def test_acp_answered_indices_mixed_tagged_and_untagged_replies():
    """An untagged reply (a normal step) answers every earlier prompt, including
    one before a tagged ACP reply; a later prompt stays pending."""
    from gptme.message import Message
    from gptme.server.session_step import _acp_answered_indices

    messages = [
        Message("user", "q0", metadata={"acp_prompt_id": "p0"}),
        Message("user", "q1", metadata={"acp_prompt_id": "p1"}),
        Message("assistant", "a1", metadata={"acp_answered_user_id": "p1"}),
        Message("user", "q2", metadata={"acp_prompt_id": "p2"}),
    ]
    # q0 is a real gap before the tagged answer to q1.
    assert _acp_answered_indices(messages) == {1}
    mixed = [*messages, Message("assistant", "non-ACP reply")]
    assert _acp_answered_indices(mixed) == {0, 1, 2}
    pending = [*mixed, Message("user", "q3", metadata={"acp_prompt_id": "p3"})]
    assert _acp_answered_indices(pending) == {0, 1, 2}


@pytest.mark.parametrize(
    ("interrupted", "has_output"), [(True, False), (True, True), (False, True)]
)
def test_acp_step_only_publishes_post_hook_output_while_owned(
    monkeypatch: pytest.MonkeyPatch,
    client: FlaskClient,
    tmp_path: Path,
    interrupted: bool,
    has_output: bool,
) -> None:
    from gptme.hooks import HookType
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.server import session_step

    sid = "sid-revoked-post-hook"
    conversation_id, session, _ = _acp_session_over_log(
        monkeypatch, client, tmp_path, sid, [("user", "question", None)]
    )

    def post_hook(hook_type: HookType, **kwargs: object) -> list[Message]:
        if hook_type is HookType.TURN_POST:
            if interrupted:
                with session.step_lock:
                    session.step_seq += 1
                    session.generating = True
            if has_output:
                return [Message("system", "post-hook output")]
        return []

    monkeypatch.setattr(session_step, "trigger_hook", post_hook)
    try:
        _run(session_step._acp_step(conversation_id, session, tmp_path))

        messages = LogManager.load(conversation_id, lock=False).log.messages
        assert any((m.metadata or {}).get("acp_answered_user_id") for m in messages)
        hook_outputs = [m.content for m in messages if m.content == "post-hook output"]
        events = [event["type"] for event in session.events]
        if interrupted:
            assert not hook_outputs
            assert session.generating
            assert "generation_complete" not in events
            assert "step_complete" not in events
        else:
            assert hook_outputs == ["post-hook output"]
            assert events.count("generation_complete") == 1
    finally:
        _drop_acp_session(conversation_id, sid)


@pytest.mark.parametrize("fails", [False, True])
def test_acp_step_clears_sent_mark_unless_interrupted(
    monkeypatch, client: FlaskClient, tmp_path, fails
):
    """The sent mark must not outlive a saved reply (deleting it regenerates) or a
    failed prompt (it is retried)."""
    import gptme.server.session_step as sessions_mod
    from gptme.logmanager import LogManager

    sid = f"sid-sent-mark-{fails}"
    conversation_id, session, created = _acp_session_over_log(
        monkeypatch, client, tmp_path, sid, [("user", "q0", None)]
    )
    original_prompt = _DummyClient.prompt

    async def prompt(self, session_id, message, max_tokens=None):
        sent = LogManager.load(conversation_id, lock=False).log.messages
        assert any((m.metadata or {}).get("acp_prompt_sent") for m in sent)
        response = await original_prompt(self, session_id, message, max_tokens)
        if fails:
            raise RuntimeError("agent failed")
        return response

    monkeypatch.setattr(_DummyClient, "prompt", prompt)
    try:
        _run(sessions_mod._acp_step(conversation_id, session, tmp_path))
        messages = LogManager.load(conversation_id, lock=False).log.messages
        assert not any((m.metadata or {}).get("acp_prompt_sent") for m in messages)
        assert (sessions_mod._acp_answered_cursor(messages) == -1) is fails
        assert _questions_prompted(created, {"q0"}) == ["q0"]
    finally:
        _drop_acp_session(conversation_id, sid)


def test_acp_history_only_includes_recent_visible_text() -> None:
    from gptme.message import Message
    from gptme.server.session_step import _acp_prompt_with_history

    prompt = Message("user", "Now answer this.")
    messages = [
        *(Message("user", f"turn {i}") for i in range(30)),
        Message("assistant", "private", hide=True),
        Message("assistant", "status", ui_only=True),
        Message("user", "voice", metadata={"voice_call": {"call_sid": "fixture"}}),
        prompt,
        Message("assistant", "later turn"),
    ]
    framed = _acp_prompt_with_history(messages, prompt)
    assert json.loads(framed.splitlines()[1]) == [
        {"role": "user", "content": f"turn {i}"} for i in range(6, 30)
    ]
    assert framed.endswith(prompt.content)


def test_acp_history_keeps_the_tail_within_the_character_budget() -> None:
    from gptme.message import Message
    from gptme.server.session_step import _acp_prompt_with_history

    prompt = Message("user", "Now answer this.")
    messages = [
        Message("user", "old"),
        Message("assistant", "discard" + "x" * 16_000),
        Message("user", "recent"),
        prompt,
    ]
    framed = _acp_prompt_with_history(messages, prompt)
    assert json.loads(framed.splitlines()[1]) == [
        {"role": "assistant", "content": "x" * 15_994},
        {"role": "user", "content": "recent"},
    ]


def test_acp_history_requires_the_original_prompt_in_the_snapshot() -> None:
    from gptme.message import Message
    from gptme.server.session_step import _acp_prompt_with_history

    prompt = Message("user", "Now answer this.")
    assert (
        _acp_prompt_with_history([Message("user", "later turn")], prompt)
        == prompt.content
    )


def test_enabling_acp_hands_off_history_in_one_prompt(monkeypatch, client, tmp_path):
    from gptme.server.api_v2_sessions import SessionManager
    from gptme.server.session_step import _acp_step

    sid = "sid-enable-acp-history"
    conversation_id, session, clients = _acp_session_over_log(
        monkeypatch,
        client,
        tmp_path,
        sid,
        [
            ("user", "The previous run was for workspace Orion.", None),
            ("system", "tool transcript should stay local", None),
            ("assistant", "I recorded the Orion plan.", None),
            ("user", "What was the workspace again?", None),
            ("user", "What should I do next?", None),
        ],
    )
    session.acp_send_history = True

    try:
        _run(_acp_step(conversation_id, session, tmp_path))
        calls = [prompt for c in clients for _, prompt in c.prompt_calls]
        assert len(calls) == 2
        assert "The previous run was for workspace Orion." in calls[0]
        assert "I recorded the Orion plan." in calls[0]
        assert "tool transcript should stay local" not in calls[0]
        assert calls[0].endswith("What was the workspace again?")
        assert calls[1] == "What should I do next?"
    finally:
        with SessionManager._lock:
            SessionManager._sessions.pop(sid, None)
            SessionManager._conversation_sessions[conversation_id].discard(sid)


def test_revoked_reply_follows_its_prompt_in_untagged_full_history(
    tmp_path: Path, monkeypatch
):
    """On a compacted view the prompt ID is saved only in the view, so the
    branch copy holds the prompt untagged. The reply must still land after it
    there, not after the newer question."""
    from gptme.logmanager import Log, LogManager
    from gptme.message import Message
    from gptme.server.session_models import SessionManager
    from gptme.server.session_step import (
        _assign_acp_prompt_ids,
        _save_revoked_acp_reply,
    )

    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    monkeypatch.setattr(SessionManager, "add_event", lambda *a, **k: None)
    manager = LogManager(logdir=tmp_path / "logs" / "conv")
    manager.append(Message("user", "early"))
    q0 = Message("user", "q0")
    manager.append(q0)
    manager.create_view("compacted-001", Log([Message("system", "summary"), q0]))
    manager.switch_view("compacted-001")
    messages, _ = _assign_acp_prompt_ids(manager.log.messages)
    manager.log = manager.log.replace(messages=messages)
    prompt_id = (messages[1].metadata or {})["acp_prompt_id"]
    manager.append(Message("user", "q1"))

    reply = Message("assistant", "a0", metadata={"acp_answered_user_id": prompt_id})
    _save_revoked_acp_reply(
        manager, cast(Any, SimpleNamespace(conversation_id="conv")), prompt_id, reply
    )

    assert [m.content for m in manager.log] == ["summary", "q0", "a0", "q1"]
    manager.switch_to_master()
    assert [m.content for m in manager.log] == ["early", "q0", "a0", "q1"]


def test_acp_prompt_ids_persist_beyond_compacted_view(tmp_path, monkeypatch):
    """gptme/gptme#5453: an ID assigned under a compacted view reaches full history.

    Before the fix the ID was written only to the view. On full history the
    untagged prompt was re-derived to the next ordinal (its reply reserves the
    original), so the prompt read as unanswered and would be answered twice.
    """
    import gptme.server.session_step as sessions_mod
    from gptme.logmanager import Log, LogManager
    from gptme.message import Message

    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    manager = LogManager(logdir=tmp_path / "logs" / "acp-view")
    manager.append(Message("user", "early"))
    q0 = Message("user", "q0")
    manager.append(q0)
    manager.create_view("compacted-001", Log([Message("system", "summary"), q0]))
    manager.switch_view("compacted-001")

    sessions_mod._persist_acp_prompt_ids(manager)
    (prompt_id,) = [
        m.metadata["acp_prompt_id"]
        for m in manager.log.messages
        if m.content == "q0" and m.metadata
    ]
    sessions_mod._set_acp_prompt_sent(manager, prompt_id, True)
    manager.append(
        Message("assistant", "a0", metadata={"acp_answered_user_id": prompt_id})
    )

    manager.switch_to_master()
    sessions_mod._persist_acp_prompt_ids(manager)
    full = manager.log.messages
    (q0_full,) = [m for m in full if m.content == "q0"]
    assert (q0_full.metadata or {}).get("acp_prompt_id") == prompt_id
    assert (q0_full.metadata or {}).get("acp_prompt_sent") is True
    # Prompt ordinals, not message indices: "early" is prompt 0, q0 is prompt 1.
    assert 1 in sessions_mod._acp_answered_indices(full)

    # The tag is on disk too, not only in memory.
    reloaded = LogManager.load(manager.logdir.name, lock=False)
    reloaded.switch_to_master()
    (q0_disk,) = [m for m in reloaded.log.messages if m.content == "q0"]
    assert (q0_disk.metadata or {}).get("acp_prompt_id") == prompt_id


def _acp_view_manager(tmp_path, monkeypatch, name="acp-copies"):
    from gptme.logmanager import LogManager

    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    return LogManager(logdir=tmp_path / "logs" / name)


def _ids(messages, content):
    return [
        (m.metadata or {}).get("acp_prompt_id")
        for m in messages
        if m.content == content
    ]


def test_acp_prompt_id_not_copied_to_duplicates_outside_the_view(tmp_path, monkeypatch):
    """Two identical prompts in full history, one kept by the view: neither
    branch copy may take the kept prompt's ID, and a stored ID is never replaced."""
    from datetime import datetime, timezone

    import gptme.server.session_step as sessions_mod
    from gptme.logmanager import Log
    from gptme.message import Message

    manager = _acp_view_manager(tmp_path, monkeypatch)
    ts = datetime(2026, 1, 1, tzinfo=timezone.utc)
    manager.append(
        Message("user", "same", timestamp=ts, metadata={"acp_prompt_id": "old"})
    )
    later = Message("user", "same", timestamp=ts)
    manager.append(later)
    manager.create_view("compacted-001", Log([Message("system", "summary"), later]))
    manager.switch_view("compacted-001")

    sessions_mod._persist_acp_prompt_ids(manager)
    (view_id,) = _ids(manager.log.messages, "same")
    assert view_id
    manager.switch_to_master()
    assert _ids(manager.log.messages, "same") == ["old", None]


def test_acp_prompt_ids_copied_when_none_is_new(tmp_path, monkeypatch):
    """A log saved before IDs were copied: tagged view, untagged branch."""
    import gptme.server.session_step as sessions_mod
    from gptme.logmanager import Log
    from gptme.message import Message

    manager = _acp_view_manager(tmp_path, monkeypatch)
    q0 = Message("user", "q0")
    manager.append(q0)
    manager.create_view("compacted-001", Log([Message("system", "summary"), q0]))
    manager.switch_view("compacted-001")
    messages, _ = sessions_mod._assign_acp_prompt_ids(manager.log.messages)
    manager.log = manager.log.replace(messages=messages)
    manager.write()
    (prompt_id,) = _ids(manager.log.messages, "q0")

    sessions_mod._persist_acp_prompt_ids(manager)
    manager.switch_to_master()
    assert _ids(manager.log.messages, "q0") == [prompt_id]


def test_acp_prompt_ids_reach_inactive_views(tmp_path, monkeypatch):
    """Running on full history tags the prompt in a stored view too, so
    switching back to that view does not re-derive a different ID."""
    import gptme.server.session_step as sessions_mod
    from gptme.logmanager import Log
    from gptme.message import Message

    manager = _acp_view_manager(tmp_path, monkeypatch)
    q0 = Message("user", "q0")
    manager.append(q0)
    manager.create_view("compacted-001", Log([Message("system", "summary"), q0]))
    manager.switch_to_master()

    sessions_mod._persist_acp_prompt_ids(manager)
    (prompt_id,) = _ids(manager.log.messages, "q0")
    manager.switch_view("compacted-001")
    assert _ids(manager.log.messages, "q0") == [prompt_id]


def test_acp_sent_mark_skips_ambiguous_untagged_copies(tmp_path, monkeypatch):
    """An imported pair of identical prompts stays untagged in full history, so
    the sent mark lands only on the view's tagged copy. Guessing a copy could
    skip a prompt the agent never saw; a re-send is the safe failure (#5500)."""
    from datetime import datetime, timezone

    import gptme.server.session_step as sessions_mod
    from gptme.logmanager import Log
    from gptme.message import Message

    manager = _acp_view_manager(tmp_path, monkeypatch)
    ts = datetime(2026, 1, 1, tzinfo=timezone.utc)
    manager.append(Message("user", "same", timestamp=ts))
    later = Message("user", "same", timestamp=ts)
    manager.append(later)
    manager.create_view("compacted-001", Log([Message("system", "summary"), later]))
    manager.switch_view("compacted-001")
    sessions_mod._persist_acp_prompt_ids(manager)
    (view_id,) = _ids(manager.log.messages, "same")

    sessions_mod._set_acp_prompt_sent(manager, view_id, True)

    (view_prompt,) = [m for m in manager.log.messages if m.content == "same"]
    assert (view_prompt.metadata or {}).get("acp_prompt_sent") is True
    manager.switch_to_master()
    assert _ids(manager.log.messages, "same") == [None, None]
    assert not any(
        (m.metadata or {}).get("acp_prompt_sent")
        for m in manager.log.messages
        if m.content == "same"
    )


def test_acp_prompt_sent_clear_is_saved_with_the_reply(tmp_path, monkeypatch):
    """Clearing the sent mark must not reach disk before the reply does."""
    import gptme.server.session_step as sessions_mod
    from gptme.logmanager import LogManager
    from gptme.message import Message

    manager = _acp_view_manager(tmp_path, monkeypatch)
    manager.append(Message("user", "q0"))
    sessions_mod._persist_acp_prompt_ids(manager)
    (prompt_id,) = _ids(manager.log.messages, "q0")
    sessions_mod._set_acp_prompt_sent(manager, prompt_id, True)
    manager.write()

    sessions_mod._set_acp_prompt_sent(manager, prompt_id, False)
    # A crash here must leave the prompt marked sent on disk.
    reloaded = LogManager.load(manager.logdir.name, lock=False)
    (q0,) = [m for m in reloaded.log.messages if m.content == "q0"]
    assert (q0.metadata or {}).get("acp_prompt_sent") is True


@pytest.mark.parametrize("owner", ["other", None])
def test_acp_prompt_ids_leave_views_alone_when_another_branch_exists(
    tmp_path, monkeypatch, owner
):
    """With a named branch present, an inactive view that is that branch's, or
    that has no recorded branch, must not be changed from main."""
    import gptme.server.session_step as sessions_mod
    from gptme.logmanager import Log
    from gptme.message import Message

    manager = _acp_view_manager(tmp_path, monkeypatch)
    q0 = Message("user", "q0")
    manager.append(q0)
    manager.create_view("compacted-001", Log([Message("system", "summary"), q0]))
    manager._branches["other"] = Log([q0])
    if owner:
        manager._view_branches["compacted-001"] = owner
    else:
        del manager._view_branches["compacted-001"]
    manager.switch_to_master()

    sessions_mod._persist_acp_prompt_ids(manager)
    assert _ids(manager.log.messages, "q0")[0]
    manager.switch_view("compacted-001")
    assert _ids(manager.log.messages, "q0") == [None]


def test_acp_prompt_ids_do_not_copy_reply_reserved_id_from_full_history(
    tmp_path, monkeypatch
):
    """A compacted view must not reuse an ID that full history's replies hold.

    Full history keeps a reply tagged for a deleted prompt. The replacement
    prompt has the same timestamp and content; the view is ``[summary, X]``.
    Deriving the ID from the view alone would assign the reserved ID and copy
    it onto X, so the old reply would mark X answered.
    """
    from dataclasses import replace

    import gptme.server.session_step as sessions_mod
    from gptme.logmanager import Log
    from gptme.message import Message

    manager = _acp_view_manager(tmp_path, monkeypatch, name="acp-reserved")
    old = Message("user", "same")
    manager.append(old)
    sessions_mod._persist_acp_prompt_ids(manager)
    tagged = next(m for m in manager.log.messages if m.content == "same")
    (old_id,) = _ids(manager.log.messages, "same")
    manager.append(
        Message("assistant", "answered", metadata={"acp_answered_user_id": old_id})
    )
    replacement = replace(tagged, metadata=None)
    manager.edit([m for m in manager.log.messages if m is not tagged])
    manager.append(replacement)
    manager.write()
    manager.create_view(
        "compacted-001", Log([Message("system", "summary"), replacement])
    )
    manager.switch_view("compacted-001")

    sessions_mod._persist_acp_prompt_ids(manager)
    (view_id,) = _ids(manager.log.messages, "same")
    assert view_id
    assert view_id != old_id

    manager.switch_to_master()
    full = manager.log.messages
    (x_full,) = [m for m in full if m.role == "user"]
    assert (x_full.metadata or {}).get("acp_prompt_id") == view_id
    # Prompt ordinals, not message indices: the replacement is prompt 0.
    assert 0 not in sessions_mod._acp_answered_indices(full)


def test_acp_prompt_ids_repair_untagged_prompt_that_already_has_a_reply(
    tmp_path, monkeypatch
):
    """Older logs: tagged view, untagged branch, reply after the prompt.

    Copying must still tag the branch prompt even though that copy's reply
    already references the ID; otherwise the next full-history step assigns a
    new ID and answers the request again.
    """
    import gptme.server.session_step as sessions_mod
    from gptme.logmanager import Log
    from gptme.message import Message

    manager = _acp_view_manager(tmp_path, monkeypatch, name="acp-repair-reply")
    q0 = Message("user", "q0")
    manager.append(q0)
    manager.create_view("compacted-001", Log([Message("system", "summary"), q0]))
    manager.switch_view("compacted-001")
    messages, _ = sessions_mod._assign_acp_prompt_ids(manager.log.messages)
    manager.log = manager.log.replace(messages=messages)
    manager.write()
    (prompt_id,) = _ids(manager.log.messages, "q0")
    manager.append(
        Message("assistant", "a0", metadata={"acp_answered_user_id": prompt_id})
    )

    sessions_mod._persist_acp_prompt_ids(manager)
    manager.switch_to_master()
    full = manager.log.messages
    (q0_full,) = [m for m in full if m.content == "q0"]
    assert (q0_full.metadata or {}).get("acp_prompt_id") == prompt_id
    # Prompt ordinals, not message indices: q0 is the only prompt.
    assert 0 in sessions_mod._acp_answered_indices(full)


def test_acp_prompt_ids_skip_copying_id_already_held_by_copy_replies(
    tmp_path, monkeypatch
):
    """A leftover reply before a replacement must not give that replacement its ID."""
    from dataclasses import replace

    import gptme.server.session_step as sessions_mod
    from gptme.logmanager import Log
    from gptme.message import Message

    manager = _acp_view_manager(tmp_path, monkeypatch, name="acp-legacy-id")
    old = Message("user", "same")
    manager.append(old)
    sessions_mod._persist_acp_prompt_ids(manager)
    tagged = next(m for m in manager.log.messages if m.content == "same")
    (old_id,) = _ids(manager.log.messages, "same")
    manager.append(
        Message("assistant", "answered", metadata={"acp_answered_user_id": old_id})
    )
    replacement = replace(tagged, metadata=None)
    manager.edit([m for m in manager.log.messages if m is not tagged])
    manager.append(replacement)
    manager.write()
    manager.create_view(
        "compacted-001",
        Log(
            [
                Message("system", "summary"),
                replace(replacement, metadata={"acp_prompt_id": old_id}),
            ]
        ),
    )
    manager.switch_view("compacted-001")

    sessions_mod._persist_acp_prompt_ids(manager)
    manager.switch_to_master()
    full = manager.log.messages
    (x_full,) = [m for m in full if m.role == "user"]
    assert (x_full.metadata or {}).get("acp_prompt_id") != old_id
    # Prompt ordinals, not message indices: the replacement is prompt 0.
    assert 0 not in sessions_mod._acp_answered_indices(full)


def test_acp_prompt_ids_reach_inactive_views_after_edit_backup(tmp_path, monkeypatch):
    """An edit backup branch must not stop tagging stored views of main."""
    import gptme.server.session_step as sessions_mod
    from gptme.logmanager import Log
    from gptme.message import Message

    manager = _acp_view_manager(tmp_path, monkeypatch, name="acp-edit-backup")
    q0 = Message("user", "q0")
    manager.append(q0)
    manager.create_view("compacted-001", Log([Message("system", "summary"), q0]))
    manager.edit(list(manager.log.messages))
    manager.switch_to_master()

    sessions_mod._persist_acp_prompt_ids(manager)
    (prompt_id,) = _ids(manager.log.messages, "q0")
    manager.switch_view("compacted-001")
    assert _ids(manager.log.messages, "q0") == [prompt_id]


def test_revoked_reply_survives_its_prompt_being_compacted_out_of_the_view(
    tmp_path: Path, monkeypatch
):
    """A later compaction can summarise the prompt out of the view while the
    branch still holds it. The reply must be saved after it in the branch, and
    the view must not get it after the newer question."""
    from gptme.logmanager import Log, LogManager
    from gptme.message import Message
    from gptme.server.session_models import SessionManager
    from gptme.server.session_step import (
        _assign_acp_prompt_ids,
        _save_revoked_acp_reply,
    )

    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    monkeypatch.setattr(SessionManager, "add_event", lambda *a, **k: None)
    manager = LogManager(logdir=tmp_path / "logs" / "conv")
    manager.append(Message("user", "early"))
    q0 = Message("user", "q0")
    manager.append(q0)
    manager.create_view("compacted-001", Log([Message("system", "summary"), q0]))
    manager.switch_view("compacted-001")
    messages, _ = _assign_acp_prompt_ids(manager.log.messages)
    manager.log = manager.log.replace(messages=messages)
    prompt_id = (messages[1].metadata or {})["acp_prompt_id"]
    q1 = Message("user", "q1")
    manager.append(q1)
    manager.create_view("compacted-002", Log([Message("system", "summary2"), q1]))
    manager.switch_view("compacted-002")
    edits = []
    monkeypatch.setattr(
        manager, "_write_event_log", lambda *a, **k: edits.append((a, k))
    )

    reply = Message("assistant", "a0", metadata={"acp_answered_user_id": prompt_id})
    _save_revoked_acp_reply(
        manager, cast(Any, SimpleNamespace(conversation_id="conv")), prompt_id, reply
    )

    assert [m.content for m in manager.log] == ["summary2", "q1"]
    from gptme.logmanager import eventlog

    assert any(
        args == (eventlog.EVENT_MESSAGE_EDIT,)
        and [m.content for m in kwargs["messages"]] == ["early", "q0", "a0", "q1"]
        for args, kwargs in edits
    )
    manager.switch_to_master()
    assert [m.content for m in manager.log] == ["early", "q0", "a0", "q1"]
    from gptme.server.session_step import _acp_answered_indices, _persist_acp_prompt_ids

    _persist_acp_prompt_ids(manager)
    assert 1 in _acp_answered_indices(manager.log.messages)


@pytest.mark.parametrize("keep_prompt", [False, True])
def test_revoked_reply_does_not_guess_between_duplicate_archive_prompts(
    tmp_path, monkeypatch, keep_prompt
):
    from datetime import datetime, timezone

    import gptme.server.session_step as sessions_mod
    from gptme.logmanager import Log
    from gptme.message import Message
    from gptme.server.session_models import SessionManager

    monkeypatch.setattr(SessionManager, "add_event", lambda *a, **k: None)
    manager = _acp_view_manager(tmp_path, monkeypatch)
    ts = datetime(2026, 1, 1, tzinfo=timezone.utc)
    manager.append(Message("user", "same", timestamp=ts))
    later = Message("user", "same", timestamp=ts)
    manager.append(later)
    manager.create_view("compacted-001", Log([Message("system", "summary"), later]))
    manager.switch_view("compacted-001")
    sessions_mod._persist_acp_prompt_ids(manager)
    (prompt_id,) = _ids(manager.log.messages, "same")
    newer = Message("user", "newer")
    manager.append(newer)
    if not keep_prompt:
        manager.create_view(
            "compacted-002", Log([Message("system", "summary2"), newer])
        )
        manager.switch_view("compacted-002")

    reply = Message("assistant", "answer", metadata={"acp_answered_user_id": prompt_id})
    sessions_mod._save_revoked_acp_reply(
        manager, cast(Any, SimpleNamespace(conversation_id="conv")), prompt_id, reply
    )

    assert [m.content for m in manager.full_log] == ["same", "same", "newer"]
    assert [m.content for m in manager.log] == (
        ["summary", "same", "answer", "newer"] if keep_prompt else ["summary2", "newer"]
    )


def test_deleting_view_prompt_does_not_tag_ambiguous_archive_duplicates(
    tmp_path, monkeypatch
):
    from datetime import datetime, timezone

    import gptme.server.session_step as sessions_mod
    from gptme.logmanager import Log
    from gptme.message import Message

    manager = _acp_view_manager(tmp_path, monkeypatch)
    ts = datetime(2026, 1, 1, tzinfo=timezone.utc)
    manager.append(Message("user", "same", timestamp=ts))
    later = Message("user", "same", timestamp=ts)
    manager.append(later)
    manager.create_view("compacted-001", Log([Message("system", "summary"), later]))
    manager.switch_view("compacted-001")
    sessions_mod._persist_acp_prompt_ids(manager)
    manager.edit([m for m in manager.log if m.role != "user"])

    manager.switch_to_master()
    prompts = [m for m in manager.log if m.role == "user"]
    assert len(prompts) == 2
    assert all(not (m.metadata or {}).get("acp_prompt_id") for m in prompts)
    assert all(not (m.metadata or {}).get("acp_prompt_deleted") for m in prompts)
    sessions_mod._persist_acp_prompt_ids(manager)
    ids = _ids(manager.log.messages, "same")
    assert len(set(ids)) == 2


def test_deleting_both_tagged_duplicate_prompts_marks_both_archive_copies(
    tmp_path, monkeypatch
):
    """Two tagged prompts with the same timestamp and content but distinct ACP
    IDs are both deleted: each archived copy must be marked, so neither
    revoked reply is inserted."""
    from datetime import datetime, timezone

    import gptme.server.session_step as sessions_mod
    from gptme.logmanager import Log
    from gptme.message import Message
    from gptme.server.session_models import SessionManager

    monkeypatch.setattr(SessionManager, "add_event", lambda *a, **k: None)
    manager = _acp_view_manager(tmp_path, monkeypatch)
    ts = datetime(2026, 1, 1, tzinfo=timezone.utc)
    manager.append(Message("user", "early"))
    manager.append(Message("user", "same", timestamp=ts))
    manager.append(Message("user", "same", timestamp=ts))
    sessions_mod._persist_acp_prompt_ids(manager)
    tagged = [m for m in manager.log if m.content == "same"]
    prompt_ids = _ids(tagged, "same")
    assert len(set(prompt_ids)) == 2
    manager.create_view("compacted-001", Log([Message("system", "summary"), *tagged]))
    manager.switch_view("compacted-001")
    manager.edit([m for m in manager.log if m.content != "same"])

    archived = [m for m in manager.full_log if m.content == "same"]
    assert _ids(archived, "same") == prompt_ids
    assert all((m.metadata or {}).get("acp_prompt_deleted") for m in archived)
    for prompt_id in prompt_ids:
        reply = Message(
            "assistant", "unwanted", metadata={"acp_answered_user_id": prompt_id}
        )
        sessions_mod._save_revoked_acp_reply(
            manager,
            cast(Any, SimpleNamespace(conversation_id="conv")),
            prompt_id,
            reply,
        )
    assert "unwanted" not in [m.content for m in manager.log]
    assert "unwanted" not in [m.content for m in manager.full_log]


@pytest.mark.parametrize("manual_compaction", [False, True])
@pytest.mark.parametrize("use_undo", [False, True])
@pytest.mark.parametrize("legacy_copy", [False, True])
def test_revoked_reply_dropped_after_explicit_delete_in_compacted_main(
    tmp_path, monkeypatch, manual_compaction, use_undo, legacy_copy
):
    import gptme.server.session_step as sessions_mod
    from gptme.logmanager import Log, LogManager
    from gptme.message import Message
    from gptme.server.session_models import SessionManager

    monkeypatch.setattr(SessionManager, "add_event", lambda *a, **k: None)
    manager = _acp_view_manager(tmp_path, monkeypatch)
    manager.append(Message("user", "early"))
    prompt = Message("user", "delete me")
    manager.append(prompt)
    manager.create_view("compacted-001", Log([Message("system", "summary"), prompt]))
    manager.switch_view("compacted-001")
    if legacy_copy:
        messages, _ = sessions_mod._assign_acp_prompt_ids(manager.log.messages)
        manager.log = manager.log.replace(messages=messages)
    else:
        sessions_mod._persist_acp_prompt_ids(manager)
    (prompt_id,) = _ids(manager.log.messages, "delete me")
    if manual_compaction:
        manager.preserve_lossless_log()
        compacted = manager.log
        manager.switch_to_master()
        manager.log = compacted
    if use_undo:
        manager.undo(quiet=True)
    else:
        manager.edit([m for m in manager.log if m.content != "delete me"])
    manager.append(Message("user", "newer"))
    # The deletion marker must survive the manager being reloaded while the
    # revoked step is still returning.
    manager = LogManager.load(manager.logdir.name, lock=False)
    reply = Message(
        "assistant", "unwanted", metadata={"acp_answered_user_id": prompt_id}
    )
    sessions_mod._save_revoked_acp_reply(
        manager, cast(Any, SimpleNamespace(conversation_id="conv")), prompt_id, reply
    )
    assert "unwanted" not in [m.content for m in manager.log]
    assert "unwanted" not in [m.content for m in manager.full_log]


@pytest.mark.parametrize("compacted", [False, True])
def test_restored_acp_prompt_clears_deletion_marker(tmp_path, monkeypatch, compacted):
    """Deleting a prompt and restoring it with the same ACP ID must clear the
    deletion marker, so the revoked reply is kept instead of dropped (#5657)."""
    import gptme.server.session_step as sessions_mod
    from gptme.logmanager import Log, LogManager
    from gptme.message import Message
    from gptme.server.session_models import SessionManager

    monkeypatch.setattr(SessionManager, "add_event", lambda *a, **k: None)
    manager = _acp_view_manager(tmp_path, monkeypatch)
    manager.append(Message("user", "early"))
    prompt = Message("user", "restore me")
    manager.append(prompt)
    if compacted:
        manager.create_view(
            "compacted-001", Log([Message("system", "summary"), prompt])
        )
        manager.switch_view("compacted-001")
    sessions_mod._persist_acp_prompt_ids(manager)
    (prompt_id,) = _ids(manager.log.messages, "restore me")
    before = list(manager.log.messages)

    manager.edit([m for m in before if m.content != "restore me"])
    # Only a lossless archive keeps (and marks) the deleted prompt.
    assert compacted == any(
        (m.metadata or {}).get("acp_prompt_deleted") for m in manager.full_log
    )
    # Restore from a copy that still carries the marker: the flag must not
    # come back with the message.
    restored = [
        m.replace(metadata={**(m.metadata or {}), "acp_prompt_deleted": True})
        if m.content == "restore me"
        else m
        for m in before
    ]
    manager.edit(restored)

    for log in (manager.log, manager.full_log):
        assert not any((m.metadata or {}).get("acp_prompt_deleted") for m in log)
    manager = LogManager.load(manager.logdir.name, lock=False)
    reply = Message("assistant", "kept", metadata={"acp_answered_user_id": prompt_id})
    sessions_mod._save_revoked_acp_reply(
        manager, cast(Any, SimpleNamespace(conversation_id="conv")), prompt_id, reply
    )
    assert "kept" in [m.content for m in manager.log]
