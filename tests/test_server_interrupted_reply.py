"""Stop in the web UI, or a provider error, keeps the text that the reply had so far."""

import threading
import time
from typing import TYPE_CHECKING, cast

import httpx
import pytest
import requests

from gptme import llm
from gptme.constants import INTERRUPTED_SUFFIX
from gptme.llm._degeneration import DegenerationDetected

pytest.importorskip("flask")

from gptme.server.session_models import SessionManager

if TYPE_CHECKING:
    from gptme.server.api_v2_common import InterruptedEvent

STORY = "Once upon a time there was a ship.\n"


@pytest.fixture(autouse=True)
def _no_auto_name(monkeypatch):
    monkeypatch.setattr(
        "gptme.server.session_step._try_auto_name_and_notify", lambda *a, **k: None
    )


@pytest.mark.timeout(60)
@pytest.mark.parametrize(
    ("shown", "saved"),
    [
        (STORY, STORY.strip() + INTERRUPTED_SUFFIX),
        (STORY + "\n```shell\ntouch never\n", STORY.strip() + INTERRUPTED_SUFFIX),
        ("```shell\ntouch never\n", None),
    ],
)
def test_stop_keeps_shown_text(
    setup_conversation, auth_headers, monkeypatch, shown, saved
):
    port, conversation_id, session_id = setup_conversation
    url = f"http://localhost:{port}/api/v2/conversations/{conversation_id}"
    streaming, release = threading.Event(), threading.Event()
    prompts: list[list[tuple[str, str]]] = []

    def stream(messages, model, *args, **kwargs):
        prompts.append([(m.role, m.content) for m in messages])

        def gen():
            if len(prompts) > 1:
                yield "Second reply."
                return {"model": model}
            yield shown
            streaming.set()
            # The provider stays silent, so the worker cannot see the stop yet.
            release.wait(30)
            yield "too late\n"
            return {"model": model}

        return llm._StreamWithMetadata(gen(), model)

    def post(path: str, **body) -> None:
        requests.post(
            url + path, json=body, headers=auth_headers, timeout=10
        ).raise_for_status()

    def conversation() -> list[tuple[str, str]]:
        log = requests.get(url, headers=auth_headers, timeout=10).json()["log"]
        roles = [(m["role"], m["content"]) for m in log]
        # System messages from hooks (e.g. the token budget) are not the point.
        turns = [m for m in roles if m[0] != "system"]
        return turns[turns.index(("user", "a story")) :]

    monkeypatch.setattr("gptme.server.session_step._stream", stream)
    post("", role="user", content="a story")
    post("/step", session_id=session_id, model="openai/gpt-4o-mini")
    assert streaming.wait(20)
    try:
        post("/interrupt", session_id=session_id)

        kept = [("assistant", saved)] if saved else []
        assert conversation() == [("user", "a story"), *kept]
        session = SessionManager.get_session(session_id)
        assert session is not None
        event = next(e for e in session.events if e["type"] == "interrupted")
        message = cast("InterruptedEvent", event).get("message")
        assert (message["content"] if message else None) == saved

        # The user goes on before the stopped worker has noticed anything.
        post("", role="user", content="what did you just write?")
    finally:
        release.set()
    post("/step", session_id=session_id, model="openai/gpt-4o-mini")
    deadline = time.monotonic() + 20
    while ("assistant", "Second reply.") not in conversation() or session.generating:
        assert time.monotonic() < deadline
        time.sleep(0.05)

    turn = [("user", "a story"), *kept, ("user", "what did you just write?")]
    assert conversation() == [*turn, ("assistant", "Second reply.")]
    sent = [m for m in prompts[1] if m[0] != "system"]
    assert [content for _, content in sent][-len(turn) :] == [c for _, c in turn]

    # A stop before the next reply starts must not save an earlier one again.
    stopped = threading.Event()

    def stop_now(*args, **kwargs):
        post("/interrupt", session_id=session_id)
        stopped.set()
        # Without a first token, /step would answer only after 5 seconds.
        SessionManager.add_event(
            conversation_id, {"type": "generation_progress", "token": ""}
        )
        return {}

    monkeypatch.setattr("gptme.server.tool_palette.capture_tool_palette", stop_now)
    post("/step", session_id=session_id, model="openai/gpt-4o-mini")
    assert stopped.wait(20)
    assert conversation() == [*turn, ("assistant", "Second reply.")]


@pytest.mark.timeout(60)
@pytest.mark.parametrize(
    ("attempts", "stop_in", "saved"),
    [
        # The end of the text is shorter than a batch, so no client had it.
        ([STORY + "It sank"], "wait", STORY + "It sank"),
        ([STORY, "", ""], "wait", STORY.strip()),
        # No client had "It", so it must not replace what they showed.
        ([STORY, "It"], "wait", STORY.strip()),
        (["", "It"], "wait", "It"),
        ([""], "wait", None),
        ([STORY, ""], "next attempt", STORY.strip()),
        ([STORY, "A new story.\n"], "next attempt", "A new story."),
    ],
)
def test_stop_around_a_retry_keeps_the_latest_text(
    setup_conversation, auth_headers, monkeypatch, attempts, stop_in, saved
):
    """Each attempt breaks off. The user stops in the wait after the last one, or
    while the last one is still open."""
    port, conversation_id, session_id = setup_conversation
    url = f"http://localhost:{port}/api/v2/conversations/{conversation_id}"
    ready, release = threading.Event(), threading.Event()
    left = list(attempts)

    def stream(messages, model, *args, **kwargs):
        text = left.pop(0)

        def gen():
            if text:
                yield text
            if stop_in == "next attempt" and not left:
                ready.set()
                release.wait(30)
            raise httpx.RemoteProtocolError("peer closed connection")

        return llm._StreamWithMetadata(gen(), model)

    def post(path: str, **body) -> None:
        requests.post(
            url + path, json=body, headers=auth_headers, timeout=10
        ).raise_for_status()

    def wait(*args) -> bool:
        if not left:
            ready.set()
            release.wait(30)
        return False

    monkeypatch.setenv("GPTME_TEST_MAX_RETRIES", "5")
    monkeypatch.setattr("gptme.llm.recovery.backoff_wait", wait)
    monkeypatch.setattr("gptme.server.session_step._stream", stream)
    post("", role="user", content="a story")
    post("/step", session_id=session_id, model="openai/gpt-4o-mini")
    assert ready.wait(20)
    try:
        post("/interrupt", session_id=session_id)
    finally:
        release.set()

    session = SessionManager.get_session(session_id)
    assert session is not None
    events = [cast("dict", e) for e in session.events]
    assert any(e["type"] == "generation_retry" for e in events)
    message = next(e for e in events if e["type"] == "interrupted").get("message")
    expected = saved and saved + INTERRUPTED_SUFFIX
    assert (message["content"] if message else None) == expected
    log = requests.get(url, headers=auth_headers, timeout=10).json()["log"]
    asked = next(i for i, m in enumerate(log) if m["content"] == "a story")
    replies = [m["content"] for m in log[asked:] if m["role"] == "assistant"]
    assert replies == ([expected] if expected else [])


@pytest.mark.timeout(60)
def test_nothing_is_sent_after_a_stop(setup_conversation, auth_headers, monkeypatch):
    """The provider has sent its last text but has not closed the stream yet."""
    port, conversation_id, session_id = setup_conversation
    url = f"http://localhost:{port}/api/v2/conversations/{conversation_id}"
    streaming, release = threading.Event(), threading.Event()
    workers: list[threading.Thread] = []

    def stream(messages, model, *args, **kwargs):
        def gen():
            # The tail is shorter than a batch, so the worker still holds it.
            yield from (STORY, "tail")
            workers.append(threading.current_thread())
            streaming.set()
            release.wait(30)
            return {"model": model}

        return llm._StreamWithMetadata(gen(), model)

    def post(path: str, **body) -> None:
        requests.post(
            url + path, json=body, headers=auth_headers, timeout=10
        ).raise_for_status()

    monkeypatch.setattr("gptme.server.session_step._stream", stream)
    post("", role="user", content="a story")
    post("/step", session_id=session_id, model="openai/gpt-4o-mini")
    assert streaming.wait(20)
    session = SessionManager.get_session(session_id)
    assert session is not None
    try:
        post("/interrupt", session_id=session_id)
    finally:
        release.set()
    workers[0].join(20)
    assert not workers[0].is_alive()
    types = [e["type"] for e in session.events]
    assert "generation_progress" in types
    assert "generation_progress" not in types[types.index("interrupted") :]


@pytest.mark.timeout(60)
@pytest.mark.parametrize(
    ("shown", "error", "saved"),
    [
        # Shorter than a batch at the end: kept too, although no client got it yet.
        (STORY + "It sank", None, STORY + "It sank" + INTERRUPTED_SUFFIX),
        (STORY + "\n```shell\ntouch never", None, STORY.strip() + INTERRUPTED_SUFFIX),
        ("", None, None),
        (STORY, DegenerationDetected("host", 0.95), None),
        (STORY, ValueError("a bug of ours"), None),
    ],
)
def test_provider_error_keeps_shown_text(
    setup_conversation, auth_headers, monkeypatch, shown, error, saved
):
    port, conversation_id, session_id = setup_conversation
    url = f"http://localhost:{port}/api/v2/conversations/{conversation_id}"
    prompts: list[list[tuple[str, str]]] = []

    def stream(messages, model, *args, **kwargs):
        prompts.append([(m.role, m.content) for m in messages])

        def gen():
            if len(prompts) > 1:
                yield "Second reply."
                return {"model": model}
            if shown:
                yield shown
            raise error or httpx.RemoteProtocolError("peer closed connection")

        return llm._StreamWithMetadata(gen(), model)

    def step() -> None:
        requests.post(
            url + "/step",
            json={"session_id": session_id, "model": "openai/gpt-4o-mini"},
            headers=auth_headers,
            timeout=10,
        )

    def wait_for(kind: str) -> dict:
        session = SessionManager.get_session(session_id)
        assert session is not None
        deadline = time.monotonic() + 20
        while True:
            found = [e for e in session.events if e["type"] == kind]
            if found and not session.generating:
                return cast("dict", found[0])
            assert time.monotonic() < deadline
            time.sleep(0.05)

    def replies() -> list[str]:
        log = requests.get(url, headers=auth_headers, timeout=10).json()["log"]
        return [m["content"] for m in log if m["role"] == "assistant"]

    monkeypatch.setenv("GPTME_TEST_MAX_RETRIES", "1")
    monkeypatch.setattr("gptme.server.session_step._stream", stream)
    requests.post(
        url,
        json={"role": "user", "content": "a story"},
        headers=auth_headers,
        timeout=10,
    ).raise_for_status()
    before = replies()
    step()
    event = wait_for("error")

    assert replies() == before + ([saved] if saved else [])
    message = event.get("message")
    assert (message["content"] if message else None) == saved

    # Retry goes on without a new prompt. Some models refuse a history that ends
    # with their own reply.
    step()
    wait_for("generation_complete")
    assert prompts[1][-1][0] != "assistant"
    assert (("assistant", saved) in prompts[1]) == bool(saved)


@pytest.mark.timeout(60)
def test_error_is_saved_when_the_text_cannot_be(
    setup_conversation, auth_headers, monkeypatch
):
    port, conversation_id, session_id = setup_conversation
    url = f"http://localhost:{port}/api/v2/conversations/{conversation_id}"

    def stream(messages, model, *args, **kwargs):
        def gen():
            yield STORY
            raise httpx.RemoteProtocolError("peer closed connection")

        return llm._StreamWithMetadata(gen(), model)

    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setenv("GPTME_TEST_MAX_RETRIES", "1")
    monkeypatch.setattr("gptme.server.session_step._stream", stream)
    monkeypatch.setattr("gptme.server.session_step.save_broken_off_reply", broken)
    for path, body in (
        ("", {"role": "user", "content": "a story"}),
        ("/step", {"session_id": session_id, "model": "openai/gpt-4o-mini"}),
    ):
        requests.post(
            url + path, json=body, headers=auth_headers, timeout=10
        ).raise_for_status()
    session = SessionManager.get_session(session_id)
    assert session is not None
    deadline = time.monotonic() + 20
    while not any(e["type"] == "error" for e in session.events):
        assert time.monotonic() < deadline
        time.sleep(0.05)

    log = requests.get(url, headers=auth_headers, timeout=10).json()["log"]
    assert log[-1]["role"] == "system"
    assert log[-1]["content"].startswith("Error: ")
