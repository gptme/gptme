"""A server can repeat the API key in its error text.

gptme shows that text in more places than the final error message: with every
retry, after a failed compaction, and as the result of a failed subagent.
"""

import json
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any, Literal
from unittest.mock import MagicMock

import pytest

from gptme.llm import recovery
from gptme.llm.sent_keys import SENT_KEYS_ATTR, capture_sent_keys, record_sent_key
from gptme.message import Message

KEY = "sk-test-0123456789abcdef"


@pytest.fixture
def failing_server() -> Iterator[str]:
    """A provider that answers 500 and repeats the key it was sent."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            sent = self.headers["Authorization"].removeprefix("Bearer ")
            body = json.dumps({"error": {"message": f"No host for {sent}"}}).encode()
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()
    server.server_close()


def _ask(url: str) -> None:
    from openai import InternalServerError, OpenAI

    client = record_sent_key(OpenAI(base_url=url, api_key=KEY, max_retries=0))
    try:
        client.chat.completions.create(
            model="m", messages=[{"role": "user", "content": "hi"}]
        )
    except InternalServerError as error:
        error._gptme_from_llm_reply = True  # type: ignore[attr-defined]  # as reply() does
        raise


def _describe_in_another_thread(notice: recovery.RetryNotice) -> str | None:
    """As the TUI does: that thread does not see the keys of this generation."""
    with ThreadPoolExecutor(1) as pool:
        return pool.submit(recovery.describe_failed_attempt, notice.error).result()


def test_retry_warning_and_notice_hide_the_key(
    failing_server: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from openai import InternalServerError

    monkeypatch.delenv("GPTME_TEST_MAX_RETRIES", raising=False)
    monkeypatch.setattr(recovery, "get_max_retries", lambda: 2)
    monkeypatch.setattr(recovery, "backoff_wait", lambda *a: False)
    shown: list[str | None] = []
    with (
        recovery.recovery_notifications(
            lambda notice: shown.append(_describe_in_another_thread(notice))
        ),
        pytest.raises(InternalServerError),
    ):
        recovery.recover_generation(lambda: _ask(failing_server))
    assert shown == ["Error code: 500 - No host for [REDACTED]"]
    assert "No host for [REDACTED]" in caplog.text
    assert KEY not in caplog.text


def test_adapter_retry_notice_hides_the_key(failing_server: str) -> None:
    """The server's own requests are retried by the adapter, not by recovery."""
    from openai import InternalServerError

    shown: list[str | None] = []
    with (
        recovery.recovery_notifications(
            lambda notice: shown.append(_describe_in_another_thread(notice)),
            adapter_retries=True,
        ),
        capture_sent_keys(),
    ):
        try:
            _ask(failing_server)
        except InternalServerError as error:
            recovery.notify_retry(1, 3, error, 0.0)
    assert shown == ["Error code: 500 - No host for [REDACTED]"]


def _error_with_key() -> Exception:
    import requests

    error = requests.HTTPError(f"No host for {KEY}")
    error._gptme_from_llm_reply = True  # type: ignore[attr-defined]
    setattr(error, SENT_KEYS_ATTR, (KEY,))
    return error


@pytest.mark.parametrize("mode", ["executor", "planner"])
def test_failed_subagent_result_hides_the_key(
    mode: Literal["executor", "planner"],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The parent's model reads this result, and it is saved to a file."""
    from gptme.tools.subagent import execution, subagent, subagent_wait

    monkeypatch.setattr(
        execution, "_create_subagent_thread", MagicMock(side_effect=_error_with_key())
    )
    subtasks: Any = [{"id": "a", "description": "work"}] if mode == "planner" else None
    name = f"key-{mode}"
    subagent(name, "work", mode=mode, subtasks=subtasks)
    result = subagent_wait(f"{name}-a" if subtasks else name, timeout=20)
    assert result["status"] == "failure"
    assert "No host for [REDACTED]" in str(result["result"])
    assert "No host for [REDACTED]" in caplog.text
    assert KEY not in caplog.text


def test_failed_compact_message_hides_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """This message is saved with the conversation."""
    from gptme.tools.autocompact import _compact_resume

    monkeypatch.setattr(
        "gptme.tools.autocompact.resume.llm",
        SimpleNamespace(reply=MagicMock(side_effect=_error_with_key())),
    )
    roles = ("system", "user", "assistant", "user", "assistant")
    messages = [Message(role, f"{role} text") for role in roles]  # type: ignore[arg-type]
    last = list(_compact_resume(MagicMock(), messages))[-1].content
    assert "Failed to generate resume: No host for [REDACTED]" in last


@pytest.mark.parametrize("cut_off_first", [False, True])
def test_native_compaction_warning_hides_the_key(
    cut_off_first: bool,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from gptme.tools.autocompact import native_anthropic

    client = MagicMock()
    cut_off = [MagicMock(stop_reason="max_tokens", usage=None)] * cut_off_first
    client.beta.messages.create.side_effect = [*cut_off, _error_with_key()]
    monkeypatch.setattr(native_anthropic, "_client", lambda: client)
    monkeypatch.setattr(
        "gptme.llm.llm_anthropic._prepare_messages_for_api",
        lambda msgs, tools, model=None: ([{"role": "user", "content": "x"}], [], None),
    )
    result = native_anthropic.anthropic_native_compact(
        [Message("user", "x")], "claude-test"
    )
    assert result is None
    assert "No host for [REDACTED]" in caplog.text
    assert KEY not in caplog.text
