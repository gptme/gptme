"""A failed connection names the server and the reason, not just "Connection error."."""

import logging
import socket

import httpx2
import openai
import pytest

from gptme.cli.fatal_error import _format_fatal_error
from gptme.llm import mark_llm_reply_origin, recovery


def _sdk_error(base_url: str) -> openai.APIConnectionError:
    client = openai.OpenAI(
        api_key="sk-x",
        base_url=base_url,
        max_retries=0,
        http_client=httpx2.Client(trust_env=False),
    )
    with pytest.raises(openai.APIConnectionError) as exc:
        client.chat.completions.create(
            model="m", messages=[{"role": "user", "content": "hi"}]
        )
    mark_llm_reply_origin(exc.value)
    return exc.value


@pytest.fixture
def closed_port():
    """A loopback port that is bound but not listening, so connecting is refused."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        yield sock.getsockname()[1]


def test_refused_local_server_is_named(closed_port: int) -> None:
    error = _sdk_error(f"http://127.0.0.1:{closed_port}/v1")
    assert str(error) == "Connection error."  # what the user used to see
    message = _format_fatal_error(error)
    assert f"http://127.0.0.1:{closed_port} (" in message
    assert "refused" in message.lower()
    assert message.endswith("Is the local server running?")


def test_url_credentials_are_not_printed(closed_port: int) -> None:
    error = _sdk_error(f"http://user:hunter2@127.0.0.1:{closed_port}/tok3n/v1")
    message = _format_fatal_error(error)
    assert f"http://127.0.0.1:{closed_port} " in message
    assert "hunter2" not in message
    assert "tok3n" not in message


def test_remote_host_gets_no_local_server_hint() -> None:
    error = openai.APIConnectionError(
        request=httpx2.Request("POST", "https://api.example.com/v1/chat/completions")
    )
    error.__cause__ = httpx2.ConnectError("[Errno -2] Name or service not known")
    assert (
        recovery.describe_connection_failure(error)
        == "Could not connect to https://api.example.com (Name or service not known)"
    )


def test_other_errors_keep_their_own_message() -> None:
    request = httpx2.Request("POST", "http://127.0.0.1:1/v1")
    timeout = openai.APITimeoutError(request=request)
    timeout.__cause__ = httpx2.ReadTimeout("slow")
    dropped = openai.APIConnectionError(request=request)
    dropped.__cause__ = httpx2.RemoteProtocolError("peer closed")
    for error in (timeout, dropped, RuntimeError("boom")):
        assert recovery.describe_connection_failure(error) is None
        assert _format_fatal_error(error) == str(error)


def test_first_retry_notice_says_why(
    closed_port: int, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The reason is there from the first retry, not only after the last one."""
    monkeypatch.setenv("GPTME_TEST_MAX_RETRIES", "2")
    monkeypatch.setattr(recovery, "backoff_wait", lambda *a, **kw: False)

    def generate() -> None:
        raise _sdk_error(f"http://127.0.0.1:{closed_port}/v1")

    with caplog.at_level(logging.WARNING), pytest.raises(openai.APIConnectionError):
        recovery.recover_generation(generate)
    notices = [
        r.getMessage() for r in caplog.records if "attempt 1/2" in r.getMessage()
    ]
    assert len(notices) == 1
    assert f"Could not connect to http://127.0.0.1:{closed_port}" in notices[0]
