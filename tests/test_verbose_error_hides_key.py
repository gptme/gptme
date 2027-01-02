"""``gptme --verbose`` shows the traceback of a fatal error, but not the API key."""

import json
import re
from builtins import ExceptionGroup

import pytest
import requests

from gptme.cli.fatal_error import _format_fatal_error, _log_fatal_error
from gptme.llm import llm_openai
from gptme.llm.credential_errors import (
    redact_keys,
    tag_provider,
    traceback_without_sent_keys,
)
from gptme.llm.sent_keys import capture_sent_keys, record_sent_key
from gptme.llm.validate import validate_api_key_status

KEY = "sk-made-up-4711"


class _Client:
    def __init__(self, key: str):
        self.api_key = key


def _server_answer(
    key: str = KEY, model: str = "local/foo", status: int = 500
) -> Exception:
    """The error of a request whose server repeats the key it was sent."""
    response = requests.Response()
    response.status_code = status
    text = f"no luck with {model.split('/')[1]} and key {key} today"
    try:
        with capture_sent_keys():
            record_sent_key(_Client(key))
            raise requests.HTTPError(text, response=response)
    except requests.HTTPError as error:
        error._gptme_from_llm_reply = True  # type: ignore[attr-defined]
        tag_provider(error, model)
        return error


def _logged(error: BaseException, caplog: pytest.LogCaptureFixture) -> str:
    with caplog.at_level("ERROR", logger="gptme.cli.fatal_error"):
        _log_fatal_error(error, verbose=True)
    return caplog.text  # the records as a handler prints them, traceback included


def test_key_is_taken_out_and_the_traceback_stays(caplog):
    logged = _logged(_server_answer(), caplog)

    assert KEY not in logged
    assert "no luck with foo and key [REDACTED] today" in logged
    assert "in _server_answer" in logged


def test_missing_model_keeps_its_advice(caplog):
    _logged(_server_answer(model="openai/gpt-4o", status=404), caplog)

    traceback_text, advice = [r.getMessage() for r in caplog.records[1:]]
    assert KEY not in traceback_text
    assert KEY not in advice
    assert "retired gpt-4o" in advice


@pytest.mark.parametrize("explicit", [True, False])
def test_key_in_an_earlier_error_is_taken_out(caplog, explicit: bool):
    try:
        try:
            raise _server_answer()
        except Exception as first:
            if explicit:
                raise RuntimeError("gave up") from first
            raise RuntimeError("gave up")  # noqa: B904
    except RuntimeError as error:
        logged = _logged(error, caplog)

    assert KEY not in logged
    assert "[REDACTED]" in logged
    assert "gave up" in logged


def test_key_in_an_exception_group_is_taken_out(caplog):
    logged = _logged(ExceptionGroup("two", [ValueError("a"), _server_answer()]), caplog)

    assert KEY not in logged
    assert "[REDACTED]" in logged


def test_one_letter_key_leaves_the_lines_of_code_alone():
    """Local servers are often given a made-up key such as "x"."""
    text = traceback_without_sent_keys(_server_answer("e"))

    assert text
    assert "[REDACTED]" in text
    frames = re.findall(r'^  File ".*', text, re.MULTILINE)
    assert frames
    assert all("REDACTED" not in frame for frame in frames)
    assert __file__ in text


def test_error_without_a_key_is_logged_as_before(caplog):
    error = ValueError("nothing secret")
    _logged(error, caplog)

    assert traceback_without_sent_keys(error) is None
    record = caplog.records[1]
    assert record.exc_info
    assert record.exc_info[1] is error


@pytest.mark.parametrize("in_group", [True, False])
@pytest.mark.parametrize(
    ("explicit", "heading"),
    [
        (True, "The above exception was the direct cause of the following exception:"),
        (False, "During handling of the above exception, another exception occurred:"),
    ],
)
def test_one_letter_key_leaves_the_headings_alone(explicit, heading, in_group):
    error: Exception = RuntimeError("gave up")
    error.__context__ = _server_answer("e")
    if explicit:
        error.__cause__ = error.__context__
    if in_group:
        error = ExceptionGroup("two", [error])

    text = traceback_without_sent_keys(error)

    assert text
    assert "[REDACTED]" in text
    assert heading in text
    assert "Traceback (most recent call last):" in text


@pytest.mark.parametrize("in_group", [True, False])
def test_one_letter_key_leaves_the_name_of_the_error_alone(in_group):
    """The type name shares its line with the message, and is Python's own text."""
    error: Exception = _server_answer("e")
    if in_group:
        error = ExceptionGroup("two", [error])

    text = traceback_without_sent_keys(error)

    assert text
    assert "[REDACTED]" in text
    assert "requests.exceptions.HTTPError: " in text
    if in_group:
        assert "ExceptionGroup: two" in text


@pytest.mark.parametrize("key", ["x", "1", "2"])
def test_short_key_is_only_taken_out_as_a_word(key):
    """It is part of most words, and "1" is how Python numbers a group's errors."""
    try:
        raise RuntimeError("gave up, next 12 tries") from _server_answer(key)
    except RuntimeError as error:
        text = traceback_without_sent_keys(ExceptionGroup("two", [error]))

    assert text
    assert "and key [REDACTED] today" in text
    assert "RuntimeError: gave up, next 12 tries\n" in text
    assert "ExceptionGroup: two (1 sub-exception)\n" in text
    assert "---------------- 1 ----------------\n" in text
    assert text.count("[REDACTED]") == 1


def test_short_password_is_taken_out_of_words_too():
    """Wherever the traceback repeats it: in a note, or quoted by a later error."""
    first = _server_answer("hunter2")
    first.args = ("bad key_hunter2\rfor you",)
    first.add_note("sent key_hunter2")
    try:
        raise RuntimeError(f"gave up ({first})") from first
    except RuntimeError as error:
        text = traceback_without_sent_keys(ExceptionGroup("two", [error]))

    assert text
    assert "hunter2" not in text
    assert "HTTPError: bad key_[REDACTED]\r" in text
    assert "sent key_[REDACTED]\n" in text


def test_key_cut_off_at_the_end_of_a_message_is_taken_out(caplog):
    error = _server_answer()
    error.args = (f"refused {KEY[:9]}…",)

    logged = _logged(error, caplog)

    assert "refused [REDACTED]…\n" in logged
    assert KEY[:9] not in logged


def test_cut_word_that_ends_like_the_key_begins_is_kept():
    assert redact_keys("some tas…\nmore", [KEY]) == "some tas…\nmore"


@pytest.mark.parametrize("verbose", [True, False])
def test_message_is_left_out_when_the_check_for_the_key_fails(
    caplog, monkeypatch, verbose: bool
):
    """If the logging raised, Python would print the error itself, with the key."""

    def broken(*args: object) -> str:
        raise ImportError("no such module")

    monkeypatch.setattr("gptme.llm.credential_errors.keys_for", broken)
    error = _server_answer()

    with caplog.at_level("ERROR", logger="gptme.cli.fatal_error"):
        _log_fatal_error(error, verbose=verbose)

    assert KEY not in caplog.text
    assert "HTTPError (its message is left out" in caplog.text
    assert KEY not in _format_fatal_error(error)


def test_key_of_a_client_is_taken_out_of_an_error_that_names_no_provider(
    caplog, monkeypatch
):
    """Such as one raised while checking a key or listing models."""
    clients = {"openai": _Client(KEY), "local": _Client("nothing")}
    monkeypatch.setattr("gptme.llm.llm_openai.clients", clients)

    logged = _logged(ValueError(f"nothing for {KEY}"), caplog)

    assert KEY not in logged
    assert "ValueError: nothing for [REDACTED]" in logged


def test_looking_for_keys_does_not_build_a_client(caplog, monkeypatch):
    """It is slow, and a client that can't be built must not hide the error."""
    client = llm_openai._LazyClient("NoSuchClass", {"api_key": KEY})
    monkeypatch.setattr("gptme.llm.llm_openai.clients", {"openai": client})

    for verbose in (True, False):
        with caplog.at_level("ERROR", logger="gptme.cli.fatal_error"):
            _log_fatal_error(ValueError(f"disk full, {KEY}"), verbose=verbose)

    assert client._client is None
    assert caplog.text.count("disk full, [REDACTED]") == 2
    assert KEY not in caplog.text


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_checking_a_key_that_cannot_be_sent_does_not_show_it(caplog, provider):
    """A line break pasted into the key: requests quotes the whole header."""
    _, message = validate_api_key_status(f"{KEY}\n{KEY}", provider)

    assert KEY not in message
    assert KEY not in caplog.text


def test_checking_a_key_hides_it_only_in_the_words_of_the_provider(monkeypatch):
    def answer(status: int, error: object = None):
        response = requests.Response()
        response.status_code = status
        response._content = json.dumps({"error": error}).encode()
        monkeypatch.setattr(requests, "get", lambda *args, **kwargs: response)

    answer(401)
    _, message = validate_api_key_status("a", "openai")
    assert message == "Invalid API key. Please check your key and try again."

    answer(400, {"message": f"no project for {KEY}"})
    _, message = validate_api_key_status(KEY, "gemini")
    assert message == "no project for [REDACTED]"


@pytest.fixture
def inherited_prefixed_proxy_key(monkeypatch, request):
    """A proxy credential already in the environment, under either name."""
    key_name, url_name = request.param
    monkeypatch.setenv(key_name, "sk-inherited-proxy")
    monkeypatch.setenv(url_name, "https://proxy.example/messages")


@pytest.fixture
def unsendable_openrouter_key(monkeypatch):
    """A line break in the key: requests quotes the whole header."""
    monkeypatch.setenv("OPENROUTER_API_KEY", f"{KEY}\n{KEY}")
    monkeypatch.delenv("GPTME_OPENROUTER_API_KEY", raising=False)
    # get_env reads GPTME_LLM_PROXY_API_KEY before LLM_PROXY_API_KEY. With a
    # proxy URL, either name would be sent instead of the key above.
    for name in ("LLM_PROXY_API_KEY", "LLM_PROXY_URL"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(f"GPTME_{name}", raising=False)
    llm_openai.get_available_models.cache_clear()
    llm_openai.forget_catalog_failure()
    yield
    llm_openai.forget_catalog_failure()


@pytest.fixture
def unsendable_key_despite_inherited_proxy(
    inherited_prefixed_proxy_key, unsendable_openrouter_key
):
    """The inherited proxy is set first, then the listing fixture clears it."""


@pytest.mark.parametrize(
    "inherited_prefixed_proxy_key",
    [
        ("GPTME_LLM_PROXY_API_KEY", "LLM_PROXY_URL"),
        ("GPTME_LLM_PROXY_API_KEY", "GPTME_LLM_PROXY_URL"),
    ],
    indirect=True,
)
def test_listing_models_uses_the_broken_key_not_an_inherited_proxy(
    monkeypatch, caplog, unsendable_key_despite_inherited_proxy
):
    """``get_env`` reads ``GPTME_LLM_PROXY_API_KEY`` before the bare name.

    With a proxy URL, that key would be sent instead of the one with a line break.
    """
    seen = {}
    real_get = requests.get

    def spy(url, headers=None, timeout=None, **kwargs):
        seen["url"] = url
        seen["headers"] = dict(headers or {})
        if url != "https://openrouter.ai/api/v1/models":
            raise requests.ConnectionError(f"refused {url}")
        return real_get(url, headers=headers, timeout=timeout, **kwargs)

    monkeypatch.setattr(requests, "get", spy)
    with (
        caplog.at_level("ERROR", logger="gptme.llm.llm_openai"),
        pytest.raises(requests.RequestException),
    ):
        llm_openai.get_available_models("openrouter")

    assert seen["url"] == "https://openrouter.ai/api/v1/models"
    assert seen["headers"]["Authorization"].startswith(f"Bearer {KEY}\n")
    assert "sk-inherited-proxy" not in caplog.text
    assert KEY not in caplog.text
    assert "Failed to retrieve models" in caplog.text


def test_listing_models_does_not_show_the_key(caplog, unsendable_openrouter_key):
    # Both times: the second one is the remembered error.
    for _ in range(2):
        with pytest.raises(requests.RequestException) as caught:
            llm_openai.get_available_models("openrouter")
        _logged(caught.value, caplog)

    assert "Failed to retrieve models" in caplog.text
    assert KEY not in caplog.text


def test_health_check_and_model_list_do_not_show_the_key(
    caplog, unsendable_openrouter_key
):
    pytest.importorskip("flask", reason="needs the server extra")
    from gptme.llm.models.listing import _get_models_for_provider
    from gptme.server.api_v2 import _probe_provider

    health = _probe_provider("openrouter")
    assert health["status"] == "error"
    assert "header value: 'Bearer [REDACTED]" in health["error"]
    assert KEY not in health["error"]

    with caplog.at_level("DEBUG", logger="gptme.llm.models.listing"):
        assert _get_models_for_provider("openrouter")  # the built-in list
    assert "Failed to fetch dynamic models for openrouter" in caplog.text
    assert KEY not in caplog.text


def test_key_in_a_message_that_ends_like_a_group_is_taken_out():
    """Only an exception group's own count of errors is kept, not any text in that shape."""
    key = "12345678"
    error = _server_answer(key)
    error.args = (f"refused ({key} sub-exceptions)",)
    text = traceback_without_sent_keys(ExceptionGroup("two", [error]))

    assert text
    assert key not in text
    assert "refused ([REDACTED] sub-exceptions)" in text
    assert "ExceptionGroup: two (1 sub-exception)\n" in text


def test_key_that_spans_a_group_count_is_taken_out():
    """A key can end with the text that Python writes after a group's message."""
    key = "sk-secret (1 sub-exception)"
    error = _server_answer(key)
    error.args = (f"refused {key}",)
    text = traceback_without_sent_keys(ExceptionGroup("two", [error]))

    assert text
    assert "sk-secret" not in text
    assert "refused [REDACTED]\n" in text
