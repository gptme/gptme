"""``gptme --verbose`` shows the traceback of a fatal error, but not the API key."""

import re
from builtins import ExceptionGroup

import pytest
import requests

from gptme.cli.fatal_error import _log_fatal_error
from gptme.llm.credential_errors import tag_provider, traceback_without_sent_keys
from gptme.llm.sent_keys import capture_sent_keys, record_sent_key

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


def _logged(
    error: BaseException, caplog: pytest.LogCaptureFixture, *, verbose: bool = True
) -> str:
    with caplog.at_level("ERROR", logger="gptme.cli.fatal_error"):
        _log_fatal_error(error, verbose=verbose)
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


@pytest.mark.parametrize("verbose", [False, True])
def test_provider_error_hides_sent_key_and_keeps_advice(
    caplog: pytest.LogCaptureFixture, verbose: bool
) -> None:
    """Both normal and verbose fatal-error logs redact sent keys and keep advice."""
    logged = _logged(
        _server_answer(model="openai/gpt-4o", status=404), caplog, verbose=verbose
    )

    assert KEY not in logged
    assert "[REDACTED]" in logged
    assert "retired gpt-4o" in logged
    if verbose:
        assert "in _server_answer" in logged


@pytest.mark.parametrize("verbose", [False, True])
@pytest.mark.parametrize("explicit", [True, False])
def test_chained_provider_diagnostic_hides_sent_key_in_both_modes(
    caplog: pytest.LogCaptureFixture, verbose: bool, explicit: bool
) -> None:
    """Chained provider diagnostic text must redact sent credentials in both modes."""
    try:
        try:
            raise _server_answer(model="openai/gpt-4o", status=404)
        except Exception as first:
            msg = f"provider call failed: {first}"
            if explicit:
                raise RuntimeError(msg) from first
            raise RuntimeError(msg)  # noqa: B904
    except RuntimeError as error:
        logged = _logged(error, caplog, verbose=verbose)

    assert KEY not in logged
    assert "[REDACTED]" in logged
    if verbose:
        assert "in _server_answer" in logged


@pytest.mark.parametrize("verbose", [False, True])
def test_exception_group_diagnostic_hides_sent_key_in_both_modes(
    caplog: pytest.LogCaptureFixture, verbose: bool
) -> None:
    """ExceptionGroup diagnostics must redact child sent credentials in both modes."""
    first = _server_answer(model="openai/gpt-4o", status=404)
    error = ExceptionGroup(f"batch failed: {first}", [ValueError("a"), first])

    logged = _logged(error, caplog, verbose=verbose)

    assert KEY not in logged
    assert "[REDACTED]" in logged
    if verbose:
        assert "in _server_answer" in logged


@pytest.mark.parametrize("verbose", [False, True])
def test_keyerror_chained_provider_diagnostic_hides_sent_key_in_both_modes(
    caplog: pytest.LogCaptureFixture, verbose: bool
) -> None:
    """Single-arg KeyError wrapping a provider error redacts keys in both modes."""
    try:
        try:
            raise _server_answer(model="openai/gpt-4o", status=404)
        except Exception as first:
            raise KeyError(f"missing key context: {first}") from first
    except KeyError as error:
        logged = _logged(error, caplog, verbose=verbose)

    assert KEY not in logged
    assert "[REDACTED]" in logged
    if verbose:
        assert "in _server_answer" in logged
