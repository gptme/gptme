"""Tests for ``gptme-util chats list/search --summarize``."""

import json
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from gptme.cli.util import main
from gptme.init import NoProviderError


@pytest.fixture
def conversation(tmp_path, monkeypatch):
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path))
    logdir = tmp_path / "2026-12-01-demo"
    logdir.mkdir()
    msg = {
        "role": "user",
        "content": "hello there",
        "timestamp": "2026-12-01T10:00:00",
    }
    (logdir / "conversation.jsonl").write_text(json.dumps(msg) + "\n")


COMMANDS = [["list"], ["search", "hello"]]


@pytest.mark.parametrize("command", COMMANDS, ids=["list", "search"])
def test_summarize_uses_the_provider_in_use(conversation, command):
    """No fixed model: that needed an OpenAI key, whichever provider you use."""
    with (
        patch("gptme.init.init") as init,
        patch("gptme.llm._summarize_helper", return_value="- a \x1b[2Jgreeting"),
    ):
        result = CliRunner().invoke(main, ["chats", *command, "--summarize"])

    assert result.exit_code == 0, result.output
    assert init.call_args.args == (None,)
    # Printed once, without the clear-screen sequence the model repeated.
    assert result.output.count("- a greeting") == 1


@pytest.mark.parametrize("command", COMMANDS, ids=["list", "search"])
@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (NoProviderError("no key here"), "Error: no key here"),
        (
            KeyError(
                "Environment variable ANTHROPIC_API_KEY not set in env/config or credentials.toml"
            ),
            "Error: Environment variable ANTHROPIC_API_KEY not set in env/config or credentials.toml",
        ),
        (
            KeyError(
                "Missing environment variable FOO_API_KEY required by provider plugin 'foo'"
            ),
            "Error: Missing environment variable FOO_API_KEY required by provider plugin 'foo'",
        ),
    ],
    ids=["no-provider", "missing-env-var", "plugin-missing-env-var"],
)
def test_summarize_without_a_key_is_an_error_not_a_traceback(
    conversation, command, error, expected
):
    with patch("gptme.init.init", side_effect=error):
        result = CliRunner().invoke(main, ["chats", *command, "--summarize"])

    assert result.exit_code == 1
    assert expected in result.output


@pytest.mark.parametrize("command", COMMANDS, ids=["list", "search"])
@pytest.mark.parametrize("key", ["some-model", "tools"])
def test_summarize_unrelated_keyerror_is_not_masked(conversation, command, key):
    with patch("gptme.init.init", side_effect=KeyError(key)):
        result = CliRunner().invoke(main, ["chats", *command, "--summarize"])

    assert result.exit_code != 0
    assert isinstance(result.exception, KeyError)
    assert result.exception.args == (key,)


def test_search_without_summarize_asks_no_model(conversation):
    with (
        patch("gptme.init.init") as init,
        patch("gptme.llm._summarize_helper") as summarize,
    ):
        result = CliRunner().invoke(main, ["chats", "search", "hello"])

    assert result.exit_code == 0, result.output
    init.assert_not_called()
    summarize.assert_not_called()
