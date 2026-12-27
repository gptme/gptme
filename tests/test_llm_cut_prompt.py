"""A local server that cuts gptme's instructions without an error is reported."""

import logging
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gptme.config import get_config
from gptme.config.models import ProviderConfig
from gptme.llm import llm_openai
from gptme.message import Message
from gptme.tools import get_tool, init_tools

INSTRUCTIONS = "Use the shell tool to run commands. " * 1000  # 9,000 tokens
CONVERSATION = [Message("system", INSTRUCTIONS), Message("user", "hello")]


@pytest.fixture
def ask(monkeypatch, caplog):
    """Send the conversation; returns what was logged when the server read N tokens."""
    monkeypatch.setattr(llm_openai, "_cut_prompt_reported", set())
    monkeypatch.setattr(llm_openai, "_most_tokens_read", {})
    monkeypatch.setattr(llm_openai, "_is_proxy", lambda client: False)
    # Count 4 characters as a token, whether or not tiktoken can be downloaded.
    monkeypatch.setattr("gptme.util.tokens.get_tokenizer", lambda model: None)
    monkeypatch.setattr("gptme.util.tokens._token_cache", {})
    mine = ProviderConfig(name="mine", base_url="http://localhost:11434/v1")
    monkeypatch.setattr(get_config().user, "providers", [mine])

    def _ask(
        read, model="local/llama3.1:8b", stream=True, messages=CONVERSATION, tools=None
    ):
        usage = SimpleNamespace(prompt_tokens=read, completion_tokens=2, total_tokens=0)
        text = {"content": "Hi", "tool_calls": None, "reasoning_content": None}
        if stream:
            choice = SimpleNamespace(
                finish_reason="stop", delta=SimpleNamespace(**text)
            )
            create = Mock(
                return_value=[
                    SimpleNamespace(usage=None, choices=[choice]),
                    SimpleNamespace(usage=usage, choices=[]),
                ]
            )
            completions = SimpleNamespace(create=create)
        else:
            choice = SimpleNamespace(
                finish_reason="stop", message=SimpleNamespace(**text)
            )
            answer = SimpleNamespace(usage=usage, choices=[choice])
            raw = SimpleNamespace(parse=lambda: answer, headers={})
            completions = SimpleNamespace(
                with_raw_response=SimpleNamespace(create=Mock(return_value=raw))
            )
        client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        monkeypatch.setattr(llm_openai, "get_client", lambda provider: client)
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="gptme.llm.llm_openai"):
            if stream:
                assert "".join(llm_openai.stream(messages, model, tools)) == "Hi"
            else:
                assert llm_openai.chat(messages, model, tools)[0] == "Hi"
        said = [r.getMessage() for r in caplog.records]
        return "".join(line for line in said if "model server read" in line)

    return _ask


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("model", ["local/llama3.1:8b", "mine/llama3.1:8b"])
def test_cut_instructions_are_reported_once(ask, model, stream):
    # What Ollama reads with a window of 4096 and of 8192.
    said = ask(2050, model, stream)
    assert "read only 2,050 of about 9,000 tokens" in said
    assert "https://docs.ollama.com/context-length" in said
    assert ask(2050, model, stream) == ""
    assert "read only 4,098 of" in ask(4098, model + "-other", stream)


def test_the_tools_count_as_sent(ask):
    init_tools(allowlist=["shell"])
    shell = get_tool("shell")
    assert shell
    said = ask(2050, tools=[shell])
    sent = int(said.split(" of about ")[1].split(" tokens")[0].replace(",", ""))
    assert 9100 <= sent <= 10500


def test_cut_tool_descriptions_are_reported(ask):
    init_tools(allowlist=["shell"])
    shell = get_tool("shell")
    assert shell
    chat = [Message("system", "Be brief."), Message("user", "hello")]
    assert "read only 20 of" in ask(20, messages=chat, tools=[shell])


@pytest.mark.parametrize(("read", "maybe_left_out"), [(1010, True), (600, False)])
def test_tools_the_chat_template_left_out(ask, read, maybe_left_out):
    """llama.cpp does that without an error, and a larger window doesn't help there.

    A window that cuts the prompt to that size looks the same, so both are named.
    """
    init_tools(allowlist=["shell"])
    shell = get_tool("shell")
    assert shell
    shell = replace(shell, instructions="Run a command. " * 400)
    chat = [Message("system", INSTRUCTIONS[:4000]), Message("user", "hello")]
    said = ask(read, messages=chat, tools=[shell])
    assert f"read only {read:,} of" in said
    assert ("--tool-format markdown" in said) == maybe_left_out
    assert "cut off the start" in said
    assert "https://docs.ollama.com/context-length" in said


def test_tools_with_an_empty_message_do_not_fail(ask):
    """A message with only an image has no text, so nothing but the tools counts."""
    init_tools(allowlist=["shell"])
    shell = get_tool("shell")
    assert shell
    assert "read only 20 of" in ask(20, messages=[Message("user", "")], tools=[shell])


@pytest.mark.parametrize("read", [8000, 7000, 9500, 0, None])
def test_nothing_is_said_when_the_instructions_were_read(ask, read):
    assert ask(read) == ""


@pytest.mark.parametrize("stream", [True, False])
def test_a_cached_turn_is_not_mistaken_for_a_cut_one(ask, stream):
    """Some servers count only what they had not cached from the turn before."""
    assert ask(9000, stream=stream) == ""
    assert ask(600, stream=stream) == ""


def test_a_short_prompt_before_does_not_hide_a_cut(ask):
    short = [Message("system", "Be brief."), Message("user", "hello")]
    assert ask(20, messages=short) == ""
    assert "read only 2,050 of" in ask(2050)


@pytest.mark.parametrize("role", ["user", "system"])  # tool output is "system"
def test_a_long_conversation_is_not_mistaken_for_a_cut_one(ask, role):
    # Another tokenizer may need far fewer tokens for the user's language.
    chat = [
        Message("system", "Be brief."),
        Message("user", "hello"),
        Message(role, "\u4f60\u597d\u5417" * 3000),
    ]
    assert ask(1000, messages=chat) == ""


def test_hosted_providers_are_left_alone(ask):
    assert ask(2050, "openrouter/meta-llama/llama-3.1-8b-instruct") == ""
