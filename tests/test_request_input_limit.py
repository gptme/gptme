"""limit_log's input limit: output room, small windows, and compaction callers.

Regression tests for gptme/gptme#5175 item 7 and the review of gptme/gptme#5180.
"""

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from gptme.config import ChatConfig, Config, UserConfig, get_config, set_config
from gptme.llm.models import ModelMeta, get_model
from gptme.llm.models.resolution import _default_model_var
from gptme.message import Message, len_tokens
from gptme.util.context_budget import get_context_budget, get_request_input_limit
from gptme.util.reduce import ContextLimitError, limit_log


@pytest.fixture(autouse=True)
def _clean_config(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in ("GPTME_MAX_TOKENS", "MAX_TOKENS", "GPTME_CONTEXT_BUDGET"):
        monkeypatch.delenv(name, raising=False)
    previous = get_config()
    set_config(Config(user=UserConfig()))
    yield
    set_config(previous)


@pytest.fixture
def gpt4() -> Iterator[ModelMeta]:
    """An 8192-token window with no declared max_output."""
    model = get_model("openai/gpt-4")
    assert model.context == 8192
    token = _default_model_var.set(model)
    yield model
    _default_model_var.reset(token)


def _words(n: int) -> str:
    return "word " * n


@pytest.mark.parametrize(
    ("provider", "context", "max_output", "cap", "expected"),
    [
        ("openai", 128_000, 16_000, None, 118_808),  # no cap sent: 8192 default
        ("openai", 128_000, 16_000, 32_000, 95_000),  # the cap the request sends
        ("openrouter", 128_000, 8_192, None, 118_808),  # metadata-bounded provider cap
        ("openai", 8_192, None, None, 5_144),  # default shrinks to a quarter
        ("xai", 16_000, 16_000, None, 11_000),  # max_output == context
        ("openai", 2_000, None, None, 1_000),  # tiny window: half
        ("openai", 8_192, None, 8_000, 5_144),  # cap that leaves no input
    ],
)
def test_request_input_limit(
    provider: str,
    context: int,
    max_output: int | None,
    cap: int | None,
    expected: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    set_config(Config(user=UserConfig(), chat=ChatConfig(max_tokens=cap)))
    model = ModelMeta(
        provider=provider,  # type: ignore[arg-type]
        model="openai/gpt-4o-mini" if provider == "openrouter" else "gpt-4",
        context=context,
        max_output=max_output,
    )
    # The provider resolves metadata by ID; never depend on the live model list.
    monkeypatch.setattr("gptme.llm.models.get_model", lambda _name: model)
    assert get_request_input_limit(model) == expected


@pytest.mark.parametrize("max_output", [32_000, 64_000, 100_000, 200_000])
def test_limit_stays_above_compaction_budget(max_output: int) -> None:
    """Compaction must get a chance to run before limit_log drops history."""
    model = ModelMeta(
        provider="anthropic", model="claude-x", context=200_000, max_output=max_output
    )
    budget = get_context_budget(
        model.context, max_output=max_output, model_id=model.full
    )
    assert get_request_input_limit(model) > budget


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize("max_output", [1_000, 4_096, 8_192])
def test_prepare_messages_preserves_history_before_compaction(
    provider: str, max_output: int
) -> None:
    """The real request path must retain history below the compaction budget."""
    from gptme.logmanager import prepare_messages

    model = replace(
        get_model("openai/gpt-4"),
        provider=provider,  # type: ignore[arg-type]
        context=32_768,
        max_output=max_output,
    )
    budget = get_context_budget(
        model.context, max_output=max_output, model_id=model.full
    )
    messages = [Message("system", "prompt"), Message("user", "EARLY-REQUIREMENT")]
    while True:
        candidate = [
            *messages,
            Message("assistant", _words(250)),
            Message("user", _words(250)),
        ]
        if len_tokens(candidate, model.model) > budget - 100:
            break
        messages = candidate
    assert budget - 700 < len_tokens(messages, model.model) < budget
    token = _default_model_var.set(model)
    try:
        assert prepare_messages(messages) == messages
    finally:
        _default_model_var.reset(token)


def test_limit_log_leaves_room_for_output(gpt4: ModelMeta) -> None:
    msgs = [
        Message("system", "You are a helpful assistant."),
        *(
            Message("user" if i % 2 == 0 else "assistant", f"{i} " + _words(300))
            for i in range(40)
        ),
    ]
    kept = limit_log(msgs)
    assert len_tokens(kept, gpt4.model) <= 5144
    assert kept[-1] is msgs[-1]


def test_large_system_prompt_does_not_reopen_the_window(gpt4: ModelMeta) -> None:
    """The kept size must not jump when the system prompt crosses the limit.

    gptme/gptme#5180 refilled the whole window with history once the system
    prompt alone reached the limit, leaving no tokens for the reply.
    """
    tail = [
        Message("user" if i % 2 == 0 else "assistant", f"{i} " + _words(90))
        for i in range(60)
    ]
    for n in (5000, 5100, 5200, 5300, 6300, 7000):
        system = Message("system", _words(n))
        always = len_tokens([system], gpt4.model)
        kept = limit_log([system, *tail])
        used = len_tokens(kept, gpt4.model)
        assert len(kept) > 1 and kept[-1] is tail[-1]
        assert gpt4.context - used >= (gpt4.context - always) // 2, n


def test_small_window_keeps_the_latest_tool_step(gpt4: ModelMeta) -> None:
    """Dropping the latest result would make the model repeat the call forever."""
    log = [
        Message("system", _words(6300)),
        Message("user", "list the files"),
        Message("assistant", "```shell\nls\n```"),
        Message("system", "Ran command: `ls`\n\nREADME.md"),
    ]
    assert limit_log(log) == log


def test_latest_request_may_use_the_output_reserve(gpt4: ModelMeta) -> None:
    log = [Message("system", _words(4500)), Message("user", _words(2000))]
    assert 5144 < len_tokens(log, gpt4.model) < gpt4.context
    assert limit_log(log) == log

    with pytest.raises(ContextLimitError):
        limit_log([log[0], Message("user", _words(4500))])


@pytest.mark.parametrize("context", [2_000, 8_192, 16_000, 33_000, 128_000, 200_000])
@pytest.mark.parametrize("cap", [None, 500, 4_000, 32_000, 150_000])
@pytest.mark.parametrize("provider", ["openai", "anthropic", "openrouter"])
def test_checkpoint_fit_implies_limit_log_keeps_everything(
    provider: str, cap: int | None, context: int
) -> None:
    """History accepted for a checkpoint turn must not be trimmed before it."""
    from gptme.tools.autocompact.resume import _checkpoint_fits

    set_config(Config(user=UserConfig(), chat=ChatConfig(max_tokens=cap)))
    model = ModelMeta(
        provider=provider,  # type: ignore[arg-type]
        model="gpt-4",
        context=context,
        max_output=context // 2,
    )
    with patch(
        "gptme.tools.autocompact.resume.len_tokens",
        return_value=get_request_input_limit(model) + 1,
    ):
        assert not _checkpoint_fits([], model)


@pytest.mark.parametrize("native", [True, False])
def test_compaction_sees_early_history_past_the_metadata_reserve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, native: bool
) -> None:
    """Drive the real hook with history in the gap gptme/gptme#5180 opened.

    With a 64k max_output on a 200k window, reserving the metadata allowance
    would cut everything above 135k before the summarizer or the checkpoint
    turn saw it.
    """
    from gptme.logmanager import LogManager, prepare_messages
    from gptme.tools.autocompact import hook, native_anthropic

    model = replace(
        get_model("anthropic/claude-sonnet-4-5" if native else "openai/gpt-4"),
        context=200_000,
        max_output=64_000,
    )
    token = _default_model_var.set(model)
    try:
        messages = [Message("system", "prompt"), Message("user", "start")]
        for i in range(80):
            # Past keep_head, so it only survives if the summarizer sees it.
            early = "EARLY-REQUIREMENT " if i == 5 else ""
            messages.append(Message("assistant", f"step {i} {early}" + _words(1000)))
            messages.append(Message("user", f"next {i} " + _words(1000)))
        assert 150_000 < len_tokens(messages, model.model) < 185_000
        manager = LogManager(messages, logdir=tmp_path / "conv", lock=False)
        seen: list[Message] = []

        def compact(msgs: list[Message], *args: object, **kwargs: object) -> None:
            seen.extend(msgs)

        monkeypatch.setattr(hook, "should_auto_compact", lambda *a, **k: "summarize")
        monkeypatch.setattr(
            native_anthropic, "anthropic_compaction_supported", lambda _: True
        )
        monkeypatch.setattr(native_anthropic, "anthropic_native_compact", compact)
        hook._last_autocompact_attempt.clear()
        hook._failed_summarize.clear()

        out = [m for m in hook.autocompact_hook(manager) if isinstance(m, Message)]

        if native:
            assert any("EARLY-REQUIREMENT" in m.content for m in seen)
        # Native declined or does not apply: a normal checkpoint turn is queued.
        request = next(m for m in out if m.role == "user")
        turn = prepare_messages([*manager.log.messages, request])
        assert any("EARLY-REQUIREMENT" in m.content for m in turn)
    finally:
        _default_model_var.reset(token)
