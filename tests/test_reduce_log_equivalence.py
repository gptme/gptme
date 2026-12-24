"""``reduce_log`` must return exactly what the original recursive version did.

The reference below is the pre-optimisation implementation: one truncation per
call, then every message re-parsed and every token recounted. ``reduce_log``
now keeps per-message counts and verdicts, so it must still pick the same
messages in the same order and stop in the same place.
"""

import random

import pytest

from gptme.llm.models import get_default_model, get_model
from gptme.message import Message, len_tokens
from gptme.util import reduce as reduce_mod
from gptme.util.reduce import message_contains_tool_use, reduce_log, truncate_msg

MODEL = "gpt-4"


def _reference_reduce_log(log, limit, prev_len=None):
    tokens = len_tokens(log, model=MODEL)
    if tokens <= limit:
        return list(log)

    non_pinned = [
        (i, m)
        for i, m in enumerate(log)
        if not m.pinned and not message_contains_tool_use(m)
    ]
    if not non_pinned:
        return list(log)

    for i, candidate in sorted(
        non_pinned, key=lambda t: len_tokens(t[1].content, MODEL), reverse=True
    ):
        if candidate.role == "assistant" and any(
            marker in candidate.content
            for marker in ("<!-- think-sig:", "<think>", "<thinking>")
        ):
            continue
        truncated = truncate_msg(candidate)
        if truncated is not None:
            candidate_log = log[:i] + [truncated] + log[i + 1 :]
            if len_tokens(candidate_log, MODEL) < tokens:
                log = candidate_log
                break

    tokens = len_tokens(log, MODEL)
    if tokens <= limit or prev_len == tokens:
        return list(log)
    return _reference_reduce_log(log, limit, prev_len=tokens)


def _block(lang: str, lines: int, seed: int, width: int = 40) -> str:
    rng = random.Random(seed)
    body = "\n".join(
        f"line {j} " + "".join(rng.choice("abcdef ghij") for _ in range(width))
        for j in range(lines)
    )
    return f"```{lang}\n{body}\n```"


def _mixed_log(n: int, seed: int) -> list[Message]:
    """Messages of every kind the reducer treats differently, denser late on."""
    rng = random.Random(seed)
    msgs = [Message("system", "system prompt", pinned=True)]
    for i in range(n):
        kind = rng.choice(
            ["output", "output", "output", "user", "tool", "think", "pinned", "plain"]
        )
        lines = rng.choice([8, 30, 80, 200]) * (2 if i > n * 0.7 else 1)
        if kind == "output":
            msgs.append(Message("system", f"out {i}\n{_block('stdout', lines, i)}"))
        elif kind == "user":
            msgs.append(Message("user", f"ask {i}\n{_block('txt', lines, i)}"))
        elif kind == "tool":
            msgs.append(
                Message("assistant", f"run {i}\n```shell\nls {i}\n```\n")
                if i % 2
                else Message(
                    "assistant", f"<details>\n{_block('x', lines, i)}\n</details>"
                )
            )
        elif kind == "think":
            msgs.append(
                Message("assistant", f"<think>plan</think>\n{_block('py', lines, i)}")
            )
        elif kind == "pinned":
            msgs.append(Message("user", _block("txt", lines, i), pinned=True))
        else:
            msgs.append(Message("assistant", f"words {i} " * rng.choice([5, 50, 400])))
    return msgs


@pytest.fixture(autouse=True)
def _quiet_console(monkeypatch):
    monkeypatch.setattr(reduce_mod.console, "log", lambda *_a, **_k: None)
    # The reference counts with MODEL's tokenizer, so reduce_log must too,
    # whatever default model the environment sets.
    monkeypatch.setattr(
        reduce_mod,
        "len_tokens",
        lambda c, model=MODEL, **_k: len_tokens(c, MODEL),
    )
    assert (get_default_model() or get_model(MODEL)).model


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("fraction", [0.9, 0.6, 0.3, 0.05])
def test_reduce_log_matches_reference(seed, fraction):
    msgs = _mixed_log(60, seed)
    limit = int(len_tokens(msgs, MODEL) * fraction)

    assert list(reduce_log(msgs, limit=limit)) == _reference_reduce_log(msgs, limit)


def test_reduce_log_equal_sized_messages_keep_reference_order():
    """Ties in size are broken by position, so a tie must not reorder picks."""
    msgs = [Message("system", _block("out", 60, 1)) for _ in range(8)]
    limit = len_tokens(msgs, MODEL) // 2

    assert list(reduce_log(msgs, limit=limit)) == _reference_reduce_log(msgs, limit)


def test_reduce_log_does_not_mutate_its_input():
    msgs = _mixed_log(30, 3)
    before = list(msgs)
    list(reduce_log(msgs, limit=len_tokens(msgs, MODEL) // 3))
    assert msgs == before


def test_reduce_log_recounts_when_the_tokenizer_becomes_available(monkeypatch):
    """Estimated and real counts must not be mixed in one running total.

    ``len_tokens`` estimates (4 chars/token) until the tokenizer download
    finishes, then counts for real. Here the switch lands right after the first
    truncation: the total started on the estimate basis while every later
    truncation is measured on the real one.
    """
    real = {"on": False}

    def fake_len_tokens(c, model=MODEL, **_k):
        if isinstance(c, list):
            return sum(fake_len_tokens(m) for m in c)
        if isinstance(c, Message):
            c = c.content
        return len(c) // (2 if real["on"] else 4)

    def truncate_then_switch(msg, *a, **k):
        out = truncate_msg(msg, *a, **k)
        real["on"] = True
        return out

    msgs = [Message("system", _block("out", 60, i)) for i in range(8)]
    all_truncated = sum(len(truncate_msg(m).content) // 2 for m in msgs)
    limit = int(all_truncated * 1.1)
    assert limit < fake_len_tokens(msgs)  # estimate basis says: reduce

    monkeypatch.setattr(reduce_mod, "len_tokens", fake_len_tokens)
    monkeypatch.setattr(reduce_mod, "truncate_msg", truncate_then_switch)
    out = list(reduce_log(msgs, limit=limit))

    assert fake_len_tokens(out) <= limit  # real basis (switch already happened)
