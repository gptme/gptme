"""``reduce_log`` must return exactly what the original recursive version did.

The reference below is the pre-optimisation implementation: one truncation per
call, then every message re-parsed and every token recounted. ``reduce_log``
now keeps per-message counts and verdicts, so it must still pick the same
messages in the same order and stop in the same place.
"""

import random

import pytest

from gptme.message import Message
from gptme.util import reduce as reduce_mod
from gptme.util.reduce import message_contains_tool_use, reduce_log, truncate_msg

MODEL = "gpt-4"


def _reference_reduce_log(log, limit, prev_len=None):
    tokens = _count(log, model=MODEL)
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
        non_pinned, key=lambda t: _count(t[1].content, MODEL), reverse=True
    ):
        if candidate.role == "assistant" and any(
            marker in candidate.content
            for marker in ("<!-- think-sig:", "<think>", "<thinking>")
        ):
            continue
        truncated = truncate_msg(candidate)
        if truncated is not None:
            candidate_log = log[:i] + [truncated] + log[i + 1 :]
            if _count(candidate_log, MODEL) < tokens:
                log = candidate_log
                break

    tokens = _count(log, MODEL)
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


def _count(c, model=MODEL, **_k):
    """Deterministic 4 chars/token, so no test depends on a tokenizer download."""
    if isinstance(c, list):
        return sum(_count(m) for m in c)
    if isinstance(c, Message):
        c = c.content
    return len(c) // 4


@pytest.fixture(autouse=True)
def _quiet_console(monkeypatch):
    monkeypatch.setattr(reduce_mod.console, "log", lambda *_a, **_k: None)
    # reduce_log and the reference below must count with the same function.
    monkeypatch.setattr(reduce_mod, "len_tokens", _count)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("fraction", [0.9, 0.6, 0.3, 0.05])
def test_reduce_log_matches_reference(seed, fraction):
    msgs = _mixed_log(60, seed)
    limit = int(_count(msgs, MODEL) * fraction)

    assert list(reduce_log(msgs, limit=limit)) == _reference_reduce_log(msgs, limit)


def test_reduce_log_equal_sized_messages_keep_reference_order():
    """Ties in size are broken by position, so a tie must not reorder picks."""
    msgs = [Message("system", _block("out", 60, 1)) for _ in range(8)]
    limit = _count(msgs, MODEL) // 2

    assert list(reduce_log(msgs, limit=limit)) == _reference_reduce_log(msgs, limit)


def test_reduce_log_does_not_mutate_its_input():
    msgs = _mixed_log(30, 3)
    before = list(msgs)
    list(reduce_log(msgs, limit=_count(msgs, MODEL) // 3))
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
    cut = [truncate_msg(m) for m in msgs]
    all_truncated = sum(len(t.content) // 2 for t in cut if t is not None)
    limit = int(all_truncated * 1.1)
    assert limit < fake_len_tokens(msgs)  # estimate basis says: reduce

    monkeypatch.setattr(reduce_mod, "len_tokens", fake_len_tokens)
    monkeypatch.setattr(reduce_mod, "truncate_msg", truncate_then_switch)
    out = list(reduce_log(msgs, limit=limit))

    assert fake_len_tokens(out) <= limit  # real basis (switch already happened)


def test_reduce_log_retries_messages_rejected_on_a_stale_basis(monkeypatch):
    """A message rejected while counts were mixed must get another chance.

    The estimate (4 chars/token) is replaced by real counts (1 char/token) right
    after the first truncation, so a genuine truncation looks like growth
    against the stale cached count and is rejected. Once the counts are
    refreshed those messages are truncatable again.
    """
    real = {"on": False}

    def fake_len_tokens(c, model=MODEL, **_k):
        if isinstance(c, list):
            return sum(fake_len_tokens(m) for m in c)
        if isinstance(c, Message):
            c = c.content
        return len(c) // (1 if real["on"] else 4)

    def truncate_then_switch(msg, *a, **k):
        out = truncate_msg(msg, *a, **k)
        real["on"] = True
        return out

    msgs = [Message("system", _block("out", 60, i)) for i in range(8)]
    limit = fake_len_tokens(msgs) - 1000  # estimate basis says: reduce
    assert limit > 0

    monkeypatch.setattr(reduce_mod, "len_tokens", fake_len_tokens)
    monkeypatch.setattr(reduce_mod, "truncate_msg", truncate_then_switch)
    out = list(reduce_log(msgs, limit=limit))

    # The limit is unreachable on the real basis, so every message gets cut.
    assert all("[...]" in m.content for m in out)


def test_reduce_log_leaves_the_log_alone_when_a_recount_shows_it_fits(monkeypatch):
    """After a stall, a recount that puts the total under the limit ends it.

    Prose counts 4 chars/token on the estimate and 8 on the real tokenizer;
    code counts 4, then 1. The code messages' truncation is rejected against
    their stale estimates, the stall triggers a recount, and the real total
    (prose is cheaper than estimated) is already under the limit.
    """
    real = {"on": False}

    def fake_len_tokens(c, model=MODEL, **_k):
        if isinstance(c, list):
            return sum(fake_len_tokens(m) for m in c)
        if isinstance(c, Message):
            c = c.content
        if not real["on"]:
            return len(c) // 4
        return len(c) if "```" in c else len(c) // 8

    def truncate_then_switch(msg, *a, **k):
        out = truncate_msg(msg, *a, **k)
        real["on"] = True
        return out

    msgs = [Message("system", "prose words " * 340) for _ in range(6)]
    msgs += [Message("system", _block("out", 30, i)) for i in range(2)]
    estimate = fake_len_tokens(msgs)
    real["on"] = True
    on_real_basis = fake_len_tokens(msgs)
    real["on"] = False
    limit = (estimate + on_real_basis) // 2
    assert on_real_basis <= limit < estimate

    monkeypatch.setattr(reduce_mod, "len_tokens", fake_len_tokens)
    monkeypatch.setattr(reduce_mod, "truncate_msg", truncate_then_switch)
    out = list(reduce_log(msgs, limit=limit))

    assert out == msgs


def test_tool_use_is_parsed_once_per_message_and_tool_set(monkeypatch):
    """A compaction asks about each message many times; the answer follows the tools."""
    from gptme.tools import init_tools, tools_loaded_as
    from gptme.tools.base import ToolUse

    init_tools(["shell"])
    parsed = []
    real = ToolUse.iter_from_content

    def counted(content, **kwargs):
        parsed.append(content)
        return real(content, **kwargs)

    monkeypatch.setattr(ToolUse, "iter_from_content", counted)
    reduce_mod._tool_use_answers.clear()
    msg = Message("assistant", "```shell\nls\n```")
    assert all(message_contains_tool_use(msg) for _ in range(5))
    assert len(parsed) == 1
    with tools_loaded_as([]):
        assert not message_contains_tool_use(msg)
    assert message_contains_tool_use(msg)


def test_tool_use_answers_hold_no_conversation_text(monkeypatch):
    """They live as long as a server does, and stay bounded."""
    monkeypatch.setattr(reduce_mod, "_contains_tool_use", lambda content: False)
    reduce_mod._tool_use_answers.clear()
    for i in range(5000):
        message_contains_tool_use(Message("assistant", f"words {i} \ud800"))
    assert 0 < len(reduce_mod._tool_use_answers) <= 4096
    assert all(len(key) == 32 for key in reduce_mod._tool_use_answers)
