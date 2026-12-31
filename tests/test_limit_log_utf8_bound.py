"""limit_log uses a UTF-8 byte bound to skip tokenizer loading when the log provably fits;
the selection must be identical to exact counting in every case."""

import dataclasses
import random
import subprocess
import sys
from pathlib import Path
from typing import Literal
from unittest.mock import patch

import pytest

from gptme.llm.models import get_model
from gptme.message import Message
from gptme.util import reduce as reduce_mod

_REPO_ROOT = str(Path(__file__).parent.parent)
_ALPHABETS = [
    "abc def ghi\n",
    "日本語のテキスト",
    "😀🙂🤖 emoji ",
    "def f(x):\n    return x*2\n",
    "ÅÄÖ åäö ",
]


def _random_log(rng: random.Random) -> list[Message]:
    log = [Message("system", "sys " * rng.randint(1, 30))]
    for _ in range(rng.randint(1, 25)):
        text = "".join(
            rng.choice(rng.choice(_ALPHABETS)) for _ in range(rng.randint(1, 400))
        )
        msg = Message(
            rng.choice(["user", "assistant", "system"]), text, pinned=rng.random() < 0.1
        )
        log.append(msg)
    return log


def _outcome(fn):
    """Selected message identities, or the error type/message (tiny contexts raise)."""
    try:
        return [id(m) for m in fn()]
    except Exception as e:
        return (type(e).__name__, str(e))


def _exact_limit_log(log):
    """Reference: limit_log with the bound disabled (bound always 'too large')."""
    with patch.object(reduce_mod, "_utf8_bound", lambda msgs: 10**12):
        return reduce_mod.limit_log(log)


@pytest.mark.parametrize("seed", range(40))
def test_limit_log_matches_exact_counting(seed):
    rng = random.Random(seed)
    model = get_model("openai/gpt-4o")
    log = _random_log(rng)
    for context in (50, 300, 1500, 8000, 128000):
        fake = dataclasses.replace(model, context=context)
        with patch("gptme.llm.models.get_default_model", return_value=fake):
            assert _outcome(lambda: reduce_mod.limit_log(log)) == _outcome(
                lambda: _exact_limit_log(log)
            )


def test_bound_is_upper_bound_of_token_count():
    from gptme.util.tokens import len_tokens

    rng = random.Random(1)
    for _ in range(50):
        log = _random_log(rng)
        assert len_tokens(log, "gpt-4") <= reduce_mod._utf8_bound(log)


def test_lone_surrogate_matches_exact_counting():
    """Both the UTF-8 byte bound and exact counting accept lone surrogates."""
    model = get_model("openai/gpt-4o")
    log = [Message("system", "sys"), Message("user", "bad \udcff byte")]
    with patch("gptme.llm.models.get_default_model", return_value=model):
        fast = reduce_mod.limit_log(log)
        exact = _exact_limit_log(log)
        assert [id(m) for m in fast] == [id(m) for m in log]
        assert [id(m) for m in fast] == [id(m) for m in exact]


def test_fitting_log_does_not_load_tokenizer(tmp_path):
    code = (
        "import sys\n"
        "from unittest.mock import patch\n"
        "from gptme.llm.models import get_model\n"
        "from gptme.message import Message\n"
        "from gptme.util import reduce\n"
        "m = get_model('openai/gpt-4o')\n"
        "log = [Message('system','hi'), Message('user','hello')]\n"
        "with patch('gptme.llm.models.get_default_model', return_value=m):\n"
        "    out = reduce.limit_log(log)\n"
        "assert len(out) == 2\n"
        "assert 'tiktoken' not in sys.modules\n"
    )
    r = subprocess.run(
        [sys.executable, "-c", code],
        cwd=_REPO_ROOT,
        capture_output=True,
        check=False,
        text=True,
        env={"PYTHONPATH": _REPO_ROOT, "HOME": str(tmp_path), "PATH": "/usr/bin:/bin"},
    )
    assert r.returncode == 0, r.stderr


_ROLES: tuple[Literal["user", "assistant"], ...] = ("user", "assistant")


def test_limit_log_counts_tokens_linearly():
    """Once the UTF-8 byte bound is crossed, limit_log must count tokens in O(N),
    not recount the growing tail list on every message (which was O(N^2))."""
    from gptme.util.tokens import get_tokenizer
    from gptme.util.tokens import len_tokens as real_len_tokens

    model = dataclasses.replace(
        get_model("anthropic/claude-sonnet-4-20250514"), context=200_000
    )
    # ~100k tokens (~300 KB UTF-8): exceeds the 200k-context UTF-8 byte bound
    # (~190 KB) while still fitting comfortably within the token limit.
    log = [Message("system", "System instructions. " * 200, pinned=True)]
    for i in range(200):
        role = _ROLES[i % 2]
        log.append(Message(role, f"Message {i}: " + ("word " * 300)))

    # Load the tokenizer first: its arrival triggers one recount.
    get_tokenizer(model.model)
    counted_messages = 0

    def counting_len_tokens(content, model_name):
        nonlocal counted_messages
        if isinstance(content, list):
            counted_messages += len(content)
        else:
            counted_messages += 1
        return real_len_tokens(content, model_name)

    with (
        patch("gptme.llm.models.get_default_model", return_value=model),
        patch.object(reduce_mod, "len_tokens", side_effect=counting_len_tokens),
    ):
        result = reduce_mod.limit_log(log)

    assert [id(m) for m in result] == [id(m) for m in log]
    assert counted_messages > 0, "log too small: the exact count never ran"
    # Every message should be counted at most once (initial system + tail).
    assert counted_messages <= len(log), (
        f"Expected O(N) token counts (<= {len(log)}), got {counted_messages}"
    )


def test_limit_log_incremental_matches_recounting_boundary():
    """Incremental accumulation must select the exact same messages as recounting
    the full candidate list on every iteration, including right at the cutoff."""
    from gptme.util.context_budget import get_request_input_limit
    from gptme.util.tokens import len_tokens

    base_model = get_model("openai/gpt-4o")
    rng = random.Random(123)
    log = [
        Message("system", "System prompt " * 20, pinned=True),
        Message("user", "Pinned task " * 15, pinned=True),
    ]
    for i in range(60):
        role = rng.choice(_ROLES)
        text = "".join(
            rng.choice(rng.choice(_ALPHABETS)) for _ in range(rng.randint(20, 200))
        )
        log.append(Message(role, f"{i}: {text}", pinned=(i == 10)))

    def reference_tail_ids(model_meta) -> list[int]:
        # Mirrors the pre-optimization O(N^2) recounting selection.
        context = model_meta.context
        input_limit = get_request_input_limit(model_meta)
        initial_sys = [log[0]]
        log_tail = log[1:]
        extra_pinned_ids = {id(m) for m in log_tail if m.pinned}
        always_msgs = initial_sys + [m for m in log_tail if id(m) in extra_pinned_ids]
        always_tokens = len_tokens(always_msgs, model_meta.model)
        room = max(0, context - always_tokens)
        tail_budget = max(
            input_limit - always_tokens,
            min(reduce_mod._MIN_TAIL_TOKENS, room // 2),
        )
        picked: list[Message] = []
        for m in reversed(log_tail):
            if id(m) in extra_pinned_ids:
                continue
            picked.append(m)
            if len_tokens(picked, model_meta.model) > tail_budget:
                picked.pop()
                break
        kept = {id(m) for m in always_msgs} | {id(m) for m in picked}
        return [id(m) for m in log if id(m) in kept]

    for context in (100, 500, 1200, 3000, 8000, 128000):
        fake = dataclasses.replace(base_model, context=context)
        with patch("gptme.llm.models.get_default_model", return_value=fake):
            got = [id(m) for m in reduce_mod.limit_log(log)]
            assert got == reference_tail_ids(fake)


@pytest.mark.parametrize("failed_loads", [1, 5, 20, 30, 1000])
def test_limit_log_recounts_when_tokenizer_arrives_midway(failed_loads):
    """Estimates made before a slow tokenizer download finished must not stay in
    the running count: for CJK text they are several times too low."""
    from gptme.util import tokens as tokens_mod
    from gptme.util.context_budget import get_request_input_limit

    model = dataclasses.replace(get_model("openai/gpt-4"), context=20_000)
    log = [Message("system", "System prompt")]
    for i in range(80):
        role = _ROLES[i % 2]
        log.append(Message(role, f"{i} " + "日本語のテキスト" * 60))

    real_get_tokenizer = tokens_mod.get_tokenizer
    lookups = 0

    def flaky_get_tokenizer(name):
        nonlocal lookups
        lookups += 1
        return None if lookups <= failed_loads else real_get_tokenizer(name)

    with (
        patch("gptme.llm.models.get_default_model", return_value=model),
        patch.dict(tokens_mod._tokenizer_cache, clear=True),
        patch.dict(tokens_mod._token_cache, clear=True),
    ):
        with patch.object(tokens_mod, "get_tokenizer", flaky_get_tokenizer):
            kept = reduce_mod.limit_log(log)
        if failed_loads == 1000:  # never arrived: estimates are all there is
            assert not tokens_mod.tokenizer_loaded(model.model)
            return
        kept_tokens = tokens_mod.len_tokens(kept, model.model)
        assert kept_tokens <= get_request_input_limit(model)
        assert [id(m) for m in kept] == [id(m) for m in reduce_mod.limit_log(log)]


def test_limit_log_recounts_when_another_thread_loads_the_tokenizer():
    """The tokenizer may appear between two counts, not only during one."""
    from gptme.util import tokens as tokens_mod
    from gptme.util.context_budget import get_request_input_limit

    model = dataclasses.replace(get_model("openai/gpt-4"), context=20_000)
    log = [Message("system", "System prompt")] + [
        Message(_ROLES[i % 2], f"{i} " + "日本語のテキスト" * 60) for i in range(80)
    ]
    tokenizer = tokens_mod.get_tokenizer(model.model)
    assert tokenizer is not None

    real_bound = reduce_mod._utf8_bound
    bounds = 0

    def bound_then_load(msgs):
        # Called once per message, before its count: load just ahead of one.
        nonlocal bounds
        bounds += 1
        if bounds == 40:
            tokens_mod._tokenizer_cache[model.model] = tokenizer
        return real_bound(msgs)

    def cached_only(name):
        return tokens_mod._tokenizer_cache.get(name)

    with (
        patch("gptme.llm.models.get_default_model", return_value=model),
        patch.dict(tokens_mod._tokenizer_cache, clear=True),
        patch.dict(tokens_mod._token_cache, clear=True),
        patch.object(tokens_mod, "get_tokenizer", cached_only),
        patch.object(reduce_mod, "_utf8_bound", bound_then_load),
    ):
        kept = reduce_mod.limit_log(log)
        assert bounds >= 40, "the tokenizer was never loaded"
        assert tokens_mod.len_tokens(kept, model.model) <= get_request_input_limit(
            model
        )
