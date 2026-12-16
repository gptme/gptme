"""limit_log uses a UTF-8 byte bound to skip tokenizer loading when the log provably fits;
the selection must be identical to exact counting in every case."""

import dataclasses
import random
import subprocess
import sys
from pathlib import Path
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
        with patch.object(reduce_mod, "get_default_model", return_value=fake):
            assert _outcome(lambda: reduce_mod.limit_log(log)) == _outcome(
                lambda: _exact_limit_log(log)
            )


def test_bound_is_upper_bound_of_token_count():
    from gptme.util.tokens import len_tokens

    rng = random.Random(1)
    for _ in range(50):
        log = _random_log(rng)
        assert len_tokens(log, "gpt-4") <= reduce_mod._utf8_bound(log)


def test_lone_surrogate_raises_like_exact_counting():
    """Master's len_tokens raises on lone surrogates; the bound must not hide that."""
    model = get_model("openai/gpt-4o")
    log = [Message("system", "sys"), Message("user", "bad \udcff byte")]
    with patch.object(reduce_mod, "get_default_model", return_value=model):
        assert _outcome(lambda: reduce_mod.limit_log(log)) == _outcome(
            lambda: _exact_limit_log(log)
        )


def test_fitting_log_does_not_load_tokenizer(tmp_path):
    code = (
        "import sys\n"
        "from unittest.mock import patch\n"
        "from gptme.llm.models import get_model\n"
        "from gptme.message import Message\n"
        "from gptme.util import reduce\n"
        "m = get_model('openai/gpt-4o')\n"
        "log = [Message('system','hi'), Message('user','hello')]\n"
        "with patch.object(reduce,'get_default_model',return_value=m):\n"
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
