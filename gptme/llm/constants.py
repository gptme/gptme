# Shared constants for the llm package.

import math
from typing import TypeVar

# Minimum tokens reserved for the actual response content when a thinking budget
# is active. Prevents near-zero response budgets when the caller supplies a
# max_tokens value that is only slightly above the thinking budget.
_MIN_RESPONSE_TOKENS = 256

# Shows in rankings on openrouter.ai. Defined here so importers (e.g. the
# Perplexity browser backend) don't pull in the openai SDK transitively.
OPENROUTER_APP_HEADERS = {
    "HTTP-Referer": "https://github.com/gptme/gptme",
    "X-Title": "gptme",
}


_T = TypeVar("_T")


# Where local/ models are looked for when OPENAI_BASE_URL is not set.
OLLAMA_DEFAULT_BASE_URL = "http://127.0.0.1:11434/v1"


# About 23 days. Sockets refuse inf and anything over 2**31 ms (OverflowError).
_MAX_API_TIMEOUT = 2_000_000.0


def parse_api_timeout(raw: str | None, default: _T) -> float | _T:
    """Parse LLM_API_TIMEOUT (seconds). Empty -> *default*; must be a number > 0 (inf = no timeout, still allowed).

    0, negative and NaN used to be accepted: 0 made every request time out
    instantly (retried 11 times with backoff, looking like a hang), -1/nan failed
    on the first request with an opaque httpx error.
    """
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid LLM_API_TIMEOUT value: {raw!r}. Must be a valid number."
        ) from exc
    if math.isnan(value) or value <= 0:
        raise ValueError(
            f"Invalid LLM_API_TIMEOUT value: {raw!r}. Must be a positive number of seconds."
        )
    return min(value, _MAX_API_TIMEOUT)
