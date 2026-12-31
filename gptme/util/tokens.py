import hashlib
import logging
import math
import os
import threading
import time
import typing

if typing.TYPE_CHECKING:
    import tiktoken  # fmt: skip

    from ..message import Message  # fmt: skip


# Global cache mapping hashes to token counts
_token_cache: dict[tuple[str, str], int] = {}
_token_cache_lock = threading.Lock()

# A conversation is counted from its first message to its last. With more messages
# than entries here, each lookup finds that its entry was just dropped, and every
# count starts from nothing. An entry takes about 300 bytes.
_TOKEN_CACHE_MAX = 20_000

# Cache for successfully loaded tokenizers (keyed by model name).
# Unlike @lru_cache, failed loads (timeout / offline) are NOT stored here,
# so a future call can retry (e.g. after network recovery or TIKTOKEN_CACHE_DIR is populated).
_tokenizer_cache: dict[str, "tiktoken.Encoding"] = {}

# Tracks encoding downloads currently in progress: encoding_name -> (thread, result_holder).
# While a thread is running for an encoding, new callers join it instead of spawning a
# duplicate — prevents unbounded stuck daemon threads in long-running offline sessions.
_inflight_loads: dict[str, "tuple[threading.Thread, list]"] = {}
_inflight_lock = threading.Lock()

# Encoding name -> monotonic time before which a failed or timed-out download is
# not retried. len_tokens() runs for every message, often more than a hundred
# times per reply: without this, an offline run repeats the warning each time and
# a network that silently drops packets costs the full timeout each time.
_retry_after: dict[str, float] = {}
_RETRY_SECONDS = 600.0

_warned_models: set[str] = set()

_ENCODE_PIECE_CHARS = 100_000

logger = logging.getLogger(__name__)


def _parse_tiktoken_timeout() -> float:
    """Parse GPTME_TIKTOKEN_TIMEOUT from the environment, falling back to 5.0."""
    raw = os.environ.get("GPTME_TIKTOKEN_TIMEOUT", "5.0")
    try:
        val = float(raw)
        if math.isnan(val) or math.isinf(val):
            logger.warning(
                f"Invalid GPTME_TIKTOKEN_TIMEOUT value {raw!r} (NaN or infinite); using default 5.0 seconds."
            )
            return 5.0
        return val
    except ValueError:
        logger.warning(
            f"Invalid GPTME_TIKTOKEN_TIMEOUT value {raw!r}; using default 5.0 seconds."
        )
        return 5.0


# Timeout (seconds) for tiktoken encoding fetches. On first use tiktoken may
# need to download BPE data from the internet (~1-2 MB per encoding). Users
# on airgapped systems or pointing gptme at a local endpoint (Ollama, vLLM,
# LiteLLM, …) would otherwise block here indefinitely on a TCP black-hole.
#
# Set GPTME_TIKTOKEN_TIMEOUT=0 to skip tiktoken entirely (always use the
# ~4 chars/token approximation). Set a larger value if the download
# consistently times out on a slow internet connection.
_TIKTOKEN_TIMEOUT = _parse_tiktoken_timeout()


def _load_encoding(name: str) -> "tiktoken.Encoding":
    """Load a tiktoken encoding (may trigger a network download on first use)."""
    import tiktoken  # fmt: skip

    return tiktoken.get_encoding(name)


class _GetTokenizer:
    """Callable that loads tokenizers with timeout, caching only successful results.

    Exposes ``cache_clear()`` for test compatibility with the previous
    ``@lru_cache``-based implementation.
    """

    def __call__(self, model: str) -> "tiktoken.Encoding | None":
        """Get the tokenizer for a given model, with caching and fallbacks.

        Returns None if tiktoken is unavailable or encodings can't be loaded
        (e.g. offline/airgapped environments). Callers should fall back to
        character-based approximation when None is returned.

        Successful loads are cached. A failed or timed-out load is retried after
        ``_RETRY_SECONDS``, or as soon as a late download finishes.

        The first call for a given encoding may trigger a network download of
        BPE data from OpenAI's CDN. To avoid blocking indefinitely on local /
        airgapped setups, the download is wrapped in a timeout controlled by
        the GPTME_TIKTOKEN_TIMEOUT env var (default 5 s). Set it to 0 to
        always use the char-based approximation without attempting a download.
        Pre-cache the encodings by running once with internet access, or set
        TIKTOKEN_CACHE_DIR to a directory containing the pre-downloaded files.
        """
        if model in _tokenizer_cache:
            return _tokenizer_cache[model]

        try:
            import tiktoken  # fmt: skip
        except ImportError:
            logger.warning(
                "tiktoken not installed. Token counts will use character-based approximation."
            )
            return None

        # Allow users to skip tiktoken entirely (useful for local-only setups).
        if _TIKTOKEN_TIMEOUT <= 0:
            logger.debug(
                "GPTME_TIKTOKEN_TIMEOUT<=0: skipping tiktoken, using char-based approximation."
            )
            return None

        encoding_name = "cl100k_base"
        try:
            # Determine the encoding name without loading BPE data (instant).
            # Strip known provider prefixes so tiktoken can match the bare model
            # name (e.g. "openai/o1" → "o1").
            bare_model = _bare_model_name(model)

            try:
                # MODEL_TO_ENCODING is a static dict — no network needed.
                _enc: str | None = tiktoken.model.MODEL_TO_ENCODING.get(bare_model)
                if _enc is None:
                    # Check prefix table (e.g. "gpt-3.5-turbo-*")
                    _enc = next(
                        (
                            enc
                            for prefix, enc in tiktoken.model.MODEL_PREFIX_TO_ENCODING.items()
                            if bare_model.startswith(prefix)
                        ),
                        None,
                    )
                if _enc is None:
                    global _warned_models
                    if bare_model not in _warned_models:
                        logger.debug(
                            f"No tokenizer for '{bare_model}'. Using tiktoken cl100k_base."
                            " Use results only as estimates."
                        )
                        _warned_models |= {bare_model}
                    encoding_name = "cl100k_base"
                else:
                    encoding_name = _enc
            except AttributeError:
                # Older tiktoken versions may not expose MODEL_TO_ENCODING.
                encoding_name = "cl100k_base"

            if time.monotonic() < _retry_after.get(encoding_name, 0.0):
                return None

            # Load encoding with a timeout so we don't hang on airgapped systems.
            # Use a daemon thread so a timed-out fetch doesn't keep a short-lived
            # process alive — non-daemon threads block process exit until they finish,
            # which can delay CLI exit by the full TCP timeout.
            #
            # At most one thread runs per encoding_name at a time.  If a previous
            # call already spawned a thread for this encoding and it is still running
            # (i.e. the download is stuck), we join that same thread instead of
            # starting another — prevents unbounded stuck threads in long sessions.
            with _inflight_lock:
                if encoding_name in _inflight_loads:
                    t, result_holder = _inflight_loads[encoding_name]
                else:
                    result_holder = [None]
                    _enc = encoding_name  # capture for closure

                    def _do_load() -> None:
                        try:
                            result_holder[0] = _load_encoding(_enc)
                        except Exception as exc:
                            result_holder[0] = exc
                        finally:
                            with _inflight_lock:
                                # A slow download that finished after the caller
                                # gave up is usable from the next call on.
                                if not isinstance(result_holder[0], Exception):
                                    _retry_after.pop(_enc, None)
                                _inflight_loads.pop(_enc, None)

                    t = threading.Thread(
                        target=_do_load, daemon=True, name="tiktoken-fetch"
                    )
                    t.start()
                    _inflight_loads[encoding_name] = (t, result_holder)

            t.join(timeout=_TIKTOKEN_TIMEOUT)

            if t.is_alive():
                # Thread still running after timeout.  Leave it in _inflight_loads
                # so the next call for this encoding joins the same thread rather
                # than spawning yet another one.
                with _inflight_lock:
                    # Not if the download finished since the check above.
                    if encoding_name in _inflight_loads:
                        _retry_after[encoding_name] = time.monotonic() + _RETRY_SECONDS
                logger.warning(
                    f"tiktoken encoding '{encoding_name}' fetch timed out after"
                    f" {_TIKTOKEN_TIMEOUT:.1f}s. Using character-based approximation"
                    " (~4 chars/token). For offline/local-model use: pre-cache by"
                    " running once with internet access, or set TIKTOKEN_CACHE_DIR"
                    " to a directory with the encoding files. Set"
                    " GPTME_TIKTOKEN_TIMEOUT=0 to always use the approximation."
                )
                return None

            enc_or_exc = result_holder[0]
            if isinstance(enc_or_exc, Exception):
                raise enc_or_exc

            if enc_or_exc is not None:
                _tokenizer_cache[model] = enc_or_exc
            return enc_or_exc

        except Exception as e:
            _retry_after[encoding_name] = time.monotonic() + _RETRY_SECONDS
            logger.warning(
                f"Failed to load tiktoken encoding ({type(e).__name__}). "
                "Token counts will use character-based approximation (~4 chars/token). "
                "Set GPTME_TIKTOKEN_TIMEOUT=0 to skip the download."
            )
            logger.debug("tiktoken load failed: %s", e)
            return None

    def cache_clear(self) -> None:
        """Clear the tokenizer cache (for testing or after environment changes)."""
        _tokenizer_cache.clear()
        _retry_after.clear()
        with _inflight_lock:
            _inflight_loads.clear()


get_tokenizer = _GetTokenizer()


def tokenizer_loaded(model: str) -> bool:
    """Whether ``len_tokens`` counts exactly for this model. Never loads anything."""
    return model in _tokenizer_cache


_PROVIDER_PREFIXES = (
    "openai/",
    "openrouter/openai/",
    "requesty/openai/",
    "gptme/openrouter/openai/",
    "anthropic/",
    "google/",
    "azure/",
    "vertex/",
)


def _bare_model_name(model: str) -> str:
    """Strip a recognized provider route from a tiktoken model name."""
    for prefix in _PROVIDER_PREFIXES:
        if model.startswith(prefix):
            return model[len(prefix) :]
    return model


def has_known_tokenizer(model: str) -> bool:
    """Return True if tiktoken has a native encoding for this model.

    Returns False for models that fall back to cl100k_base (e.g. Claude,
    Gemini, or any unrecognized name), so callers can warn the user that
    the count is an estimate. This check is instant — it never loads BPE
    data or touches the network.
    """
    try:
        import tiktoken  # fmt: skip
    except ImportError:
        return False

    bare_model = _bare_model_name(model)
    try:
        if tiktoken.model.MODEL_TO_ENCODING.get(bare_model) is not None:
            return True
        return any(
            bare_model.startswith(prefix)
            for prefix in tiktoken.model.MODEL_PREFIX_TO_ENCODING
        )
    except AttributeError:
        return False


def _hash_content(content: str) -> str:
    """Create a hash of the content"""
    return hashlib.sha256(content.encode("utf-8", errors="surrogatepass")).hexdigest()


def encode_text(tokenizer: "tiktoken.Encoding", text: str) -> list[int]:
    """Tokenize ``text``, with special tokens like ``<|endoftext|>`` as plain text.

    tiktoken's regex gives up with a ValueError on about a million blanks in a row,
    which a command or a file can contain. Such text is tokenized in pieces: where
    two pieces meet, the tokens can differ slightly from those of the whole.
    """
    try:
        return tokenizer.encode(text, disallowed_special=[])
    except ValueError:
        return [
            token
            for start in range(0, len(text), _ENCODE_PIECE_CHARS)
            for token in tokenizer.encode(
                text[start : start + _ENCODE_PIECE_CHARS], disallowed_special=[]
            )
        ]


def len_tokens(content: "str | Message | list[Message]", model: str) -> int:
    """Get the number of tokens in a string, message, or list of messages.

    Uses efficient caching with content hashing to minimize memory usage while
    maintaining fast repeated calculations, which is especially important for
    conversations with many messages.
    """
    from ..message import Message  # fmt: skip

    if isinstance(content, list):
        return sum(len_tokens(msg, model) for msg in content)
    if isinstance(content, Message):
        content = content.content

    assert isinstance(content, str), content
    # Check cache using hash
    content_hash = _hash_content(content)
    cache_key = (content_hash, model)
    with _token_cache_lock:
        cached = _token_cache.get(cache_key)
    if cached is not None:
        return cached

    # Calculate and cache
    tokenizer = get_tokenizer(model)
    if tokenizer is not None:
        count = len(encode_text(tokenizer, content))
        # Only cache real token counts — approximations are not cached so that
        # accurate counts are used if the tokenizer later becomes available
        # (e.g. after network recovery in an offline environment).
        with _token_cache_lock:
            _token_cache[cache_key] = count
            # Limit cache size by removing oldest entries if needed
            while len(_token_cache) > _TOKEN_CACHE_MAX and _token_cache:
                # Remove first item (oldest in insertion order)
                _token_cache.pop(next(iter(_token_cache)), None)
    else:
        # Approximate: ~4 characters per token for English text
        count = len(content) // 4

    return count
