"""Anchor provider input usage to an unchanged stored prefix."""

import hashlib
import json
from weakref import WeakKeyDictionary

from ..message import Message, len_tokens

_DIGEST_KEYS = (
    "role",
    "content",
    "files",
    "file_hashes",
    "ui_only",
    "ephemeral_ttl",
    "call_id",
)
_NO_PROMPT_GEN = object()
_MESSAGE_DIGEST_CACHE: WeakKeyDictionary[Message, tuple[tuple, bytes]] = (
    WeakKeyDictionary()
)


def _message_digest_bytes(message: Message) -> bytes:
    """Serialize the digest-relevant fields of a message (plus NUL delimiter).

    Cached per frozen ``Message`` when ``files`` and ``file_hashes`` are empty
    (the common case). ``Message.__eq__``/``__hash__`` only cover role and
    content, so distinct messages can share a cache slot: every other digested
    field is stored in the entry's key and validated on lookup.
    """
    prompt_gen = (
        message.metadata["prompt_generation"]
        if message.metadata and "prompt_generation" in message.metadata
        else _NO_PROMPT_GEN
    )
    cacheable = not message.files and not message.file_hashes
    cache_key = (
        message.call_id,
        message.ui_only,
        message.ephemeral_ttl,
        prompt_gen,
    )
    if cacheable:
        cached = _MESSAGE_DIGEST_CACHE.get(message)
        if cached is not None and cached[0] == cache_key:
            return cached[1]

    fields = message.to_dict(keys=_DIGEST_KEYS)
    if prompt_gen is not _NO_PROMPT_GEN:
        fields["prompt_generation"] = prompt_gen
    payload = json.dumps(fields, sort_keys=True).encode() + b"\x00"
    if cacheable:
        _MESSAGE_DIGEST_CACHE[message] = (cache_key, payload)
    return payload


def _digest_chunks(message: Message):
    yield _message_digest_bytes(message)


def prefix_digests(messages: list[Message]) -> list[str]:
    """Digest of every prefix ``messages[:i]``, computed in a single pass."""
    digest = hashlib.sha256()
    digests = [digest.copy().hexdigest()]
    for message in messages:
        digest.update(_message_digest_bytes(message))
        digests.append(digest.copy().hexdigest())
    return digests


def input_log_digest(messages: list[Message]) -> str:
    """Fingerprint input structure, excluding timestamps and response metadata."""
    digest = hashlib.sha256()
    for message in messages:
        digest.update(_message_digest_bytes(message))
    return digest.hexdigest()


def anchor_context_usage(
    response: Message, count: int, digest: str, model: str
) -> None:
    """Persist the stored-input anchor only for responses with provider usage."""
    if response.metadata and response.metadata.get("usage"):
        response.metadata["input_log_messages"] = count
        response.metadata["input_log_digest"] = digest
        response.metadata.setdefault("model", model)
        # Record the requested model identity that produced this usage.
        # ``metadata["model"]`` may be a provider-reported bare name that two
        # providers share (e.g. ``claude-sonnet-4-5`` for both Anthropic and
        # OpenRouter), so it cannot guard against a provider switch; compare
        # the requested qualified name exactly instead.
        response.metadata["input_log_model"] = model


def measure_context_tokens(messages: list[Message], model: str) -> int:
    """Last valid provider input + estimated response/tail; text-only fallback.

    UsageData normalizes input_tokens to *uncached* input for every provider,
    so cache reads and writes must be included. The response itself was not in
    that request: count it along with subsequent messages. A prefix digest keeps
    usage from surviving a compaction view, edit, or switch to a sibling branch;
    the anchored model identity additionally invalidates it on a model or
    provider change. Legacy logs without an anchor use the estimate until a new
    response arrives.
    """
    candidates: list[tuple[int, str, int]] = []
    for index, response in enumerate(messages):
        metadata = response.metadata or {}
        usage = metadata.get("usage")
        count = metadata.get("input_log_messages")
        expected = metadata.get("input_log_digest")
        if response.role != "assistant" or response.ui_only or not usage:
            continue
        if count != index or not expected:
            continue
        stored_model = metadata.get("input_log_model")
        if stored_model is not None and stored_model != model:
            continue
        counts = (
            usage.get("input_tokens", 0),
            usage.get("cache_read_tokens", 0),
            usage.get("cache_creation_tokens", 0),
        )
        if any(not isinstance(value, int) or value < 0 for value in counts):
            continue
        total = sum(counts)
        if total <= 0:
            continue
        candidates.append((index, expected, total))

    if candidates:
        candidate_indices = {index for index, _, _ in candidates}
        max_index = candidates[-1][0]
        digest = hashlib.sha256()
        prefix_by_index: dict[int, str] = {}
        if 0 in candidate_indices:
            prefix_by_index[0] = digest.copy().hexdigest()
        for idx in range(max_index):
            digest.update(_message_digest_bytes(messages[idx]))
            next_idx = idx + 1
            if next_idx in candidate_indices:
                prefix_by_index[next_idx] = digest.copy().hexdigest()

        for index, expected, total in reversed(candidates):
            if prefix_by_index[index] == expected:
                tail = [message for message in messages[index:] if not message.ui_only]
                return total + len_tokens(tail, model)

    visible = [message for message in messages if not message.ui_only]
    return len_tokens(visible, model)


def measure_provider_overhead(
    messages: list[Message], model: str, count_model: str
) -> int:
    """Non-reclaimable provider token overhead above stored visible text.

    When an anchored provider usage measurement exceeds the local stored-text
    estimate (e.g. tool schemas, chat-template framing, images, tokenizer
    drift), returns the positive delta ``measured - visible_stored``.
    ``model`` is the qualified identity the usage anchor was recorded under;
    ``count_model`` must be the tokenizer the caller counts stored text with.
    Returns ``0`` when no valid anchor applies or the provider counted no more
    than the local estimate.
    """
    visible = [message for message in messages if not message.ui_only]
    measured = measure_context_tokens(messages, model)
    stored = len_tokens(visible, count_model)
    return max(0, measured - stored)


def last_provider_input_tokens(messages: list[Message], model: str) -> int | None:
    """Historical request usage, not a prediction of the next prepared request.

    Unlike measure_context_tokens, this deliberately does not add retained tail
    messages: those may be pruned before generation. Require the qualified model
    identity so usage from another provider/model is never displayed as current.
    """
    for message in reversed(messages):
        metadata = message.metadata or {}
        if message.role != "assistant" or message.ui_only:
            continue
        if metadata.get("input_log_model") != model:
            continue
        usage = metadata.get("usage")
        if not usage:
            continue
        counts = [
            usage.get("input_tokens", 0),
            usage.get("cache_read_tokens", 0),
            usage.get("cache_creation_tokens", 0),
        ]
        if any(type(count) is not int or count < 0 for count in counts):
            continue
        total = sum(counts)
        if total > 0:
            return total
    return None


def format_context_status(
    log_tokens: int, context: int, last_input_tokens: int | None
) -> str:
    """Keep retained-log estimates distinct from historical provider input."""
    retained = f"log ~{log_tokens // 1000}k"
    if last_input_tokens is None:
        return f"{retained}; request usage unknown (window {context // 1000}k)"
    percent = 100 * last_input_tokens / context if context else 0
    return (
        f"last input {last_input_tokens // 1000}k/{context // 1000}k "
        f"({percent:.0f}%); {retained}"
    )
