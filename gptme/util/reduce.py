"""
Tools to reduce a log to a smaller size.

Typically used when the log exceeds a token limit and needs to be shortened.
"""

import hashlib
import logging
import re
from collections.abc import Generator
from typing import Literal

from ..codeblock import Codeblock
from ..message import Message, len_tokens
from . import console
from .tokens import tokenizer_loaded

logger = logging.getLogger(__name__)


class ContextLimitError(ValueError):
    """No usable conversational input fits within the model context budget."""


_NO_USABLE_INPUT_MESSAGE = (
    "Context limiting removed all conversational input and no user "
    "request fits alongside the system instructions. Shorten the "
    "request or system prompt, or select a larger-context model."
)


def message_contains_tool_use(msg: Message) -> bool:
    """Return True when an assistant message contains a runnable tool call.

    Tool-call messages must stay parseable so later tool results do not become
    orphaned after compaction. We probe both formats explicitly because
    conversations may contain markdown, XML, or structured ``tool`` syntax.
    """
    if msg.role != "assistant":
        return False

    from ..tools import get_tools

    # What counts as a call depends on the loaded tools.
    tools = [(tool.name, tool.block_types) for tool in get_tools()]
    digest = hashlib.sha256(repr(tools).encode("utf-8", "surrogatepass"))
    digest.update(msg.content.encode("utf-8", "surrogatepass"))
    key = digest.digest()
    answer = _tool_use_answers.get(key)
    if answer is None:
        answer = _contains_tool_use(msg.content)
        if len(_tool_use_answers) >= 4096:
            _tool_use_answers.clear()
        _tool_use_answers[key] = answer
    return answer


# A compaction asks about each message many times. Keyed by digest: this lives as
# long as the process, and a server must not keep the text of old conversations.
_tool_use_answers: dict[bytes, bool] = {}


def _contains_tool_use(content: str) -> bool:
    from ..tools.base import ToolUse

    tool_formats: tuple[Literal["tool", "xml"], ...] = ("tool", "xml")
    return any(
        True
        for tool_format in tool_formats
        for _ in ToolUse.iter_from_content(content, tool_format_override=tool_format)
    )


def reduce_log(
    log: list[Message],
    limit=None,
    prev_len=None,
    _initial_tokens: int | None = None,
    _truncations: int = 0,
) -> Generator[Message, None, None]:
    """Reduces log until it is below `limit` tokens by continually summarizing the longest messages until below the limit."""
    from ..llm.models import get_default_model, get_model

    # get the token limit
    model = get_default_model() or get_model("gpt-4")
    if limit is None:
        # Use more conservative multiplier for Anthropic models due to tokenizer inaccuracy
        # tiktoken's cl100k_base fallback can undercount tokens for Claude models,
        # so we trigger reduction earlier to avoid hitting the API limit
        multiplier = 0.75 if model.provider == "anthropic" else 0.9
        limit = multiplier * model.context

    # if we are below the limit, return the log as-is
    tokens = len_tokens(log, model=model.model)
    if tokens <= limit:
        yield from log
        return

    logger.info(f"Log exceeded limit of {limit}, was {tokens}, reducing")

    if prev_len is None:
        # First call — notify the user that reduction is starting
        _initial_tokens = tokens
        console.log(
            f"[context] Log too long ({tokens // 1000}k tokens,"
            f" limit ~{int(limit) // 1000}k), reducing..."
        )

    # Each pass truncates at most one message. Token counts, the tool-use
    # classification and the "cannot be truncated" verdicts are all properties
    # of one message's content, so they are computed once and only refreshed for
    # the message a pass changed, instead of rescanning the whole log per pass.
    log = list(log)
    counts: list[int] = []
    exhausted: set[int] = set()

    def recount() -> bool:
        """Recount every message on one basis; True if any count changed.

        A tokenizer that finishes downloading mid-call switches ``len_tokens``
        from estimates to real counts. Cached counts and "cannot be reduced"
        verdicts from before the switch are then stale, so they are dropped.
        """
        nonlocal counts, tokens
        fresh = [len_tokens(m.content, model.model) for m in log]
        changed = fresh != counts
        counts, tokens = fresh, sum(fresh)
        if changed:
            exhausted.clear()
        return changed

    recount()
    # Filter out pinned messages and assistant tool-call messages. Tool-call
    # messages must remain parseable so paired tool results keep their anchor.
    protected = [m.pinned or message_contains_tool_use(m) for m in log]

    while True:
        eligible = [i for i, is_protected in enumerate(protected) if not is_protected]
        if not eligible:
            logger.warning(
                "Cannot reduce log: all messages are pinned or protected tool calls"
            )
            if _initial_tokens is not None:
                blocks_str = (
                    f", truncated {_truncations} block(s)" if _truncations else ""
                )
                console.log(
                    "[context] Could not reduce log further: all remaining messages "
                    f"are pinned or protected tool calls ({tokens // 1000}k tokens "
                    f"still exceeds limit ~{int(limit) // 1000}k{blocks_str})"
                )
            yield from log
            return

        # Try shorter candidates when the longest message cannot be reduced. Keep
        # reasoning intact, matching compaction's protected inline reasoning tags.
        for i in sorted(eligible, key=counts.__getitem__, reverse=True):
            if i in exhausted:
                continue
            candidate = log[i]
            if candidate.role == "assistant" and any(
                marker in candidate.content
                for marker in ("<!-- think-sig:", "<think>", "<thinking>")
            ):
                exhausted.add(i)
                continue
            truncated = truncate_msg(candidate)
            if truncated is not None:
                new_count = len_tokens(truncated.content, model.model)
                if new_count < counts[i]:
                    tokens += new_count - counts[i]
                    counts[i] = new_count
                    log[i] = truncated
                    protected[i] = message_contains_tool_use(truncated)
                    exhausted.discard(i)
                    _truncations += 1
                    break
            exhausted.add(i)

        if tokens <= limit:
            # Confirm on one counting basis before declaring success; the
            # recursive version recounted on every pass.
            recount()
        elif prev_len == tokens and recount():
            # Stalled, but the counts changed under us: earlier verdicts were
            # made on a stale basis. Retry unless the log now fits.
            prev_len = None
            if tokens > limit:
                continue
        if tokens <= limit:
            if _initial_tokens is not None:
                saved = _initial_tokens - tokens
                blocks_str = (
                    f", truncated {_truncations} block(s)" if _truncations else ""
                )
                console.log(
                    f"[context] Reduced log by ~{saved // 1000}k tokens"
                    f" ({_initial_tokens // 1000}k → {tokens // 1000}k){blocks_str}"
                )
            yield from log
            return

        # keep going until we are below the limit
        # but if prev_len == tokens, we are not making progress, so just return the log as-is
        if prev_len == tokens:
            logger.warning("Not making progress, returning log as-is")
            if _initial_tokens is not None:
                blocks_str = (
                    f", truncated {_truncations} block(s)" if _truncations else ""
                )
                console.log(
                    f"[context] Could not reduce log further ({tokens // 1000}k tokens"
                    f" still exceeds limit ~{int(limit) // 1000}k{blocks_str})"
                )
            yield from log
            return
        prev_len = tokens


def truncate_msg(msg: Message, lines_pre=10, lines_post=10) -> Message | None:
    """Truncates message codeblocks and <details> blocks to the first and last `lines_pre` and `lines_post` lines, keeping the rest as `[...]`."""
    if message_contains_tool_use(msg):
        logger.debug("truncate_msg: preserving tool-call message")
        return None

    content_staged = msg.content

    # Truncate long codeblocks
    for codeblock in msg.get_codeblocks():
        # Reformatted codeblock must be present in content for .replace() to work.
        # Round-trip parsing may produce a slightly different rendering than the
        # original (e.g. mixed fence styles, nested fences). Skip rather than crash
        # the whole reduction pass — other codeblocks may still be truncatable.
        full_block = codeblock.to_markdown()
        if full_block not in content_staged:
            logger.warning(
                "truncate_msg: reformatted codeblock not found in content; "
                "skipping. lang=%s lines=%d",
                codeblock.lang,
                codeblock.content.count("\n") + 1,
            )
            continue

        # truncate the middle part of the codeblock, keeping the first and last n lines
        lines = codeblock.content.split("\n")
        if len(lines) > lines_pre + lines_post + 1:
            tail = lines[-lines_post:] if lines_post else []
            content = "\n".join([*lines[:lines_pre], "[...]", *tail])
        else:
            logger.warning("Not enough lines in codeblock to truncate")
            continue

        # replace the codeblock with the truncated version
        content_staged_prev = content_staged
        content_staged = content_staged.replace(
            full_block,
            Codeblock(codeblock.lang, content, fence=codeblock.fence).to_markdown(),
        )
        assert content_staged != content_staged_prev
        assert full_block not in content_staged

    # Truncate long <details> blocks (common in GitHub issue comments)
    content_staged = _truncate_details_blocks(
        content_staged, lines_pre=lines_pre, lines_post=lines_post
    )

    if content_staged != msg.content:
        return msg.replace(content=content_staged)
    return None


_DETAILS_OPEN_RE = re.compile(r"<details[^>]*>", re.IGNORECASE)
_DETAILS_CLOSE_RE = re.compile(r"</details>", re.IGNORECASE)
_SUMMARY_RE = re.compile(r"<summary>.*?</summary>", re.DOTALL | re.IGNORECASE)


def _find_details_blocks(content: str) -> list[tuple[int, int]]:
    """Find top-level <details> block spans using nesting-aware matching."""
    blocks: list[tuple[int, int]] = []
    depth = 0
    start = 0

    # Merge open/close tags into a sorted event list
    events: list[tuple[int, str, int]] = [
        (m.start(), "open", m.end()) for m in _DETAILS_OPEN_RE.finditer(content)
    ]
    events.extend(
        (m.start(), "close", m.end()) for m in _DETAILS_CLOSE_RE.finditer(content)
    )
    events.sort(key=lambda e: e[0])

    for pos, kind, end_pos in events:
        if kind == "open":
            if depth == 0:
                start = pos
            depth += 1
        elif kind == "close":
            depth -= 1
            if depth == 0:
                blocks.append((start, end_pos))
            elif depth < 0:
                depth = 0  # malformed HTML, reset

    return blocks


def _truncate_details_blocks(
    content: str, lines_pre: int = 10, lines_post: int = 10
) -> str:
    """Truncate long <details> blocks, preserving <summary> and first/last lines.

    Handles nested <details> by only truncating top-level blocks.
    """
    blocks = _find_details_blocks(content)
    if not blocks:
        return content

    # Process blocks in reverse order so positions remain valid
    for block_start, block_end in reversed(blocks):
        block_text = content[block_start:block_end]

        # Extract header: opening tag + optional summary
        open_match = _DETAILS_OPEN_RE.match(block_text)
        if not open_match:
            continue
        header_end = open_match.end()

        # Check for summary immediately after the opening tag
        remaining = block_text[header_end:]
        summary_match = _SUMMARY_RE.match(remaining.lstrip())
        if summary_match:
            # Include whitespace between <details> and <summary>
            ws_len = len(remaining) - len(remaining.lstrip())
            header_end += ws_len + summary_match.end()

        header = block_text[:header_end]

        # Find closing tag position within block
        close_match = _DETAILS_CLOSE_RE.search(
            block_text, len(block_text) - len("</details>") - 5
        )
        if not close_match:
            continue
        footer = block_text[close_match.start() :]

        # Extract body between header and footer
        body = block_text[header_end : close_match.start()]
        lines = body.split("\n")

        # Strip leading/trailing blank lines for accurate counting
        while lines and not lines[0].strip():
            lines.pop(0)
        while lines and not lines[-1].strip():
            lines.pop()

        if len(lines) > lines_pre + lines_post + 1:
            tail = lines[-lines_post:] if lines_post else []
            truncated_body = "\n".join([*lines[:lines_pre], "[...]", *tail])
            replacement = f"{header}\n{truncated_body}\n{footer}"
            content = content[:block_start] + replacement + content[block_end:]

    return content


def _drop_orphaned_tool_pairs(
    original: list[Message],
    pruned: list[Message],
) -> list[Message]:
    """Drop messages that form broken tool call / tool result pairs.

    Two directions are handled, iterating until stable:

    Case 1 — orphaned tool result: a system message with call_id whose
    nearest non-system predecessor in *original* was dropped.  Keeping
    it without the function call causes Responses-API 400.

    Case 2 — orphaned function call: an assistant message immediately
    followed (in *original*) by one or more system messages with call_id,
    where at least one of those results is missing from *pruned*.  Keeping
    the function call without all its outputs also triggers 400.

    Used both by ``limit_log`` (context-limit truncation) and
    ``prune_ephemeral_messages`` (TTL-based pruning) in logmanager.
    """
    if not any(m.call_id for m in original):
        return pruned

    orig_idx = {id(m): i for i, m in enumerate(original)}
    kept_ids = {id(m) for m in pruned}

    changed = True
    while changed:
        changed = False
        to_remove: set[int] = set()

        for msg in pruned:
            mid = id(msg)
            if mid not in kept_ids or mid in to_remove:
                continue
            idx = orig_idx.get(mid)
            if idx is None:
                continue

            if msg.role == "system" and msg.call_id:
                # Case 1: walk backward to find nearest non-system anchor.
                # Pinned tool results are never dropped, even if the anchor
                # was excluded — keep_head may protect results whose assistant
                # anchor lies outside the protected window.
                if msg.pinned:
                    continue
                for j in range(idx - 1, -1, -1):
                    if original[j].role != "system":
                        if id(original[j]) not in kept_ids:
                            to_remove.add(mid)
                            changed = True
                        break

            elif msg.role == "assistant":
                # Case 2: walk forward to find immediately following tool
                # results; if any are missing, drop the function call too.
                for j in range(idx + 1, len(original)):
                    nxt = original[j]
                    if nxt.role == "system" and nxt.call_id:
                        if id(nxt) not in kept_ids:
                            to_remove.add(mid)
                            changed = True
                            break
                    elif nxt.role != "system":
                        break

        kept_ids -= to_remove

    return [m for m in pruned if id(m) in kept_ids]


# Tail tokens ``limit_log`` keeps even when pinned messages exceed the input limit.
_MIN_TAIL_TOKENS = 1000


def _utf8_bound(msgs: list[Message]) -> int:
    """Upper bound on ``len_tokens(msgs)`` that needs no tokenizer.

    ``len_tokens`` counts message content with a tiktoken byte-level BPE
    encoding (every token covers at least one byte) or, without a tokenizer,
    approximates ``len(content) // 4``; both are at most the UTF-8 byte length.
    ``surrogatepass`` matches ``len_tokens``, which also accepts lone surrogates.
    """
    return sum(len(m.content.encode("utf-8", errors="surrogatepass")) for m in msgs)


def limit_log(log: list[Message]) -> list[Message]:
    """
    Picks messages until the total number of tokens exceeds limit,
    then removes the last message to get below the limit.
    Will always pick the first few system messages and any pinned messages.
    """
    from ..llm.models import get_default_model
    from .context_budget import get_request_input_limit

    model = get_default_model()
    assert model, "No model loaded"
    context = model.context
    input_limit = get_request_input_limit(model)

    # Always pick the first system messages
    initial_system_msgs = []
    for msg in log:
        if msg.role != "system":
            break
        initial_system_msgs.append(msg)

    # Also always include pinned messages beyond the initial system block
    # (e.g. keep_head-protected task context marked pinned by auto_compact_log).
    # For pinned assistant messages, extend protection to their immediately following
    # call_id tool results so _drop_orphaned_tool_pairs doesn't remove the pinned
    # assistant when its result was excluded from the tail budget.
    log_tail = log[len(initial_system_msgs) :]
    extra_pinned_ids: set[int] = set()
    for i, m in enumerate(log_tail):
        if m.pinned:
            extra_pinned_ids.add(id(m))
            if m.role == "assistant":
                for j in range(i + 1, len(log_tail)):
                    nxt = log_tail[j]
                    if nxt.role == "system":
                        # Include ALL consecutive system messages (both call_id
                        # and markdown/no-call_id tool results) so orphan-drop
                        # passes never strip the result of a pinned tool call.
                        extra_pinned_ids.add(id(nxt))
                    else:
                        break
    extra_pinned = [m for m in log_tail if id(m) in extra_pinned_ids]

    # Reserve budget for always-included messages and the model's output.
    def _tail_budget(always_tokens: int) -> int:
        # When the always-included messages use up the input limit (a large
        # system prompt on a small window), the tail still gets a small share
        # so the model sees the latest step. The share is at most the limit's
        # headroom and at most half of what is left, so output keeps room too.
        room = max(0, context - always_tokens)
        return max(input_limit - always_tokens, min(_MIN_TAIL_TOKENS, room // 2))

    # Loading the tokenizer costs ~150 ms, which would otherwise sit on the
    # critical path of the first request. The byte bound (see _utf8_bound) is
    # used only to *prove* that a candidate fits; when it cannot, we count
    # exactly against the exact budget, so the selection is identical to
    # counting every time. The count is a running sum: recounting the whole
    # tail for each message is quadratic in long conversations.
    always_msgs = initial_system_msgs + extra_pinned
    # Lower bound on the tail budget: real always-tokens <= always-bytes.
    tail_budget_lb = _tail_budget(_utf8_bound(always_msgs))
    tail_budget: int | None = None

    # Pick the non-pinned messages in latest-first order within the remaining budget.
    msgs: list[Message] = []
    msgs_bytes = 0
    msgs_tokens = 0  # kept once msgs_bytes no longer proves a fit
    exact = False  # whether msgs_tokens is free of estimates
    for msg in reversed(log_tail):
        if id(msg) in extra_pinned_ids:
            continue  # already included
        msgs.append(msg)
        msgs_bytes += _utf8_bound([msg])
        if msgs_bytes <= tail_budget_lb:
            continue  # tokens <= bytes <= lower bound of the budget
        if tail_budget is None:
            exact = tokenizer_loaded(model.model)
            tail_budget = _tail_budget(len_tokens(always_msgs, model.model))
            msgs_tokens = len_tokens(msgs, model.model)
        else:
            msgs_tokens += len_tokens(msg, model.model)
        if not exact and tokenizer_loaded(model.model):
            # The tokenizer arrived after counting began, maybe loaded by another
            # thread, so earlier counts may be estimates. Those can be far too
            # low; count again.
            exact = True
            tail_budget = _tail_budget(len_tokens(always_msgs, model.model))
            msgs_tokens = len_tokens(msgs, model.model)
        if msgs_tokens > tail_budget:
            # Remove the message that put us over the limit. It is only ever
            # more than one after such a recount.
            while msgs and msgs_tokens > tail_budget:
                msgs_tokens -= len_tokens(msgs.pop(), model.model)
            break

    # Reconstruct in original log order, preserving initial + pinned + tail selection.
    kept_ids = (
        {id(m) for m in initial_system_msgs} | extra_pinned_ids | {id(m) for m in msgs}
    )
    result = [m for m in log if id(m) in kept_ids]

    # Pass 1 — drop non-call_id system messages whose anchor was removed.
    # These are gptme-native tool results (markdown format, no call_id).
    # System messages that follow a dropped non-system message are orphaned
    # tool results; keeping them without their anchor produces an incoherent log.
    result_id_set = {id(m) for m in result}
    log_by_id = {id(m): i for i, m in enumerate(log)}
    initial_id_set = {id(m) for m in initial_system_msgs}

    def _is_orphaned(msg: Message) -> bool:
        if (
            msg.role != "system"
            or id(msg) in initial_id_set
            or id(msg) in extra_pinned_ids
        ):
            return False
        idx = log_by_id.get(id(msg))
        if idx is None or idx == 0:
            return False
        for j in range(idx - 1, -1, -1):
            if log[j].role != "system":
                return id(log[j]) not in result_id_set
        return False

    result = [m for m in result if not _is_orphaned(m)]

    # Pass 2 — enforce Responses-API call_id atomicity.
    # _is_orphaned above catches orphaned tool *results* (Case 1), but misses
    # the inverse: an assistant message that kept some call_id results but
    # lost others.  The API rejects any function_call without all its
    # matching function_call_outputs.  _drop_orphaned_tool_pairs handles
    # both directions (and is idempotent with pass 1 for call_id messages).
    result = _drop_orphaned_tool_pairs(log, result)

    # An oversized trailing tool result can stop tail selection before any
    # conversational message fits. Orphan cleanup then leaves only system
    # instructions, which become an empty input on the Responses API. Recover
    # a real user request, never a synthetic prompt or an incomplete tool call.
    if not any(m.role != "system" for m in result):
        has_user_request = False
        for msg in reversed(log_tail):
            if msg.role != "user":
                continue
            has_user_request = True
            if "compaction_checkpoint_view" in (msg.metadata or {}):
                continue
            # The request itself may use the output reserve: a short reply
            # beats no request at all.
            if len_tokens([*result, msg], model.model) <= model.context:
                kept_ids = {id(m) for m in result} | {id(msg)}
                logger.warning(
                    "Context limiting dropped the conversation tail; preserving "
                    "the latest user request without the oversized tool output"
                )
                return [m for m in log if id(m) in kept_ids]
            # Never substitute an older request for a newer one that cannot fit.
            raise ContextLimitError(_NO_USABLE_INPUT_MESSAGE)

        # A user request was present but none is usable (for example, the log
        # keeps only an internal compaction view next to an oversized tool
        # result). Returning system instructions alone would again produce
        # empty Responses input, so fail here instead of returning them.
        if has_user_request:
            raise ContextLimitError(_NO_USABLE_INPUT_MESSAGE)

    return result
