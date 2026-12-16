"""Surface interactive replies that were cut off before a tool call finished.

A reply cut off at the output token limit can end inside a code block or tool
call that never closes. Nothing parses, so nothing runs, and an interactive
session silently returns to the ``User:`` prompt (gptme/gptme#6382).
Non-interactive runs already get a corrective auto-reply from the ``complete``
tool; this core hook covers interactive sessions, where that tool is not
loaded:

- always: log a visible warning, naming the provider's cut-off when known;
- with ``-y``: queue one corrective continuation, so an unattended session
  resends the call in smaller parts instead of waiting for a human. A second
  consecutive cut-off is only warned about, which bounds the loop.
"""

import logging
from collections.abc import Generator
from typing import TYPE_CHECKING, Any

from ..message import Message
from . import HookType, StopPropagation, register_hook

if TYPE_CHECKING:
    from ..logmanager import LogManager

logger = logging.getLogger(__name__)

# Prefix of the continuation this hook queues; used to bound it to one per chain.
_NUDGE_PREFIX = "<system>Your previous reply was cut off"


def register() -> None:
    register_hook("cut_off_reply", HookType.LOOP_CONTINUE, cut_off_reply_hook)


def cut_off_reply_hint(msg: Message) -> str:
    """Return a correction hint when an assistant reply was cut off, else "".

    Covers replies that end inside an unfinished tool call and replies the
    provider reported as cut off (``incomplete`` metadata) that ran no tools.
    """
    from ..context.compress import remove_reasoning
    from ..tools.base import ToolUse
    from ..tools.complete import _cut_off_call_hint

    if msg.role != "assistant" or list(ToolUse.iter_from_content(msg.content)):
        return ""
    # Fences inside private reasoning are not tool calls; a reply cut off
    # mid-reasoning is still caught by the provider's `incomplete` flag.
    hint = _cut_off_call_hint(remove_reasoning(msg.content, drop_unclosed=True))
    if hint:
        return hint
    if (msg.metadata or {}).get("incomplete"):
        return (
            " Your reply was cut off at the output token limit before it "
            "finished. Continue from where it stopped, in smaller parts, and do "
            "not assume anything in it ran."
        )
    return ""


def is_cut_off_nudge(msg: Message) -> bool:
    return (
        msg.role == "user"
        and (msg.metadata or {}).get("harness_nudge") is True
        and msg.content.startswith(_NUDGE_PREFIX)
    )


def cut_off_reply_hook(
    manager: "LogManager",
    interactive: bool = False,
    prompt_queue: Any = None,
    no_confirm: bool = False,
    **kwargs: Any,
) -> Generator[Message | StopPropagation, None, None]:
    # Non-interactive runs: the `complete` tool's auto-reply carries the hint.
    if not interactive or prompt_queue:
        return
    # TURN_POST hooks may append system messages after the reply.
    turn = [m for m in manager.log.messages if m.role != "system"]
    if not turn or not (hint := cut_off_reply_hint(turn[-1])):
        return
    last = turn[-1]

    metadata = last.metadata or {}
    if not metadata.get("incomplete"):
        cause = "probably the output token limit"
    elif str(metadata.get("model", "")).startswith(("openrouter/", "gptme/")):
        # gptme sets a default max_tokens for these providers (16k on OpenRouter).
        cause = "output token limit; set GPTME_MAX_TOKENS to raise it"
    else:
        cause = "the provider reported the output token limit"
    already_nudged = len(turn) >= 2 and is_cut_off_nudge(turn[-2])
    if not no_confirm or already_nudged:
        logger.warning(
            "The reply was cut off (%s) and nothing in its unfinished part ran. "
            "Ask the model to continue in smaller parts.",
            cause,
        )
        return

    logger.warning(
        "The reply was cut off (%s) and nothing in its unfinished part ran; "
        "asking the model to resend it in smaller parts.",
        cause,
    )
    yield Message(
        "user",
        f"{_NUDGE_PREFIX}.{hint}</system>",
        quiet=True,
        metadata={"harness_nudge": True},
    )
