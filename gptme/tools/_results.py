"""What a tool's ``execute`` gave back, as messages the model can use."""

from collections.abc import Sequence

from ..message import Message


def tool_result_message(result: object) -> Message:
    """What a tool returned or yielded, as a message. Plain text is enough."""
    if isinstance(result, Message):
        return result
    if isinstance(result, str):
        # An empty answer says as little as none, e.g. "\n".join(matches) without any.
        return Message("system", result if result.strip() else "(empty text)")
    raise TypeError(
        f"a tool must return or yield text or a Message, not {type(result).__name__}"
    )


def no_result_message(tool: str, call_id: str | None) -> Message:
    """The answer to a call whose tool ran without giving anything back.

    Without it the model takes the call for skipped, and may run the tool again.
    """
    return Message(
        "system",
        f"Tool '{tool}' ran and returned nothing.",
        call_id=call_id,
        metadata={"tool": tool},
    )


def describe_error(error: Exception) -> str:
    """The error's own words, with its type where they mean nothing without it."""
    # str(KeyError("lemon")) is just "'lemon'".
    if isinstance(error, KeyError) or not str(error):
        return f"{type(error).__name__}: {error}".removesuffix(": ")
    return str(error)


def unanswered_call_ids(messages: Sequence[Message]) -> list[str]:
    """Native tool calls of the latest assistant turn that have no result yet."""
    from .base import ToolUse

    last = next(
        (i for i in range(len(messages) - 1, -1, -1) if messages[i].role != "system"),
        None,
    )
    if last is None or messages[last].role != "assistant":
        return []
    done = {m.call_id for m in messages[last + 1 :] if m.call_id}
    return [
        tooluse.call_id
        for tooluse in ToolUse.iter_from_content(
            messages[last].content,
            (messages[last].metadata or {}).get("tool_format"),
        )
        if tooluse.call_id and tooluse.call_id not in done
    ]
