"""What a tool's ``execute`` gave back, as messages the model can use."""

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
