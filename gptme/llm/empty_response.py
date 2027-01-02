"""The error for a non-streaming reply without any output."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..message import MessageMetadata


class EmptyResponseError(ValueError):
    """The provider returned no content, reasoning or tool calls.

    ``finish_reason == "length"`` usually means a reasoning model spent the whole
    ``max_tokens`` budget on thinking before writing an answer.

    ``metadata`` lets a caller that answers the user decide whether the model
    ended its turn, as for an empty stream (``recovery.EmptyStreamError``).
    """

    def __init__(
        self,
        finish_reason: str | None,
        metadata: "MessageMetadata | None" = None,
        message: str | None = None,
    ) -> None:
        self.finish_reason = finish_reason
        self.metadata = metadata
        super().__init__(
            message or f"LLM returned empty response (finish_reason={finish_reason})"
        )
