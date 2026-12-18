"""LLM transport and streaming error types.

Kept in a separate module so importing ``gptme.llm`` or ``gptme.llm.models``
does not eagerly import ``httpx`` (~24 ms) until an error class is actually
needed. ``EmptyStreamError`` is re-exported lazily from ``gptme.llm``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import httpx

if TYPE_CHECKING:
    from ..message import MessageMetadata


class EmptyStreamError(httpx.RemoteProtocolError):
    """A provider stream ended normally without producing any assistant output.

    Subclasses ``RemoteProtocolError`` so it takes the same provider-error
    recovery path as an explicit stream failure (see ``ResponsesStreamError``)
    instead of being persisted as an empty assistant turn that the no-tool
    nudge then treats as a completed reply.
    """

    def __init__(
        self,
        model: str,
        metadata: MessageMetadata | None,
        *,
        received_output: bool = False,
    ):
        self.model = model
        self.metadata = metadata
        # e.g. Gemini's MALFORMED_RESPONSE: deterministic for the same request,
        # so not worth replaying (see recovery.is_transient_provider_error)
        self.native_finish_reason = (metadata or {}).get("native_finish_reason")
        # Responses API `response.incomplete`: the provider cut the reply off.
        self.incomplete = bool((metadata or {}).get("incomplete"))
        usage = (metadata or {}).get("usage")
        # The provider billed visible (non-reasoning) output that never reached
        # the stream: the zero-chunk glitch, not the model choosing silence.
        # `received_output` guards the converse: a reply that streamed text which
        # strips to nothing (e.g. a billed trailing newline) did arrive, so
        # replaying it only repeats the same blank answer.
        output_tokens = (usage or {}).get("output_tokens")
        reasoning_tokens = (usage or {}).get("reasoning_tokens") or 0
        self.lost_output = (
            not received_output
            and isinstance(output_tokens, int)
            and output_tokens - reasoning_tokens > 0
        )
        detail = f" (usage: {usage})" if usage else ""
        if self.native_finish_reason:
            detail += (
                f"; provider finish reason {self.native_finish_reason}: the model's"
                " response could not be parsed, likely a malformed tool call"
            )
        super().__init__(
            f"Provider stream for {model} ended without any output{detail}"
        )

    @property
    def normal_finish(self) -> bool:
        """Whether the provider finished normally (the model chose to say nothing)."""
        return (
            not self.native_finish_reason
            and not self.incomplete
            and not self.lost_output
        )
