"""Hand a model's own reasoning back to it between tool calls (Responses API).

With ``store: false`` the backend keeps nothing. Each response carries its reasoning
as an encrypted item, and a client that doesn't send it back makes the model work out
the same things again at every tool step.

The items are kept in process memory only and never logged or saved with the
conversation. After a restart, the model starts without them, as before.
"""

from __future__ import annotations

from collections import OrderedDict
from threading import Lock
from typing import TYPE_CHECKING, Any

from .openai_responses import _obj_get

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

MAX_CALLS = 2000

# (scope, call ID) -> reasoning items before the reply's text, and before the call.
# A scope is whoever can decrypt an item: account/provider/base URL and model.
Items = list[dict[str, Any]]
_by_call: OrderedDict[tuple[str, str], tuple[Items, Items]] = OrderedDict()
_lock = Lock()


def _serialize_summary(summary: Any) -> list[dict[str, Any]]:
    if not summary:
        return []
    out: list[dict[str, Any]] = []
    for part in summary:
        if isinstance(part, dict):
            out.append(part)
        elif hasattr(part, "model_dump"):
            out.append(part.model_dump())
        else:
            text = _obj_get(part, "text")
            part_type = _obj_get(part, "type", "summary_text")
            if isinstance(text, str):
                out.append({"type": part_type, "text": text})
    return out


class ReasoningCapture:
    """Files the reasoning items of one response under the tool calls they led to."""

    def __init__(self, scope: str) -> None:
        self.scope = scope
        self._before_text: Items = []
        self._pending: Items = []

    def _record_item(self, item: Any, *, done: bool) -> None:
        item_type = _obj_get(item, "type")
        if item_type == "message":
            self._before_text += self._pending
            self._pending = []
        elif item_type == "reasoning":
            # Only the finished item has the complete content.
            encrypted = _obj_get(item, "encrypted_content")
            if done and encrypted:
                self._pending.append(
                    {
                        "type": "reasoning",
                        "summary": _serialize_summary(_obj_get(item, "summary")),
                        "encrypted_content": encrypted,
                    }
                )
        elif item_type == "function_call":
            call_id = _obj_get(item, "call_id")
            if call_id and (self._before_text or self._pending):
                with _lock:
                    _by_call[(self.scope, str(call_id))] = (
                        self._before_text,
                        self._pending,
                    )
                    while len(_by_call) > MAX_CALLS:
                        _by_call.popitem(last=False)
                self._before_text, self._pending = [], []

    def feed(self, event: Any) -> None:
        kind = _obj_get(event, "type")
        if kind not in ("response.output_item.added", "response.output_item.done"):
            return
        item = _obj_get(event, "item")
        if item is not None:
            self._record_item(item, done=kind.endswith("done"))

    def output_item(self, item: Any) -> None:
        """Record one completed output item from a non-streaming response."""
        self._record_item(item, done=True)

    def events(self, events: Iterable[Any]) -> Iterator[Any]:
        """Observe a Responses API event stream while yielding every event."""
        for event in events:
            self.feed(event)
            yield event


def with_reasoning(input_items: Items, scope: str) -> Items:
    """Return ``input_items`` with remembered reasoning back in its original place."""
    result: Items = []
    for item in input_items:
        if item.get("type") == "function_call":
            with _lock:
                before_text, before_call = _by_call.get(
                    (scope, str(item.get("call_id"))), ([], [])
                )
            at = len(result)
            while before_text and at and result[at - 1].get("role") == "assistant":
                at -= 1
            result[at:at] = before_text
            result += before_call
        result.append(item)
    return result


def without_reasoning(input_items: Items, scope: str) -> Items:
    """Drop the reasoning from a request the backend refused, and forget it."""
    with _lock:
        for item in input_items:
            if item.get("type") == "function_call":
                _by_call.pop((scope, str(item.get("call_id"))), None)
    return [item for item in input_items if item.get("type") != "reasoning"]
