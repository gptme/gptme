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
from typing import Any

MAX_CALLS = 2000

# (scope, call ID) -> reasoning items before the reply's text, and before the call.
# A scope is whoever can decrypt an item: account and model.
Items = list[dict[str, Any]]
_by_call: OrderedDict[tuple[str, str], tuple[Items, Items]] = OrderedDict()
_lock = Lock()


class ReasoningCapture:
    """Files the reasoning items of one response under the tool calls they led to."""

    def __init__(self, scope: str) -> None:
        self.scope = scope
        self._before_text: Items = []
        self._pending: Items = []

    def feed(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        if kind not in ("response.output_item.added", "response.output_item.done"):
            return
        item = event.get("item") or {}
        if item.get("type") == "message":
            self._before_text += self._pending
            self._pending = []
        elif item.get("type") == "reasoning":
            # Only the finished item has the complete content.
            if kind.endswith("done") and item.get("encrypted_content"):
                self._pending.append(
                    {
                        "type": "reasoning",
                        "summary": item.get("summary") or [],
                        "encrypted_content": item["encrypted_content"],
                    }
                )
        elif item.get("type") == "function_call" and item.get("call_id"):
            # Already on "added": the caller may stop reading at the first call.
            if self._before_text or self._pending:
                with _lock:
                    _by_call[(self.scope, item["call_id"])] = (
                        self._before_text,
                        self._pending,
                    )
                    while len(_by_call) > MAX_CALLS:
                        _by_call.popitem(last=False)
                self._before_text, self._pending = [], []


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
