"""Remember which API keys a generation actually sent.

The 401 message is built after the request failed, and by then the cached
clients may hold a different key (``/account`` replaced it, or a device token
was renewed while the request was in flight). A server that repeats the key it
refused repeats the one that was *sent*, so that is the one to take out of the
message.

The keys live in a context variable for the length of one ``recover_generation``
and, on failure, in a private attribute of the exception object. They are never
logged, never part of the exception text and never stored with a conversation.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, TypeVar

SENT_KEYS_ATTR = "_gptme_sent_keys"

T = TypeVar("T")

_sent: ContextVar[list[str] | None] = ContextVar("gptme_sent_keys", default=None)


def record_sent_key(client: T) -> T:
    """Note *client*'s key as in use by the generation running here; return *client*."""
    keys = _sent.get()
    if keys is not None:
        key = getattr(client, "api_key", None)
        if isinstance(key, str) and key and key not in keys:
            keys.append(key)
    return client


def sent_keys(error: BaseException) -> tuple[str, ...]:
    """Keys attached to *error*, or sent in its still-active generation scope."""
    keys: Any = getattr(error, SENT_KEYS_ATTR, None)
    if keys is None:
        keys = _sent.get() or ()
    return tuple(keys)


def attach_sent_keys(error: BaseException) -> None:
    """Keep the keys sent so far on *error*, for readers outside this context.

    A retry notice can be shown by another thread, which does not see ``_sent``.
    """
    if keys := _sent.get():
        try:
            setattr(error, SENT_KEYS_ATTR, tuple(keys))
        except (AttributeError, TypeError):
            pass  # an error that takes no attributes keeps the current-client path


@contextmanager
def capture_sent_keys() -> Iterator[None]:
    """Attach the keys that were sent inside to any error that leaves the block.

    A nested scope (an auxiliary reply made under ``independent_recovery_scope``)
    keeps its own list: its errors may be caught by the enclosing generation and
    never reach the outer scope, so it must tag them itself. Its keys are also
    handed to the outer scope, so an error that does propagate carries them too.
    """
    outer = _sent.get()
    keys: list[str] = []
    token = _sent.set(keys)
    try:
        yield
    except BaseException as error:
        attach_sent_keys(error)
        raise
    finally:
        _sent.reset(token)
        if outer is not None:
            outer.extend(k for k in keys if k not in outer)
