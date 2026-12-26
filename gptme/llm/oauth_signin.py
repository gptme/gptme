"""What the browser sign-in flows of the subscription providers share."""

import threading
from collections.abc import Callable

# Without a cancel event a flow may sleep until its deadline. With one it looks
# at the event this often, so that the callback port is free soon after a cancel.
CANCEL_POLL_S = 0.5
# How long a connected client may take to send its request while a cancel must
# still get through. Browsers open spare connections and leave them silent.
CANCEL_READ_TIMEOUT_S = 2.0

# Receives the function that stores the credentials, instead of it being called.
DeferSave = Callable[[Callable[[], object]], object]


class SignInCancelled(Exception):
    """The user cancelled the sign-in; nothing was stored."""


def raise_if_cancelled(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise SignInCancelled("Sign-in was cancelled.")
