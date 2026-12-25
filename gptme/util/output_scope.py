"""Decide which threads' output belongs to a captured Python cell or tool call.

``sys.stdout`` is shared by the whole process, and gptme-server runs many
conversations in it. A capture takes the output of the thread that opened it and
of the threads started from there, but not another conversation's.
"""

import functools
import threading
from collections.abc import Callable, Generator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any

_ATTR = "_gptme_output_scope"  # on a Thread: the capture it belongs to
_hook_lock = threading.Lock()
_hooked = False


def _conversation() -> str | None:
    from ..hooks import current_conversation_id  # deferred: avoid import cycle

    return current_conversation_id.get()


class OutputScope:
    """The threads whose output belongs to one capture."""

    def __init__(self) -> None:
        self.owner = threading.get_ident()
        self.conversation = _conversation()
        self.ended = False

    def in_other_conversation(self) -> bool:
        """Whether this thread works for another conversation, e.g. a subagent's."""
        conversation = _conversation()
        return conversation is not None and conversation != self.conversation

    def includes_current_thread(self) -> bool:
        if self.ended or self.in_other_conversation():
            return False
        if threading.get_ident() == self.owner:
            return True
        scope = getattr(threading.current_thread(), _ATTR, None)
        if scope is None:
            return False
        # A thread left running by an earlier cell prints into the current one.
        return scope is self or (
            scope.ended and scope.conversation == self.conversation
        )


@contextmanager
def _current_thread_in(scope: OutputScope | None) -> Generator[None, None, None]:
    thread = threading.current_thread()
    outer = getattr(thread, _ATTR, None)
    setattr(thread, _ATTR, scope)
    try:
        yield
    finally:
        setattr(thread, _ATTR, outer)


@contextmanager
def output_scope() -> Generator[OutputScope, None, None]:
    """Open a scope for this thread and everything it starts meanwhile."""
    _hook_threads()
    scope = OutputScope()
    with _current_thread_in(scope):
        yield scope


def detach_output(thread: threading.Thread) -> None:
    """Keep a thread that serves all conversations out of its starter's output.

    Call it before ``thread.start()``.
    """
    setattr(thread, _ATTR, None)


def _inherited() -> OutputScope | None:
    scope = getattr(threading.current_thread(), _ATTR, None)
    return None if scope is None or scope.in_other_conversation() else scope


def _run_in(
    scope: OutputScope | None, fn: Callable[..., Any], /, *args: Any, **kwargs: Any
) -> Any:
    with _current_thread_in(scope):
        return fn(*args, **kwargs)


def _hook_threads() -> None:
    """Let threads and pool work inherit the scope they are started from.

    A pool's threads outlive the call that created them and may be shared, so
    work in a pool belongs to whoever submitted it, not to the thread.
    """
    global _hooked
    with _hook_lock:
        if _hooked:
            return
        _hooked = True
        original_start = threading.Thread.start
        original_submit: Any = ThreadPoolExecutor.submit

        @functools.wraps(original_start)
        def start(self: threading.Thread) -> None:
            if not hasattr(self, _ATTR):
                setattr(self, _ATTR, _inherited())
            original_start(self)

        @functools.wraps(original_submit)
        def submit(
            self: ThreadPoolExecutor, fn: Callable[..., Any], /, *args: Any, **kw: Any
        ) -> Future[Any]:
            return original_submit(self, _run_in, _inherited(), fn, *args, **kw)

        threading.Thread.start = start  # type: ignore[method-assign]
        ThreadPoolExecutor.submit = submit  # type: ignore[method-assign,assignment]
