"""ACP-backed session runtime for gptme server.

This module provides a small lifecycle wrapper around :class:`gptme.acp.client.GptmeAcpClient`
for running one ACP subprocess per server-side conversation/session.

The ACP stdio transport (subprocess pipes, reader tasks and the
``spawn_agent_process`` async context) is bound to the event loop that created
it. Server steps each run in their own short-lived ``asyncio.run`` loop, so the
runtime owns a dedicated, long-lived event loop thread and executes all ACP
client work there. Callers on any loop simply ``await`` the runtime's methods;
the work is marshalled onto the runtime loop and the result is awaited back.

It is intentionally decoupled from the current V2 SSE/tool-confirmation loop so it can be
introduced incrementally.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import os
import subprocess
import threading
import time
from typing import TYPE_CHECKING, Any, TypeVar

if TYPE_CHECKING:
    import concurrent.futures
    from collections.abc import Awaitable, Callable, Coroutine, Iterable
    from pathlib import Path

from gptme.acp.client import GptmeAcpClient

logger = logging.getLogger(__name__)

_T = TypeVar("_T")


# How long the runtime loop waits for cancelled tasks and async generators to
# unwind before the loop is closed anyway. A task that swallows
# ``CancelledError`` must not keep the loop thread alive forever.
_SHUTDOWN_GRACE_S = 5.0


def _run_until_complete_bounded(
    loop: asyncio.AbstractEventLoop,
    awaitable: Awaitable[Any],
    timeout: float,
    what: str,
) -> None:
    """Run ``awaitable`` on ``loop`` for at most ``timeout`` seconds.

    ``run_until_complete`` has no timeout of its own, and ``asyncio.wait_for``
    still awaits the cancelled future, so neither bounds a coroutine that
    swallows ``CancelledError``. ``asyncio.wait`` returns on the timeout and
    leaves the task behind.
    """
    task = asyncio.ensure_future(awaitable, loop=loop)
    loop.run_until_complete(asyncio.wait({task}, timeout=timeout))
    if not task.done():
        logger.warning(
            "ACP runtime loop shutdown timed out after %.1fs waiting for %s",
            timeout,
            what,
        )
        task.cancel()
    elif not task.cancelled() and task.exception() is not None:
        # asyncio.wait never raises, so report the failure the caller would
        # otherwise never see.
        logger.warning(
            "ACP runtime loop shutdown failed while waiting for %s",
            what,
            exc_info=task.exception(),
        )


class AcpPromptNotSent(Exception):
    """``prompt()``'s ``on_send`` declined: the prompt never reached the agent."""


class _LoopCalls:
    """Book-keeping for calls submitted to one runtime loop.

    Once ``closed`` is set no new call is accepted, and every call still
    pending when the loop shuts down is cancelled, so a caller waiting on it
    is released instead of hanging on a future nobody will complete.
    """

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.futures: set[concurrent.futures.Future[Any]] = set()
        self.closed = False

    def close_and_cancel(self) -> None:
        with self.lock:
            self.closed = True
            leftovers = list(self.futures)
            self.futures.clear()
        for fut in leftovers:
            fut.cancel()

    def discard(self, fut: concurrent.futures.Future[Any]) -> None:
        with self.lock:
            self.futures.discard(fut)

    async def run(
        self,
        func: Callable[..., Coroutine[Any, Any, _T]],
        *args: Any,
        **kwargs: Any,
    ) -> _T:
        # Submission can precede shutdown while execution follows it. Check on
        # the owning loop before constructing/starting the actual client call;
        # cancelling its cross-thread future alone does not prevent execution.
        with self.lock:
            if self.closed:
                raise ConnectionError("ACP runtime is shutting down")
        return await func(*args, **kwargs)


def _terminate_asyncio_process_sync(proc: Any, timeout: float) -> None:
    """SIGTERM then SIGKILL a process whose event loop is unavailable.

    ``asyncio.subprocess.Process.wait()`` is a coroutine without a timeout, so
    a caller outside the owning loop has to reap by pid instead.
    """
    pid = getattr(proc, "pid", None)

    def _reaped(deadline: float) -> bool:
        if not isinstance(pid, int) or not hasattr(os, "WNOHANG"):
            return getattr(proc, "returncode", None) is not None
        while True:
            try:
                if os.waitpid(pid, os.WNOHANG)[0] != 0:
                    return True
            except ChildProcessError:
                # Not (or no longer) our child: reaped elsewhere.
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)

    try:
        proc.terminate()
    except ProcessLookupError:
        return
    if _reaped(time.monotonic() + timeout):
        return
    try:
        proc.kill()
    except ProcessLookupError:
        return
    _reaped(time.monotonic() + 1.0)


def extract_text_from_prompt_response(resp: Any) -> str:
    """Extract text content from an ACP prompt response.

    The ACP response shape can vary slightly between adapters/versions. This helper tries
    common structures conservatively and returns a best-effort text payload.
    """
    # Common shape: resp.output -> list[TextContentBlock]
    output = getattr(resp, "output", None)
    if output is None and isinstance(resp, dict):
        output = resp.get("output")

    if isinstance(output, list):
        chunks: list[str] = []
        for block in output:
            if isinstance(block, dict):
                text = block.get("text")
            else:
                text = getattr(block, "text", None)
            if isinstance(text, str):
                chunks.append(text)
        if chunks:
            return "".join(chunks)

    # Fallbacks for looser adapters
    text = getattr(resp, "text", None)
    if isinstance(text, str):
        return text

    if isinstance(resp, dict):
        txt = resp.get("text")
        if isinstance(txt, str):
            return txt

    return ""


def iter_text_from_acp_update(update: Any) -> Iterable[str]:
    """Yield best-effort text chunks from ACP session_update payloads."""
    if update is None:
        return

    # Direct text payloads
    if isinstance(update, str):
        yield update
        return

    if isinstance(update, dict):
        if isinstance(update.get("text"), str):
            yield update["text"]
            return

        # Common shape: {message: {content: [{text: ...}]}}
        message = update.get("message")
        if isinstance(message, dict):
            content = message.get("content")
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and isinstance(block.get("text"), str):
                        yield block["text"]
                return

        # Alternate shapes: {content: [{text: ...}]} and, for
        # agent_message_chunk, a single block {content: {text: ...}}
        content = update.get("content")
        if isinstance(content, dict):
            # The discriminator is ``sessionUpdate`` on the wire but
            # ``session_update`` after a pydantic ``model_dump()`` without
            # ``by_alias=True``; honor both spellings.
            kind = update.get("sessionUpdate", update.get("session_update"))
            if kind is not None and kind != "agent_message_chunk":
                return  # thought/user/tool chunks are not reply text
            content = [content]
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and isinstance(block.get("text"), str):
                    yield block["text"]
            return

    # Dataclass/object-style fallbacks
    text = getattr(update, "text", None)
    if isinstance(text, str):
        yield text
        return

    # acp.schema.AgentMessageChunk (what gptme's own agent streams): one
    # content block object, text at ``update.content.text``
    block_text = getattr(getattr(update, "content", None), "text", None)
    if isinstance(block_text, str):
        if getattr(update, "session_update", "agent_message_chunk") != (
            "agent_message_chunk"
        ):
            return  # thought/user chunks share this shape but are not reply text
        yield block_text
        return

    message = getattr(update, "message", None)
    if message is not None:
        msg_content = getattr(message, "content", None)
        if isinstance(msg_content, list):
            for block in msg_content:
                block_text = getattr(block, "text", None)
                if isinstance(block_text, str):
                    yield block_text


class AcpSessionRuntime:
    """Manage one ACP subprocess-backed session for a server conversation."""

    def __init__(
        self,
        workspace: Path,
        *,
        command: str = "gptme-acp",
        extra_args: list[str] | None = None,
        env: dict[str, str] | None = None,
        auto_confirm: bool = True,
        model: str | None = None,
        on_update: Any | None = None,
    ) -> None:
        self.workspace = workspace
        self.command = command
        self.extra_args = extra_args or []
        self.env = env
        self.auto_confirm = auto_confirm
        self.model = model
        self._on_update = on_update

        # Guards ``_on_update``, ``_stream_buffers`` and the callback installed
        # on the client. The step layer calls ``set_on_update`` /
        # ``clear_on_update`` on its own thread while ``_prompt_impl`` and
        # ``_dispatch_update`` mutate the same state on the runtime loop, so
        # every check-then-act on the pair has to be one critical section. Hold
        # it only for the read/write pair: never across an await.
        self._callback_lock = threading.RLock()

        self._client: GptmeAcpClient | None = None
        self._session_id: str | None = None
        # Model last applied to the live ACP session. ``model`` can change
        # between turns (a /step with a new model), and the agent only learns
        # about it through set_session_model (gptme/gptme#6182). Only a switch
        # the client accepted is recorded, at start as well as mid-session.
        self._session_model: str | None = None
        # Model the client already refused to switch to (NotImplementedError):
        # not re-sent, so an unsupported client warns once per requested model
        # instead of once per turn.
        self._unsupported_model: str | None = None
        # Streamed reply text for the prompts still in flight, oldest turn
        # first. The ACP agent answers turns in order, so an update belongs to
        # the oldest prompt that has not returned yet. The runtime owns these
        # buffers because the step layer replaces ``on_update`` when an
        # interrupt starts a replacement step, and the default ACP client
        # returns only ``stop_reason`` (the reply itself arrives as streaming
        # updates), so a step-owned buffer would be truncated or empty.
        self._stream_buffers: list[list[str]] = []
        # The step callback installed when the in-flight prompt was sent. A
        # replacement step installs its own callback before its prompt can
        # start; the interrupted prompt's remaining updates must not reach it
        # as progress of the new generation.
        self._stream_owner: Any | None = None
        # Serializes prompts on the runtime loop. ACP session updates carry no
        # prompt id, so chunks can only be attributed correctly while a single
        # prompt is actually in flight; without this, an interrupt's
        # replacement step can send its prompt while the interrupted one still
        # runs, finish first, and save another prompt's text as its own.
        # The cost: a replacement waits for the interrupted prompt to return,
        # since interrupting a step does not cancel the agent's turn. Created
        # with the loop, like ``_start_lock``.
        self._prompt_lock: asyncio.Lock | None = None

        # Starts are serialized on the runtime loop. ``_starts_entering``
        # counts callers inside a start on that loop (including ones waiting for
        # the lock), so a failed start only releases state when nobody else is
        # entering.
        self._start_lock: asyncio.Lock | None = None
        # Guards ``_client``, ``_session_id``, ``_starts_entering``,
        # ``_unstarted_client`` and ``_release_pending`` writes. A failed
        # start's release runs on the caller thread while the start it raced
        # may still be unwinding on the loop thread, so neither side can
        # assume it owns these fields. Hold it only to read and decide: never
        # across an await, a process wait or ``_loop_lock``.
        self._state_lock = threading.Lock()
        self._starts_entering = 0
        # A start that failed but could not be reaped on the loop thread: the
        # client it left behind and whether the loop still needs stopping.
        # Recorded on the runtime, not on the exception, because a cancelled
        # caller gets its own ``CancelledError`` and ``_run_on_loop`` replaces a
        # cancelled call with a fresh ``RuntimeError``.
        self._unstarted_client: GptmeAcpClient | None = None
        self._release_pending = False

        # Dedicated event loop owning the ACP transport (see module docstring).
        self._loop: asyncio.AbstractEventLoop | None = None
        self._loop_thread: threading.Thread | None = None
        self._loop_lock = threading.Lock()
        self._loop_calls: _LoopCalls | None = None

    @property
    def session_id(self) -> str | None:
        return self._session_id

    # -- runtime event loop -------------------------------------------------

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        """Return the runtime's event loop, starting its thread if needed."""
        return self._ensure_loop_calls()[0]

    def _ensure_loop_calls(self) -> tuple[asyncio.AbstractEventLoop, _LoopCalls]:
        with self._loop_lock:
            loop = self._loop
            thread = self._loop_thread
            calls = self._loop_calls
            if (
                loop is not None
                and not loop.is_closed()
                and thread is not None
                and thread.is_alive()
                and calls is not None
                and not calls.closed
            ):
                return loop, calls

            if self._client is not None:
                # A live client is bound to the loop that just stopped; running
                # it from a fresh loop is exactly the cross-loop failure this
                # runtime exists to prevent.
                raise ConnectionError(
                    "ACP runtime transport is bound to a stopped loop; "
                    "the runtime must be recreated"
                )
            loop = asyncio.new_event_loop()
            calls = _LoopCalls()
            running = threading.Event()

            def _run_loop() -> None:
                asyncio.set_event_loop(loop)
                loop.call_soon(running.set)
                try:
                    loop.run_forever()
                finally:
                    try:
                        # Cancel in-flight calls so callers awaiting them via
                        # run_coroutine_threadsafe are released, not left hanging.
                        pending = asyncio.all_tasks(loop)
                        for task in pending:
                            task.cancel()
                        if pending:
                            _run_until_complete_bounded(
                                loop,
                                asyncio.gather(*pending, return_exceptions=True),
                                _SHUTDOWN_GRACE_S,
                                "cancelled tasks",
                            )
                        # Finalize the spawn_agent_process async generator (and
                        # any other) on its own loop, not via GC on another one.
                        _run_until_complete_bounded(
                            loop,
                            loop.shutdown_asyncgens(),
                            _SHUTDOWN_GRACE_S,
                            "async generators",
                        )
                    except Exception:
                        logger.debug(
                            "Failed to shut down ACP runtime async generators",
                            exc_info=True,
                        )
                    finally:
                        loop.close()
                        # Release callers whose call was accepted but never
                        # started before the loop stopped.
                        calls.close_and_cancel()

            thread = threading.Thread(
                target=_run_loop, daemon=True, name="acp-runtime-loop"
            )
            thread.start()
            running.wait(timeout=5.0)
            self._loop = loop
            self._loop_thread = thread
            self._loop_calls = calls
            # Serializes starts on the loop that runs them. An asyncio lock is
            # bound to one loop, so it is created with the loop and discarded
            # with it.
            self._start_lock = asyncio.Lock()
            self._prompt_lock = asyncio.Lock()
            return loop, calls

    def _stop_loop(self, join_timeout: float = 5.0) -> None:
        """Stop the runtime loop thread (no-op if not running)."""
        with self._loop_lock:
            loop = self._loop
            thread = self._loop_thread
            calls = self._loop_calls
            self._loop = None
            self._loop_thread = None
            self._loop_calls = None
        if calls is not None:
            # Reject new work and release accepted callers now, even if a
            # blocked callback prevents the loop thread from finishing. This
            # shares the submission lock, so no future can miss cancellation.
            calls.close_and_cancel()
        if loop is None or loop.is_closed():
            if calls is not None:
                calls.close_and_cancel()
            return
        try:
            loop.call_soon_threadsafe(loop.stop)
        except RuntimeError:
            # Loop closed concurrently.
            return
        if (
            thread is not None
            and thread is not threading.current_thread()
            and thread.is_alive()
        ):
            thread.join(timeout=join_timeout)
        if (thread is None or not thread.is_alive()) and not loop.is_closed():
            # The thread that owned the loop is gone (or never ran), so nobody
            # else will close it; reclaim its selector and callbacks.
            try:
                loop.close()
            except RuntimeError:  # pragma: no cover - loop still running
                logger.debug("ACP runtime loop could not be closed", exc_info=True)

    async def _run_on_loop(
        self,
        func: Callable[..., Coroutine[Any, Any, _T]],
        *args: Any,
        **kwargs: Any,
    ) -> _T:
        """Run ``func(*args, **kwargs)`` on the runtime loop and await its result."""
        loop, calls = self._ensure_loop_calls()
        try:
            current = asyncio.get_running_loop()
        except RuntimeError:  # pragma: no cover - always called from a coroutine
            current = None
        if current is loop:
            return await calls.run(func, *args, **kwargs)
        coro = calls.run(func, *args, **kwargs)
        with calls.lock:
            if calls.closed:
                coro.close()
                raise RuntimeError("ACP runtime is shutting down")
            try:
                fut = asyncio.run_coroutine_threadsafe(coro, loop)
            except RuntimeError:
                coro.close()
                raise
            calls.futures.add(fut)
        fut.add_done_callback(calls.discard)
        try:
            return await asyncio.wrap_future(fut)
        except asyncio.CancelledError:
            # A cancellation aimed at the caller's own task must propagate.
            # A cancellation of the *submitted call* means either the runtime
            # loop shut down underneath it or the call cancelled itself;
            # surface both as errors instead, so callers report a failed step
            # rather than dying with a BaseException that ``except Exception``
            # handlers never see.
            task = asyncio.current_task()
            if task is not None and task.cancelling():
                raise
            if calls.closed or not loop.is_running():
                raise ConnectionError(
                    "ACP runtime loop stopped before the call completed"
                ) from None
            raise RuntimeError("ACP call was cancelled before it completed") from None

    # -- lifecycle ----------------------------------------------------------

    def _release_after_failed_start(self) -> None:
        """Clean up after a start that did not publish a session.

        The state lives on the runtime rather than on the exception: a caller
        cancelled while awaiting its start gets its own ``CancelledError``, and
        ``_run_on_loop`` replaces a cancelled call with a fresh
        ``RuntimeError``. Neither carries a marker, so the runtime has to know
        what the failed start left behind.

        The failed client is reaped here because the loop thread cannot do it
        without blocking on its own shutdown. When no other start is entering,
        the whole runtime is torn down (child and loop). When one is, only the
        child this call left behind is reaped: the loop and the current handle
        belong to the start that is about to succeed.

        Decisions are taken under ``_state_lock`` so they cannot interleave
        with the loop-side ``finally`` in ``_start_impl``; the blocking work
        (process waits, loop joins) runs after the lock is released.
        """
        reap: GptmeAcpClient | None = None
        teardown = False
        stop_loop = False
        with self._state_lock:
            unstarted = self._unstarted_client
            if unstarted is not None:
                if self._starts_entering > 0 or self._session_id is not None:
                    # Another start owns the loop and the current handle.
                    reap = unstarted
                    self._unstarted_client = None
                    if self._client is unstarted:
                        self._client = None
                elif self._client is unstarted:
                    # Nobody else is entering: tear the whole runtime down.
                    reap = unstarted
                    self._unstarted_client = None
                    self._client = None
                    self._session_id = None
                    teardown = True
            if not teardown and self._session_id is None:
                if self._starts_entering > 0:
                    # A cancelled caller does not wait for the loop-side
                    # ``finally``, so that coroutine may still be unwinding.
                    # It stops the loop once it has decremented the counter
                    # (see ``_start_impl``).
                    self._release_pending = True
                elif self._client is None:
                    stop_loop = True
        if teardown:
            # Retire the loop before reaping by pid, so its child watcher
            # cannot race the synchronous waitpid over the same child.
            self._stop_loop()
        if reap is not None:
            self._reap_unstarted_client(reap)
        if stop_loop:
            self._stop_loop()

    def _stop_abandoned_loop(self, unstarted: GptmeAcpClient | None) -> None:
        """Stop an abandoned runtime loop from the loop thread that owns it.

        Called from ``_start_impl``'s ``finally`` when the caller is gone, so it
        cannot join the thread. The caller has already cleared the start state
        under ``_state_lock`` and hands over the failed start's client, if any.
        Nulling the handle under the loop lock makes a concurrent start create
        a fresh loop instead of submitting to this one.
        """
        if unstarted is not None:
            self._reap_unstarted_client(unstarted)
        with self._loop_lock:
            loop = self._loop
            self._loop = None
            self._loop_thread = None
            self._loop_calls = None
        if loop is not None and loop.is_running():
            loop.call_soon(loop.stop)

    def _reap_unstarted_client(self, client: GptmeAcpClient) -> None:
        """Signal a failed start's child without touching the runtime loop."""
        proc = getattr(client, "_process", None)
        if proc is None:
            return
        if not isinstance(proc, subprocess.Popen):
            _terminate_asyncio_process_sync(proc, 3.0)
            return
        try:
            proc.terminate()
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
                proc.wait(timeout=1.0)
            except Exception:
                logger.debug("Failed to kill ACP subprocess", exc_info=True)
        except Exception:
            logger.debug("Failed to terminate ACP subprocess", exc_info=True)

    async def start(self) -> None:
        """Start ACP subprocess and create ACP session if not already started."""
        try:
            await self._run_on_loop(self._start_impl)
        except BaseException:
            # Covers caller cancellation too: the exception may be the caller's
            # own ``CancelledError`` (or a ``RuntimeError`` from a cancelled
            # call), so the release reads the runtime state instead.
            self._release_after_failed_start()
            raise

    async def _start_impl(self) -> None:
        # Serialize the whole entry: overlapping starts would otherwise each
        # spawn a subprocess, and the later one would orphan the earlier
        # session (or a failing one could clear a slot it does not own).
        lock = self._start_lock
        if lock is None:  # pragma: no cover - _run_on_loop creates it
            raise ConnectionError("ACP runtime loop is not running")
        with self._state_lock:
            self._starts_entering += 1
        try:
            async with lock:
                await self._start_entry()
        finally:
            abandoned = False
            unstarted: GptmeAcpClient | None = None
            with self._state_lock:
                self._starts_entering -= 1
                if (
                    self._release_pending
                    and self._starts_entering == 0
                    and self._session_id is None
                ):
                    # A cancelled caller returned before this coroutine
                    # settled, so finish the release from the loop that owns
                    # it. Claim the state now, so the caller-side release
                    # cannot act on the same fields.
                    abandoned = True
                    self._release_pending = False
                    unstarted = self._unstarted_client
                    self._unstarted_client = None
                    if unstarted is not None and self._client is unstarted:
                        # The loop is going away; a stale handle would make
                        # the next start refuse to create a fresh loop.
                        self._client = None
            if abandoned:
                self._stop_abandoned_loop(unstarted)

    async def _start_entry(self) -> None:
        if self._client is not None and self._session_id is not None:
            return

        client = GptmeAcpClient(
            workspace=self.workspace,
            command=self.command,
            extra_args=self.extra_args,
            env=self.env,
            auto_confirm=self.auto_confirm,
            on_update=self._on_update,
        )
        # Keep the handle reachable before entry finishes: __aenter__ can spawn
        # then raise, and later setup (set_session_model) can fail after a live
        # child exists. start()'s _release_after_failed_start() uses this to
        # SIGKILL.
        with self._state_lock:
            self._client = client
        try:
            await client.__aenter__()
            session_id = await client.new_session(cwd=self.workspace)
            session_model = self.model
            applied_model: str | None = None
            unsupported_model: str | None = None
            if session_model:
                if await self._apply_session_model(client, session_id, session_model):
                    applied_model = session_model
                else:
                    unsupported_model = session_model
        except BaseException:
            # Close a partially started client so a discarded runtime cannot
            # leak a child that __aenter__ spawned before raising.
            try:
                await client.__aexit__(None, None, None)
            except Exception:
                logger.debug(
                    "ACP client cleanup after failed start",
                    exc_info=True,
                )
                # Leave the handle reachable so the caller's release can still
                # find and kill the child. A context manager cannot be exited
                # twice, so the child is signalled by pid instead.
                with self._state_lock:
                    self._unstarted_client = client
            else:
                # An overlapping start may own the shared slot by now.
                with self._state_lock:
                    if self._client is client:
                        self._client = None
                        self._session_id = None
            raise
        # Publish the pair together. Starts are serialized, so no other start
        # can have replaced the early handle; publishing both at once keeps a
        # reader from seeing a client with a stale session id.
        with self._state_lock:
            self._client = client
            self._session_id = session_id
            self._session_model = applied_model
            self._unsupported_model = unsupported_model
            self._release_pending = False
        logger.debug(
            "Started ACP runtime (command=%s, workspace=%s, session_id=%s, model=%s)",
            self.command,
            self.workspace,
            self._session_id,
            self.model,
        )

    @staticmethod
    async def _apply_session_model(
        client: GptmeAcpClient,
        session_id: str,
        model: str,
        *,
        mid_session: bool = False,
    ) -> bool:
        """Send the model to the agent; False if the client cannot switch it."""
        try:
            await client.set_session_model(session_id=session_id, model_id=model)
            return True
        except NotImplementedError:
            if mid_session:
                # No fallback exists once the session is live: the agent keeps
                # answering on the model it started with.
                logger.warning(
                    "ACP client does not support set_session_model; session %s "
                    "keeps its previous model instead of switching to %s",
                    session_id,
                    model,
                )
            else:
                logger.debug(
                    "ACP client does not support set_session_model; "
                    "falling back to ACP-side model resolution"
                )
            return False
        except Exception:
            logger.exception(
                "Failed to set ACP session model %s for session %s",
                model,
                session_id,
            )
            raise

    def set_on_update(self, on_update: Any | None) -> None:
        """Set/update callback for ACP session_update notifications.

        While a prompt is in flight the runtime owns the client callback and
        forwards to this one, so replacing it cannot cut off the reply text
        that prompt is still collecting.
        """
        with self._callback_lock:
            self._on_update = on_update
            if self._stream_buffers:
                return
            if self._client is not None:
                self._client.set_on_update(on_update)

    def clear_on_update(self, expected: Any) -> None:
        """Detach a completed worker's callback unless another worker replaced it.

        Callers serialize this compare-and-clear with callback installation.
        """
        with self._callback_lock:
            if self._on_update is expected:
                self.set_on_update(None)

    async def prompt(
        self,
        message: str,
        max_tokens: int | None = None,
        on_send: Callable[[], bool] | None = None,
    ) -> tuple[str, Any]:
        """Send prompt to ACP session and return extracted text + raw response.

        ``on_send`` runs once this prompt holds the prompt lock, right before it
        is sent, so a caller can record the send only when it really happens
        (a prompt may wait for an earlier one to return). If it returns False
        the prompt is not sent and ``AcpPromptNotSent`` is raised.
        """
        try:
            return await self._run_on_loop(
                self._prompt_impl, message, max_tokens, on_send
            )
        except BaseException:
            # A lazy start enters through ``_start_impl``; a failed entry must
            # not leak the dedicated loop of a runtime that never became ready.
            self._release_after_failed_start()
            raise

    async def _prompt_impl(
        self,
        message: str,
        max_tokens: int | None,
        on_send: Callable[[], bool] | None = None,
    ) -> tuple[str, Any]:
        if self._client is None or self._session_id is None:
            await self._start_impl()

        if self._client is None or self._session_id is None:
            raise RuntimeError(
                "ACP runtime failed to initialize: "
                f"client={'connected' if self._client else 'None'}, "
                f"session_id={self._session_id!r}"
            )

        client = self._client
        buffer: list[str] = []
        lock = self._prompt_lock
        if lock is None:  # pragma: no cover - _run_on_loop creates it
            raise ConnectionError("ACP runtime loop is not running")
        try:
            async with lock:
                # Switch before the send is recorded: a failed switch must not
                # leave a prompt counted as sent on the old model.
                model = self.model
                if model == self._session_model:
                    # Back on the applied model: a refused one must warn again
                    # when it is requested later.
                    self._unsupported_model = None
                if model and model not in (
                    self._session_model,
                    self._unsupported_model,
                ):
                    # Only an applied switch counts: after an unsupported one
                    # the agent is still on the old model, so a later switch
                    # back must not be skipped. The refused model is remembered
                    # only to keep the warning to one per requested model.
                    if await self._apply_session_model(
                        client, self._session_id, model, mid_session=True
                    ):
                        self._session_model = model
                        self._unsupported_model = None
                    else:
                        self._unsupported_model = model
                if on_send is not None and not on_send():
                    raise AcpPromptNotSent
                with self._callback_lock:
                    self._stream_buffers.append(buffer)
                    self._stream_owner = self._on_update
                    client.set_on_update(self._dispatch_update)
                resp = await client.prompt(
                    self._session_id, message, max_tokens=max_tokens
                )
        finally:
            with self._callback_lock:
                # Drop this prompt's buffer by identity: ``list.remove`` compares
                # contents, so a waiter cancelled before adding its (empty)
                # buffer would remove a running prompt's still-empty one.
                self._stream_buffers[:] = [
                    b for b in self._stream_buffers if b is not buffer
                ]
                # Hand the callback back only once no prompt is left to forward
                # for; a waiter cancelled here must not detach the running one.
                if not self._stream_buffers and self._client is not None:
                    self._client.set_on_update(self._on_update)

        # The default ACP client returns only ``stop_reason``; the reply text
        # arrives as streaming updates, so fall back to what was streamed.
        text = extract_text_from_prompt_response(resp) or "".join(buffer)
        return text, resp

    async def _dispatch_update(self, session_id: str, update: Any) -> None:
        """Record streamed text, then forward the update to the step callback."""
        chunks = list(iter_text_from_acp_update(update))
        with self._callback_lock:
            if chunks and self._stream_buffers:
                # ``_prompt_lock`` keeps this to the one prompt in flight.
                self._stream_buffers[0].extend(chunks)
            # Forward only to the step that sent this prompt: after an
            # interrupt the text is still collected for the revoked reply, but
            # it is not the replacement generation's progress.
            callback = (
                self._on_update if self._on_update is self._stream_owner else None
            )
        if callback is not None:
            result = callback(session_id, update)
            if inspect.isawaitable(result):
                await result

    @property
    def process_pid(self) -> int | None:
        """Return the PID of the ACP subprocess, if available."""
        if self._client is None:
            return None
        proc = getattr(self._client, "_process", None)
        if proc is None:
            return None
        return getattr(proc, "pid", None)

    def is_subprocess_alive(self) -> bool:
        """Check if the ACP subprocess is still running.

        Returns False if the subprocess has exited or was never started.
        """
        if self._client is None:
            return False
        proc = getattr(self._client, "_process", None)
        if proc is None:
            return False
        # subprocess.Popen.poll() returns None if still running
        poll = getattr(proc, "poll", None)
        if callable(poll):
            return poll() is None
        # Fallback: check returncode directly
        returncode = getattr(proc, "returncode", None)
        return returncode is None

    def terminate_subprocess_sync(
        self, timeout: float = 3.0, *, graceful: bool = True
    ) -> None:
        """Terminate the ACP subprocess synchronously.

        Safer than ``close()`` in atexit handlers where the caller's asyncio
        machinery may already be partially torn down. If the runtime loop is
        still alive, the client is first closed gracefully on that loop; on
        failure (or timeout) the subprocess is signalled directly, falling back
        to SIGKILL if SIGTERM does not succeed within *timeout* seconds.

        Pass ``graceful=False`` after a client exit has already failed: a
        context manager cannot be exited twice, and the second attempt can
        return normally without having cleaned anything up.
        """
        try:
            if self._client is None:
                return
            proc = getattr(self._client, "_process", None)
            if graceful and self._close_on_loop_sync(timeout):
                return
            # The graceful close did not finish: retire the loop before reaping
            # by pid, so its child watcher cannot race the synchronous waitpid
            # over the same child.
            self._stop_loop(join_timeout=timeout)
            if proc is None:
                return
            if not isinstance(proc, subprocess.Popen):
                _terminate_asyncio_process_sync(proc, timeout)
                return
            try:
                proc.terminate()
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                    proc.wait(timeout=1.0)  # reap zombie after SIGKILL
                except Exception:
                    logger.debug(
                        "Failed to kill ACP subprocess after SIGTERM timeout",
                        exc_info=True,
                    )
        finally:
            # Clear references so the runtime is left in a consistent state.
            # Mirrors what close() does asynchronously; prevents accidental reuse.
            with self._state_lock:
                self._client = None
                self._session_id = None
            self._stop_loop(join_timeout=1.0)

    def _close_on_loop_sync(self, timeout: float) -> bool:
        """Gracefully close the client on the live runtime loop.

        Returns True if the client was closed, False if the caller should fall
        back to signalling the subprocess directly.
        """
        with self._loop_lock:
            loop = self._loop
            thread = self._loop_thread
            calls = self._loop_calls
        if (
            loop is None
            or loop.is_closed()
            or thread is None
            or not thread.is_alive()
            or thread is threading.current_thread()
            or calls is None
        ):
            return False
        try:
            with calls.lock:
                if calls.closed:
                    return False
                coro = calls.run(self._close_impl)
                try:
                    fut = asyncio.run_coroutine_threadsafe(coro, loop)
                except RuntimeError:
                    coro.close()
                    raise
                calls.futures.add(fut)
            fut.add_done_callback(calls.discard)
            fut.result(timeout=timeout)
            return True
        except (Exception, asyncio.CancelledError):
            # concurrent.futures.CancelledError is caught by Exception; name
            # asyncio.CancelledError too for a close coroutine that raises it.
            # A concurrent _stop_loop must still reach process signalling.
            logger.debug(
                "Graceful ACP close on runtime loop failed; terminating subprocess",
                exc_info=True,
            )
            return False

    async def close(self) -> None:
        """Close ACP subprocess/session. Safe to call multiple times."""
        if self._client is not None:
            try:
                await self._run_on_loop(self._close_impl)
            except asyncio.CancelledError:
                # Caller cancellation is a BaseException, so the Exception
                # handler below would skip the process-signalling fallback
                # while ``finally`` still stops the loop. A child that ignores
                # SIGTERM can survive that interrupted graceful close.
                logger.debug(
                    "ACP close cancelled; terminating subprocess",
                    exc_info=True,
                )
                self.terminate_subprocess_sync(graceful=False)
                raise
            except Exception:
                # The transport could not be closed cleanly (its loop is gone,
                # or __aexit__ raised). Signal the subprocess synchronously so
                # the close never leaves an orphan behind.
                logger.debug(
                    "Graceful ACP close failed; terminating subprocess",
                    exc_info=True,
                )
                self.terminate_subprocess_sync(graceful=False)
            finally:
                self._stop_loop()
        else:
            self._stop_loop()

    async def _close_impl(self) -> None:
        if self._client is None:
            return
        # Keep the handle until __aexit__ succeeds: if the transport is already
        # broken and the close raises, a later terminate_subprocess_sync() must
        # still be able to find and signal the subprocess.
        client = self._client
        await client.__aexit__(None, None, None)
        with self._state_lock:
            self._client = None
            self._session_id = None

    async def __aenter__(self) -> AcpSessionRuntime:
        await self.start()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()
