"""
Tools for coding-agent MCP clients (Claude Code, Codex, Cursor).

Those clients already have a shell, a file reader and a file writer, so
exposing gptme's ``shell``/``save``/``read`` to them adds a second, less
restricted shell and no capability. The tools here are things a coding agent
*cannot* do on its own:

- ``ask_model``: run one prompt through any model gptme is configured for
  (GPT, Gemini, DeepSeek, local, ...) for a second opinion or cheap fan-out.
- ``search_chats``: search past gptme conversations.

Every tool is bounded in output size and time, and ``ask_model`` also in input
size, generated tokens and timed-out calls still running, so a client cannot run
up an unbounded bill or flood its own context.
"""

from __future__ import annotations

import io
import logging
import re
import sys
import threading
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, TextIO, TypeVar

from ..message import Message
from ..tools.base import Parameter, ToolSpec

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterator

logger = logging.getLogger(__name__)

MAX_PROMPT_CHARS = 100_000
MAX_OUTPUT_CHARS = 20_000
DEFAULT_MAX_TOKENS = 2_000
HARD_MAX_TOKENS = 8_000
DEFAULT_TIMEOUT_S = 120
HARD_MAX_TIMEOUT_S = 600
DEFAULT_SYSTEM = (
    "You are a second opinion for another coding agent. Answer concisely and "
    "concretely. You have no tools and cannot see the caller's files, so work "
    "only from what the prompt contains."
)
HARD_MAX_RESULTS = 20
# The scan holds the server's tool lock and grows with the history; return partial
# results rather than leave the client waiting for its own timeout.
SEARCH_TIMEOUT_S = 30
# A timed-out provider call keeps running (and billing) in the background.
MAX_RUNNING_CALLS = 4


def _opt(value: str | None) -> str | None:
    """Normalize an absent argument.

    Some MCP clients send an explicit JSON null for an omitted optional parameter,
    which ``handle_call_tool`` stringifies, so ``None`` can arrive as ``"None"``.
    """
    if value is None or value in ("", "None", "null"):
        return None
    return value


def _clamp(value: str | None, default: int, hard_max: int) -> int:
    """Parse an integer argument (MCP arguments arrive as strings) within bounds."""
    value = _opt(value)
    if value is None:
        return default
    try:
        parsed = int(float(value))
    except (ValueError, OverflowError):
        raise ValueError(f"expected a number, got {value!r}") from None
    return max(1, min(parsed, hard_max))


class _WallClockTimeout(Exception):
    """Raised when ``fn`` did not finish in time.

    Distinct from the builtin ``TimeoutError`` (which is also ``socket.timeout``
    since 3.10): a provider or transport timeout must not be reported as if the
    wall-clock budget expired.
    """


class _TooManyRunning(Exception):
    """Raised when ``MAX_RUNNING_CALLS`` calls are already running."""


_T = TypeVar("_T")

_running_calls = threading.BoundedSemaphore(MAX_RUNNING_CALLS)


def _run_with_timeout(fn: Callable[[], _T], timeout: float) -> _T:
    """Run ``fn`` in a daemon thread and wait at most ``timeout`` seconds.

    The thread holds one of ``MAX_RUNNING_CALLS`` slots until ``fn`` really returns,
    so a client retrying with a short timeout cannot pile up paid requests.

    A provider call cannot be cancelled, so the thread outlives a timeout. It is a
    daemon on purpose: ``ThreadPoolExecutor`` workers are joined at interpreter exit
    even after ``shutdown(wait=False)``, which would keep the server process alive
    until an orphaned provider call returned.
    """
    box: dict[str, Any] = {}

    def target() -> None:
        try:
            box["value"] = fn()
        except BaseException as e:  # re-raised in the caller below
            box["error"] = e
        finally:
            slots.release()

    # Bound here so the slot always returns to the semaphore it was taken from.
    slots = _running_calls
    if not slots.acquire(blocking=False):
        raise _TooManyRunning
    thread = threading.Thread(target=target, name="ask_model", daemon=True)
    try:
        thread.start()
    except BaseException:
        slots.release()
        raise
    thread.join(timeout)
    if thread.is_alive():
        raise _WallClockTimeout
    if "error" in box:
        raise box["error"]
    return box["value"]


class _ThreadFilteredStream:
    """A stream that captures writes from one thread and forwards the rest.

    ``contextlib.redirect_stdout`` swaps the process-global ``sys.stdout``, so
    output from an orphaned ``ask_model`` thread (the daemon outlives a
    wall-clock timeout) would be captured into this thread's buffer and mixed
    into a ``search_chats`` result. Filtering on the capturing thread keeps the
    redirect local to the call that asked for it.
    """

    def __init__(self, buffer: io.StringIO, original: TextIO) -> None:
        self._buffer = buffer
        self._original = original
        self._owner = threading.get_ident()

    def write(self, text: str) -> int:
        if threading.get_ident() == self._owner:
            return self._buffer.write(text)
        return self._original.write(text)

    def flush(self) -> None:
        if threading.get_ident() == self._owner:
            self._buffer.flush()
        else:
            self._original.flush()

    def isatty(self) -> bool:
        # Captured output is returned to a model as text, never rendered on a
        # terminal. Forwarding ``isatty`` to the real stream would let callers
        # (e.g. ``search_chats``) emit ANSI colour codes into the result.
        return False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._original, name)


@contextmanager
def _capture_thread_output(buffer: io.StringIO) -> Iterator[None]:
    """Capture stdout and stderr written by the current thread only."""
    stdout, stderr = sys.stdout, sys.stderr
    sys.stdout = _ThreadFilteredStream(buffer, stdout)
    sys.stderr = _ThreadFilteredStream(buffer, stderr)
    try:
        yield
    finally:
        sys.stdout, sys.stderr = stdout, stderr


_OPENER = re.compile(r"\s*<(think(?:ing| redacted)?)>")
# Written by the Anthropic provider inside a block, just before its closing tag.
_SIGNED_FOOTER = re.compile(
    r"<!-- think-sig: chars=([0-9]{1,12}) crc32=([0-9a-f]{8}) -->\n</think(?:ing)?>"
)
# The rest of the closing line and blank lines, but not the answer's indentation.
_SEPARATOR = re.compile(r"[ \t]*(?:\n(?:[ \t]*\n)*)?")


def _reasoning_end(text: str, tag: str, start: int) -> int | None:
    """Where the reasoning block whose opening tag ends at ``start`` is closed."""
    if text.startswith("\n", start):
        from ..llm.llm_anthropic import _thinking_checksum

        # Signed blocks state their length, so they may quote anything.
        for footer in _SIGNED_FOOTER.finditer(text, start):
            body_end = start + 1 + int(footer[1])
            if (
                text.startswith("\n<!-- think-sig: ", body_end)
                and body_end < footer.start()
                and _thinking_checksum(text[start + 1 : body_end]) == footer[2]
            ):
                return footer.end()
        # gptme writes the closing tag on its own line: one quoted inside a line of
        # the reasoning does not end it.
        own_line = re.compile(rf"\n</{tag}>(?=[ \t]*(?:\n|\Z))").search(text, start)
        if own_line:
            return own_line.end()
    close = text.find(f"</{tag}>", start)
    return None if close < 0 else close + len(f"</{tag}>")


def _strip_reasoning(text: str) -> str:
    """Drop leading reasoning, so it does not use up the caller's output budget.

    Only closed blocks before the answer are dropped: a later or unclosed tag is
    part of the answer itself.
    """
    pos = 0
    while opener := _OPENER.match(text, pos):
        end = _reasoning_end(text, opener[1], opener.end())
        if end is None:
            break
        separator = _SEPARATOR.match(text, end)
        pos = separator.end() if separator else end
    return text[pos:]


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated: {len(text) - limit} more characters]"


def _text(content: str) -> Generator[Message, None, None]:
    yield Message("system", content)


def _ask_model(prompt: str, model: str | None, system: str | None, max_tokens: int):
    from ..init import init_model
    from ..llm import reply
    from ..llm.models import get_default_model

    # Resolved in the calling thread: the default model lives in a ContextVar.
    init_model(model or None, interactive=False)
    meta = get_default_model()
    if meta is None:
        raise RuntimeError("No model could be resolved; configure a provider first")
    response = reply(
        [Message("system", system or DEFAULT_SYSTEM), Message("user", prompt)],
        meta.full,
        stream=False,
        max_tokens=max_tokens,
    )
    return meta.full, response.content


def execute_ask_model(
    code: str | None,
    args: list[str] | None,
    kwargs: dict[str, str] | None,
) -> Generator[Message, None, None]:
    kwargs = kwargs or {}
    prompt = _opt(kwargs.get("prompt")) or code or ""
    if not prompt.strip():
        yield from _text("Error: 'prompt' is required")
        return
    system = _opt(kwargs.get("system")) or ""
    total = len(prompt) + len(system)
    if total > MAX_PROMPT_CHARS:
        yield from _text(
            f"Error: prompt and system together are {total} characters, "
            f"the limit is {MAX_PROMPT_CHARS}"
        )
        return
    try:
        max_tokens = _clamp(
            kwargs.get("max_tokens"), DEFAULT_MAX_TOKENS, HARD_MAX_TOKENS
        )
        timeout = _clamp(kwargs.get("timeout"), DEFAULT_TIMEOUT_S, HARD_MAX_TIMEOUT_S)
    except ValueError as e:
        yield from _text(f"Error: {e}")
        return

    from ..llm.empty_response import EmptyResponseError
    from ..llm.recovery import EmptyStreamError

    model = _opt(kwargs.get("model"))
    try:
        model_name, answer = _run_with_timeout(
            lambda: _ask_model(prompt, model, system or None, max_tokens), timeout
        )
    except _WallClockTimeout:
        yield from _text(f"Error: model did not answer within {timeout}s")
        return
    except _TooManyRunning:
        yield from _text(
            f"Error: {MAX_RUNNING_CALLS} earlier calls timed out but are still "
            "running; wait for them to finish or use a longer timeout"
        )
        return
    except EmptyStreamError as e:
        # OpenAI routes give the finish reason; the others only say "cut off".
        empty = e.__cause__ if isinstance(e.__cause__, EmptyResponseError) else e
        if isinstance(empty, EmptyResponseError):
            out_of_tokens = empty.finish_reason == "length"
        else:
            out_of_tokens = e.incomplete
        if not out_of_tokens:
            logger.warning("ask_model failed", exc_info=True)
            yield from _text(f"Error: {type(empty).__name__}: {empty}")
            return
        answer = ""
        model_name = model or "the default model"
    except Exception as e:
        logger.warning("ask_model failed", exc_info=True)
        yield from _text(f"Error: {type(e).__name__}: {e}")
        return
    answer = _strip_reasoning(answer)
    if not answer.strip():
        yield from _text(
            f"Error: {model_name} returned no answer within {max_tokens} tokens "
            f"(reasoning counts toward max_tokens, max {HARD_MAX_TOKENS})"
        )
        return
    yield from _text(f"[{model_name}]\n{_truncate(answer)}")


def execute_search_chats(
    code: str | None,
    args: list[str] | None,
    kwargs: dict[str, str] | None,
) -> Generator[Message, None, None]:
    from ..tools.chats import search_chats

    kwargs = kwargs or {}
    # A query is a literal search string: "None" and "null" are legitimate
    # searches, so unlike the optional arguments they are not normalized away.
    query = kwargs.get("query")
    if query is None:
        query = code or ""
    if not query.strip():
        yield from _text("Error: 'query' is required")
        return
    try:
        max_results = _clamp(kwargs.get("max_results"), 5, HARD_MAX_RESULTS)
    except ValueError as e:
        yield from _text(f"Error: {e}")
        return

    buf = io.StringIO()
    with _capture_thread_output(buf):
        search_chats(query, max_results=max_results, timeout=SEARCH_TIMEOUT_S)
    yield from _text(_truncate(buf.getvalue().strip()) or "No results found")


ask_model_tool = ToolSpec(
    name="ask_model",
    desc=(
        "Ask another model (any provider gptme is configured for) one question and "
        "get its answer. Use it for a second opinion, a cross-check or cheap fan-out. "
        "The model has no tools and cannot see your files: put everything it needs in "
        "the prompt. The prompt is sent to the configured provider."
    ),
    execute=execute_ask_model,
    parameters=[
        Parameter(
            name="prompt",
            type="string",
            description=f"The question, with all needed context (prompt and system together max {MAX_PROMPT_CHARS} characters).",
            required=True,
        ),
        Parameter(
            name="model",
            type="string",
            description="Model as provider/model, e.g. openai/gpt-5. Defaults to gptme's configured default.",
        ),
        Parameter(
            name="system",
            type="string",
            description="Optional system prompt, e.g. a review rubric.",
        ),
        Parameter(
            name="max_tokens",
            type="integer",
            description=(
                f"Cap on generated tokens (default {DEFAULT_MAX_TOKENS}, max {HARD_MAX_TOKENS}). "
                "Reasoning models spend it on thinking too, so keep the default even for short answers."
            ),
        ),
        Parameter(
            name="timeout",
            type="integer",
            description=f"Seconds to wait (default {DEFAULT_TIMEOUT_S}, max {HARD_MAX_TIMEOUT_S}).",
        ),
    ],
)

search_chats_tool = ToolSpec(
    name="search_chats",
    desc=(
        "Search past gptme conversation logs for a string and return the matching "
        "excerpts, to recall earlier work."
    ),
    execute=execute_search_chats,
    parameters=[
        Parameter(
            name="query",
            type="string",
            description="Text to search for.",
            required=True,
        ),
        Parameter(
            name="max_results",
            type="integer",
            description=f"Conversations to show (default 5, max {HARD_MAX_RESULTS}).",
        ),
    ],
)

AGENT_TOOLS: dict[str, ToolSpec] = {
    t.name: t for t in (ask_model_tool, search_chats_tool)
}
