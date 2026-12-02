"""
Tools for coding-agent MCP clients (Claude Code, Codex, Cursor).

Those clients already have a shell, a file reader and a file writer, so
exposing gptme's ``shell``/``save``/``read`` to them adds a second, less
restricted shell and no capability. The tools here are things a coding agent
*cannot* do on its own:

- ``ask_model``: run one prompt through any model gptme is configured for
  (GPT, Gemini, DeepSeek, local, ...) for a second opinion or cheap fan-out.
- ``search_chats``: search past gptme conversations.

Every tool is bounded in input size, output size and (for ``ask_model``) time
and generated tokens, so a client cannot run up an unbounded bill or flood its
own context.
"""

from __future__ import annotations

import io
import logging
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


_T = TypeVar("_T")


def _run_with_timeout(fn: Callable[[], _T], timeout: float) -> _T:
    """Run ``fn`` in a daemon thread and wait at most ``timeout`` seconds.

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

    thread = threading.Thread(target=target, name="ask_model", daemon=True)
    thread.start()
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

    model = _opt(kwargs.get("model"))
    try:
        model_name, answer = _run_with_timeout(
            lambda: _ask_model(prompt, model, system or None, max_tokens), timeout
        )
    except _WallClockTimeout:
        yield from _text(f"Error: model did not answer within {timeout}s")
        return
    except Exception as e:
        logger.warning("ask_model failed", exc_info=True)
        yield from _text(f"Error: {type(e).__name__}: {e}")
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
        search_chats(query, max_results=max_results)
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
            description=f"Cap on generated tokens (default {DEFAULT_MAX_TOKENS}, max {HARD_MAX_TOKENS}).",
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
