"""Classify fatal CLI errors and record them in the conversation log."""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import time
import traceback
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from io import FileIO
from pathlib import Path
from typing import TYPE_CHECKING, Any

import click

from ..dirs import LogsDirError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

logger = logging.getLogger(__name__)

# Exit codes for non-interactive fatal failures (documented in docs/cli.rst).
# These mirror POSIX sysexits.h conventions where applicable.
EXIT_RATE_LIMIT = 75  # EX_TEMPFAIL — quota exhausted, retry later
EXIT_AUTH_ERROR = 76  # EX_PROTOCOL — credential / permission problem
EXIT_MODEL_UNAVAIL = 77  # EX_NOPERM   — model/service not reachable


class ReportLogsDirError(click.Command):
    """Report a logs directory that cannot be created as one error line."""

    def invoke(self, ctx: click.Context) -> Any:
        try:
            return super().invoke(ctx)
        except LogsDirError as e:
            raise click.ClickException(str(e)) from e


def _is_conversation_lock_error(e: BaseException) -> bool:
    """True when another gptme instance holds the conversation lock.

    Resume would retry the same locked chat, so the goodbye hint is bogus.
    """
    msg = str(e).lower()
    return "another gptme instance" in msg and "is using" in msg


def _is_bare_socks_proxy(name: str, value: str) -> bool:
    return name.lower() in ("all_proxy", "http_proxy", "https_proxy") and (
        value.lower().startswith("socks://")
    )


def _format_fatal_error(e: BaseException) -> str:
    """Message text for a fatal error, without KeyError's repr-style quoting."""
    if isinstance(e, KeyError) and len(e.args) == 1 and isinstance(e.args[0], str):
        return e.args[0]
    if str(e).startswith("Unknown scheme for proxy URL"):
        # GNOME sets socks://, which httpx rejects without naming the variable.
        # Name it, but never print its value: proxy URLs can carry a password.
        names = [n for n, v in os.environ.items() if _is_bare_socks_proxy(n, v)]
        if names:
            return (
                f"Unsupported proxy scheme socks:// in {', '.join(sorted(names))}. "
                "Use socks5:// instead."
            )
    from ..llm.credential_errors import describe_provider_failure

    return describe_provider_failure(e)


def _is_users_to_fix(e: BaseException) -> bool:
    """A failed request that the user's key, account, model or address explains."""
    from ..llm.credential_errors import _status_code, describe_unsendable_request
    from ..llm.recovery import describe_connection_failure

    if not getattr(e, "_gptme_from_llm_reply", False):
        return False
    return _status_code(e) in (401, 402, 403, 404, 429) or bool(
        describe_connection_failure(e) or describe_unsendable_request(e)
    )


def _missing_model_hint(e: BaseException) -> str | None:
    """What to do when the provider says that it doesn't have the model.

    Providers retire models, and one that ``/account setup`` saved months ago
    is not a choice the user remembers making.
    """
    from ..config import config_path, get_config, get_default_model_source
    from ..llm.models import RECOMMENDED_MODELS, get_default_model

    model = get_default_model()
    if model is None or not _has_http_status_code(e, str(e), (404,)):
        return None
    # The provider gets the name without a pinned host (``model@host``).
    name = model.model.split("@", 1)[0]
    # A 404 that doesn't name the model is about something else, like the URL
    # or a longer name (gpt-4o-mini, not gpt-4o). A full stop may end a sentence.
    if not re.search(rf"(?<![\w.-]){re.escape(name)}(?![\w-]|[.:]\w)", str(e)):
        return None

    hint = f"{model.provider} may have retired {name}, or your account can't use it."
    recommended = RECOMMENDED_MODELS.get(model.provider)
    if recommended and recommended != name:
        hint += f" Try: gptme -m {model.provider}/{recommended}"
    else:
        hint += " Choose another one with: gptme -m <provider>/<model>"
    config = get_config()
    saved = config.user.models.default or config.get_env("MODEL")
    if saved == model.full and get_default_model_source() == "config.toml":
        hint += f"\nIt is saved as your default model in {config_path}"
    return hint


@contextmanager
def _ends_gptme_on_error(
    clean_up: Callable[[], None], *, verbose: bool
) -> Iterator[None]:
    """Report an error before the chat has started, e.g. a sign-in that failed."""
    try:
        yield
    except BaseException as e:
        clean_up()
        if isinstance(e, click.ClickException | EOFError) or not isinstance(
            e, Exception
        ):
            raise  # Click reports these, Ctrl+C and Ctrl+D too
        _log_fatal_error(e, verbose=verbose)
        sys.exit(1)


def _log_fatal_error(e: BaseException, *, verbose: bool) -> None:
    """Log a fatal error, with where in gptme it was raised."""
    from ..init import NoProviderError

    if isinstance(e, NoProviderError) and not verbose:
        # A new user's first run, not a crash: only say what to do next.
        logger.error(str(e))
        return
    if not verbose and _is_users_to_fix(e):
        # A rejected key or a mistyped model is not a crash in gptme.
        logger.error(_format_fatal_error(e))
        return

    logger.error("Fatal error occurred")
    hint = _missing_model_hint(e)
    if verbose:
        logger.error(e, exc_info=e)
    else:
        logger.error(_format_fatal_error(e))
    if hint:
        logger.error(hint)
    if hint or verbose:
        return
    # Last call site in gptme code, for context
    gptme_dir = Path(__file__).parent.parent.resolve()
    gptme_frames = [
        frame
        for frame in traceback.extract_tb(e.__traceback__)
        if Path(frame.filename).is_relative_to(gptme_dir)
    ]
    if gptme_frames:
        last_frame = gptme_frames[-1]
        logger.error(
            f"  at {last_frame.filename}:{last_frame.lineno} in {last_frame.name}"
        )


def _has_http_status_code(e: BaseException, emsg: str, codes: tuple[int, ...]) -> bool:
    """Return True if ``e`` carries one of ``codes`` as an HTTP status code.

    Checks structured ``status_code`` / ``response.status_code`` attributes
    first, then falls back to standalone status-code tokens in ``emsg`` so
    bare substrings inside longer numbers (e.g. ``PID 14032``, ``140352 tokens``,
    ``4013 ms``) or non-status quantities do not misfire.
    """
    status = getattr(e, "status_code", None)
    if status is None:
        status = getattr(getattr(e, "response", None), "status_code", None)
    if isinstance(status, int) and not isinstance(status, bool):
        return status in codes

    code_alt = "|".join(str(c) for c in codes)
    for match in re.finditer(rf"(?<![\w.])(?:{code_alt})(?![\w]|\.\d)", emsg):
        before = emsg[: match.start()]
        after = emsg[match.end() :]
        # Path segments, ``host:503``, ``file.py:404`` and ``1,404`` are not
        # statuses; a compact ``"status":403`` or ``code:401`` is.
        if before.endswith(("/", "\\", ",")) or (
            before.endswith(":")
            and not re.search(
                r"(?:status|code|http|error)[\"']?:$", before, re.IGNORECASE
            )
        ):
            continue
        if re.search(
            r"\b(?:pid|port|line|char|column)\s*[:=#]?\s*$", before, re.IGNORECASE
        ):
            continue
        if re.match(r"\s*(?:tokens?|ms|sec(?:ond)?s?|bytes?)\b", after, re.IGNORECASE):
            continue
        return True
    return False


def _classify_fatal_error(e: BaseException) -> tuple[str, int]:
    """Classify a fatal exception into (error_class, exit_code).

    Returns a string class name and an exit code.  The default for
    unclassified exceptions is ("generic", 1) to preserve the existing
    behaviour.
    """
    if _is_conversation_lock_error(e):
        return "generic", 1

    etype = type(e).__name__
    emsg = str(e)
    emsg_lower = emsg.lower()

    # Rate-limit / quota exhausted — temporary, retry later (exit 75)
    if etype == "RateLimitError" or (
        _has_http_status_code(e, emsg, (429,))
        and (
            "rate" in emsg_lower
            or "usage_limit_reached" in emsg_lower
            or "quota" in emsg_lower
            or "too many requests" in emsg_lower
        )
    ):
        return "rate_limit", EXIT_RATE_LIMIT

    # Authentication / permission denied — needs credential update (exit 76)
    if etype in (
        "AuthenticationError",
        "PermissionDeniedError",
        "GptmeAuthError",
    ) or _has_http_status_code(e, emsg, (401, 403)):
        return "auth_error", EXIT_AUTH_ERROR

    # Model / service unavailable — 404 or 503 response (exit 77).
    # SDK-native: NotFoundError (404) and ServiceUnavailableError (503) match by type
    # name.  InternalServerError covers HTTP 500/502/504 — those are generic server
    # errors, not a predictable availability failure, so they fall through to exit 1.
    if (
        etype in ("NotFoundError", "ServiceUnavailableError")
        or _has_http_status_code(e, emsg, (404, 503))
        or "model_unavailable" in emsg_lower
    ):
        return "model_unavailable", EXIT_MODEL_UNAVAIL

    return "generic", 1


_ERROR_LOG_LIFECYCLE_LOCK_TIMEOUT = 0.5
_ERROR_LOG_LIFECYCLE_LOCK_POLL_INTERVAL = 0.01


def _enter_lifecycle_lock_briefly(
    stack: ExitStack,
    logdir: Path,
    *,
    timeout: float = _ERROR_LOG_LIFECYCLE_LOCK_TIMEOUT,
    poll_interval: float = _ERROR_LOG_LIFECYCLE_LOCK_POLL_INTERVAL,
) -> None:
    """Enter ``conversation_lifecycle_lock(logdir, blocking=False)`` with brief retries.

    Short-lived holders such as ``gptme chats send`` (prompt queue writes)
    momentarily hold the lifecycle gate without owning the conversation.
    """
    import errno

    from ..logmanager.locking import conversation_lifecycle_lock

    deadline = time.monotonic() + timeout
    while True:
        try:
            stack.enter_context(conversation_lifecycle_lock(logdir, blocking=False))
            return
        except OSError as exc:
            retryable = isinstance(
                exc, (BlockingIOError, PermissionError)
            ) or exc.errno in (
                errno.EACCES,
                errno.EAGAIN,
                errno.EWOULDBLOCK,
                errno.EDEADLK,
            )
            remaining = deadline - time.monotonic()
            if not retryable or remaining <= 0:
                raise
            time.sleep(min(poll_interval, remaining))


def _write_terminal_error_to_log(
    logdir: Path, error_class: str, exit_code: int, message: str
) -> None:
    """Append a terminal error system message to the conversation log.

    This gives machine-readable evidence of the failure in the same
    ``conversation.jsonl`` that callers inspect for assistant output, instead
    of silently ending the log at the user prompt.

    Refuses to append when another process holds ``logdir/.lock`` or is
    currently starting up / cleaning up ``logdir``. Retries briefly when the
    short-lived lifecycle gate is busy (e.g. during a concurrent ``gptme chats
    send`` prompt-queue write) before re-checking conversation ownership.
    """
    from ..logmanager import manager as logmanager_mod

    if not logdir.is_dir():
        return
    event = {
        "role": "system",
        "content": f"error: {error_class}\n{message}",
        "timestamp": datetime.now(tz=timezone.utc).isoformat(),
        "metadata": {
            "error": True,
            "error_class": error_class,
            "exit_code": exit_code,
        },
    }
    log_file = logdir / "conversation.jsonl"
    lockfile = logdir / ".lock"
    try:
        with ExitStack() as stack:
            _enter_lifecycle_lock_briefly(stack, logdir)
            if not logdir.is_dir():
                return
            lock_fd: FileIO | None = None
            try:
                if lockfile.exists():
                    lock_key = lockfile.resolve()
                    with logmanager_mod._windows_lock_owners_guard:
                        owned_by_self = lock_key in logmanager_mod._windows_lock_owners
                    if not owned_by_self:
                        candidate_fd: FileIO | None = None
                        try:
                            candidate_fd = FileIO(lockfile, "r+")
                            candidate_fd.seek(0)
                            logmanager_mod.LogManager._platform_lock(candidate_fd)
                            lock_fd = candidate_fd
                        except OSError:
                            if candidate_fd is not None:
                                candidate_fd.close()
                            # Another holder has the lock. In-process owners were
                            # handled above; never trust the PID text in .lock to
                            # identify us (containers sharing a logs dir can both
                            # be PID 1).
                            return
                with open(log_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(event) + "\n")
            finally:
                if lock_fd is not None:
                    try:
                        logmanager_mod.LogManager._platform_unlock(lock_fd)
                    except (OSError, ValueError):
                        pass
                    lock_fd.close()
    except OSError:
        pass  # best-effort — don't mask the original failure
