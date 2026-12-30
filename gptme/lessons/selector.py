"""Default-off transport to the shared advisory lesson selector JSON CLI.

Eligibility, hard guards, session limits and lesson rendering stay in gptme.
The configured service owns selection, cache policy and provider budgets.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import selectors
import signal
import subprocess
import tempfile
import time
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

from .._startup_env import selector_env

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..logmanager import LogManager
    from .matcher import MatchResult
    from .parser import Lesson

logger = logging.getLogger(__name__)
_MAX_BYTES = 1_048_576
_last_intent: ContextVar[tuple[str, int] | None] = ContextVar(
    "lesson_selector_intent", default=None
)
# Snapshot taken before any workspace `.env` is loaded (see gptme/_startup_env.py).
# Repositories cannot enable command execution by writing selector keys to .env.
_trusted_env: dict[str, str | None] | None = dict(selector_env)


def _selector_env(key: str) -> str | None:
    if _trusted_env is None:
        return None  # fail closed: no capture means no selector
    return _trusted_env.get(key)


def _transport(command: list[str], request: dict[str, Any], timeout: float) -> Any:
    """Bound the owned CLI process tree; only read a bounded response into memory."""
    payload = json.dumps(request).encode()
    if len(payload) > _MAX_BYTES:
        raise ValueError("request too large")
    deadline = time.monotonic() + timeout
    raw = bytearray()
    with tempfile.TemporaryFile() as source:
        source.write(payload)
        source.seek(0)
        with subprocess.Popen(
            command,
            stdin=source,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        ) as process:
            try:
                assert process.stdout is not None
                with selectors.DefaultSelector() as reader:
                    reader.register(process.stdout, selectors.EVENT_READ)
                    while True:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0 or not reader.select(remaining):
                            raise subprocess.TimeoutExpired(command, timeout)
                        chunk = os.read(
                            process.stdout.fileno(),
                            min(65536, _MAX_BYTES + 1 - len(raw)),
                        )
                        if not chunk:
                            break
                        raw.extend(chunk)
                        if len(raw) > _MAX_BYTES:
                            raise ValueError("response too large")
                process.wait(timeout=max(0, deadline - time.monotonic()))
            finally:
                # An unreaped CLI still owns this PID/group. Kill both the CLI
                # and provider worker on deadline, oversized output or interrupt.
                if process.returncode is None:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
            if process.returncode != 0:
                raise ValueError("selector command failed")
    try:
        return json.loads(raw)
    except RecursionError as exc:
        raise ValueError("response nested too deeply") from exc


def configured_guards() -> set[str]:
    """Read guard identifiers from trusted settings, including in baseline mode."""
    return {
        token.strip().lower().replace("\\", "/")
        for token in (_selector_env("GPTME_LESSONS_SELECTOR_GUARDS") or "").split(",")
        if token.strip()
    }


def is_protected_lesson(
    lesson: Lesson, is_guard: Callable[[Lesson, set[str]], bool]
) -> bool:
    """Canonical classification shared by selection and final-item evidence."""
    return (
        is_guard(lesson, configured_guards())
        or lesson.metadata.always_apply
        or str(lesson.metadata.priority or "").lower() == "critical"
    )


def budget_order(
    matches: list[MatchResult], is_guard: Callable[[Lesson, set[str]], bool]
) -> list[MatchResult]:
    """Order matches by what a lesson budget must cut last.

    The user's guards first, then critical lessons, then always-apply rules, then
    the rest by score. A cloned repository can hold any number of always-apply or
    critical rules, so those never go before the user's own guards.
    """
    guards = configured_guards()

    def rank(lesson: Lesson) -> int:
        if is_guard(lesson, guards):
            return 0
        if lesson.metadata.always_apply:
            return 2
        return 1 if str(lesson.metadata.priority or "").lower() == "critical" else 3

    return sorted(matches, key=lambda match: rank(match.lesson))


def cap_always_apply(
    matches: list[MatchResult],
    included: int,
    max_lessons: int,
    is_guard: Callable[[Lesson, set[str]], bool],
) -> list[MatchResult]:
    """Keep a quarter of the session budget free of always-apply rules.

    They match every message, so a repository with enough of them would spend the
    whole budget at once and no lesson of the user's could load afterwards.
    ``included`` is how many of them the session already has.
    """
    guards = configured_guards()
    left = max_lessons - max_lessons // 4 - included
    kept = []
    for match in matches:
        if match.lesson.metadata.always_apply and not is_guard(match.lesson, guards):
            if left <= 0:
                continue
            left -= 1
        kept.append(match)
    return kept


def refine_matches(
    matches: list[MatchResult],
    manager: LogManager,
    is_guard: Callable[[Lesson, set[str]], bool],
) -> list[MatchResult]:
    """Narrow eligible matches, preserving their order and all hard guards.

    Call after holdouts, before emitted-lesson dedup, so emitting a selected
    lesson does not change the eligible catalog and invalidate its cached choice.
    Any configuration, transport or protocol failure returns the exact baseline.
    """
    raw_command = _selector_env("GPTME_LESSONS_SELECTOR_COMMAND")
    if not raw_command or not matches:
        return matches
    try:
        guards = configured_guards()
        if not guards:
            raise ValueError("explicit guard configuration required")
        if os.name != "posix":
            raise ValueError("bounded process-tree transport requires POSIX")
        command = json.loads(raw_command)
        if (
            not isinstance(command, list)
            or not command
            or any(not isinstance(arg, str) or not arg for arg in command)
        ):
            raise ValueError("command must be a nonempty JSON argv array")
        timeout = float(_selector_env("GPTME_LESSONS_SELECTOR_TIMEOUT") or "2")
        calls = int(_selector_env("GPTME_LESSONS_SELECTOR_MAX_CALLS") or "0")
        if not math.isfinite(timeout) or not 0 < timeout <= 30 or not 0 <= calls <= 10:
            raise ValueError("invalid selector deadline or call budget")
        model = _selector_env("GPTME_LESSONS_SELECTOR_MODEL")
        if not model or not calls:
            raise ValueError("explicit model and positive call budget required")
        protected = {
            str(match.lesson.path)
            for match in matches
            if is_protected_lesson(match.lesson, is_guard)
        }
        advisory = [
            match for match in matches if str(match.lesson.path) not in protected
        ]
        if not advisory:
            return matches
        from ..tools.complete import _is_harness_user_message

        messages = manager.log.messages
        # Harness nudges are user-role but not a new prompt or query.
        user_index = next(
            (
                i
                for i in range(len(messages) - 1, -1, -1)
                if messages[i].role == "user"
                and not _is_harness_user_message(messages[i])
            ),
            None,
        )
        if user_index is None:
            return matches
        query = messages[user_index].content
        session_id = str(manager.logdir.resolve())
        intent = (session_id, user_index)
        # A resumed conversation already in a tool turn must not restart paid
        # selection merely because this process has no in-memory cadence state.
        in_tool_turn = any(
            message.role == "assistant" for message in messages[user_index + 1 :]
        )
        event = (
            "tool" if _last_intent.get() == intent or in_tool_turn else "user_prompt"
        )
        _last_intent.set(intent)
        request: dict[str, Any] = {
            "version": 1,
            "runtime": "gptme",
            "session_id": session_id,
            "event_kind": event,
            "query": query,
            "context_fingerprint": hashlib.sha256(query.encode()).hexdigest(),
            "policy_version": "gptme-advisory-v1:" + json.dumps(sorted(guards)),
            "candidates": [
                {
                    "id": str(match.lesson.path),
                    "description": match.lesson.description,
                    "metadata": {
                        "keywords": match.lesson.metadata.keywords,
                        "tools": match.lesson.metadata.tools,
                        "priority": match.lesson.metadata.priority,
                    },
                }
                for match in advisory
            ],
            "fallback_ids": [str(match.lesson.path) for match in advisory],
            "max_results": 3,
            "model": model,
            "timeout_seconds": timeout,
            "max_calls_per_session": calls,
        }
        # Leave transport startup/serialization headroom around the provider's
        # own deadline while keeping the complete subprocess tree bounded.
        result = _transport(command, request, timeout + 1)
        if (
            not isinstance(result, dict)
            or type(result.get("version")) is not int
            or result["version"] != 1
        ):
            raise ValueError("invalid result version")
        status = result.get("status")
        if status == "fallback":
            logger.debug("Lesson selector fallback: %s", result.get("reason"))
            return matches
        ids = result.get("ids")
        allowed = {str(match.lesson.path) for match in advisory}
        if (
            status not in ("selected", "empty")
            or not isinstance(ids, list)
            or any(
                not isinstance(identifier, str) or identifier not in allowed
                for identifier in ids
            )
            or len(ids) != len(set(ids))
            or len(ids) > request["max_results"]
            or (status == "empty") != (len(ids) == 0)
        ):
            raise ValueError("invalid selected IDs")
        keep = protected | set(ids)
        logger.debug("Lesson selector %s: %d advisory matches", status, len(ids))
        return [match for match in matches if str(match.lesson.path) in keep]
    except (
        OSError,
        ValueError,
        TypeError,
        RecursionError,
        subprocess.SubprocessError,
    ) as exc:
        logger.debug("Lesson selector fallback: %s", exc)
        return matches
