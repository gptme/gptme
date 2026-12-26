"""Stuck-loop detection for the core ``stuck_detect`` ``STEP_PRE`` hook.

Turn fingerprints and tool-result digests, timing normalization, repeat counting
and the nudge/escalation logic live here. The hook is registered by
``gptme.hooks.init_hooks``; ``gptme.tools.complete`` re-exports the names it
historically defined for import compatibility.

Helpers shared with the completion tool (episode boundaries, nudge provenance,
env parsing, ``SessionCompleteException``) stay in ``gptme.tools.complete`` and
are imported lazily, since that module imports this one.
"""

import hashlib
import json
import logging
import re
from collections.abc import Generator
from typing import TYPE_CHECKING, Any

from ..hooks import StopPropagation
from ..message import Message
from .base import ToolUse

if TYPE_CHECKING:
    from ..logmanager import LogManager

# Preserve logging filters and consumers from before the module extraction.
logger = logging.getLogger("gptme.tools.complete")

# Marker text of the stuck-loop nudge; see ``stuck_detect_hook``.
STUCK_MARKER = "appear stuck"


def _turn_fingerprint(msg: "Message") -> tuple | None:
    """Fingerprint an assistant turn's tool uses for stuck detection.

    Returns a sorted, order-independent multiset of (tool, args, body, kwargs)
    for all tool uses in the message, or None if the message has no tool uses.
    Two turns with identical fingerprints reissue exactly the same action(s); a
    different file, arg, body or native-call argument produces a different
    fingerprint and resets the count. Native (``@tool(call_id): {...}``) calls
    carry their arguments in ``kwargs`` with no args/body, so kwargs must count;
    the per-call ``call_id`` must not.
    """
    uses = list(ToolUse.iter_from_content(msg.content))
    if not uses:
        return None
    return tuple(
        sorted(
            (
                u.tool or "",
                tuple(u.args or ()),
                (u.content or "").strip(),
                json.dumps(u.kwargs, sort_keys=True, default=str) if u.kwargs else "",
            )
            for u in uses
        )
    )


def _episode_turn_keys(episode: "list[Message]") -> list[tuple | None]:
    """Stuck-detection key for each message of *episode* (None for non-assistant).

    An assistant turn's key is its call fingerprint plus a digest of the tool
    results that follow it (system messages up to the next non-system message).
    Repeating a call whose output keeps changing is progress (polling
    ``sleep 60; gh pr checks N``, tailing a build log), not a stuck loop; only
    an identical call with an identical result counts as a repeat.
    """
    keys: list[tuple | None] = [None] * len(episode)
    for i, msg in enumerate(episode):
        if msg.role != "assistant":
            continue
        fp = _turn_fingerprint(msg)
        if fp is None:
            continue
        window = []
        for nxt in episode[i + 1 :]:
            if nxt.role != "system":
                break
            window.append(nxt)
        # Digest only the calls' own output. Hook notices (token/time awareness)
        # change every turn and would hide a rerun-the-same-failing-test loop.
        # Logs without call provenance (older sessions) digest the whole window.
        owned = [m for m in window if _is_call_output(m)] or window
        results = [
            _VOLATILE_RE.sub(
                lambda m: m[1] + "<t>",
                _DURATION_RE.sub(lambda m: m[1] + "<t>", m.content or ""),
            )
            for m in owned
        ]
        digest = hashlib.sha256("\x00".join(results).encode()).hexdigest()
        keys[i] = (fp, digest)
    return keys


# Clock-shaped values can be result data (watermarks or live elapsed columns).
# Normalize only explicitly labelled timings and pytest's redundant long-run
# duration after the seconds value was normalized. Preserve ambiguous timestamps,
# including log prefixes: missing a loop is safer than terminating real progress.
_VOLATILE_RE = re.compile(
    r"((?<!\S)timing: |\bin <t> \()(?:"
    r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?"
    r"|\d{1,2}:\d{2}:\d{2}(?:\.\d+)?"
    r")(?=$|[\s,;)\]])"
)
# Only identifiable run timings are volatile. An unlabelled elapsed-time column
# (e.g. gh run list's 3m12s) is evidence that a running job is still progressing.
_DURATION_RE = re.compile(
    r"((?<!\S)timing: |^[ \t]*(?:real|user|sys)\t+"
    r"|^[ \t]*(?:=+ )?(?:no tests ran|"
    r"\d+ (?:failed|passed|skipped|error|errors|deselected|xfailed|xpassed)"
    r"(?:, \d+ \w+)*) in "
    r"|^[ \t]*--- (?:FAIL|PASS|SKIP): [^\n]+ \("
    r"|^(?:FAIL|ok)[ \t]+\S+[ \t]+)"
    r"(?:\d+m)?\d+(?:\.\d+)?[ \t]?(?:ms|s)(?=$|[\s,;)])",
    re.MULTILINE,
)


def _is_call_output(m: "Message") -> bool:
    """Whether *m* is a tool call's own result rather than a hook message.

    ``ToolUse.execute`` stamps ``metadata["tool_call"]`` (and native calls'
    ``call_id``) on the call's own output only.
    """
    return bool(m.call_id) or "tool_call" in (m.metadata or {})


def _is_stuck_nudge(m: "Message") -> bool:
    """Whether *m* is a stuck-loop nudge this hook injected (trusted provenance).

    A real user message that merely quotes the marker text is not a nudge: it
    ends the episode instead (see :func:`current_episode`).
    """
    from .complete import _is_harness_user_message  # fmt: skip

    return (
        m.role == "user"
        and _is_harness_user_message(m)
        and STUCK_MARKER in (m.content or "")
    )


# Module-level regex constants for _classify_stuck_reason.
_PERM_RE = re.compile(
    r"[Pp]ermission denied"
    r"|[Aa]ccess denied"
    r"|[Oo]peration not permitted"
    r"|EACCES"
    r"|[Nn]ot (?:allowed|authorized|permitted)"
    r"|[Uu]nauthorized",
)
# An error *line* ("ValueError: bad input", "Error: remote rejected"), not an
# exception name quoted in a successful result: a `cat` of source with
# `raise ValueError(...)` or a grep hit on `except KeyError:` is not a failure.
# Neither is an indented `ValueError: If x is empty.` from a docstring's "Raises:".
# The line may start with pytest's "E" marker, Java's "Caused by:", or the
# backtick the shell tool puts around one-line output.
_ERR_RE = re.compile(
    r"Traceback \(most recent call"
    r"|(?m:^(?:E[ \t]+|`|Caused by: )?[\w.]*(?:Error|Exception):(?:[ \t]|$))"
    r"|(?m:^Exception in thread )"
    r"|(?m:^FAILED \S+::)"
    r"|exit (?:code|status)[:\s]+[1-9]"
    r"|returncode[=\s]+[1-9]"
    r"|Error executing tool"
    r"|[Cc]ommand not found"
    r"|[Nn]o such file or directory"
    r"|[Nn]o module named",
)
_EMPTY_RE = re.compile(
    r"[Nn]o (?:output|results?|matches?|files?) found"
    r"|0 (?:results?|matches?|files?)"
    r"|[Nn]othing (?:found|returned)",
)


def _classify_stuck_reason(
    messages: list["Message"],
) -> tuple[str, str]:
    """Classify why the agent is stuck by inspecting tool result messages.

    Collects system messages (tool results) after the last assistant turn
    and looks for recognizable failure signals.

    Returns ``(classification, evidence)`` where classification is one of:
    - ``"tool-error"``       — non-zero exit, traceback, or error message
    - ``"empty-result"``     — tool produced no output or reported no matches
    - ``"permission-denied"``— access/auth/permission failure
    - ``"unknown"``          — no recognizable signal found
    """
    # Gather tool-result (system) messages since the last assistant turn.
    result_texts: list[str] = []
    for msg in reversed(messages):
        if msg.role == "assistant":
            break
        if msg.role == "system":
            result_texts.append(msg.content or "")

    if not result_texts:
        # No tool results between turns — absence of evidence is not classifiable.
        return "unknown", ""

    combined = "\n".join(result_texts)

    # Permission-denied (check first — more specific than generic errors).
    m = _PERM_RE.search(combined)
    if m:
        snippet = combined[max(0, m.start() - 20) : m.end() + 60].strip()
        return "permission-denied", snippet[:120]

    # Tool error — exit codes, tracebacks, error/exception text.
    m = _ERR_RE.search(combined)
    if m:
        snippet = combined[max(0, m.start() - 10) : m.end() + 80].strip()
        return "tool-error", snippet[:120]

    # Empty result — tool ran but produced nothing useful.
    if not combined.strip() or len(combined.strip()) < 5:
        return "empty-result", "(no output)"

    m = _EMPTY_RE.search(combined)
    if m:
        evidence = m.group(0).strip() or "(empty output)"
        return "empty-result", evidence[:80]

    return "unknown", ""


def stuck_detect_hook(
    manager: "LogManager",
    interactive: bool | None = None,
    prompt_queue: Any = None,
    no_confirm: bool = False,
) -> Generator[Message | StopPropagation, None, None]:
    """Detect a stuck agent that keeps issuing the same tool call(s).

    Unlike ``auto_reply_hook`` (which only acts when the last assistant message
    has *no* tool uses), this hook fires when the agent *does* emit tool uses but
    keeps repeating an identical action without progress — a silent failing loop
    that would otherwise run until the budget or session timeout is hit.

    Registered by ``init_hooks`` as the core ``stuck_detect`` ``STEP_PRE`` hook,
    not through the optional ``complete`` tool, so interactive sessions (which
    never load ``complete``) are covered too. ``STEP_PRE`` runs before every step
    of a turn; ``LOOP_CONTINUE`` only runs after a turn has ended without a
    runnable tool call, so it never saw an in-turn loop of identical calls.
    Yields a system nudge when stuck; in non-interactive mode, raises
    SessionCompleteException after repeated escalations.

    In interactive mode (e.g. gptme.ai web sessions) the nudge fires normally
    but the session is never force-exited — the human can break the loop.
    ``interactive`` is resolved from the conversation's chat config when the
    trigger does not pass it (``STEP_PRE`` does not).

    Only the current episode counts: a real user message starts a new one,
    while harness nudges (including this hook's own) stay inside it.

    See gptme/gptme#2725, gptme/gptme#3459, and the design note in Bob's workspace.
    """
    from .complete import (  # fmt: skip
        SessionCompleteException,
        _effective_chat,
        _env_flag,
        _env_int,
        _nudge_metadata,
        current_episode,
    )

    if not _env_flag("GPTME_STUCK_DETECT", "1"):
        return

    # Skip if there are queued prompts (mirrors auto_reply_hook).
    if prompt_queue:
        return

    repeat_threshold = _env_int("GPTME_STUCK_REPEAT_THRESHOLD", 3)
    escalate_max = _env_int("GPTME_STUCK_ESCALATE_MAX", 2)
    if repeat_threshold < 2:
        return  # detection disabled by config

    # Fingerprint the most recent consecutive run of assistant turns since the
    # last real user message (a human reply is new authority, not a repeat).
    episode = current_episode(manager.log.messages)
    turn_keys = _episode_turn_keys(episode)
    assistant_idx = [
        i for i in range(len(episode) - 1, -1, -1) if episode[i].role == "assistant"
    ]
    if len(assistant_idx) < repeat_threshold:
        return

    latest_key = turn_keys[assistant_idx[0]]
    if latest_key is None:
        return  # no tool uses → auto_reply_hook's concern, not ours
    latest_fp = latest_key[0]
    if any(fp[0] == "complete" for fp in latest_fp):
        # GENERATION_PRE owns completion verification and its retry budget.
        # A user-role nudge here would hide the completion call from that hook.
        return

    repeats = 1
    for i in assistant_idx[1:]:
        if turn_keys[i] == latest_key:
            repeats += 1
        else:
            break
    if repeats < repeat_threshold:
        return

    # Count how many times we've already escalated this stuck run (walk back over
    # injected stuck markers, stopping at the first non-matching assistant turn).
    escalation_count = 0
    for i in range(len(episode) - 1, -1, -1):
        msg = episode[i]
        if _is_stuck_nudge(msg):
            escalation_count += 1
        elif msg.role == "assistant":
            if turn_keys[i] != latest_key:
                break
        elif msg.role == "system":
            continue  # skip tool results — always present between turns in real sessions
        else:
            break

    # Collect all unique tool names from the repeated fingerprint (multi-tool turns
    # would show only the first alphabetically if we used latest_fp[0][0]).
    repeated_tools = sorted({fp[0] for fp in latest_fp}) if latest_fp else ["?"]
    repeated_tool_str = "/".join(repeated_tools)

    if escalation_count >= escalate_max:
        if interactive is None:
            # Same rule as block_budget_hook: no chat config means headless.
            chat = _effective_chat(manager)
            interactive = chat is not None and bool(chat.interactive)
        if interactive:
            # In interactive mode (e.g. web sessions), don't force-exit — the
            # user can break the loop by stopping generation or replying.
            return
        logger.warning(
            "Stuck loop not broken after %d escalations (repeated `%s`). Exiting.",
            escalate_max,
            repeated_tool_str,
        )
        raise SessionCompleteException(
            f"Stuck loop not broken after {escalate_max} escalations"
        )

    # Classify the root cause (always on; disable everything with GPTME_STUCK_DETECT=0).
    classification, evidence = _classify_stuck_reason(manager.log.messages)

    logger.warning(
        "Stuck detected: `%s` repeated %d times without progress (rca=%s). Nudging.",
        repeated_tool_str,
        repeats,
        classification,
        extra={
            "tool": repeated_tool_str,
            "classification": classification,
            "evidence": evidence,
        },
    )

    if classification != "unknown":
        rca_hint = f" Likely cause: {classification}"
        if evidence:
            # Sanitize evidence before embedding in the <system> XML tag to prevent
            # tool output containing </system> from prematurely closing the tag.
            safe_evidence = evidence.replace("<", "[").replace(">", "]")
            rca_hint += f" — {safe_evidence}"
        rca_hint += "."
    else:
        rca_hint = ""

    from . import has_tool  # fmt: skip

    blocked_hint = (
        "use the `complete` tool if you are genuinely blocked"
        if has_tool("complete")
        else "stop and explain what is blocking you"
    )
    yield Message(
        "user",
        (
            f"<system>You appear stuck: the same tool call (`{repeated_tool_str}`) was "
            f"repeated {repeats} times without progress.{rca_hint} Try a different "
            f"approach, fix the underlying error, or {blocked_hint}.</system>"
        ),
        quiet=False,
        metadata=_nudge_metadata(),
    )
