"""Delegation mode: a harness policy that pushes the model to use subagents.

``--delegate [N]`` (or ``GPTME_DELEGATE=N``) adds a system-prompt section that
steers the model to fan independent workstreams out to subagents, at most
``N`` at a time, and to have a fresh-context reviewer subagent inspect the
artifacts before calling ``complete``. It also caps subagent concurrency at
``N`` as a fallback after ``GPTME_SUBAGENT_MAX_CONCURRENT`` and the project's
``[subagent] max_concurrent``, so a pinned project limit still wins.

This is a harness policy, not an effort level: it works for every provider.
Without a push, models rarely delegate on their own; a GPT-6.3 Astra run in
gptme spent 83 minutes and spawned no subagents (gptme/gptme#6417).

Scale guard: ``N`` is clamped to what host memory allows
(``MEMORY_PER_AGENT``), so a fan-out cannot drive a laptop into swap.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

DELEGATE_ENV = "GPTME_DELEGATE"
MAX_CONCURRENT_ENV = "GPTME_SUBAGENT_MAX_CONCURRENT"
# Prefix that identifies the delegation system-prompt section in a log.
DELEGATION_HEADER = "# Delegation mode"
# Metadata key used to (re-)apply the section on resume without content sniffing.
DELEGATION_RESUME_KEY = "delegate"
DEFAULT_DELEGATE = 3
MAX_DELEGATE = 16
# Rough peak memory of one running subagent (a gptme process with its own
# context, tools and shell). Conservative on purpose.
MEMORY_PER_AGENT = 2 * 1024**3


def parse_delegate(value: str) -> int:
    """Parse the concurrency cap. Raises ValueError unless 1..MAX_DELEGATE."""
    try:
        n = int(value.strip())
    except ValueError:
        raise ValueError(f"invalid delegate cap {value!r}: use an integer") from None
    if not 1 <= n <= MAX_DELEGATE:
        raise ValueError(f"delegate cap must be 1..{MAX_DELEGATE}, got {n}")
    return n


def available_memory(meminfo: Path = Path("/proc/meminfo")) -> int | None:
    """Available host memory in bytes, or None when unknown (non-Linux)."""
    try:
        for line in meminfo.read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def clamp_to_memory(n: int, available: int | None) -> int:
    """Lower ``n`` so ``n`` subagents fit in available memory (minimum 1)."""
    if available is None:
        return n
    return max(1, min(n, available // MEMORY_PER_AGENT))


def configured_delegate() -> int | None:
    """The delegation cap from ``GPTME_DELEGATE``, or None when unset/invalid."""
    raw = os.environ.get(DELEGATE_ENV)
    if not raw or not raw.strip():
        return None
    try:
        return parse_delegate(raw)
    except ValueError:
        logger.warning(f"Ignoring invalid {DELEGATE_ENV}={raw!r}")
        return None


def _project_max_concurrent() -> int | None:
    """``[subagent] max_concurrent`` from project config, or None."""
    try:
        from ..config import get_config

        project = get_config().project
        if project is not None:
            return project.subagent.max_concurrent
    except Exception:
        pass
    return None


def apply_delegate(n: int, available: int | None = None) -> int:
    """Enable delegation for this process; return the effective cap.

    Only ``GPTME_DELEGATE`` is written. The concurrency limiter reads it as a
    lower-priority fallback after an explicit ``GPTME_SUBAGENT_MAX_CONCURRENT``
    and ``[subagent] max_concurrent`` in project config, so a project that
    pinned its own limit is never overridden by the CLI flag. Writing
    ``GPTME_SUBAGENT_MAX_CONCURRENT`` here would be wrong: this runs during
    click parsing, before the target workspace's config is loaded, so the
    pinned value is not visible yet and the environment write would win.
    """
    effective = clamp_to_memory(
        n, available if available is not None else available_memory()
    )
    if effective < n:
        logger.warning(
            f"--delegate {n}: lowered to {effective} to fit available memory "
            f"(~{MEMORY_PER_AGENT // 1024**3} GiB per subagent)"
        )
    os.environ[DELEGATE_ENV] = str(effective)
    return effective


def _in_subagent() -> bool:
    from ..tools.subagent.execution import get_current_agent_id

    return get_current_agent_id() is not None


def effective_cap(n: int) -> int:
    """The concurrency cap that will actually apply, given ``n``.

    An explicit env var or project config wins over the delegation value, so
    the prompt must name the cap the limiter really enforces.
    """
    raw = os.environ.get(MAX_CONCURRENT_ENV)
    if raw:
        try:
            if int(raw) >= 1:
                return int(raw)
        except ValueError:
            pass
    project = _project_max_concurrent()
    if project is not None and project >= 1:
        return project
    return n


def delegation_prompt(tool_names: set[str]) -> str | None:
    """The system-prompt section for delegation mode, or None when off.

    Off when delegation is not configured, inside a subagent (delegation does
    not recurse), or when the subagent tool is not loaded.
    """
    n = configured_delegate()
    if n is None or "subagent" not in tool_names or _in_subagent():
        return None
    n = effective_cap(n)
    return (
        f"{DELEGATION_HEADER}\n\n"
        f"Delegation is on, with up to {n} subagents at a time. Use it.\n\n"
        "- **Plan the split first.** Before building, list the independent "
        "workstreams in the task (for example: separate modules, assets, "
        "research questions, test suites). Hand each one to a subagent with a "
        "self-contained brief: goal, relevant files, constraints and what "
        '"done" means. Use `subagent_parallel` with '
        f"`max_concurrent={n}`. Keep integration and final decisions yourself.\n"
        "- **Don't delegate** work that needs your full context or is quicker "
        "to do directly than to brief.\n"
        "- **Independent review before `complete`.** When you believe the work "
        "is done, spawn one reviewer subagent with fresh context. Its only job "
        "is to inspect the actual artifacts (run the program, look at "
        "screenshots, read the diff, listen to audio) against the original "
        "request and list concrete defects, such as repetition, placeholders, "
        "inconsistent scale or style, and requirements that were missed. Do "
        "not tell it what you think is good. Fix what it finds, then call "
        "`complete`. A builder reviewing its own output tends to confirm it "
        "works rather than notice what is off."
    )


def _has_delegation_section(content: str) -> bool:
    """True when ``content`` carries the delegation section as its own block.

    The section is appended last to the core prompt sections and then joined
    with its neighbours into one system message, so it is usually *embedded*
    in a larger message rather than being the whole content. A match must sit
    at the start or after a blank line, or an unrelated line that merely
    contains the header text would be treated as the section.
    """
    idx = content.find(DELEGATION_HEADER)
    while idx != -1:
        if idx == 0 or content[idx - 2 : idx] == "\n\n":
            return True
        idx = content.find(DELEGATION_HEADER, idx + 1)
    return False


def strip_delegation_section(content: str) -> str:
    """Remove the delegation section from a (possibly joined) prompt string.

    The section runs until the next top-level section header (``# `` after a
    blank line) or the end of the message. Only the section is removed; the
    rest of the joined system prompt survives.
    """
    while True:
        idx = content.find(DELEGATION_HEADER)
        while idx != -1 and idx != 0 and content[idx - 2 : idx] != "\n\n":
            idx = content.find(DELEGATION_HEADER, idx + 1)
        if idx == -1:
            return content
        end = content.find("\n\n# ", idx + len(DELEGATION_HEADER))
        if end == -1:
            content = content[:idx].rstrip()
        else:
            content = content[:idx] + content[end + 2 :]


def is_delegation_message(msg) -> bool:
    """True when ``msg`` carries the delegation system-prompt section."""
    content = msg.content if isinstance(msg.content, str) else ""
    return msg.role == "system" and _has_delegation_section(content)


def _is_resume_delegation(msg) -> bool:
    return (
        bool(msg.metadata) and msg.metadata.get("resume_key") == DELEGATION_RESUME_KEY
    )


def strip_delegation_messages(msgs: list) -> list:
    """Drop delegation sections from a message list (forked subagent context).

    A fork copies the parent's log verbatim, so the parent's delegation section
    would otherwise tell the child to fan work out to subagents — recursion the
    prompt itself is meant to forbid. The section is normally embedded in the
    joined startup prompt, so it is excised from the message rather than the
    whole message being dropped; the rest of that prompt must survive.

    Only prompt messages are touched: the leading system block and the pinned
    resume message. Later system messages are tool results, and one that merely
    prints a ``# Delegation mode`` heading must reach the child intact.
    """
    out = []
    in_prompt = True
    for m in msgs:
        if m.role != "system":
            in_prompt = False
        if (in_prompt or _is_resume_delegation(m)) and is_delegation_message(m):
            stripped = strip_delegation_section(m.content)
            if not stripped.strip():
                continue
            m = m.replace(content=stripped)
        out.append(m)
    return out


def delegation_off_message(tool_names: set[str]):
    """A tombstone that turns a persisted delegation section off, or None.

    ``delegation_resume_message`` only ever adds the section, so resuming
    without ``--delegate`` would keep the copy a previous run persisted.
    ``_apply_resume_msgs`` appends this only when a live section exists in the
    log; ``_hoist_resume_msgs`` then drops every copy.
    """
    from ..message import Message

    if delegation_prompt(tool_names) is not None:
        return None
    return Message(
        "system",
        "Delegation mode is off.",
        hide=True,
        metadata={"resume_key": DELEGATION_RESUME_KEY, "resume_off": True},
    )


def skip_resume_msg(msg, latest, leading_msgs: list) -> bool:
    """True when ``_apply_resume_msgs`` has nothing to append for ``msg``.

    ``latest`` is the newest logged message with the same ``resume_key``. An
    unchanged copy needs no re-application. A tombstone (``resume_off``) is
    only appended when there is something live to turn off: a persisted copy
    that is not itself a tombstone (a newest tombstone is already in force),
    or a section embedded in the startup prompt.
    """
    if not (msg.metadata or {}).get("resume_off"):
        return latest is not None and latest.content == msg.content
    if latest is not None:
        return bool((latest.metadata or {}).get("resume_off"))
    return not any(is_delegation_message(m) for m in leading_msgs)


def delegation_resume_message(tool_names: set[str]):
    """A resumable delegation system message, or None when delegation is off.

    ``initial_msgs`` are discarded when an existing conversation is loaded, so
    a conversation started before ``--delegate`` was used never gains the
    section. ``resume_key`` makes re-application idempotent across resumes;
    ``_hoist_resume_msgs`` drops it when the persisted startup prompt already
    carries the section, so the model never receives two copies.
    """
    from ..message import Message

    prompt = delegation_prompt(tool_names)
    if prompt is None:
        return None
    return Message(
        "system",
        prompt,
        hide=True,
        pinned=True,
        metadata={"resume_key": DELEGATION_RESUME_KEY},
    )
