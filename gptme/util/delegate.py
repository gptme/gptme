"""Delegation mode: a harness policy that pushes the model to use subagents.

``--delegate N`` (or ``GPTME_DELEGATE=N``) adds a system-prompt section that
steers the model to fan independent workstreams out to subagents, at most
``N`` at a time, and to have a fresh-context reviewer subagent inspect the
artifacts before calling ``complete``. It also caps subagent concurrency at
``N``, below ``GPTME_SUBAGENT_MAX_CONCURRENT`` and bounded by the project's
``[subagent] max_concurrent`` (a project limit is a ceiling, never raised).

The section is part of the startup prompt, so it applies to new conversations.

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
# Heading that identifies the delegation system-prompt section in a log.
DELEGATION_HEADER = "# Delegation mode"
MAX_DELEGATE = 16
# Rough peak memory of one running subagent (a gptme process with its own
# context, tools and shell). Conservative on purpose.
MEMORY_PER_AGENT = 2 * 1024**3

# Effective cap from the CLI. Held here rather than in ``os.environ``, which every
# command the agent runs inherits, including unrelated nested ``gptme`` runs.
_cli_cap: int | None = None


def set_delegate(n: int | None) -> None:
    """Set (or with None, clear) the cap chosen on the command line."""
    global _cli_cap
    _cli_cap = n


def parse_delegate(value: str) -> int:
    """Parse the concurrency cap. Raises ValueError unless 1..MAX_DELEGATE."""
    try:
        n = int(value.strip())
    except ValueError:
        raise ValueError(f"invalid delegate cap {value!r}: use an integer") from None
    if not 1 <= n <= MAX_DELEGATE:
        raise ValueError(f"delegate cap must be 1..{MAX_DELEGATE}, got {n}")
    return n


def _cgroup_available(cgroup: Path) -> int | None:
    """Memory left under this container's cgroup limit, or None when unlimited/unknown."""
    for limit_file, used_file in (
        ("memory.max", "memory.current"),  # cgroup v2
        ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes"),  # v1
    ):
        try:
            limit = (cgroup / limit_file).read_text().strip()
            if limit == "max":
                return None
            # A v1 "no limit" is a huge number; the min() with host memory ignores it.
            return max(0, int(limit) - int((cgroup / used_file).read_text()))
        except (OSError, ValueError):
            continue
    return None


def available_memory(
    meminfo: Path = Path("/proc/meminfo"), cgroup: Path = Path("/sys/fs/cgroup")
) -> int | None:
    """Available memory in bytes (host, bounded by a container limit), or None when unknown."""
    host = None
    try:
        for line in meminfo.read_text().splitlines():
            if line.startswith("MemAvailable:"):
                host = int(line.split()[1]) * 1024
                break
    except (OSError, ValueError, IndexError):
        pass
    limited = _cgroup_available(cgroup)
    if host is None or limited is None:
        return host if limited is None else limited
    return min(host, limited)


def clamp_to_memory(n: int, available: int | None) -> int:
    """Lower ``n`` so ``n`` subagents fit in available memory (minimum 1)."""
    if available is None:
        return n
    return max(1, min(n, available // MEMORY_PER_AGENT))


def configured_delegate() -> int | None:
    """The cap from the CLI, else ``GPTME_DELEGATE`` (memory-clamped); None when unset/invalid."""
    if _cli_cap is not None:
        return _cli_cap
    raw = os.environ.get(DELEGATE_ENV)
    if not raw or not raw.strip():
        return None
    try:
        return clamp_to_memory(parse_delegate(raw), available_memory())
    except ValueError:
        logger.warning(f"Ignoring invalid {DELEGATE_ENV}={raw!r}")
        return None


def _project_max_concurrent() -> int | None:
    """``[subagent] max_concurrent`` from project config, or None.

    Only an integer >= 1 counts, as in the concurrency limiter (which warns
    about anything else): the config dataclass does not type-check the field.
    """
    try:
        from ..config import get_config

        project = get_config().project
        if project is not None:
            mc = project.subagent.max_concurrent
            if isinstance(mc, int) and not isinstance(mc, bool) and mc >= 1:
                return mc
    except Exception:
        pass
    return None


def apply_delegate(n: int, available: int | None = None) -> int:
    """Enable delegation for this process; return the effective cap.

    The concurrency limiter ranks it below ``GPTME_SUBAGENT_MAX_CONCURRENT`` and
    bounds it by the project's ``max_concurrent``, whose config is not loaded
    yet when click parses the flag.
    """
    effective = clamp_to_memory(
        n, available if available is not None else available_memory()
    )
    if effective < n:
        logger.warning(
            f"--delegate {n}: lowered to {effective} to fit available memory "
            f"(~{MEMORY_PER_AGENT // 1024**3} GiB per subagent)"
        )
    set_delegate(effective)
    return effective


def _in_subagent() -> bool:
    from ..tools.subagent.execution import get_current_agent_id

    return get_current_agent_id() is not None


def effective_cap(n: int) -> int:
    """The concurrency cap that will actually apply, given ``n``.

    An explicit env var wins over the delegation value and a project config
    bounds it, so the prompt names the cap the limiter really enforces.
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
        return min(project, n)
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
        "to do directly than to brief. If you are told you are a subagent, do "
        "the task yourself.\n"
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


def delegation_active() -> bool:
    """True when delegation is configured and this is not itself a subagent."""
    return configured_delegate() is not None and not _in_subagent()


def check_delegation(tools: list, resuming: bool) -> None:
    """Warn when delegation is on but cannot take effect.

    The prompt section and the ``subagent`` tool come with a new conversation; a
    resumed one keeps what it had and only gets the cap. A tool list the user
    chose is a restriction and is kept.
    """
    if not delegation_active() or "subagent" in {t.name for t in tools}:
        return
    if resuming:
        logger.warning(
            "--delegate only caps subagent concurrency on an existing conversation: "
            "it adds no delegation prompt or subagent tool. Start a new conversation "
            "to push the model to delegate."
        )
    else:
        logger.warning(
            "Delegation is off: your tool restriction (--tools, TOOL_ALLOWLIST or "
            "the resumed conversation's tools) leaves out the subagent tool; "
            "add it with `-t +subagent`."
        )
