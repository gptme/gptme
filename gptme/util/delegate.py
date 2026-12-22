"""Delegation mode: a harness policy that pushes the model to use subagents.

``--delegate [N]`` (or ``GPTME_DELEGATE=N``) adds a system-prompt section that
steers the model to fan independent workstreams out to subagents, at most
``N`` at a time, and to have a fresh-context reviewer subagent inspect the
artifacts before calling ``complete``. It also caps subagent concurrency at
``N``, below ``GPTME_SUBAGENT_MAX_CONCURRENT`` and bounded by the project's
``[subagent] max_concurrent`` (a project limit is a ceiling, never raised).

The section is part of the startup prompt, so it applies to the conversation
it was started in. Resuming a conversation keeps its saved prompt.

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


def _section_starts(content: str):
    """Yield the index of each delegation section heading in ``content``.

    A heading is the exact line ``# Delegation mode`` at the start or after a
    blank line. A longer heading that merely begins with it (for example
    ``# Delegation models``) is somebody's own prompt and is left alone.
    """
    idx = content.find(DELEGATION_HEADER)
    while idx != -1:
        end = idx + len(DELEGATION_HEADER)
        at_line_start = idx == 0 or content[idx - 2 : idx] == "\n\n"
        whole_line = end == len(content) or content[end] in "\r\n"
        if at_line_start and whole_line:
            yield idx
        idx = content.find(DELEGATION_HEADER, idx + 1)


def _has_delegation_section(content: str) -> bool:
    """True when ``content`` carries the delegation section as its own block.

    The section is appended last to the core prompt sections and then joined
    with its neighbours into one system message, so it is usually *embedded*
    in a larger message rather than being the whole content.
    """
    return next(_section_starts(content), None) is not None


def strip_delegation_section(content: str) -> str:
    """Remove the delegation section from a (possibly joined) prompt string.

    The section runs until the next top-level section header (``# `` after a
    blank line) or the end of the message. Only the section is removed; the
    rest of the joined system prompt survives.
    """
    while (idx := next(_section_starts(content), None)) is not None:
        end = content.find("\n\n# ", idx + len(DELEGATION_HEADER))
        if end == -1:
            content = content[:idx].rstrip()
        else:
            content = content[:idx] + content[end + 2 :]
    return content


def is_delegation_message(msg) -> bool:
    """True when ``msg`` carries the delegation system-prompt section."""
    content = msg.content if isinstance(msg.content, str) else ""
    return msg.role == "system" and _has_delegation_section(content)


def strip_delegation_messages(msgs: list) -> list:
    """Drop delegation sections from a message list (forked subagent context).

    A fork copies the parent's log verbatim, so the parent's delegation section
    would otherwise tell the child to fan work out to subagents, recursion the
    prompt itself forbids. The section is embedded in the joined startup
    prompt, so it is excised from that message rather than the whole message
    being dropped.

    The leading system block and later *regenerated* prompts are touched.
    ``/model`` and ``/tools load`` re-evaluate the prompt mid-conversation and
    append it with a ``prompt_generation`` marker, so it carries the delegation
    section again. Other later system messages are tool results, and one that
    merely prints a ``# Delegation mode`` heading must reach the child intact.
    """
    out = []
    in_prompt = True
    for m in msgs:
        if m.role != "system":
            in_prompt = False
        regenerated = m.role == "system" and "prompt_generation" in (m.metadata or {})
        if (in_prompt or regenerated) and is_delegation_message(m):
            stripped = strip_delegation_section(m.content)
            if not stripped.strip():
                continue
            m = m.replace(content=stripped)
        out.append(m)
    return out


def delegate_tool_allowlist(spec: str | None) -> str | None:
    """Make sure ``--delegate`` has the ``subagent`` tool, which is off by default.

    ``spec`` is the parsed ``--tools`` string (see ``parse_tool_specs``). Without
    this, ``gptme --delegate`` would silently add no section and no tool.

    Only a ``+tool`` addition is extended here. An exact list, ``none`` or an
    exclusion list is the user's own restriction (``-t read-only`` must stay
    read-only), so it is kept as given and delegation stays off with a warning.
    With no ``-t`` the spec stays None: the default set gains ``subagent`` in
    ``setup_config_from_cli`` only when no ``TOOL_ALLOWLIST`` or saved
    conversation tools apply.
    """
    if configured_delegate() is None or _in_subagent():
        return spec
    if spec is None:
        # No `-t`: the tools come from TOOL_ALLOWLIST, a resumed conversation's
        # saved tools, or the default set. Only the last case may gain the
        # subagent tool, and only ``setup_config_from_cli`` can tell it apart
        # (see ``default_tools_with_subagent``). Forcing "+subagent" here would
        # override a saved or ambient restriction on resume.
        return None
    if spec.startswith("+"):
        if "subagent" in {t.removeprefix("+") for t in spec.split(",")}:
            return spec
        return f"{spec},subagent"
    if "subagent" in spec.split(","):
        return spec
    logger.warning(
        f"{DELEGATE_ENV} is set but your tool restriction leaves out the subagent "
        "tool; delegation is off. Add `-t +subagent`."
    )
    return spec


def default_tools_with_subagent() -> list[str] | None:
    """The default toolset plus ``subagent``, when delegation is on; else None.

    ``setup_config_from_cli`` uses this only when nothing else chose the tools
    (no ``-t``, no ``TOOL_ALLOWLIST``, no resumed conversation), so delegation
    never replaces a restriction the user or a saved conversation set.
    """
    if configured_delegate() is None or _in_subagent():
        return None
    from ..tools import get_toolchain

    tools = [tool.name for tool in get_toolchain(None)]
    if "subagent" not in tools:
        tools.append("subagent")
    return tools


def is_delegation_default_allowlist(allowlist: list[str] | None) -> bool:
    """True when ``allowlist`` is exactly the default toolset plus ``subagent``.

    That is the allowlist plain ``--delegate`` installs. It restricts nothing
    the user did not already have, so the ACP guard (which refuses to run next
    to an operator restriction it cannot enforce) must not treat it as one.
    An explicit list the user chose is not matched unless it is the same set.
    """
    if allowlist is None:
        return False
    expected = default_tools_with_subagent()
    # Non-interactive runs append ``complete`` and interactive ones add the
    # implicit ``watch`` to whatever list was chosen.
    implicit = {"complete", "watch"}
    return (
        expected is not None and set(allowlist) - implicit == set(expected) - implicit
    )
