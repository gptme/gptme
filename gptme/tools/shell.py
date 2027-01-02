"""
The assistant can execute shell commands with bash by outputting code blocks with `shell` as the language.

The lines of a call run one at a time, and the call stops at the first line that
exits nonzero, like ``set -e``. So if a ``cd`` fails, a following ``rm`` does not run
in the wrong folder. Commands joined with ``;`` on one line all run, as in Bash.
To go on past an expected nonzero exit (``grep`` with no match, ``diff`` with a
difference), write ``|| true`` after it.

Configuration:
    GPTME_SHELL_TIMEOUT: Environment variable to configure command timeout (set before starting gptme)

        - Set to a number (e.g., 30) for timeout in seconds
        - Set to 0 to disable timeout
        - Invalid values default to 1200 seconds (20 minutes)
        - If not set, defaults to 1200 seconds (20 minutes)

    GPTME_SHELL_FOREGROUND_TIMEOUT: Soft timeout before a foreground command is
        promoted to a conversation-owned background job. Defaults to 120 seconds.
        Set to 0 to disable promotion. GPTME_SHELL_TIMEOUT remains the hard limit.
        A command that starts with ``timeout DURATION`` is not promoted before
        that duration (plus a short grace) has passed. Promoted jobs are managed
        with the ``jobs`` tool (``job_output``, ``job_wait``, ``job_stop``, ``jobs_list``).
        POSIX only — Windows has no process-group promotion path, so this setting
        is ignored there and long commands wait for GPTME_SHELL_TIMEOUT.

    GPTME_SHELL_MEMORY_LIMIT: Optional per-shell address-space ceiling (POSIX only,
        off by default). Accepts a plain byte count or a binary suffix (e.g.
        "512M", "1G"). Applies to the persistent shell and any command it runs
        via `ulimit -v`, so a runaway build fails with an allocation error
        instead of stalling the session. Not enforced on macOS, which ignores
        `ulimit -v` (gptme then warns and runs without the ceiling).

    GPTME_SHELL_MEMORY_GUARD: When system memory runs low (under 10% available,
        or memory pressure reported by macOS), kill the command the agent
        started that uses the most memory (the running shell command or a
        background job) if it holds at least 5% of RAM, and tell the model
        why. A killed shell command takes the persistent shell with it; a
        fresh one starts with the working directory and exported variables
        restored. Catches several heavy commands that only together exhaust
        memory, which per-process limits can't. On by default (POSIX); set
        to 0 to disable.

    GPTME_SHELLCHECK: If shellcheck is installed, commands are checked before
        they run. Broken or wrong commands (error-severity findings: an
        unclosed quote, a heredoc without its end marker, unquoted $@, …) are
        refused, with SC1011 and SC2006 and any codes in
        GPTME_SHELLCHECK_ERROR_CODES. Other findings are not shown unless
        GPTME_SHELLCHECK_WARNINGS=1. GPTME_SHELLCHECK_EXCLUDE takes codes to
        skip; GPTME_SHELLCHECK=off disables the check.

    GPTME_SHELL_TRUNC_PRE_TOKENS / GPTME_SHELL_TRUNC_POST_TOKENS: Override the
    head/tail token budget for stdout truncation. Defaults: 2000 / 8000.
    GPTME_SHELL_TRUNC_STDERR_PRE_TOKENS / GPTME_SHELL_TRUNC_STDERR_POST_TOKENS:
    Same overrides for stderr. Defaults: 2000 / 2000. Lowering these makes the
    truncation path fire on smaller outputs, which surfaces savings telemetry
    in `context-savings.jsonl` and the `/context` command. Invalid values fall
    back to defaults.

    GPTME_SHELL_MAX_OUTPUT_BYTES: Hard cap on the total bytes (stdout + stderr
        combined) captured into the in-process buffer before the subprocess is
        killed and the output is truncated. Accepts a plain byte count or a
        binary suffix (e.g. "32M", "1G"). Default: 32 MiB. This prevents a
        runaway ``cat`` of a multi-GiB file from exhausting gptme's RSS.
        The process receives SIGTERM then SIGKILL; the returned output contains
        a ``[output truncated at N MiB, process killed]`` marker. Token-level
        truncation (GPTME_SHELL_TRUNC_*) is applied on top as a second stage.
"""

import atexit
import codecs
import functools
import logging
import math
import os
import re
import select
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Generator, Iterable
from contextlib import contextmanager, suppress
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, TYPE_CHECKING

from ..guards._grep_options import GREP_VARIABLES
from ..hooks._policy_block import policy_block_message
from ..message import Message
from ..sandbox import (
    SandboxConfig,
    _parse_size,
    apply_memory_limit,
    sandbox_shell_cmd,
    verify_memory_limit,
)
from ..util import get_installed_programs, macos_proc
from ..util.ask_execute import execute_with_confirmation
from ..util.bash_cmd import bash_cmd
from ..util.context import md_codeblock
from ..util.context_savings import record_context_savings
from ..util.output_storage import save_large_output
from ..util.redact import redact_secret_values_from_output
from ..util.terminal import LiveEchoFilter, collapse_progress, strip_escape_sequences
from ..util.tokens import encode_text, get_tokenizer, len_tokens
from ..util.win_pipe import (
    kill_process_tree,
    pipe_bytes_available,
    process_tree_kwargs,
    set_nonblocking,
    track_process_tree,
)
from ..util.workbook_parts import lost_parts_note, workbooks_in
from ..util.workspace import (
    _promoted_next_cwd as _promoted_next_cwd,
)
from ..util.workspace import (
    _promoted_next_state as _promoted_next_state,
)
from ..util.workspace import (
    _shell_var as _shell_var,
)
from ..util.workspace import (
    _workspace_cwd as _workspace_cwd,
)
from ..util.workspace import get_sandbox_root
from ..util.workspace import (
    get_workspace_cwd as get_workspace_cwd,
)
from ..util.workspace import (
    pin_sandbox_root as pin_sandbox_root,
)
from ..util.workspace import (
    set_workspace_cwd as set_workspace_cwd,
)
from . import shell_tty
from .base import (
    Parameter,
    ToolSpec,
    ToolUse,
)
from .pruner import plan_tool_output_prune
from .shell_background import (
    BackgroundJob,
    _current_conversation_id,
    _legacy_pointer_shown,
    adopt_foreground_capture,
    background_job_completion_hook,
    background_job_wait_hook,
    complete_adopted_job,
    complete_background_job,
    control_commands_help,
    format_job_output,
    get_background_job,
    jobs_controls_reachable,
    jobs_ended_with_session,
    register_background_job,
    running_jobs,
    take_undelivered_results,
)
from .shell_background import (
    list_background_jobs as list_background_jobs,
)
from .shell_background import (
    reset_background_jobs as reset_background_jobs,
)
from .shell_background import (
    start_background_job as start_background_job,
)
from .shell_echo import TerminalEcho
from .shell_memory import Target as MemoryTarget
from .shell_memory import kill_group
from .shell_memory import watch as watch_memory
from .shell_process import (  # noqa: F401 (re-exported for callers and tests)
    _belongs_to_another_user,
    _child_pids,
    _command_parent_pid,
    _descendant_pids,
    _kill_descendants,
    _proc_comm,
    _proc_start_ticks,
    _process_start_marker,
    _snapshot_descendants,
    _stop_process_tree,
)
from .shell_selfkill import find_self_kill
from .shell_syntax import (  # noqa: F401 (re-exported for callers and tests)
    _bash_syntax_error,
    _heredoc_swallows_trailer,
    _parse_bash,
    _require_valid_bash,
    split_commands,
)
from .shell_validation import (
    check_with_shellcheck,
    format_denial,
    format_denylist_denial,
    is_allowlisted,
    is_denylisted,
    shell_allowlist_hook,
)

if TYPE_CHECKING:
    from tree_sitter import Node

    from ..hooks import StopPropagation
    from ..logmanager import LogManager

_is_windows = os.name == "nt"
_is_linux = sys.platform.startswith("linux")


def _restart_on_timeout(command: str) -> bool:
    """Keep Bash only for simple commands and ordinary pipelines."""
    root = _parse_bash(command.encode("utf-8"))
    statements = [n for n in root.named_children if n.type != "comment"]
    if root.has_error or len(statements) != 1:
        return True

    def simple(node: "Node") -> bool:
        if node.type == "redirected_statement":
            body = node.child_by_field_name("body")
            return body is not None and simple(body)
        if node.type == "pipeline":
            return all(
                simple(child)
                for child in node.named_children
                if child.type != "comment"
            )
        return node.type == "command" and not _has_descendant(
            node, ("command_substitution", "process_substitution")
        )

    return not simple(statements[0])


def strip_ansi_codes(text: str) -> str:
    """Strip escape sequences and stray control characters from text.

    The pattern is the shared one, so a private-mode sequence like the
    ``\x1b[?25l`` that hides the cursor is removed too; the local pattern only
    matched digits and semicolons before the final letter and left it in the
    output. Carriage returns are kept: they are how a progress line is meant to
    read, and the caller counts lines after this.
    """
    return strip_escape_sequences(text)


def trim_blank_lines(text: str) -> str:
    """Trim only leading and trailing blank (whitespace-only) lines.

    Interior blank lines are kept. Unlike str.strip(), the first/last
    contentful lines are returned verbatim, so indentation (e.g. from
    sed/head/tail of indented code) is preserved.
    """
    lines = text.split("\n")
    start, end = 0, len(lines)
    while start < end and not lines[start].strip():
        start += 1
    while end > start and not lines[end - 1].strip():
        end -= 1
    return "\n".join(lines[start:end])


def _skipped_commands_notice(command: str, skipped: int) -> str:
    """Say where a script stopped, and that the rest of it did not run."""
    first, *more = command.split("\n")
    if len(first) > 80 or more:
        first = first[:80] + " ..."
    rest = "command after it" if skipped == 1 else f"{skipped} commands after it"
    return f"Stopped at `{first}`: the {rest} did not run."


logger = logging.getLogger(__name__)

# Default token budgets for shell output truncation (overridable via env vars).
_TRUNC_PRE_TOKENS_DEFAULT = 2000
_TRUNC_POST_TOKENS_DEFAULT = 8000
_TRUNC_STDERR_PRE_TOKENS_DEFAULT = 2000
_TRUNC_STDERR_POST_TOKENS_DEFAULT = 2000
_GIT_LOG_PREVIEW_LINES = 20
_GH_LIST_PREVIEW_LINES = 10

# Default byte cap for captured subprocess output (32 MiB). Configurable via
# GPTME_SHELL_MAX_OUTPUT_BYTES (or [env] SHELL_MAX_OUTPUT_BYTES in config.toml).
_DEFAULT_MAX_OUTPUT_BYTES = 32 * 1024 * 1024  # 32 MiB


candidates = (
    # platform-specific
    "brew",
    "apt-get",
    "pacman",
    # common and useful
    "ffmpeg",
    "magick",
    "pandoc",
    "git",
    "docker",
    "rg",
    "ag",
    "ast-grep",
    "hyperfine",
)


shell_programs_str = "\n".join(
    f"- {prog}" for prog in sorted(get_installed_programs(candidates))
)
is_macos = sys.platform == "darwin"

# Without this, cheap models look for pip in many small steps, leave a venv
# among the user's files, or write a broken .xlsx by hand.
_python_package_hint = (
    "\n"
    if os.name == "nt"
    else """
Missing Python package (one-off task)?
`python3 -m venv ~/.cache/gptme/venv && ~/.cache/gptme/venv/bin/pip install NAME`, then use its `bin/python`

"""
)


instructions = f"""
Stateful Bash: foreground `cd`, exports and variables persist.
Inspect files/git; run tests/commands. Prefer repo evidence.
Available programs:
{shell_programs_str}
{_python_package_hint}Use `background: true` for long work: a new shell with the foreground's cwd and variables
(scalars/arrays, not readonly/nameref, Bash state, functions, aliases or options).
Collection failure reports fallback to gptme's environment. Job changes stay there.
Soft-timeout automatic promotion preserves the running command/state.
Bash `&` inherits shell state. Managed jobs report exit/output automatically.
`timeout DURATION` keeps work foreground that long.
{{% if tools: jobs %}}
Control background jobs with the `jobs` tool, not shell text: `kill N`, `jobs`
and `wait N` here are plain Bash, and `N` is a PID.
{{% else %}}
No job controls are loaded: Bash `kill N`, `jobs` and `wait N` cannot reach managed jobs.
{{% endif %}}
""".strip()

instructions_format: dict[str, str] = {
    "markdown": (
        "A ```shell block runs as soon as the message ends. When the user asks "
        "for commands as examples, text, or documentation, or says not to run "
        "anything, do not use a `shell` block: show them in a "
        "```bash or ```text block instead (these are never executed), once, "
        "and do not run them afterwards."
    ),
    "xml": (
        "A shell tool call runs as soon as the message ends. When the user asks "
        "for commands as examples, text, or documentation, or says not to run "
        "anything, do not make a tool call: show the commands in "
        "a plain bash or text code block instead (never executed), once, and do "
        "not run them afterwards."
    ),
}


def examples(tool_format):
    ls_output = "file1.txt\nfile2.txt"
    ls_files_output = "README.md\nmain.py"
    vue_output = "> npx\n> create-vue\n\nVue.js - The Progressive JavaScript Framework\n\nScaffolding project in ./fancy-project..."
    return f"""
> User: list the current directory
> Assistant: To list the files in the current directory, use `ls`:
{ToolUse("shell", [], "ls").to_output(tool_format)}
> System: Ran command: `ls`
{md_codeblock("stdout", ls_output)}

#### The assistant can learn context by exploring the filesystem

> User: learn about the project
> Assistant: Lets start by checking the files
{ToolUse("shell", [], "git ls-files").to_output(tool_format)}
> System:
{md_codeblock("stdout", ls_files_output)}
> Assistant: Now lets check the README
{ToolUse("shell", [], "cat README.md").to_output(tool_format)}
> System:
{md_codeblock("stdout", "(contents of README.md)")}
> Assistant: Now we check main.py
{ToolUse("shell", [], "cat main.py").to_output(tool_format)}
> System:
{md_codeblock("stdout", "(contents of main.py)")}
> Assistant: The project is...


#### Create vue project

> User: Create a new vue project with typescript and pinia named fancy-project
> Assistant: Sure! Let's create a new vue project with TypeScript and Pinia named fancy-project:
{
        ToolUse(
            "shell",
            [],
            "npm init vue@latest fancy-project --yes -- --typescript --pinia",
        ).to_output(tool_format)
    }
> System:
{md_codeblock("stdout", vue_output)}

#### Proper quoting for complex content

> User: add a comment with backticks and special characters
> Assistant: When passing complex content with special characters, use single quotes to prevent shell interpretation:
{
        ToolUse(
            "shell",
            [],
            "echo 'Content with `backticks` and $variables that should not be interpreted' > example.txt",
        ).to_output(tool_format)
    }

{{% if tools: jobs, ipython %}}
#### Long-running commands become background jobs

> User: run the training script
> Assistant: Let me start the training run:
{ToolUse("shell", [], "python train.py").to_output(tool_format)}
> System: Promoted to background shell job #1 after 120s: `python train.py`
>
> The command is still running. Its exit code and output will be reported automatically when it finishes. It is stopped when this gptme session ends.
>
> The current command has about 1079.9s left before its hard timeout (GPTME_SHELL_TIMEOUT=1200s per command). For longer work, use `background: true` when starting the shell call (no shell timeout); this job's timeout is unchanged.
>
> Control it with the `jobs` tool (typed calls, not shell commands):
> - `job_output(1)` - show recent output (`job_output(1, new=True)` for output since the last check)
> - `job_wait(1, timeout="10m")` - block until it finishes, then show its output
> - `job_stop(1)` - terminate it
> - `jobs_list()` - list background jobs

> User: how is it going?
> Assistant: Let me check the output from the background job:
{ToolUse("ipython", [], "job_output(1)").to_output(tool_format)}
> System: **Job #1** - Running (185.2s)
> Command: `python train.py`
>
> ```stdout
> epoch 3/10 loss=0.412
> ```

> User: wait for it to finish
> Assistant: I'll block on the job for up to 20 minutes:
{ToolUse("ipython", [], 'job_wait(1, timeout="20m")').to_output(tool_format)}
> System: **Job #1** - Finished (exit code: 0) (912.4s)
> Command: `python train.py`
>
> ```stdout
> epoch 10/10 loss=0.107
> saved model.pt
> ```
{{% endif %}}
""".strip()


_NO_BASH_MESSAGE = (
    "The shell tool needs bash, which is not on PATH. "
    "Install it (on Alpine: apk add bash)."
)


def _get_memory_limit() -> int | None:
    """Read the opt-in shell memory ceiling in bytes, or None if unset.

    Knob is ``GPTME_SHELL_MEMORY_LIMIT`` (env) or ``[env] SHELL_MEMORY_LIMIT``
    (config.toml). The value is a byte count or a binary-suffixed size (e.g.
    ``"512M"``). Unparseable values and unenforceable limits (e.g. the value
    exceeds the system hard ulimit) are both logged as warnings and treated as
    unset so a misconfiguration never breaks the shell tool entirely.

    POSIX-only: returns None on Windows because ``ulimit -v`` is not available.
    """
    if _is_windows:
        return None  # ulimit -v is a POSIX-only bash builtin; skip silently
    from ..config import get_config  # deferred: avoid import cycle

    raw = get_config().get_env("SHELL_MEMORY_LIMIT")
    if not raw:
        return None
    try:
        limit = _parse_size(str(raw))
    except (ValueError, AttributeError):
        logger.warning(
            "Ignoring invalid GPTME_SHELL_MEMORY_LIMIT=%r (expected e.g. '512M')",
            raw,
        )
        return None
    try:
        verify_memory_limit(limit)
    except FileNotFoundError as e:
        # The probe runs bash before the shell starts, so say it here too.
        if e.filename != "bash":
            raise
        raise RuntimeError(_NO_BASH_MESSAGE) from e
    except ValueError as exc:
        # Treat an unenforceable limit as unset rather than crashing the shell.
        # A misconfigured ceiling (e.g. 4G on a system with a 2G hard ulimit)
        # should not prevent every shell command from working.
        logger.warning(
            "GPTME_SHELL_MEMORY_LIMIT=%r cannot be enforced on this system "
            "(running without memory ceiling). Details: %s",
            raw,
            exc,
        )
        return None
    return limit


def _get_max_output_bytes() -> int:
    """Read the output byte cap in bytes (default 32 MiB).

    Precedence (highest first):
    1. ``GPTME_SHELL_MAX_OUTPUT_BYTES`` env var or ``[env] SHELL_MAX_OUTPUT_BYTES`` in config.toml
    2. ``[shell] spool_quota_mb`` in the project's gptme.toml
    3. Built-in default (32 MiB)

    ``GPTME_SHELL_MAX_OUTPUT_BYTES`` accepts a plain byte count or a binary-suffixed
    size (e.g. ``"32M"``); ``spool_quota_mb`` is always in MiB (integer).
    Unparseable or non-positive environment values fall back to the 32 MiB default;
    an invalid project quota (non-integer or non-positive) also falls back to it.
    """
    from ..config import get_config  # deferred: avoid import cycle

    cfg = get_config()
    raw = cfg.get_env("SHELL_MAX_OUTPUT_BYTES")
    if not raw:
        # Read [shell] spool_quota_mb from project config (default 32 when unset)
        quota_mb = cfg.project.shell.spool_quota_mb if cfg.project is not None else None
        if (
            isinstance(quota_mb, int)
            and not isinstance(quota_mb, bool)
            and quota_mb > 0
        ):
            return quota_mb * 1024 * 1024
        if quota_mb is not None:
            logger.warning(
                "Ignoring invalid [shell] spool_quota_mb=%r (expected a positive integer); "
                "using default 32 MiB",
                quota_mb,
            )
        return _DEFAULT_MAX_OUTPUT_BYTES
    try:
        limit = _parse_size(str(raw))
    except (ValueError, AttributeError):
        logger.warning(
            "Ignoring invalid GPTME_SHELL_MAX_OUTPUT_BYTES=%r (expected e.g. '32M')",
            raw,
        )
        return _DEFAULT_MAX_OUTPUT_BYTES
    if limit <= 0:
        logger.warning(
            "GPTME_SHELL_MAX_OUTPUT_BYTES=%r is not positive; using default 32 MiB",
            raw,
        )
        return _DEFAULT_MAX_OUTPUT_BYTES
    return limit


def _strip_shell_return_marker(raw: bytes, delimiter: str) -> bytes:
    """Strip the shell-injected return marker from a raw output chunk.

    The marker is echoed on a single line — ``ReturnCode:$? <delimiter>`` —
    immediately after the command. We remove it (and anything after it) from
    the byte-accounting stream, but only when both ``ReturnCode:`` and the
    delimiter share the *same* line. Command output that merely contains
    ``ReturnCode:`` and later ``END_OF_COMMAND_OUTPUT`` on separate lines must
    be counted in full, otherwise such output can undercount and bypass the
    output byte cap (Greptile P1: marker text bypasses cap).
    """
    delimiter_pos = raw.rfind(b"ReturnCode:")
    if delimiter_pos >= 0:
        rest = raw[delimiter_pos:]
        line_end = rest.find(b"\n")
        delimiter_line = rest if line_end < 0 else rest[:line_end]
        if delimiter.encode() in delimiter_line:
            return raw[:delimiter_pos]
    return raw


def _running_processes() -> set[tuple[int, int]]:
    """Every process as (pid, inode of its /proc entry), on macOS (pid, start time).

    A reused pid gets a new inode. Unlike the start time on Linux, it comes with
    the listing, without a read per process.
    """
    if is_macos:
        return macos_proc.running_processes()
    if not _is_linux:
        return set()
    with os.scandir("/proc") as entries:
        return {(int(e.name), e.inode()) for e in entries if e.name.isdigit()}


@functools.lru_cache(maxsize=1)
def _proc_hides_other_users() -> bool:
    """Whether ``/proc`` is mounted with ``hidepid``, hiding other users' processes."""
    if not _is_linux:
        return True
    try:
        mountinfo = Path("/proc/self/mountinfo").read_text(encoding="utf-8")
    except OSError:
        return True
    for line in mountinfo.splitlines():
        before, sep, after = line.partition(" - ")
        if not sep:
            continue
        fields = before.split()
        if len(fields) < 6 or fields[4] != "/proc":
            continue
        after_fields = after.split()
        if not after_fields or after_fields[0] != "proc":
            continue
        options = fields[5].split(",") + (
            after_fields[2].split(",") if len(after_fields) >= 3 else []
        )
        for opt in options:
            if opt.startswith("hidepid=") and opt.removeprefix("hidepid=") not in (
                "0",
                "off",
            ):
                return True
        return False
    return True


def _pipe_id(pid: int, fd: int | str) -> str | frozenset[int]:
    """The pipe at ``fd`` of ``pid``, the same for both of its ends."""
    if is_macos:
        return frozenset(macos_proc.pipe_ends(pid, int(fd)))
    return os.readlink(f"/proc/{pid}/fd/{fd}")


def _descriptors(pid: int) -> list[str] | list[int]:
    """The descriptors of ``pid`` that can be a pipe."""
    if is_macos:
        return macos_proc.pipe_descriptors(pid)
    return os.listdir(f"/proc/{pid}/fd")


def _cgroup(pid: int) -> bytes | int:
    """The cgroup of ``pid``, on macOS its coalition."""
    if is_macos:
        return macos_proc.coalition(pid)
    return Path(f"/proc/{pid}/cgroup").read_bytes()


def _pipe_has_other_holder(
    fd: int,
    shell_pid: int,
    cleared: set[tuple[int, int]],
    shell_chain: Iterable[int] = (),
) -> bool:
    """Whether a process besides gptme and the shell has the pipe at ``fd`` open.

    Only such a process (a background job, a daemon, a ``2> >(filter)``) can still
    write to it once the shell has reported completion. True when in doubt, and
    always on platforms other than macOS and Linux with ``/proc``.

    ``cleared`` holds the processes known not to have it. A pipe is inherited at
    birth, so they stay cleared until they exit, and each call looks only at
    processes that are new since the last one. ``shell_chain`` is a sandbox's
    wrappers and the Bash under them, which have it as the shell does.
    """
    if not is_macos and _proc_hides_other_users():
        return True
    own = {os.getpid(), shell_pid, *shell_chain}
    try:
        cleared &= _running_processes()
        pipe = _pipe_id(os.getpid(), fd)
        session = os.getsid(shell_pid)
        cgroup = _cgroup(shell_pid)
        unsure = False
        # A process that exits during the scan may have handed the pipe to a
        # child the listing missed, so look again for new ones.
        for _ in range(3):
            exited = False
            for process in _running_processes() - cleared:
                pid = process[0]
                if pid in own:
                    continue
                try:
                    fds = _descriptors(pid)
                except PermissionError:
                    # Another user's process, started since the last call. One that
                    # left the shell's session may be a daemon that still has the
                    # pipe: count it once, so its startup errors are waited for
                    # without slowing every later command. It is still in the
                    # shell's cgroup, unlike cron or a system service.
                    try:
                        if os.getsid(pid) == session:
                            return True
                        if _cgroup(pid) == cgroup:
                            unsure = True
                        cleared.add(process)
                    except (FileNotFoundError, ProcessLookupError):
                        exited = True
                    continue
                except (FileNotFoundError, ProcessLookupError):
                    exited = True
                    continue
                readable = True
                for other in fds:
                    try:
                        if _pipe_id(pid, other) == pipe:
                            return True
                    except OSError:
                        readable = False
                if readable:
                    cleared.add(process)
                else:
                    exited = True
            if not exited:
                return unsure
    except OSError:
        pass
    return True


def _wait_readable(fds: list[int], timeout: float | None) -> list[int]:
    """Return the subset of `fds` that are readable, waiting up to `timeout` seconds.

    Uses `poll()` rather than `select()`. `select()` is backed by `fd_set`, which
    cannot represent a descriptor >= FD_SETSIZE (1024) and raises
    `ValueError: filedescriptor out of range in select()` instead of degrading.
    Long-lived processes and highly parallel test runs (`pytest -n 16`) routinely
    push descriptors past that line. `poll()` has no such ceiling.
    """
    poller = select.poll()
    for fd in fds:
        # POLLHUP/POLLERR are reported regardless of the requested mask, so EOF
        # still wakes the poll — matching select(), which reports EOF as readable.
        poller.register(fd, select.POLLIN)
    # select() takes seconds (None == block forever); poll() takes integer
    # milliseconds (negative == block forever). Round positive sub-millisecond
    # waits up so they do not become busy-spinning non-blocking polls.
    timeout_ms = (
        -1 if timeout is None else max(0 if timeout == 0 else 1, int(timeout * 1000))
    )
    return [fd for fd, _event in poller.poll(timeout_ms)]


def _describe_exit_status(status: int | None) -> str:
    if status is None:
        return "closed its stdout/stderr while still running"
    if status < 0:
        try:
            name = signal.Signals(-status).name
        except ValueError:
            name = f"signal {-status}"
        return f"killed by {name}"
    return f"code {status}"


@dataclass
class PromotedJobProcess:
    """Process-like state for a command still running in a detached shell."""

    returncode: int | None = None
    _done: threading.Event = field(default_factory=threading.Event, repr=False)
    _finish_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        if not self._done.wait(timeout):
            raise subprocess.TimeoutExpired(
                "promoted shell command", timeout if timeout is not None else 0
            )
        assert self.returncode is not None
        return self.returncode

    def finish(self, returncode: int) -> None:
        # kill_promoted() and publish() can race; first writer wins.
        with self._finish_lock:
            if self._done.is_set():
                return
            self.returncode = returncode
            self._done.set()


def _record_shell_pgid(pid: int) -> None:
    """Append this shell's process group to ``$GPTME_SHELL_PGID_FILE``.

    A subprocess subagent's parent sets the variable so that, when it has to
    SIGKILL a CLI that ignored SIGTERM, it can also kill the persistent shells
    and whatever they detached. Each shell runs in its own session
    (``start_new_session``), so its pid is its pgid, and killing the CLI's own
    group would miss it. A start marker is recorded alongside so the parent
    can tell the shell apart from an unrelated process that later reused its
    pid — via procfs on Linux, or ``ps`` start time without procfs (macOS).
    The bare pid is written only if no marker can be obtained.
    """
    path = os.environ.get("GPTME_SHELL_PGID_FILE")
    if not path or _is_windows:
        return
    start = _process_start_marker(pid)
    entry = f"{pid} {start}\n" if start is not None else f"{pid}\n"
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(entry)
    except OSError:
        logger.debug("could not record shell pgid in %s", path, exc_info=True)


_NO_TAKEOVER = (
    "[gptme] CDPATH or OLDPWD was readonly and no new bash could be started, "
    "so this command did not run."
)


class ShellSession:
    process: subprocess.Popen
    stdout_fd: int
    stderr_fd: int
    # Processes that cannot write to our stderr pipe.
    _cleared_processes: set[tuple[int, int]]
    delimiter: str
    start_marker: str  # Fix for Issue #408: Add start marker to prevent output mixing
    _cwd: str | None  # Workspace directory for this session (thread-safe)
    _memory_limit: int | None  # Address-space ceiling in bytes (None = off)
    _state_path: str | None  # cwd + exported-env snapshot, restored on restart
    _restart_notice: str | None  # pending note for the model about a restart
    _skipped_notice: str | None  # the same about commands that did not run
    _restarting: bool
    _starting: bool
    _closed: bool
    _list_interrupted: bool = False  # killed by interrupt_list, not replaced yet
    _interrupted_process: subprocess.Popen | None = None  # what it killed
    # The shell of the current call, and the `&` jobs it already had before it.
    _jobs_before: tuple[subprocess.Popen, dict[int, int | None]] | None = None
    # Whether the current or last statement of this run() went to the persistent
    # Bash; False while it runs on the TTY path's own ``bash -c``.
    _statement_in_shell: bool = False
    # Whether a command of the current call mentions PIPESTATUS.
    _reads_pipestatus: bool = False
    _command_deadline: float | None = None
    _active_output: tuple[list[str], list[str]] | None
    # Every command's (stdout, stderr) chunk lists for the ``run()`` in flight,
    # in order.  A promoted job adopts this capture instead of re-reading it.
    _capture_segments: list[tuple[list[str], list[str]]] | None
    _output_lock: threading.Lock
    _skip_os_chdir: bool

    def __init__(self, cwd: str | None = None) -> None:
        self._cwd = cwd
        # Pin the sandbox bind root to this session's initial workspace. Set
        # once per context, so a restart/promotion at the live cwd cannot widen
        # the sandbox to wherever the agent cd'd.
        pin_sandbox_root(cwd or get_sandbox_root())
        self._memory_limit = _get_memory_limit()
        self._restart_notice = None
        self._skipped_notice = None
        self._restarting = False
        self._starting = False
        # Set when a replacement shell could not be started during a call.
        self._restart_failed = False
        self._closed = False
        self._prior_jobs: dict[int, int] = {}
        self._prior_pgids: set[int] = set()
        # Serialize process replacement with external close, not command execution.
        self._lifecycle_lock = threading.RLock()
        # Held for a whole restart after an interrupt, setup commands included.
        self._interrupt_restart_lock = threading.RLock()
        self._active_output = None
        self._capture_segments = None
        self._terminal_echo = TerminalEcho()
        self._echo_muted = False
        self._foreground_capture: BackgroundJob | None = None
        self._capture_chars = 0
        self._echo_filters = (LiveEchoFilter(), LiveEchoFilter())
        self._output_lock = threading.Lock()
        # Snapshot at construction: promotion runs ``shell.run()`` on a worker
        # thread, and ``threading.Thread`` does not copy ContextVars, so a
        # later ``get_workspace_cwd()`` lookup in ``_set_cwd`` would miss the
        # server-session flag and ``os.chdir`` the whole process.
        self._skip_os_chdir = get_workspace_cwd() is not None
        self._state_path = self._create_state_file()
        try:
            self._init()
        except BaseException:
            if hasattr(self, "process"):
                self.close()
            elif self._state_path:
                # Setup failed before a process existed (bash missing, sandbox
                # unavailable): close() would not run, so drop the snapshot.
                for path in (self._state_path, self._state_path + ".tmp"):
                    try:
                        os.unlink(path)
                    except OSError:
                        pass
            raise

        # close on exit
        atexit.register(self.close)

    def variables(self) -> bytes | None:
        """Return supported user variables, or None when collection fails.

        Don't call while a command runs in this shell. See shell_state for the
        private transport, resource bounds and excluded runtime variables.
        """
        from .shell_state import collect_variables

        if self.process.poll() is not None or _is_windows or sys.platform == "darwin":
            return None
        return collect_variables(self, min(1_000_000, _get_max_output_bytes() // 4))

    def get_cwd(self) -> Path:
        """Return the persistent shell's effective working directory."""
        return Path(self._cwd or os.getcwd())

    def live_cwd(self) -> Path:
        """Return the process cwd if readable, else the last tracked cwd.

        Tracked cwd is only updated when a command finishes and emits its PWD
        marker. During a long ``cd dir; sleep ...`` the process has already
        changed directory, so promotion must seed the replacement shell from
        the live process cwd rather than the stale tracked value.
        """
        pid = getattr(self.process, "pid", None)
        if pid:
            live = _live_process_cwd(pid)
            if live and os.path.isdir(live):
                return Path(live)
        return self.get_cwd()

    def _set_cwd(self, cwd: str) -> None:
        """Synchronize the tracked cwd with the persistent shell."""
        if not cwd:
            logger.warning("pwd returned an empty working directory")
            return
        changed = cwd != self._cwd
        self._cwd = cwd
        # Preserve historical CLI behavior without process-wide chdir calls
        # after every command; server conversations use context-local cwd.
        if changed and get_workspace_cwd() is None and not self._skip_os_chdir:
            os.chdir(cwd)

    def _invalidate_cwd(self) -> None:
        """Forget cwd state when a command ends without a trusted marker."""
        self._cwd = None

    def _init(self):
        # Choose shell and process group settings based on platform
        if _is_windows:  # pragma: no cover - Windows only
            shell_cmd = [bash_cmd()]  # Git Bash or MSYS2, not the WSL launcher
            popen_kwargs: dict = process_tree_kwargs()  # No start_new_session
        else:
            shell_cmd = ["bash"]
            popen_kwargs = {
                "start_new_session": True,  # Create new process group for proper signal handling
            }
            if self._memory_limit is not None:
                shell_cmd = apply_memory_limit(shell_cmd, self._memory_limit)

        # Apply sandbox wrapper if GPTME_SANDBOX is set (env None → inherit).
        # The bind root is the pinned session workspace, never the live cwd.
        shell_cmd, sandbox_env = sandbox_shell_cmd(shell_cmd)
        self._shell_wrapped = shell_cmd[0] in ("bwrap", "firejail")
        self._command_parent: tuple[subprocess.Popen, int] | None = None

        with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError("Shell session is closed")
            # Whatever runs before the shell does cannot have inherited its pipes.
            self._cleared_processes = set()
            with suppress(OSError):  # no list: every command keeps the timed wait
                self._cleared_processes = _running_processes()
            try:
                self.process = subprocess.Popen(
                    shell_cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    bufsize=0,  # Unbuffered
                    universal_newlines=True,
                    # bash reads UTF-8; the locale default is cp1252 on Windows
                    encoding="utf-8",
                    cwd=self._cwd,  # Use explicit workspace dir (thread-safe)
                    env=sandbox_env,  # None → inherit; dict → sanitized env
                    **popen_kwargs,
                )
            except FileNotFoundError as e:
                # Popen also raises this for a deleted cwd or a missing
                # sandbox wrapper; only a missing bash gets the bash hint.
                if e.filename != "bash" or shutil.which("bash") is not None:
                    raise
                raise RuntimeError(_NO_BASH_MESSAGE) from e
            if _is_windows:  # pragma: no cover - Windows only
                track_process_tree(self.process)
            self._draining_pipes = False
        _record_shell_pgid(self.process.pid)
        # The running command shares the shell's process group. On low memory
        # the guard kills the whole group, shell included: killing only the
        # command's processes misses loops run by bash itself and commands
        # that `exec` over it. run() sees the shell die and starts a fresh one
        # (cwd and exports restored); the guard's reason goes in the output.
        process = self.process
        watch_memory(
            MemoryTarget(
                pgid=process.pid,
                label="the running shell command",
                kill=lambda: kill_group(process.pid),
                alive=lambda: process.poll() is None,
                on_killed=self._queue_restart_notice,
            )
        )
        assert self.process.stdout is not None
        assert self.process.stderr is not None
        self.stdout_fd = self.process.stdout.fileno()
        self.stderr_fd = self.process.stderr.fileno()
        self.delimiter = "END_OF_COMMAND_OUTPUT"
        self.start_marker = "START_OF_COMMAND_OUTPUT"

        # A shell that dies here cannot be fixed by restarting it.
        self._starting = True
        try:
            if not self._restarting:
                # Asked before any command can change $BASH, and of bash itself, since a
                # sandbox may have another one than Python finds.
                self._bash_path = self._run('builtin echo "$BASH"', output=False)[1]
            # After a restart, restore cwd and exported variables from the snapshot
            # taken after the last command the previous shell completed. Must run
            # first: the setup command below rewrites the snapshot with the new state.
            if self._restarting and self._has_state_snapshot():
                assert self._state_path is not None
                self._run(
                    f"source {shlex.quote(self._state_path)} >/dev/null 2>&1 || true",
                    output=False,
                )

            # suppress pagers, prevent editors from opening, unbuffer Python output.
            # `: ''` leaves `$_` empty, not naming gptme's own last argument.
            self._run(
                "export PAGER= GH_PAGER= GIT_PAGER=cat"
                " EDITOR=true GIT_EDITOR=true VISUAL=true"
                " PYTHONUNBUFFERED=1; : ''"
            )
        finally:
            self._starting = False

    @staticmethod
    def _create_state_file() -> str | None:
        if _is_windows:
            return None
        try:
            fd, path = tempfile.mkstemp(prefix="gptme-shell-state-", suffix=".sh")
            os.close(fd)
            return path
        except OSError as e:
            logger.warning(f"Could not create shell state snapshot file: {e}")
            return None

    def _has_state_snapshot(self) -> bool:
        state_path = getattr(self, "_state_path", None)
        if not state_path:
            return False
        try:
            return os.path.getsize(state_path) > 0
        except OSError:
            return False

    def _encode_command_payload(
        self, full_command: str, encoding: str, errors: str
    ) -> bytes:
        """Parse the whole block before executing it with stdin disconnected.

        Bash must consume the entire quoted argument before running ``eval``.
        All commands then inherit EOF rather than the queued completion protocol
        (gptme/gptme#5045). Unlike sourcing a host temporary file, this works in
        a sandbox's private /tmp and keeps top-level ``return`` invalid.
        """
        return f"builtin eval -- {shlex.quote(full_command)} </dev/null\n".encode(
            encoding, errors
        )

    def active_output(self) -> tuple[str, str]:
        """Return the output captured so far by the active pipe command."""
        with self._output_lock:
            if self._active_output is None:
                return "", ""
            stdout, stderr = self._active_output
            return (
                trim_blank_lines("".join(stdout)),
                trim_blank_lines("".join(stderr)),
            )

    def capture_segments(self) -> list[tuple[list[str], list[str]]] | None:
        """Return the append-only chunk lists of the ``run()`` in flight.

        One ``(stdout, stderr)`` pair per command, in execution order; a pair
        stops growing once the next one is appended.  ``None`` outside ``run()``.
        """
        return getattr(self, "_capture_segments", None)

    def _echo(self, text: str, stream: IO[str]) -> None:
        """Show command output on the terminal as it arrives."""
        echo_filter = self._echo_filters[stream is sys.stderr]
        self._terminal_echo.write(echo_filter.feed(text), stream)

    def _capture_output(
        self, target: list[str], text: str, *, stream: IO[str], output: bool
    ) -> None:
        """Capture one output chunk and optionally stream it to the terminal."""
        with self._output_lock:
            target.append(text)
        capture = self._foreground_capture
        if capture is not None and not self._restarting:
            self._capture_chars += len(text)
            # Cheap capture trigger, independent of tokenizer/presentation settings.
            # Small results stay RAM-only; the existing feeder replays the prefix
            # exactly once and sanitizes before the bounded writer sees it.
            if self._capture_chars > 64 * 1024 and not capture._spool_from_reader:
                if not adopt_foreground_capture(
                    capture, self.capture_segments(), origin="foreground_budget"
                ):
                    self._foreground_capture = None  # do not retry every chunk
        if output:
            self._echo(text, stream)

    def mute_terminal_echo(self) -> None:
        """Stop echoing to the terminal; the output is still captured."""
        self._echo_muted = True
        self._terminal_echo.muted = True

    def consume_restart_notice(self) -> str | None:
        """Return (and clear) the pending note about a shell restart, if any."""
        notice, self._restart_notice = getattr(self, "_restart_notice", None), None
        return notice

    def consume_skipped_notice(self) -> str | None:
        """Return (and clear) the note about commands that did not run, if any."""
        notice, self._skipped_notice = getattr(self, "_skipped_notice", None), None
        return notice

    def _queue_restart_notice(self, notice: str) -> None:
        existing = getattr(self, "_restart_notice", None)
        self._restart_notice = notice if not existing else existing + "\n" + notice

    def _restart_after_death(self, status: int | None, when: str) -> None:
        """Restart the shell after it died and queue a note for the model.

        Never re-runs the command that was in flight: it may have partially or
        fully executed (e.g. ``git commit && kill -9 $$``).
        """
        if getattr(self, "_closed", False):
            return
        if getattr(self, "_starting", False):
            raise RuntimeError(
                f"bash exited while starting ({_describe_exit_status(status)})"
                f" and cannot run commands: {self.process.args!r}"
            )
        logger.warning(
            "Warning: shell process died (%s, %s), restarting",
            _describe_exit_status(status),
            when,
        )
        restored = self._has_state_snapshot()
        # After a stop, earlier jobs live on and may still write to the old pipes.
        self.restart(preserve_jobs=self._list_interrupted)
        jobs = (
            "Earlier background jobs are still running, but the new shell cannot "
            "list or wait for them. Shell functions, aliases and unexported "
            "variables of the old shell are gone."
            if self._list_interrupted and self._live_prior_jobs()
            else "Shell functions, aliases, "
            "unexported variables and background jobs of the old shell are gone."
        )
        cwd = str(getattr(self, "_cwd", None) or os.getcwd())
        if restored:
            state = (
                f"Working directory ({cwd}) and exported variables were "
                "restored from a snapshot taken after the last completed "
                "command."
            )
        else:
            state = (
                f"Working directory was reset to {cwd}; environment variables "
                "exported by earlier commands are gone."
            )
        self._queue_restart_notice(
            f"Note: the shell exited ({_describe_exit_status(status)}) {when}, "
            f"so gptme started a fresh shell. {state} {jobs}"
        )
        # Cleared only once the note is queued: a second Ctrl+C inside
        # restart() leaves it set, so the next call's restart_after_interrupt
        # replaces the shell again and the note stays with the interrupt.
        self._list_interrupted = False

    # Whether the next command is the first of this call, or the first of a new shell,
    # whose $BASH_ENV may have set CDPATH.
    _cdpath_reset_due = True
    _bash_path = "bash"  # until bash has said where it is

    def run(
        self,
        code: str,
        output=True,
        timeout: float | None = None,
        *,
        capture: BackgroundJob | None = None,
        _commands: list[str] | None = None,
    ) -> tuple[int | None, str, str]:
        """Runs a command in the shell and returns the output."""
        # Establish ownership before parsing, which can outlast promotion.
        # The adopter holds this list independently after run() releases it.
        self._capture_segments = []
        self._foreground_capture = capture
        self._capture_chars = 0
        self._terminal_echo = TerminalEcho()
        self._terminal_echo.muted = self._echo_muted
        self._echo_filters = (LiveEchoFilter(), LiveEchoFilter())
        self._statement_in_shell = False
        self._cdpath_reset_due = True
        self._command_deadline = None
        # Jobs of earlier calls, taken before parsing: a stop that lands while
        # this call is still parsing must spare them, and the snapshot kept from
        # the previous call lacks the jobs that call started.
        process = self.process
        protected_pids = (
            None if _is_windows else _snapshot_descendants(self._command_parent_pid())
        )
        self._jobs_before = (process, protected_pids or {})
        result: tuple[int | None, str, str] | None = None
        error_text: str | None = None
        try:
            commands = split_commands(code) if _commands is None else _commands
            result = self._run_commands(commands, output=output, timeout=timeout)
            return result
        except BaseException as exc:
            # Finalization seals the capture before a promoted worker publishes.
            error_text = str(exc)
            raise
        finally:
            self._foreground_capture = None
            if capture is not None:
                with capture._capture_lock:
                    if capture._spool_from_reader:
                        capture.process.finish(
                            result[0]
                            if result is not None and result[0] is not None
                            else -1
                        )
                        complete_adopted_job(
                            capture,
                            error_text=error_text,
                            partial_reason=(
                                "foreground_error"
                                if result is None
                                else "foreground_byte_cap"
                                if result[0] == -125
                                else "foreground_timeout"
                                if result[0] == -124
                                else None
                            ),
                            notify=False,
                        )
            self._capture_segments = None
            self._terminal_echo.finish()

    def _command_parent_pid(self) -> int:
        """Pid of the Bash that parents commands; differs from Popen under a sandbox."""
        process = self.process
        if not getattr(self, "_shell_wrapped", False):
            return process.pid
        cached = self._command_parent
        if cached is not None and cached[0] is process:
            return cached[1]
        pid = _command_parent_pid(process.pid)
        if pid != process.pid:
            self._command_parent = (process, pid)
        return pid

    def _shell_chain(self) -> list[int]:
        """The Popen pid, any sandbox wrappers under it, and the Bash below them."""
        parent, current = self._command_parent_pid(), self.process.pid
        chain = [current]
        while current != parent and len(chain) < 5:
            children = _child_pids(current)
            if len(children) != 1:
                break
            current = children[0]
            chain.append(current)
        return chain

    def _run_commands(
        self, commands: list[str], output: bool, timeout: float | None
    ) -> tuple[int | None, str, str]:
        # Protect only jobs that predate this call, regardless of how the
        # script splits into commands. Windows does not use this recovery path.
        # run() took the snapshot before parsing.
        assert self._jobs_before is not None
        process, snapshot = self._jobs_before
        protected_pids: dict[int, int | None] | None = None if _is_windows else snapshot
        res_code: int | None = None
        res_stdout, res_stderr = "", ""
        self._restart_failed = False
        self._skipped_notice = None
        self._reads_pipestatus = any("PIPESTATUS" in cmd for cmd in commands)
        reset_errexit = True
        for i, cmd in enumerate(commands):
            res_cur = self._run(
                cmd,
                output=output,
                timeout=timeout,
                # A replacement shell cannot have any of the original jobs.
                protected_pids=protected_pids if self.process is process else None,
                reset_errexit=reset_errexit,
            )
            reset_errexit = False
            res_code = res_cur[0]
            res_stdout += res_cur[1]
            res_stderr += res_cur[2]
            if res_code == -125 and not self._command_needs_tty(cmd):
                # Byte-cap killpg takes bash down before a cwd marker. Timeout
                # (-124) now keeps bash alive (or restores from the snapshot
                # on the stuck-bash fallback), so do not wipe a verified cwd.
                self._invalidate_cwd()
            if self._restart_failed and not self._closed and i + 1 < len(commands):
                # Running on would raise, and lose the output collected so far.
                # A closed session still raises: that is a cancellation.
                res_stderr += "\n[gptme] The remaining commands were not run.\n"
                res_code = res_code or -1
            elif res_code != 0 and i + 1 < len(commands):
                # The result shows the whole script as run. Without this, a grep
                # that finds nothing reads as a failure of the tests after it.
                self._skipped_notice = _skipped_commands_notice(
                    cmd, len(commands) - i - 1
                )
            if res_code != 0:
                break
        # Trim presentation-only blank lines after concatenation: each command's
        # trailing/leading newlines may be meaningful inside the combined stream.
        return res_code, trim_blank_lines(res_stdout), trim_blank_lines(res_stderr)

    def _can_use_tty(self) -> bool:
        # TTY commands run outside the persistent shell's sandbox.
        return (
            not _is_windows
            and sys.stdin.isatty()
            and not SandboxConfig.from_env().enabled
        )

    def _needs_tty(self, command: str, *, _commands: list[str] | None = None) -> bool:
        """Check if a command needs a TTY (e.g. sudo password prompt) and we're interactive."""
        commands = split_commands(command) if _commands is None else _commands
        return any(self._command_needs_tty(cmd) for cmd in commands)

    def _command_needs_tty(self, command: str) -> bool:
        """Check whether one command is routed through the interactive TTY path."""
        if not self._can_use_tty():
            return False
        return shell_tty.asks_for_password(command)

    def _run_with_tty(
        self,
        command: str,
        output: bool = True,
        timeout: float | None = None,
        *,
        trim_output: bool = True,
        has_state: bool = False,
    ) -> tuple[int | None, str, str]:
        """Run a command with /dev/tty as stdin for interactive password prompts (e.g. sudo).

        Used for commands like sudo that need a real terminal to prompt for passwords.
        Runs as a separate subprocess in the current working directory. With
        ``has_state``, the command sets all variables itself.
        """
        logger.debug(f"Shell: Running with TTY stdin: {command[:200]}")
        try:
            tty_stdin = open("/dev/tty", "rb")
        except OSError:
            # /dev/tty is unavailable (CI, non-TTY container, etc.).  Don't fall
            # back to _run_pipe: that uses the persistent bash session, so shell
            # builtins like 'exit' would kill the session and deadlock the
            # delimiter-read loop.  Instead keep spawning a fresh subprocess (which
            # is what this method does) but with /dev/null as stdin — sudo won't
            # be able to prompt for a password, but non-interactive commands work
            # correctly and the pipe EOF is always clean.
            logger.warning("Could not open /dev/tty, using /dev/null as stdin")
            tty_stdin = open("/dev/null", "rb")

        try:
            # Inherit session env overrides so sudo commands behave consistently
            # (e.g. no pager, consistent EDITOR) with commands run via _run_pipe
            session_env = os.environ.copy()
            for name in GREP_VARIABLES:
                session_env.pop(name, None)
            session_env.update(
                {
                    "PAGER": "",
                    "GH_PAGER": "",
                    "GIT_PAGER": "cat",
                    "EDITOR": "true",
                    "GIT_EDITOR": "true",
                    "VISUAL": "true",
                    "PYTHONUNBUFFERED": "1",
                }
            )
            if has_state:
                # The state has every exported variable. One that the shell has
                # unset must not come back from gptme's own environment.
                session_env = {"PATH": session_env.get("PATH", os.defpath)}
            shell_cmd = ["bash", "-c", command]
            if self._memory_limit is not None:
                shell_cmd = apply_memory_limit(shell_cmd, self._memory_limit)
            proc = subprocess.Popen(
                shell_cmd,
                stdin=tty_stdin,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                # Don't use start_new_session=True here - we need to inherit the
                # controlling terminal so sudo can prompt for passwords
                cwd=self._cwd or os.getcwd(),
                env=session_env,
            )
            assert proc.stdout is not None and proc.stderr is not None

            from queue import Empty, Queue

            # Use threads to drain stdout and stderr concurrently — the same
            # mechanism as communicate(), but with real-time printing as data
            # arrives. A blocking read on a quiet stream is unreliable when
            # /dev/tty is the child's stdin and the process produces no output
            # before exiting. Poll via `_wait_readable` (not `select.select`)
            # so descriptors >= FD_SETSIZE still work; see gptme/gptme#3715.
            # Bounded, so that a flood waits in the pipe and not in memory.
            data_q: Queue[tuple[str, bytes] | None] = Queue(maxsize=64)
            max_output_bytes = _get_max_output_bytes()
            output_bytes = 0

            stop_readers = threading.Event()

            def _reader(src: IO[bytes], tag: str) -> None:
                fd = src.fileno()
                try:
                    while True:
                        readable = _wait_readable([fd], 0.1)
                        if not readable:
                            if stop_readers.is_set():
                                break
                            continue
                        chunk = os.read(fd, 2**16)
                        if not chunk:
                            break
                        data_q.put((tag, chunk))
                except OSError:
                    if not stop_readers.is_set():
                        raise
                finally:
                    data_q.put(None)  # one sentinel per thread

            t_out = threading.Thread(
                target=_reader, args=(proc.stdout, "out"), daemon=True
            )
            t_err = threading.Thread(
                target=_reader, args=(proc.stderr, "err"), daemon=True
            )
            t_out.start()
            t_err.start()

            stdout_chunks: list[str] = []
            stderr_chunks: list[str] = []
            decoders = {
                "out": codecs.getincrementaldecoder("utf-8")(errors="replace"),
                "err": codecs.getincrementaldecoder("utf-8")(errors="replace"),
            }
            sentinels = 0
            exited_at: float | None = None
            exit_code: int | None = None
            start_time = time.monotonic() if timeout is not None else None

            def append_text(tag: str, text: str) -> None:
                if not text:
                    return
                if tag == "out":
                    stdout_chunks.append(text)
                    if output:
                        self._echo(text, sys.stdout)
                else:
                    stderr_chunks.append(text)
                    if output:
                        self._echo(text, sys.stderr)

            def consume(item: tuple[str, bytes] | None) -> None:
                nonlocal sentinels, output_bytes
                if item is None:
                    sentinels += 1
                    return

                tag, chunk = item
                kept = max(0, max_output_bytes - output_bytes)
                output_bytes += len(chunk)
                chunk = chunk[:kept]
                append_text(tag, decoders[tag].decode(chunk))

            def finish_readers(*, stop: bool = False, killed: bool = False) -> None:
                if stop:
                    stop_readers.set()
                    t_out.join(timeout=0.2)
                    t_err.join(timeout=0.2)
                    # Drain data already enqueued by the threads before closing
                    # pipes, so we don't discard output they buffered during the
                    # grace window.
                    while True:
                        try:
                            consume(data_q.get_nowait())
                        except Empty:
                            break
                    if proc.stdout is not None:
                        proc.stdout.close()
                    if proc.stderr is not None:
                        proc.stderr.close()
                t_out.join()
                t_err.join()
                while True:
                    try:
                        consume(data_q.get_nowait())
                    except Empty:
                        break
                for tag, decoder in decoders.items():
                    append_text(tag, decoder.decode(b"", final=True))
                # Here, because the last drain can pass the limit too.
                if output_bytes > max_output_bytes:
                    cap_mib = max_output_bytes / (1024 * 1024)
                    suffix = ", process killed" if killed else ""
                    append_text(
                        "out", f"\n[output truncated at {cap_mib:.0f} MiB{suffix}]\n"
                    )

            def stop_command() -> None:
                """Stop the command, and say so if a part of it can't be stopped."""
                left = _stop_process_tree(proc)
                finish_readers(stop=True, killed=True)
                # With the pipes closed, a program that still writes ends by itself.
                deadline = time.monotonic() + 0.5
                while left and time.monotonic() < deadline:
                    time.sleep(0.05)
                    left = [pid for pid in left if _belongs_to_another_user(pid)]
                if left:
                    pids = " ".join(map(str, left))
                    append_text(
                        "err",
                        "\n[gptme] Still running, because only root can stop it: "
                        f"process {pids}\n",
                    )

            try:
                while sentinels < 2 or exit_code is None:
                    if output_bytes > max_output_bytes:
                        break
                    # The caller timeout applies while the direct child is running.
                    # Once it exits, use the separate post-exit grace below: a
                    # descendant retaining the pipes must not turn success into -124.
                    if (
                        exit_code is None
                        and timeout is not None
                        and start_time is not None
                    ):
                        elapsed = time.monotonic() - start_time
                        if elapsed >= timeout:
                            polled = proc.poll()
                            if polled is None:
                                stop_command()
                                return (
                                    -124,
                                    trim_blank_lines("".join(stdout_chunks))
                                    if trim_output
                                    else "".join(stdout_chunks),
                                    trim_blank_lines("".join(stderr_chunks))
                                    if trim_output
                                    else "".join(stderr_chunks),
                                )
                            # Child exited just before the deadline; honour
                            # the real exit code rather than returning -124.
                            exit_code = polled
                            exited_at = time.monotonic()
                            continue
                        get_timeout = min(0.05, timeout - elapsed)
                    else:
                        get_timeout = 0.05

                    try:
                        consume(data_q.get(timeout=get_timeout))
                    except Empty:
                        pass

                    if exit_code is None:
                        polled = proc.poll()
                        if polled is not None:
                            exit_code = polled
                            exited_at = time.monotonic()
                    elif exited_at is not None and time.monotonic() - exited_at >= 1.0:
                        # Bound the total post-exit drain time: a background
                        # descendant may retain and continuously write to a pipe.
                        stop_readers.set()
                        break
            except KeyboardInterrupt:
                print()
                # In the TUI, Ctrl+C reaches only this thread, not the command.
                stop_command()
                partial_stdout = trim_blank_lines("".join(stdout_chunks))
                partial_stderr = trim_blank_lines("".join(stderr_chunks))
                raise KeyboardInterrupt((partial_stdout, partial_stderr)) from None

            if output_bytes > max_output_bytes:
                stop_command()
                return -125, "".join(stdout_chunks), "".join(stderr_chunks)

            if exit_code is None:
                exit_code = proc.wait()
            # A background descendant may retain the pipes. Signal the readers
            # after the grace; each reader still consumes one final readable
            # chunk so data already buffered in the pipe is not discarded.
            finish_readers(stop=sentinels < 2)
        finally:
            tty_stdin.close()

        return (
            exit_code,
            trim_blank_lines("".join(stdout_chunks))
            if trim_output
            else "".join(stdout_chunks),
            trim_blank_lines("".join(stderr_chunks))
            if trim_output
            else "".join(stderr_chunks),
        )

    def detach(self) -> None:
        """Retire this shell from foreground use without stopping its process."""
        # Detachment is not closure: the in-flight run may still be parsing,
        # moving between commands, or recovering its shell process.
        # The in-flight worker still calls _set_cwd when the command finishes.
        # Freeze process-wide chdir so a later `cd` cannot jump the CLI cwd
        # after a replacement shell has already taken over.
        self._skip_os_chdir = True
        atexit.unregister(self.close)

    def _run(
        self,
        command: str,
        output=True,
        tries=0,
        timeout: float | None = None,
        *,
        protected_pids: dict[int, int | None] | None = None,
        reset_errexit: bool = True,
    ) -> tuple[int | None, str, str]:
        # Use TTY-based execution for interactive sudo commands
        tty = self._command_needs_tty(command)
        outer, self._statement_in_shell = self._statement_in_shell, not tty
        if tty:
            return self._run_with_tty_and_state(
                command,
                output=output,
                timeout=timeout,
                protected_pids=protected_pids,
                reset_errexit=reset_errexit,
            )
        result = self._run_pipe(
            command,
            output=output,
            tries=tries,
            timeout=timeout,
            protected_pids=protected_pids,
            reset_errexit=reset_errexit,
        )
        # Idle again: a Ctrl+C before the next statement must not kill Bash, unless
        # this was the setup of a restart inside `outer`. An interrupt skips this.
        self._statement_in_shell = outer
        return result

    def _run_with_tty_and_state(
        self,
        command: str,
        *,
        output: bool,
        timeout: float | None,
        protected_pids: dict[int, int | None] | None,
        reset_errexit: bool,
    ) -> tuple[int | None, str, str]:
        """Run a command in a Bash with a terminal as if this shell had run it."""
        # The last argument of this command cannot be recovered here. Clear the
        # persistent value before running it, even if it fails or is interrupted,
        # rather than reuse a stale path.
        clear_last_arg = "builtin : ''"

        def set_result(status: int | None) -> str:
            # For a later `[ ${PIPESTATUS[0]} -eq 0 ]`, also in the next call.
            code = 1 if status is None else abs(status)
            return (
                f"{clear_last_arg}; __gptme_rc={code}; __gptme_pipe=({code}); "
                f"{shell_tty.RESTORE_PIPESTATUS}"
            )

        def not_run(why: str) -> tuple[int, str, str]:
            self._run_pipe(set_result(1), output=False, reset_errexit=reset_errexit)
            return -1, "", f"[gptme] Not run: {why}\n"

        if shell_tty.needs_background_pid(command):
            return not_run(
                "$! can't be passed on to a line with sudo. "
                "Save it on a line before that: pid=$!",
            )
        # A directory of our own: the command runs as root and may empty /tmp. A file
        # written again after that is still private in here, or is not written at all.
        with tempfile.TemporaryDirectory(
            prefix="gptme-sudo-state-", ignore_cleanup_errors=True
        ) as private_dir:
            state = os.path.join(private_dir, "state")
            script = os.path.join(private_dir, "script")
            # Until there is a result, the command counts as interrupted.
            self._run_pipe(
                f"{shell_tty.save_state(state)}; {set_result(130)}",
                output=False,
                protected_pids=protected_pids,
                reset_errexit=reset_errexit,
            )
            runner = None
            if shell_tty.is_complete(state):
                runner = shell_tty.write_script(command, state, script)
            if runner is None:
                # With its variables empty, the command could mean something else.
                return not_run("could not pass on the shell's variables.")
            result = self._run_with_tty(
                runner,
                output=output,
                timeout=timeout,
                trim_output=False,
                has_state=True,
            )
            if shell_tty.is_complete(state):
                self._run_pipe(
                    f"{shell_tty.load_state(state)}; {clear_last_arg}; "
                    f"{shell_tty.RESTORE_PIPESTATUS}",
                    output=False,
                    reset_errexit=False,
                )
            else:
                status, stdout, stderr = result
                self._run_pipe(set_result(status), output=False, reset_errexit=False)
                notice = (
                    "[gptme] The command ran, but what it changed in the shell "
                    "(variables, directory) is lost.\n"
                )
                result = status, stdout, stderr + notice
        return result

    def _run_pipe(
        self,
        command: str,
        output=True,
        tries=0,
        timeout: float | None = None,
        *,
        protected_pids: dict[int, int | None] | None = None,
        reset_errexit: bool = True,
    ) -> tuple[int | None, str, str]:
        assert self.process.stdin
        # Diagnostic logging for Issue #408: Log command start
        logger.debug(f"Shell: Running command: {command[:200]}")

        # The shell may have died between commands (external kill or OOM).
        # Nothing has been sent yet, so restarting here cannot double-execute
        # anything. An explicit close is terminal: reviving a shell removed by
        # SESSION_END would leak an unregistered process.
        if getattr(self, "_closed", False):
            raise RuntimeError("Shell session is closed")
        # Look for a dead shell first: interrupt_list sets the flag before it
        # kills, so a shell it killed is never mistaken for one that just died.
        dead = self.process.poll() is not None or self.process.stdin.closed
        if self._list_interrupted and not getattr(self, "_restarting", False):
            # Stopped between two commands of this call: start no more of them.
            # _init's own setup commands still run while it replaces the shell.
            return -signal.SIGKILL, "", ""
        if dead:
            self._restart_after_death(self.process.returncode, "before this command")
            protected_pids = None
            assert self.process.stdin
        # Taken after the restart above, since a new shell needs the reset again.
        reset_cdpath, self._cdpath_reset_due = self._cdpath_reset_due, False

        # No per-command stdin rewrite: _encode_command_payload runs the whole
        # block as `eval ... </dev/null`, so every command (background jobs
        # included) already reads EOF. Rewriting `|` by string scan broke
        # `case a|b)`, `[[ =~ (a|b) ]]` and `|&` pipelines.

        # Issue #408: Drain any leftover stderr from previous commands BEFORE sending new command
        # This ensures we don't mix stderr from previous commands with the current one
        if _is_windows:  # pragma: no cover - Windows only
            # Windows: use non-blocking read to drain stderr
            nonblocking = set_nonblocking(self.stderr_fd)
            try:
                while True:
                    if not nonblocking and pipe_bytes_available(self.stderr_fd) == 0:
                        break  # nothing ready: a read would block
                    try:
                        pre_drain_data = os.read(self.stderr_fd, 2**16).decode(
                            "utf-8", errors="replace"
                        )
                        if not pre_drain_data:
                            break
                        if pre_drain_data.strip():
                            logger.debug(
                                f"Shell: Pre-command stderr drain: {pre_drain_data[:80]}"
                            )
                    except BlockingIOError:
                        break
                if nonblocking:
                    os.set_blocking(self.stderr_fd, True)
            except OSError:
                pass
        else:
            assert select is not None
            while True:
                pre_drain_rlist = _wait_readable([self.stderr_fd], 0)
                if not pre_drain_rlist:
                    break
                pre_drain_data = os.read(self.stderr_fd, 2**16).decode(
                    "utf-8", errors="replace"
                )
                if not pre_drain_data:
                    break
                # Discard leftover stderr from previous commands
                if pre_drain_data.strip():
                    logger.debug(
                        f"Shell: Pre-command stderr drain: {pre_drain_data[:80]}"
                    )

        # Generate per-command markers so command output cannot spoof the
        # control record parsed below (Issue #408).
        cmd_id = f"{time.time_ns()}"
        start_marker_pattern = f"{self.start_marker}_{cmd_id}"
        delimiter_pattern = f"{self.delimiter}_{cmd_id}"

        # Scope errexit to one run(), not one top-level line. Reset before the
        # next call, even if the previous one stopped before its last command
        # (e.g. `set -e; false && true`, which fails without killing Bash).
        full_command = "builtin set +e\n" if reset_errexit else ""
        full_command += f"echo {start_marker_pattern}\n"
        # The guards judge one command at a time, so none may leave these variables set
        # for a later grep. A reset could be undone (a DEBUG trap, a function named
        # `builtin`), readonly can't. The first command of the shell is gptme's own;
        # `unset` is for what a startup file set. This is not for a command that replaces
        # the shell or defines a function named grep: no reset holds against those.
        variables = " ".join(GREP_VARIABLES)
        full_command += f"unset {variables} 2>/dev/null || :; readonly {variables}\n"
        # Capture the status before querying the physical cwd. Hex gives
        # arbitrary valid path bytes a portable, single-line encoding.
        # Snapshot cwd + exported env before reporting completion. This
        # closes the race where run() returned and the shell died before
        # the state from the successful command reached the snapshot.
        snapshot = ""
        snapshot_trap = ""
        restore_trap = ""
        if self._state_path:
            snapshot = _shell_state_snapshot_cmd(self._state_path) + "; "
            snapshot_trap = _inflight_state_trap(
                self._state_path, keep_pipestatus=self._reads_pipestatus
            )
            restore_trap = (
                'eval "${__gptme_old_debug:-trap - DEBUG}"; unset __gptme_old_debug; '
            )
        # Git Bash's own form (/c/Users/me) is not a path Python can open.
        # Cygwin's bash has no ``pwd -W``, but it has cygpath.
        pwd = "builtin pwd -P"
        if _is_windows:  # pragma: no cover - Windows only
            pwd = "{ builtin pwd -W || cygpath -am . || builtin pwd -P; } 2>/dev/null"
        full_command += snapshot_trap
        # Tracing the user turned on (`set -x`, `set -v`) is paused while the
        # wrapper itself runs. Otherwise bash echoes the wrapper, completion
        # marker included, to stderr around every command. `test`, not `[`: only
        # _FAST_BASH_BUILTINS pass the DEBUG trap without a new snapshot, and one
        # here would overwrite the state that a restart is about to restore.
        full_command += (
            'test -z "${__gptme_trace:-}" || builtin set "-$__gptme_trace"; '
        )
        # The wrapper's own commands changed `$_`: give the user's command the last
        # argument of the user's previous one. On the same line as the above, because
        # `set -v` prints every line that is read after it.
        full_command += '{ builtin : "${__gptme_last_arg:-}"; } 2>/dev/null'
        if "PIPESTATUS" in command:
            full_command += f"; {shell_tty.RESTORE_PIPESTATUS}"
        full_command += f"\n{command}\n"
        full_command += (
            '{ __gptme_rc=$? __gptme_last_arg=$_ __gptme_pipe=("${PIPESTATUS[@]}"); '
            "__gptme_trace=${-//[!vx]/}; builtin set +vx; } "
            "2>/dev/null; "
            f"{restore_trap}"
            f"{snapshot}"
            f"__gptme_pwd=$({pwd} | od -An -v -tx1 | "
            "tr -d ' \n'); __gptme_pwd=${__gptme_pwd%0a}; builtin printf "
            f'"ReturnCode:%s PWDHEX:%s {delimiter_pattern}\\n" '
            '"$__gptme_rc" "$__gptme_pwd"\n'
        )
        # Write via os.write so a BrokenPipeError reports how many bytes the
        # kernel accepted. TextIOWrapper.write() can buffer, then flush() raise,
        # which would look like "never received" after a partial delivery.
        encoding = getattr(self.process.stdin, "encoding", None) or "utf-8"
        errors = getattr(self.process.stdin, "errors", None) or "strict"
        payload = self._encode_command_payload(full_command, encoding, errors)
        # CDPATH and cdable_vars send `cd src` to another folder than ./src. They are only
        # reset, because `CDPATH= cd -- "$dir"` is common and fails if it is readonly. If a
        # command made it readonly, a new bash takes over, with the exports and the folder;
        # hence a line of its own, before the block that is read as a whole.
        # Only once per call: its lines are one script, and one may set CDPATH for the next.
        # Someone who starts gptme with a CDPATH keeps it: `cd src` is not trusted then.
        if reset_cdpath and "CDPATH" not in os.environ:
            bash = shlex.quote(self._bash_path.strip()).encode(encoding, errors)
            payload = (
                # `unset -v` follows a name reference: `declare -n CDPATH=PATH`. And with
                # `declare -n OLDPWD=CDPATH`, each `cd` sets CDPATH.
                b"builtin shopt -u cdable_vars; { "
                b"! builtin test -R CDPATH || builtin unset -n CDPATH; } 2>/dev/null && "
                b"{ ! builtin test -R OLDPWD || builtin unset -n OLDPWD; } 2>/dev/null && "
                b"builtin unset -v CDPATH 2>/dev/null || "
                # The new bash says this, once it has taken over.
                b"{ __gptme_notice='[gptme] CDPATH or OLDPWD was readonly, so a new bash took over. "
                b"Functions, aliases, unexported variables, shell options and traps are "
                b"gone.'; __gptme_jobs=$(builtin jobs -pr); "
                b'builtin test -z "$__gptme_jobs" || '
                b"__gptme_notice+=$'\\n[gptme] Earlier background jobs still run, but this "
                b"shell cannot list or wait for them.'; "
                # For _finish_worker_shell: each job with its start time, field 22 of
                # its stat file, since a finished job's number can be given out again.
                b"while IFS= builtin read -r __gptme_pid; do "
                b'{ IFS= builtin read -r __gptme_stat <"/proc/$__gptme_pid/stat"; } '
                b"2>/dev/null || builtin continue; "
                b"IFS=' ' builtin read -ra __gptme_stat <<<\"${__gptme_stat##*) }\"; "
                b'__gptme_prior_jobs+=" $__gptme_pid/${__gptme_stat[19]}"; '
                b'done <<<"$__gptme_jobs"; '
                # Not through `env`, which the command's PATH may not have.
                b"builtin export __gptme_prior_jobs __gptme_notice; "
                # If no bash can take over, this shell must not go on. With `execfail` it
                # lives long enough to say why.
                # `-p`: it reads no $BASH_ENV, BASHOPTS or function, which could set CDPATH
                # again. Later bashes still do, since `set +p` ends that mode here.
                b"builtin shopt -s execfail; builtin exec " + bash + b" -p; "
                b"builtin echo '"
                + _NO_TAKEOVER.encode()
                + b"' >&2; builtin exit 1; }\n"
                # The new bash got an exported CDPATH along, but can unset it.
                b"builtin set +p; builtin shopt -u cdable_vars && "
                b"builtin unset -v CDPATH || builtin exit 1; "
                b"builtin export -n __gptme_prior_jobs; "
                b'builtin test -z "${__gptme_notice:-}" || '
                b'{ builtin echo "$__gptme_notice" >&2; builtin unset -v __gptme_notice; }\n'
            ) + payload
        sent = 0
        fd = self.process.stdin.fileno()
        try:
            while sent < len(payload):
                try:
                    sent += os.write(fd, payload[sent:])
                except InterruptedError:
                    continue
        except BrokenPipeError:
            # Retry only if the kernel accepted zero bytes. A short write may
            # already have delivered a complete statement (newline inside the
            # first PIPE_BUF), so re-sending would double-execute.
            status = self.process.poll()
            if self._list_interrupted and not getattr(self, "_restarting", False):
                return -signal.SIGKILL, "", ""
            if tries == 0 and sent == 0:
                self._restart_after_death(status, "before this command was received")
                return self._run_pipe(
                    command,
                    output=output,
                    tries=tries + 1,
                    timeout=timeout,
                    reset_errexit=reset_errexit,
                )
            if tries == 0:
                self._restart_after_death(
                    status, "during this command — not re-run, it may have executed"
                )
                return (status if status is not None else -1), "", ""
            raise

        # Issue #408: Track whether we've seen the start marker for this command
        seen_start_marker = False

        stdout: list[str] = []
        stderr: list[str] = []
        self._active_output = (stdout, stderr)
        segments = getattr(self, "_capture_segments", None)
        # Recovery setup must not replace or extend the outer user's capture.
        if segments is not None and not self._restarting:
            segments.append((stdout, stderr))
        return_code: int | None = None
        start_time = time.time() if timeout else None
        # Recovery setup runs without a timeout and must not replace the
        # deadline of the user's statement.
        if not self._restarting:
            self._command_deadline = (
                start_time + timeout
                if start_time is not None and timeout is not None
                else None
            )
        max_output_bytes = _get_max_output_bytes()

        # Each pipe keeps incomplete UTF-8 sequences across reads. Reset for
        # every command so an unfinished sequence cannot leak into the next one.
        # Hold direct references: if the shell dies mid-command and is restarted,
        # `_init()` runs commands that rebuild `self._output_decoders` for the
        # *new* pipe descriptors. Flushing by the old fd afterwards would raise
        # KeyError (fd numbers not reused) or drop the old shell's incomplete
        # sequence (fd numbers reused), so the tail flush must use the decoders
        # this command actually read with.
        stdout_fd, stderr_fd = self.stdout_fd, self.stderr_fd
        stdout_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        stderr_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._output_decoders = {
            stdout_fd: stdout_decoder,
            stderr_fd: stderr_decoder,
        }
        reader = self._read_output_windows if _is_windows else self._read_output_unix
        result = reader(
            command,
            output,
            stdout,
            stderr,
            return_code,
            seen_start_marker,
            start_marker_pattern,
            delimiter_pattern,
            start_time,
            timeout,
            max_output_bytes,
            protected_pids=protected_pids,
        )
        # Between statements no command is timing: a promotion landing there
        # reports the full budget of the next one, not this one's spent deadline.
        if not self._restarting:
            self._command_deadline = None
        # The Windows reader has joined its producer threads before returning.
        # Flush a genuinely incomplete final sequence using the same replacement
        # policy as invalid bytes, even when a dead shell changed its pipe fds.
        out_tail = stdout_decoder.decode(b"", final=True)
        err_tail = stderr_decoder.decode(b"", final=True)
        self._capture_output(stdout, out_tail, stream=sys.stdout, output=output)
        self._capture_output(stderr, err_tail, stream=sys.stderr, output=output)
        # Readers format their return values, but these capture buffers retain
        # exact command boundaries (including decoder tails). run() trims once.
        return result[0], "".join(stdout), "".join(stderr)

    def _decode_output(self, fd: int, raw: bytes) -> str:
        # Direct reader tests and recovery helpers can bypass _run_pipe.
        if not hasattr(self, "_output_decoders"):
            self._output_decoders = {}
        if fd not in self._output_decoders:
            self._output_decoders[fd] = codecs.getincrementaldecoder("utf-8")(
                errors="replace"
            )
        return self._output_decoders[fd].decode(raw)

    def _read_output_windows(
        self,
        command: str,
        output: bool,
        stdout: list[str],
        stderr: list[str],
        return_code: int | None,
        seen_start_marker: bool,
        start_marker_pattern: str,
        delimiter_pattern: str,
        start_time: float | None,
        timeout: float | None,
        max_output_bytes: int = _DEFAULT_MAX_OUTPUT_BYTES,
        *,
        protected_pids: dict[int, int | None] | None = None,
    ) -> tuple[int | None, str, str]:
        """Read command output on Windows using threads with non-blocking I/O."""
        from queue import Empty, Queue

        stdout_queue: Queue[str] = Queue()
        stderr_queue: Queue[str] = Queue()
        stop_event = threading.Event()

        # Shared byte counter so the producer threads stop enqueueing once the
        # cap is reached — otherwise a fast-output command can buffer unbounded
        # data in the queues ahead of the consumer (Greptile P1). Bytes, not
        # decoded characters, so multibyte UTF-8 cannot exceed the cap 3-4x.
        cap_state = {"bytes": 0, "over": False}
        cap_lock = threading.Lock()

        # Track the start marker for the stdout producer so it does not count
        # the shell-injected START_OF_COMMAND_OUTPUT line (and any pre-marker
        # output) against the cap.  Mirrors the Unix path's marker exclusion.
        # Use a list so the closure can mutate it from the producer thread.
        _producer_seen_start = [False]

        def read_stream(fd: int, queue: Queue[str]) -> None:
            nonblocking = set_nonblocking(fd)
            # A background process can keep a pipe continuously readable, so
            # `os.read` never raises BlockingIOError and a stop_event check only
            # in that branch would let this reader outlive the command. It would
            # then compete with the next command's reader for a reused
            # descriptor and divert that command's output into this abandoned
            # queue (Greptile P1). Check stop_event after each successful
            # read+enqueue so the final buffered bytes are still delivered.
            while not cap_state["over"]:
                try:
                    # Only Windows Python < 3.12 leaves the pipe blocking.
                    nothing_ready = not nonblocking and pipe_bytes_available(fd) == 0
                    if nothing_ready:  # pragma: no cover - Windows < 3.12 only
                        # Python < 3.12: pipes cannot be non-blocking, so only
                        # read what is ready. A blocked os.read could not be
                        # stopped and would take the next command's output.
                        if stop_event.is_set():
                            break
                        time.sleep(0.01)
                        continue
                    raw = os.read(fd, 2**16)
                    if not raw:
                        break
                    data = self._decode_output(fd, raw)

                    # Exclude shell protocol markers from byte accounting on
                    # stdout (mirrors the Unix path).  Pre-marker bytes (e.g.
                    # leftover output from a prior command, the start-marker
                    # line itself) are not counted so a command whose real
                    # output is exactly max_output_bytes does not trip the cap
                    # on Windows when Unix would not (bob-ai-review P2).
                    if fd == self.stdout_fd:
                        countable = raw
                        if not _producer_seen_start[0]:
                            if start_marker_pattern in data:
                                _producer_seen_start[0] = True
                                raw_marker = start_marker_pattern.encode()
                                marker_pos = countable.find(raw_marker)
                                if marker_pos >= 0:
                                    nl_pos = countable.find(b"\n", marker_pos)
                                    countable = (
                                        countable[nl_pos + 1 :] if nl_pos >= 0 else b""
                                    )
                            else:
                                countable = b""  # pre-marker; not user output
                        countable = _strip_shell_return_marker(
                            countable, self.delimiter
                        )
                        bytes_to_count = len(countable)
                    else:
                        bytes_to_count = len(raw)

                    with cap_lock:
                        cap_state["bytes"] += bytes_to_count
                        over = cap_state["bytes"] > max_output_bytes
                        if over:
                            # Flag the cap BEFORE enqueueing the chunk so the
                            # consumer cannot dequeue an over-cap chunk that
                            # carries the delimiter while `over` is still
                            # False and return the real code (Greptile P1 /
                            # bob-ai-review P1 race).
                            cap_state["over"] = True
                    queue.put(data)
                    if over:
                        # Stop producing more data; the consumer detects the
                        # cap and performs the kill + marker.
                        break
                    if stop_event.is_set():
                        # The chunk above is already enqueued, so the consumer's
                        # post-join drain can recover it; stop reading now.
                        break
                except BlockingIOError:
                    if stop_event.is_set():
                        break
                    time.sleep(0.01)
                except OSError:
                    break

        t_stdout = threading.Thread(
            target=read_stream, args=(self.stdout_fd, stdout_queue), daemon=True
        )
        t_stderr = threading.Thread(
            target=read_stream, args=(self.stderr_fd, stderr_queue), daemon=True
        )
        t_stdout.start()
        t_stderr.start()

        re_returncode = re.compile(r"ReturnCode:(\d+)")

        try:
            while not stop_event.is_set():
                # Check timeout
                if timeout and start_time:
                    elapsed = time.time() - start_time
                    if elapsed >= timeout:
                        logger.info(f"Command timed out after {timeout} seconds")
                        self._terminate_process()
                        stop_event.set()
                        return (
                            -124,
                            trim_blank_lines("".join(stdout)),
                            trim_blank_lines("".join(stderr)),
                        )

                # Drain stdout queue
                try:
                    data = stdout_queue.get(timeout=0.1)
                    # Check the cap at the chunk level, before the delimiter
                    # branch, so a chunk that both exceeds the cap and carries
                    # the delimiter cannot bypass the cap (Greptile P1).
                    if cap_state["over"]:
                        cap_mib = max_output_bytes / (1024 * 1024)
                        trunc_msg = (
                            f"\n[output truncated at {cap_mib:.0f} MiB,"
                            f" process killed]\n"
                        )
                        stdout.append(trunc_msg)
                        if output:
                            self._echo(trunc_msg, sys.stdout)
                        logger.warning(
                            "Shell output cap (%d MiB) exceeded; killing process",
                            int(cap_mib),
                        )
                        self._terminate_process(after_exit=True)
                        stop_event.set()
                        return (
                            -125,
                            trim_blank_lines("".join(stdout)),
                            trim_blank_lines("".join(stderr)),
                        )
                    lines = data.splitlines(keepends=True)
                    for line in lines:
                        if not seen_start_marker:
                            if start_marker_pattern in line:
                                seen_start_marker = True
                                logger.debug(
                                    f"Shell: Start marker detected: {start_marker_pattern[:50]}"
                                )
                            else:
                                if line.strip():
                                    logger.debug(
                                        f"Shell: Discarding pre-marker output: {line[:80]}"
                                    )
                            continue

                        # With `set -x` / `set -v` bash echoes the injected printf (format
                        # string, literal `%s`) to stderr. Only the printed marker, with a
                        # numeric return code, ends a command.
                        if (
                            "ReturnCode:" in line
                            and delimiter_pattern in line
                            and re_returncode.match(line, line.rfind("ReturnCode:"))
                        ):
                            # Extract any command output that precedes the
                            # delimiter on the same line.  This happens when
                            # command output lacks a trailing newline (e.g.
                            # printf "yes", echo -n "data").
                            # Use rfind to get the LAST "ReturnCode:" occurrence,
                            # which is always the shell-injected marker (not
                            # command output that itself contains "ReturnCode:").
                            rc_pos = line.rfind("ReturnCode:")
                            if rc_pos > 0:
                                prefix = line[:rc_pos]
                                stdout.append(prefix)
                                if output:
                                    self._echo(prefix, sys.stdout)

                            logger.debug(
                                f"Shell: Delimiter detected in line: {line.strip()[:200]}"
                            )
                            # Use findall+last to avoid matching "ReturnCode:N"
                            # in command output that precedes the marker.
                            rc_matches = re_returncode.findall(line)
                            if rc_matches:
                                return_code = int(rc_matches[-1])
                            cwd_match = re.search(
                                rf" PWDHEX:([0-9a-f]*) {re.escape(delimiter_pattern)}",
                                line[rc_pos:],
                            )
                            if cwd_match:
                                self._set_cwd(
                                    bytes.fromhex(cwd_match.group(1)).decode(
                                        errors="surrogateescape"
                                    )
                                )

                            # Finish reading bytes already in the pipe before
                            # draining the queue; the final UTF-8 bytes can arrive
                            # before the delimiter but after the previous read.
                            stop_event.set()
                            t_stderr.join(timeout=0.5)
                            while not stderr_queue.empty():
                                try:
                                    err_data = stderr_queue.get_nowait()
                                    stderr.append(err_data)
                                    if output:
                                        self._echo(err_data, sys.stderr)
                                except Empty:
                                    break
                            # If the cap was tripped (producer set the flag) we
                            # must not return the real code — enforce the cap
                            # (bob-ai-review P1 ordering race).
                            if cap_state["over"]:
                                cap_mib = max_output_bytes / (1024 * 1024)
                                trunc_msg = (
                                    f"\n[output truncated at {cap_mib:.0f} MiB,"
                                    f" process killed]\n"
                                )
                                stdout.append(trunc_msg)
                                if output:
                                    self._echo(trunc_msg, sys.stdout)
                                logger.warning(
                                    "Shell output cap (%d MiB) exceeded;"
                                    " killing process",
                                    int(cap_mib),
                                )
                                self._terminate_process(after_exit=True)
                                stop_event.set()
                                return (
                                    -125,
                                    trim_blank_lines("".join(stdout)),
                                    trim_blank_lines("".join(stderr)),
                                )
                            return (
                                return_code,
                                trim_blank_lines("".join(stdout)),
                                trim_blank_lines("".join(stderr)),
                            )

                        stdout.append(line)
                        if output:
                            self._echo(line, sys.stdout)
                        if cap_state["over"]:
                            cap_mib = max_output_bytes / (1024 * 1024)
                            trunc_msg = (
                                f"\n[output truncated at {cap_mib:.0f} MiB,"
                                f" process killed]\n"
                            )
                            stdout.append(trunc_msg)
                            if output:
                                self._echo(trunc_msg, sys.stdout)
                            logger.warning(
                                "Shell output cap (%d MiB) exceeded; killing process",
                                int(cap_mib),
                            )
                            self._terminate_process(after_exit=True)
                            stop_event.set()
                            return (
                                -125,
                                trim_blank_lines("".join(stdout)),
                                trim_blank_lines("".join(stderr)),
                            )
                except Empty:
                    pass

                # Drain stderr queue
                try:
                    data = stderr_queue.get_nowait()
                    if cap_state["over"]:
                        # Marker is always appended to stdout (consistent with
                        # the Unix path and documented behavior).
                        cap_mib = max_output_bytes / (1024 * 1024)
                        trunc_msg = (
                            f"\n[output truncated at {cap_mib:.0f} MiB,"
                            f" process killed]\n"
                        )
                        stdout.append(trunc_msg)
                        if output:
                            self._echo(trunc_msg, sys.stdout)
                        logger.warning(
                            "Shell output cap (%d MiB) exceeded; killing process",
                            int(cap_mib),
                        )
                        self._terminate_process(after_exit=True)
                        stop_event.set()
                        return (
                            -125,
                            trim_blank_lines("".join(stdout)),
                            trim_blank_lines("".join(stderr)),
                        )
                    lines = data.splitlines(keepends=True)
                    for line in lines:
                        stderr.append(line)
                        if output:
                            self._echo(line, sys.stderr)
                        # Marker is always appended to stdout (consistent with the
                        # Unix path and documented behavior), even when the cap
                        # was tripped by a stderr line.
                        if cap_state["over"]:
                            cap_mib = max_output_bytes / (1024 * 1024)
                            trunc_msg = (
                                f"\n[output truncated at {cap_mib:.0f} MiB,"
                                f" process killed]\n"
                            )
                            stdout.append(trunc_msg)
                            if output:
                                self._echo(trunc_msg, sys.stdout)
                            logger.warning(
                                "Shell output cap (%d MiB) exceeded; killing process",
                                int(cap_mib),
                            )
                            self._terminate_process(after_exit=True)
                            stop_event.set()
                            return (
                                -125,
                                trim_blank_lines("".join(stdout)),
                                trim_blank_lines("".join(stderr)),
                            )
                except Empty:
                    pass

                # Either pipe reached EOF before the protocol delimiter.
                # Unix recovers on a single-fd EOF. Waiting for both Windows
                # reader threads to die hangs commands that close only one
                # stream (`exec 1>&-`) until GPTME_SHELL_TIMEOUT.
                if (not t_stdout.is_alive()) or (not t_stderr.is_alive()):

                    def _drain_win_queues() -> None:
                        while True:
                            try:
                                leftover = stdout_queue.get_nowait()
                            except Empty:
                                break
                            stdout.append(leftover)
                            if output:
                                self._echo(leftover, sys.stdout)
                        while True:
                            try:
                                leftover = stderr_queue.get_nowait()
                            except Empty:
                                break
                            stderr.append(leftover)
                            if output:
                                self._echo(leftover, sys.stderr)

                    _drain_win_queues()
                    if cap_state["over"]:
                        cap_mib = max_output_bytes / (1024 * 1024)
                        trunc_msg = (
                            f"\n[output truncated at {cap_mib:.0f} MiB,"
                            f" process killed]\n"
                        )
                        stdout.append(trunc_msg)
                        if output:
                            self._echo(trunc_msg, sys.stdout)
                        logger.warning(
                            "Shell output cap (%d MiB) exceeded; killing process",
                            int(cap_mib),
                        )
                        self._terminate_process(after_exit=True)
                        stop_event.set()
                        return (
                            -125,
                            trim_blank_lines("".join(stdout)),
                            trim_blank_lines("".join(stderr)),
                        )

                    # Stop the remaining reader before restart/teardown so it
                    # cannot race on fds the recovery path is about to replace.
                    stop_event.set()
                    t_stdout.join(timeout=0.5)
                    t_stderr.join(timeout=0.5)
                    _drain_win_queues()

                    try:
                        self.process.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        self._terminate_process()
                        try:
                            self.process.wait(timeout=1.0)
                        except subprocess.TimeoutExpired:
                            logger.warning(
                                "Shell process did not exit after termination"
                            )
                            stderr.append(
                                "\n[gptme] The command closed the persistent shell "
                                "output pipes. The old shell was terminated but "
                                "could not be reaped, so it was not replaced; "
                                "this shell session is unusable.\n"
                            )
                            return (
                                -1,
                                trim_blank_lines("".join(stdout)),
                                trim_blank_lines("".join(stderr)),
                            )
                    return self._handle_shell_exit(
                        stdout,
                        stderr,
                        output,
                        max_output_bytes,
                        cap_state["bytes"],
                    )

        except KeyboardInterrupt:
            print()
            logger.info("Process interrupted during output reading")
            partial_stdout = trim_blank_lines("".join(stdout))
            partial_stderr = trim_blank_lines("".join(stderr))
            raise KeyboardInterrupt((partial_stdout, partial_stderr)) from None
        finally:
            stop_event.set()
            t_stdout.join(timeout=0.5)
            t_stderr.join(timeout=0.5)

        # Fallback: if we get here without finding delimiter, return what we have
        return (
            return_code,
            trim_blank_lines("".join(stdout)),
            trim_blank_lines("".join(stderr)),
        )

    def earlier_jobs(self) -> dict[int, int | None]:
        """Background jobs from earlier calls, which stopping this one must spare."""
        # A replacement shell cannot have any of the original jobs.
        if self._jobs_before is None or self._jobs_before[0] is not self.process:
            return {}
        return self._jobs_before[1]

    def interrupt_list(self) -> None:
        """Kill a running command list without letting Bash reach its next statement.

        Background jobs started by earlier calls keep running.

        A run() still in progress on another thread starts none of its remaining
        commands. Call ``restart_after_interrupt`` once it has returned.
        """
        with self._lifecycle_lock:
            if self._closed:
                return
            self._list_interrupted = True
            self._interrupted_process = self.process
            root = self._command_parent_pid()
            keep = self.earlier_jobs()
            # Before the kill: a reader that sees Bash gone replaces it at once.
            for pid, ticks in keep.items():
                if ticks is not None:
                    self._prior_jobs[pid] = ticks
            try:
                os.kill(root, signal.SIGSTOP)
                try:
                    _kill_descendants(root, keep=keep)
                finally:
                    os.kill(root, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def restart_after_interrupt(self) -> None:
        """Replace a shell that ``interrupt_list`` killed, within the same call.

        Does nothing if the interrupted run() saw EOF and already replaced it.
        Without this the next command restarts it, and the note about the lost
        state lands on that unrelated command, which then reports as failed.
        """
        if self._closed or not self._list_interrupted:
            return
        # After a second Ctrl+C, the worker of the interrupted call may still be
        # replacing the shell. Let it finish; the flag is then clear. Short waits,
        # so an interrupt raised from another thread can land between them.
        while not self._interrupt_restart_lock.acquire(timeout=0.2):
            pass
        try:
            if self._closed or not self._list_interrupted:
                return
            # The killed process, not a replacement that a second Ctrl+C cut
            # short: that one is alive and would only time out the wait.
            process = getattr(self, "_interrupted_process", None) or self.process
            try:
                process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                logger.warning("Shell did not exit after an interrupt")
            self._restart_after_death(
                process.returncode, "when the command was interrupted"
            )
        finally:
            self._interrupt_restart_lock.release()

    def _abort_timed_out_list(
        self,
        protected: dict[int, int | None] | None,
        stderr: list[str] | None = None,
    ) -> None:
        """Discard pending Bash control flow, keeping earlier jobs alive.

        If the replacement shell cannot start and ``stderr`` is given, that is
        noted there so the timed-out command's output is still returned.
        """
        with self._lifecycle_lock:
            if self._closed:
                return
            root = self._command_parent_pid()
            try:
                os.kill(root, signal.SIGSTOP)
                try:
                    _kill_descendants(root, keep=protected)
                finally:
                    os.kill(root, signal.SIGKILL)
            except ProcessLookupError:
                pass
            # Let restart close the old pipes without signalling the group.
            # Existing background writers still need their pipes drained.
            # Only keep PIDs whose identity we can verify at teardown.
            for pid, ticks in (protected or {}).items():
                if ticks is not None:
                    self._prior_jobs[pid] = ticks
            # Reap and record the old group before SESSION_END can see the
            # dead leader. Setup commands must still run outside this lock.
            self._retire_process(preserve_jobs=True)
        if stderr is None:
            self._start_replacement()  # no output to keep: let failures raise
        elif not self._try_restart(self._start_replacement, stderr):
            return
        if self._closed:
            return
        self._queue_restart_notice(
            "The command list timed out. Bash restarted without running "
            "the remaining statements. Functions, aliases and unexported "
            "variables, shell options, traps and umask settings were lost. Earlier jobs may still be running but "
            "the new shell cannot list or wait for them."
        )

    def _read_output_unix(
        self,
        command: str,
        output: bool,
        stdout: list[str],
        stderr: list[str],
        return_code: int | None,
        seen_start_marker: bool,
        start_marker_pattern: str,
        delimiter_pattern: str,
        start_time: float | None,
        timeout: float | None,
        max_output_bytes: int = _DEFAULT_MAX_OUTPUT_BYTES,
        *,
        protected_pids: dict[int, int | None] | None = None,
    ) -> tuple[int | None, str, str]:
        """Read command output on Unix using select()."""
        assert select is not None
        captured_bytes = 0
        timed_out = False  # waiting for Bash to emit the delimiter after cleanup
        retried_cleanup = False
        grace_deadline = 0.0
        try:
            while True:
                if self._list_interrupted and not getattr(self, "_restarting", False):
                    # No EOF may come: an earlier job can hold the pipes open.
                    return self._handle_shell_exit(
                        stdout, stderr, output, max_output_bytes, captured_bytes
                    )
                # Calculate remaining timeout
                select_timeout = 0.5  # Look for an interrupt this often
                if timeout and start_time:
                    elapsed = time.time() - start_time
                    if elapsed >= timeout and not timed_out:
                        # Stop the timed-out command's descendants, leaving
                        # Bash and jobs from earlier commands alone. Bash
                        # then reports completion via the delimiter line.
                        logger.info(f"Command timed out after {timeout} seconds")
                        if _restart_on_timeout(command):
                            # Stop Bash *before* terminating the child it is
                            # waiting on. Otherwise the next statement can run
                            # while descendant cleanup is still in progress.
                            self._abort_timed_out_list(protected_pids, stderr)
                            return (
                                -124,
                                trim_blank_lines("".join(stdout)),
                                trim_blank_lines("".join(stderr)),
                            )
                        _kill_descendants(
                            self._command_parent_pid(), keep=protected_pids
                        )
                        timed_out = True
                        grace_deadline = time.monotonic() + 2.0
                    elif timed_out and time.monotonic() >= grace_deadline:
                        root = self._command_parent_pid()
                        # Retry only if there is a child to stop. A pure-Bash
                        # stall has none, so restart without a second grace.
                        if not retried_cleanup and _descendant_pids(root):
                            # Retry new children first. If only earlier jobs
                            # are visible, Bash may be waiting on one of them.
                            _kill_descendants(
                                root,
                                keep=protected_pids,
                                stop_kept_if_idle=True,
                            )
                            retried_cleanup = True
                            grace_deadline = time.monotonic() + 2.0
                            continue
                        # Bash is still stuck: kill the group and restart.
                        try:
                            pgid = os.getpgid(self.process.pid)
                            os.killpg(pgid, signal.SIGTERM)
                            time.sleep(0.1)  # Give it a moment to terminate
                            if self.process.poll() is None:
                                os.killpg(pgid, signal.SIGKILL)
                            self.process.wait(timeout=1.0)
                        except Exception as e:
                            logger.warning(f"Error terminating timed-out process: {e}")
                        self._restart_keeping_output(
                            self.process.poll(), "after the command timed out", stderr
                        )
                        partial_stdout = trim_blank_lines("".join(stdout))
                        partial_stderr = trim_blank_lines("".join(stderr))
                        return (
                            -124,
                            partial_stdout,
                            partial_stderr,
                        )  # Use timeout exit code (124)

                    select_timeout = 0.1 if timed_out else min(0.5, timeout - elapsed)

                rlist = _wait_readable([self.stdout_fd, self.stderr_fd], select_timeout)

                # Handle timeout in select
                if not rlist and timeout and start_time:
                    continue  # Will be caught by timeout check above

                for fd in rlist:
                    assert fd in [self.stdout_fd, self.stderr_fd]
                    # We use a higher value, because there is a bug which leads to
                    # spaces at the boundary
                    # 2**12 = 4096
                    # 2**16 = 65536
                    raw = os.read(fd, 2**16)
                    if not raw:
                        # EOF on either output pipe means this persistent shell
                        # can no longer execute the protocol safely. Drain the
                        # other pipe within the same byte cap, then restart.
                        captured_bytes = self._drain_closed_shell_pipes(
                            stdout,
                            stderr,
                            output,
                            max_output_bytes,
                            captured_bytes,
                        )
                        if captured_bytes > max_output_bytes:
                            return self._kill_for_byte_cap(
                                stdout, stderr, output, max_output_bytes
                            )
                        try:
                            self.process.wait(timeout=1.0)
                        except subprocess.TimeoutExpired:
                            self._terminate_process()
                            try:
                                self.process.wait(timeout=1.0)
                            except subprocess.TimeoutExpired:
                                logger.warning(
                                    "Shell process did not exit after termination"
                                )
                                captured_bytes = self._drain_closed_shell_pipes(
                                    stdout,
                                    stderr,
                                    output,
                                    max_output_bytes,
                                    captured_bytes,
                                )
                                if captured_bytes > max_output_bytes:
                                    return self._kill_for_byte_cap(
                                        stdout, stderr, output, max_output_bytes
                                    )
                                stderr.append(
                                    "\n[gptme] The command closed a persistent shell "
                                    "output pipe. The old shell was terminated "
                                    "but could not be reaped, so it was not "
                                    "replaced; this shell session is unusable.\n"
                                )
                                return (
                                    -1,
                                    trim_blank_lines("".join(stdout)),
                                    trim_blank_lines("".join(stderr)),
                                )
                            captured_bytes = self._drain_closed_shell_pipes(
                                stdout,
                                stderr,
                                output,
                                max_output_bytes,
                                captured_bytes,
                            )
                            if captured_bytes > max_output_bytes:
                                return self._kill_for_byte_cap(
                                    stdout, stderr, output, max_output_bytes
                                )
                            if self._closed:
                                return (
                                    -1,
                                    trim_blank_lines("".join(stdout)),
                                    trim_blank_lines("".join(stderr)),
                                )
                            restored = self._has_state_snapshot()
                            if not self._try_restart(
                                self.restart,
                                stderr,
                                cause="The command closed a persistent shell "
                                "output pipe, so the old shell was terminated.",
                            ):
                                # Keep the output the command already produced.
                                return (
                                    -1,
                                    trim_blank_lines("".join(stdout)),
                                    trim_blank_lines("".join(stderr)),
                                )
                            if restored:
                                note = (
                                    "cwd and exported variables were restored "
                                    "from a snapshot"
                                )
                            else:
                                note = "cwd was reset; exported variables are gone"
                            stderr.append(
                                f"\n[gptme] The command closed a persistent shell "
                                f"output pipe, so a fresh shell was started; {note}. "
                                f"Shell functions, aliases, unexported variables "
                                f"and `&` jobs from the old shell are gone.\n"
                            )
                            self._queue_restart_notice(
                                "Note: the shell exited (closed its output pipe) "
                                "during this command, so gptme started a fresh "
                                f"shell. {note[0].upper() + note[1:]}. Shell functions, "
                                "aliases, unexported variables and background jobs "
                                "of the old shell are gone."
                            )
                            return (
                                -1,
                                trim_blank_lines("".join(stdout)),
                                trim_blank_lines("".join(stderr)),
                            )
                        return self._handle_shell_exit(
                            stdout,
                            stderr,
                            output,
                            max_output_bytes,
                            captured_bytes,
                        )
                    data = self._decode_output(fd, raw)
                    lines = data.splitlines(keepends=True)
                    re_returncode = re.compile(r"ReturnCode:(\d+)")

                    # Count raw subprocess output bytes, excluding the shell's
                    # injected start/return markers. A command just below the cap
                    # must not be killed merely because its delimiter shares the
                    # final read chunk (bob-ai-review P2).
                    captured_raw = raw
                    if fd == self.stdout_fd:
                        marker_bytes = start_marker_pattern.encode()
                        marker_pos = captured_raw.find(marker_bytes)
                        if not seen_start_marker and marker_pos >= 0:
                            marker_end = captured_raw.find(b"\n", marker_pos)
                            captured_raw = (
                                captured_raw[marker_end + 1 :]
                                if marker_end >= 0
                                else b""
                            )
                        captured_raw = _strip_shell_return_marker(
                            captured_raw, self.delimiter
                        )
                    captured_bytes += len(captured_raw)

                    for line in lines:
                        # Issue #408: Skip stdout until we see the start marker
                        # Only apply to stdout - stderr should pass through unfiltered
                        if fd == self.stdout_fd and not seen_start_marker:
                            if start_marker_pattern in line:
                                seen_start_marker = True
                                logger.debug(
                                    f"Shell: Start marker detected: "
                                    f"{start_marker_pattern[:50]}"
                                )
                            else:
                                # Discard output before start marker (leftover
                                # from previous commands)
                                if line.strip():  # Only log non-empty lines
                                    logger.debug(
                                        f"Shell: Discarding pre-marker output: "
                                        f"{line[:80]}"
                                    )
                            continue

                        # With `set -x` / `set -v` bash echoes the injected printf (format
                        # string, literal `%s`) to stderr. Only the printed marker, with a
                        # numeric return code, ends a command.
                        if (
                            "ReturnCode:" in line
                            and delimiter_pattern in line
                            and re_returncode.match(line, line.rfind("ReturnCode:"))
                        ):
                            # Extract any command output that precedes the
                            # delimiter on the same line.  This happens when
                            # command output lacks a trailing newline (e.g.
                            # printf "yes", echo -n "data").
                            # Use rfind to get the LAST "ReturnCode:" occurrence,
                            # which is always the shell-injected marker (not
                            # command output that itself contains "ReturnCode:").
                            rc_pos = line.rfind("ReturnCode:")
                            if rc_pos > 0:
                                prefix = line[:rc_pos]
                                self._capture_output(
                                    stdout, prefix, stream=sys.stdout, output=output
                                )

                            # Diagnostic logging for Issue #408
                            logger.debug(
                                f"Shell: Delimiter detected in line: "
                                f"{line.strip()[:200]}"
                            )

                            # Capture last stdout before delimiter
                            if stdout:
                                last_lines = stdout[-3:] if len(stdout) >= 3 else stdout
                                last_stdout = "".join(last_lines).strip()[:300]
                                logger.debug(
                                    f"Shell: Last stdout before delimiter: "
                                    f"{last_stdout}"
                                )

                            # Use findall+last to avoid matching "ReturnCode:N"
                            # in command output that precedes the marker.
                            rc_matches = re_returncode.findall(line)
                            if rc_matches:
                                return_code = int(rc_matches[-1])
                            if timed_out:
                                return_code = -124  # timeout exit code
                            cwd_match = re.search(
                                rf" PWDHEX:([0-9a-f]*) {re.escape(delimiter_pattern)}",
                                line[rc_pos:],
                            )
                            if cwd_match:
                                self._set_cwd(
                                    bytes.fromhex(cwd_match.group(1)).decode(
                                        errors="surrogateescape"
                                    )
                                )

                            # If the byte cap was already exceeded in this chunk
                            # (delimiter line present), do not return the real
                            # code — enforce the cap (Greptile P1 race).
                            if captured_bytes > max_output_bytes:
                                return self._kill_for_byte_cap(
                                    stdout, stderr, output, max_output_bytes
                                )

                            # Issue #408: Drain any remaining stderr before
                            # returning. Bash itself is done writing, so only
                            # give stderr time to arrive if another process can
                            # still write to it. Bound the drain by
                            # the byte cap as well — a command that floods
                            # stderr after signalling completion must not
                            # bypass the cap (bob-ai-review P1).
                            late = _pipe_has_other_holder(
                                self.stderr_fd,
                                self.process.pid,
                                self._cleared_processes,
                                self._shell_chain(),
                            )
                            drain_wait, drain_tries = (0.1, 2) if late else (0, 1)
                            drain_empty_count = 0
                            while (
                                drain_empty_count < drain_tries
                                and captured_bytes <= max_output_bytes
                            ):
                                drain_rlist = _wait_readable(
                                    [self.stderr_fd], drain_wait
                                )
                                if not drain_rlist:
                                    drain_empty_count += 1
                                    continue
                                drain_raw = os.read(self.stderr_fd, 2**16)
                                if not drain_raw:
                                    drain_empty_count += 1
                                    continue
                                drain_empty_count = 0
                                captured_bytes += len(drain_raw)
                                drain_data = self._decode_output(
                                    self.stderr_fd, drain_raw
                                )
                                self._capture_output(
                                    stderr, drain_data, stream=sys.stderr, output=output
                                )
                            if captured_bytes > max_output_bytes:
                                return self._kill_for_byte_cap(
                                    stdout, stderr, output, max_output_bytes
                                )
                            return (
                                return_code,
                                trim_blank_lines("".join(stdout)),
                                trim_blank_lines("".join(stderr)),
                            )
                        if fd == self.stdout_fd:
                            self._capture_output(
                                stdout, line, stream=sys.stdout, output=output
                            )
                        elif fd == self.stderr_fd:
                            self._capture_output(
                                stderr, line, stream=sys.stderr, output=output
                            )

                        if captured_bytes > max_output_bytes:
                            return self._kill_for_byte_cap(
                                stdout, stderr, output, max_output_bytes
                            )

                    # A chunk containing only pre-marker output takes the
                    # ``continue`` path above for every line. Enforce the byte
                    # cap here too instead of waiting for another read chunk.
                    if not seen_start_marker and captured_bytes > max_output_bytes:
                        return self._kill_for_byte_cap(
                            stdout, stderr, output, max_output_bytes
                        )
        except KeyboardInterrupt:
            # Clear line after ^C to avoid leaving a hanging line
            print()
            # Handle interrupt at the source - return partial output and re-raise
            logger.info("Process interrupted during output reading")
            partial_stdout = trim_blank_lines("".join(stdout))
            partial_stderr = trim_blank_lines("".join(stderr))
            raise KeyboardInterrupt((partial_stdout, partial_stderr)) from None

    def _drain_closed_shell_pipes(
        self,
        stdout: list[str],
        stderr: list[str],
        output: bool,
        max_output_bytes: int,
        captured_bytes: int,
    ) -> int:
        """Drain both pipes after EOF without bypassing the output byte cap."""
        open_fds = {self.stdout_fd, self.stderr_fd}
        deadline = time.monotonic() + 1.0
        while (
            open_fds
            and captured_bytes <= max_output_bytes
            and time.monotonic() < deadline
        ):
            # Windows pipes may still be blocking (Python < 3.12), so read only
            # a pipe that has bytes ready or is closed (None); an idle one
            # would block os.read past the deadline.
            if _is_windows:  # pragma: no cover - Windows only
                readable = [fd for fd in open_fds if pipe_bytes_available(fd) != 0]
            else:
                readable = _wait_readable(list(open_fds), 0.1)
            read_any = False
            for fd in readable:
                try:
                    raw = os.read(fd, 2**16)
                except BlockingIOError:
                    continue
                except OSError:
                    open_fds.discard(fd)
                    continue
                if not raw:
                    open_fds.discard(fd)
                    continue
                read_any = True
                captured_bytes += len(raw)
                data = self._decode_output(fd, raw)
                target = stdout if fd == self.stdout_fd else stderr
                stream = sys.stdout if fd == self.stdout_fd else sys.stderr
                self._capture_output(target, data, stream=stream, output=output)
            if _is_windows and not read_any:  # pragma: no cover - Windows only
                time.sleep(0.1)
        return captured_bytes

    def _restart_keeping_output(
        self, status: int | None, when: str, stderr: list[str], cause: str = ""
    ) -> bool:
        """Restart the shell. If that fails, note it in ``stderr``, so the output
        and exit code of the command that already ran are still returned."""
        return self._try_restart(
            lambda: self._restart_after_death(status, when), stderr, cause
        )

    def _try_restart(
        self, restart: Callable[[], None], stderr: list[str], cause: str = ""
    ) -> bool:
        """Run ``restart``; on failure note it in ``stderr`` and return False.

        ``cause`` says why the old shell had to be replaced. It is kept next to
        the failure so the model does not see a startup error with no reason.
        """
        try:
            restart()
        except (OSError, RuntimeError) as e:
            if getattr(self, "_starting", False):
                raise  # this shell never started: there is no command to keep
            if cause:
                stderr.append(f"\n[gptme] {cause}")
            stderr.append(f"\n[gptme] A fresh shell could not be started: {e}\n")
            self._restart_failed = True
            return False
        return True

    def _handle_shell_exit(
        self,
        stdout: list[str],
        stderr: list[str],
        output: bool,
        max_output_bytes: int,
        captured_bytes: int,
    ) -> tuple[int | None, str, str]:
        """Restart a persistent shell that exited during a command."""
        try:
            rc: int | None = self.process.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            rc = None
        captured_bytes = self._drain_closed_shell_pipes(
            stdout, stderr, output, max_output_bytes, captured_bytes
        )
        if captured_bytes > max_output_bytes:
            return self._kill_for_byte_cap(stdout, stderr, output, max_output_bytes)
        interrupted = self._list_interrupted
        # A signal came from somewhere else (memory guard, `kill`), so don't
        # blame what the command itself can do. A sandbox wrapper reports it as
        # 128 + the signal number. Nor if it never ran: _NO_TAKEOVER says why.
        signalled = rc is not None and (
            rc < 0 or (getattr(self, "_shell_wrapped", False) and rc > 128)
        )
        hint = (
            ""
            if signalled or _NO_TAKEOVER in "".join(stderr)
            else " `exit`, `exec` and a failure under `set -e` or `set -u` end "
            "the tool shell: run those in a subshell, `( ... )`."
        )
        with self._interrupt_restart_lock:
            restarted = self._restart_keeping_output(
                rc,
                "during this command",
                stderr,
                cause=f"The shell exited ({_describe_exit_status(rc)}).",
            )
        if restarted and not interrupted:
            stderr.append(
                f"\n[gptme] The shell exited ({_describe_exit_status(rc)}), so a "
                f"fresh shell was started (see note below).{hint}\n"
            )
        return (
            rc if rc is not None else -1,
            trim_blank_lines("".join(stdout)),
            trim_blank_lines("".join(stderr)),
        )

    def _kill_for_byte_cap(
        self,
        stdout: list[str],
        stderr: list[str],
        output: bool,
        max_output_bytes: int,
    ) -> tuple[int | None, str, str]:
        """Kill the process for exceeding the byte cap, drain pipes, return -125.

        Appends the truncation marker to stdout, terminates the process group,
        drains any remaining output from both pipes (so it does not bleed into
        the next command), and returns the synthetic -125 tuple.
        """
        cap_mib = max_output_bytes / (1024 * 1024)
        trunc_msg = f"\n[output truncated at {cap_mib:.0f} MiB, process killed]\n"
        self._capture_output(stdout, trunc_msg, stream=sys.stdout, output=output)
        logger.warning(
            "Shell output cap (%d MiB) exceeded; killing process",
            int(cap_mib),
        )
        try:
            if _is_windows:  # pragma: no cover - Windows only
                # The shell may have exited, leaving the flooding program behind.
                kill_process_tree(self.process, after_exit=True)
            else:
                pgid = os.getpgid(self.process.pid)
                os.killpg(pgid, signal.SIGTERM)
                time.sleep(0.1)
                # SIGKILL the whole process group unconditionally. If the shell
                # leader exits after SIGTERM while a descendant retains an
                # inherited output pipe, a descendant could keep emitting and the
                # unbounded drain below would recreate the memory exhaustion this
                # cap is meant to prevent (Greptile P1 Security).
                os.killpg(pgid, signal.SIGKILL)
        except Exception as e:
            logger.warning("Error killing process after byte cap exceeded: %s", e)
        # Drain any remaining data from both pipes so it does not bleed into the
        # next command's output, BUT keep the drain bounded (Greptile P1).
        # After a group SIGKILL there is only kernel-buffered data left; guard
        # both the total drained bytes and the drain duration so a surviving
        # descendant cannot keep the loop live and grow memory.
        drain_budget = max_output_bytes  # at most one cap's worth more
        drain_deadline = time.monotonic() + 1.0  # hard time bound
        for drain_fd in (self.stdout_fd, self.stderr_fd):
            drain_empty_count = 0
            while (
                drain_empty_count < 2
                and drain_budget > 0
                and time.monotonic() < drain_deadline
            ):
                if _is_windows:
                    # No select.poll on Windows, and pipes may still be
                    # blocking (Python < 3.12): read only a pipe that has
                    # bytes ready or is closed (None, so the read sees EOF).
                    ready = pipe_bytes_available(drain_fd) != 0
                    if not ready:
                        time.sleep(0.1)
                else:
                    ready = bool(_wait_readable([drain_fd], 0.1))
                if not ready:
                    drain_empty_count += 1
                    continue
                try:
                    drain_raw = os.read(drain_fd, min(2**16, drain_budget))
                except BlockingIOError:
                    drain_empty_count += 1
                    continue
                except OSError:
                    break  # broken pipe: nothing more to drain from it
                if not drain_raw:
                    drain_empty_count += 1
                    continue
                drain_empty_count = 0
                drain_budget -= len(drain_raw)
                drain_data = self._decode_output(drain_fd, drain_raw)
                self._capture_output(
                    stdout if drain_fd == self.stdout_fd else stderr,
                    drain_data,
                    stream=sys.stdout if drain_fd == self.stdout_fd else sys.stderr,
                    output=output,
                )
        return (
            -125,
            trim_blank_lines("".join(stdout)),
            trim_blank_lines("".join(stderr)),
        )

    def _terminate_process(
        self, *, process_group: bool = True, after_exit: bool = False
    ) -> None:
        """Terminate the shell process, platform-aware.

        ``after_exit``: on Windows, also kill what an exited shell left running.
        """
        try:
            if _is_windows and process_group:  # pragma: no cover - Windows only
                kill_process_tree(self.process, after_exit=after_exit)
                self.process.wait(timeout=1.0)
            elif not process_group:
                self.process.terminate()
                try:
                    self.process.wait(timeout=0.2)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=1.0)
            else:
                pgid = os.getpgid(self.process.pid)
                os.killpg(pgid, signal.SIGTERM)
                time.sleep(0.1)
                if self.process.poll() is None:
                    os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except Exception as e:
            logger.warning(f"Error terminating process: {e}")

    def adopt_prior_jobs(self, jobs: Iterable[str]) -> None:
        """Track jobs, as PID/START_TICKS, of a bash that another one replaced.

        The numbers come from a shell variable, which any command can set, and close()
        kills these jobs. `exec` keeps the process, so real ones are still its children.
        """
        with self._lifecycle_lock:
            children = set(_child_pids(_command_parent_pid(self.process.pid)))
            for job in jobs:
                match = re.fullmatch(r"([0-9]{1,18})/([0-9]{1,18})", job)
                if match is None:
                    continue
                pid, ticks = int(match[1]), int(match[2])
                # A finished job's number may belong to another process by now.
                if pid in children and _proc_start_ticks(pid) == ticks:
                    self._prior_jobs[pid] = ticks

    def _live_prior_jobs(self) -> list[int]:
        """Check identity and ignore zombies reparented to a slow reaper."""
        with self._lifecycle_lock:
            live = []
            for pid, ticks in self._prior_jobs.items():
                try:
                    stat = Path(f"/proc/{pid}/stat").read_text(
                        encoding="utf-8", errors="replace"
                    )
                except OSError:
                    continue
                if (
                    not stat.rsplit(")", 1)[-1].strip().startswith("Z")
                    and _proc_start_ticks(pid) == ticks
                ):
                    live.append(pid)
            return live

    def close(self, *, process_group: bool = True) -> None:
        with self._lifecycle_lock:
            if self._closed:
                return
            self._closed = True
            atexit.unregister(self.close)
            if process_group and getattr(self, "_prior_jobs", None):
                for pid in self._live_prior_jobs():
                    _kill_descendants(pid)
                    if _proc_start_ticks(pid) == self._prior_jobs[pid]:
                        try:
                            os.kill(pid, signal.SIGKILL)
                        except (PermissionError, ProcessLookupError):
                            pass
            self._close_process(process_group=process_group)

        state_path = getattr(self, "_state_path", None)
        if state_path:
            for path in (state_path, state_path + ".tmp"):
                try:
                    os.unlink(path)
                except OSError:
                    pass

    def _close_process(self, *, process_group: bool = True) -> None:
        """Clean up the current process without authorizing or cancelling recovery."""
        draining = getattr(self, "_draining_pipes", False)
        if process_group and (draining or self._closed):
            # A replacement shell has a different group. Remember orphaned
            # writers across successful spawns as well as failed setup.
            for pgid in self._prior_pgids:
                # The leader was reaped. A live PID here means reuse, and
                # an uncheckable PID must also be left alone.
                try:
                    os.kill(pgid, 0)
                except ProcessLookupError:
                    try:
                        os.killpg(pgid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError):
                        pass
                except PermissionError:
                    continue
            self._prior_pgids.clear()
        # The drain threads exclusively own these streams until EOF.
        if draining:
            return
        # Close stdin to signal no more input
        if self.process.stdin:
            self.process.stdin.close()

        # Terminate the process
        self._terminate_process(process_group=process_group)

        # Disowned descendants may still write to these pipes after Bash exits.
        # Drain without retaining output until EOF, rather than delivering
        # SIGPIPE/BrokenPipeError to a job normal worker cleanup must preserve.
        if not process_group and not _is_windows:
            self._draining_pipes = True

            def drain(stream: IO[bytes]) -> None:
                try:
                    while os.read(stream.fileno(), 65536):
                        pass
                finally:
                    stream.close()

            for stream in (self.process.stdout, self.process.stderr):
                if stream is not None:
                    threading.Thread(target=drain, args=(stream,), daemon=True).start()
        else:
            # Close after termination so active descendants cannot race cleanup.
            if self.process.stdout:
                self.process.stdout.close()
            if self.process.stderr:
                self.process.stderr.close()

    def _retire_process(self, *, preserve_jobs: bool) -> None:
        """Hand off pipes and group ownership under the lifecycle lock."""
        self._close_process(process_group=not preserve_jobs)
        if preserve_jobs and not _is_windows and self.process.poll() is not None:
            self._prior_pgids.add(self.process.pid)

    def _start_replacement(self) -> None:
        if self._closed:
            return
        self._restarting = True
        try:
            self._init()
        finally:
            self._restarting = False
            self._cdpath_reset_due = True

    def restart(self, *, preserve_jobs: bool = False) -> None:
        with self._lifecycle_lock:
            if self._closed:
                return
            self._retire_process(preserve_jobs=preserve_jobs)
        self._start_replacement()


# Conversation-level shell registry for server-side cleanup.
# Maps conversation_id -> ShellSession so SESSION_END hooks can find and close
# shells that would otherwise leak when their thread's ContextVar goes out of scope.
_conversation_shells: dict[str, ShellSession] = {}
# Worker-owned shells are private to their tool request and never reused by
# later requests, but SESSION_END must still be able to stop one that is stuck
# in a command after the request's worker has stopped making progress.
_worker_shells: dict[str, set[ShellSession]] = {}
_conv_shell_lock: threading.Lock = threading.Lock()
_worker_owned_shell: ContextVar[threading.Thread | None] = ContextVar(
    "worker_owned_shell", default=None
)


@contextmanager
def independent_shell_context() -> Generator[None, None, None]:
    """Keep a server tool worker's shell private and close it on worker exit.

    Promoted shells detach into background-job ownership and clear _shell_var;
    ordinary Bash jobs transfer to managed ownership at worker exit. Neither
    lifetime is bounded by the tool request that launched it.
    """
    token = _worker_owned_shell.set(threading.current_thread())
    try:
        yield
    finally:
        shell = _shell_var.get()
        if shell is not None:
            _finish_worker_shell(shell)
            _shell_var.set(None)
        _worker_owned_shell.reset(token)


def _finish_worker_shell(shell: ShellSession) -> None:
    """Transfer ordinary Bash jobs to managed ownership before worker cleanup."""
    if getattr(shell, "_closed", False) is True:
        # SESSION_END already stopped this worker's shell.
        _unregister_worker_shell(shell)
        return
    running: str | None = ""
    prefix_stdout = prefix_stderr = ""
    try:
        if not _is_windows:
            # Command substitution captures only the builtin, not descendant
            # output. Frame its whitespace-normalized result with a fresh token
            # so shared-pipe logs (even numeric ones) cannot become job PIDs.
            from uuid import uuid4

            marker = "GPTME_JOBS_" + uuid4().hex
            status, prefix_stdout, prefix_stderr = shell.run(
                "__gptme_jobs=$(builtin jobs -pr); "
                "__gptme_jobs+=:${__gptme_prior_jobs:-}; "
                f"builtin printf '\\n{marker}:%s:{marker}\\n' "
                "\"${__gptme_jobs//$'\\n'/ }\"",
                output=False,
            )
            match = re.search(rf"{marker}:([0-9 ]*):([0-9/ ]*):{marker}", prefix_stdout)
            if status != 0 or match is None:
                raise RuntimeError("Could not enumerate Bash background jobs")
            running = match.group(1).strip()
            shell.adopt_prior_jobs(match.group(2).split())
            prefix_stdout = (
                prefix_stdout[: match.start()] + prefix_stdout[match.end() :]
            )
    except Exception as exc:
        # Retain Bash ownership and wait for all children if enumeration failed.
        # Bare wait cannot report their statuses, so report unknown as failure,
        # not success; never silently terminate accepted background work.
        running = None
        prefix_stderr += f"Background job enumeration failed: {exc}\n"
        logger.warning("%s", prefix_stderr)
    prior_jobs = bool(shell._live_prior_jobs())
    if running == "" and not prior_jobs:
        # `disown` removes jobs from Bash's table, not its process group.
        # Normal worker completion must leave these explicitly detached
        # descendants alive; interruption and job cancellation still kill groups.
        _unregister_worker_shell(shell)
        shell.close(process_group=False)
        return

    process = PromotedJobProcess()
    job = register_background_job(
        "Bash background jobs",
        process,
        kill_callback=shell.close,
        close_callback=shell.close,
        output_callback=lambda: (
            prefix_stdout + shell.active_output()[0],
            prefix_stderr + shell.active_output()[1],
        ),
    )
    shell.detach()
    _unregister_worker_shell(shell)

    def finish() -> None:
        try:
            # Explicit PIDs retain failure statuses; bare `wait` always returns 0.
            pids = [str(int(pid)) for pid in running.split()] if running else []
            wait_command = (
                (
                    "__gptme_job_status=0; "
                    + " ".join(
                        f"builtin wait {pid} || __gptme_job_status=$?;" for pid in pids
                    )
                    + ' (exit "$__gptme_job_status")'
                )
                if running is not None
                else "builtin wait; (exit 1)"
            )
            returncode: int | None
            if running == "":
                returncode, stdout, stderr = -1, "", ""
            else:
                returncode, stdout, stderr = shell.run(wait_command, output=False)
            if prior_jobs:
                # Only the old Bash could wait for their exit status.
                while not shell._closed and shell._live_prior_jobs():
                    time.sleep(0.2)
                stderr += "Background job status unavailable after Bash restart.\n"
            if running is None or prior_jobs:
                returncode = -1
            process.finish(returncode if returncode is not None else -1)
            complete_background_job(job, prefix_stdout + stdout, prefix_stderr + stderr)
        except Exception as exc:
            process.finish(-1)
            complete_background_job(job, prefix_stdout, prefix_stderr + str(exc))
        finally:
            shell.close(process_group=False)
            job._close_callback = None

    ctx = copy_context()
    threading.Thread(target=ctx.run, args=(finish,), daemon=True).start()


def get_shell() -> ShellSession:
    """Get the shell session for the current context, creating it if necessary.

    Uses ContextVar to provide context-local state, allowing each conversation
    to have its own shell session with independent working directory.

    In server contexts (where current_conversation_id is set), also registers
    the shell in a conversation-level registry for cleanup via SESSION_END hooks.
    """
    shell = _shell_var.get()
    if shell is None:
        # Prefer the promotion seed over the server skip-chdir flag.
        workspace = _promoted_next_cwd.get() or _workspace_cwd.get()
        shell = ShellSession(cwd=workspace)
        _apply_promoted_state(shell)
        _shell_var.set(shell)
        # Register for conversation-level cleanup if in a server context
        _register_conversation_shell(shell)
    return shell


def set_shell(shell: ShellSession) -> None:
    """Set the shell session for the current context (for testing)."""
    _shell_var.set(shell)


# Fast bash builtins skipped by the in-flight DEBUG snapshot. External
# commands (sleep, make, pytest, ...) are the ones that outlive the soft
# timeout; snapshot immediately before those so prefix `export`/`cd` in
# `export X=1; sleep 180` is on disk when promotion reads the state file.
# `wait`/`read` are intentionally not in this list — they can block.
_FAST_BASH_BUILTINS = (
    "echo",
    "printf",
    "cd",
    "pwd",
    "export",
    "unset",
    "declare",
    "typeset",
    "local",
    "readonly",
    "alias",
    "unalias",
    "true",
    "false",
    "test",
    ":",
    "set",
    "shift",
    "let",
    "return",
    "break",
    "continue",
    "hash",
    "type",
    "builtin",
    "eval",
    "source",
    ".",
    "trap",
    "bind",
    "enable",
    "help",
    "history",
    "jobs",
    "ulimit",
    "umask",
    "getopts",
)


def _shell_state_snapshot_cmd(state_path: str) -> str:
    """Write cwd + exported env to ``state_path`` (best-effort, never fatal)."""
    quoted = shlex.quote(state_path)
    quoted_tmp = shlex.quote(state_path + ".tmp")
    return (
        f"{{ builtin printf 'cd -- %q\\n' \"$(builtin pwd -P)\"; builtin export -p; }} > {quoted_tmp} "
        f"2>/dev/null && mv -f {quoted_tmp} {quoted} || true"
    )


# Before this version (macOS has 3.2), a DEBUG trap can lose PIPESTATUS: 3.2 does not
# put it back, and up to 5.0 a fork in the trap breaks the pipeline it runs in.
_BASH_KEEPS_PIPESTATUS_IN_TRAPS = 501  # 5.1


def _inflight_state_trap(state_path: str, keep_pipestatus: bool = False) -> str:
    """Install a DEBUG trap that snapshots before a command that may block.

    DEBUG runs *before* each simple command. Snapshotting then captures prefix
    side effects of a still-running compound list (``export X=1; sleep 180``)
    without waiting for the post-command snapshot that only runs at completion.

    The trap puts ``$_`` back. The snapshot's ``mv`` would otherwise leave the
    state file there, and ``mkdir d && mv f $_`` would move ``f`` onto it.

    With ``keep_pipestatus``, a Bash whose traps lose PIPESTATUS gets no trap.
    """
    skip = "|".join(_FAST_BASH_BUILTINS)
    body = (
        # Under `set -x` the trap body would be traced before every command.
        "{ __gptme_trap_arg=$_; "
        f"case ${{BASH_COMMAND%% *}} in {skip}) ;; "
        f"*) {_shell_state_snapshot_cmd(state_path)} ;; "
        'esac; builtin : "$__gptme_trap_arg"; } 2>/dev/null'
    )
    install = f"trap {shlex.quote(body)} DEBUG\n"
    if keep_pipestatus:
        install = (
            "((BASH_VERSINFO[0] * 100 + BASH_VERSINFO[1] "
            f"< {_BASH_KEEPS_PIPESTATUS_IN_TRAPS})) || {install}"
        )
    return f"__gptme_old_debug=$(trap -p DEBUG 2>/dev/null || true)\n{install}"


def _snapshot_promoted_state(shell: ShellSession) -> str | None:
    """Copy the live env snapshot before the promoted shell's file is unlinked.

    Prefers the in-flight DEBUG snapshot (prefix exports of the command being
    promoted) and falls back to the last completed-command snapshot.
    """
    if not shell._has_state_snapshot() or not shell._state_path:
        return None
    try:
        return Path(shell._state_path).read_text(encoding="utf-8")
    except OSError:
        return None


def _apply_promoted_state(shell: ShellSession) -> None:
    """Restore exported env from a promoted shell, then return to its live cwd."""
    snapshot = _promoted_next_state.get()
    live_cwd = _promoted_next_cwd.get()
    _promoted_next_state.set(None)
    _promoted_next_cwd.set(None)
    if not snapshot:
        return
    fd, path = tempfile.mkstemp(prefix="gptme-shell-promote-", suffix=".sh")
    try:
        os.write(fd, snapshot.encode())
        os.close(fd)
        fd = -1
        shell.run(
            f"source {shlex.quote(path)} >/dev/null 2>&1 || true",
            output=False,
        )
        if live_cwd:
            shell.run(f"cd -- {shlex.quote(live_cwd)} && : ''", output=False)
    finally:
        if fd >= 0:
            os.close(fd)
        try:
            os.unlink(path)
        except OSError:
            pass


def _replace_promoted_shell(shell: ShellSession) -> None:
    """Release a busy shell and seed the next shell with its cwd and exports.

    Do not write the live cwd into ``_workspace_cwd``. That ContextVar is the
    server skip-chdir flag; mutating it would make later CLI shells skip
    process-wide chdir, and the worker already has a copied context so it
    would not see the write. Creating the replacement here would also block
    the promotion return on ``_init``.
    """
    shell.detach()
    _unregister_worker_shell(shell)
    _promoted_next_cwd.set(str(shell.live_cwd()))
    _promoted_next_state.set(_snapshot_promoted_state(shell))
    _shell_var.set(None)
    from ..hooks import current_conversation_id

    if conversation_id := current_conversation_id.get():
        with _conv_shell_lock:
            if _conversation_shells.get(conversation_id) is shell:
                _conversation_shells.pop(conversation_id, None)


def _register_conversation_shell(shell: ShellSession) -> None:
    """Register a shell in the conversation-level registry if a conversation context exists."""
    try:
        from ..hooks import current_conversation_id

        conv_id = current_conversation_id.get()
        if conv_id is None:
            return
        if _worker_owned_shell.get() is threading.current_thread():
            with _conv_shell_lock:
                _worker_shells.setdefault(conv_id, set()).add(shell)
                shell._worker_conversation_id = conv_id  # type: ignore[attr-defined]
            return
        with _conv_shell_lock:
            # Close any existing shell for this conversation before replacing
            old_shell = _conversation_shells.get(conv_id)
            if old_shell is not None and old_shell is not shell:
                try:
                    old_shell.close()
                except Exception as e:
                    logger.warning(
                        f"Error closing old shell for conversation {conv_id}: {e}"
                    )
            _conversation_shells[conv_id] = shell
    except ImportError:
        pass  # hooks module not available (e.g., during testing)


def _unregister_worker_shell(shell: ShellSession) -> None:
    """Remove a worker shell from the SESSION_END cleanup registry."""
    conv_id = getattr(shell, "_worker_conversation_id", None)
    if conv_id is None:
        return
    with _conv_shell_lock:
        shells = _worker_shells.get(conv_id)
        if shells is not None:
            shells.discard(shell)
            if not shells:
                _worker_shells.pop(conv_id, None)


def close_conversation_shell(conversation_id: str) -> None:
    """Close and remove the shell session for a conversation.

    Called by the SESSION_END hook to clean up shell file descriptors
    when a conversation's last session is removed.
    """
    with _conv_shell_lock:
        shell = _conversation_shells.pop(conversation_id, None)
        workers = _worker_shells.pop(conversation_id, set())
    for candidate in ([shell] if shell is not None else []) + list(workers):
        try:
            candidate.close()
            logger.debug(f"Closed shell session for conversation {conversation_id}")
        except Exception as e:
            logger.warning(
                f"Error closing shell for conversation {conversation_id}: {e}"
            )


def _session_end_shell_cleanup(
    manager: "LogManager",
    server_managed: bool = False,
    idle_cleanup: bool = False,
    **kwargs,
) -> "Generator[Message | StopPropagation, None, None]":
    """Close shell session for a conversation to prevent file descriptor leaks.

    Registered as a SESSION_END hook via ToolSpec.hooks so it's only loaded
    when the shell tool is active.
    """
    conversation_id = manager.logdir.name if manager.logdir else None
    if conversation_id:
        close_conversation_shell(conversation_id)
        ended = running_jobs(conversation_id)
        # The reset drops results that are still waiting for the next step.
        results = take_undelivered_results(conversation_id) if idle_cleanup else []
        reset_background_jobs(conversation_id, all_conversations=False)
        yield from results
        # A client that ends its server session did so on purpose; an idle
        # conversation loses its jobs without anybody asking for it.
        if ended and (idle_cleanup or not server_managed):
            yield jobs_ended_with_session(ended, idle_cleanup=idle_cleanup)


def get_shell_command(
    code: str | None, args: list[str] | None, kwargs: dict[str, str] | None
) -> str:
    """Get the shell command from code/args/kwargs."""
    if code is not None and args is not None:
        assert not args
        cmd = code.strip()
        cmd = cmd.removeprefix("$ ")
    elif kwargs is not None:
        cmd = kwargs.get("command", "")
        if not cmd or not cmd.strip():
            raise ValueError("the shell call's `command` is empty, so nothing was run")
    else:
        raise ValueError("No command provided")
    return cmd


def preview_shell(cmd: str, _: Path | None) -> str:
    """Prepare preview for shell command."""
    return cmd


def _get_truncation_budget(
    pre_env: str,
    post_env: str,
    default_pre: int,
    default_post: int,
) -> tuple[int, int]:
    """Resolve head/tail token budgets for output truncation.

    Reads ``pre_env`` and ``post_env`` env vars, falling back to defaults on
    missing or invalid values. Negative or zero values fall back too — the
    truncation path requires both to be positive.

    Env vars are re-read on every call so that users can adjust thresholds at
    runtime (e.g. via a shell alias) without restarting gptme.
    """

    def _resolve(name: str, default: int) -> int:
        raw = os.environ.get(name)
        if raw is None:
            return default
        try:
            value = int(raw)
        except ValueError:
            logger.warning("Invalid %s value: %r, using default %d", name, raw, default)
            return default
        if value <= 0:
            logger.warning(
                "Non-positive %s value: %d, using default %d", name, value, default
            )
            return default
        return value

    return _resolve(pre_env, default_pre), _resolve(post_env, default_post)


def _default_model_name() -> str:
    from ..llm.models import get_default_model  # fmt: skip

    model = get_default_model()
    return model.model if model else "cl100k_base"


def _matches_git_log_oneline(cmd: str) -> bool:
    if any(ch in cmd for ch in "\n|;&<>`$"):
        return False

    try:
        tokens = shlex.split(cmd)
    except ValueError:
        return False

    if len(tokens) < 3 or tokens[:2] != ["git", "log"]:
        return False

    return any(token == "--oneline" for token in tokens[2:])


def _matches_gh_list(cmd: str) -> bool:
    """Detect ``gh issue list`` or ``gh pr list`` commands (tabular output only)."""
    if any(ch in cmd for ch in "\n|;&<>`$"):
        return False

    try:
        tokens = shlex.split(cmd)
    except ValueError:
        return False

    if len(tokens) < 3 or tokens[0] != "gh":
        return False

    if not (tokens[1] in ("issue", "pr") and tokens[2] == "list"):
        return False

    # Reject JSON output formats — truncating a JSON array at line boundaries
    # produces invalid JSON that the model cannot parse.
    flags = tokens[3:]
    for i, tok in enumerate(flags):
        if tok.startswith("--json"):
            return False
        if tok.startswith("--format="):
            return False
        if tok == "--format" and i + 1 < len(flags) and flags[i + 1] == "json":
            return False

    return True


def _format_git_log_preview(
    cmd: str, stdout: str, logdir: Path | None, *, retained_path: Path | None = None
) -> str | None:
    lines = [line for line in strip_ansi_codes(stdout).splitlines() if line.strip()]
    if len(lines) <= _GIT_LOG_PREVIEW_LINES:
        return None

    saved_path = retained_path
    if logdir and saved_path is None:
        _, saved_path = save_large_output(
            content=stdout,
            logdir=logdir,
            output_type="shell",
            command_info=cmd,
        )

    omitted = len(lines) - _GIT_LOG_PREVIEW_LINES
    preview = "\n".join(
        lines[:_GIT_LOG_PREVIEW_LINES] + [f"... ({omitted} more commits omitted) ..."]
    )

    detail = f"Showing first {_GIT_LOG_PREVIEW_LINES} of {len(lines)} commits."
    if saved_path:
        detail += (
            f" Full output saved to {saved_path}; read that file for the complete list."
        )
    else:
        detail += (
            " Full output was not saved because no conversation logdir is active."
            " To get the full list, pipe through cat: `git log --oneline | cat`."
        )
    detail += " Use `git show <sha>` for a specific commit."

    body = detail + "\n\n" + md_codeblock("stdout", preview)

    if logdir and saved_path:
        model_name = _default_model_name()
        try:
            record_context_savings(
                logdir=logdir,
                source="shell",
                original_tokens=len_tokens(stdout, model_name),
                kept_tokens=len_tokens(body, model_name),
                command_info=f"git_log_oneline: {cmd}",
                saved_path=saved_path,
            )
        except OSError as e:
            logger.warning("Failed to record compact shell telemetry: %s", e)

    return body


def _format_gh_list_preview(
    cmd: str, stdout: str, logdir: Path | None, *, retained_path: Path | None = None
) -> str | None:
    """Format a compact preview for ``gh issue list`` / ``gh pr list`` output."""
    lines = [line for line in strip_ansi_codes(stdout).splitlines() if line.strip()]
    if len(lines) <= _GH_LIST_PREVIEW_LINES:
        return None

    saved_path = retained_path
    if logdir and saved_path is None:
        _, saved_path = save_large_output(
            content=stdout,
            logdir=logdir,
            output_type="shell",
            command_info=cmd,
        )

    omitted = len(lines) - _GH_LIST_PREVIEW_LINES
    preview = "\n".join(
        lines[:_GH_LIST_PREVIEW_LINES] + [f"... ({omitted} more items omitted) ..."]
    )

    detail = f"Showing first {_GH_LIST_PREVIEW_LINES} of {len(lines)} items."
    if saved_path:
        detail += (
            f" Full output saved to {saved_path}; read that file for the complete list."
        )
    else:
        detail += (
            " Full output was not saved because no conversation logdir is active."
            f" To get the full list, pipe through cat: `{cmd} | cat`."
        )
    detail += " Use `gh issue view <number>` or `gh pr view <number>` for details."

    body = detail + "\n\n" + md_codeblock("stdout", preview)

    if logdir and saved_path:
        model_name = _default_model_name()
        try:
            record_context_savings(
                logdir=logdir,
                source="shell",
                original_tokens=len_tokens(stdout, model_name),
                kept_tokens=len_tokens(body, model_name),
                command_info=f"gh_list: {cmd}",
                saved_path=saved_path,
            )
        except OSError as e:
            logger.warning("Failed to record compact shell telemetry: %s", e)

    return body


def _format_query_pruned_output(
    cmd: str,
    stdout: str,
    logdir: Path | None,
    *,
    retained_path: Path | None = None,
) -> str | None:
    plan = plan_tool_output_prune("shell", stdout, context_label=cmd)
    if not plan:
        return None

    lines = stdout.splitlines()
    pruned_stdout = plan.apply(lines)
    effective_logdir = logdir or get_path_fn()

    saved_path = retained_path
    if effective_logdir and saved_path is None:
        _, saved_path = save_large_output(
            content=stdout,
            logdir=effective_logdir,
            output_type="shell",
            command_info=cmd,
        )

    detail = f"Pruned to {plan.kept_lines} of {plan.total_lines} lines for the current query."
    if saved_path:
        detail += f" Full output saved to {saved_path}; read that file for the complete result."
    else:
        detail += " Full output was not saved because no conversation logdir is active."

    body = detail + "\n\n" + md_codeblock("stdout", pruned_stdout)

    if effective_logdir:
        try:
            kept_tokens = len_tokens(body, plan.model)
        except Exception:
            kept_tokens = plan.kept_tokens
        record_context_savings(
            logdir=effective_logdir,
            source="shell",
            original_tokens=plan.original_tokens,
            kept_tokens=kept_tokens,
            command_info=f"query-pruned: {cmd}",
            saved_path=saved_path,
        )

    return body


def _format_shell_output(
    cmd: str,
    stdout: str,
    stderr: str,
    returncode: int | None,
    interrupted: bool,
    allowlisted: bool,
    timed_out: bool = False,
    timeout_value: float | None = None,
    logdir: Path | None = None,
    byte_cap_exceeded: bool = False,
    cap_bytes: int | None = None,
    capture: BackgroundJob | None = None,
) -> str:
    """Format shell command output into a message."""
    # Strip ANSI escape sequences from output
    stdout = strip_ansi_codes(stdout)
    stderr = strip_ansi_codes(stderr)

    # Keep credentials printed by accident (`env`, `cat .env`) out of the
    # conversation and the provider request.
    from ..config import get_config  # deferred: avoid import cycle

    redacted_lines = 0
    if get_config().get_env_bool("GPTME_SHELL_REDACT_SECRETS", True):
        stdout, n_out = redact_secret_values_from_output(stdout)
        stderr, n_err = redact_secret_values_from_output(stderr)
        redacted_lines = n_out + n_err
    stdout, stderr = collapse_progress(stdout), collapse_progress(stderr)

    # Keep configured foreground previews, naming the one sanitized capture
    # instead of writing a second post-hoc representation.
    captured_output = (
        format_job_output(capture, "", "", omit_evicted_prefix=False, complete=True)
        if capture is not None and capture._spool_from_reader
        else "Output capture unavailable: conversation retained-stream quota exhausted."
        if capture is not None and capture._spool_quota_refused
        else None
    )
    # Selected previews may reuse a complete spool, but must not claim full
    # retention or bypass the quota when capture is partial/unavailable.
    retained_path = (
        capture.log_path
        if capture is not None
        and capture._spool_from_reader
        and capture._capture_finished.is_set()
        and not capture._capture_partial
        else None
    )
    can_select_preview = captured_output is None or retained_path is not None
    compact_stdout = None
    if (
        can_select_preview
        and returncode == 0
        and stdout
        and not stderr
        and not interrupted
        and not timed_out
        and not byte_cap_exceeded
        and _matches_git_log_oneline(cmd)
    ):
        try:
            compact_stdout = _format_git_log_preview(
                cmd, stdout, logdir, retained_path=retained_path
            )
        except OSError as e:
            logger.warning("Failed to format compact shell output: %s", e)

    if compact_stdout is None and (
        returncode == 0
        and stdout
        and not stderr
        and not interrupted
        and not timed_out
        and not byte_cap_exceeded
        and can_select_preview
        and _matches_gh_list(cmd)
    ):
        try:
            compact_stdout = _format_gh_list_preview(
                cmd, stdout, logdir, retained_path=retained_path
            )
        except OSError as e:
            logger.warning("Failed to format compact shell output: %s", e)

    if compact_stdout is None and (
        returncode == 0
        and stdout
        and not stderr
        and not interrupted
        and not timed_out
        and not byte_cap_exceeded
    ):
        try:
            if can_select_preview:
                compact_stdout = _format_query_pruned_output(
                    cmd, stdout, logdir, retained_path=retained_path
                )
        except OSError as e:
            logger.warning("Failed to format query-pruned shell output: %s", e)

    if compact_stdout is None:
        # Apply shortening logic with output storage
        pre_tokens, post_tokens = _get_truncation_budget(
            "GPTME_SHELL_TRUNC_PRE_TOKENS",
            "GPTME_SHELL_TRUNC_POST_TOKENS",
            default_pre=_TRUNC_PRE_TOKENS_DEFAULT,
            default_post=_TRUNC_POST_TOKENS_DEFAULT,
        )
        stderr_pre_tokens, stderr_post_tokens = _get_truncation_budget(
            "GPTME_SHELL_TRUNC_STDERR_PRE_TOKENS",
            "GPTME_SHELL_TRUNC_STDERR_POST_TOKENS",
            default_pre=_TRUNC_STDERR_PRE_TOKENS_DEFAULT,
            default_post=_TRUNC_STDERR_POST_TOKENS_DEFAULT,
        )
        stdout = _shorten_stdout(
            stdout,
            pre_tokens=pre_tokens,
            post_tokens=post_tokens,
            logdir=logdir,
            cmd=cmd,
            retained_capture=capture if captured_output is not None else None,
            retained_path=capture.log_path
            if captured_output is not None and capture
            else None,
        )
        stderr = _shorten_stdout(
            stderr,
            pre_tokens=stderr_pre_tokens,
            post_tokens=stderr_post_tokens,
            logdir=logdir,
            cmd=f"{cmd} (stderr)",
            retained_capture=capture if captured_output is not None else None,
            retained_path=capture.stderr_log_path
            if captured_output is not None and capture
            else None,
        )

    # Format header
    if byte_cap_exceeded:
        cap_bytes = cap_bytes or _DEFAULT_MAX_OUTPUT_BYTES
        cap_mib = cap_bytes / (1024 * 1024)
        header = f"Command killed (output exceeded {cap_mib:.0f} MiB cap)"
    elif timed_out:
        header = (
            f"Command timed out (after {timeout_value}s)"
            if timeout_value
            else "Command timed out"
        )
    elif interrupted:
        header = "Command interrupted"
    else:
        header = f"Ran {'allowlisted ' if allowlisted else ''}command"

    # Truncate long commands to reduce context waste (Issue #974)
    # The full command is already visible in the assistant's code block
    if len(cmd) > 100 or cmd.count("\n") > 2:
        first_line = cmd.split("\n")[0][:80]
        line_count = cmd.count("\n") + 1
        cmd_display = (
            f"{first_line}... ({line_count} {'line' if line_count == 1 else 'lines'})"
        )
    else:
        cmd_display = cmd

    msg = _format_block_smart(header, cmd_display, lang="bash") + "\n\n"

    # Add output
    if compact_stdout:
        msg += compact_stdout + "\n\n"
    elif stdout:
        msg += _format_block_smart("", stdout, "stdout").lstrip() + "\n\n"
    if stderr:
        msg += _format_block_smart("", stderr, "stderr").lstrip() + "\n\n"
    if captured_output is not None:
        msg += captured_output + "\n\n"
    if captured_output is None and not compact_stdout and not stdout and not stderr:
        if byte_cap_exceeded:
            msg += "No output before byte cap\n"
        elif timed_out:
            msg += "No output before timeout\n"
        elif interrupted:
            msg += "No output before interruption\n"
        else:
            msg += "No output\n"

    # Add status info
    if interrupted:
        if returncode is not None:
            msg += f"Process interrupted (return code: {returncode})\n"
        else:
            msg += "Process interrupted\n"
    elif byte_cap_exceeded or timed_out:
        pass  # Header already describes the termination; return code is synthetic
    elif returncode:
        msg += f"Return code: {returncode}\n"

    if redacted_lines:
        msg += (
            f"Redacted secret values on {redacted_lines} output "
            f"{'line' if redacted_lines == 1 else 'lines'} "
            "(set GPTME_SHELL_REDACT_SECRETS=0 to disable)\n"
        )

    return msg


def execute_shell_impl(
    cmd: str, logdir: Path | None, timeout: float | None = None
) -> Generator[Message, None, None]:
    """Execute shell command and format output."""
    shell = get_shell()
    shell.restart_after_interrupt()  # a second Ctrl+C may have cut the first one's short
    allowlisted = is_allowlisted(cmd, cwd=shell.get_cwd())
    workbooks = workbooks_in(cmd, shell.get_cwd())

    start_time = time.monotonic()
    # Classify interactive commands before choosing how to run them. Without a
    # usable TTY, leave parsing inside run() so promotion can cover its cost.
    commands = split_commands(cmd) if shell._can_use_tty() else None
    needs_tty = commands is not None and shell._needs_tty(cmd, _commands=commands)
    capture = None
    if logdir is not None and not _is_windows and not needs_tty:
        from uuid import uuid4

        capture = BackgroundJob(
            0,
            cmd,
            PromotedJobProcess(),
            time.time(),
            conversation_id=_current_conversation_id(),
            log_dir=logdir,
            capture_id=f"foreground-{uuid4().hex}",
        )
    foreground_timeout = _get_foreground_timeout()
    explicit_timeout = _explicit_timeout_seconds(cmd)
    if foreground_timeout is not None and explicit_timeout is not None:
        # A `timeout N` wrapping the whole call states how long the caller is
        # prepared to wait; don't promote before that limit (+ grace) is up.
        # If the hard limit would kill it first, keep normal promotion rather
        # than blocking the foreground until the hard kill.
        budget = explicit_timeout + _EXPLICIT_TIMEOUT_GRACE
        if timeout is None or budget < timeout:
            foreground_timeout = max(foreground_timeout, budget)
    # Promotion is POSIX-only: Windows has no start_new_session / killpg path.
    promoted = (
        not _is_windows
        and foreground_timeout is not None
        and (timeout is None or foreground_timeout < timeout)
        and not needs_tty
    )
    if promoted:
        result: dict[str, tuple[int | None, str, str]] = {}
        error: list[BaseException] = []
        finished = threading.Event()

        def run_foreground() -> None:
            try:
                # Echoes while it runs; muted if the command is promoted.
                result["value"] = shell.run(
                    cmd,
                    timeout=timeout,
                    capture=capture,
                    _commands=commands,
                )
            except BaseException as exc:
                error.append(exc)
            finally:
                finished.set()

        # copy_context() is required: Thread.start() does not propagate
        # ContextVars, and shell.run() reads workspace cwd from one.
        ctx = copy_context()
        worker = threading.Thread(target=ctx.run, args=(run_foreground,), daemon=True)
        worker.start()
        try:
            # Short waits, not one long one: an interrupt raised into this
            # thread from another (the TUI's Ctrl+C) lands only between them.
            # Not worker.join(): before Python 3.13, an interrupt inside it
            # marks the running thread as finished.
            deadline = time.monotonic() + (
                math.inf if foreground_timeout is None else foreground_timeout
            )
            while worker.is_alive() and (left := deadline - time.monotonic()) > 0:
                if finished.wait(min(left, 0.2)):
                    worker.join()
        except KeyboardInterrupt as e:
            # Ctrl-C lands on the main thread while it is blocked in join.
            # Kill the command (not bash): SIGINT-to-pgid waits for bash to
            # exit, but bash survives a child SIGINT, so that wait burns the
            # 10s fast-CI budget and leaves a busy shell for the next call.
            stdout, stderr = _partial_output_from_interrupt(e, shell)
            stopped_process = shell.process  # not the one that may replace it below
            if _restart_on_timeout(cmd):
                # In `make test; git push`, killing only the running child
                # would let Bash go on to the push.
                shell.interrupt_list()
                worker.join(5.0)  # includes starting the replacement shell
            else:
                _kill_descendants(
                    shell._command_parent_pid(), keep=shell.earlier_jobs()
                )
                worker.join(1.0)
            if worker.is_alive():
                _terminate_interrupted_shell(shell)
                worker.join(1.0)
            if worker.is_alive():
                try:
                    shell.close()
                except Exception:
                    pass
                # Clearing _shell_var makes independent_shell_context skip
                # _finish_worker_shell, so drop the registry entry here.
                _unregister_worker_shell(shell)
                if _shell_var.get() is shell:
                    _shell_var.set(None)
            else:
                shell.restart_after_interrupt()
            if "value" in result:
                returncode, stdout, stderr = result["value"]
            else:
                returncode = stopped_process.returncode
            interrupted = True
            timed_out = False
            byte_cap_exceeded = False
            promoted = False
        else:
            if worker.is_alive():
                shell.mute_terminal_echo()
                # The command is already executing in ``shell``. Register that
                # shell as the job and let the existing worker publish its
                # eventual result.
                process = PromotedJobProcess()

                def kill_promoted() -> None:
                    _kill_descendants(shell._command_parent_pid())
                    process.finish(-signal.SIGTERM)

                job = register_background_job(
                    cmd,
                    process,
                    start_time=time.time() - (time.monotonic() - start_time),
                    kill_callback=kill_promoted,
                    close_callback=shell.close,
                    output_callback=shell.active_output,
                    capture=capture,
                )
                # Converge on the direct-job capture: the job follows the
                # chunks this command already captured (and keeps capturing)
                # into its launch-time spool.  Without a conversation logdir
                # the job keeps the RAM-only callback path.
                adopted = adopt_foreground_capture(job, shell.capture_segments())
                _replace_promoted_shell(shell)
                # Read the deadline before anything else can end the command:
                # the reader clears it on exit, and a command that already
                # finished has no time left to report.
                promoted_deadline = shell._command_deadline
                command_done = finished.is_set()

                def publish() -> None:
                    worker.join()
                    job_returncode: int | None
                    if error:
                        job_returncode, stdout, stderr = -1, "", str(error[0])
                    else:
                        job_returncode, stdout, stderr = result["value"]
                    process.finish(job_returncode if job_returncode is not None else -1)
                    if adopted or job._spool_from_reader:
                        # Promotion can beat run()'s parsing/setup; the budget
                        # trigger may have opened the shared capture afterwards.
                        complete_adopted_job(
                            job,
                            error_text=str(error[0]) if error else None,
                            partial_reason=(
                                "foreground_byte_cap"
                                if job_returncode == -125
                                else None
                            ),
                        )
                    else:
                        complete_background_job(job, stdout, stderr)
                    shell.close()
                    job._close_callback = None

                threading.Thread(target=publish, daemon=True).start()
                partial_stdout, partial_stderr = shell.active_output()
                partial = format_job_output(job, partial_stdout, partial_stderr)
                tail = f"\n\nOutput so far:\n\n{partial}" if partial else ""
                timeout_note = ""
                if timeout is not None and not (
                    promoted_deadline is None and command_done
                ):
                    now = time.time()
                    remaining = max(0, (promoted_deadline or now + timeout) - now)
                    timeout_note = (
                        f"The current command has about {remaining:.1f}s left before "
                        f"its hard timeout (GPTME_SHELL_TIMEOUT={timeout:g}s per command). "
                        "For longer work, use `background: true` when starting the "
                        "shell call (no shell timeout); this job's timeout is unchanged."
                    )
                msg = (
                    f"Promoted to background shell job #{job.id} after "
                    f"{foreground_timeout:g}s: `{cmd}`\n\n"
                    "The command is still running. Its exit code and output "
                    "will be reported automatically when it finishes. It is stopped "
                    "when this gptme session ends.\n\n"
                    + (f"{timeout_note}\n\n" if timeout_note else "")
                    + f"{control_commands_help(job.id)}{tail}"
                )
                yield Message(
                    "system",
                    msg,
                    terminal_display_content=(
                        f"Promoted to background shell job #{job.id} after "
                        f"{foreground_timeout:g}s; completion will be reported automatically. "
                        + (f"{timeout_note} " if timeout_note else "")
                        + (
                            f"Stop it with job_stop({job.id}) from the jobs tool (not a PID)."
                            if _jobs_tool_loaded()
                            else f"No job controls are loaded; #{job.id} is not a PID."
                        )
                    ),
                )
                return
            if error:
                raise error[0]
            returncode, stdout, stderr = result["value"]
    else:
        try:
            returncode, stdout, stderr = shell.run(
                cmd, timeout=timeout, capture=capture, _commands=commands
            )
        except KeyboardInterrupt as e:
            # Extract partial output and handle subprocess termination
            stdout = stderr = ""
            if e.args and isinstance(e.args[0], tuple) and len(e.args[0]) == 2:
                stdout, stderr = e.args[0]

            if not shell._statement_in_shell:
                # Interrupted on the TTY path (or before any statement ran):
                # _run_with_tty already killed its own `bash -c`, the persistent
                # Bash is idle, and the exception skips the remaining statements.
                # Leave Bash, and the background jobs it holds, alone.
                returncode = None
            elif not _is_windows and _restart_on_timeout(cmd):
                # A child may handle SIGINT and exit normally (pytest does),
                # and Bash then goes on to the next statement.
                shell.interrupt_list()
                returncode = -signal.SIGKILL
                shell.restart_after_interrupt()
            else:
                _terminate_interrupted_shell(shell)
                returncode = shell.process.returncode

            interrupted = True
            timed_out = False
            byte_cap_exceeded = False
        except Exception as e:
            raise ValueError(f"Shell error: {e}") from None
        else:
            interrupted = False
            timed_out = returncode == -124
            byte_cap_exceeded = returncode == -125

    if promoted:
        interrupted = False
        timed_out = returncode == -124
        byte_cap_exceeded = returncode == -125
    duration = time.monotonic() - start_time

    # Format and yield output
    msg = _format_shell_output(
        cmd,
        stdout,
        stderr,
        returncode,
        interrupted,
        allowlisted,
        timed_out,
        timeout_value=timeout,
        logdir=logdir,
        byte_cap_exceeded=byte_cap_exceeded,
        cap_bytes=_get_max_output_bytes() if byte_cap_exceeded else None,
        capture=capture,
    )
    # Workspace-awareness: notify when cd enters a directory with gptme.toml.
    # Append hint text directly to the command output (single yield) so no
    # separate message is interleaved between the assistant tool_calls entry
    # and the tool response.  The serializer converts system messages without
    # a call_id to user-role messages; any message interleaved between
    # tool_calls and the tool result causes strict providers (e.g. Moonshot AI
    # / kimi-k2.6) to reject the conversation with a 400 error.
    workspace_hint_content = ""
    if returncode == 0 and not interrupted:
        cmd_stripped = cmd.strip()
        if cmd_stripped.startswith("cd ") or cmd_stripped == "cd":
            hint = _check_workspace_config()
            if hint:
                workspace_hint_content = "\n\n" + hint.content

    # If the shell died and was restarted during this call, tell the model
    # (same single-yield rule as the workspace hint).
    restart_notice = shell.consume_restart_notice()
    if isinstance(restart_notice, str) and restart_notice:
        workspace_hint_content += "\n\n" + restart_notice

    # The same for a call that stopped before its last command.
    skipped_notice = shell.consume_skipped_notice()
    if isinstance(skipped_notice, str) and skipped_notice:
        workspace_hint_content += "\n\n" + skipped_notice

    # Also when the command failed: it may have saved the file before that.
    workbook_note = lost_parts_note(workbooks)
    if workbook_note:
        workspace_hint_content += "\n\n" + workbook_note

    # stdout/stderr were already streamed live by ShellSession (both the
    # persistent-pipe and the TTY path stream as bytes arrive), so the
    # terminal projection only needs to render details that were not already
    # shown: the header (with duration/line-count for a non-TTY reader
    # tailing a log), and any failure/truncation detail.
    header_line = msg.split("\n\n", 1)[0]
    line_count = len(stdout.splitlines()) + len(stderr.splitlines())
    meta_bits = [f"{duration:.1f}s"]
    if line_count:
        meta_bits.append(f"{line_count} {'line' if line_count == 1 else 'lines'}")
    meta_suffix = " · " + " · ".join(meta_bits)
    if header_line.endswith("```"):
        header_line += "\n" + meta_suffix.lstrip(" ·")
    else:
        header_line += meta_suffix
    terminal_parts = [header_line]
    if not stdout and not stderr:
        remainder = msg.split("\n\n", 1)[1] if "\n\n" in msg else ""
        if remainder.strip():
            terminal_parts.append(remainder.strip())
    else:
        if interrupted:
            terminal_parts.append("Command interrupted")
        elif returncode:
            terminal_parts.append(f"Return code: {returncode}")
        # Detail markers generated by compact/truncated formatting precede the
        # first output codeblock. Do not scan user output: it can legitimately
        # contain marker-like text that was already streamed to the terminal.
        # A multi-line or backticked command is itself a fenced block: skip it
        # so its fence isn't mistaken for the first output codeblock.
        details = re.sub(
            r"\A[^\n]*:\n(`{3,})bash\n.*?\n\1\n", "", msg, flags=re.DOTALL
        ).split("```", 1)[0]
        truncation_lines = [
            line.strip()
            for line in details.splitlines()
            if line.strip().startswith("... (") and "truncated" in line
        ]
        if truncation_lines:
            terminal_parts.extend(truncation_lines)
        # Compact previews (git-log/gh-list/query-pruned) put their recovery
        # info — the kept/total counts and saved-output path — in a detail
        # line ahead of the codeblock, not in a "... (truncated)" marker.
        # Without it, users can't tell how much was pruned or where to find
        # the rest.
        compact_detail_lines = [
            line.strip()
            for line in details.splitlines()
            if line.strip().startswith(("Showing first ", "Pruned to "))
        ]
        if compact_detail_lines:
            terminal_parts.extend(compact_detail_lines)
        # Only long output is saved, and the terminal may have shown just part of it.
        if capture is not None and capture._spool_from_reader:
            whole = capture._capture_finished.is_set() and not capture._capture_partial
            label = "Full output" if whole else "Partial output"
            if stdout and capture.log_path:
                terminal_parts.append(f"{label}: `{capture.log_path}`")
            if stderr and capture.stderr_log_path:
                terminal_parts.append(f"{label} (stderr): `{capture.stderr_log_path}`")
    if workspace_hint_content:
        terminal_parts.append(workspace_hint_content.strip())

    # A normal nonzero command exit still completed. Reserve tool failure
    # for an interrupted/incomplete shell, not grep's no-match status.
    shell_failed = (
        interrupted
        or returncode is None
        or returncode < 0
        or (isinstance(restart_notice, str) and bool(restart_notice))
        # No replacement shell: the next call cannot run.
        or getattr(shell, "_restart_failed", False) is True
    )
    yield Message(
        "system",
        msg + workspace_hint_content,
        metadata={"tool_status": "failed"} if shell_failed else None,
        terminal_display_content="\n\n".join(terminal_parts),
    )

    if interrupted:
        raise KeyboardInterrupt from None


# Workspace paths already hinted this session, so we don't spam the
# "Workspace detected" message on every cd into the same workspace.
_hinted_workspaces: set[str] = set()


def _subagent_available() -> bool:
    """Whether ``subagent()`` is callable from the ipython tool this session.

    Suggesting the call when it isn't available yields a NameError, so check
    that:
    - both the subagent and ipython tools are loaded,
    - ``subagent`` is actually registered as an ipython function (a subagent
      tool enabled mid-session may not have been), and
    - Python runs in-process: the docker/wasmtime sandbox backends don't
      expose host-registered functions.
    """
    from . import has_tool  # fmt: skip

    if not (has_tool("subagent") and has_tool("ipython")):
        return False
    if os.environ.get("GPTME_SANDBOX", "none").lower() in ("docker", "wasmtime"):
        return False
    # ipython is loaded, so this module is already imported.
    from .python import registered_functions  # fmt: skip

    return "subagent" in registered_functions


def _check_workspace_config() -> Message | None:
    """Return a hint message if the current directory has a gptme.toml config.

    Called after a successful ``cd`` to let the agent know it can spawn a
    workspace-aware subagent instead of running in a generic context.
    Returns None if no gptme.toml is found (or CWD lookup fails), if the
    subagent tool is not loaded (the suggested call would fail), or if this
    workspace has already been hinted this session.

    Uses the persistent shell's cwd, not ``Path.cwd()``. In server contexts
    ``_set_cwd`` skips process-wide ``os.chdir`` when ``get_workspace_cwd()``
    is set, so a process-cwd lookup would miss the directory the agent just
    ``cd``'d into.
    """
    try:
        shell = get_shell()
        cwd = shell.get_cwd().resolve()
    except (FileNotFoundError, OSError, AttributeError):
        # Hint is best-effort: a missing shell session or a vanished cwd
        # must not crash the tool response. AttributeError covers a None
        # session if a caller stubbed get_shell(); production get_shell()
        # always constructs one.
        return None

    config_file = cwd / "gptme.toml"
    if not config_file.exists():
        return None

    # The hint suggests calling subagent(); only show it when that works.
    # Checked before recording the workspace, so the hint can still appear
    # if the tool is loaded later in the session.
    if not _subagent_available():
        return None

    # Only hint once per workspace per session.
    workspace_key = str(cwd)
    if workspace_key in _hinted_workspaces:
        return None
    _hinted_workspaces.add(workspace_key)

    return Message(
        "system",
        f"📂 Workspace detected: `{cwd}` has a `gptme.toml` config.\n"
        f"To work within this workspace context (custom tools, files, prompt), "
        f"spawn a subagent here (the first argument is any short ID you choose "
        f"for the subagent):\n"
        f"```ipython\n"
        f'subagent("workspace-task", "Your task here", workdir="{cwd}", use_subprocess=True)\n'
        f"```\n"
        f"The subagent will load the workspace config from `{config_file}`.",
    )


def _live_process_cwd(pid: int) -> str | None:
    """Best-effort live cwd for a running shell process."""
    if _is_windows:
        return None
    try:
        return os.readlink(f"/proc/{pid}/cwd")
    except OSError:
        pass
    if sys.platform != "darwin":
        return None
    try:
        out = subprocess.check_output(
            ["lsof", "-a", "-p", str(pid), "-d", "cwd", "-Fn"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.splitlines():
        if line.startswith("n"):
            return line[1:]
    return None


def _partial_output_from_interrupt(
    exc: KeyboardInterrupt, shell: ShellSession
) -> tuple[str, str]:
    """Prefer KeyboardInterrupt payload, else output captured so far."""
    if exc.args and isinstance(exc.args[0], tuple) and len(exc.args[0]) == 2:
        stdout, stderr = exc.args[0]
        if isinstance(stdout, str) and isinstance(stderr, str):
            return stdout, stderr
    return shell.active_output()


def _terminate_interrupted_shell(
    shell: ShellSession, log_context: str = "Shell command"
) -> None:
    logger.info("%s interrupted, sending SIGINT to subprocess", log_context)
    try:
        if _is_windows:  # pragma: no cover - Windows only
            kill_process_tree(shell.process)
            shell.process.wait(timeout=2.0)
        else:
            pgid = os.getpgid(shell.process.pid)
            os.killpg(pgid, signal.SIGINT)
            shell.process.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        logger.info("Process didn't exit gracefully, terminating")
        try:
            if _is_windows:
                shell.process.kill()
            else:
                pgid = os.getpgid(shell.process.pid)
                os.killpg(pgid, signal.SIGTERM)
        except Exception:
            pass
    except Exception as e:
        logger.warning("Error terminating interrupted process: %s", e)


def get_path_fn(*args, **kwargs) -> Path | None:
    from ..logmanager import LogManager  # fmt: skip

    manager = LogManager.get_current_log()
    return manager.logdir if manager and manager.logdir else None


def _get_foreground_timeout() -> float | None:
    """Return the foreground soft timeout; zero disables promotion.

    Promotion itself is POSIX-only (see ``execute_shell_impl``). This helper
    still parses the env var on Windows so invalid values are logged, but the
    setting has no effect there.
    """
    raw = os.environ.get("GPTME_SHELL_FOREGROUND_TIMEOUT", "120")
    try:
        timeout = float(raw)
        if not math.isfinite(timeout):
            raise ValueError
    except ValueError:
        logger.warning(
            "Invalid GPTME_SHELL_FOREGROUND_TIMEOUT value: %s, using 120s", raw
        )
        return 120.0
    return timeout if timeout > 0 else None


# Extra foreground time granted beyond a leading `timeout N` before promotion,
# so the command's own timeout fires (and is reported) in the foreground.
_EXPLICIT_TIMEOUT_GRACE = 5.0
_TIMEOUT_DURATION_RE = re.compile(r"(\d+(?:\.\d*)?|\.\d+)([smhd]?)")
_TIMEOUT_UNITS = {"": 1.0, "s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}


def _parse_timeout_duration(value: str) -> float | None:
    match = _TIMEOUT_DURATION_RE.fullmatch(value)
    if not match:
        return None
    return float(match.group(1)) * _TIMEOUT_UNITS[match.group(2)]


def _explicit_timeout_seconds(cmd: str) -> float | None:
    """Return the limit of ``timeout DURATION cmd`` when it bounds the whole call.

    Includes ``-k/--kill-after``. Returns None unless the tool call parses as a
    single simple command starting with ``timeout`` (redirections allowed; no
    ``;``, ``&&``, ``||``, pipes, ``&`` or further statements, which would run
    outside the timeout), and for a zero duration (which disables the limit).
    Quoted arguments such as ``bash -c 'a; b'`` stay inside the timeout.
    """
    if "timeout" not in cmd:
        return None  # Skip the parser for the common case.
    root = _parse_bash(cmd.encode())
    if root.has_error:
        return None
    statements = [c for c in root.named_children if c.type != "comment"]
    if len(statements) != 1 or len(root.children) != len(root.named_children):
        return None  # Several statements, or a trailing `&`/`;`.
    node = statements[0]
    if node.type == "redirected_statement":
        node = node.child_by_field_name("body") or node.children[0]
    if node.type != "command" or node.text is None:
        return None
    if _has_descendant(node, ("command_substitution", "process_substitution")):
        return None  # Bash runs these before `timeout` starts: not bounded.
    try:
        tokens = shlex.split(node.text.decode())
    except ValueError:
        return None
    if not tokens or os.path.basename(tokens[0]) not in ("timeout", "gtimeout"):
        return None
    kill_after = 0.0
    i = 1
    while i < len(tokens):
        token = tokens[i]
        if token == "--":
            i += 1
            break
        if token in ("-s", "--signal"):
            i += 2
            continue
        if token in ("-k", "--kill-after"):
            value = tokens[i + 1] if i + 1 < len(tokens) else ""
            i += 2
        elif token.startswith(("--kill-after=", "-k")):
            value = token.split("=", 1)[1] if "=" in token else token[2:]
            i += 1
        elif token.startswith("-"):
            i += 1  # -v, --foreground, --preserve-status, -sKILL, --signal=...
            continue
        else:
            break
        parsed = _parse_timeout_duration(value)
        if parsed is None:
            return None
        kill_after = parsed
    # The duration must be followed by the command it limits.
    if i + 1 >= len(tokens):
        return None
    duration = _parse_timeout_duration(tokens[i])
    if not duration:
        return None
    return duration + kill_after


def _has_descendant(node: "Node", types: tuple[str, ...]) -> bool:
    stack = list(node.children)
    while stack:
        child = stack.pop()
        if child.type in types:
            return True
        stack.extend(child.children)
    return False


_LEGACY_CONTROL_RE = re.compile(
    r"(?P<verb>output|wait|kill|job-kill) (?P<id>\d+)(?: (?P<arg>[^\s]+))?"
)


def _jobs_tool_loaded() -> bool:
    return jobs_controls_reachable()


def _legacy_job_control_pointer(cmd: str) -> str | None:
    """Point a bare legacy job control at the jobs tool.

    ``job-kill N`` is not a Bash command, so it is always answered. ``jobs``,
    ``output N`` and ``wait N`` are Bash's own: they are answered once per
    command text when they name this conversation's managed jobs, then run as
    Bash. ``kill N`` is answered for as long as job N runs: a repeat usually
    still means the job, and Bash would signal whatever process has PID N.
    """
    if not jobs_controls_reachable():
        return None  # Nothing to point at: the command runs as Bash.
    always = False
    tail = ""
    if cmd == "jobs":
        if not list_background_jobs():
            return None
        use = "jobs_list()"
    else:
        match = _LEGACY_CONTROL_RE.fullmatch(cmd)
        if match is None:
            return None
        verb, job_id = match.group("verb"), int(match.group("id"))
        always = verb == "job-kill"
        job = get_background_job(job_id)
        if not always and job is None:
            return None
        arg = match.group("arg")
        if arg and verb == "kill":
            return None  # `kill N SIG-or-PID`: not a job control, runs as Bash.
        if verb == "kill" and job is not None and job.is_running():
            always = True
            tail = f" To signal PID {job_id} instead, use `command kill {job_id}`."
        if (
            arg
            and verb == "wait"
            and (arg.isdigit() or _parse_timeout_duration(arg) is None)
        ):
            # `wait N M` / `wait N %2`: Bash waiting on several targets, not a timeout.
            return None
        output_call = f"job_output({job_id}, new=True)" if arg == "--new" else None
        wait_call = f"job_wait({job_id}, timeout={arg!r})" if arg else None
        use = {
            "output": output_call or f"job_output({job_id})",
            "wait": wait_call or f"job_wait({job_id})",
            "kill": f"job_stop({job_id})",
            "job-kill": f"job_stop({job_id})",
        }[verb]
    from .shell_background import _current_conversation_id, _job_lock

    key = (_current_conversation_id(), cmd)
    # reset_background_jobs iterates this set under _job_lock (SESSION_END).
    with _job_lock:
        if not always and key in _legacy_pointer_shown:
            return None
        _legacy_pointer_shown.add(key)
    if not always:
        tail = " Send the same command again to run it as Bash."
    return (
        f"Not run: `{cmd}` is no longer a gptme job control. Managed background jobs "
        f"are controlled with the `jobs` tool: `{use}`. In the shell this is plain "
        f"Bash, where a number is a PID or Bash job number.{tail}"
    )


def _get_timeout() -> float | None:
    timeout: float | None = 1200.0
    timeout_env = os.environ.get("GPTME_SHELL_TIMEOUT")
    if timeout_env is not None:
        try:
            timeout = float(timeout_env)
            if timeout <= 0:
                timeout = None
        except ValueError:
            logger.warning(
                "Invalid GPTME_SHELL_TIMEOUT value: %s, using default 1200s (20 minutes)",
                timeout_env,
            )
            timeout = 1200.0
    return timeout


def execute_shell(
    code: str | None,
    args: list[str] | None,
    kwargs: dict[str, str] | None,
) -> Generator[Message, None, None]:
    """Execute a shell command, optionally as a harness-owned background job."""
    cmd = get_shell_command(code, args, kwargs)
    cmd_stripped = cmd.strip()
    background_value: object = (kwargs or {}).get("background", False)
    background = background_value is True or (
        isinstance(background_value, str)
        and background_value.lower() in {"1", "true", "yes", "on"}
    )

    # Job control lives in the typed `jobs` tool. The shell runs everything as
    # Bash, except that a bare legacy control naming a managed job gets a
    # pointer before it runs, so `kill 2` never silently means PID 2.
    if (pointer := _legacy_job_control_pointer(cmd_stripped)) is not None:
        yield Message("system", pointer)
        return
    if (self_kill := find_self_kill(cmd)) is not None:
        yield Message("system", self_kill)
        return

    timeout = _get_timeout()

    # Check with shellcheck if available
    has_issues, should_block, shellcheck_msg = check_with_shellcheck(cmd)
    if has_issues:
        if should_block:
            yield Message("system", format_denial(shellcheck_msg))
            return
        yield Message("system", shellcheck_msg)

    is_denied, deny_reason, matched_cmd = is_denylisted(cmd)
    if is_denied:
        yield policy_block_message(
            "denylist", format_denylist_denial(matched_cmd, deny_reason)
        )
        return

    logger.debug("Routing shell command through hook chain: %s", cmd[:80])

    def execute_fn(command: str, path: Path | None) -> Generator[Message, None, None]:
        is_edited_denied, edited_deny_reason, edited_matched_cmd = is_denylisted(
            command
        )
        if is_edited_denied:
            yield policy_block_message(
                "denylist",
                format_denylist_denial(edited_matched_cmd, edited_deny_reason),
            )
            return
        # The user may have edited the command at the confirmation prompt.
        if command != cmd and (edited_self_kill := find_self_kill(command)):
            yield Message("system", edited_self_kill)
            return
        if background:
            state = get_shell().variables()
            state_note = ""
            if state is None:
                state_note = (
                    "The foreground shell's variables could not be passed on "
                    "(too large, or not readable): this job has those "
                    "gptme was started with.\n\n"
                )
            try:
                job = start_background_job(
                    command,
                    memory_limit=_get_memory_limit(),
                    shell_state=state,
                )
            except (OSError, RuntimeError) as exc:
                # RuntimeError: the configured sandbox backend is unavailable.
                yield Message("system", f"Error: Failed to start background job: {exc}")
                return
            yield Message(
                "system",
                f"Started background shell job #{job.id}: `{command}`\n\n"
                f"{state_note}"
                "Its exit code and output will be reported automatically when "
                "it finishes. It is stopped when this gptme session ends.\n\n"
                f"{control_commands_help(job.id)}",
            )
            return
        yield from execute_shell_impl(command, path, timeout=timeout)

    yield from execute_with_confirmation(
        cmd,
        args,
        kwargs,
        execute_fn=execute_fn,
        get_path_fn=get_path_fn,
        preview_fn=preview_shell,
        preview_lang="bash",
        confirm_msg="Run command in background?" if background else "Run command?",
        allow_edit=True,
        confirmation_workspace=get_shell().get_cwd(),
    )


def _format_block_smart(header: str, cmd: str, lang="") -> str:
    # prints block as a single line if it fits, otherwise as a code block
    s = ""
    if header:
        s += f"{header}:"
    # Single-line content is inlined, unless it contains backticks: those would
    # break the inline code span, so fall through to a fenced block instead.
    if len(cmd.split("\n")) == 1 and "`" not in cmd:
        s += f" `{cmd}`"
    else:
        # Use a fence longer than any backtick run in the content, so output
        # that itself contains ``` (e.g. `cat README.md`) cannot close the block early.
        # Conservative: counts any backtick run, not just line-start runs
        # (the only ones CommonMark treats as closing fences).
        longest_run = max((len(m) for m in re.findall(r"`+", cmd)), default=0)
        fence = "`" * max(3, longest_run + 1)
        s += f"\n{fence}{lang}\n{cmd}\n{fence}"
    return s


def _shorten_stdout(
    stdout: str,
    pre_lines=None,
    post_lines=None,
    pre_tokens=None,
    post_tokens=None,
    strip_dates=False,
    strip_common_prefix_lines=0,
    logdir: Path | None = None,
    cmd: str | None = None,
    retained_capture: BackgroundJob | None = None,
    retained_path: Path | None = None,
) -> str:
    lines = stdout.split("\n")

    # Save full output before truncation if it will be truncated
    will_truncate_by_lines = (
        pre_lines is not None
        and post_lines is not None
        and len(lines) > pre_lines + post_lines
    )
    will_truncate_by_tokens = False
    tokenizer = None
    tokens: list[int] = []
    # Model whose tokenizer produced ``tokens`` from ``stdout``, if any.
    stdout_tokens_model: str | None = None
    # Resolved lazily on first use, reused by tokenizer + savings-recording paths.
    model_name: str | None = None
    if pre_tokens is not None and post_tokens is not None:
        from ..llm.models import get_default_model  # fmt: skip

        model = get_default_model()
        model_name = model.model if model else "gpt-4"
        tokenizer = get_tokenizer(model_name)
        if tokenizer is not None:
            tokens = encode_text(tokenizer, stdout)
            stdout_tokens_model = model_name
            will_truncate_by_tokens = len(tokens) > pre_tokens + post_tokens
        else:
            # Char-based approximation (~4 chars/token) when tokenizer unavailable
            will_truncate_by_tokens = len(stdout) > (pre_tokens + post_tokens) * 4

    # If truncation will happen, save full output to file
    saved_path = (
        retained_path
        if retained_capture
        and not retained_capture._capture_partial
        and retained_capture._capture_finished.is_set()
        and (will_truncate_by_lines or will_truncate_by_tokens)
        else None
    )
    if (will_truncate_by_lines or will_truncate_by_tokens) and retained_capture is None:
        # Fallback: if the caller didn't pass logdir (e.g. a code path that
        # bypassed execute_shell's get_path_fn), try the current LogManager
        # context directly. This avoids silent telemetry loss in cases where
        # the parameter wasn't threaded through correctly.
        if logdir is None:
            from ..logmanager import LogManager  # fmt: skip

            manager = LogManager.get_current_log()
            if manager and manager.logdir:
                logdir = manager.logdir
                logger.debug(
                    "_shorten_stdout: recovered logdir from current LogManager"
                )

        if logdir is not None:
            command_info = f"Command: {cmd}" if cmd else None
            original_tokens = (
                len(tokens)
                if (will_truncate_by_tokens and tokenizer is not None)
                else None
            )
            _, saved_path = save_large_output(
                content=stdout,
                logdir=logdir,
                output_type="shell",
                command_info=command_info,
                original_tokens=original_tokens,
            )
        else:
            logger.warning(
                "_shorten_stdout: truncating output but no logdir is available; "
                "full output will not be saved and context-savings ledger entry "
                "will be skipped (cmd=%s, lines=%s)",
                cmd,
                len(lines),
            )

    # NOTE: This can cause issues when, for example, reading a CSV with dates in the first column
    if strip_dates:
        # strip iso8601 timestamps
        lines = [
            re.sub(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[.]\d{3,9}Z?", "", line)
            for line in lines
        ]
        # strip dates like "2017-08-02 08:48:43 +0000 UTC"
        lines = [
            re.sub(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}( [+]\d{4})?( UTC)?", "", line)
            for line in lines
        ]

    # strip common prefixes, useful for things like `gh runs view`
    if strip_common_prefix_lines and len(lines) >= strip_common_prefix_lines:
        prefix = os.path.commonprefix([line.rstrip() for line in lines])
        if prefix:
            lines = [line[len(prefix) :] for line in lines]

    # check that if pre_lines is set, so is post_lines, and vice versa
    assert (pre_lines is None) == (post_lines is None)
    # Skip line truncation if token truncation will happen (token truncation is more precise)
    if (
        pre_lines is not None
        and post_lines is not None
        and len(lines) > pre_lines + post_lines
        and not will_truncate_by_tokens
    ):
        truncation_msg = f"... ({len(lines) - pre_lines - post_lines} lines truncated"
        if saved_path:
            truncation_msg += f", full output saved to {saved_path}"
        truncation_msg += ") ..."
        lines = lines[:pre_lines] + [truncation_msg] + lines[-post_lines:]

    # check that if pre_tokens is set, so is post_tokens, and vice versa
    assert (pre_tokens is None) == (post_tokens is None)
    if pre_tokens is not None and post_tokens is not None:
        if not will_truncate_by_tokens and tokenizer is None:
            # tokenizer may still be unavailable (char-based estimate used above);
            # try once more for a precise check before deciding not to truncate.
            from ..llm.models import get_default_model  # fmt: skip

            model = get_default_model()
            model_name = model.model if model else "gpt-4"
            tokenizer = get_tokenizer(model_name)
            if tokenizer is not None:
                tokens = encode_text(tokenizer, stdout)
                stdout_tokens_model = model_name
        if tokenizer is not None and len(tokens) > pre_tokens + post_tokens:
            truncation_msg = "... (output truncated"
            if saved_path:
                truncation_msg += f", full output saved to {saved_path}"
            truncation_msg += ") ..."
            lines = (
                [tokenizer.decode(tokens[:pre_tokens])]
                + [truncation_msg]
                + [tokenizer.decode(tokens[-post_tokens:])]
            )
        elif tokenizer is None and will_truncate_by_tokens:
            # Char-based fallback when tokenizer unavailable (~4 chars/token)
            pre_chars = pre_tokens * 4
            post_chars = post_tokens * 4
            truncation_msg = "... (output truncated"
            if saved_path:
                truncation_msg += f", full output saved to {saved_path}"
            truncation_msg += ") ..."
            lines = [stdout[:pre_chars]] + [truncation_msg] + [stdout[-post_chars:]]

    result = "\n".join(lines)

    if saved_path and logdir:
        if model_name is None:
            from ..llm.models import get_default_model  # fmt: skip

            model = get_default_model()
            model_name = model.model if model else "gpt-4"
        record_context_savings(
            logdir=logdir,
            source="shell",
            # Reuse the encoding made above for the same model and text: a
            # second pass over a multi-MiB output costs as much as the first.
            original_tokens=len(tokens)
            if stdout_tokens_model == model_name
            else len_tokens(stdout, model_name),
            kept_tokens=len_tokens(result, model_name),
            command_info=cmd,
            saved_path=saved_path,
        )

    return result


tool = ToolSpec(
    name="shell",
    desc="Executes shell commands.",
    instructions=instructions,
    instructions_format=instructions_format,
    examples=examples,
    execute=execute_shell,
    block_types=["shell"],
    parameters=[
        Parameter(
            name="command",
            type="string",
            description="The shell command with arguments to execute.",
            required=True,
        ),
        Parameter(
            name="background",
            type="boolean",
            description=(
                "Run the whole tool call in a separate shell that starts with the "
                "foreground shell's cwd and variables. Defaults to false "
                "(foreground execution)."
            ),
            required=False,
        ),
    ],
    # Register shell allowlist hook with high priority (10)
    # This auto-confirms allowlisted commands before CLI/server hooks (priority 0)
    hooks={
        "allowlist": ("tool.confirm", shell_allowlist_hook, 10),
        "background_completion": ("step.pre", background_job_completion_hook, 900),
        "background_wait": ("loop.continue", background_job_wait_hook, 1500),
        "session_end": ("session.end", _session_end_shell_cleanup, 0),
    },
    hints=frozenset({"code-exec", "destructive"}),
)
__doc__ = tool.get_doc(__doc__)
