from __future__ import annotations

import atexit
import gc
import importlib
import importlib.metadata as _ilm
import logging
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from difflib import get_close_matches
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import click
from click.core import ParameterSource

from ..constants import MULTIPROMPT_SEPARATOR
from ..dirs import create_logs_dir, get_logs_dir
from ..util.multiprompt import group_prompt_args as _group_prompt_args
from ..util.multiprompt import parse_args_keeping_dash_text
from ..util.stdio import reserve_json_stdout
from .completion import complete_model, complete_prompt, complete_tools
from .conversation_picker import pick_log
from .fatal_error import EXIT_AUTH_ERROR as EXIT_AUTH_ERROR
from .fatal_error import EXIT_MODEL_UNAVAIL as EXIT_MODEL_UNAVAIL
from .fatal_error import EXIT_RATE_LIMIT as EXIT_RATE_LIMIT
from .fatal_error import (
    ReportLogsDirError,
    _classify_fatal_error,
    _format_fatal_error,
    _log_fatal_error,
    _write_terminal_error_to_log,
    is_setup_error,
)
from .fatal_error import (
    _is_conversation_lock_error as _is_conversation_lock_error,
)
from .named_resume import ensure_new_conversation, warn_named_resume
from .persist_option import persist_option
from .piped_input import (
    piped_at_a_terminal,
    read_stdin,
    say_nothing_was_piped,
)

# NOTE: keep module-level imports of the wider gptme package out of this file.
# Importing gptme.cli.main should stay cheap: `gptme --help`, `--version`, and
# external-subcommand dispatch (`gptme foo` -> `gptme-foo`) all pay for it, and
# CI benchmarks it (.github/workflows/benchmark.yml). Heavy modules (chat, llm,
# tools, prompts, logmanager, ...) are imported inside the functions that need
# them instead.

if TYPE_CHECKING:
    from collections.abc import Callable

    from click.shell_completion import CompletionItem

    from ..logmanager import LogManager
    from ..profiles import Profile
    from ..tools import ToolFormat

logger = logging.getLogger(__name__)

# Core scripts shipped with gptme itself — dynamically discovered from the
# installed package's console_scripts entry points so this never drifts from
# [project.scripts] in pyproject.toml.
try:
    _dist = _ilm.distribution("gptme")
    _CORE_GPTME_SCRIPTS: frozenset[str] = frozenset(
        ep.name for ep in _dist.entry_points if ep.group == "console_scripts"
    )
except _ilm.PackageNotFoundError:
    _CORE_GPTME_SCRIPTS = frozenset()


def _discover_gptme_plugins() -> list[str]:
    """Find gptme-* executables in PATH that are not part of core gptme.

    Returns a sorted list of binary names, e.g. ['gptme-sessions', 'gptme-tools'].
    """
    seen: set[str] = set()
    plugins: list[str] = []

    for path_dir in os.environ.get("PATH", "").split(os.pathsep):
        if not path_dir:
            continue
        try:
            for entry in Path(path_dir).iterdir():
                name = entry.name
                if (
                    name.startswith("gptme-")
                    and name not in _CORE_GPTME_SCRIPTS
                    and name not in seen
                    and entry.is_file()
                    and os.access(entry, os.X_OK)
                ):
                    seen.add(name)
                    plugins.append(name)
        except OSError:
            continue

    return sorted(plugins)


class _DynamicHelpCommand(ReportLogsDirError):
    """click.Command subclass that renders the dynamic parts of --help lazily.

    Computing the command list, tool availability, and recommended models
    imports most of gptme, so it happens at --help render time, not at import
    time: placeholders like ``{commands_help}`` in the help strings are
    substituted on first render. Also appends gptme-* plugin subcommands.
    """

    _help_expanded = False

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Console-script/``python -m gptme`` path: this run owns the process.

        Both call the command object, and in standalone mode it ends with
        ``sys.exit``. CliRunner calls ``.main()`` instead; embedders may also
        call this object with ``standalone_mode=False``. Neither owns GC.
        """
        global _owns_process_gc
        previous_owner = _owns_process_gc
        # Click also accepts standalone_mode as its fourth positional argument.
        _owns_process_gc = (
            args[3] if len(args) > 3 else kwargs.get("standalone_mode", True)
        )
        try:
            return super().__call__(*args, **kwargs)
        finally:
            _owns_process_gc = previous_owner

    def shell_complete(
        self, ctx: click.Context, incomplete: str
    ) -> list[CompletionItem]:
        """Complete a dash token from gptme-util when the words dispatch to it."""
        if incomplete.startswith("-"):
            from .completion import complete_shortcut

            delegated = complete_shortcut(ctx, incomplete)
            if delegated is not None:
                return delegated
        return super().shell_complete(ctx, incomplete)

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        return parse_args_keeping_dash_text(self, ctx, args, self._parse_args)

    def _parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        """Reject unknown leading options; keep utility arguments opaque to Click."""
        # Build the set of option names that consume a following value token
        # (non-flag options).  These must be skipped over when scanning for
        # the first true positional so that option *values* are not mistaken
        # for subcommands (e.g. `--model gpt-4` must not yield 'gpt-4').
        value_opts: set[str] = set()
        known_opts: set[str] = set()  # all known option names (flags + value-takers)
        for param in self.get_params(ctx):
            if isinstance(param, click.Option):
                known_opts.update(param.opts + param.secondary_opts)
                if not param.is_flag and param.nargs != 0:
                    value_opts.update(param.opts)

        # Scan past leading option/value pairs to find the first positional.
        skip_next = False
        first_positional: str | None = None
        for a in args:
            if skip_next:
                skip_next = False
                continue
            if a == "--":
                # '--' is the POSIX end-of-options sentinel: the user wants
                # everything after it treated as literal prompts, not as a
                # utility shortcut. Signal main() to suppress all shortcut dispatch.
                ctx.meta["shortcut_dispatch_suppressed"] = True
                break
            if a == "-":
                # '-' is gptme's MULTIPROMPT_SEPARATOR, not an option prefix.
                # Treat as a positional; it is never a UTIL_SUBCOMMAND so the
                # scan stops here without enabling the gptme-util forward path.
                first_positional = a
                break
            if a.startswith("-"):
                if a.startswith("--"):
                    # Long option: --opt=val (inline) or --opt val (next token).
                    opt_name = a.split("=")[0]
                    if opt_name not in known_opts:
                        raise click.NoSuchOption(
                            opt_name,
                            possibilities=get_close_matches(
                                opt_name, sorted(known_opts)
                            ),
                            ctx=ctx,
                        )
                    if "=" not in a and opt_name in value_opts:
                        skip_next = True
                    continue
                # Short option, possibly grouped (e.g. -vm where -m takes a value).
                # Inspect flags from left to right, as Click does.  The remainder
                # of the token becomes an attached value as soon as a value-taking
                # option is found; otherwise every character must be a known flag.
                chars = a[1:]
                for idx, ch in enumerate(chars):
                    opt_name = f"-{ch}"
                    if opt_name not in known_opts:
                        raise click.NoSuchOption(opt_name, ctx=ctx)
                    if opt_name in value_opts:
                        # No characters after the option means its value is the
                        # next token.  Otherwise the remainder (including an '='
                        # prefix) is the attached value.
                        if idx == len(chars) - 1:
                            skip_next = True
                        break
                continue
            first_positional = a
            break

        if first_positional is not None:
            from .util import UTIL_SUBCOMMANDS

            # Commands dispatched inline by main() — they handle args themselves
            # even when a gptme-<cmd> binary of the same name is installed.
            _inline_subcommands = frozenset({"search"})
            if first_positional in UTIL_SUBCOMMANDS or (
                first_positional not in _inline_subcommands
                and _same_env_executable(f"gptme-{first_positional}")
            ):
                # Otherwise eager or recognized top-level options such as --help,
                # --name or --model are consumed before main() can forward them
                # to gptme-util or to the gptme-<cmd> plugin (e.g.
                # `gptme service init --name ada` lost its --name).
                ctx.allow_interspersed_args = False
        return super().parse_args(ctx, args)

    def _expand_dynamic_help(self) -> None:
        if self._help_expanded:
            return
        self._help_expanded = True

        import textwrap

        from ..commands import _gen_help
        from ..llm.models import get_recommended_model
        from ..tools import get_available_tools
        from ..util import console

        # Tool discovery loads plugins, which log status lines (e.g.
        # "Using plugins ...") — suppress those while rendering help.
        prev_quiet = console.quiet
        console.quiet = True
        try:
            commands_help = "\n".join(_gen_help(incl_langtags=False))
            tools = get_available_tools(include_mcp=False)
        finally:
            console.quiet = prev_quiet
        available_tools = textwrap.fill(
            ", ".join(sorted(tool.name for tool in tools if tool.is_available)),
            width=76,
            initial_indent="  ",
            subsequent_indent="  ",
        )
        model_examples = (
            f"openai/{get_recommended_model('openai')}, "
            f"anthropic/{get_recommended_model('anthropic')}"
        )

        if self.help:
            self.help = self.help.replace("{commands_help}", commands_help).replace(
                "{available_tools}", available_tools
            )
        for param in self.params:
            if isinstance(param, click.Option) and param.help:
                param.help = param.help.replace("{model_examples}", model_examples)

    def format_help(self, ctx: click.Context, formatter: click.HelpFormatter) -> None:
        self._expand_dynamic_help()
        super().format_help(ctx, formatter)
        plugins = _discover_gptme_plugins()
        if plugins:
            with formatter.section("Installed external subcommands"):
                rows = [
                    (
                        f"gptme {name.removeprefix('gptme-')}",
                        f"delegates to {name}",
                    )
                    for name in plugins
                ]
                formatter.write_dl(rows)


def _validate_model_param(
    ctx: click.Context, param: click.Parameter, value: str | None
) -> str | None:
    """Reject empty --model early so the CLI exits before heavy setup work."""
    if value is None:
        return value

    model = value.strip()
    if not model:
        raise click.BadParameter("Model name cannot be empty.", ctx=ctx, param=param)
    if "/" in model and any(part == "" for part in model.split("/")):
        raise click.BadParameter(
            "Model path components cannot be empty. Use 'provider/model' or a bare provider name.",
            ctx=ctx,
            param=param,
        )
    return value


script_path = Path(os.path.realpath(__file__))


class CommaSeparatedChoice(click.ParamType):
    """Click type that validates comma-separated values against a set of choices."""

    name = "TEXT"

    def __init__(
        self,
        choices: list[str] | Callable[[], list[str]],
        allow_prefix: str | None = None,
        allow_prefixes: list[str] | None = None,
        extra_choices_for_prefix: dict[str, list[str] | Callable[[], list[str]]]
        | None = None,
        lenient_prefixes: list[str] | None = None,
        metavar: str | None = None,
        tool_allowlist_semantics: bool = False,
    ):
        # Option-specific leniency for `--tools`: MCP names are accepted before
        # discovery, and a managed child may defer unknown bare names. An
        # explicit flag keeps this off every other option of the same type.
        self.tool_allowlist_semantics = tool_allowlist_semantics
        # Choices may be a zero-arg callable, resolved on first use, so that
        # expensive sources (tool discovery) don't run at CLI definition time.
        self._choices_src = choices
        # Support both single prefix and multiple prefixes
        if allow_prefixes:
            self.allow_prefixes = allow_prefixes
        elif allow_prefix:
            self.allow_prefixes = [allow_prefix]
        else:
            self.allow_prefixes = []
        self._extra_choices_src = extra_choices_for_prefix or {}
        # Prefixes for which unknown names are accepted at parse time. Plugin
        # tools aren't known when the CLI is built (plugins load later), so a
        # prefixed name like "+tts" must pass; it's resolved against the loaded
        # toolset later, which warns if it's genuinely missing.
        self.lenient_prefixes = set(lenient_prefixes or [])
        self._metavar = metavar

    @property
    def choices(self) -> list[str]:
        if callable(self._choices_src):
            self._choices_src = list(self._choices_src())
        return self._choices_src

    @property
    def _choice_set(self) -> set[str]:
        return set(self.choices)

    def _extra_choices(self, prefix: str) -> set[str]:
        src = self._extra_choices_src.get(prefix)
        if src is None:
            return set()
        if callable(src):
            src = list(src())
            self._extra_choices_src[prefix] = src
        return set(src)

    def convert(self, value, param, ctx):
        # Click keeps the leading "=" for short options passed as `-x=value`.
        # Normalize that form so documented examples like `-t=-browser` work.
        value = value.removeprefix("=")
        if ctx is not None and ctx.resilient_parsing:
            return value
        parts = [v.strip() for v in value.split(",") if v.strip()]
        if not parts:
            self.fail("value cannot be empty.", param, ctx)
        for part in parts:
            check = part
            matched_prefix = None
            for prefix in self.allow_prefixes:
                if check.startswith(prefix):
                    check = check[len(prefix) :]
                    matched_prefix = prefix
                    break
            # Allow file paths (e.g. path/to/tool.py) to pass through
            if check.endswith(".py") or "/" in check or "\\" in check:
                continue
            # MCP tools are discovered only after configuration is loaded, so
            # accept exact qualified names here, bare or additive
            # (`+server.tool`). Additive syntax is not a widening path: a
            # restricted subprocess child is only ever sent a replacement list.
            from ..tools._allowlist import is_mcp_allowlist_entry

            if (
                self.tool_allowlist_semantics
                and is_mcp_allowlist_entry(check)
                and not any(c in check for c in "*?[")
            ):
                continue
            # Defer validation for lenient prefixes (e.g. "+tts" plugin tools)
            if matched_prefix in self.lenient_prefixes:
                continue
            extra_choices = (
                self._extra_choices(matched_prefix)
                if matched_prefix is not None
                else set()
            )
            if check not in self._choice_set and check not in extra_choices:
                # A managed subprocess child receives its allowlist from the
                # parent, which cannot see this workspace's plugins or
                # credentials (#5379). Defer unknown bare names to the child's
                # own toolchain init, which skips tools it cannot find. Only
                # the replacement list the parent sends is affected; an
                # interactive `--tools` stays strict.
                from ..tools._allowlist import tool_allowlist_deferral

                if (
                    matched_prefix is None
                    and self.tool_allowlist_semantics
                    and tool_allowlist_deferral()
                ):
                    continue
                # Bare glob entries (`p*`, `?atch`, `[ps]ave`) are documented
                # allowlist syntax, matched with fnmatchcase like
                # TOOL_ALLOWLIST. Accept one that matches a known tool and
                # reject one that matches nothing, so a typo still fails here.
                if (
                    matched_prefix is None
                    and self.tool_allowlist_semantics
                    and any(c in check for c in "*?[")
                    and _glob_matches_tool(check, self._choice_set)
                ):
                    continue
                self.fail(
                    f"invalid choice: {part}. (choose from {', '.join(self.choices)})",
                    param,
                    ctx,
                )
        return value

    def shell_complete(self, ctx, param, incomplete):
        from click.shell_completion import CompletionItem

        head, separator, tail = incomplete.rpartition(",")
        prefix = next((p for p in self.allow_prefixes if tail.startswith(p)), "")
        partial = tail[len(prefix) :]
        choices = self._choice_set | self._extra_choices(prefix)
        return [
            CompletionItem((head + separator if separator else "") + prefix + choice)
            for choice in sorted(choices)
            if choice.startswith(partial)
        ]

    def get_metavar(
        self, param: click.Parameter, ctx: click.Context | None = None
    ) -> str | None:
        if self._metavar:
            return self._metavar
        return "[" + "|".join(self.choices) + "]"


class WorkspacePath(click.ParamType):
    """Click type for workspace paths: a directory path or '@log'."""

    name = "DIRECTORY"

    def shell_complete(self, ctx, param, incomplete):
        from click.shell_completion import CompletionItem

        return [CompletionItem(incomplete, type="dir")]

    def convert(self, value, param, ctx):
        if value == "@log":
            return value
        path = Path(value).expanduser()
        # os.path, not Path: returns False on OSError (ENAMETOOLONG) instead of raising
        if not os.path.exists(path):
            self.fail(f"directory '{value}' does not exist.", param, ctx)
        if not os.path.isdir(path) or not os.access(path, os.R_OK | os.X_OK):
            self.fail(f"'{value}' is not a readable directory.", param, ctx)
        return str(path.resolve())


class ConversationName(click.ParamType):
    """Click type for conversation names stored under the logs directory."""

    name = "TEXT"

    def shell_complete(self, ctx, param, incomplete):
        from click.shell_completion import CompletionItem

        logs = get_logs_dir(create=False)
        if not logs.is_dir():
            return []
        return [
            CompletionItem(path.name)
            for path in sorted(logs.iterdir())
            if path.name.startswith(incomplete)
            and (path / "conversation.jsonl").is_file()
        ]

    def convert(self, value, param, ctx):
        if value == "random":
            return value
        # Empty/whitespace-only names silently default to "random" instead of
        # crashing with a validation error. This guards against Click version
        # and shell edge cases where --name "" bypasses the ParamType's
        # convert method and passes an empty string straight to main().
        # Non-empty values still go through conversation_name_error() below.
        if not value or not value.strip():
            return "random"
        from ..logmanager import conversation_name_error

        if error := conversation_name_error(value):
            self.fail(error, param, ctx)
        return value


def _looks_like_tool_file_path(value: str) -> bool:
    return (
        value.endswith(".py")
        or value.startswith(("/", "./", "../", "~"))
        or (len(value) > 2 and value[1] == ":" and value[2] in "/\\")
    )


def _validate_custom_tool_paths(tool_allowlist: str | None) -> None:
    """Fail fast on missing custom tool files before config/logging init."""
    if not tool_allowlist:
        return

    for raw_item in tool_allowlist.split(","):
        item = raw_item.strip().removeprefix("+").removeprefix("-")
        if not item or not _looks_like_tool_file_path(item):
            continue

        path = Path(item).expanduser()
        if path.suffix != ".py":
            raise click.UsageError(f"Tool file must be a .py file: {item}")
        if not path.exists():
            raise click.UsageError(f"Tool file does not exist: {item}")
        if not path.is_file():
            raise click.UsageError(f"Tool path is not a file: {item}")


def _extract_missing_explicit_local_path(prompt: str) -> str | None:
    """Return an explicit local-path prompt that is missing on disk.

    Only catches unambiguous local path forms so ordinary text prompts and
    repo/host-style strings like ``github.com/org/repo`` keep working.
    """
    from ..util.content import is_message_command

    stripped = prompt.strip()
    if not stripped or any(ch.isspace() for ch in stripped):
        return None
    if is_message_command(stripped):
        return None

    candidate = stripped.removeprefix("@")
    explicit_local = candidate.startswith(("/", "~/", "./", "../")) or (
        len(candidate) >= 3
        and candidate[1] == ":"
        and candidate[2] in ("/", "\\")
        and candidate[0].isalpha()
    )
    if not explicit_local:
        return None

    try:
        if Path(candidate).expanduser().exists():
            return None
    except OSError:
        return None
    return candidate


def _find_missing_explicit_local_path(prompts: list[str]) -> str | None:
    """Return the first missing explicit local-path prompt in raw CLI argv order.

    This catches mixed positional argv like ``gptme missing.py "fix it"`` before
    prompt arguments are merged into a single message, where the path would
    otherwise be masked by surrounding text.
    """
    for prompt in prompts:
        if missing := _extract_missing_explicit_local_path(prompt):
            return missing
    return None


def _glob_matches_tool(pattern: str, choices: set[str]) -> bool:
    """Return True if a ``--tools`` glob matches a known tool name.

    Presets and ``none`` are option values, not tools, so a glob that only
    matches them selects nothing.
    """
    from fnmatch import fnmatchcase

    from ..tools._allowlist import TOOL_PRESET_NAMES

    non_tools = {"none", *TOOL_PRESET_NAMES}
    return any(fnmatchcase(name, pattern) for name in choices - non_tools)


def _known_tool_names() -> list[str]:
    """Names of all known built-in tools (available or not).

    Imports the tool subsystem, so only call this lazily (option validation,
    --help rendering) — never at module import time.
    """
    from ..tools import get_available_tools
    from ..tools._allowlist import TOOL_PRESET_NAMES

    names = {tool.name for tool in get_available_tools(include_mcp=False)}
    names.update(TOOL_PRESET_NAMES)
    return sorted(names)


def _known_hint_names() -> list[str]:
    """Hint tags defined across all known built-in tools.

    Imports the tool subsystem, so only call this lazily — never at module import time.
    """
    from ..tools import get_available_tools

    hints: set[str] = set()
    for tool in get_available_tools(include_mcp=False):
        hints.update(tool.hints)
    return sorted(hints)


docstring = f"""
gptme is a chat-CLI for LLMs, empowering them with tools to run shell commands, execute code, read and manipulate files, and more.

If PROMPTS are provided, a new conversation will be started with it.
PROMPTS can be chained with the '{MULTIPROMPT_SEPARATOR}' separator.

\b
Examples:
  gptme "hello"                              Start a conversation
  gptme "fix TODOs" @main.py                 Include a file in context
  gptme "review" https://github.com/org/repo/pull/1  Include a URL or GitHub PR
  gptme --tools none "what is 2+2"           No tools, just chat
  gptme -t read-only "summarize this repo"   Read files only; no writes or execution
  gptme -t patch,save "fix typo" @main.py    Only specific tools (comma-separated)
  gptme -t +subagent "plan a refactor"       Default tools + subagent
  gptme -t=-browser "summarize code"         Default tools minus browser
  gptme --context files "do task"             Skip context_cmd, keep project files

\b
Available tools:
{{available_tools}}

\b
The interface provides /commands during a conversation:
{{commands_help}}

\b
Subcommand shortcuts:
  gptme search QUERY      Search conversation logs (alias for gptme-util chats search)
  gptme chats [args]      Any gptme-util subcommand works directly (chats, tools, skills, ...)
  gptme <cmd> [args]      gptme-util subcommand or gptme-<cmd> binary, in that order
  (installed gptme-* binaries in PATH are listed at the bottom of this help)

\b
Utilities:
  gptme tools list        List all tools and their availability
  gptme tools info TOOL   Show detailed tool instructions/examples
  gptme skills list       List discoverable skills in the current workspace
  gptme skills show NAME  Show a skill or lesson by name
  gptme chats list        List past conversations
  gptme chats search Q    Search conversations for query (full options)
  gptme chats send ID MSG Queue a prompt for a running chat from another terminal
  gptme chats rename      Rename a conversation
  gptme models list       List available models
  gptme snapshot list     List workspace snapshots outside a session
  gptme context index DIR Index project files for RAG
  gptme llm generate      Direct LLM generation without chat

Run 'gptme-util --help' for all utility commands."""


def _resolve_resume_profile(persisted_name: str | None) -> Profile | None:
    """Resolve the agent profile recorded with a conversation, if any.

    Used when resuming without ``--agent-profile``: the profile is part of the
    conversation's identity, so it is re-applied. A profile that is no longer
    available (removed or renamed) logs a warning and resumes without one
    rather than failing the resume.
    """
    if not persisted_name:
        return None
    from ..profiles import get_profile

    profile = get_profile(persisted_name)
    if profile is None:
        logger.warning(
            f"Persisted agent profile {persisted_name!r} is no longer available; "
            "resuming without a profile"
        )
    return profile


def _env_bin_dir() -> Path:
    """Directory holding this interpreter's console scripts."""
    return Path(sys.executable).parent


def _same_env_executable(name: str) -> str | None:
    """Resolve a gptme console script from this interpreter's environment first.

    A PATH lookup can find a different install (e.g. ``~/.local/bin`` ahead of a
    venv), so ``gptme chats ...`` would run another version's ``gptme-util``.
    """
    for suffix in ("", ".exe"):  # pip adds .exe on Windows
        sibling = str(_env_bin_dir() / name) + suffix
        # Not Path.is_file(): the name can hold a whole prompt, and that raises
        # "File name too long".
        if os.path.isfile(sibling) and os.access(sibling, os.X_OK):
            return sibling
    return shutil.which(name)


# Scoped to a standalone call of the command object (console script, ``python
# -m gptme``). CliRunner and embedders keep their own GC state.
_owns_process_gc = False
_startup_heap_frozen = False


def _freeze_startup_heap(*, interactive: bool = False) -> None:
    """Move the startup heap into the permanent generation before chatting.

    Startup imports and initialization leave ~60k long-lived objects that every
    later full collection rescans. Freezing them after a successful startup cut
    ~100 ms from ``gptme -n`` wall time in an isolated A/B.
    Collect first so cyclic garbage from startup (e.g. plugin initializers) is
    freed instead of becoming uncollectable. No-op unless this process is the
    non-interactive CLI entrypoint and GC is enabled. Interactive sessions keep
    normal collection: their long-lived retention trade-off is not measured.
    Never unfreezes: objects the interpreter or a caller already froze stay frozen.
    """
    global _startup_heap_frozen
    if interactive or not _owns_process_gc or _startup_heap_frozen:
        return
    if not gc.isenabled():
        return
    _startup_heap_frozen = True
    gc.collect()
    gc.freeze()


@click.command(
    help=docstring,
    context_settings={
        "auto_envvar_prefix": "GPTME",
        # Preserve option-like arguments after a positional command for gptme-*
        # dispatch. Core gptme options still parse normally before that command.
        "ignore_unknown_options": True,
    },
    cls=_DynamicHelpCommand,
)
@click.pass_context
@click.argument(
    "prompts",
    default=None,
    required=False,
    nargs=-1,
    shell_complete=complete_prompt,
)
@click.option(
    "--name",
    default="random",
    type=ConversationName(),
    help="Conversation ID (used to resume). Defaults to a random name.",
)
@click.option(
    "-m",
    "--model",
    default=None,
    callback=_validate_model_param,
    shell_complete=complete_model,
    help="Model to use, e.g. {model_examples}. If only provider given then a default is used.",
)
@click.option(
    "-w",
    "--workspace",
    "workspace",
    default=None,
    type=WorkspacePath(),
    help="Path to workspace directory, or '@log' to use the log directory.",
)
@click.option(
    "--agent-path",
    "agent_path",
    default=None,
    type=click.Path(exists=True, file_okay=False, resolve_path=True),
    help="Path to agent workspace directory.",
)
@click.option(
    "-r",
    "--resume",
    is_flag=True,
    help="Load the most recent conversation in this workspace. Use --name ID to select one.",
)
@click.option("--new", is_flag=True, help="Fail if the --name conversation exists.")
@click.option(
    "-y",
    "--no-confirm",
    is_flag=True,
    help="Skip all confirmation prompts.",
)
@click.option(
    "-n",
    "--non-interactive",
    "non_interactive",
    is_flag=True,
    help="Non-interactive mode. Implies --no-confirm.",
)
@click.option(
    "--stop-on-answer",
    is_flag=True,
    allow_from_autoenv=False,
    help="With -n, accept a final text answer without asking for a separate complete call.",
)
@click.option(
    "--output-format",
    "output_format",
    type=click.Choice(["text", "json"]),
    default="text",
    help="Output format for non-interactive mode. 'json' emits one JSON object per line on stdout.",
)
@click.option(
    "--system",
    "prompt_system",
    default=None,
    shell_complete=lambda ctx, param, incomplete: [
        name
        for name in ("full", "full-noexamples", "short")
        if name.startswith(incomplete)
    ],
    help="System prompt [full|full-noexamples|short|<custom>]. Defaults to 'full', or the value of `system` in gptme.toml [prompt] if set. 'full-noexamples' omits tool examples (~40% token reduction).",
)
@click.option(
    "-t",
    "--tools",
    "tool_allowlist",
    default=None,
    multiple=True,
    shell_complete=complete_tools,
    type=CommaSeparatedChoice(
        # Accept all *known* tools, not just currently-available ones, so a tool
        # that exists but is temporarily unavailable (e.g. 'tts' when its server
        # isn't running) is reported as unavailable at load time rather than as a
        # misleading "invalid choice" here. Resolved lazily: tool discovery
        # imports most of gptme and must not run at module import time.
        lambda: _known_tool_names() + ["none"],
        allow_prefixes=["+", "-", "hint:"],
        extra_choices_for_prefix={
            "-": _known_tool_names,
            "hint:": _known_hint_names,
        },
        # '+' is lenient: plugin tools (added via '+tool') aren't known at
        # parse time. '-tool' exclusions and built-in hint tags stay strict so
        # typos like '-shel' or 'hint:red-only' fail before tool loading.
        lenient_prefixes=["+"],
        metavar="TOOL",
        tool_allowlist_semantics=True,
    ),
    help="Tools to allow. Comma-separated or repeated. Use '+tool' to add to defaults (e.g., '-t +subagent'). Use '-tool' to exclude from defaults (e.g., '-t=-browser'). Use 'none' to disable all tools. Supports .py file paths for custom tools (e.g., '-t path/to/tool.py'). See 'Available tools' above for the list.",
)
@click.option(
    "--agent-profile",
    "agent_profile",
    default=None,
    help="Agent profile to use. Profiles provide system prompts, tool access hints, and behavior rules. Use 'gptme-util profile list' to see available profiles.",
)
@click.option(
    "--tool-format",
    "tool_format",
    default=None,
    type=click.Choice(["markdown", "xml", "tool"]),
    help="Tool format to use.",
)
@click.option(
    "--prune-tool-output/--no-prune-tool-output",
    "prune_tool_output",
    default=None,
    help="Use a summary model to keep only the relevant lines from large shell/read tool outputs.",
)
@click.option(
    "--stream/--no-stream",
    "stream",
    default=True,
    help="Stream responses",
)
@click.option(
    "--show-hidden",
    is_flag=True,
    help="Show hidden system messages.",
)
@click.option(
    "--show-prompt-stats",
    is_flag=True,
    help="Show startup system-prompt token stats for the current configuration and exit.",
)
@click.option(
    "-v",
    "--verbose",
    is_flag=True,
    help="Show verbose output.",
)
@click.option(
    "--version",
    is_flag=True,
    help="Show version. With -v/--verbose, show full configuration info.",
)
@click.option(
    "--version-json",
    "version_json",
    is_flag=True,
    help="Show version info as JSON (machine-readable, for scripting).",
)
@click.option(
    "--profile",
    is_flag=True,
    help="Enable profiling and save results to gptme-profile-{timestamp}.prof",
)
@click.option(
    "--context-budget",
    type=float,
    default=None,
    help="Compaction threshold as a window fraction (0<x<=1) or absolute tokens (>1).",
)
@click.option(
    "--context",
    "context_include",
    multiple=True,
    type=CommaSeparatedChoice(["all", "files", "cmd"], metavar="[all|files|cmd]"),
    callback=lambda ctx, param, value: value or None,
    help="Context to include (default: all). Comma-separated or repeated. Tools and agent config (--agent-path) are always included.",
)
@click.option(
    "--context-include",
    "context_include",
    multiple=True,
    type=CommaSeparatedChoice(["all", "files", "cmd"], metavar="[all|files|cmd]"),
    hidden=True,
)
@click.option(
    "--no-workspace",
    "no_workspace",
    is_flag=True,
    help="Skip all workspace context (prompt files, context_cmd, and the dirty-tree diff). Tools and agent config are still included.",
)
@click.option(
    "--output-schema",
    "output_schema",
    default=None,
    hidden=True,
    help="Schema for structured output in format 'module:ClassName'. The class should be a Pydantic BaseModel.",
)
@click.option(
    "--allow-hosts",
    "allow_hosts",
    default=None,
    envvar="GPTME_ALLOW_HOSTS",
    help="Comma-separated hostnames the agent may access via web tools (e.g. 'github.com,*.googleapis.com'). Default: unrestricted. An empty value blocks every host. Wildcard subdomains supported.",
)
@persist_option
def main(
    ctx: click.Context,
    prompts: list[str],
    prompt_system: str | None,
    name: str,
    model: str | None,
    tool_allowlist: tuple[str, ...],
    agent_profile: str | None,
    tool_format: ToolFormat | None,
    prune_tool_output: bool | None,
    stream: bool,
    verbose: bool,
    no_confirm: bool,
    non_interactive: bool,
    stop_on_answer: bool,
    output_format: str,
    show_hidden: bool,
    show_prompt_stats: bool,
    version: bool,
    version_json: bool,
    resume: bool,
    new: bool,
    workspace: str | None,
    agent_path: str | None,
    profile: bool,
    context_budget: float | None,
    context_include: tuple[str, ...],
    no_workspace: bool,
    output_schema: str | None,
    allow_hosts: str | None,
):
    """Main entrypoint for the CLI."""
    show_version = version or version_json
    dispatch_suppressed = click.get_current_context().meta.get(
        "shortcut_dispatch_suppressed", False
    )
    # Only an explicit --stream/--no-stream overrides a resumed conversation's
    # saved setting; the click default is indistinguishable from "not given".
    explicit_stream = (
        stream
        if ctx.get_parameter_source("stream") is not click.core.ParameterSource.DEFAULT
        else None
    )

    # Dispatch: `gptme search QUERY` → chats search (discoverability alias)
    if (
        prompts
        and prompts[0] == "search"
        and not show_version
        and not dispatch_suppressed
    ):
        from ..tools.chats import search_chats  # fmt: skip

        query = " ".join(prompts[1:]).strip()
        if not query:
            raise click.UsageError(
                "Usage: gptme search <query>\n\nFor all options, use: gptme-util chats search --help"
            )
        search_chats(
            query, max_results=20, context_lines=1, max_matches=1
        )  # show more results than the default 5
        return

    # gptme-util subcommand mirroring: `gptme chats [...]` → `gptme-util chats [...]`
    # Any top-level gptme-util subcommand can be invoked without typing 'gptme-util'.
    # Suppressed when '--' was used (parse_args sets shortcut_dispatch_suppressed).
    if prompts and not show_version:
        from .util import UTIL_SUBCOMMANDS  # cheap: just a sorted list constant

        if prompts[0] in UTIL_SUBCOMMANDS and not dispatch_suppressed:
            if util_exec := _same_env_executable("gptme-util"):
                env = {**os.environ, "GPTME_PARENT_PROG": "gptme"}
                sys.exit(subprocess.call([util_exec, *prompts], env=env))
            else:
                print(
                    f"Error: '{prompts[0]}' is a gptme-util subcommand but gptme-util is not installed.\n"
                    "Install it with: pip install gptme[util]",
                    file=sys.stderr,
                )
                sys.exit(1)

    # Plugin dispatch: `gptme CMD [args...]` → `gptme-CMD [args...]` if installed
    # Enables extensibility: `gptme sessions` works if gptme-sessions is installed
    # next to gptme or is in PATH.
    # Suppressed after '--' for the same literal-prompt semantics as util dispatch.
    if prompts and not show_version and not dispatch_suppressed:
        plugin = f"gptme-{prompts[0]}"
        if plugin_path := _same_env_executable(plugin):
            sys.exit(subprocess.call([plugin_path, *prompts[1:]]))

    # Defense-in-depth: handle empty/whitespace names in case Click bypasses convert()
    # (observed to occur in some Click versions when --name "" is passed)
    if not name or not name.strip():
        name = "random"

    # --resume is a flag, not an option taking an ID. A positional session
    # name would otherwise be sent as a new prompt to the *latest* conversation.
    # Keep ordinary continuation prompts and explicit "--" literals working.
    if (
        resume
        and name == "random"
        and prompts
        and not dispatch_suppressed
        and not show_version
    ):
        import re

        from ..logmanager import conversation_name_error

        candidate = prompts[0]
        if not conversation_name_error(candidate) and (
            re.fullmatch(r"\d{4}-\d{2}-\d{2}-[\w-]+", candidate)
            or (get_logs_dir() / candidate / "conversation.jsonl").is_file()
        ):
            raise click.UsageError(
                "--resume does not take a conversation ID as a positional argument. "
                f"Use --resume --name {shlex.quote(candidate)} to select that conversation. "
                "To send the ID as a literal prompt to the latest conversation, "
                f"use --resume -- {shlex.quote(candidate)}."
            )

    if no_workspace and context_include:
        raise click.UsageError(
            "--no-workspace and --context are mutually exclusive: "
            "--no-workspace strips all workspace context, so --context values would be silently ignored."
        )

    # Click's auto_envvar_prefix also maps GPTME_CONTEXT_BUDGET onto this option.
    # Keep that value in the environment layer rather than persisting it as a
    # one-chat CLI override.
    if ctx.get_parameter_source("context_budget") != ParameterSource.COMMANDLINE:
        context_budget = None

    # Same for GPTME_MODEL and GPTME_TOOL_FORMAT: as CLI overrides they would
    # replace what is saved with a resumed conversation. The config layer reads
    # them below the saved values.
    if ctx.get_parameter_source("model") != ParameterSource.COMMANDLINE:
        model = None
    if ctx.get_parameter_source("tool_format") != ParameterSource.COMMANDLINE:
        tool_format = None

    # Same rule for --agent-profile: only a profile passed on the command line
    # becomes the conversation's persisted identity. An ambient
    # GPTME_AGENT_PROFILE still applies to this run, but must not be written
    # into the chat config as a one-conversation override.
    persisted_agent_profile = (
        agent_profile
        if ctx.get_parameter_source("agent_profile") == ParameterSource.COMMANDLINE
        else None
    )

    # Apply agent profile if specified. profile_tool_spec: how the tools came
    # from it, "" unchanged or the +x/-x --tools applied (see ChatConfig).
    selected_profile, profile_tool_spec = None, None
    if agent_profile:
        from ..profiles import get_profile

        selected_profile = get_profile(agent_profile)
        if not selected_profile:
            raise click.BadParameter(
                f"unknown profile '{agent_profile}'. "
                "Use 'gptme-util profile list' to see available profiles.",
                ctx=ctx,
                param_hint="'--agent-profile'",
            )

        logger.info(f"Using agent profile: {selected_profile.name}")

        # Apply profile tools if no explicit tools specified
        if (
            ctx.get_parameter_source("tool_allowlist") == ParameterSource.DEFAULT
            and selected_profile.tools is not None
        ):
            # An empty list allows no tools, it does not mean "use the defaults"
            tool_allowlist = tuple(selected_profile.tools) or ("none",)
            profile_tool_spec = ""

    # Convert tool_allowlist from tuple to string or None
    # Use get_parameter_source to distinguish between default (None) and explicit empty list

    tool_allowlist_str: str | None
    tools_from_profile = False
    if (
        ctx.get_parameter_source("tool_allowlist") == ParameterSource.DEFAULT
        and not selected_profile
    ):
        # Not provided by user, use None to indicate "use defaults"
        tool_allowlist_str = None
    elif tool_allowlist:
        # Shared with TOOL_ALLOWLIST so both accept the same +tool/-tool/none syntax
        from ..config.cli_setup import parse_tool_specs

        try:
            tool_allowlist_str = parse_tool_specs(tool_allowlist)
        except ValueError as e:
            raise click.UsageError(str(e)) from e
        # With a profile, +tool and -tool change the profile's list
        if (
            ctx.get_parameter_source("tool_allowlist") != ParameterSource.DEFAULT
            and selected_profile
            and selected_profile.tools is not None
            and (tool_allowlist_str is None or tool_allowlist_str[:1] in ("+", "-"))
        ):
            tools_from_profile = True
            from ..tools._allowlist import apply_spec_to_profile_tools

            profile_tool_spec = tool_allowlist_str or ""

            try:
                tool_allowlist_str = apply_spec_to_profile_tools(
                    tool_allowlist_str, selected_profile.tools
                )
            except ValueError as e:
                raise click.UsageError(f"Profile '{agent_profile}': {e}") from e
    else:
        # User explicitly provided empty list (e.g., no -t flags with multiple=True)
        tool_allowlist_str = None

    _validate_custom_tool_paths(tool_allowlist_str)

    # Tools from GPTME_TOOL_ALLOWLIST or a GPTME_AGENT_PROFILE profile limit this
    # run. Only --tools and --agent-profile change a resumed conversation's own.
    tools_param = (
        "agent_profile"
        if ctx.get_parameter_source("tool_allowlist") == ParameterSource.DEFAULT
        else "tool_allowlist"
    )
    tools_for_this_run = (
        ctx.get_parameter_source(tools_param) == ParameterSource.ENVIRONMENT
        # --tools +x on top of a GPTME_AGENT_PROFILE profile
        or (tools_from_profile and persisted_agent_profile is None)
    )

    if not show_version:
        try:
            Path.cwd()
        except FileNotFoundError as e:
            raise click.UsageError(
                "Current working directory no longer exists. "
                "Change to an existing directory and retry."
            ) from e

    if output_format == "json" and not show_version:
        click.get_current_context().with_resource(reserve_json_stdout(_owns_process_gc))

    if profile and not show_version:
        import cProfile
        import pstats

        print("Profiling enabled...")
        pr = cProfile.Profile()
        pr.enable()

        profile_dir = Path("profiles")
        profile_dir.mkdir(exist_ok=True)
        profile_path = (
            profile_dir
            / f"gptme-{datetime.now(tz=timezone.utc).strftime('%Y%m%d-%H%M%S')}.prof"
        )

        def save_profile():
            pr.disable()
            pr.dump_stats(profile_path)
            print(f"\nProfile saved to {profile_path}")
            print(f"View with: snakeviz {profile_path}")

            # Print top 20 functions
            stats = pstats.Stats(pr)
            stats.sort_stats("cumulative")
            print("\nTop 20 functions by cumulative time:")
            stats.print_stats(20)

        atexit.register(save_profile)

    interactive = not non_interactive
    auto_switched_noninteractive = False
    if show_version:
        if version_json:
            from ..info import format_version_info

            print(format_version_info(verbose=verbose, output_json=True))
        elif verbose:
            from ..info import format_version_info

            print(format_version_info(verbose=True, output_json=False))
            print()
            print("Utilities: gptme-util (run 'gptme-util --help' for more)")
        else:
            from ..__version__ import __version__

            print(__version__)
        exit(0)

    if "PYTEST_CURRENT_TEST" in os.environ:
        interactive = False

    # Everything below is an actual chat session: import the heavy parts of
    # gptme now, after the cheap early-exit paths (--help/--version/dispatch).
    from ..chat import chat
    from ..commands.resume_prompt import (
        ResumePromptArgs,
        context_selection,
        profile_resume_message,
        stamp_prompt_args,
        undo_unfinished_model_switch,
    )
    from ..config import (
        ensure_workspace_dir,
        get_config,
        require_workspace_exists,
        setup_config_from_cli,
    )
    from ..init import init_logging
    from ..llm import get_provider_from_model, is_custom_provider
    from ..llm.models import get_model
    from ..logmanager.manager import UnreadableConversationError
    from ..message import Message
    from ..profiles import get_profile
    from ..prompts import (
        PromptSectionStat,
        format_prompt_stats,
        get_prompt,
        get_prompt_stats,
    )
    from ..prompts.workspace import mark_no_workspace
    from ..telemetry import init_telemetry, shutdown_telemetry
    from ..tools import init_tools
    from ..tools.mcp_adapter import close_mcp_clients
    from ..util.context import md_codeblock
    from ..util.interrupt import (
        TERMINATION_CLEANUP_S,
        ending_on_termination,
        handle_keyboard_interrupt,
        set_interruptible,
    )
    from ..util.tokens import len_tokens

    ctx.call_on_close(close_mcp_clients)

    # init logging
    # Route log output through stdout (via shared Rich Console) when interactive
    # so that logging and streaming assistant output are serialized through the
    # same Console, preventing stderr/stdout interleave mid-stream.
    # In non-interactive/pipe modes, keep traditional stderr routing.
    init_logging(verbose, stderr=not interactive)

    if not interactive:
        no_confirm = True

    if no_confirm:
        logger.info("Skipping all confirmation prompts.")

    # if stdin is not a tty, we might be getting piped input, which we should include in the prompt
    was_piped = False
    piped_input = None
    if not sys.stdin.isatty():
        # Somebody who typed `make test | gptme 'fix it'` gets asked before commands
        # run, however long the other command takes and whatever it writes.
        for_a_script = output_format == "json" or stop_on_answer
        typed = interactive and not for_a_script and piped_at_a_terminal()
        # fetch prompt from stdin
        piped_input = read_stdin(wait=typed)
        if typed and not piped_input:
            say_nothing_was_piped()
        if piped_input or typed:
            was_piped = True

            # Attempt to switch to interactive mode
            # https://github.com/prompt-toolkit/python-prompt-toolkit/issues/502#issuecomment-466591259
            # Without a terminal there is nobody to ask, and reading from a pipe that is
            # our own output would wait forever. End of input declines commands instead.
            sys.stdin = (
                sys.stdout
                if sys.stdout.isatty()
                else open(os.devnull, encoding="utf-8")
            )
        else:
            # If stdin is not a tty and we have prompts provided as arguments,
            # automatically switch to non-interactive mode to avoid termios errors
            if prompts:
                logger.info(
                    "stdin is not a TTY and prompts provided, so tools run without asking first"
                )
                interactive = False
                no_confirm = True
                auto_switched_noninteractive = True
                # The handler set up before the auto-switch still points at stdout.
                init_logging(verbose, stderr=True)

    if stop_on_answer and interactive:
        raise click.UsageError("--stop-on-answer requires --non-interactive (-n)")

    # add prompts to prompt-toolkit history (only useful, and only safe: it
    # creates a PromptSession that warns on non-TTY input, when interactive)
    for prompt in prompts if interactive else []:
        if prompt and len(prompt) > 1000:
            # skip adding long prompts to history (slows down startup, unlikely to be useful)
            continue
        from ..util.prompt import add_history

        add_history(prompt)

    if missing_path := _find_missing_explicit_local_path(prompts):
        raise click.UsageError(
            "Prompt looks like an explicit local path, but it does not exist: "
            f"{missing_path}"
        )

    # Validate and resolve --output-schema early (format: "module:ClassName"),
    # before creating a logdir or running setup. An explicit but malformed or
    # unloadable schema is a usage error, not something to silently ignore — the
    # user explicitly asked for structured output.
    output_schema_type: type | None = None
    if output_schema:
        if ":" not in output_schema:
            raise click.UsageError(
                f"Invalid --output-schema format: '{output_schema}'. "
                "Expected 'module:ClassName' (e.g. 'mymodule:MyModel')."
            )
        module_name, class_name = output_schema.rsplit(":", 1)
        try:
            module = importlib.import_module(module_name)
            output_schema_type = getattr(module, class_name)
        except (ImportError, AttributeError, ValueError) as e:
            raise click.UsageError(
                f"Could not load --output-schema '{output_schema}': {e}. "
                "Verify the module is installed and the class name is correct."
            ) from e

    # Split only when `-` is its own CLI argument. Splitting joined text on
    # "\n\n-" also matches Markdown list items and silently truncates turns.
    raw_prompt_args = tuple(prompts)
    early_prompt_workspace = (
        Path(workspace) if workspace and workspace != "@log" else None
    )
    prompts = _group_prompt_args(prompts, early_prompt_workspace)
    # File paths in multiprompts are expanded at runtime by include_paths() in
    # _run_chat_loop (gptme/chat.py:194), not at parse time. Each prompt from the
    # queue goes through include_paths when popped, ensuring fresh content.
    prompt_msgs = [Message("user", p) for p in prompts]

    def inject_stdin(prompt_msgs, piped_input: str | None) -> list[Message]:
        # if piped input, append it to first prompt, or create a new prompt if none exists
        if not piped_input:
            return prompt_msgs
        stdin_msg = Message("user", md_codeblock("stdin", piped_input))
        if not prompt_msgs:
            prompt_msgs.append(stdin_msg)
        else:
            prompt_msgs[0] = prompt_msgs[0].replace(
                content=f"{prompt_msgs[0].content}\n\n{stdin_msg.content}"
            )
        return prompt_msgs

    if show_prompt_stats:
        stats_root = Path(tempfile.mkdtemp(prefix="gptme-prompt-stats-"))
        try:
            stats_logdir = stats_root / "log"
            if workspace == "@log":
                stats_workspace_path = stats_logdir / "workspace"
                stats_workspace_path.mkdir(parents=True, exist_ok=True)
            else:
                stats_workspace_path = Path(workspace) if workspace else Path.cwd()

            try:
                config = setup_config_from_cli(
                    workspace=stats_workspace_path,
                    logdir=stats_logdir,
                    model=model,
                    tool_allowlist=tool_allowlist_str,
                    profile_tool_spec=profile_tool_spec,
                    tool_format=tool_format,
                    prune_tool_output=prune_tool_output,
                    no_confirm=no_confirm or None,
                    stream=explicit_stream,
                    interactive=interactive,
                    agent_path=Path(agent_path) if agent_path else None,
                    context_budget=context_budget,
                    discover_plugins=True,
                    stop_on_answer=stop_on_answer,
                )
            except ValueError as e:
                raise click.UsageError(str(e)) from e
            assert config.chat and config.chat.tool_format
            # Resolve prompt type using project config if --system was not set
            effective_prompt_system = prompt_system
            if effective_prompt_system is None:
                effective_prompt_system = (
                    config.project.system if config.project else None
                ) or "full"

            logger.debug(f"Using tools: {config.chat.tools}")
            try:
                tools = init_tools(config.chat.tools)
            except ValueError as e:
                raise click.UsageError(str(e)) from e

            stats_context_mode, stats_context_include = context_selection(
                context_include, no_workspace
            )
            stats = get_prompt_stats(
                tools=tools,
                prompt=effective_prompt_system,
                interactive=config.chat.interactive,
                tool_format=config.chat.tool_format,
                model=config.chat.model,
                workspace=stats_workspace_path,
                agent_path=config.chat.agent,
                context_mode=stats_context_mode,
                context_include=stats_context_include,
                initial_prompt=prompt_msgs[0].content if prompt_msgs else None,
            )
            extra_sections: list[PromptSectionStat] = []
            if selected_profile and selected_profile.system_prompt:
                profile_msg = Message(
                    "system",
                    f"# Agent Profile: {selected_profile.name}\n\n{selected_profile.system_prompt}",
                )
                extra_sections.append(
                    PromptSectionStat(
                        name="agent_profile",
                        messages=1,
                        chars=len(profile_msg.content),
                        tokens=len_tokens(profile_msg, config.chat.model or "gpt-4"),
                    )
                )
            header = (
                "System prompt stats"
                f" (prompt={effective_prompt_system}, tool_format={config.chat.tool_format}, "
                f"tools={len(tools)}, interactive={config.chat.interactive})"
            )
            click.echo(
                format_prompt_stats(stats, header=header, extra_sections=extra_sections)
            )
            return
        finally:
            shutil.rmtree(stats_root, ignore_errors=True)

    logdir_preexisting = True

    if resume and new:
        raise click.UsageError("--new cannot be combined with --resume.")

    if resume:
        if workspace == "@log":
            resume_workspace_filter: Path | None = None
        elif workspace is None:
            resume_workspace_filter = Path.cwd()
        else:
            resume_workspace_filter = Path(workspace)
        try:
            logdir = get_logdir_resume(name, workspace=resume_workspace_filter)
        except ValueError as e:
            raise click.UsageError(str(e)) from e
        prompt_msgs = inject_stdin(prompt_msgs, piped_input)
    # don't run pick in tests/non-interactive mode, or if the user specifies a name
    elif (
        interactive
        and name == "random"
        and not prompt_msgs
        and not was_piped
        and sys.stdin.isatty()
    ):
        logdir = pick_log()
        # the menu lists only conversations that have a file, even an empty one
        logdir_preexisting = (logdir / "conversation.jsonl").exists()
    else:
        logdir_preexisting = ensure_new_conversation(get_logs_dir() / name, new=new)
        logdir = get_logdir(name)
        prompt_msgs = inject_stdin(prompt_msgs, piped_input)

    if name == "random":
        # Whatever ends a new conversation before anything is saved, such as
        # Ctrl-C during startup or setup, leaves no directory behind.
        ctx.call_on_close(
            lambda: _cleanup_aborted_new_logdir(logdir, preexisting=logdir_preexisting)
        )

    show_resume_hint_on_exit = False
    opened: LogManager | None = None

    def on_open(manager: LogManager) -> None:
        nonlocal opened
        opened = manager

    def current_logdir() -> Path:
        """The conversation in use now: /fork moves on to another one."""
        return opened.logdir if opened is not None else logdir

    # Register atexit handler to show conversation ID on exit
    def goodbye_handler():
        if show_resume_hint_on_exit and _should_print_resume_hint(
            current_logdir(), output_format
        ):
            hint = _format_resume_hint(current_logdir().name)
            print(f"\nGoodbye! (resume with: {hint})")

    atexit.register(goodbye_handler)

    for prompt_msg in prompt_msgs:
        missing_path = _extract_missing_explicit_local_path(prompt_msg.content)
        if missing_path:
            _cleanup_aborted_new_logdir(logdir, preexisting=logdir_preexisting)
            raise click.UsageError(
                "Prompt looks like an explicit local path, but it does not exist: "
                f"{missing_path}"
            )

    if workspace == "@log":
        workspace_path = logdir / "workspace"
        assert workspace_path  # mypy not smart enough to see its not None
        ensure_workspace_dir(workspace_path)
    else:
        workspace_path = Path(workspace) if workspace else Path.cwd()

    # Imported lazily: a module-level import of gptme.tools initializes the
    # whole tools package even for --help/--version/external dispatch, which
    # is startup-benchmarked.
    from ..tools._url_safety import parse_allow_hosts

    # "" is a deliberate empty allowlist (block all), None is unrestricted. click
    # reports an empty GPTME_ALLOW_HOSTS as unset, so recover that case here.
    if allow_hosts is None and os.environ.get("GPTME_ALLOW_HOSTS") == "":
        allow_hosts = ""
    try:
        allow_hosts_list = parse_allow_hosts(allow_hosts)
    except ValueError as e:  # e.g. a bare '*': a usage error, not a traceback
        raise click.UsageError(str(e)) from e

    # Setup complete configuration from CLI arguments and workspace
    ctx.call_on_close(undo_unfinished_model_switch)
    try:
        config = setup_config_from_cli(
            workspace=workspace_path,
            logdir=logdir,
            model=model,
            tool_allowlist=tool_allowlist_str,
            profile_tool_spec=profile_tool_spec,
            tool_format=tool_format,
            prune_tool_output=prune_tool_output,
            no_confirm=no_confirm or None,
            stream=explicit_stream,
            interactive=interactive,
            agent_path=Path(agent_path) if agent_path else None,
            allow_hosts=allow_hosts_list,
            context_budget=context_budget,
            agent_profile=persisted_agent_profile,
            discover_plugins=True,
            workspace_explicit=ctx.get_parameter_source("workspace")
            == ParameterSource.COMMANDLINE,
            tools_for_this_run=tools_for_this_run,
            stop_on_answer=stop_on_answer,
        )
    except ValueError as e:
        raise click.UsageError(str(e)) from e
    assert config.chat and config.chat.tool_format
    # Checked before the log is opened: a start that can't work adds nothing to it.
    try:
        require_workspace_exists(config.chat.workspace)
    except OSError as e:
        raise click.ClickException(
            f"{e}\nOr pass -w DIR to continue the conversation in another directory."
        ) from e
    # The workspace attachments resolve against is only known now: a resumed
    # conversation brings its saved one. Group again so a name with spaces is
    # looked up there, not in the current folder.
    if config.chat.workspace != (early_prompt_workspace or Path.cwd()):
        regrouped = _group_prompt_args(raw_prompt_args, config.chat.workspace)
        if regrouped != prompts:
            prompts = regrouped
            prompt_msgs = inject_stdin(
                [Message("user", p) for p in prompts], piped_input
            )
    # Only an explicit --system may override the conversation's own saved system
    # prompt on a resume; the defaults resolved below must not.
    explicit_system = prompt_system
    # Resolve effective system prompt type: CLI flag > gptme.toml [prompt] system > "full"
    if prompt_system is None:
        prompt_system = (config.project.system if config.project else None) or "full"

    # early init tools to generate system prompt
    # We pass the tool_allowlist CLI argument. If it's not provided, init_tools
    # will load it from the environment variable TOOL_ALLOWLIST or the chat config.
    logger.debug(f"Using tools: {config.chat.tools}")
    # Check if we're opening an existing conversation (via --resume, --name, or pick)
    # If so, skip generating initial messages (including expensive context_cmd)
    # as they're already in the loaded log
    log_file = logdir / "conversation.jsonl"
    is_existing_conversation = log_file.exists() and log_file.stat().st_size > 0
    # Resolve the persisted profile before loading tools: its read_only
    # behavior restricts the toolset, not just the prompt.
    if selected_profile is None and is_existing_conversation:
        selected_profile = _resolve_resume_profile(config.chat.agent_profile)
        if selected_profile:
            logger.info(f"Using persisted agent profile: {selected_profile.name}")
    try:
        tools = init_tools(
            config.chat.tools,
            read_only=bool(selected_profile and selected_profile.behavior.read_only),
        )
    except ValueError as e:
        raise click.UsageError(str(e)) from e
    if is_existing_conversation and name != "random" and not resume:
        warn_named_resume(logdir, config.chat.workspace, prompt_given=bool(prompt_msgs))

    # init telemetry with agent name and interactive mode
    agent_config = config.chat.agent_config
    agent_name = agent_config.name if agent_config else None
    init_telemetry(
        service_name="gptme-cli",
        agent_name=agent_name,
        interactive=interactive,
    )

    # Validate --output-format json and --non-interactive requirements early,
    # before the expensive get_prompt() call (which can take 10+ seconds).
    # This avoids CI timeouts when the CLI will just exit with usage error.
    if output_format == "json" and not (
        non_interactive or auto_switched_noninteractive
    ):
        _cleanup_aborted_new_logdir(logdir, preexisting=logdir_preexisting)
        logger.error("--output-format json is only allowed with --non-interactive.")
        sys.exit(1)

    if not interactive and not prompt_msgs and not is_existing_conversation:
        _cleanup_aborted_new_logdir(logdir, preexisting=logdir_preexisting)
        logger.error(
            "Non-interactive mode requires a prompt. Provide a prompt as an argument, "
            "use --resume to continue an existing conversation, or pipe input via stdin.\n\n"
            "Examples:\n"
            "  gptme --non-interactive 'hello world'\n"
            "  gptme --non-interactive --resume\n"
            "  echo 'hello' | gptme --non-interactive"
        )
        sys.exit(1)

    # Validate model early to fail fast before the expensive get_prompt() call.
    # Slash-prefixed names are always checked via provider lookup — that was the
    # original behavior, including when resuming (`gptme --resume --model
    # badprovider/x` must still be a UsageError, not a later generic crash).
    # Bare provider names (e.g. "anthropic") and resolvable aliases (e.g.
    # "gpt-4o") still pass through to init_model(); unresolvable bare names used
    # to skip this block and pay get_prompt() (workspace context_cmd, 10s+)
    # before init_model() rejected them. Saved aliases on existing conversations
    # may outlive the current registry, so skip the new bare-name check unless
    # --model was explicitly passed on the command line.
    model_from_cli = ctx.get_parameter_source("model") == ParameterSource.COMMANDLINE
    if config.chat.model:
        try:
            if "/" in config.chat.model:
                get_provider_from_model(config.chat.model)
            elif not is_existing_conversation or model_from_cli:
                # Raises for a provider that has no default model
                resolved = get_model(config.chat.model)
                if resolved.provider == "unknown" and not is_custom_provider(
                    config.chat.model
                ):
                    raise ValueError(
                        f"Unknown model {config.chat.model!r}. Use 'provider/model' "
                        "with a known provider "
                        f"(e.g. 'openai/{config.chat.model}'), or configure a "
                        "custom provider. Run 'gptme-util models list' to see "
                        "available models."
                    )
        except ValueError as e:
            _cleanup_aborted_new_logdir(logdir, preexisting=logdir_preexisting)
            raise click.UsageError(f"--model: {e}") from e

    if prompt_system == "full-noexamples":
        os.environ["GPTME_NO_EXAMPLES"] = "1"

    # Messages to (re-)apply *after* an existing conversation is loaded. These
    # cannot ride on ``initial_msgs``: ``LogManager.load`` keeps the persisted
    # history and discards ``initial_msgs`` when the log is non-empty.
    resume_msgs: list[Message] | None = None

    if is_existing_conversation:
        logger.debug("Existing conversation found, skipping initial prompt generation")
        initial_msgs = []
        # With -m, -w, --agent-path, another --system, profile or tools, chat() appends
        # a replacement prompt, from this run's choices or else the recorded ones.
        # GPTME_PROMPT_SYSTEM doesn't count: the environment never changes a
        # resumed conversation for good.
        system_from_flag = (
            ctx.get_parameter_source("prompt_system") == ParameterSource.COMMANDLINE
        )
        config._cli_resume_prompt = ResumePromptArgs(
            explicit_system if system_from_flag else None,
            # Like GPTME_PROMPT_SYSTEM, GPTME_NO_WORKSPACE and GPTME_CONTEXT don't
            # reshape a replacement that something else (-m, a profile) asked for.
            *(
                context_selection(context_include, no_workspace)
                if any(
                    ctx.get_parameter_source(param) == ParameterSource.COMMANDLINE
                    for param in ("context_include", "no_workspace")
                )
                else (None, None)
            ),
            tools_given=not tools_for_this_run
            and any(
                ctx.get_parameter_source(param) == ParameterSource.COMMANDLINE
                for param in ("tool_allowlist", "agent_profile")
            ),
            profile_given=persisted_agent_profile,
            tools_for_this_run=tools_for_this_run,
        )
        # Re-apply the profile's system prompt on resume: the persisted log has no
        # profile message when first created without a profile (or with an older
        # version), so the profile must still take effect for existing conversations.
        # An explicit --agent-profile wins; otherwise fall back to the profile
        # persisted with the conversation, so a resume or interface switch keeps
        # the same identity without passing the flag again. ``resume_key`` makes
        # the application idempotent across resumes without content sniffing.
        # A profile that only GPTME_AGENT_PROFILE selected is for this run:
        # ``run_scope`` keeps the saved message from reaching later runs.
        # A profile without a prompt of its own only has to end an earlier one's.
        if selected_profile:
            resume_msgs = [
                profile_resume_message(
                    selected_profile,
                    this_run_only=bool(agent_profile)
                    and persisted_agent_profile is None
                    and agent_profile != config.chat.agent_profile,
                )
            ]
    else:
        effective_context_mode, effective_context_include = context_selection(
            context_include, no_workspace
        )

        # get initial system prompt
        initial_msgs = get_prompt(
            tools=tools,
            prompt=prompt_system,
            interactive=config.chat.interactive,
            tool_format=config.chat.tool_format,
            model=config.chat.model,
            workspace=config.chat.workspace,
            agent_path=config.chat.agent,
            context_mode=effective_context_mode,
            context_include=effective_context_include,
            initial_prompt=prompt_msgs[0].content if prompt_msgs else None,
            profile=selected_profile,
        )
        if no_workspace:
            initial_msgs = mark_no_workspace(initial_msgs)
        initial_msgs = stamp_prompt_args(
            initial_msgs,
            ResumePromptArgs(
                explicit_system, effective_context_mode, effective_context_include
            ),
        )

    # register a handler for Ctrl-C
    set_interruptible()  # prepare, user should be able to Ctrl+C until user prompt ready
    signal.signal(signal.SIGINT, handle_keyboard_interrupt)

    _freeze_startup_heap(interactive=config.chat.interactive)

    try:
        # Scope graceful termination to CLI chat; library/server hosts own signals.
        with ending_on_termination(unwind_s=TERMINATION_CLEANUP_S):
            interrupted = chat(
                prompt_msgs,
                initial_msgs,
                logdir,
                config.chat.workspace,
                config.chat.model,
                config.chat.stream,
                config.chat.no_confirm
                if config.chat.no_confirm is not None
                else no_confirm,
                config.chat.interactive,
                show_hidden,
                config.chat.tools,
                config.chat.tool_format,
                output_schema_type,
                output_format,
                resume_msgs=resume_msgs,
                stop_on_answer=stop_on_answer,
                piped_input=piped_input,
                on_open=on_open,
            )
        show_resume_hint_on_exit = True
        if interrupted:
            sys.exit(130)  # 128 + SIGINT, like a shell; the resume hint still prints
    except click.ClickException:
        raise  # let Click handle proper exit code (2 for UsageError)
    except UnreadableConversationError as e:
        # Do not append a terminal-error row to a transcript we cannot read.
        # That row would make it appear resumable on the next attempt.
        raise click.ClickException(str(e)) from e
    except (RuntimeError, Exception) as e:
        _log_fatal_error(e, verbose=verbose)
        lock_error = _is_conversation_lock_error(e)
        # A missing provider or API key stops a new conversation before the
        # prompt is saved. Unless the caller named it, leave nothing behind.
        # A key can also turn out to be missing later on, in a saved chat.
        never_started = (
            is_setup_error(e)
            and not logdir_preexisting
            and not _has_conversation_turn(logdir / "conversation.jsonl")
        )
        if never_started and name == "random":
            _cleanup_aborted_new_logdir(logdir, preexisting=logdir_preexisting)
        if not config.chat.interactive:
            error_class, exit_code = _classify_fatal_error(e)
            if not lock_error:
                _write_terminal_error_to_log(
                    current_logdir(), error_class, exit_code, _format_fatal_error(e)
                )
        else:
            exit_code = 1
        # the conversation is saved; say how to get back to it once the
        # cause is fixed (printed at exit if the log is nonempty).
        # A live lock is the exception: resume is the same failing command
        # (gptme#2607).
        # So is a conversation that never started: there is nothing to resume.
        if not lock_error and not never_started:
            show_resume_hint_on_exit = True
        sys.exit(exit_code)
    finally:
        shutdown_telemetry()
        if get_config().get_env_bool("GPTME_EXIT_STATS"):
            try:
                from ..util.cost import print_exit_stats

                print_exit_stats()
            except Exception:
                pass


def get_logdir(logdir: Path | str | Literal["random"]) -> Path:
    from ..logmanager import conversation_name_error
    from ..util.auto_naming import generate_conversation_id

    logs_dir = get_logs_dir()
    if logdir == "random":
        logdir = logs_dir / generate_conversation_id(name="random", logs_dir=logs_dir)
    elif isinstance(logdir, str):
        error = conversation_name_error(logdir)
        if error:
            raise ValueError(error)
        logdir = logs_dir / logdir

    create_logs_dir(logdir)
    return logdir


def get_logdir_resume(name: str = "random", workspace: Path | None = None) -> Path:
    from ..logmanager import get_user_conversations

    if name != "random":
        logdir = get_logs_dir() / name
        if (logdir / "conversation.jsonl").exists():
            return logdir
        raise ValueError(f"No conversation named '{name}' to resume")

    conversations = get_user_conversations(detail=False)
    if workspace is not None:
        workspace = workspace.resolve()
        conversations = (
            conv
            for conv in conversations
            if Path(conv.workspace).resolve() == workspace
        )

    for conv in conversations:
        if _has_conversation_turn(Path(conv.path)):
            return Path(conv.path).parent

    if workspace is not None:
        raise ValueError(
            f"No previous conversations to resume for workspace '{workspace}'"
        )
    raise ValueError("No previous conversations to resume")


def _has_conversation_turn(log_file: Path) -> bool:
    """Keep startup-only logs out of automatic resume without deleting them."""
    import json

    try:
        with log_file.open("rb") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except (ValueError, UnicodeDecodeError):
                    continue
                if isinstance(row, dict) and row.get("role") in ("user", "assistant"):
                    return True
    except OSError:
        # A conversation may disappear or become unreadable during the scan.
        pass
    return False


def _should_print_resume_hint(logdir: Path, output_format: str) -> bool:
    if output_format == "json":
        return False

    log_file = logdir / "conversation.jsonl"
    try:
        return log_file.stat().st_size > 0
    except OSError:
        return False


def _format_resume_hint(name: str) -> str:
    return f"gptme --name {shlex.quote(name)}"


def _cleanup_aborted_new_logdir(logdir: Path, *, preexisting: bool) -> None:
    """Remove logdirs created for a conversation that never actually started."""
    if preexisting:
        return

    log_file = logdir / "conversation.jsonl"
    try:
        if log_file.exists() and log_file.stat().st_size > 0:
            return
    except OSError:
        return

    try:
        shutil.rmtree(logdir)
    except OSError:
        pass
