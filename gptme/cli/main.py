from __future__ import annotations

import atexit
import importlib
import importlib.metadata as _ilm
import json
import logging
import os
import select
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import datetime, timezone
from difflib import get_close_matches
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import click
from click.core import ParameterSource

import gptme

from ..constants import MULTIPROMPT_SEPARATOR
from ..dirs import get_logs_dir
from ..util.multiprompt import group_prompt_args as _group_prompt_args
from .completion import complete_model, complete_prompt, complete_tools

# NOTE: keep module-level imports of the wider gptme package out of this file.
# Importing gptme.cli.main should stay cheap: `gptme --help`, `--version`, and
# external-subcommand dispatch (`gptme foo` -> `gptme-foo`) all pay for it, and
# CI benchmarks it (.github/workflows/benchmark.yml). Heavy modules (chat, llm,
# tools, prompts, logmanager, ...) are imported inside the functions that need
# them instead.

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import ExitStack
    from types import FrameType

    from click.shell_completion import CompletionItem

    from ..logmanager import ConversationMeta
    from ..profiles import Profile
    from ..prompts import ContextMode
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


class _DynamicHelpCommand(click.Command):
    """click.Command subclass that renders the dynamic parts of --help lazily.

    Computing the command list, tool availability, and recommended models
    imports most of gptme, so it happens here — at --help render time — rather
    than at module import time. Placeholders like ``{commands_help}`` in the
    command/option help strings are substituted on first render. Also appends
    discovered gptme-* plugin subcommands.
    """

    _help_expanded = False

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
                and shutil.which(f"gptme-{first_positional}")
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
_STDIN_PIPE_GRACE_PERIOD = 1.0

# Sub-timeout used by the inner read loop in `_read_stdin` to disambiguate
# "data ready" from "pipe fd is readable but write end is open and idle".
# Tuned to 100ms — generous enough to bridge small producer gaps without
# being so long that an idle pipe stalls the prompt for a noticeable beat.
_STDIN_PIPE_INTER_CHUNK_TIMEOUT = 0.1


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
        if not path.exists():
            self.fail(f"directory '{value}' does not exist.", param, ctx)
        if not path.is_dir():
            self.fail(f"'{value}' is not a directory.", param, ctx)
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
  gptme "fix TODOs" main.py                  Include file or URL in context
  gptme "review" github.com/org/repo/pull/1  Include a GitHub PR in context
  gptme --tools none "what is 2+2"           No tools, just chat
  gptme -t read-only "summarize this repo"   Read files only; no writes or execution
  gptme -t patch,save "fix typo" main.py     Only specific tools (comma-separated)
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
  gptme context index     Index project files for RAG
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
    sibling = _env_bin_dir() / name
    if sibling.is_file() and os.access(sibling, os.X_OK):
        return str(sibling)
    return shutil.which(name)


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
    help="Compaction threshold as a window fraction (0<x≤1) or absolute tokens (>1).",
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
    help="Skip all workspace context (prompt files and context_cmd). Tools and agent config are still included.",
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
    help="Comma-separated hostnames the agent may access via web tools (e.g. 'github.com,*.googleapis.com'). Default: unrestricted. Wildcard subdomains supported.",
)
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
    output_format: str,
    show_hidden: bool,
    show_prompt_stats: bool,
    version: bool,
    version_json: bool,
    resume: bool,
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
    # Enables extensibility: `gptme sessions` works if gptme-sessions is in PATH.
    # Suppressed after '--' for the same literal-prompt semantics as util dispatch.
    if prompts and not show_version and not dispatch_suppressed:
        plugin = f"gptme-{prompts[0]}"
        if plugin_path := shutil.which(plugin):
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

    # Same rule for --agent-profile: only a profile passed on the command line
    # becomes the conversation's persisted identity. An ambient
    # GPTME_AGENT_PROFILE still applies to this run, but must not be written
    # into the chat config as a one-conversation override.
    persisted_agent_profile = (
        agent_profile
        if ctx.get_parameter_source("agent_profile") == ParameterSource.COMMANDLINE
        else None
    )

    # Apply agent profile if specified
    selected_profile = None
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
            tool_allowlist = tuple(selected_profile.tools)

    # Convert tool_allowlist from tuple to string or None
    # Use get_parameter_source to distinguish between default (None) and explicit empty list

    tool_allowlist_str: str | None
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
    else:
        # User explicitly provided empty list (e.g., no -t flags with multiple=True)
        tool_allowlist_str = None

    _validate_custom_tool_paths(tool_allowlist_str)

    if not show_version:
        try:
            Path.cwd()
        except FileNotFoundError as e:
            raise click.UsageError(
                "Current working directory no longer exists. "
                "Change to an existing directory and retry."
            ) from e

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
    from ..config import ensure_workspace_dir, get_config, setup_config_from_cli
    from ..init import init_logging
    from ..llm import get_provider_from_model, is_custom_provider
    from ..llm.models import PROVIDERS, get_model
    from ..message import Message
    from ..profiles import get_profile
    from ..prompts import (
        PromptSectionStat,
        format_prompt_stats,
        get_prompt,
        get_prompt_stats,
    )
    from ..telemetry import init_telemetry, shutdown_telemetry
    from ..tools import init_tools
    from ..util.context import md_codeblock
    from ..util.interrupt import (
        CliTermination,
        handle_keyboard_interrupt,
        set_interruptible,
    )
    from ..util.tokens import len_tokens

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
        # fetch prompt from stdin
        piped_input = _read_stdin()
        if piped_input:
            was_piped = True

            # Attempt to switch to interactive mode
            # https://github.com/prompt-toolkit/python-prompt-toolkit/issues/502#issuecomment-466591259
            sys.stdin = sys.stdout
        else:
            # If stdin is not a tty and we have prompts provided as arguments,
            # automatically switch to non-interactive mode to avoid termios errors
            if prompts:
                logger.info(
                    "stdin is not a TTY and prompts provided, switching to non-interactive mode"
                )
                interactive = False
                no_confirm = True
                auto_switched_noninteractive = True
                # Reconfigure logging to stderr: the handler was set up before
                # the auto-switch (when interactive was True, stderr=False), so
                # it still points at stdout.  Re-init with stderr=True so that
                # subsequent logger.info calls (e.g. from init_telemetry) don't
                # contaminate JSON stdout.
                init_logging(verbose, stderr=True)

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
    prompts = _group_prompt_args(prompts)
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
                    tool_format=tool_format,
                    prune_tool_output=prune_tool_output,
                    no_confirm=no_confirm or None,
                    stream=explicit_stream,
                    interactive=interactive,
                    agent_path=Path(agent_path) if agent_path else None,
                    context_budget=context_budget,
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

            stats_context_mode: ContextMode | None = (
                "selective" if (context_include or no_workspace) else None
            )
            stats_context_include: list[str] | None = (
                []
                if no_workspace
                else (
                    [item for val in context_include for item in val.split(",")]
                    if context_include
                    else None
                )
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
    else:
        logdir_preexisting = name != "random" and (get_logs_dir() / name).exists()
        logdir = get_logdir(name)
        prompt_msgs = inject_stdin(prompt_msgs, piped_input)

    show_resume_hint_on_exit = False

    # Register atexit handler to show conversation ID on exit
    def goodbye_handler():
        if show_resume_hint_on_exit and _should_print_resume_hint(
            logdir, output_format
        ):
            print(f"\nGoodbye! (resume with: {_format_resume_hint(logdir.name)})")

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

    # Parse allow_hosts: comma-separated string → list[str] or None.
    # Empty string is a deliberate empty allowlist (block all hosts), not
    # "unrestricted" -- parse_allow_hosts preserves that distinction.
    # Invalid entries (e.g. a bare '*') surface as a click usage error,
    # not a traceback.
    try:
        allow_hosts_list = parse_allow_hosts(allow_hosts)
    except ValueError as e:
        raise click.UsageError(str(e)) from e

    # Setup complete configuration from CLI arguments and workspace
    try:
        config = setup_config_from_cli(
            workspace=workspace_path,
            logdir=logdir,
            model=model,
            tool_allowlist=tool_allowlist_str,
            tool_format=tool_format,
            prune_tool_output=prune_tool_output,
            no_confirm=no_confirm or None,
            stream=explicit_stream,
            interactive=interactive,
            agent_path=Path(agent_path) if agent_path else None,
            allow_hosts=allow_hosts_list,
            context_budget=context_budget,
            agent_profile=persisted_agent_profile,
        )
    except ValueError as e:
        raise click.UsageError(str(e)) from e
    assert config.chat and config.chat.tool_format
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
            elif (
                (not is_existing_conversation or model_from_cli)
                and config.chat.model not in PROVIDERS
                and not is_custom_provider(config.chat.model)
            ):
                resolved = get_model(config.chat.model)
                if resolved.provider == "unknown":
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
        if prompt_system == "full-noexamples":
            logger.warning(
                "--system full-noexamples has no effect when resuming an existing conversation; "
                "the persisted system prompt is kept unchanged"
            )
        initial_msgs = []
        # Re-apply the profile's system prompt on resume: the persisted log has no
        # profile message when first created without a profile (or with an older
        # version), so the profile must still take effect for existing conversations.
        # An explicit --agent-profile wins; otherwise fall back to the profile
        # persisted with the conversation, so a resume or interface switch keeps
        # the same identity without passing the flag again. ``resume_key`` makes
        # the application idempotent across resumes without content sniffing.
        if selected_profile and selected_profile.system_prompt:
            resume_msgs = [
                Message(
                    "system",
                    f"# Agent Profile: {selected_profile.name}\n\n{selected_profile.system_prompt}",
                    hide=True,
                    pinned=True,
                    metadata={"resume_key": "agent_profile"},
                )
            ]
    else:
        # Infer context mode: --context-include / --no-workspace both imply selective mode
        effective_context_mode: ContextMode | None = (
            "selective" if (context_include or no_workspace) else None
        )
        effective_context_include: list[str] | None = (
            []
            if no_workspace
            else (
                [item for val in context_include for item in val.split(",")]
                if context_include
                else None
            )
        )

        # get initial system prompt
        initial_msgs = get_prompt(
            tools=tools,
            prompt=prompt_system,
            interactive=config.chat.interactive,
            tool_format=config.chat.tool_format,
            model=config.chat.model,
            workspace=workspace_path,
            agent_path=config.chat.agent,
            context_mode=effective_context_mode,
            context_include=effective_context_include,
            initial_prompt=prompt_msgs[0].content if prompt_msgs else None,
            profile=selected_profile,
        )

    # register a handler for Ctrl-C
    set_interruptible()  # prepare, user should be able to Ctrl+C until user prompt ready
    signal.signal(signal.SIGINT, handle_keyboard_interrupt)

    # Default SIGTERM skips Python cleanup, leaving detached shell jobs alive.
    # Scope graceful termination to CLI chat; library/server hosts own signals.
    def handle_sigterm(signum: int, frame: FrameType | None) -> None:
        raise CliTermination(128 + signum)

    previous_sigterm = signal.getsignal(signal.SIGTERM)
    if previous_sigterm == signal.SIG_DFL:
        signal.signal(signal.SIGTERM, handle_sigterm)

    try:
        chat(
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
        )
        show_resume_hint_on_exit = True
    except click.ClickException:
        raise  # let Click handle proper exit code (2 for UsageError)
    except (RuntimeError, Exception) as e:
        logger.error("Fatal error occurred")
        if verbose:
            logger.exception(e)
        else:
            logger.error(_format_fatal_error(e))
            # Print last call site in gptme code for context
            tb = traceback.extract_tb(sys.exc_info()[2])

            # Get actual gptme package directory

            gptme_dir = Path(gptme.__file__).parent.resolve()

            # Filter for frames actually in gptme source code
            gptme_frames = [
                frame for frame in tb if Path(frame.filename).is_relative_to(gptme_dir)
            ]

            if gptme_frames:
                last_frame = gptme_frames[-1]
                logger.error(
                    f"  at {last_frame.filename}:{last_frame.lineno} in {last_frame.name}"
                )
        lock_error = _is_conversation_lock_error(e)
        if not config.chat.interactive:
            error_class, exit_code = _classify_fatal_error(e)
            if not lock_error:
                _write_terminal_error_to_log(
                    logdir, error_class, exit_code, _format_fatal_error(e)
                )
        else:
            exit_code = 1
        # the conversation is saved; say how to get back to it once the
        # cause is fixed (printed at exit if the log is nonempty).
        # A live lock is the exception: resume is the same failing command
        # (gptme#2607).
        if not lock_error:
            show_resume_hint_on_exit = True
        sys.exit(exit_code)
    finally:
        if signal.getsignal(signal.SIGTERM) is handle_sigterm:
            signal.signal(signal.SIGTERM, previous_sigterm)
        shutdown_telemetry()
        if get_config().get_env_bool("GPTME_EXIT_STATS"):
            try:
                from ..util.cost import print_exit_stats

                print_exit_stats()
            except Exception:
                pass


def pick_log(limit=20) -> Path:  # pragma: no cover
    # let user select between starting a new conversation and loading a previous one
    # using the library
    from ..logmanager import get_user_conversations
    from ..util import epoch_to_age

    try:
        pick = importlib.import_module("pick").pick
    except (ImportError, AttributeError):
        pick = None

    title = "New conversation or load previous? "
    NEW_CONV = "New conversation"
    LOAD_MORE = "Load more"
    gen_convs = get_user_conversations()
    convs: list[ConversationMeta] = []

    # load conversations
    convs.extend(islice(gen_convs, limit))

    try:
        terminal_width = os.get_terminal_size().columns
    except OSError:
        terminal_width = 80  # Default fallback for Windows/non-TTY

    prev_convs: list[str] = []
    for conv in convs:
        name = conv.name
        metadata = f"{epoch_to_age(conv.modified)}  {conv.messages:4d} msgs"
        spacing = terminal_width - len(name) - len(metadata) - 6
        prev_convs.append(" ".join([name, spacing * " ", metadata]))

    options = (
        [
            NEW_CONV,
        ]
        + prev_convs
        + [LOAD_MORE]
    )

    index: int
    if pick is None:
        # Fallback when pick library is unavailable (e.g. Windows)
        from ..util import console

        console.print(f"[bold]{title}[/bold]")
        for i, option in enumerate(options):
            console.print(f"  {i}: {option}")
        index = int(input("Select option number: "))
    else:
        _, index = pick(options, title)
    if index == 0:
        return get_logdir("random")
    if index == len(options) - 1:
        return pick_log(limit + 100)
    return get_logdir(convs[index - 1].id)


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

    logdir.mkdir(parents=True, exist_ok=True)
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

    if conv := next(conversations, None):
        return Path(conv.path).parent

    if workspace is not None:
        raise ValueError(
            f"No previous conversations to resume for workspace '{workspace}'"
        )
    raise ValueError("No previous conversations to resume")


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


# Exit codes for non-interactive fatal failures (documented in docs/cli.rst).
# These mirror POSIX sysexits.h conventions where applicable.
EXIT_RATE_LIMIT = 75  # EX_TEMPFAIL — quota exhausted, retry later
EXIT_AUTH_ERROR = 76  # EX_PROTOCOL — credential / permission problem
EXIT_MODEL_UNAVAIL = 77  # EX_NOPERM   — model/service not reachable


def _is_conversation_lock_error(e: BaseException) -> bool:
    """True when another gptme instance holds the conversation lock.

    Resume would retry the same locked chat, so the goodbye hint is bogus.
    """
    msg = str(e).lower()
    return "another gptme instance" in msg and "is using" in msg


def _format_fatal_error(e: BaseException) -> str:
    """Message text for a fatal error, without KeyError's repr-style quoting."""
    if isinstance(e, KeyError) and len(e.args) == 1 and isinstance(e.args[0], str):
        return e.args[0]
    return str(e)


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

    import re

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
    from contextlib import ExitStack
    from io import FileIO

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
                            try:
                                pid_str = lockfile.read_text(encoding="utf-8").strip()
                                lock_pid = int(pid_str) if pid_str.isdigit() else None
                            except (OSError, ValueError):
                                lock_pid = None
                            if lock_pid != os.getpid():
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


def _read_stdin() -> str:
    # In automation, stdin is often an open pipe with no bytes pending yet.
    # Wait briefly for readability so we don't block forever on read-until-EOF,
    # while still giving moderately slow pipeline producers time to write.
    try:
        readable, _, _ = select.select(
            [sys.stdin.fileno()], [], [], _STDIN_PIPE_GRACE_PERIOD
        )
    except (AttributeError, OSError, ValueError):
        readable = [True]

    if not readable:
        return ""

    # stdin is readable (data available or pipe open but idle).
    # Use os.read + select with sub-timeouts rather than sys.stdin.read() which
    # blocks until EOF on a pipe — "readable" from select on a pipe fd can
    # fire even when the write end is open but idle (e.g. under uv run).
    try:
        fd = sys.stdin.fileno()
    except (OSError, ValueError, AttributeError):
        # No real fd (e.g. StringIO in tests or piped stdin where fileno fails).
        # Use blocking read — safe because non-pipe fds return immediately.
        return sys.stdin.read()

    all_data = ""
    deadline = time.monotonic() + _STDIN_PIPE_GRACE_PERIOD

    try:
        while time.monotonic() < deadline:
            r, _, _ = select.select([fd], [], [], _STDIN_PIPE_INTER_CHUNK_TIMEOUT)
            if not r:
                # No data arrived within the sub-timeout — pipe is open but idle.
                # Don't block on read; return what we have.
                break
            chunk = os.read(fd, 4096)
            if not chunk:
                break  # EOF
            all_data += chunk.decode("utf-8", errors="replace")
    except (OSError, ValueError):
        pass

    return all_data
