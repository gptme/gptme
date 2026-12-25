"""Prompt arguments shared by the CLI and the TUI.

``gptme "first" - "second"`` chains prompts: each is submitted after the
previous turn finishes.
"""

from collections.abc import Callable
from pathlib import Path

import click

from ..constants import MULTIPROMPT_SEPARATOR

# Private-use prefix: cannot start with '-'. It is lengthened per call until no
# argument contains it, so a placeholder can never equal a literal argument.
_DASH_TEXT_PLACEHOLDER_PREFIX = "\ue000gptme-dash-text-"


def _keep_attachment_whole(arg: str, workspace: Path) -> str:
    """Wrap ``@my notes.txt`` in backticks, which mark a name with spaces.

    The shell passes the name as one argument (typed with quotes or completed
    with Tab), but in the joined prompt nothing would show where it ends. Only
    an argument that names an existing file is changed; other text stays.
    A relative name is looked up in the workspace, as when it is attached.
    """
    name = arg.removeprefix("@")
    if name == arg or "`" in arg or "\n" in arg or not any(c.isspace() for c in name):
        return arg
    try:
        exists = (workspace / Path(name).expanduser()).exists()
    except (OSError, RuntimeError, ValueError):
        return arg
    return f"`{arg}`" if exists else arg


def group_prompt_args(
    prompts: list[str] | tuple[str, ...], workspace: Path | None = None
) -> list[str]:
    """Group prompt arguments on exact standalone separator arguments.

    Only a ``-`` that is its own argument splits: splitting joined text on
    ``"\\n\\n-"`` would also match Markdown list items and truncate turns.

    ``workspace`` is where the chat will run, if that is not the current directory.
    """
    workspace = workspace or Path.cwd()
    prompts = [_keep_attachment_whole(prompt, workspace) for prompt in prompts]
    if len(prompts) == 1:
        return [prompts[0].strip()] if prompts[0].strip() else []

    grouped: list[str] = []
    current: list[str] = []
    for prompt in prompts:
        if prompt == MULTIPROMPT_SEPARATOR:
            grouped.append("\n\n".join(current))
            current = []
        else:
            current.append(prompt)
    grouped.append("\n\n".join(current))
    return [stripped for group in grouped if (stripped := group.strip())]


def _is_dash_text(arg: str) -> bool:
    """``- item``: a dash then whitespace. No option name contains whitespace."""
    return len(arg) > 1 and arg[0] == "-" and arg[1].isspace()


def _unused_placeholder_prefix(args: list[str]) -> str:
    """Return a placeholder prefix that no argument contains."""
    prefix = _DASH_TEXT_PLACEHOLDER_PREFIX
    while any(prefix in arg for arg in args):
        prefix += "\ue000"
    return prefix


def parse_args_keeping_dash_text(
    command: click.Command,
    ctx: click.Context,
    args: list[str],
    parse: Callable[[click.Context, list[str]], list[str]],
) -> list[str]:
    """Run ``parse`` with ``- item`` prompt arguments kept as prompt text.

    Click splits such a token as a short-option cluster, so the Markdown list
    item ``- item`` became ``-t em``: an error from ``gptme`` and a silently
    changed tool allowlist in ``gptme-tui``. Those tokens are swapped for
    placeholders before parsing and restored in the parsed prompts. A token
    that is the value of a preceding option is left alone.

    An option whose value is optional (``-r/--resume``) does not consume an
    option-looking next token, and Click counts ``- item`` as one. Such an
    option is given its flag value explicitly so ``- item`` stays a prompt.
    """
    value_opts: dict[str, tuple[int, str | None]] = {}
    for param in command.get_params(ctx):
        if not isinstance(param, click.Option) or param.is_flag or param.nargs == 0:
            continue
        # Value is optional only for nargs=1; Click's own flag, not public API.
        optional_value: str | None = None
        if (
            param.nargs == 1
            and getattr(param, "_flag_needs_value", False)
            and isinstance(param.flag_value, str)
            and not param.flag_value.startswith("-")
        ):
            optional_value = param.flag_value
        for opt in param.opts + param.secondary_opts:
            value_opts[opt] = (param.nargs, optional_value)

    prefix = _unused_placeholder_prefix(args)
    restore: dict[str, str] = {}
    protected: list[str] = []
    pending_values = 0
    pending_default: str | None = None  # flag value of a pending optional option
    end_options = False

    def _arm(opt: str, *, attached: bool) -> None:
        nonlocal pending_values, pending_default
        nargs, default = value_opts.get(opt, (0, None))
        if attached:
            pending_values = max(0, nargs - 1)
        elif default is None:
            pending_values = nargs
        else:
            pending_default = default

    for arg in args:
        if pending_default is not None:
            default, pending_default = pending_default, None
            if _is_dash_text(arg):
                # Click would skip the option-looking value: supply it.
                protected.append(default)
            elif not arg.startswith("-") or len(arg) == 1:
                # Consumed as the value, however it is spelled.
                protected.append(arg)
                continue
        if pending_values:
            # Values are opaque, even when they spell another option name.
            pending_values -= 1
        elif end_options:
            pass
        elif arg == "--":
            end_options = True
        elif _is_dash_text(arg):
            placeholder = f"{prefix}{len(restore)}"
            restore[placeholder] = arg
            arg = placeholder
        elif arg.startswith("--"):
            name, sep, _ = arg.partition("=")
            _arm(name, attached=bool(sep))
        elif arg.startswith("-"):
            # Click consumes a short-option cluster left to right. The first
            # value-taking option uses the remainder, or the following token.
            for index, char in enumerate(arg[1:], start=1):
                if f"-{char}" in value_opts:
                    _arm(f"-{char}", attached=index < len(arg) - 1)
                    break
        protected.append(arg)
    if not restore:
        return parse(ctx, args)

    def _restore(values: tuple[str, ...] | list[str]) -> list[str]:
        return [restore.get(v, v) if isinstance(v, str) else v for v in values]

    rest = parse(ctx, protected)
    for name, value in ctx.params.items():
        if isinstance(value, tuple | list):
            ctx.params[name] = type(value)(_restore(value))
        elif isinstance(value, str) and value in restore:
            ctx.params[name] = restore[value]
    ctx.args = _restore(ctx.args)
    return _restore(rest)
