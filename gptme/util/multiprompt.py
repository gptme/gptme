"""Prompt arguments shared by the CLI and the TUI.

``gptme "first" - "second"`` chains prompts: each is submitted after the
previous turn finishes.
"""

from collections.abc import Callable

import click

from ..constants import MULTIPROMPT_SEPARATOR

# Private-use prefix: cannot start with '-' and will not occur in real input.
_DASH_TEXT_PLACEHOLDER = "\ue000gptme-dash-text-{}"


def group_prompt_args(prompts: list[str] | tuple[str, ...]) -> list[str]:
    """Group prompt arguments on exact standalone separator arguments.

    Only a ``-`` that is its own argument splits: splitting joined text on
    ``"\\n\\n-"`` would also match Markdown list items and truncate turns.
    """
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
    """
    value_opts = {
        opt: param.nargs
        for param in command.get_params(ctx)
        if isinstance(param, click.Option) and not param.is_flag and param.nargs != 0
        for opt in param.opts + param.secondary_opts
    }
    restore: dict[str, str] = {}
    protected: list[str] = []
    pending_values = 0
    end_options = False
    for arg in args:
        if pending_values:
            # Values are opaque, even when they spell another option name.
            pending_values -= 1
        elif end_options:
            pass
        elif arg == "--":
            end_options = True
        elif _is_dash_text(arg):
            placeholder = _DASH_TEXT_PLACEHOLDER.format(len(restore))
            restore[placeholder] = arg
            arg = placeholder
        elif arg.startswith("--"):
            name, sep, _ = arg.partition("=")
            pending_values = max(0, value_opts.get(name, 0) - bool(sep))
        elif arg.startswith("-"):
            # Click consumes a short-option cluster left to right. The first
            # value-taking option uses the remainder, or the following token.
            for index, char in enumerate(arg[1:], start=1):
                if nargs := value_opts.get(f"-{char}"):
                    pending_values = nargs - (index < len(arg) - 1)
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
