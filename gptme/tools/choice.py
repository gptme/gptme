"""
Gives the assistant the ability to present multiple-choice options to the user for selection.
"""

import re
from collections.abc import Generator

from ..hooks.elicitation import ElicitationRequest, elicit
from ..message import Message
from .base import (
    Parameter,
    ToolSpec,
    ToolUse,
)

instructions = """
The options can be provided as a question on the first line (with ``?``, or ending in ``:``) and each option on a separate line.
When using the ``options`` keyword argument, options may also be comma-separated.

The tool will present an interactive menu allowing the user to select an option using arrow keys and Enter, or by typing the number of the option.

### When to use choice

Use when you need to present the user with a discrete set of named alternatives and free-text input would be ambiguous. Don't use for simple yes/no confirmations; don't use when the next step is already clear from context.
""".strip()

instructions_format = {
    "markdown": "Use a code block with the language tag: `choice` followed by question and each option on a separate line.",
}


def examples(tool_format):
    return f"""
### Basic usage with options

> User: What should we do next?
> Assistant: Let me present you with some options:
{
        ToolUse(
            "choice",
            [],
            '''What would you like to do next?
Write documentation
Fix bugs
Add new features
Run tests''',
        ).to_output(tool_format)
    }
> System: User selected: Add new features

> User: What should we do next?
> Assistant: Let me present you with some options:
{
        ToolUse(
            "choice",
            [],
            '''Example question?
1. Option one
2. Option two''',
        ).to_output(tool_format)
    }
> System: User selected: Option two
""".strip()


_LIST_MARKER = re.compile(r"(?:\d+[.)]|[-*•])\s+")
# Not one inside a word, as in a URL or a pattern.
_QUESTION_MARK = re.compile(r"\?(?=[\s*_]|$)|？")


def _split_question(lines: list[str]) -> tuple[str | None, list[str]]:
    """Split off the first line if it is the question, not an option.

    It is if it reads like one ("Which database?", "Which one? (pick one)",
    "Pick a database:", also in bold or with full-width punctuation), or if
    only the lines after it are list items. Short colon labels such as ``C:``
    stay options; a phrase that ends in ``:`` is still the question when the
    options are labels like ``C:``, but not when a later line is such a phrase
    too ("Option A:", "Option B:").
    """
    if not lines:
        return None, []
    first, rest = lines[0], lines[1:]
    core = first.rstrip("*_ ")
    ends = [line.rstrip("*_ ")[-1:] for line in lines]
    is_question = core.endswith(("?", "？")) or (
        bool(rest)
        and (
            bool(_QUESTION_MARK.search(core))
            or (
                ends[0] in (":", "：")
                and (
                    all(end not in (":", "：") for end in ends[1:])
                    or (
                        len(core.split()) > 1
                        and not any(
                            len(line.split()) > 1
                            for line, end in zip(rest, ends[1:])
                            if end in (":", "：")
                        )
                    )
                )
            )
        )
    )
    is_list_heading = (
        bool(rest)
        and not _LIST_MARKER.match(first)
        and all(_LIST_MARKER.match(line) for line in rest)
    )
    if is_question or is_list_heading:
        return first, rest
    return None, lines


def parse_options_from_content(content: str) -> tuple[str | None, list[str]]:
    """Parse options from content, returning (question, options)."""
    lines = [line.strip() for line in content.strip().split("\n") if line.strip()]

    return _split_question(lines)


def parse_options_from_kwargs(kwargs: dict[str, str]) -> tuple[str | None, list[str]]:
    """Parse options from args and kwargs, returning (question, options)."""
    question = kwargs.get("question")
    options_str = kwargs.get("options") or ""
    separator = "\n" if "\n" in options_str else ","
    options = [opt.strip() for opt in options_str.split(separator) if opt.strip()]
    if not question:
        question, options = _split_question(options)
    elif options and options[0] == question.strip():
        # Models often pass the question and repeat it as the first line of
        # ``options`` (the content-block form); it is not a selectable option.
        options = options[1:]
    return (question, options)


def execute_choice(
    code: str | None,
    args: list[str] | None,
    kwargs: dict[str, str] | None,
) -> Generator[Message, None, None]:
    """Present multiple-choice options to the user and return their selection."""
    DEFAULT_QUESTION = "Please select an option:"

    question: str | None = None
    options: list[str] = []

    # Parse options from different input formats
    if code:
        question, options = parse_options_from_content(code)
    elif kwargs:
        question, options = parse_options_from_kwargs(kwargs)

    if not options:
        yield Message("system", "No options provided for selection")
        return

    # Strip out 1., 2., 3., etc numbers from options if they are present
    def _strip_numbering(opt: str) -> str:
        """Strip leading '1.', '2.' etc numbering from option text."""
        return re.sub(r"^\d+\.\s+", "", opt, count=1)

    options = [_strip_numbering(opt) if opt and opt.strip() else opt for opt in options]

    # Ask through the elicitation hooks so every surface (CLI, TUI, server/web UI)
    # renders the question in its own UI instead of the tool prompting the
    # terminal directly.
    try:
        response = elicit(
            ElicitationRequest(
                type="choice",
                prompt=question or DEFAULT_QUESTION,
                options=options,
            )
        )
    except (KeyboardInterrupt, EOFError):
        yield Message("system", "Selection cancelled")
        return
    except Exception as e:
        yield Message("system", f"Error during selection: {e}")
        return

    # ``value is None`` covers a declined (not cancelled) response from the server
    if response.cancelled or response.value is None:
        yield Message("system", "Selection cancelled")
        return

    if not isinstance(response.value, str) or response.value not in options:
        yield Message("system", "Error during selection: invalid choice response")
        return

    yield Message("system", f"User selected: {response.value}")


tool_choice = ToolSpec(
    name="choice",
    desc="Present multiple-choice options to the user for selection",
    instructions=instructions,
    instructions_format=instructions_format,
    examples=examples,
    execute=execute_choice,
    block_types=["choice"],
    disabled_by_default=True,
    parameters=[
        Parameter(
            name="options",
            type="string",
            description="The question to ask and a newline- or comma-separated list of options to choose from",
            required=True,
        ),
        Parameter(
            name="question",
            type="string",
            description="Optional question to display above the options (alternative to including it as the first line of options)",
            required=False,
        ),
    ],
)

__doc__ = tool_choice.get_doc(__doc__)
