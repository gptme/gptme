"""Rich helpers that don't pull in prompt_toolkit (gptme.message imports these)."""

import io
from collections.abc import Iterable, Iterator
from typing import Any, cast

from rich.console import Console, ConsoleOptions, RenderableType
from rich.segment import Segment

from .terminal import drop_control_characters


def rich_to_str(text: str | Any, **kwargs) -> str:
    """Convert rich text to ANSI string.

    Args:
        text: The text to convert, can be any type that rich can print
        **kwargs: Additional arguments passed to Console

    Returns:
        str: The text converted to ANSI escape sequences
    """
    # kwargs.setdefault("color_system", "256")
    # kwargs.setdefault("force_terminal", True)  # Ensure ANSI codes are generated
    console = Console(file=io.StringIO(), **kwargs)
    console.print(text, end="")
    return cast(io.StringIO, console.file).getvalue()


def clean_segments(segments: Iterable[Segment]) -> Iterator[Segment]:
    """Drop control characters from rendered text.

    Colours are not part of the text yet, so what remains cannot control the
    terminal.
    """
    for segment in segments:
        if segment.control:
            yield segment
        else:
            yield segment._replace(text=drop_control_characters(segment.text))


class WithoutControls:
    """Render something, such as a message, without its control characters."""

    def __init__(self, renderable: RenderableType) -> None:
        self.renderable = renderable

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> Iterator[Segment]:
        yield from clean_segments(console.render(self.renderable, options))
