"""The "new conversation or load previous?" menu shown by a bare ``gptme``."""

from __future__ import annotations

import importlib
import os
from itertools import islice
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


def _ask_number(count: int) -> int:
    """Ask for one of the listed numbers until we get one. Enter means the first."""
    while True:
        answer = input("Select option number [0]: ").strip()
        if not answer:
            return 0
        if answer.isdecimal() and int(answer) < count:
            return int(answer)
        print(f"Enter a number from 0 to {count - 1}.")


def pick_log(limit: int = 20) -> Path:
    """Let the user start a new conversation or load a previous one.

    Skips the menu when there is nothing to load.
    """
    from ..logmanager import get_user_conversations
    from ..util import epoch_to_age
    from .main import get_logdir

    # one more than we show, to know whether there is anything left to load
    convs = list(islice(get_user_conversations(), limit + 1))
    if not convs:
        return get_logdir("random")
    has_more = len(convs) > limit
    convs = convs[:limit]

    try:
        pick = importlib.import_module("pick").pick
    except (ImportError, AttributeError):
        pick = None

    title = "New conversation or load previous? "
    NEW_CONV = "New conversation"
    LOAD_MORE = "Load more"

    try:
        terminal_width = os.get_terminal_size().columns
    except OSError:
        terminal_width = 80  # Default fallback for Windows/non-TTY

    prev_convs: list[str] = []
    for conv in convs:
        metadata = f"{epoch_to_age(conv.modified)}  {conv.messages:4d} msgs"
        spacing = terminal_width - len(conv.name) - len(metadata) - 6
        prev_convs.append(" ".join([conv.name, spacing * " ", metadata]))

    options = [NEW_CONV, *prev_convs]
    if has_more:
        options.append(LOAD_MORE)

    index: int
    if pick is None:
        # Fallback when pick library is unavailable (e.g. Windows)
        from ..util import console

        console.print(f"[bold]{title}[/bold]")
        for i, option in enumerate(options):
            console.print(f"  {i}: {option}", markup=False)
        index = _ask_number(len(options))
    else:
        _, index = pick(options, title)
    if index == 0:
        return get_logdir("random")
    if index > len(convs):
        return pick_log(limit + 100)
    return get_logdir(convs[index - 1].id)
