#!/usr/bin/env python3
"""
gptme-wut - Start a gptme session with the current tmux pane content

This script captures the content of the current tmux pane and starts a gptme session
with that content as input, making it easy to get AI assistance with terminal output.
"""

import argparse
import os
import signal
import subprocess
import sys
from types import FrameType


def get_tmux_content(lines: int | None = None):
    """Get content from current tmux pane

    Args:
        lines: Number of lines to capture from the end. If None, captures what
            the pane shows.
    """
    # Check if we're in tmux by checking environment variables
    if not os.environ.get("TMUX") or not os.environ.get("TMUX_PANE"):
        print("Error: Not in a tmux session", file=sys.stderr)
        sys.exit(1)

    # Capture pane content
    cmd = ["tmux", "capture-pane", "-p"]
    if lines:
        cmd.extend(["-S", f"-{lines}"])

    result = subprocess.run(
        cmd, stdout=subprocess.PIPE, text=True, check=True, timeout=10
    )
    if not lines:
        return result.stdout
    # -S -N starts N lines above the screen, so the whole screen comes along, with
    # blank lines below the prompt when it isn't full.
    return "\n".join(result.stdout.rstrip().split("\n")[-lines:]) + "\n"


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def _own_options() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument(
        "-l",
        "--lines",
        type=_positive_int,
        help="Number of lines to capture from the end (default: what the pane shows)",
    )
    return parser


def build_parser() -> argparse.ArgumentParser:
    """The parser for --help and shell completion."""
    parser = argparse.ArgumentParser(
        description=__doc__, parents=[_own_options()], allow_abbrev=False
    )
    parser.add_argument(
        "gptme_args",
        nargs="*",
        help="Options and prompts to pass to gptme, such as -m MODEL",
    )
    return parser


def _ignore_sigint(_signum: int, _frame: FrameType | None) -> None:
    """Ctrl-C is for gptme. It handles the signal and keeps running."""


def _run_gptme(cmd: list[str], content: str) -> int:
    """Run gptme and return its status. Negative means a signal ended it.

    The terminal delivers Ctrl-C to this process and to gptme. gptme handles
    it and stays up, so a generation can be interrupted. ``subprocess.run``
    treats that interrupt as its own and kills the child, so ignore it here
    and wait for the status gptme actually returns.
    """
    previous = signal.signal(signal.SIGINT, _ignore_sigint)
    try:
        return subprocess.run(cmd, check=False, input=content, text=True).returncode
    finally:
        signal.signal(signal.SIGINT, previous)


def main():
    if os.name == "nt":
        print("gptme-wut requires tmux, which is not available on Windows.")
        sys.exit(1)
    build_parser().parse_known_args()  # shows --help
    # With a positional argument, argparse would separate options from their values.
    args, gptme_args = _own_options().parse_known_args()
    if gptme_args[:1] == ["--"]:
        del gptme_args[0]

    content = get_tmux_content(args.lines)

    # Start gptme with the content and any additional arguments
    cmd = [
        sys.executable,
        "-P",  # Never import from the directory it starts in.
        "-m",
        "gptme",
        "<system>The user has some terminal output they need help with and have thus run `gptme-wut` to start this session (ignore it in the output)</system>",
    ] + gptme_args
    status = _run_gptme(cmd, content)
    # As in a shell: 128 + N when signal N ended it.
    sys.exit(status if status >= 0 else 128 - status)


if __name__ == "__main__":
    main()
