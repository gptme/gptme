#!/usr/bin/env python3
"""
gptme-wut - Start a gptme session with the current tmux pane content

This script captures the content of the current tmux pane and starts a gptme session
with that content as input, making it easy to get AI assistance with terminal output.
"""

import argparse
import os
import subprocess
import sys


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-l",
        "--lines",
        type=_positive_int,
        help="Number of lines to capture from the end (default: what the pane shows)",
    )
    parser.add_argument(
        "gptme_args", nargs="*", help="Additional arguments to pass to gptme"
    )
    return parser


def main():
    if os.name == "nt":
        print("gptme-wut requires tmux, which is not available on Windows.")
        sys.exit(1)
    args = build_parser().parse_args()

    content = get_tmux_content(args.lines)

    # Start gptme with the content and any additional arguments
    cmd = [
        sys.executable,
        "-P",  # Never import from the directory it starts in.
        "-m",
        "gptme",
        "<system>The user has some terminal output they need help with and have thus run `gptme-wut` to start this session (ignore it in the output)</system>",
    ] + args.gptme_args
    subprocess.run(cmd, check=False, input=content, text=True)


if __name__ == "__main__":
    main()
