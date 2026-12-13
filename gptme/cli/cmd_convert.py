"""Light entry point for the `gptme-convert` console script.

`gptme.tools.convert` lives inside the `gptme.tools` package, whose
`__init__` loads the whole tool registry (messages, config, rich, ...). Parsing
arguments does not need any of that, so the parser and the entry point live
here and the conversion code is imported only once a real command runs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import argparse


def build_parser() -> argparse.ArgumentParser:
    import argparse

    parser = argparse.ArgumentParser(
        prog="gptme-convert",
        description="Offline file format conversion for gptme agents",
    )
    sub = parser.add_subparsers(dest="cmd")

    # convert subcommand
    conv_p = sub.add_parser("convert", help="Convert a file to another format")
    conv_p.add_argument("--input", "-i", required=True, help="Input file path")
    conv_p.add_argument(
        "--output",
        "-o",
        required=True,
        help="Output file path (extension = target format)",
    )
    conv_p.add_argument(
        "--quality",
        "-q",
        choices=["low", "medium", "high"],
        default="medium",
        help="Conversion quality (default: medium)",
    )
    conv_p.add_argument(
        "--dry-run", action="store_true", help="Show converter plan without executing"
    )

    # check-tools subcommand
    sub.add_parser("check-tools", help="Show available conversion tools")

    # list-formats subcommand
    sub.add_parser("list-formats", help="List supported conversion formats")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd is None:
        parser.print_help()
        return 0

    from ..tools.convert import run

    return run(parser, args)


if __name__ == "__main__":
    raise SystemExit(main())
