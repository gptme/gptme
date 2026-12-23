"""`--help` must be printable on a Windows console or pipe that uses cp1252.

Published 0.39.0 crashed `gptme --help > file` on Windows with
UnicodeEncodeError because one option's help text contained U+2264.
"""

import click
import pytest

from gptme.cli.main import main as gptme_main
from gptme.cli.util import main as gptme_util_main


def _walk(cmd: click.Command, name: str, parent: click.Context | None = None):
    ctx = click.Context(cmd, info_name=name, parent=parent)
    yield name, cmd.get_help(ctx)
    if isinstance(cmd, click.Group):
        for sub_name, sub in cmd.commands.items():
            yield from _walk(sub, f"{name} {sub_name}", ctx)


@pytest.mark.parametrize("root", [gptme_main, gptme_util_main], ids=["gptme", "util"])
def test_help_pages_encode_as_cp1252(root: click.Command):
    bad = []
    for name, text in _walk(root, "prog"):
        try:
            text.encode("cp1252")
        except UnicodeEncodeError as e:
            bad.append((name, repr(text[e.start : e.end])))
    assert not bad, f"help text not encodable as cp1252: {bad}"
