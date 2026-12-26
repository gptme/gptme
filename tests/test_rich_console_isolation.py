"""rich's global console must not carry one test's colours into the next."""

import pytest
import rich
from rich.console import Console


@pytest.fixture(scope="module", autouse=True)
def coloured_console_left_behind():
    """What an earlier test on this worker can leave; set up before any test's own fixtures."""
    before = rich._console
    rich._console = Console(force_terminal=True, color_system="truecolor")
    yield
    rich._console = before


def test_colours_of_an_earlier_test_are_gone(capsys, monkeypatch):
    for name in ("FORCE_COLOR", "TTY_COMPATIBLE"):
        monkeypatch.delenv(name, raising=False)
    rich.print("[red]plain[/red]")
    assert capsys.readouterr().out == "plain\n"
