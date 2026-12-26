"""rich's global console must not carry one test's colours into the next."""

import pytest
import rich
from rich.console import Console


@pytest.mark.parametrize("run", [1, 2])
def test_colours_of_an_earlier_test_are_gone(run, capsys, monkeypatch):
    for name in ("FORCE_COLOR", "TTY_COMPATIBLE"):
        monkeypatch.delenv(name, raising=False)
    rich.print("[red]plain[/red]")
    assert capsys.readouterr().out == "plain\n"
    # What run 2 would inherit if the console were not reset.
    rich._console = Console(force_terminal=True, color_system="truecolor")
