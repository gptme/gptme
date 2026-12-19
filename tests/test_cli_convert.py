"""Exercise the installed conversion entry point, not just its legacy wrapper."""

from pathlib import Path

import pytest

from gptme.cli.cmd_convert import main


def test_no_command_prints_help_without_dispatch(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected_dispatch(*args: object) -> int:
        pytest.fail("missing command must not dispatch conversion work")

    monkeypatch.setattr("gptme.tools.convert.run", unexpected_dispatch)
    assert main([]) == 0
    assert "usage: gptme-convert" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("list-formats", "Supported conversions:"),
        ("check-tools", "Available conversion tools:"),
    ],
)
def test_information_commands(
    command: str, expected: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([command]) == 0
    assert expected in capsys.readouterr().out


def test_missing_input_returns_failure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "missing.png"
    assert main(["convert", "-i", str(source), "-o", str(tmp_path / "out.jpg")]) == 1
    assert f"Error: input file not found: {source}" in capsys.readouterr().out
