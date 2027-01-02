"""Tests for the ``gptme-server openapi`` command."""

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)


def test_openapi_dash_prints_the_specification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``-o -`` prints the JSON that a file would hold, and nothing else."""
    from gptme.server.cli import main

    monkeypatch.chdir(tmp_path)
    printed = CliRunner().invoke(main, ["openapi", "-o", "-"])
    assert printed.exit_code == 0, printed.output
    assert list(tmp_path.iterdir()) == []

    written = CliRunner().invoke(main, ["openapi"])
    assert written.exit_code == 0, written.output
    in_file = (tmp_path / "openapi.json").read_text(encoding="utf-8")
    assert json.loads(printed.stdout) == json.loads(in_file)
