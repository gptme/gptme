"""gptme-util memory shows untrusted names so they read as what they are (#7185)."""

from pathlib import Path

import pytest
from click.testing import CliRunner

from gptme.cli.cmd_memory import _clean
from gptme.cli.util import main as util_main


@pytest.fixture
def env(tmp_path: Path, monkeypatch) -> Path:
    root = tmp_path / "mem"
    root.mkdir()
    monkeypatch.setenv("GPTME_MEMORY_DIRS", str(root))
    return root


@pytest.mark.parametrize("char", ["\u202e", "\u2066", "\u200b", "\ufeff"])
def test_human_output_escapes_bidi_and_zero_width(env: Path, char: str):
    # A cloned repo's entry can name itself so that it reads as another one.
    name = f"keep{char}txt.exe"
    (env / "spoof.md").write_text(
        f'---\nname: "{name}"\ndescription: "a{char}b"\n---\n\nbody\n',
        encoding="utf-8",
    )
    (env / "plain.md").write_text(
        "---\nname: plain\ndescription: p\n---\n\nbody\n", encoding="utf-8"
    )
    escaped = char.encode("unicode_escape").decode("ascii")
    runner = CliRunner()
    listed = runner.invoke(util_main, ["memory", "list"])
    found = runner.invoke(util_main, ["memory", "search", "keep"])
    replaced = runner.invoke(util_main, ["memory", "supersede", name, "plain"])
    for result in (listed, found, replaced):
        assert result.exit_code == 0, result.output
        assert char not in result.output
        assert f"keep{escaped}txt.exe" in result.output
    assert f"a{escaped}b" in listed.output


def test_clean_escapes_disguised_path_but_keeps_multiline_text():
    # What a delete prompt shows for a file named with an RLO.
    assert _clean("/mem/a\u202egpj.md\x1b[2K") == "/mem/a\\u202egpj.md[2K"
    # Multi-line output is file content (index, export); left as is.
    assert _clean("a\u202eb\nc", keep_newlines=True) == "a\u202eb\nc"
