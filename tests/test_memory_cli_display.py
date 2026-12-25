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


def test_clean_escapes_a_disguised_path():
    # What a delete prompt shows for a file named with an RLO.
    assert _clean("/mem/a\u202egpj.md\x1b[2K") == "/mem/a\\u202egpj.md[2K"
    # Joiners are invisible in a name too.
    assert _clean("no\u200dtes") == "no\\u200dtes"


def test_an_escape_typed_in_a_name_differs_from_the_character():
    # The six characters backslash-u-2-0-2-e must not print like a real RLO.
    shown = {
        _clean(name) for name in ("keep\\u202etxt", "keep\u202etxt", "keep\\\u202etxt")
    }
    assert len(shown) == 3
    # Backslashes that no escape could be mistaken for are left alone.
    assert _clean("C:\\Users\\bob") == "C:\\Users\\bob"


@pytest.mark.parametrize(
    "text",
    [
        "\u0645\u06cc\u200c\u062e\u0648\u0627\u0647\u0645",  # Persian, with a ZWNJ
        "\U0001f468\u200d\U0001f469\u200d\U0001f467",  # a family emoji
        "\u05d0 (C++)\u200f",  # Hebrew, with a direction mark
    ],
)
def test_descriptions_keep_the_joiners_a_script_needs(env: Path, text: str):
    (env / "plain.md").write_text(
        f'---\nname: plain\ndescription: "{text}"\n---\n\nbody\n', encoding="utf-8"
    )
    for args in (["list"], ["search", "plain"]):
        result = CliRunner().invoke(util_main, ["memory", *args])
        assert result.exit_code == 0, result.output
        assert text in result.output


def test_codex_export_writes_the_stored_name(env: Path):
    # The export goes into AGENTS.md: an escaped name would match no entry.
    (env / "spoof.md").write_text(
        '---\nname: "keep\u202etxt"\ndescription: "a\u200cb\\e"\n---\n\nbody\n',
        encoding="utf-8",
    )
    result = CliRunner().invoke(util_main, ["memory", "export", "--view", "codex"])
    assert result.exit_code == 0, result.output
    assert "- **keep\u202etxt** \u2014 [general] a\u200cb\n" in result.output


def test_audit_escapes_file_names_and_details(env: Path):
    # Audit is what one runs to look at suspicious entries.
    (env / "a\u202egpj.md").write_text("---\nname: [\n---\n\nx\n", encoding="utf-8")
    (env / "b\x1b[2K.md").write_text("no frontmatter\n", encoding="utf-8")
    result = CliRunner().invoke(util_main, ["memory", "audit"])
    assert result.exit_code == 1
    assert "invalid-yaml: a\\u202egpj.md: " in result.output
    assert "invalid-entry: b[2K.md: " in result.output
    assert "\u202e" not in result.output
    assert "\x1b" not in result.output


def test_supersede_error_escapes_the_yaml_it_quotes(env: Path):
    (env / "old.md").write_text(
        "---\nname: old\nstatus: [\u202egpj\n---\n\nx\n", encoding="utf-8"
    )
    (env / "new.md").write_text(
        "---\nname: new\ndescription: d\n---\n\nx\n", encoding="utf-8"
    )
    result = CliRunner().invoke(util_main, ["memory", "supersede", "old", "new"])
    assert result.exit_code == 1
    assert "status: [\\u202egpj" in result.output


@pytest.mark.parametrize(
    "char",
    [
        "\u00ad",
        "\u034f",
        "\u061c",
        "\u180e",
        "\u3164",
        "\ufe0f",
        "\U000e0020",
        "\u115f",
        "\U000e0100",
    ],
)
def test_clean_escapes_other_invisible_characters_in_a_name(char: str):
    # "plain" plus one of these prints exactly like "plain" without the escape.
    shown = _clean(f"plain{char}")
    assert shown != "plain"
    assert char not in shown
    # The text the escape prints differs from the same text typed.
    assert _clean(shown) != shown


def test_clean_is_linear_in_a_long_backslash_run():
    # A repository-controlled name of backslashes then plain text must not stall.
    import time

    name = "\\" * 50_000 + "x"
    start = time.monotonic()
    assert _clean(name) == name
    assert time.monotonic() - start < 2
