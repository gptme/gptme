"""Text that is not UTF-8: a bank's CSV, a file saved by Excel, an old log."""

import io
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from gptme.cli.piped_input import read_stdin
from gptme.message import Message
from gptme.tools.read import execute_read
from gptme.util import text_encoding
from gptme.util.context import (
    _include_paths,
    _parse_prompt_files,
    _resource_to_codeblock,
)
from gptme.util.text_encoding import guess_text, is_garbled_utf8

BANK = "Empfänger;Betrag\r\nBäckerei Größenwahn;-7,40 €\r\nCafé Köln;-12,00 €\r\n"


@pytest.mark.parametrize(
    ("data", "codec"),
    [
        (BANK.encode("cp1252"), "cp1252"),
        ("“Quoted” – naïve…\n".encode("cp1252"), "cp1252"),
        ("\x1b[31mfärg\x1b[0m\n".encode("cp1252"), "cp1252"),
        (BANK.encode("utf-16"), "utf-16"),
        (b"\xfe\xff" + BANK.encode("utf-16-be"), "utf-16"),
        ("名前 住所\n".encode("utf-16"), "utf-16"),
        # The last byte could also be the first of a longer UTF-8 character.
        ("Name;Ort\r\nJosé".encode("cp1252"), "cp1252"),
        ("CAFÉ".encode("cp1252"), "cp1252"),
        # A letter and a closing quote can be one character in UTF-8.
        ("Er schrieb „Gruß“ und ‚Spaß‘ – mehr nicht.\n".encode("cp1252"), "cp1252"),
        ("«\u00a0C’est mangé\u00a0», dit Zoé…\n".encode("cp1252"), "cp1252"),
        ("„GROß“\n".encode("cp1252"), "cp1252"),
        ("Il dit « oui » au “GRAND CAFÉ”.\n".encode("cp1252"), "cp1252"),
        ("Il dit «\u00a0CAFÉ\u00a0».\n".encode("cp1252"), "cp1252"),
        ("Ouvert en «\u00a0ÉTÉ\u00a0» seulement\n".encode("cp1252"), "cp1252"),
        ("Il dit “CAFÉ…” et sort.\n".encode("cp1252"), "cp1252"),
        ("Notiz;«\u00a0mangé\u00a0»\r\n".encode("cp1252"), "cp1252"),
        ("12,Paris,«\u00a0été\u00a0»,3\r\n".encode("cp1252"), "cp1252"),
        ('"«\u00a0c’est mangé\u00a0», dit-il"\r\n'.encode("cp1252"), "cp1252"),
        ("«\u00a02 cafés, un thé\u00a0»\r\n".encode("cp1252"), "cp1252"),
        ("Elle a dit «\u00a0c’est mangé\u00a0» hier.\n".encode("cp1252"), "cp1252"),
        # Quotations in quotations.
        *(
            (f"Au marché : {line}\n".encode("cp1252"), "cp1252")
            for line in (
                "«\u00a0Il a crié “GRAND CAFÉ” cet été\u00a0»",
                "«\u00a0“CAFÉ” cet été\u00a0»",
                "«\u00a0“CAFÉ” dit-il\u00a0»",
                "«\u00a0C’est “été”\u00a0!\u00a0»",
                "«\u00a0Il dit “été”\u00a0»",
                "«Il dit “été”»",
                "«\u00a0Un “café…”, un “thé…” et ‹\u00a0l’été\u00a0›, au marché\u00a0»",
            )
        ),
    ],
)
def test_reads_text_in_another_encoding(data: bytes, codec: str) -> None:
    guessed = guess_text(data)
    assert guessed == (data.decode(codec), codec)


@pytest.mark.parametrize(
    "data",
    [
        pytest.param(b"\x89PNG\r\n\x1a\n\x00\xe4", id="png"),
        pytest.param(b"\xff\xfe\x80\x81" * 100, id="binary-that-starts-like-utf16"),
        pytest.param(b"wanted\n\xff\n", id="stray-ff"),
        pytest.param("Größe: 5 µm, Käse\n".encode() + b"\xe4\n", id="damaged-utf8"),
        pytest.param(
            "José → ok\n".encode() + b"caf\xe9\nna\xefve\nr\xe9sum\xe9\n" * 9,
            id="one-utf8-line-among-many-others",
        ),
        pytest.param("notes”".encode()[:-1], id="utf8-cut-in-a-character"),
        pytest.param("notes é".encode()[:-1], id="utf8-cut-after-one-byte"),
        pytest.param(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n1 0 obj\n", id="pdf"),
        pytest.param("Получатель платежа\n".encode("cp1251"), id="russian"),
        pytest.param("受取人の名前\n".encode("cp932"), id="japanese"),
        pytest.param(b"caf\xe9 \x81\n", id="byte-windows-1252-does-not-have"),
        pytest.param(os.urandom(4096) + b"\x00\x01\xff", id="random"),
    ],
)
def test_leaves_everything_else_alone(data: bytes) -> None:
    assert guess_text(data) is None


def test_looks_through_deeply_nested_quotations_only_a_few_times(monkeypatch) -> None:
    passes = 0

    class Counting:
        def subn(self, *args):
            nonlocal passes
            passes += 1
            return quotation.subn(*args)

    quotation = text_encoding._QUOTATION
    monkeypatch.setattr(text_encoding, "_QUOTATION", Counting())

    line = "«oui (“oui (" * 100 + "oui" + " café…” café\u00a0»" * 100
    guess_text(line.encode("cp1252"))

    assert 1 < passes < 10


@pytest.mark.parametrize(
    "word",
    [
        "«\u00a0été\u00a0»",
        "sœur",
        "Constanța",
        "Nguyễn",
        "SƠN",
        "są",
        "привет",
        # Directly after a capital, where Windows-1252 has "É’" and the like.
        "SŒUR",
        "SĄ",
        "Są",
        "AБ",
        "VΔ",
        "Aב",
        "Dǒng",
        "LǓ",
        "Oț",
        "Kɔfi",
        "Kɔ",
        "X\u0305",  # a Roman number with a line above it
        "XX\u0305",
        "ΑΒΓ",
        "Oʻzbekiston",
        "SKɔ",
        # Chinese and Japanese directly after a small letter, where it has "é »".
        "a充",
        "ok无",
        "ok八",
        "a頻",
    ],
)
def test_one_word_shows_that_a_damaged_file_is_utf8(word: str) -> None:
    # Without the plain words, the file would be refused for having too few of them.
    text = f"Some plain words around {word}\n"
    assert guess_text(text.encode() + b"\xe9\n") is None
    assert guess_text(b"Some plain words around it\n\xe9\n") is not None
    # An opening quote from Windows-1252 can be what damaged it.
    assert guess_text(text.encode() + b"\x93Hi\n") is None
    assert guess_text(b"\x93Hi\r\n" + text.encode()) is None
    assert guess_text(text.encode().rstrip() + b" \x93Hi\n") is None
    assert guess_text(b"\x93Hi\x94 " + text.encode()) is None


def test_an_open_quotation_does_not_hide_vietnamese() -> None:
    line = b"Some plain words \xab\xa0Hi " + "Quốc and more\n".encode()
    assert guess_text(line) is None


def test_a_character_cut_by_the_limit_is_no_error() -> None:
    data = BANK.encode("utf-16")[:-1]
    assert guess_text(data) is None
    assert guess_text(data, complete=False) == (BANK[:-1], "utf-16")


@pytest.mark.parametrize("codec", ["cp1252", "utf-16"])
def test_attached_file_is_shown_with_its_encoding(tmp_path: Path, codec: str) -> None:
    path = tmp_path / "bank.csv"
    path.write_bytes(BANK.encode(codec))
    block = _resource_to_codeblock(str(path), literal_path=True)
    assert block is not None
    assert "Bäckerei Größenwahn;-7,40 €\nCafé" in block
    assert f"encoding='{codec}'" in block
    assert "Binary file" not in block
    # The copy that is attached to the message takes the same way.
    assert _parse_prompt_files(str(path)) == path


@pytest.mark.parametrize(
    ("machine", "codec", "text"),
    [
        ("cp1252", "cp1252", BANK),
        ("ISO-8859-1", "iso8859-1", "Käse\n"),
        ("cp936", "gbk", "name: 名前\n"),
    ],
)
def test_attached_file_in_the_machines_encoding_has_the_note_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, machine: str, codec: str, text: str
) -> None:
    monkeypatch.setattr("locale.getpreferredencoding", lambda _=True: machine)
    path = tmp_path / "bank.csv"
    path.write_bytes(text.encode(codec))
    block = _resource_to_codeblock(str(path), literal_path=True)
    assert block is not None
    assert text.replace("\r\n", "\n") in block
    assert "which is a guess" in block
    assert f"encoding='{codec}'" in block
    path.write_bytes(BANK.encode())
    assert "guess" not in (_resource_to_codeblock(str(path), literal_path=True) or "")


@pytest.mark.parametrize("codec", ["cp1252", "utf-16"])
def test_range_of_a_file_above_the_read_limit(
    tmp_path: Path, codec: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("gptme.tools.read._MAX_READ_BYTES", 1001)
    path = tmp_path / "bank.csv"
    path.write_bytes((BANK * 100).encode(codec))
    lines = {"path": str(path), "start_line": "299", "end_line": "300"}
    content = next(iter(execute_read(None, None, lines))).content
    assert "299\tBäckerei Größenwahn;-7,40 €\n300\tCafé Köln;-12,00 €\n" in content
    assert f"encoding='{codec}'" in content
    assert "Warning" not in content


@pytest.mark.parametrize(
    ("codec", "damage", "name"),
    [
        ("cp1252", b"\x81", "Windows-1252"),
        pytest.param("utf-16", b"\x00\xd8", "UTF-16", id="half-a-pair"),
        pytest.param("utf-16", b"a", "UTF-16", id="half-a-character"),
    ],
)
def test_damage_far_down_in_a_large_file_is_reported(
    tmp_path: Path,
    codec: str,
    damage: bytes,
    name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("gptme.tools.read._MAX_READ_BYTES", 1001)
    path = tmp_path / "bank.csv"
    path.write_bytes((BANK * 100).encode(codec) + damage)
    lines = {"path": str(path), "start_line": "300"}
    content = next(iter(execute_read(None, None, lines))).content
    assert "300\tCafé Köln;-12,00 €\n301\t\N{REPLACEMENT CHARACTER}\n" in content
    assert f"contains invalid {name} bytes" in content


def test_one_damaged_byte_does_not_garble_a_large_utf8_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("gptme.tools.read._MAX_READ_BYTES", 1001)
    path = tmp_path / "app.log"
    path.write_bytes(b"it\x92s\n" + b"plain\n" * 300 + "Café → Köln\n".encode())
    lines = {"path": str(path), "start_line": "301", "end_line": "302"}
    content = next(iter(execute_read(None, None, lines))).content
    assert "301\tplain\n302\tCafé → Köln\n" in content
    assert "guess" not in content

    # The lines before that don't show it, so the guess says what it rests on.
    for start in ("1", "2"):
        lines = {"path": str(path), "start_line": start, "end_line": "300"}
        content = next(iter(execute_read(None, None, lines))).content
        assert "can also be UTF-8 with a few damaged bytes" in content

    # With the damaged byte in the range, the warning names the right encoding.
    path.write_bytes(
        b"plain\n" * 160 + b"it\x92s\n" + b"plain\n" * 10 + "Café → Köln\n".encode()
    )
    lines = {"path": str(path), "start_line": "161", "end_line": "172"}
    content = next(iter(execute_read(None, None, lines))).content
    assert "172\tCafé → Köln\n" in content
    assert "contains invalid UTF-8 bytes" in content


@pytest.mark.parametrize(
    "line",
    [
        "Café",
        "it’s",
        "10 m² für Käse",
        "say “hi”",
        "Zürich",
        "Ölpreis",
        "École",
        "MÜNCHEN",
        "名前",
        "привет",
        "Γειά",
        "שלום",
        "a → b",
        "done ✓",
        "🎉",
    ],
)
def test_a_few_damaged_bytes_do_not_garble_one_letter_far_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, line: str
) -> None:
    monkeypatch.setattr("gptme.tools.read._MAX_READ_BYTES", 1001)
    path = tmp_path / "app.log"
    path.write_bytes(b"it\x92s\n" * 5 + b"plain\n" * 300 + line.encode())
    lines = {"path": str(path), "start_line": "306", "end_line": "306"}
    content = next(iter(execute_read(None, None, lines))).content
    assert f"306\t{line}\n" in content
    assert "guess" not in content


@pytest.mark.parametrize(
    "line",
    [
        "Er rief „Gruß“ und ging.",
        "Maß…",
        "Straße–Köln",
        "mangé\u00a0» dit-il",
        "AMANHÃ—disse",
        "AMANHÃ\u00a0de",
        "CAFÉ’s",
        "«\u00a0À\u00a0» et «\u00a0é\u00a0»",
        "idée…» «été»…",
    ],
)
def test_real_windows_1252_with_pairs_as_in_utf8_stays_as_it_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, line: str
) -> None:
    monkeypatch.setattr("gptme.tools.read._MAX_READ_BYTES", 1001)
    path = tmp_path / "umsatz.csv"
    path.write_bytes(("Empfänger;Käse\n" * 100 + line + "\n").encode("cp1252"))
    lines = {"path": str(path), "start_line": "101", "end_line": "101"}
    content = next(iter(execute_read(None, None, lines))).content
    assert f"101\t{line}\n" in content
    assert "encoding='cp1252'" in content
    assert "invalid" not in content


def test_curly_quotes_count_as_utf8() -> None:
    # The last byte of "”" means nothing in Windows-1252 and is shown as U+FFFD.
    shown = "say “hi”".encode().decode("cp1252", "replace")
    assert is_garbled_utf8(shown, b"it\x92s")


@pytest.mark.parametrize("codec", ["cp1252", "utf-16"])
def test_long_attached_file_keeps_both_notes(
    tmp_path: Path, codec: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("gptme.util.context.CONTENT_SIZE_WARN_THRESHOLD", 1000)
    path = tmp_path / "bank.csv"
    path.write_bytes((BANK * 100).encode(codec))
    block = _resource_to_codeblock(str(path), literal_path=True)
    assert block is not None
    assert "Content truncated to 1,000" in block
    assert f"encoding='{codec}'" in block
    assert len(block) < 1100


@pytest.mark.parametrize("codec", ["cp1252", "utf-16"])
def test_read_tool_shows_the_text_and_takes_no_snapshot(
    tmp_path: Path, codec: str
) -> None:
    path = tmp_path / "bank.csv"
    path.write_bytes(BANK.encode(codec))
    with patch("gptme.tools.notify_file_read") as notify:
        whole = list(execute_read(None, [str(path)], None))[0].content
        lines = {"path": str(path), "start_line": "2", "end_line": "2"}
        part = list(execute_read(None, None, lines))[0].content
    assert "1\tEmpfänger;Betrag\n2\tBäckerei Größenwahn;-7,40 €\n3\tCafé" in whole
    assert "2\tBäckerei Größenwahn;-7,40 €" in part
    assert "Café" not in part
    for content in (whole, part):
        assert f"encoding='{codec}'" in content
    # An edit against this text would write the file back as UTF-8.
    notify.assert_not_called()


@pytest.mark.parametrize("codec", ["utf-8", "cp1252", "utf-16"])
def test_file_over_the_budget_is_skipped_not_truncated(
    tmp_path: Path,
    codec: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("gptme.util.context.CONTENT_SIZE_WARN_THRESHOLD", 1000)
    monkeypatch.setattr("gptme.util.context.INCLUDE_PATHS_MAX_CONTENT", 100)
    path = tmp_path / "bank.json"
    path.write_bytes((BANK * 100).encode(codec))
    with patch("gptme.util.context.logger.warning") as warning:
        sent = _include_paths(Message("user", f"Look at `@{path}`"))
    warnings = str(warning.call_args_list)
    assert "Bäckerei" not in sent.content
    assert not sent.files
    assert "budget reached" in warnings
    assert "truncating" not in warnings


def test_note_survives_just_below_the_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("gptme.util.context.CONTENT_SIZE_WARN_THRESHOLD", 1000)
    path = tmp_path / "bank.csv"
    path.write_bytes(b"\xe9" + b"abc \n" * 199)
    block = _resource_to_codeblock(str(path), literal_path=True)
    assert block is not None
    assert "not save, append or patch.]" in block


def test_read_tool_keeps_good_lines_beside_damaged_ones(tmp_path: Path) -> None:
    path = tmp_path / "mixed.log"
    path.write_bytes("José → ok\n".encode() + b"caf\xe9\n" * 9)
    lines = {"path": str(path), "start_line": "1", "end_line": "1"}
    assert "José → ok" in next(iter(execute_read(None, None, lines))).content


@pytest.mark.parametrize(
    ("data", "expected", "guessed"),
    [
        (BANK.encode("cp1252"), BANK, True),
        (BANK.encode("utf-16"), BANK, False),
        (BANK.encode(), BANK, False),
        ("Käse Öl\n".encode() + b"\xe4\n", "Käse Öl\n\ufffd\n", False),
        # More than one read, with a character across the boundary.
        (b"x" + "ä".encode() * 5000, "x" + "ä" * 5000, False),
    ],
)
def test_piped_text(
    data: bytes,
    expected: str,
    guessed: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "piped"
    source.write_bytes(data)
    with source.open("rb") as f:
        monkeypatch.setattr("sys.stdin", io.TextIOWrapper(f, encoding="utf-8"))
        text = read_stdin(wait=True)
    if guessed:
        text, _, note = text.partition("\n\n[This input is not UTF-8")
        assert "Windows-1252, which is a guess" in note
    assert text == expected
