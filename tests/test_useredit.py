"""Exercise the editor adapter with real, non-interactive subprocesses."""

import shlex
import sys
from pathlib import Path

import pytest

from gptme.util.useredit import edit_text_with_editor


def test_editor_command_arguments(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    script = tmp_path / "editor with spaces.py"
    recorded_path = tmp_path / "edited-path.txt"
    replacement = "after ; $(not-a-shell-command)"
    script.write_text(
        "import pathlib, sys\n"
        "path = pathlib.Path(sys.argv[3])\n"
        "pathlib.Path(sys.argv[1]).write_text(str(path))\n"
        "path.write_text(sys.argv[2])\n"
    )
    monkeypatch.setenv(
        "EDITOR",
        shlex.join([sys.executable, str(script), str(recorded_path), replacement]),
    )

    assert edit_text_with_editor("before", "toml") == replacement
    temporary_file = Path(recorded_path.read_text())
    assert temporary_file.suffix == ".toml"
    assert not temporary_file.exists()


def test_editor_failure_cleans_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    script = tmp_path / "failing editor.py"
    recorded_path = tmp_path / "edited-path.txt"
    script.write_text(
        "import pathlib, sys\n"
        "pathlib.Path(sys.argv[1]).write_text(sys.argv[2])\n"
        "sys.exit(3)\n"
    )
    monkeypatch.setenv(
        "EDITOR", shlex.join([sys.executable, str(script), str(recorded_path)])
    )

    with pytest.raises(RuntimeError, match="non-zero exit code: 3"):
        edit_text_with_editor("before")
    assert not Path(recorded_path.read_text()).exists()


def test_editor_without_arguments(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("EDITOR", shlex.quote(sys.executable))
    initial_text = "# Valid Python that leaves the file unchanged\n"
    assert edit_text_with_editor(initial_text) == initial_text


def test_editor_windows_path_not_mangled(monkeypatch: pytest.MonkeyPatch):
    # POSIX-mode shlex treats backslashes as escapes and would mangle
    # C:\tools\edit.exe into C:tooledit.exe; on Windows the path must survive.
    monkeypatch.setattr("gptme.util.useredit.os.name", "nt")
    from gptme.util.useredit import split_command

    assert split_command(r"C:\tools\edit.exe") == [r"C:\tools\edit.exe"]
    assert split_command(r'"C:\tools\edit or something.exe" --wait') == [
        r"C:\tools\edit or something.exe",
        "--wait",
    ]
    assert split_command(r'C:\tools\agent.exe acp "C:\my project"') == [
        r"C:\tools\agent.exe",
        "acp",
        r"C:\my project",
    ]
    assert split_command("code --wait") == ["code", "--wait"]


def test_invalid_editor_quoting_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr("gptme.util.useredit.tempfile.tempdir", str(tmp_path))
    monkeypatch.setenv("EDITOR", "vim '")
    with pytest.raises(ValueError, match="No closing quotation"):
        edit_text_with_editor("before")
    assert list(tmp_path.iterdir()) == []


def test_initial_encoding_failure_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("gptme.util.useredit.tempfile.tempdir", str(tmp_path))
    with pytest.raises(UnicodeEncodeError):
        edit_text_with_editor("unencodable \ud800", "toml")
    assert list(tmp_path.iterdir()) == []


def test_initial_write_failure_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import errno
    import tempfile
    from unittest.mock import Mock

    # Write and flush a real partial file before simulating a full disk.
    temporary = tempfile.NamedTemporaryFile(
        encoding="utf-8", mode="w", delete=False, dir=tmp_path
    )

    def failing_write(text: str) -> None:
        temporary.file.write(text[:4])
        temporary.file.flush()
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(temporary, "write", failing_write)
    monkeypatch.setattr(
        "gptme.util.useredit.tempfile.NamedTemporaryFile",
        Mock(return_value=temporary),
    )
    with pytest.raises(OSError, match="No space left on device"):
        edit_text_with_editor("conversation content")
    assert temporary.closed
    assert list(tmp_path.iterdir()) == []


def test_editor_preserves_trailing_content_cr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EDITOR", shlex.quote(sys.executable))
    initial_text = "# Still a comment\r\n# another line\n"

    assert edit_text_with_editor(initial_text) == initial_text


def test_editor_saved_bom_is_stripped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """An editor that saves UTF-8 with a BOM must not leak U+FEFF into the text."""
    script = tmp_path / "bom editor.py"
    script.write_text(
        "import pathlib, sys\n"
        "pathlib.Path(sys.argv[1]).write_bytes("
        "b'\\xef\\xbb\\xbf' + 'edited \u00e9'.encode())\n"
    )
    monkeypatch.setenv("EDITOR", shlex.join([sys.executable, str(script)]))

    assert edit_text_with_editor("before") == "edited \u00e9"


def test_editor_saved_locale_code_page_is_read_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """An editor configured for the legacy locale code page keeps the edit.

    The temp file is deleted in the finally block, so a decode error here
    would destroy the user's whole edit.
    """
    import locale

    script = tmp_path / "cp1252 editor.py"
    script.write_text(
        "import pathlib, sys\n"
        "pathlib.Path(sys.argv[1]).write_bytes('caf\u00e9'.encode('cp1252'))\n"
    )
    monkeypatch.setenv("EDITOR", shlex.join([sys.executable, str(script)]))
    monkeypatch.setattr(
        locale, "getpreferredencoding", lambda do_setlocale=True: "cp1252"
    )

    assert edit_text_with_editor("before") == "caf\u00e9"


def test_non_utf8_editor_output_keeps_edit_on_utf8_locale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A UTF-8 locale must not delete the user's edit when the editor saves latin-1.

    The utf-8-sig read fails on b"caf\\xe9"; the locale fallback then decodes with
    UTF-8 too, so it failed again, and the finally block removed the temp file.
    Refuse to return corrupted text and retain the original bytes for recovery.
    """
    from gptme.util import useredit

    script = tmp_path / "latin1 editor.py"
    monkeypatch.setenv("EDITOR", shlex.join([sys.executable, str(script)]))
    monkeypatch.setattr(
        useredit.locale, "getpreferredencoding", lambda *a, **k: "utf-8"
    )

    recorded = tmp_path / "edited-path.txt"
    script.write_text(
        "import pathlib, sys\n"
        "pathlib.Path(sys.argv[1]).write_bytes(b'caf\\xe9')\n"
        f"pathlib.Path({str(recorded)!r}).write_text(sys.argv[1])\n"
    )
    try:
        with pytest.raises(RuntimeError, match="preserved") as exc:
            edit_text_with_editor("before")
        preserved = Path(recorded.read_text())
        assert str(preserved) in str(exc.value)
        assert preserved.read_bytes() == b"caf\xe9"
    finally:
        if recorded.exists():
            Path(recorded.read_text()).unlink(missing_ok=True)


@pytest.mark.parametrize("editor_value", ["", "   "])
def test_empty_or_whitespace_editor_falls_back_to_nano(
    monkeypatch: pytest.MonkeyPatch, editor_value: str
) -> None:
    """An empty or whitespace-only $EDITOR must fall back to nano instead of executing the temp file."""
    import subprocess
    from unittest.mock import Mock

    monkeypatch.setenv("EDITOR", editor_value)
    mock_run = Mock(return_value=subprocess.CompletedProcess([], 0))
    monkeypatch.setattr("gptme.util.useredit.subprocess.run", mock_run)

    assert edit_text_with_editor("before") == "before"
    command = mock_run.call_args.args[0]
    assert command[0] == "nano"
    assert len(command) == 2
