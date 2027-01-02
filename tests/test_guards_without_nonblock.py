"""The guard reads files on Windows too, where ``os`` has no ``O_NONBLOCK``."""

import os
import subprocess
import sys

import pytest

from gptme.guards.secret_path import _find_secret_path_in_cmd
from gptme.tools.shell_validation import is_allowlisted

COMMANDS = [
    # Reads the .npmrc, to see whether there is a login in it.
    "grep -r registry .",
    # Reads the file that says what to leave out.
    "grep -r --exclude-from=skip registry .",
]
LOGIN = "//registry.npmjs.org/:_authToken=made-up\n"


@pytest.mark.parametrize("command", COMMANDS)
def test_guard_finds_a_login_in_a_file(tmp_path, monkeypatch, command):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "skip").write_text("node_modules\n", encoding="utf-8")
    npmrc = tmp_path / ".npmrc"

    npmrc.write_bytes(b"audit=false\n")
    assert _find_secret_path_in_cmd(command, tmp_path) is None
    assert is_allowlisted(command, cwd=tmp_path)

    # In text mode, Windows stops reading at Ctrl-Z (0x1a).
    for before in (b"", b"audit=false\n", b"audit=false\n\x1a\n"):
        npmrc.write_bytes(before + LOGIN.encode())
        assert _find_secret_path_in_cmd(command, tmp_path)
        assert not is_allowlisted(command, cwd=tmp_path)


def test_guard_reads_utf8_whatever_the_locale(tmp_path, monkeypatch):
    # Windows would read the file as cp1252, and grep prints the line all the same.
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("API_KEY=café-made-up\n", encoding="utf-8")
    assert _find_secret_path_in_cmd("grep -r café .", tmp_path)
    assert not is_allowlisted("grep -r café .", cwd=tmp_path)


@pytest.mark.parametrize(
    ("encoding", "before"),
    [
        ("utf-16", ""),
        ("utf-16-le", ""),
        ("utf-16-be", ""),
        ("utf-32", ""),
        ("utf-16", "# 中文\n"),
        ("utf-16", "中文=1\n"),  # no zero byte among the first letters
    ],
)
def test_guard_does_not_trust_what_it_cannot_read(
    tmp_path, monkeypatch, encoding, before
):
    # Windows PowerShell writes UTF-16, and rg finds words in it.
    monkeypatch.chdir(tmp_path)
    content = f"{before}API_KEY=made-up\n"
    (tmp_path / ".env").write_bytes(content.encode(encoding))
    for command in ("rg --hidden made .", "rg --hidden --null-data made ."):
        assert _find_secret_path_in_cmd(command, tmp_path)
        assert not is_allowlisted(command, cwd=tmp_path)


@pytest.mark.parametrize(
    "command",
    [
        "rg --hidden ^API_KEY .",  # rg drops the mark, so its line starts with API_KEY
        "grep -r ^.API_KEY .",  # to grep, the mark is a character
    ],
)
def test_guard_finds_a_login_after_a_byte_order_mark(tmp_path, monkeypatch, command):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_bytes(b"\xef\xbb\xbfAPI_KEY=made-up\n")
    assert _find_secret_path_in_cmd(command, tmp_path)
    assert not is_allowlisted(command, cwd=tmp_path)


def test_guard_lets_searches_past_a_binary_key_file(tmp_path, monkeypatch):
    # Zero bytes alone don't make it UTF-16. grep prints nothing of such a file.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "app.p12").write_bytes(b"\x30\x82\x0a\x5e\x02\x01\x03\x00\x00" * 50)
    assert _find_secret_path_in_cmd("grep -r TODO .", tmp_path) is None
    assert is_allowlisted("grep -r TODO .", cwd=tmp_path)


@pytest.mark.skipif(sys.platform == "win32", reason="has no named pipes in folders")
@pytest.mark.timeout(20)
def test_guard_does_not_wait_for_a_pipe(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    os.mkfifo(tmp_path / "pipe")
    (tmp_path / ".env").write_text("API_KEY=made-up\n", encoding="utf-8")
    monkeypatch.delattr(os, "O_NONBLOCK")
    writer = os.open(tmp_path / "pipe", os.O_RDWR)
    try:
        command = "grep -r --exclude-from=pipe made ."
        assert _find_secret_path_in_cmd(command, tmp_path)
    finally:
        os.close(writer)
        monkeypatch.undo()


def test_guard_loads_and_reads_without_nonblock(tmp_path):
    """The same on Linux and macOS, with the flag taken away before the import."""
    (tmp_path / ".npmrc").write_text(LOGIN, encoding="utf-8")
    script = f"""
import os
vars(os).pop("O_NONBLOCK", None)
from pathlib import Path
from gptme.guards.secret_path import _find_secret_path_in_cmd
for command in {COMMANDS!r}:
    assert _find_secret_path_in_cmd(command, Path.cwd()), command
"""
    subprocess.run([sys.executable, "-c", script], cwd=tmp_path, check=True, timeout=60)
