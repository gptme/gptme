"""Stored conversation text is read as UTF-8 first, not as the machine locale."""

import locale
from pathlib import Path

from gptme.util.file_storage import read_stored_content, store_file


def test_stored_text_is_read_as_utf8_on_a_non_utf8_locale(tmp_path, monkeypatch):
    # Simulate a locale whose decoder differs from UTF-8: Path.read_text()
    # without an explicit encoding is the bug, not the bytes on disk. The
    # real equivalent is a Chinese/Windows cp936 locale, where '你好' becomes
    # mojibake rather than raising.
    real_read_text = Path.read_text

    def locale_read_text(self, *args, **kwargs):
        if "encoding" not in kwargs:
            raise UnicodeDecodeError("cp936", b"\xe4\xbd\xa0", 0, 1, "simulated locale")
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", locale_read_text)

    source = tmp_path / "note.txt"
    source.write_bytes("你好 café 🚀\nsecond line".encode())
    digest, name = store_file(tmp_path, source)

    assert (
        read_stored_content(tmp_path, digest, source.suffix)
        == "你好 café 🚀\nsecond line"
    )
    assert (tmp_path / "files" / name).read_bytes() == source.read_bytes()


def test_unreadable_stored_bytes_still_return_none(tmp_path, monkeypatch):
    # Keep the existing contract: a file that is not decodable is not served
    # as a half-mangled conversation attachment. Pin the fallback locale,
    # because under cp1252 these bytes decode and the case is not reachable.
    monkeypatch.setattr(locale, "getpreferredencoding", lambda *a, **k: "utf-8")
    (tmp_path / "files").mkdir()
    (tmp_path / "files" / ("0" * 6)).write_bytes(b"\xff" * 8)
    assert read_stored_content(tmp_path, "0" * 6) is None


def test_a_locale_encoded_workspace_file_still_reads_as_text(tmp_path, monkeypatch):
    """The capped reader also serves the user's own prompt/workspace files.

    Preferring UTF-8 must not demote a file that legitimately is in the
    locale encoding to "Binary file" — the reader falls back instead.
    """
    from gptme.util import context

    monkeypatch.setattr(locale, "getpreferredencoding", lambda *a, **k: "cp1252")

    f = tmp_path / "notes.txt"
    f.write_bytes(b"caf\xe9 au lait\n")  # 0xe9 is 'é' in cp1252, invalid UTF-8

    block = context.textfile_as_codeblock(f)
    assert block is not None
    assert "café au lait" in block


def test_stored_attachment_reaches_the_model_as_utf8(tmp_path, monkeypatch):
    """The production path is embed_attached_file_content(), which uses the capped reader."""
    from pathlib import Path
    from types import SimpleNamespace

    from gptme.message import Message
    from gptme.util.context import embed_attached_file_content
    from gptme.util.file_storage import store_file

    logdir = tmp_path / "log"
    source = tmp_path / "note.txt"
    source.write_bytes("你好 café 🚀".encode())
    file_hash, _ = store_file(logdir, source)
    # Make a fallback read observably wrong, so the test proves the stored
    # snapshot is the one that reached the message.
    source.write_bytes(b"fallback")

    monkeypatch.setattr(
        "gptme.logmanager.LogManager.get_current_log",
        staticmethod(lambda: SimpleNamespace(logdir=logdir)),
    )
    real_open = Path.open

    def locale_open(self, *args, **kwargs):
        # A non-UTF-8 locale is what Path.open() without an encoding would use.
        if "encoding" not in kwargs:
            raise UnicodeDecodeError("cp936", b"\xe4\xbd\xa0", 0, 1, "simulated locale")
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", locale_open)

    msg = embed_attached_file_content(
        Message(
            "user", "see file", files=[source], file_hashes={str(source): file_hash}
        )
    )
    assert "你好 café 🚀" in msg.content
    assert "fallback" not in msg.content
