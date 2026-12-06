"""Stored conversation text is UTF-8, not whatever the machine locale says."""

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


def test_unreadable_stored_bytes_still_return_none(tmp_path):
    # Keep the existing contract: a file that is not decodable is not served
    # as a half-mangled conversation attachment.
    (tmp_path / "files").mkdir()
    (tmp_path / "files" / ("0" * 6)).write_bytes(b"\xff" * 8)
    assert read_stored_content(tmp_path, "0" * 6) is None
