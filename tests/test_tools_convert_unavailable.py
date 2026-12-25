"""When nothing can do a conversion, the error says what would."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import pytest

from gptme.tools import convert

if TYPE_CHECKING:
    from pathlib import Path
from types import SimpleNamespace

PNG = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06"


def _bare_system(monkeypatch: pytest.MonkeyPatch) -> None:
    avail = convert.ToolAvailability(
        ffmpeg=False,
        imagemagick=False,
        pdftoppm=False,
        pdftotext=False,
        libreoffice=False,
        tesseract=False,
        python_magic=False,
        python_docx=False,
        pypdf=False,
    )
    monkeypatch.setattr(convert, "_tool_avail", avail)


@pytest.mark.parametrize(
    ("src_name", "dest_name", "needed"),
    [
        ("in.pdf", "out.txt", ["pypdf", "pdftotext"]),
        ("in.pdf", "out.png", ["pdftoppm", "ImageMagick"]),
        ("in.png", "out.jpg", ["FFmpeg", "ImageMagick"]),
        ("in.docx", "out.md", ["python-docx", "LibreOffice"]),
        ("in.mp4", "out.jpg", ["FFmpeg"]),
    ],
)
def test_missing_backend_is_named(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    src_name: str,
    dest_name: str,
    needed: list[str],
) -> None:
    _bare_system(monkeypatch)
    src = tmp_path / src_name
    src.write_bytes(b"data")

    result = convert.convert_file(src, tmp_path / dest_name)

    assert not result.success
    assert result.error is not None
    for name in needed:
        assert name in result.error


@pytest.mark.parametrize("dest_name", ["out.txt", "out.md", "out.csv"])
def test_picture_to_text_points_at_view_image(tmp_path: Path, dest_name: str) -> None:
    src = tmp_path / "scan.png"
    src.write_bytes(PNG)

    result = convert.convert_file(src, tmp_path / dest_name)

    assert not result.success
    assert result.error is not None
    assert "view_image" in result.error
    assert "Install" not in result.error


@pytest.mark.parametrize(
    ("src_name", "dest_name"), [("notes.txt", "out.png"), ("scan.png", "out.pdf")]
)
def test_unsupported_pair_does_not_suggest_installing(
    tmp_path: Path, src_name: str, dest_name: str
) -> None:
    src = tmp_path / src_name
    src.write_bytes(PNG if src_name.endswith(".png") else b"hi")

    result = convert.convert_file(src, tmp_path / dest_name)

    assert not result.success
    assert result.error is not None
    assert "not supported" in result.error
    assert "Install" not in result.error
    assert "view_image" not in result.error


DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


@pytest.mark.parametrize(
    ("src_name", "mime"),
    [
        ("old.doc", "application/msword"),
        ("notes.odt", "application/vnd.oasis.opendocument.text"),
        # python-magic recognizes a .docx without its suffix; python-docx is not used.
        ("upload", DOCX_MIME),
    ],
)
def test_documents_python_docx_cannot_read_need_libreoffice(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, src_name: str, mime: str
) -> None:
    _bare_system(monkeypatch)
    monkeypatch.setattr(convert, "_detect_mime", lambda path: mime)
    src = tmp_path / src_name
    src.write_bytes(b"data")

    result = convert.convert_file(src, tmp_path / "out.txt")

    assert result.error is not None
    assert "Install LibreOffice" in result.error
    assert "python-docx" not in result.error


@pytest.mark.parametrize("magic_package", [False, True])
def test_unknown_file_type_is_not_called_unsupported(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, magic_package: bool
) -> None:
    _bare_system(monkeypatch)
    # The package can be there without the libmagic library: its import fails.
    monkeypatch.setattr(convert.get_availability(), "python_magic", magic_package)
    monkeypatch.setitem(sys.modules, "magic", None)
    src = tmp_path / "upload"
    src.write_bytes(PNG)

    result = convert.convert_file(src, tmp_path / "out.jpg")

    assert result.error is not None
    assert "file extension" in result.error
    assert "python-magic" in result.error
    assert "not supported" not in result.error


@pytest.mark.parametrize("name", ["data.bin", "blob"])
def test_no_extension_advice_when_it_cannot_help(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str
) -> None:
    """The file has an extension, or libmagic read it and did not know it."""
    _bare_system(monkeypatch)
    if name == "blob":
        monkeypatch.setattr(convert.get_availability(), "python_magic", True)
        magic = SimpleNamespace(from_file=lambda *_, **__: "application/octet-stream")
        monkeypatch.setitem(sys.modules, "magic", magic)
    src = tmp_path / name
    src.write_bytes(b"\x00\x01\x02")

    result = convert.convert_file(src, tmp_path / "out.jpg")

    assert result.error is not None
    assert "not supported" in result.error
    assert "python-magic" not in result.error


@pytest.mark.parametrize("vision", [True, False])
def test_instructions_name_view_image_only_with_the_vision_tool(vision):
    from gptme.tools import get_available_tools, tools_loaded_as
    from gptme.tools.convert import tool

    names = {"convert", "vision"} if vision else {"convert"}
    loaded = [t for t in get_available_tools() if t.name in names]
    with tools_loaded_as(loaded):
        prompt = tool.get_tool_prompt(False, "markdown")
    assert "does no OCR" in prompt
    assert ("`view_image`" in prompt) is vision
