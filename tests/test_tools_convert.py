"""Tests for gptme.tools.convert."""

from __future__ import annotations

import os
import shutil
import socket
import stat
import subprocess
import sys
import zipfile
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, patch

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

from gptme.tools.base import ToolSpec
from gptme.tools.convert import (
    ConversionResult,
    Converter,
    DocumentToTextConverter,
    ImageConverter,
    PDFToImageConverter,
    PDFToTextConverter,
    ToolAvailability,
    VideoThumbnailConverter,
    _arg,
    _im_first_frame,
    _para_to_md,
    convert_file,
    find_converter,
)
from gptme.util.documents import DocumentError, DocxParagraph

# ---------------------------------------------------------------------------
# Packaging
# ---------------------------------------------------------------------------


def test_console_script_is_registered():
    """The installed package must expose the conversion CLI."""
    pyproject = tomllib.loads(
        (Path(__file__).parents[1] / "pyproject.toml").read_text()
    )
    assert pyproject["project"]["scripts"]["gptme-convert"] == (
        "gptme.tools.convert:main"
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def avail_all():
    """ToolAvailability with everything available."""
    return ToolAvailability(
        ffmpeg=True,
        imagemagick=True,
        pdftoppm=True,
        pdftotext=True,
        libreoffice=True,
        tesseract=True,
        python_magic=False,  # tested separately
        pypdf=True,
    )


@pytest.fixture
def avail_none():
    """ToolAvailability with nothing available."""
    return ToolAvailability(
        ffmpeg=False,
        imagemagick=False,
        pdftoppm=False,
        pdftotext=False,
        libreoffice=False,
        tesseract=False,
        python_magic=False,
        pypdf=False,
    )


@pytest.fixture
def avail_ffmpeg_only():
    return ToolAvailability(
        ffmpeg=True,
        imagemagick=False,
        pdftoppm=False,
        pdftotext=False,
        libreoffice=False,
        tesseract=False,
        python_magic=False,
        pypdf=False,
    )


@pytest.fixture
def avail_imagemagick_only():
    return ToolAvailability(
        ffmpeg=False,
        imagemagick=True,
        pdftoppm=False,
        pdftotext=False,
        libreoffice=False,
        tesseract=False,
        python_magic=False,
        pypdf=False,
    )


# ---------------------------------------------------------------------------
# Utility helpers (_arg, _im_first_frame, _para_to_md)
# ---------------------------------------------------------------------------


def test_im_first_frame_stages_bracketed_paths(tmp_path):
    """A bracketed path is exposed under a plain name: ImageMagick 7 does not
    honour backslash-escaped brackets, so escaping cannot keep ``foo[0].pdf``
    from being read as ``foo.pdf`` plus a frame selector."""
    p = tmp_path / "foo[0].pdf"
    p.write_bytes(b"%PDF-1.4")
    with _im_first_frame(p) as (source, directory):
        assert directory is not None
        assert source.endswith("[0]")
        assert "[" not in source.removesuffix("[0]")
        assert "]" not in source.removesuffix("[0]")
        staged = Path(directory) / source.removesuffix("[0]")
        assert staged.suffix == ".pdf"
        assert staged.read_bytes() == b"%PDF-1.4"
    assert not staged.exists(), "the staged alias is temporary"
    assert p.exists(), "cleanup must not touch the original"


@pytest.mark.parametrize("raise_in_context", [False, True])
def test_im_first_frame_copy_fallback(tmp_path: Path, raise_in_context: bool) -> None:
    """Without symlink privileges, copy the source and clean up on either exit."""
    p = tmp_path / "foo[0].pdf"
    content = b"%PDF-1.4"
    p.write_bytes(content)

    with (
        patch.object(
            Path, "symlink_to", side_effect=OSError("no symlink privilege")
        ) as symlink,
        ExitStack() as stack,
    ):
        if raise_in_context:
            stack.enter_context(pytest.raises(RuntimeError, match="conversion failed"))
        with _im_first_frame(p) as (source, directory):
            symlink.assert_called_once_with(p.absolute())
            assert directory is not None
            assert source.endswith("[0]")
            assert "[" not in source.removesuffix("[0]")
            assert "]" not in source.removesuffix("[0]")
            staged = Path(directory) / source.removesuffix("[0]")
            assert staged.suffix == ".pdf"
            assert not staged.is_symlink()
            assert staged.read_bytes() == content
            if raise_in_context:
                raise RuntimeError("conversion failed")

    assert not staged.exists(), "the copied source is temporary"
    assert not staged.parent.exists(), "cleanup must remove the staging directory"
    assert p.read_bytes() == content, "cleanup must preserve the original bytes"


@pytest.mark.parametrize("name", ["scan%d.pdf", "scan.p%df"])
def test_im_first_frame_stages_percent_paths(tmp_path, name):
    """With a ``[0]`` selector, ImageMagick expands ``%d`` as a scene pattern:
    ``scan%d.pdf[0]`` reads ``scan0.pdf``. Stage the source under a plain name,
    including when the ``%`` sits in the extension."""
    p = tmp_path / name
    p.write_bytes(b"%PDF-1.4")
    with _im_first_frame(p) as (source, directory):
        assert directory is not None
        assert source.endswith("[0]")
        assert "%" not in source
        staged = Path(directory) / source.removesuffix("[0]")
        assert staged.suffix == ".pdf"
        assert staged.read_bytes() == b"%PDF-1.4"
    assert not staged.exists(), "the staged alias is temporary"
    assert p.exists(), "cleanup must not touch the original"


def test_real_imagemagick_percent_source_reads_named_file(
    tmp_path, monkeypatch, avail_none
):
    """A percent-bearing source converts that file, not a ``%d``-expanded neighbour."""
    image_module = pytest.importorskip("PIL.Image")
    if not shutil.which("convert"):
        pytest.skip("convert not installed")
    avail_none.imagemagick = True
    monkeypatch.setattr("gptme.tools.convert.get_availability", lambda: avail_none)
    src = tmp_path / "img%d.png"
    image_module.new("RGB", (20, 10), "red").save(src)
    # Decoy that ImageMagick reads if it expands the scene pattern.
    image_module.new("RGB", (50, 50), "blue").save(tmp_path / "img0.png")
    dest = tmp_path / "out.jpg"

    result = convert_file(src, dest)

    assert result.success, result.error
    assert result.converter_used == "imagemagick"
    with image_module.open(dest) as output:
        assert output.size == (20, 10)


def test_im_first_frame_plain_path_unchanged(tmp_path):
    """A path with no brackets is passed through (modulo dash prefix guard)."""
    p = tmp_path / "plain.pdf"
    with _im_first_frame(p) as (source, directory):
        assert source == f"{_arg(p)}[0]"
        assert directory is None


def _para(text: str, **kwargs) -> DocxParagraph:
    return DocxParagraph([(text, False, False)], **kwargs)


def test_para_to_md_heading1():
    assert _para_to_md(_para("Title", heading=1)) == "# Title"


def test_para_to_md_heading2():
    assert _para_to_md(_para("Sub", heading=2)) == "## Sub"


def test_para_to_md_heading3():
    assert _para_to_md(_para("Sub-sub", heading=3)) == r"### Sub\-sub"


def test_para_to_md_list():
    assert _para_to_md(_para("Item", is_list=True)) == "- Item"


def test_para_to_md_bold_run():
    para = DocxParagraph([("bold text", True, False)])
    assert _para_to_md(para) == "**bold text**"


def test_para_to_md_italic_run():
    para = DocxParagraph([("italic text", False, True)])
    assert _para_to_md(para) == "*italic text*"


def test_para_to_md_empty_para():
    assert _para_to_md(_para("")) == ""


def test_para_to_md_normal_plain():
    assert _para_to_md(_para("Just text")) == "Just text"


# ---------------------------------------------------------------------------
# ToolAvailability tests
# ---------------------------------------------------------------------------


def test_tool_availability_report_contains_marks():
    avail = ToolAvailability(ffmpeg=True, imagemagick=False)
    report = avail.report()
    assert "✓" in report
    assert "⚠" in report


def test_tool_availability_defaults_are_bool():
    avail = ToolAvailability()
    assert isinstance(avail.ffmpeg, bool)
    assert isinstance(avail.imagemagick, bool)


# ---------------------------------------------------------------------------
# PDFToImageConverter
# ---------------------------------------------------------------------------


class TestPDFToImageConverter:
    conv = PDFToImageConverter()

    def test_is_available_with_pdftoppm(self, avail_all):
        assert self.conv.is_available(avail_all)

    def test_is_available_with_imagemagick(self, avail_imagemagick_only):
        assert self.conv.is_available(avail_imagemagick_only)

    def test_not_available_when_nothing(self, avail_none):
        assert not self.conv.is_available(avail_none)

    def test_can_handle_pdf_to_png(self):
        assert self.conv.can_handle("application/pdf", "png")

    def test_can_handle_pdf_to_jpg(self):
        assert self.conv.can_handle("application/pdf", "jpg")

    def test_cannot_handle_image_to_png(self):
        assert not self.conv.can_handle("image/png", "png")

    def test_error_result_when_no_tools(self, avail_none, tmp_path):
        src = tmp_path / "doc.pdf"
        src.write_bytes(b"%PDF-1.4")  # minimal fake PDF
        dest = tmp_path / "out.png"
        with patch("gptme.tools.convert.get_availability", return_value=avail_none):
            result = self.conv.convert(src, dest)
        assert not result.success
        assert result.error is not None
        assert "converter" in result.error.lower()

    def test_uses_pdftoppm_when_available(self, avail_all, tmp_path):
        src = tmp_path / "doc.pdf"
        src.write_bytes(b"%PDF-1.4")
        dest = tmp_path / "out.png"

        def fake_run(cmd, **kwargs):
            if "pdftoppm" in cmd:
                # Create fake output file
                out_prefix = Path(cmd[-1])
                (out_prefix.parent / f"{out_prefix.name}-1.png").write_bytes(b"\x89PNG")
                return MagicMock(returncode=0, stderr=b"")
            return MagicMock(returncode=1, stderr=b"fail")

        with (
            patch("gptme.tools.convert.get_availability", return_value=avail_all),
            patch("subprocess.run", side_effect=fake_run),
        ):
            result = self.conv.convert(src, dest)
        assert result.success
        assert result.converter_used == "pdftoppm"

    @pytest.mark.parametrize(
        ("quality", "dpi"), [("low", 72), ("medium", 150), ("high", 300)]
    )
    @pytest.mark.parametrize("extension", ["png", "jpg", "jpeg"])
    def test_bounds_poppler_to_first_page(
        self,
        avail_all: ToolAvailability,
        tmp_path: Path,
        quality: str,
        dpi: int,
        extension: str,
    ) -> None:
        src = tmp_path / "input [12] pages.pdf"
        original = b"%PDF-1.4"
        src.write_bytes(original)
        dest = tmp_path / f"output [first].{extension}"

        def fake_run(cmd, **kwargs):
            assert cmd[0] == "pdftoppm"  # No metadata renderer/tool is required.
            assert "-f" in cmd and "-l" in cmd
            assert cmd[cmd.index("-f") + 1] == "1"
            assert cmd[cmd.index("-l") + 1] == "1"
            assert cmd[cmd.index("-r") + 1] == str(dpi)
            assert cmd[1] == ("-png" if extension == "png" else "-jpeg")
            assert cmd[-2] == str(src)
            prefix = Path(cmd[-1])
            output_ext = "png" if extension == "png" else "jpg"
            Path(f"{prefix}-01.{output_ext}").write_bytes(b"first page")
            return MagicMock(returncode=0, stderr=b"")

        with (
            patch("gptme.tools.convert.get_availability", return_value=avail_all),
            patch("subprocess.run", side_effect=fake_run) as run,
        ):
            result = self.conv.convert(src, dest, quality=quality)
        assert result.success
        assert result.output_path == dest
        assert dest.read_bytes() == b"first page"
        assert src.read_bytes() == original
        assert result.lossy == (extension != "png")
        assert result.warnings == ["PDF-to-image conversion saves only the first page"]
        run.assert_called_once()

    def test_falls_back_to_imagemagick_on_pdftoppm_failure(self, avail_all, tmp_path):
        src = tmp_path / "doc.pdf"
        src.write_bytes(b"%PDF-1.4")
        dest = tmp_path / "out.png"
        dest.write_bytes(b"\x89PNG")  # pre-create so rename works

        call_count = {"n": 0}

        def fake_run(cmd, **kwargs):
            call_count["n"] += 1
            if "pdftoppm" in cmd:
                return MagicMock(returncode=1, stderr=b"pdftoppm error")
            # Write to the actual backend output argument (now a staging path).
            Path(cmd[-1]).write_bytes(b"\x89PNG")
            return MagicMock(returncode=0, stderr=b"")

        with (
            patch("gptme.tools.convert.get_availability", return_value=avail_all),
            patch("subprocess.run", side_effect=fake_run),
        ):
            result = self.conv.convert(src, dest)
        assert result.success
        assert result.converter_used == "imagemagick"
        assert call_count["n"] == 2
        assert result.warnings == [
            "pdftoppm failed; falling back to ImageMagick",
            "PDF-to-image conversion saves only the first page",
        ]

    @pytest.mark.parametrize("poppler", [False, True])
    def test_missing_poppler_output_falls_back(
        self, avail_all: ToolAvailability, tmp_path: Path, poppler: bool
    ) -> None:
        """A successful exit without an image must not publish a false success."""
        src = tmp_path / "doc.pdf"
        src.write_bytes(b"%PDF-1.4")
        dest = tmp_path / "out.jpeg"
        avail_all.pdftoppm = poppler
        commands: list[list[str]] = []

        def fake_run(cmd: list[str], **kwargs: Any) -> MagicMock:
            commands.append(cmd)
            if cmd[0] == "convert":
                assert cmd[-2] == f"{src}[0]"
                Path(cmd[-1]).write_bytes(b"first page jpeg")
            return MagicMock(returncode=0, stderr=b"")

        with (
            patch("gptme.tools.convert.get_availability", return_value=avail_all),
            patch("subprocess.run", side_effect=fake_run),
        ):
            result = self.conv.convert(src, dest)
        assert result.success
        assert result.converter_used == "imagemagick"
        assert result.lossy
        assert dest.read_bytes() == b"first page jpeg"
        assert [cmd[0] for cmd in commands] == (
            ["pdftoppm", "convert"] if poppler else ["convert"]
        )
        assert (
            result.warnings[-1] == "PDF-to-image conversion saves only the first page"
        )

    def test_rejects_existing_directory_as_dest(self, avail_all, tmp_path):
        """shutil.move silently moves the file INTO a directory; guard must catch this."""
        src = tmp_path / "doc.pdf"
        src.write_bytes(b"%PDF-1.4")
        dest_dir = tmp_path / "output_dir"
        dest_dir.mkdir()
        with patch("gptme.tools.convert.get_availability", return_value=avail_all):
            result = self.conv.convert(src, dest_dir)
        assert not result.success
        assert result.error is not None
        assert "directory" in result.error.lower()

    def test_non_utf8_stderr_does_not_raise(self, avail_all, tmp_path):
        """Converter subprocess stderr with non-UTF-8 bytes must not raise UnicodeDecodeError.

        Regression: a malformed PDF made the ImageMagick fallback call
        ``result.stderr.decode()`` (strict), which crashed with an uncaught
        ``UnicodeDecodeError`` traceback when the converter emitted a byte that
        is not valid UTF-8. Every ``.decode()`` on converter output now uses
        ``errors="replace"`` so the failure surfaces as a clean ConversionResult
        instead of a raw traceback.
        """
        src = tmp_path / "doc.pdf"
        src.write_bytes(b"%PDF-1.4 garbage")
        dest = tmp_path / "out.png"

        def fake_run(cmd, **kwargs):
            if "pdftoppm" in cmd:
                # Non-UTF-8 byte in stderr, matching real poppler output on
                # malformed input (e.g. a stray 0xf7).
                return MagicMock(returncode=1, stderr=b"\xf7\xf7 invalid")
            # ImageMagick fallback: also non-UTF-8 stderr on failure
            return MagicMock(returncode=1, stderr=b"convert: \xf7\xf7 error")

        with (
            patch("gptme.tools.convert.get_availability", return_value=avail_all),
            patch("subprocess.run", side_effect=fake_run),
        ):
            result = self.conv.convert(src, dest)

        assert not result.success
        assert result.converter_used == "imagemagick"
        # Error decodes with replacement chars, no UnicodeDecodeError raised
        assert result.error is not None
        assert "\ufffd" in result.error


# ---------------------------------------------------------------------------
# ImageConverter
# ---------------------------------------------------------------------------


class TestImageConverter:
    conv = ImageConverter()

    def test_can_handle_image_to_webp(self):
        assert self.conv.can_handle("image/png", "webp")

    def test_can_handle_image_to_jpg(self):
        assert self.conv.can_handle("image/jpeg", "jpg")

    def test_cannot_handle_pdf(self):
        assert not self.conv.can_handle("application/pdf", "png")

    def test_not_available_when_nothing(self, avail_none):
        assert not self.conv.is_available(avail_none)

    def test_is_available_with_ffmpeg(self, avail_ffmpeg_only):
        assert self.conv.is_available(avail_ffmpeg_only)

    def test_is_available_with_imagemagick(self, avail_imagemagick_only):
        assert self.conv.is_available(avail_imagemagick_only)

    def test_ffmpeg_success(self, avail_ffmpeg_only, tmp_path):
        src = tmp_path / "img.png"
        src.write_bytes(b"\x89PNG")
        dest = tmp_path / "out.webp"

        def fake_run(cmd, **kwargs):
            Path(cmd[-1]).write_bytes(b"RIFF")
            return MagicMock(returncode=0, stderr=b"")

        with (
            patch(
                "gptme.tools.convert.get_availability", return_value=avail_ffmpeg_only
            ),
            patch("subprocess.run", side_effect=fake_run),
        ):
            result = self.conv.convert(src, dest)
        assert result.success
        assert result.converter_used == "ffmpeg"
        assert result.lossy  # webp is lossy by default

    def test_png_is_not_lossy(self, avail_ffmpeg_only, tmp_path):
        src = tmp_path / "img.jpg"
        src.write_bytes(b"\xff\xd8\xff")
        dest = tmp_path / "out.png"

        def fake_run(cmd, **kwargs):
            Path(cmd[-1]).write_bytes(b"\x89PNG")
            return MagicMock(returncode=0, stderr=b"")

        with (
            patch(
                "gptme.tools.convert.get_availability", return_value=avail_ffmpeg_only
            ),
            patch("subprocess.run", side_effect=fake_run),
        ):
            result = self.conv.convert(src, dest)
        assert result.success
        assert not result.lossy


# ---------------------------------------------------------------------------
# PDFToTextConverter
# ---------------------------------------------------------------------------


class TestPDFToTextConverter:
    conv = PDFToTextConverter()

    def test_can_handle_pdf_to_txt(self):
        assert self.conv.can_handle("application/pdf", "txt")

    def test_cannot_handle_pdf_to_png(self):
        assert not self.conv.can_handle("application/pdf", "png")

    def test_error_when_nothing_available(self, avail_none, tmp_path):
        src = tmp_path / "doc.pdf"
        src.write_bytes(b"%PDF-1.4")
        dest = tmp_path / "out.txt"
        with patch("gptme.tools.convert.get_availability", return_value=avail_none):
            result = self.conv.convert(src, dest)
        assert not result.success

    def test_rejects_existing_directory_as_dest(self, avail_all, tmp_path):
        src = tmp_path / "doc.pdf"
        src.write_bytes(b"%PDF-1.4")
        dest = tmp_path / "output_dir"
        dest.mkdir()

        with patch("gptme.tools.convert.get_availability", return_value=avail_all):
            result = self.conv.convert(src, dest)

        assert not result.success
        assert result.output_path == dest
        assert result.error is not None
        assert "directory" in result.error.lower()


# ---------------------------------------------------------------------------
# DocumentToTextConverter
# ---------------------------------------------------------------------------


class TestDocumentToTextConverter:
    conv = DocumentToTextConverter()

    def test_can_handle_docx_to_txt(self):
        assert self.conv.can_handle(
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "txt",
        )

    def test_cannot_handle_pdf(self):
        assert not self.conv.can_handle("application/pdf", "txt")

    def test_rejects_existing_directory_as_dest(self, avail_all, tmp_path):
        src = tmp_path / "doc.docx"
        src.write_bytes(b"PK")
        dest = tmp_path / "output_dir"
        dest.mkdir()

        with patch("gptme.tools.convert.get_availability", return_value=avail_all):
            result = self.conv.convert(src, dest)

        assert not result.success
        assert result.output_path == dest
        assert result.error is not None
        assert "directory" in result.error.lower()

    def test_md_dest_produces_markdown_headings(self, avail_all, tmp_path):
        """When dest is .md, python-docx paragraphs with Heading styles must
        produce ``#``/``##`` lines, not bare text."""
        docx = pytest.importorskip("docx")
        src = tmp_path / "doc.docx"
        dest = tmp_path / "out.md"
        document = docx.Document()
        document.add_heading("Introduction", level=1)
        document.add_paragraph("Body text.")
        document.save(src)

        avail_docx_only = ToolAvailability(
            ffmpeg=False,
            imagemagick=False,
            pdftoppm=False,
            pdftotext=False,
            libreoffice=False,
            python_magic=False,
        )

        with patch(
            "gptme.tools.convert.get_availability", return_value=avail_docx_only
        ):
            result = self.conv.convert(src, dest)

        assert result.success, result.error
        content = dest.read_text()
        assert content.startswith("# Introduction"), repr(content)
        assert r"Body text\." in content

    def test_refuses_docx_above_expanded_size_limit(
        self, avail_all, tmp_path, monkeypatch
    ):
        """The expanded package budget is enforced before any backend parses."""
        docx = pytest.importorskip("docx")
        src = tmp_path / "doc.docx"
        dest = tmp_path / "out.txt"
        document = docx.Document()
        document.add_paragraph("Body text.")
        document.save(src)

        # A tiny document with a limit below its declared expanded size: the same
        # shape as a small attachment that expands into a large working set.
        monkeypatch.setattr("gptme.tools.convert.MAX_DOCX_EXPANDED_BYTES", 16)

        with (
            patch("gptme.tools.convert.get_availability", return_value=avail_all),
            patch("gptme.tools.convert.read_docx", side_effect=AssertionError),
        ):
            result = self.conv.convert(src, dest)

        assert not result.success
        assert result.error is not None
        assert "conversion limit" in result.error
        assert not dest.exists()

        # Same file, ordinary limit: converts, so the refusal is the bound and
        # not a broken fixture.
        monkeypatch.setattr(
            "gptme.tools.convert.MAX_DOCX_EXPANDED_BYTES", 16 * 1024 * 1024
        )
        with patch("gptme.tools.convert.get_availability", return_value=avail_all):
            result = self.conv.convert(src, dest)

        assert result.success, result.error
        assert dest.read_text().strip() == "Body text."

    @pytest.mark.parametrize("relocated", [False, True])
    def test_package_budget_covers_relocated_body_and_other_parts(
        self,
        avail_all: ToolAvailability,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        relocated: bool,
    ) -> None:
        """Bound the whole package without assuming where its main part lives."""
        docx = pytest.importorskip("docx")
        src = tmp_path / "doc.docx"
        dest = tmp_path / "out.txt"
        document = docx.Document()
        document.add_paragraph("Relocated body.")
        document.save(src)
        with zipfile.ZipFile(src) as archive:
            members = {info.filename: archive.read(info) for info in archive.infolist()}
        if relocated:
            members["word/large.xml"] = members.pop("word/document.xml")
            for name in ("_rels/.rels", "[Content_Types].xml"):
                members[name] = members[name].replace(b"document.xml", b"large.xml")
            members["word/_rels/large.xml.rels"] = members.pop(
                "word/_rels/document.xml.rels"
            )
        with zipfile.ZipFile(src, "w", zipfile.ZIP_DEFLATED) as archive:
            for name, content in members.items():
                archive.writestr(name, content)

        # Real python-docx follows the changed relationship: this is a valid
        # package, not a malformed archive that the backend would reject.
        assert docx.Document(src).paragraphs[0].text == "Relocated body."
        expanded = sum(map(len, members.values()))
        assert max(map(len, members.values())) < expanded - 1
        monkeypatch.setattr("gptme.tools.convert.MAX_DOCX_EXPANDED_BYTES", expanded - 1)
        with (
            patch("gptme.tools.convert.get_availability", return_value=avail_all),
            patch("gptme.tools.convert.read_docx") as parse,
            patch("gptme.tools.convert.subprocess.run") as run,
        ):
            result = self.conv.convert(src, dest)
        assert not result.success
        assert "conversion limit" in (result.error or "")
        assert not dest.exists()
        parse.assert_not_called()
        run.assert_not_called()

        # Exact-boundary acceptance also proves the fixture still converts.
        monkeypatch.setattr("gptme.tools.convert.MAX_DOCX_EXPANDED_BYTES", expanded)
        with patch("gptme.tools.convert.get_availability", return_value=avail_all):
            result = self.conv.convert(src, dest)
        assert result.success, result.error
        assert dest.read_text().strip() == "Relocated body."

    @pytest.mark.parametrize("suffix", [".bin", ".doc", ""])
    def test_renamed_docx_cannot_bypass_expanded_size_limit(
        self, avail_all, tmp_path, monkeypatch, suffix
    ) -> None:
        src = tmp_path / f"renamed{suffix}"
        with zipfile.ZipFile(src, "w") as archive:
            archive.writestr("word/document.xml", b"x" * 17)
        dest = tmp_path / "out.txt"
        monkeypatch.setattr("gptme.tools.convert.MAX_DOCX_EXPANDED_BYTES", 16)
        with (
            patch("gptme.tools.convert.get_availability", return_value=avail_all),
            patch(
                "gptme.tools.convert._detect_mime",
                return_value="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            ),
            patch("gptme.tools.convert.subprocess.run") as run,
        ):
            result = convert_file(src, dest)
        assert not result.success
        assert result.error is not None
        assert "conversion limit" in result.error
        run.assert_not_called()
        assert not dest.exists()

    @pytest.mark.parametrize("damage", ["version", "filename"])
    def test_malformed_zip_returns_conversion_result(
        self, avail_none, tmp_path, damage
    ) -> None:
        src = tmp_path / "broken.docx"
        with zipfile.ZipFile(src, "w") as archive:
            archive.writestr("x", b"body")
        data = bytearray(src.read_bytes())
        central = data.index(b"PK\x01\x02")
        error: type[Exception]
        if damage == "version":
            # Central directory's version needed to extract exceeds ZIP support.
            data[central + 6 : central + 8] = (255).to_bytes(2, "little")
            error = NotImplementedError
        else:
            # Set the UTF-8 flag, then supply an invalid UTF-8 entry name.
            data[central + 8 : central + 10] = (0x800).to_bytes(2, "little")
            data[central + 46] = 0xFF
            error = UnicodeDecodeError
        src.write_bytes(data)
        with pytest.raises(error), zipfile.ZipFile(src):
            pass
        dest = tmp_path / "out.txt"
        with patch("gptme.tools.convert.get_availability", return_value=avail_none):
            result = self.conv.convert(src, dest)
        assert not result.success
        assert result.error is not None
        assert not dest.exists()

    def test_expanded_size_check_ignores_non_docx_archives(self, tmp_path):
        """Malformed or non-DOCX inputs fall through to the backends' own errors."""
        from gptme.tools.convert import _docx_expanded_size_error

        src = tmp_path / "broken.docx"
        src.write_bytes(b"PK")
        assert _docx_expanded_size_error(src) is None


# ---------------------------------------------------------------------------
# VideoThumbnailConverter
# ---------------------------------------------------------------------------


class TestVideoThumbnailConverter:
    conv = VideoThumbnailConverter()

    def test_can_handle_mp4_to_jpg(self):
        assert self.conv.can_handle("video/mp4", "jpg")

    def test_cannot_handle_image(self):
        assert not self.conv.can_handle("image/png", "jpg")

    def test_error_without_ffmpeg(self, avail_none, tmp_path):
        src = tmp_path / "vid.mp4"
        src.write_bytes(b"\x00\x00\x00\x20ftyp")
        dest = tmp_path / "thumb.jpg"
        with patch("gptme.tools.convert.get_availability", return_value=avail_none):
            result = self.conv.convert(src, dest)
        assert not result.success
        assert result.error is not None
        assert "FFmpeg" in result.error


# ---------------------------------------------------------------------------
# find_converter / convert_file (integration-style)
# ---------------------------------------------------------------------------


def test_find_converter_pdf_to_png(avail_all, tmp_path):
    src = tmp_path / "doc.pdf"
    src.write_bytes(b"%PDF-1.4")
    with (
        patch("gptme.tools.convert.get_availability", return_value=avail_all),
        patch("gptme.tools.convert._detect_mime", return_value="application/pdf"),
    ):
        conv = find_converter(src, "png", avail_all)
    assert conv is not None
    assert isinstance(conv, PDFToImageConverter)


def test_find_converter_image_to_webp(avail_ffmpeg_only, tmp_path):
    src = tmp_path / "img.png"
    src.write_bytes(b"\x89PNG")
    with (
        patch("gptme.tools.convert.get_availability", return_value=avail_ffmpeg_only),
        patch("gptme.tools.convert._detect_mime", return_value="image/png"),
    ):
        conv = find_converter(src, "webp", avail_ffmpeg_only)
    assert conv is not None
    assert isinstance(conv, ImageConverter)


def test_find_converter_returns_none_for_unknown(avail_none, tmp_path):
    src = tmp_path / "mystery.xyz"
    src.write_bytes(b"garbage")
    with (
        patch("gptme.tools.convert.get_availability", return_value=avail_none),
        patch(
            "gptme.tools.convert._detect_mime", return_value="application/octet-stream"
        ),
    ):
        conv = find_converter(src, "png", avail_none)
    assert conv is None


def test_convert_file_dry_run(avail_all, tmp_path):
    src = tmp_path / "doc.pdf"
    src.write_bytes(b"%PDF-1.4")
    dest = tmp_path / "out.png"
    with (
        patch("gptme.tools.convert.get_availability", return_value=avail_all),
        patch("gptme.tools.convert._detect_mime", return_value="application/pdf"),
    ):
        result = convert_file(src, dest, dry_run=True)
    assert src.read_bytes() == b"%PDF-1.4"
    assert result.success
    assert result.metadata.get("dry_run") is True
    assert not dest.exists()  # dry_run should NOT create the file
    summary = result.summary()
    assert "Dry-run" in summary
    assert "Converted via" not in summary
    assert "no file written" in summary


def test_convert_file_dry_run_rejects_directory_destination(avail_all, tmp_path):
    """Dry-run must fail when dest is an existing directory, matching real conversion."""
    src = tmp_path / "doc.pdf"
    src.write_bytes(b"%PDF-1.4")
    dest = tmp_path / "out.png"
    dest.mkdir()
    with (
        patch("gptme.tools.convert.get_availability", return_value=avail_all),
        patch("gptme.tools.convert._detect_mime", return_value="application/pdf"),
    ):
        result = convert_file(src, dest, dry_run=True)
    assert not result.success
    assert result.error is not None
    assert "directory" in result.error.lower()
    summary = result.summary()
    assert "failed" in summary.lower()
    assert "Dry-run:" not in summary


def test_convert_file_no_converter(avail_none, tmp_path):
    src = tmp_path / "mystery.xyz"
    src.write_bytes(b"garbage")
    dest = tmp_path / "out.png"
    with (
        patch("gptme.tools.convert.get_availability", return_value=avail_none),
        patch(
            "gptme.tools.convert._detect_mime", return_value="application/octet-stream"
        ),
    ):
        result = convert_file(src, dest)
    assert not result.success
    assert result.error


# ---------------------------------------------------------------------------
# ConversionResult.summary()
# ---------------------------------------------------------------------------


def test_conversion_result_summary_success():
    result = ConversionResult(
        success=True,
        output_path=Path("/tmp/out.png"),
        converter_used="pdftoppm",
        warnings=["multi-page PDF"],
    )
    summary = result.summary()
    assert "pdftoppm" in summary
    assert "multi-page" in summary


def test_conversion_result_summary_failure():
    result = ConversionResult(
        success=False,
        output_path=None,
        converter_used="ffmpeg",
        error="Exit code 1",
    )
    summary = result.summary()
    assert "failed" in summary.lower()
    assert "Exit code 1" in summary


def test_conversion_result_summary_dry_run():
    """Dry-run summaries must not claim a conversion completed."""
    result = ConversionResult(
        success=True,
        output_path=Path("/tmp/out.png"),
        converter_used="pdftoppm",
        metadata={"dry_run": True, "src_mime": "application/pdf", "dest_ext": "png"},
    )
    summary = result.summary()
    assert summary.startswith("Dry-run:")
    assert "pdftoppm" in summary
    assert "no file written" in summary
    assert "Converted via" not in summary


def _png_bytes(payload: bytes = b"payload") -> bytes:
    return b"\x89PNG\r\n\x1a\n" + payload


def _alias_destination(tmp_path: Path, src: Path, alias: str) -> Path:
    if alias == "same-path":
        return src
    dest = tmp_path / "alias.jpg"
    if alias == "hardlink":
        try:
            dest.hardlink_to(src)
        except OSError as exc:
            pytest.skip(f"hard links unsupported: {exc}")
        return dest
    try:
        dest.symlink_to(src)
    except OSError as exc:
        pytest.skip(f"symlinks unsupported: {exc}")
    return dest


@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.parametrize("alias", ["same-path", "hardlink", "symlink"])
def test_convert_file_rejects_identity_aliases(avail_all, tmp_path, dry_run, alias):
    """Same path, symlink, and hardlink destinations must not launch a converter."""
    src = tmp_path / "photo.png"
    original = _png_bytes()
    src.write_bytes(original)
    dest = _alias_destination(tmp_path, src, alias)
    with (
        patch("gptme.tools.convert.get_availability", return_value=avail_all),
        patch("gptme.tools.convert._detect_mime", return_value="image/png"),
        patch.object(ImageConverter, "convert") as mock_convert,
    ):
        result = convert_file(src, dest, dry_run=dry_run)
    assert not result.success
    assert result.converter_used == "none"
    assert result.error is not None
    assert "different" in result.error.lower()
    assert src.read_bytes() == original
    assert dest.read_bytes() == original
    mock_convert.assert_not_called()


def test_convert_file_missing_destination_is_not_an_alias(avail_all, tmp_path):
    """A destination that does not exist yet is a new output, not an identity alias."""
    src = tmp_path / "photo.png"
    src.write_bytes(_png_bytes())
    dest = tmp_path / "out.jpg"
    planned = ConversionResult(success=True, output_path=dest, converter_used="ffmpeg")
    with (
        patch("gptme.tools.convert.get_availability", return_value=avail_all),
        patch("gptme.tools.convert._detect_mime", return_value="image/png"),
        patch.object(ImageConverter, "convert", return_value=planned) as mock_convert,
    ):
        dry = convert_file(src, dest, dry_run=True)
        assert dry.success
        assert dry.metadata.get("dry_run") is True
        mock_convert.assert_not_called()
        result = convert_file(src, dest)
    assert result.success
    mock_convert.assert_called_once()


def test_convert_file_distinct_existing_destination_is_converted(avail_all, tmp_path):
    """Overwriting a different existing file is allowed; only inode aliases are rejected."""
    src = tmp_path / "photo.png"
    dest = tmp_path / "out.jpg"
    src.write_bytes(_png_bytes())
    dest.write_bytes(b"old-jpeg")
    planned = ConversionResult(success=True, output_path=dest, converter_used="ffmpeg")
    with (
        patch("gptme.tools.convert.get_availability", return_value=avail_all),
        patch("gptme.tools.convert._detect_mime", return_value="image/png"),
        patch.object(ImageConverter, "convert", return_value=planned) as mock_convert,
    ):
        result = convert_file(src, dest)
    assert result.success
    mock_convert.assert_called_once()


def test_pdftoppm_failure_cleans_partial_artifacts(avail_all, tmp_path):
    """Partial page files from a failed pdftoppm run must be removed before ImageMagick fallback."""
    src = tmp_path / "doc.pdf"
    src.write_bytes(b"%PDF-1.4")
    dest = tmp_path / "out.png"

    partial_artifact: Path | None = None

    def fake_run(cmd, **kwargs):
        nonlocal partial_artifact
        mock = MagicMock()
        if "pdftoppm" in cmd:
            # Simulate pdftoppm writing a partial page file into the tmpdir before failing
            # cmd[-1] is the output prefix (inside a TemporaryDirectory); artifact lives there
            tmp_prefix = Path(cmd[-1])
            partial_artifact = tmp_prefix.parent / f"{tmp_prefix.name}-1.png"
            partial_artifact.write_bytes(b"partial")
            assert partial_artifact.exists()
            mock.returncode = 1
            mock.stderr = b"pdftoppm error"
        else:
            mock.returncode = 1
            mock.stderr = b"imagemagick error"
        return mock

    conv = PDFToImageConverter()
    avail_pdftoppm_only = ToolAvailability(
        pdftoppm=True,
        imagemagick=False,
        ffmpeg=False,
        pdftotext=False,
        libreoffice=False,
        tesseract=False,
        python_magic=False,
        pypdf=False,
    )
    with (
        patch("gptme.tools.convert.get_availability", return_value=avail_pdftoppm_only),
        patch("subprocess.run", side_effect=fake_run),
    ):
        result = conv.convert(src, dest)

    assert partial_artifact is not None
    assert not partial_artifact.exists(), (
        "Temporary pdftoppm artifact was not cleaned up"
    )
    assert not result.success


def test_can_handle_uppercase_extension(avail_all):
    """can_handle must accept uppercase extensions like .JPG and .PNG."""
    conv = ImageConverter()
    assert conv.can_handle("image/png", "JPG")
    assert conv.can_handle("image/jpeg", "PNG")
    assert conv.can_handle("image/png", "WEBP")


def test_convert_file_no_converter_error_message_is_correct(avail_none, tmp_path):
    """Error message must name the real CLI subcommand, not a non-existent flag."""
    src = tmp_path / "photo.heic"
    src.write_bytes(b"HEIF")
    dest = tmp_path / "out.png"
    with (
        patch("gptme.tools.convert.get_availability", return_value=avail_none),
        patch("gptme.tools.convert._detect_mime", return_value="image/heic"),
    ):
        result = convert_file(src, dest)
    assert not result.success
    assert result.error is not None
    # Must name the installed CLI binary, not the python -m invocation
    assert "gptme-convert" in result.error
    # Must not reference the non-existent --check-tools flag
    assert "--check-tools" not in result.error
    assert "check-tools" in result.error


def test_ffmpeg_webp_uses_quality_not_qv(avail_ffmpeg_only, tmp_path):
    """For WebP, ffmpeg must receive -quality (0-100) not -q:v (inverted JPEG scale)."""
    src = tmp_path / "img.png"
    src.write_bytes(b"\x89PNG")
    dest = tmp_path / "out.webp"

    captured_cmd: list[str] = []

    def fake_run(cmd, **kwargs):
        captured_cmd.extend(cmd)
        Path(cmd[-1]).write_bytes(b"RIFF")
        return MagicMock(returncode=0, stderr=b"")

    with (
        patch("gptme.tools.convert.get_availability", return_value=avail_ffmpeg_only),
        patch("subprocess.run", side_effect=fake_run),
    ):
        result = ImageConverter().convert(src, dest, quality="high")

    assert result.success
    assert "-quality" in captured_cmd
    assert "-q:v" not in captured_cmd
    # _arg() already handles dash-prefixed paths via "./" prefix; "--" is not needed.
    assert "--" not in captured_cmd
    assert Path(captured_cmd[-1]).name == dest.name
    assert result.output_path == dest


# ---------------------------------------------------------------------------
# Option-shaped paths (argument injection)
# ---------------------------------------------------------------------------


def test_arg_prefixes_dash_leading_paths():
    """A path starting with '-' must not reach a subprocess as an option."""
    assert _arg(Path("-o")) == "./-o"
    assert _arg(Path("-rf")) == "./-rf"
    # Normal paths pass through untouched
    assert _arg(Path("out.png")) == "out.png"
    assert _arg(Path("/tmp/out.png")) == "/tmp/out.png"
    assert _arg(Path("dir/-o.png")) == "dir/-o.png"


def test_pdftotext_protects_dash_leading_source(avail_all, tmp_path, monkeypatch):
    """pdftotext has no `--` terminator, so the path itself must be de-optioned."""
    monkeypatch.chdir(tmp_path)
    src = tmp_path / "-o"
    src.write_bytes(b"%PDF-1.4")
    dest = tmp_path / "out.txt"
    avail_all.pypdf = False

    captured: list[str] = []

    def fake_run(cmd, **kwargs):
        captured.extend(cmd)
        Path(cmd[-1]).write_bytes(b"text")
        return MagicMock(returncode=0, stderr=b"")

    with (
        patch("gptme.tools.convert.get_availability", return_value=avail_all),
        patch("subprocess.run", side_effect=fake_run),
    ):
        result = PDFToTextConverter().convert(Path("-o"), dest)

    assert result.success
    assert "-o" not in captured
    assert "./-o" in captured


def test_pdftoppm_protects_dash_leading_source(avail_all, tmp_path, monkeypatch):
    """pdftoppm parses a leading-dash filename as a flag unless de-optioned."""
    monkeypatch.chdir(tmp_path)
    src = tmp_path / "-r"
    src.write_bytes(b"%PDF-1.4")
    dest = tmp_path / "out.png"

    captured: list[str] = []

    def fake_run(cmd, **kwargs):
        captured.extend(cmd)
        return MagicMock(returncode=1, stderr=b"boom")

    with (
        patch("gptme.tools.convert.get_availability", return_value=avail_all),
        patch("subprocess.run", side_effect=fake_run),
    ):
        PDFToImageConverter().convert(Path("-r"), dest)

    # "-r" appears as the dpi flag, but never as the source argument
    assert captured.count("-r") == 1
    assert "./-r" in captured


# ---------------------------------------------------------------------------
# Directory destinations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "converter", [ImageConverter, VideoThumbnailConverter], ids=["image", "video"]
)
def test_directory_destination_rejected(converter, avail_ffmpeg_only, tmp_path):
    """Every converter must reject a directory destination, not hand it to a subprocess."""
    src = tmp_path / "in.png"
    src.write_bytes(b"\x89PNG")
    dest = tmp_path / "outdir"
    dest.mkdir()

    with (
        patch("gptme.tools.convert.get_availability", return_value=avail_ffmpeg_only),
        patch("subprocess.run") as run,
    ):
        result = converter().convert(src, dest)

    assert not result.success
    assert "existing directory" in (result.error or "")
    run.assert_not_called()


@pytest.fixture(params=["fifo", "fifo-symlink", "socket"])
def special_destination(
    request: pytest.FixtureRequest, tmp_path: Path
) -> Iterator[tuple[Path, Path]]:
    if os.name != "posix":
        pytest.skip("Disposable FIFOs and Unix sockets require POSIX")
    target = tmp_path / "special.png"
    if request.param == "socket":
        # AF_UNIX has a much shorter path limit than the filesystem. Avoid both
        # pytest's basetemp and a potentially long TMPDIR for the bound address.
        with (
            TemporaryDirectory(prefix="gptme-sock-", dir="/tmp") as directory,
            socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock,
        ):
            target = Path(directory) / "special.png"
            sock.bind(str(target))
            yield target, target
    else:
        os.mkfifo(target)
        if request.param == "fifo-symlink":
            link = tmp_path / "link.png"
            link.symlink_to(target)
            yield link, target
        else:
            yield target, target


@pytest.mark.parametrize("dry_run", [False, True])
def test_router_rejects_special_destination_before_converter(
    special_destination: tuple[Path, Path],
    avail_ffmpeg_only: ToolAvailability,
    tmp_path: Path,
    dry_run: bool,
) -> None:
    dest, target = special_destination
    mode = target.stat().st_mode
    src = tmp_path / "source.png"
    src.write_bytes(b"SYNTHETIC_SOURCE")
    with (
        patch("gptme.tools.convert.get_availability", return_value=avail_ffmpeg_only),
        patch("gptme.tools.convert._detect_mime", return_value="image/png"),
        patch.object(ImageConverter, "convert") as backend,
    ):
        result = convert_file(src, dest, dry_run=dry_run)
    assert not result.success
    assert "regular file" in (result.error or "")
    assert str(dest) in (result.error or "")
    backend.assert_not_called()
    assert target.stat().st_mode == mode
    assert src.read_bytes() == b"SYNTHETIC_SOURCE"


@pytest.mark.parametrize(
    "converter",
    [
        PDFToImageConverter,
        PDFToTextConverter,
        DocumentToTextConverter,
        VideoThumbnailConverter,
        ImageConverter,
    ],
)
def test_converters_reject_special_destination_before_backend(
    converter: type[Converter],
    special_destination: tuple[Path, Path],
    avail_all: ToolAvailability,
    tmp_path: Path,
) -> None:
    dest, target = special_destination
    mode = target.stat().st_mode
    src = tmp_path / "source.docx"
    src.write_bytes(b"SYNTHETIC_SOURCE")
    pypdf = MagicMock()
    # These guards keep even the unsafe original code from opening a FIFO or
    # starting a real backend when running the negative control.
    with (
        patch("gptme.tools.convert.get_availability", return_value=avail_all),
        patch.dict(sys.modules, {"pypdf": pypdf}),
        patch("gptme.tools.convert.read_docx") as read_docx,
        patch("subprocess.run") as run,
        patch.object(Path, "write_text") as write,
    ):
        result = converter().convert(src, dest)
    assert not result.success
    assert "regular file" in (result.error or "")
    run.assert_not_called()
    write.assert_not_called()
    read_docx.assert_not_called()
    pypdf.PdfReader.assert_not_called()
    assert target.stat().st_mode == mode
    assert not stat.S_ISREG(mode)
    assert src.read_bytes() == b"SYNTHETIC_SOURCE"


@pytest.mark.parametrize("destination", ["missing", "regular", "regular-symlink"])
def test_document_conversion_preserves_regular_destinations(
    destination: str, avail_all: ToolAvailability, tmp_path: Path
) -> None:
    docx = pytest.importorskip("docx")
    src = tmp_path / "source.docx"
    document = docx.Document()
    document.add_paragraph("CONVERTED_TEXT")
    document.save(src)
    original_source = src.read_bytes()
    target = tmp_path / "target.txt"
    dest = target
    if destination != "missing":
        target.write_text("OLD_OUTPUT")
    if destination == "regular-symlink":
        dest = tmp_path / "link.txt"
        try:
            dest.symlink_to(target)
        except OSError:
            if os.name == "nt":
                pytest.skip("Creating symlinks requires Windows privileges")
            raise
    with patch("gptme.tools.convert.get_availability", return_value=avail_all):
        plan = convert_file(src, dest, dry_run=True)
        assert plan.success
        assert not target.exists() or target.read_text() == "OLD_OUTPUT"
        result = convert_file(src, dest)
    assert result.success, result.error
    assert target.read_text() == "CONVERTED_TEXT"
    if destination == "regular-symlink":
        assert dest.is_symlink()
    assert src.read_bytes() == original_source


# ---------------------------------------------------------------------------
# Unwritable destinations return a result, never a traceback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dry_run", [False, True])
def test_router_destination_inspection_error_returns_failure(
    avail_ffmpeg_only: ToolAvailability, tmp_path: Path, dry_run: bool
) -> None:
    src = tmp_path / "source.png"
    src.write_bytes(b"SYNTHETIC_SOURCE")
    dest = tmp_path / "restricted" / "out.png"
    original_stat = Path.stat

    def restricted_stat(path: Path, *args: Any, **kwargs: Any) -> os.stat_result:
        if path == dest:
            raise PermissionError("synthetic traversal denied")
        return original_stat(path, *args, **kwargs)

    with (
        patch("gptme.tools.convert.get_availability", return_value=avail_ffmpeg_only),
        patch("gptme.tools.convert._detect_mime", return_value="image/png"),
        patch.object(Path, "stat", restricted_stat),
        patch.object(ImageConverter, "convert") as backend,
    ):
        result = convert_file(src, dest, dry_run=dry_run)

    assert not result.success
    assert str(dest) in (result.error or "")
    assert "synthetic traversal denied" in (result.error or "")
    backend.assert_not_called()
    assert not dest.parent.exists()
    assert src.read_bytes() == b"SYNTHETIC_SOURCE"


def test_pdf_to_text_unwritable_dest_returns_failure(avail_all, tmp_path):
    """An OSError on write must become ConversionResult(success=False), not crash."""
    src = tmp_path / "in.pdf"
    src.write_bytes(b"%PDF-1.4")
    dest = tmp_path / "out.txt"

    reader = MagicMock()
    page = MagicMock()
    page.extract_text.return_value = "hello"
    reader.pages = [page]
    fake_pypdf = MagicMock(PdfReader=MagicMock(return_value=reader))

    with (
        patch("gptme.tools.convert.get_availability", return_value=avail_all),
        patch.dict(sys.modules, {"pypdf": fake_pypdf}),
        patch.object(Path, "write_text", side_effect=OSError("Read-only file system")),
    ):
        result = PDFToTextConverter().convert(src, dest)

    assert not result.success
    assert "Read-only file system" in (result.error or "")


def test_convert_file_unwritable_parent_returns_failure(avail_all, tmp_path):
    """mkdir failure on the output directory is a recoverable conversion error."""
    src = tmp_path / "in.pdf"
    src.write_bytes(b"%PDF-1.4")
    dest = tmp_path / "nested" / "out.png"

    with (
        patch("gptme.tools.convert.get_availability", return_value=avail_all),
        patch("gptme.tools.convert._detect_mime", return_value="application/pdf"),
        patch.object(Path, "mkdir", side_effect=OSError("Permission denied")),
    ):
        result = convert_file(src, dest)

    assert not result.success
    assert "Permission denied" in (result.error or "")


def test_pdftoppm_toctou_dest_becomes_directory(tmp_path):
    """shutil.move into a directory-at-dest must return failure, not success with a wrong path.

    TOCTOU scenario: dest passes the is_dir() check, pdftoppm runs, then a
    concurrent process creates a directory at dest before shutil.move runs.
    shutil.move then places the file *inside* dest (not at dest), and
    dest.is_file() returns False — the converter must detect this and fail.
    """
    import shutil as _shutil

    real_move = _shutil.move  # capture before patch replaces the attribute

    src = tmp_path / "doc.pdf"
    src.write_bytes(b"%PDF-1.4")
    dest = tmp_path / "out.png"

    avail_pdftoppm_only = ToolAvailability(
        pdftoppm=True,
        imagemagick=False,
        ffmpeg=False,
        pdftotext=False,
        libreoffice=False,
        tesseract=False,
        python_magic=False,
        pypdf=False,
    )

    def fake_run(cmd, **kwargs):
        mock = MagicMock()
        if "pdftoppm" in cmd:
            # Write a real output file into the temp prefix dir
            tmp_prefix = Path(cmd[-1])
            out_file = tmp_prefix.parent / f"{tmp_prefix.name}-1.png"
            out_file.write_bytes(b"\x89PNG\r\n")
            mock.returncode = 0
            mock.stderr = b""
        return mock

    def move_via_dir(src_str, dst, **kwargs):
        # Simulate another process creating dest as a directory just before the move
        dst_path = Path(dst)
        dst_path.mkdir(exist_ok=True)
        return real_move(src_str, dst_path)

    conv = PDFToImageConverter()
    with (
        patch("gptme.tools.convert.get_availability", return_value=avail_pdftoppm_only),
        patch("subprocess.run", side_effect=fake_run),
        patch("gptme.tools.convert.shutil.move", side_effect=move_via_dir),
    ):
        result = conv.convert(src, dest)

    assert not result.success
    assert result.output_path is None
    assert "directory" in (result.error or "").lower()


def test_module_docstring_does_not_claim_ocr():
    """The module advertised OCR via Tesseract, but no converter implements it."""
    import gptme.tools.convert as convert_mod

    assert convert_mod.__doc__ is not None
    assert "OCR" not in convert_mod.__doc__


def test_ffmpeg_image_command_has_no_double_dash(avail_ffmpeg_only, tmp_path):
    """FFmpeg does not use POSIX -- option terminator; _arg() handles dash paths instead."""
    src = tmp_path / "img.png"
    src.write_bytes(b"\x89PNG")
    dest = tmp_path / "out.jpg"

    captured_cmd: list[str] = []

    def fake_run(cmd, **kwargs):
        captured_cmd.extend(cmd)
        Path(cmd[-1]).write_bytes(b"\xff\xd8\xff")
        return MagicMock(returncode=0, stderr=b"")

    with (
        patch("gptme.tools.convert.get_availability", return_value=avail_ffmpeg_only),
        patch("subprocess.run", side_effect=fake_run),
    ):
        result = ImageConverter().convert(src, dest)

    assert result.success
    assert result.output_path == dest
    assert "--" not in captured_cmd
    assert Path(captured_cmd[-1]).name == dest.name


def test_ffmpeg_thumbnail_command_has_no_double_dash(avail_ffmpeg_only, tmp_path):
    """VideoThumbnailConverter ffmpeg command must not include -- before the dest."""
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"\x00\x00\x00\x18ftyp")
    dest = tmp_path / "thumb.jpg"

    captured_cmd: list[str] = []

    def fake_run(cmd, **kwargs):
        captured_cmd.extend(cmd)
        Path(cmd[-1]).write_bytes(b"\xff\xd8\xff")
        return MagicMock(returncode=0, stderr=b"")

    with (
        patch("gptme.tools.convert.get_availability", return_value=avail_ffmpeg_only),
        patch("subprocess.run", side_effect=fake_run),
    ):
        result = VideoThumbnailConverter().convert(src, dest)

    assert result.success
    assert result.output_path == dest
    assert "--" not in captured_cmd
    assert Path(captured_cmd[-1]).name == dest.name


def test_doc_to_text_names_libreoffice_when_it_is_missing(tmp_path):
    """The old .doc format is the one that needs LibreOffice."""
    avail = ToolAvailability(
        ffmpeg=False,
        imagemagick=False,
        pdftoppm=False,
        pdftotext=False,
        libreoffice=False,
        tesseract=False,
        python_magic=False,
        pypdf=False,
    )
    src = tmp_path / "old.doc"
    src.write_bytes(b"\xd0\xcf\x11\xe0")  # OLE compound header
    dest = tmp_path / "out.txt"

    with patch("gptme.tools.convert.get_availability", return_value=avail):
        result = DocumentToTextConverter().convert(src, dest)

    assert not result.success
    assert result.error is not None
    assert "'.doc' files requires LibreOffice" in result.error


def test_spreadsheet_our_reader_refuses_is_not_given_to_libreoffice(tmp_path):
    """A package over our limits must not reach a program that has none."""
    avail = ToolAvailability(
        ffmpeg=False,
        imagemagick=False,
        pdftoppm=False,
        pdftotext=False,
        libreoffice=True,
        tesseract=False,
        python_magic=False,
        pypdf=False,
    )
    src = tmp_path / "big.xlsx"
    src.write_bytes(b"PK")
    dest = tmp_path / "out.txt"

    with (
        patch("gptme.tools.convert.get_availability", return_value=avail),
        patch(
            "gptme.tools.convert.document_to_text",
            side_effect=DocumentError("The document is too large to read."),
        ),
        patch("subprocess.run") as run,
    ):
        result = DocumentToTextConverter().convert(src, dest)

    run.assert_not_called()
    assert not result.success
    assert result.error == "The document is too large to read."


# ---------------------------------------------------------------------------
# Structured tool surface (ToolSpec)
# ---------------------------------------------------------------------------


def test_convert_tool_exported_and_discoverable():
    """The convert module exposes an auto-discoverable ToolSpec named `convert`."""
    from gptme.tools import convert
    from gptme.tools.base import _iter_tool_specs

    assert isinstance(convert.tool, ToolSpec)
    assert convert.tool.name == "convert"
    # Auto-discovery collects it from the module.
    specs = list(_iter_tool_specs(convert))
    assert any(s.name == "convert" for s in specs)


def test_convert_tool_parameters():
    """The convert tool exposes input_path/output_path/quality/dry_run parameters."""
    from gptme.tools import convert

    names = [p.name for p in convert.tool.parameters]
    assert names == ["input_path", "output_path", "quality", "dry_run"]
    by_name = {p.name: p for p in convert.tool.parameters}
    assert by_name["input_path"].required
    assert not by_name["output_path"].required  # left out: read a document
    assert by_name["quality"].enum == ["low", "medium", "high"]
    assert by_name["dry_run"].enum == ["true", "false", "1", "yes"]


def test_execute_convert_success(tmp_path):
    """_execute_convert forwards args to convert_file and returns a summary Message."""
    from gptme.tools import convert

    src = tmp_path / "in.png"
    src.write_bytes(b"\x89PNG\r\n\x1a\n")
    dest = tmp_path / "out.jpg"

    with patch(
        "gptme.tools.convert.convert_file",
        return_value=ConversionResult(
            success=True,
            output_path=dest,
            converter_used="image",
            lossy=True,
        ),
    ) as mock_convert:
        result = convert._execute_convert(
            None, None, {"input_path": str(src), "output_path": str(dest)}
        )

    assert result.role == "system"
    assert "Converted" in result.content
    assert "out.jpg" in result.content
    assert "lossy" in result.content
    mock_convert.assert_called_once()
    call_args, call_kwargs = mock_convert.call_args
    assert str(call_args[0]) == str(src)
    assert str(call_args[1]) == str(dest)
    assert call_kwargs.get("quality") == "medium"
    assert call_kwargs.get("dry_run") is False


def test_execute_convert_anchors_relative_paths_at_session_cwd(tmp_path):
    """Relative paths resolve in the session workspace, not the host process cwd."""
    import contextvars

    from gptme.tools import convert
    from gptme.util.workspace import set_workspace_cwd

    ws = tmp_path / "ws"
    ws.mkdir()
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "in.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (ws / "linked").symlink_to(assets, target_is_directory=True)
    ok = ConversionResult(success=True, output_path=None, converter_used="image")

    def run():
        set_workspace_cwd(str(ws))
        return convert._execute_convert(
            None,
            None,
            {"input_path": "linked/in.png", "output_path": "linked/out.jpg"},
        )

    with patch("gptme.tools.convert.convert_file", return_value=ok) as mock_convert:
        result = contextvars.copy_context().run(run)

    assert "not found" not in result.content
    src, dest = mock_convert.call_args.args[:2]
    assert src == ws.resolve() / "linked/in.png"
    assert dest == ws.resolve() / "linked/out.jpg"
    assert src != src.resolve()
    assert dest != dest.resolve()


def test_execute_convert_missing_args():
    """_execute_convert reports an error when required args are missing."""
    from gptme.tools import convert

    result = convert._execute_convert(None, None, {"input_path": "/tmp/x.png"})
    assert result.role == "system"
    assert "Error" in result.content


def test_execute_convert_missing_input():
    """_execute_convert reports a clear error for a nonexistent input."""
    from gptme.tools import convert

    result = convert._execute_convert(
        None,
        None,
        {"input_path": "/nonexistent/nope.png", "output_path": "/tmp/out.png"},
    )
    assert result.role == "system"
    assert "input file not found" in result.content


def test_execute_convert_dry_run_boolean(tmp_path):
    """_execute_convert tolerates `dry_run` arriving as a JSON boolean (True)."""
    from typing import cast

    from gptme.tools import convert

    src = tmp_path / "in.png"
    src.write_bytes(b"\x89PNG\r\n\x1a\n")
    dest = tmp_path / "out.jpg"

    # Provider-native calls can deliver a real boolean despite the str annotation.
    kwargs = cast(
        "dict[str, str]",
        {
            "input_path": str(src),
            "output_path": str(dest),
            "dry_run": True,
        },
    )

    with patch(
        "gptme.tools.convert.convert_file",
        return_value=ConversionResult(
            success=True,
            output_path=dest,
            converter_used="image",
            metadata={"dry_run": True},
        ),
    ) as mock_convert:
        result = convert._execute_convert(None, None, kwargs)

    assert mock_convert.call_args.kwargs["dry_run"] is True
    assert "Dry-run" in result.content
    assert "Converted via" not in result.content
    assert "no file written" in result.content


@pytest.mark.parametrize("value", ["true", "1", "yes", "TRUE", " Yes ", " true "])
def test_execute_convert_dry_run_truthy_values(tmp_path, value):
    """Schema truthy values (and padded/cased variants) must dry-run, not convert."""
    from gptme.tools import convert

    src = tmp_path / "in.png"
    src.write_bytes(b"\x89PNG\r\n\x1a\n")
    dest = tmp_path / "out.jpg"

    with patch(
        "gptme.tools.convert.convert_file",
        return_value=ConversionResult(
            success=True,
            output_path=dest,
            converter_used="image",
            metadata={"dry_run": True},
        ),
    ) as mock_convert:
        result = convert._execute_convert(
            None,
            None,
            {
                "input_path": str(src),
                "output_path": str(dest),
                "dry_run": value,
            },
        )

    assert mock_convert.call_args.kwargs["dry_run"] is True
    assert "Dry-run" in result.content
    assert "Converted via" not in result.content


def test_execute_convert_reports_os_error(tmp_path):
    """OS failures from converter execution are returned as tool output."""
    from gptme.tools import convert

    src = tmp_path / "in.png"
    src.write_bytes(b"\x89PNG\r\n\x1a\n")
    dest = tmp_path / "out.jpg"

    with patch(
        "gptme.tools.convert.convert_file",
        side_effect=PermissionError("output directory is read-only"),
    ):
        result = convert._execute_convert(
            None,
            None,
            {"input_path": str(src), "output_path": str(dest)},
        )

    assert result.role == "system"
    assert result.content == "Conversion error: output directory is read-only"


def test_convert_expands_home_in_paths(tmp_path, monkeypatch):
    """`~` works in convert's paths, as for the other file tools."""
    from gptme.tools.convert import _execute_convert

    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "notes.txt").write_text("hello")
    msg = _execute_convert(
        None,
        None,
        {"input_path": "~/notes.txt", "output_path": "~/notes.md", "dry_run": "true"},
    )
    assert "input file not found" not in msg.content


@pytest.mark.skipif(not shutil.which("convert"), reason="ImageMagick not installed")
@pytest.mark.parametrize("leading_dash", [False, True])
def test_real_imagemagick_image_conversion(
    tmp_path, monkeypatch, avail_imagemagick_only, leading_dash
):
    """Exercise real argv parsing, including option-shaped relative filenames."""
    monkeypatch.chdir(tmp_path)
    src = Path("-input.png" if leading_dash else "input.png")
    dest = Path("-output.jpg" if leading_dash else "output.jpg")
    subprocess.run(
        ["convert", "-size", "2x2", "xc:red", _arg(src)],
        capture_output=True,
        check=True,
    )
    with patch(
        "gptme.tools.convert.get_availability", return_value=avail_imagemagick_only
    ):
        result = ImageConverter().convert(src, dest)
    assert result.success, result.error
    assert result.converter_used == "imagemagick"
    assert dest.read_bytes().startswith(b"\xff\xd8\xff")


def test_imagemagick_pdf_output_argv(tmp_path, avail_imagemagick_only):
    """Keep the PDF fallback's output argv compatible even with PDF policy disabled."""
    src = tmp_path / "input.pdf"
    src.write_bytes(b"%PDF-1.4")
    dest = tmp_path / "output.png"
    with (
        patch(
            "gptme.tools.convert.get_availability", return_value=avail_imagemagick_only
        ),
        patch("gptme.tools.convert.subprocess.run") as run,
    ):

        def fake_run(command, **kwargs):
            Path(command[-1]).write_bytes(b"png")
            return subprocess.CompletedProcess(command, 0, stderr=b"")

        run.side_effect = fake_run
        result = PDFToImageConverter().convert(src, dest)
    assert result.success
    assert result.output_path == dest
    command = run.call_args.args[0]
    assert command[:-1] == ["convert", "-density", "150", f"{_arg(src)}[0]"]
    assert Path(command[-1]).name == dest.name


@pytest.mark.parametrize("backend", ["ffmpeg", "imagemagick", "both"])
@pytest.mark.parametrize("extension", ["png", "jpg", "jpeg", "bmp"])
@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("animated", [False, True])
def test_real_single_frame_image_output(
    tmp_path, monkeypatch, avail_none, backend, extension, existing, animated
):
    """Single-frame formats write the first frame at exactly the requested path."""
    image_module = pytest.importorskip("PIL.Image")
    for executable in (
        ["ffmpeg", "convert"]
        if backend == "both"
        else ["convert" if backend == "imagemagick" else "ffmpeg"]
    ):
        if not shutil.which(executable):
            pytest.skip(f"{executable} not installed")
    avail_none.ffmpeg = backend in ("ffmpeg", "both")
    avail_none.imagemagick = backend in ("imagemagick", "both")
    monkeypatch.setattr("gptme.tools.convert.get_availability", lambda: avail_none)
    monkeypatch.chdir(tmp_path)
    # Exercise literal brackets and option-shaped paths as well as frame selection.
    src = Path("-input[0].gif" if animated else "-input[0].png")
    first_frame = image_module.new("RGB", (16, 16), "red")
    if animated:
        first_frame.save(
            src,
            save_all=True,
            append_images=[image_module.new("RGB", (16, 16), "blue")],
            duration=100,
            loop=0,
        )
    else:
        first_frame.save(src)
    # Retain master's literal-output contract alongside first-frame selection.
    dest = Path(f"-requested%03d[0].{extension}")
    if existing:
        image_module.new("RGB", (16, 16), "green").save(dest)
    before = set(tmp_path.iterdir())

    result = convert_file(src, dest)

    assert result.success, result.error
    assert result.output_path == dest
    # The dual-backend path must succeed directly, not rely on FFmpeg leftovers.
    assert result.converter_used == ("ffmpeg" if backend == "both" else backend)
    assert dest.is_file(), "successful conversion must create the requested output"
    assert set(tmp_path.iterdir()) == before | {tmp_path / dest}
    with image_module.open(dest) as output:
        assert output.size == (16, 16)
        assert getattr(output, "n_frames", 1) == 1
        red, green, blue = output.convert("RGB").getpixel((0, 0))
        assert red > 240 and green < 15 and blue < 15


@pytest.mark.skipif(not shutil.which("convert"), reason="ImageMagick not installed")
def test_real_imagemagick_gif_retains_animation(tmp_path, avail_imagemagick_only):
    """First-frame selection must not flatten an animation-capable target."""
    image_module = pytest.importorskip("PIL.Image")
    src, dest = tmp_path / "input.gif", tmp_path / "output.gif"
    image_module.new("RGB", (16, 16), "red").save(
        src,
        save_all=True,
        append_images=[image_module.new("RGB", (16, 16), "blue")],
        duration=100,
        loop=0,
    )
    with patch(
        "gptme.tools.convert.get_availability", return_value=avail_imagemagick_only
    ):
        result = convert_file(src, dest)
    assert result.success, result.error
    with image_module.open(dest) as output:
        assert output.n_frames == 2
        assert output.convert("RGB").getpixel((0, 0)) == (255, 0, 0)
        output.seek(1)
        assert output.convert("RGB").getpixel((0, 0)) == (0, 0, 255)
