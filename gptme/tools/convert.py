"""File format conversion tool for gptme.

Provides offline, multi-format file conversion with auto-detection and
graceful degradation when specific converters are unavailable.

Supported conversions:

  - PDF → PNG/JPEG (Poppler/pdftoppm, ImageMagick fallback)
  - Image → Image: PNG ↔ JPEG ↔ WebP (FFmpeg primary, ImageMagick fallback).
    PNG/JPEG output selects the first frame of animated input.
  - DOCX → text/markdown (built in, LibreOffice headless fallback)
  - MP4/video → JPEG thumbnail (FFmpeg)
  - PDF → text (pypdf, Poppler/pdftotext fallback)
"""

from __future__ import annotations

import glob as _glob
import html
import importlib.util
import inspect
import logging
import mimetypes
import os
import re
import shlex
import shutil
import stat
import string
import subprocess
import tempfile
import zipfile
from abc import ABC, abstractmethod
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from ..message import Message
from ..util.documents import (
    DocumentError,
    DocxParagraph,
    attached_scan_note,
    document_to_text,
    is_document,
    is_scanned_pdf,
    read_docx,
    read_pdf,
)
from ..util.workspace import current_workspace
from .base import Parameter, ToolSpec

if TYPE_CHECKING:
    import argparse
    from collections.abc import Iterator

logger = logging.getLogger(__name__)


def _diagnostic_preview(
    stderr: bytes, converter: str, limit: int, *, tail: bool = False
) -> str:
    """Spill supplied stderr before shortening; this is not streaming capture.

    The character limit counts retained diagnostic text, with the recovery marker
    added on top. The generic writer does not redact converter diagnostics.
    """
    text = stderr.decode(errors="replace")
    if len(text) <= limit:
        return text
    saved_path = None
    try:
        from ..logmanager import LogManager
        from ..util.output_storage import save_large_output

        manager = LogManager.get_current_log()
        if manager and manager.logdir:
            _, saved_path = save_large_output(
                content=text,
                logdir=manager.logdir,
                output_type="convert",
                command_info=f"{converter} stderr",
            )
    except Exception as exc:
        logger.warning("Could not save converter diagnostic: %s", exc)
    preview = text[-limit:] if tail else text[:limit]
    marker = f"[... {len(text) - limit} diagnostic characters omitted"
    if saved_path:
        marker += f", full stderr saved to {saved_path}"
    marker += "]"
    return f"{marker}\n{preview}" if tail else f"{preview}\n{marker}"


def _arg(path: Path) -> str:
    """Render a path as a subprocess argument that cannot be read as an option.

    A file named e.g. ``-o`` would otherwise be parsed as a flag by tools that
    do not honour a ``--`` separator (pdftoppm, pdftotext). Prefixing ``./``
    keeps the path relative and identical, but no longer option-shaped.
    """
    text = str(path)
    return f"./{text}" if text.startswith("-") else text


@contextmanager
def _im_first_frame(path: Path) -> Iterator[tuple[str, str | None]]:
    """Yield a literal ImageMagick ``src[0]`` argument and its child cwd.

    ImageMagick interprets ``[`` and ``]`` in an input path as frame selectors,
    so a file named ``foo[0].pdf`` would silently match a different file.
    Backslash-escaping the brackets works on ImageMagick 6 but not 7, which then
    looks for a file literally named ``foo\\[0\\].pdf``. With a frame selector,
    ImageMagick also expands ``%d``-style scene patterns, so ``scan%d.pdf[0]``
    reads ``scan0.pdf``. Instead, expose such a source under a plain name in a
    temporary directory. Use its basename and a child cwd so syntax in the
    temporary parent cannot be interpreted either.
    """
    if not any(char in str(path) for char in "[]%"):
        yield f"{_arg(path)}[0]", None
        return
    with tempfile.TemporaryDirectory(prefix="gptme-convert-src-") as directory:
        suffix = "".join(char for char in path.suffix if char not in "[]%")
        staged = Path(directory) / f"source{suffix}"
        try:
            staged.symlink_to(path.absolute())
        except OSError:
            # Symlinks can need privileges (e.g. on Windows); copy instead.
            shutil.copyfile(path, staged)
        yield f"{staged.name}[0]", directory


def _im_environment(directory: str | None) -> dict[str, str] | None:
    """Keep executable/delegate lookup relative to the caller, not staging."""
    if directory is None:
        return None
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join(
        str(Path(entry).absolute()) for entry in os.get_exec_path(env)
    )
    return env


def _is_multi_frame(path: Path) -> bool:
    """Whether a source needs a frame-preserving backend (unknown counts do)."""
    from PIL import Image

    try:
        with Image.open(path) as image:
            return getattr(image, "n_frames", 1) > 1
    except Exception:
        # Failure to inspect is not evidence that a source is single-frame.
        # In particular, the pixel-size guard must not cause silent frame loss.
        return True


def _is_transparent(path: Path, *, first_frame: bool) -> bool | None:
    """Whether a picture has see-through parts; None if Pillow can't tell (SVG)."""
    from PIL import Image

    try:
        with Image.open(path) as image:
            if not image.has_transparency_data:
                return False
            if not first_frame and getattr(image, "n_frames", 1) > 1:
                return True  # a later frame may be see-through
            # Many screenshots have an alpha channel that is opaque everywhere.
            alpha = image.convert("RGBA").getchannel("A")
            return alpha.histogram()[255] < alpha.width * alpha.height
    except Exception:
        return None


# FFmpeg and ImageMagick drop the alpha channel for a format without one, and
# what then shows is the colour under it: usually black, also behind black text.
_FFMPEG_ON_WHITE = (
    "format=rgba,split[top][size];[size]lutrgb=r=255:g=255:b=255:a=255[white];"
    "[white][top]overlay=format=rgb,format=rgb24"
)
# FFmpeg's default GIF palette has no transparent entry.
_FFMPEG_GIF_ALPHA = "format=rgba,split[all][in];[all]palettegen[p];[in][p]paletteuse"


def _para_to_md(para: DocxParagraph) -> str:
    """One Word paragraph as Markdown in which only Word's formatting is syntax.

    Headings become ``#``, bullets ``-``, numbers literal labels, bold and italic runs
    ``**text**`` and ``*text*``; every other character stays literal. Links
    contribute their label, not their target. A paragraph without text becomes
    an empty line.
    """
    if not para.text.strip():
        return ""
    parts: list[str] = []
    for text, bold, italic in para.runs:
        text = re.sub(r"([" + re.escape(string.punctuation) + r"])", r"\\\1", text)
        mark = "**" if bold else "*" if italic else ""
        parts.append(mark + text + mark)
    inline = "".join(parts)

    # Protect every line, including lines after manual Word breaks, from code blocks.
    inline = re.sub(
        r"^[ \t]+",
        lambda match: "".join(f"&#{ord(c)};" for c in match[0]),
        inline,
        flags=re.MULTILINE,
    )
    # Keep all numbers literal: Markdown renumbers adjacent restarted/sublevel lists.
    number = re.sub(r"([" + re.escape(string.punctuation) + r"])", r"\\\1", para.number)
    if para.heading:
        return "#" * para.heading + " " + (number + " " if number else "") + inline

    if number:
        return number + " " + inline
    if para.is_list:
        # Structural indentation keeps every continuation block in this item;
        # the character references above preserve its literal Word whitespace.
        return "- " + inline.replace("\n", "\n  ")
    return inline


# ---------------------------------------------------------------------------
# Tool availability helpers
# ---------------------------------------------------------------------------


def _has_cmd(name: str) -> bool:
    return shutil.which(name) is not None


def _has_py(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


@dataclass
class ToolAvailability:
    ffmpeg: bool = field(default_factory=lambda: _has_cmd("ffmpeg"))
    imagemagick: bool = field(default_factory=lambda: _has_cmd("convert"))
    pdftoppm: bool = field(default_factory=lambda: _has_cmd("pdftoppm"))
    pdftotext: bool = field(default_factory=lambda: _has_cmd("pdftotext"))
    libreoffice: bool = field(default_factory=lambda: _has_cmd("libreoffice"))
    tesseract: bool = field(default_factory=lambda: _has_cmd("tesseract"))
    python_magic: bool = field(default_factory=lambda: _has_py("magic"))
    pypdf: bool = field(default_factory=lambda: _has_py("pypdf"))

    def report(self) -> str:
        lines = []
        checks = [
            ("ffmpeg", "FFmpeg", self.ffmpeg),
            ("convert", "ImageMagick (convert)", self.imagemagick),
            ("pdftoppm", "Poppler (pdftoppm)", self.pdftoppm),
            ("pdftotext", "Poppler (pdftotext)", self.pdftotext),
            ("libreoffice", "LibreOffice headless", self.libreoffice),
            ("tesseract", "Tesseract OCR", self.tesseract),
            ("python-magic", "python-magic", self.python_magic),
            ("pypdf", "pypdf", self.pypdf),
        ]
        for _key, label, available in checks:
            mark = "✓" if available else "⚠"
            lines.append(f"  {mark} {label}")
        return "\n".join(lines)


_tool_avail: ToolAvailability | None = None


def get_availability() -> ToolAvailability:
    global _tool_avail
    if _tool_avail is None:
        _tool_avail = ToolAvailability()
    return _tool_avail


# ---------------------------------------------------------------------------
# Conversion result
# ---------------------------------------------------------------------------


@dataclass
class ConversionResult:
    success: bool
    output_path: Path | None
    converter_used: str
    warnings: list[str] = field(default_factory=list)
    error: str | None = None
    lossy: bool = False
    metadata: dict = field(default_factory=dict)

    def summary(self) -> str:
        if not self.success:
            return f"Conversion failed ({self.converter_used}): {self.error}"
        if self.metadata.get("dry_run"):
            return (
                f"Dry-run: would convert via {self.converter_used} → "
                f"{self.output_path} (no file written)"
            )
        parts = [f"Converted via {self.converter_used} → {self.output_path}"]
        if self.lossy:
            parts.append("(lossy)")
        if self.warnings:
            parts.append(f"Warnings: {'; '.join(self.warnings)}")
        return " | ".join(parts)


def _check_destination(dest: Path, converter_used: str = "") -> ConversionResult | None:
    """Reject existing destinations that cannot hold a regular output file."""
    try:
        mode = dest.stat().st_mode
    except FileNotFoundError:
        return None
    except OSError as exc:
        return ConversionResult(
            success=False,
            output_path=dest,
            converter_used=converter_used,
            error=f"Could not inspect destination {dest}: {exc}",
        )
    if stat.S_ISDIR(mode):
        reason = "an existing directory"
    elif not stat.S_ISREG(mode):
        reason = "not a regular file"
    else:
        return None
    return ConversionResult(
        success=False,
        output_path=dest,
        converter_used=converter_used,
        error=f"Destination is {reason}: {dest}",
    )


@dataclass(frozen=True)
class _DestinationBaseline:
    """Bind the destination approved at the prompt to the path actually written.

    The destination is resolved once, before the confirmation prompt, and the
    resolved path is what the conversion publishes to. Re-resolving after the
    prompt would let a concurrent swap (for example, ``out.md`` replaced by a
    symlink to ``~/.bashrc`` while the prompt is open) redirect the write the
    user approved. ``validate`` re-resolves immediately before publishing and
    aborts if the target moved, mirroring ``save._SaveBaseline``.
    """

    requested: Path
    resolved: Path
    identity: tuple[int, int] | None

    @classmethod
    def capture(cls, dest: Path) -> _DestinationBaseline:
        try:
            resolved = dest.resolve()
        except RuntimeError as exc:
            # Python <3.13 reports symlink loops as RuntimeError, not OSError.
            raise ValueError(f"Cannot resolve destination {dest}: {exc}") from exc
        try:
            stat_result = resolved.stat()
        except FileNotFoundError:
            return cls(dest, resolved, None)
        except OSError as exc:
            raise ValueError(f"Cannot inspect destination {dest}: {exc}") from exc
        if not stat.S_ISREG(stat_result.st_mode):
            raise ValueError(f"Destination is not a regular file: {dest}")
        return cls(dest, resolved, (stat_result.st_dev, stat_result.st_ino))

    def validate(self) -> None:
        current = self.capture(self.requested)
        if current.resolved != self.resolved or current.identity != self.identity:
            raise ValueError(
                f"Conversion aborted: {self.requested} changed since confirmation; "
                "re-run the conversion."
            )


# ---------------------------------------------------------------------------
# Abstract converter base
# ---------------------------------------------------------------------------


def _source_error(src: Path) -> str | None:
    """Check source shape without opening it; follow regular-file symlinks.

    This pathname check does not prevent a source being replaced afterwards.
    """
    try:
        mode = src.stat().st_mode
    except FileNotFoundError:
        return f"Input file not found: {src}"
    except OSError as exc:
        return f"Could not inspect input file {src}: {exc}"
    if not stat.S_ISREG(mode):
        return f"Input is not a regular file: {src}"
    return None


class Converter(ABC):
    name: ClassVar[str] = "base"
    # Supported (source_mime_prefix, target_ext) pairs
    supported: ClassVar[list[tuple[str, str]]] = []
    # What to install when `is_available` is false, for the error message
    requires: ClassVar[str] = ""

    @abstractmethod
    def is_available(self, avail: ToolAvailability) -> bool: ...

    def convert(
        self,
        src: Path,
        dest: Path,
        quality: str = "medium",
        *,
        baseline: _DestinationBaseline | None = None,
        **kwargs,
    ) -> ConversionResult:
        """Publish a completed single output, never a backend's partial writes.

        Resolve the destination separately from its staging filename: existing
        symlinks keep pointing to their target, while the requested extension
        still selects the output format. Replacement is on the same filesystem.
        When a ``baseline`` was captured before the confirmation prompt, its
        resolved path is the target and it is re-validated before publishing.
        """
        result = ConversionResult(
            success=False, output_path=None, converter_used=self.name
        )
        published = False
        try:
            if baseline is not None:
                target = baseline.resolved
            else:
                try:
                    target = dest.resolve()
                except RuntimeError as exc:
                    # Python <3.13 reports symlink loops as RuntimeError, not OSError.
                    raise OSError(str(exc)) from exc
            # Non-strict resolve on Python >=3.13 can leave a loop unresolved.
            if target.is_symlink():
                target.stat()
            if target.is_dir():
                result.output_path = dest
                result.error = f"Destination is an existing directory: {dest}"
                return result
            if target.exists() and not target.is_file():
                result.error = f"Destination is not a regular file: {dest}"
                return result
            with tempfile.TemporaryDirectory(
                prefix=".gptme-convert-", dir=target.parent
            ) as directory:
                staged = Path(directory) / dest.name
                result = self._convert(src, staged, quality=quality, **kwargs)
                if result.success:
                    if not staged.is_file():
                        result.success = False
                        result.error = f"Converter did not produce output for {dest}"
                    else:
                        if target.exists():
                            shutil.copymode(target, staged)
                        if baseline is not None:
                            baseline.validate()
                        staged.replace(target)
                        published = True
                        result.output_path = dest
                if not result.success:
                    result.output_path = None
                return result
        except ValueError as exc:
            # A destination that moved since confirmation, or a symlink loop.
            result.success = False
            result.output_path = None
            result.error = str(exc)
            return result
        except OSError as exc:
            if published:
                result.warnings.append(
                    f"Output published, but staging cleanup failed: {exc}"
                )
                return result
            result.success = False
            result.output_path = None
            result.error = f"Could not write {dest}: {exc}"
            return result

    def _convert(
        self,
        src: Path,
        dest: Path,
        quality: str = "medium",
        **kwargs,
    ) -> ConversionResult:
        """Write to staging; legacy subclasses may still override convert instead."""
        raise NotImplementedError("Implement _convert or override convert")

    def can_handle(self, src_mime: str, dest_ext: str) -> bool:
        dest_ext = dest_ext.lstrip(".").lower()
        for mime_prefix, ext in self.supported:
            if src_mime.startswith(mime_prefix) and ext == dest_ext:
                return True
        return False


# ---------------------------------------------------------------------------
# Concrete converters
# ---------------------------------------------------------------------------


class PDFToImageConverter(Converter):
    """PDF first page → one raster image (PNG/JPEG) via pdftoppm or ImageMagick."""

    name = "pdf-to-image"
    requires = "Poppler (`pdftoppm`) or ImageMagick"
    supported = [
        ("application/pdf", "png"),
        ("application/pdf", "jpg"),
        ("application/pdf", "jpeg"),
    ]

    _DPI: ClassVar[dict[str, int]] = {"low": 72, "medium": 150, "high": 300}

    def is_available(self, avail: ToolAvailability) -> bool:
        return avail.pdftoppm or avail.imagemagick

    def _convert(
        self,
        src: Path,
        dest: Path,
        quality: str = "medium",
        **kwargs,
    ) -> ConversionResult:
        if error := _source_error(src):
            return ConversionResult(False, None, self.name, error=error)
        avail = get_availability()
        dpi = self._DPI.get(quality, 150)
        dest_ext = dest.suffix.lstrip(".").lower()
        warnings: list[str] = []

        if failure := _check_destination(dest):
            return failure

        if avail.pdftoppm:
            # Bound rendering itself, not just the output selected below.
            fmt_flag = "-png" if dest_ext == "png" else "-jpeg"
            with tempfile.TemporaryDirectory() as _tmpdir:
                tmp_prefix = Path(_tmpdir) / dest.stem
                cmd = [
                    "pdftoppm",
                    fmt_flag,
                    "-r",
                    str(dpi),
                    "-f",
                    "1",
                    "-l",
                    "1",
                    _arg(src),
                    _arg(tmp_prefix),
                ]
                result = subprocess.run(cmd, capture_output=True, check=False)
                if result.returncode == 0:
                    stem_esc = _glob.escape(dest.stem)
                    candidates = sorted(Path(_tmpdir).glob(f"{stem_esc}-*.{dest_ext}"))
                    if not candidates:
                        # Some versions use -1 suffix, or output format differs
                        candidates = sorted(
                            Path(_tmpdir).glob(
                                f"{stem_esc}*"
                                if dest_ext == "png"
                                else f"{stem_esc}*.jpg"
                            )
                        )
                    if candidates:
                        try:
                            shutil.move(str(candidates[0]), dest)
                        except OSError as e:
                            return ConversionResult(
                                success=False,
                                output_path=None,
                                converter_used="pdftoppm",
                                error=f"Could not write {dest}: {e}",
                                warnings=warnings,
                            )
                        # Guard against TOCTOU: if dest became a directory between
                        # the is_dir() check and shutil.move, the file lands inside
                        # it and dest.is_file() returns False.
                        if not dest.is_file():
                            return ConversionResult(
                                success=False,
                                output_path=None,
                                converter_used="pdftoppm",
                                error=f"Destination {dest} was replaced by a directory during conversion",
                                warnings=warnings,
                            )
                        # Rendered files cannot tell us the PDF's total page count.
                        warnings.append(
                            "PDF-to-image conversion saves only the first page"
                        )
                        return ConversionResult(
                            success=True,
                            output_path=dest,
                            converter_used="pdftoppm",
                            warnings=warnings,
                            lossy=dest_ext in ("jpg", "jpeg"),
                        )
                # tmpdir cleanup handles any partial page files automatically
            logger.warning(
                "pdftoppm failed: %s", result.stderr.decode(errors="replace")
            )
            warnings.append("pdftoppm failed; falling back to ImageMagick")

        if avail.imagemagick:
            density = str(dpi)
            with _im_first_frame(src) as (source, directory):
                env = _im_environment(directory)
                executable = "convert"
                if env and (found := shutil.which(executable, path=env["PATH"])):
                    executable = str(Path(found).absolute())
                output = str(dest.absolute()) if directory else _arg(dest)
                cmd = [executable, "-density", density, source, output]
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    check=False,
                    cwd=directory,
                    env=env,
                )
            if result.returncode == 0:
                warnings.append("PDF-to-image conversion saves only the first page")
                return ConversionResult(
                    success=True,
                    output_path=dest,
                    converter_used="imagemagick",
                    warnings=warnings,
                    lossy=dest_ext in ("jpg", "jpeg"),
                )
            return ConversionResult(
                success=False,
                output_path=None,
                converter_used="imagemagick",
                error=_diagnostic_preview(result.stderr, "imagemagick", 300),
                warnings=warnings,
            )

        return ConversionResult(
            success=False,
            output_path=None,
            converter_used=self.name,
            error="No PDF→image converter available. Install: poppler-utils (pdftoppm) or imagemagick",
        )


class ImageConverter(Converter):
    """Image ↔ image format conversion via FFmpeg (primary) or ImageMagick."""

    name = "image"
    requires = "FFmpeg or ImageMagick"
    supported = [
        ("image/", "png"),
        ("image/", "jpg"),
        ("image/", "jpeg"),
        ("image/", "webp"),
        ("image/", "gif"),
        ("image/", "bmp"),
        ("image/", "tiff"),
    ]

    _QUALITY: ClassVar[dict[str, int]] = {"low": 60, "medium": 80, "high": 95}

    def is_available(self, avail: ToolAvailability) -> bool:
        return avail.ffmpeg or avail.imagemagick

    def can_handle(self, src_mime: str, dest_ext: str) -> bool:
        # Only image→image (not PDF)
        if not src_mime.startswith("image/"):
            return False
        return dest_ext.lstrip(".").lower() in (
            "png",
            "jpg",
            "jpeg",
            "webp",
            "gif",
            "bmp",
            "tiff",
        )

    def _convert(
        self,
        src: Path,
        dest: Path,
        quality: str = "medium",
        **kwargs,
    ) -> ConversionResult:
        if failure := _check_destination(dest):
            return failure

        if error := _source_error(src):
            return ConversionResult(False, None, self.name, error=error)
        avail = get_availability()
        dest_ext = dest.suffix.lstrip(".").lower()
        q = self._QUALITY.get(quality, 80)
        lossy = dest_ext in ("jpg", "jpeg", "webp")
        single_frame = dest_ext in ("png", "jpg", "jpeg", "bmp")
        no_alpha = dest_ext in ("jpg", "jpeg", "bmp")
        transparent = (
            _is_transparent(src, first_frame=single_frame)
            if no_alpha or dest_ext == "gif"
            else False
        )
        warnings = (
            [f"{dest_ext.upper()} has no transparency: see-through parts are now white"]
            if no_alpha and transparent
            else []
        )
        multipage_tiff = False
        if dest_ext == "tiff":
            from PIL import Image
            from PIL.TiffImagePlugin import PREFIXES

            try:
                with src.open("rb") as stream:
                    is_tiff = stream.read(4).startswith(tuple(PREFIXES))
            except OSError as error:
                return ConversionResult(
                    False,
                    None,
                    self.name,
                    error=f"Could not read image header: {error}",
                )
            try:
                # Identify TIFF content before Pillow's pixel-size guard runs.
                # Non-TIFF inputs only need a best-effort frame count.
                if is_tiff:
                    with Image.open(src) as image:
                        try:
                            image.seek(1)
                        except EOFError:
                            pass  # A proven single-page TIFF can use FFmpeg.
                        else:
                            multipage_tiff = True
                else:
                    # FFmpeg writes only the last frame of an animated source
                    # (e.g. GIF) to TIFF; ImageMagick keeps every frame as a page.
                    multipage_tiff = _is_multi_frame(src)
            except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
                # An unknown page count is not evidence that FFmpeg is safe.
                # Pillow cannot inspect every TIFF variant ImageMagick supports.
                multipage_tiff = True
        if multipage_tiff and not avail.imagemagick:
            return ConversionResult(
                success=False,
                output_path=None,
                converter_used=self.name,
                error="Preserving multipage TIFF requires ImageMagick. Install: imagemagick",
            )

        # FFmpeg's TIFF decoder reads only one page, even when it exits successfully.
        if avail.ffmpeg and not multipage_tiff:
            # Absolute local paths cannot be interpreted as protocol URLs.
            cmd = ["ffmpeg", "-y", "-i", str(src.absolute())]
            if single_frame:
                cmd += ["-frames:v", "1"]
            if dest_ext != "gif":
                # The image2 muxer otherwise expands %d/%03d into numbered files.
                # GIF uses its own muxer, which already treats the path literally.
                cmd += ["-update", "1"]
            if transparent is not False:
                cmd += ["-vf", _FFMPEG_ON_WHITE if no_alpha else _FFMPEG_GIF_ALPHA]
            if lossy:
                if dest_ext == "webp":
                    # WebP uses -quality 0-100 (higher = better)
                    cmd += ["-quality", str(q)]
                else:
                    # JPEG/other: ffmpeg q:v scale 1-31 (lower = better)
                    cmd += ["-q:v", str(max(1, (100 - q) // 5))]
            cmd += [_arg(dest)]
            with ExitStack() as inputs:
                directory = None
                if "%" in str(src.absolute()):
                    # A safe basename avoids image2 sequence expansion without
                    # forcing a demuxer (which would discard APNG animation).
                    try:
                        directory = inputs.enter_context(tempfile.TemporaryDirectory())
                        literal = Path(directory) / f"source{src.suffix}"
                        shutil.copyfile(src, literal)
                    except OSError as error:
                        return ConversionResult(
                            success=False,
                            output_path=None,
                            converter_used=self.name,
                            error=f"Could not prepare literal image input: {error}",
                        )
                    # Anchor relative PATH entries before changing the child cwd.
                    if executable := shutil.which(cmd[0]):
                        cmd[0] = str(Path(executable).absolute())
                    # Use a basename even if the temporary parent contains '%'.
                    cmd[cmd.index("-i") + 1] = literal.name
                    cmd[-1] = str(dest.absolute())
                result = subprocess.run(
                    cmd, capture_output=True, check=False, cwd=directory
                )
            if result.returncode == 0:
                return ConversionResult(
                    success=True,
                    output_path=dest,
                    converter_used="ffmpeg",
                    warnings=warnings,
                    lossy=lossy,
                )
            logger.warning(
                "ffmpeg image convert failed: %s",
                result.stderr.decode(errors="replace")[-200:],
            )
            # A fallback must produce its own output, not inherit partial bytes.
            dest.unlink(missing_ok=True)

        if avail.imagemagick:
            with ExitStack() as inputs:
                source, directory = (
                    inputs.enter_context(_im_first_frame(src))
                    if single_frame
                    else (_arg(src), None)
                )
                env = _im_environment(directory)
                executable = "convert"
                if env and (found := shutil.which(executable, path=env["PATH"])):
                    executable = str(Path(found).absolute())
                # Normalize pixels and reset EXIF orientation before writing,
                # including formats that cannot retain orientation (e.g. BMP).
                cmd = [
                    executable,
                    source,
                    "-auto-orient",
                    "-define",
                    "filename:literal=true",
                ]
                if multipage_tiff and not is_tiff:
                    # GIF delta frames need composition before becoming pages.
                    cmd += ["-coalesce"]
                if no_alpha and transparent is not False:
                    cmd += ["-background", "white", "-alpha", "remove"]
                if lossy:
                    cmd += ["-quality", str(q)]
                cmd += [str(dest.absolute()) if directory else _arg(dest)]
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    check=False,
                    cwd=directory,
                    env=env,
                )
            if result.returncode == 0:
                return ConversionResult(
                    success=True,
                    output_path=dest,
                    converter_used="imagemagick",
                    warnings=warnings,
                    lossy=lossy,
                )
            return ConversionResult(
                success=False,
                output_path=None,
                converter_used="imagemagick",
                error=_diagnostic_preview(result.stderr, "imagemagick", 300),
            )

        return ConversionResult(
            success=False,
            output_path=None,
            converter_used=self.name,
            error="No image converter available. Install: ffmpeg or imagemagick",
        )


_PDFTOTEXT_SECONDS = 120


def _complete_with_pdftotext(src: Path, dest: Path, warnings: list[str]) -> None:
    """Replace the part of a PDF's text that pypdf read with all of it.

    Keeps ``dest`` as it is, and says so in ``warnings``, if pdftotext fails.
    """
    try:
        with tempfile.TemporaryDirectory(dir=dest.parent) as stage:
            staged = Path(stage) / "output.txt"
            result = subprocess.run(
                ["pdftotext", _arg(src), _arg(staged)],
                capture_output=True,
                check=False,
                timeout=_PDFTOTEXT_SECONDS,
            )
            if result.returncode == 0 and staged.exists():
                staged.replace(dest)
                # Replaces "Read N of M pages", which no longer holds.
                warnings[:] = ["pypdf stopped early; pdftotext wrote all the text"]
                return
            reason = _diagnostic_preview(result.stderr, "pdftotext", 200)
    except subprocess.TimeoutExpired:
        reason = f"pdftotext took over {_PDFTOTEXT_SECONDS} s"
    except OSError as e:
        reason = str(e)
    warnings.append(
        f"the output file holds only the pages pypdf read; pdftotext could not read the rest ({reason})"
    )


class PDFToTextConverter(Converter):
    """PDF → plain text via pypdf or pdftotext (Poppler)."""

    name = "pdf-to-text"
    requires = "the `pypdf` Python package or Poppler (`pdftotext`)"
    supported = [
        ("application/pdf", "txt"),
        ("application/pdf", "text"),
    ]

    def is_available(self, avail: ToolAvailability) -> bool:
        return avail.pypdf or avail.pdftotext

    def _convert(
        self,
        src: Path,
        dest: Path,
        quality: str = "medium",
        **kwargs,
    ) -> ConversionResult:
        if failure := _check_destination(dest):
            return failure

        if error := _source_error(src):
            return ConversionResult(False, None, self.name, error=error)
        avail = get_availability()
        warnings: list[str] = []

        if avail.pypdf:
            try:
                pages, total, stopped = read_pdf(src)
                extracted = "\n\n".join(pages)
                if stopped:
                    warnings.append(f"Read {len(pages)} of {total} pages: {stopped}")
                if extracted.strip():
                    try:
                        dest.write_text(extracted, encoding="utf-8")
                    except OSError as e:
                        return ConversionResult(
                            success=False,
                            output_path=None,
                            converter_used="pypdf",
                            error=f"Could not write {dest}: {e}",
                            warnings=warnings,
                        )
                    if stopped and avail.pdftotext:
                        # pypdf's limits protect the conversation from a huge
                        # file; pdftotext writes the rest to a file instead.
                        _complete_with_pdftotext(src, dest, warnings)
                    return ConversionResult(
                        success=True,
                        output_path=dest,
                        converter_used="pypdf",
                        metadata={"pages": total},
                        warnings=warnings,
                    )
                warnings.append(
                    "pypdf extracted no text (scanned PDF?); trying pdftotext"
                    if avail.pdftotext
                    else "pypdf extracted no text (scanned PDF?), and pdftotext "
                    "(poppler-utils) is not installed to try another reader"
                )
            except (DocumentError, OSError) as e:
                warnings.append(f"pypdf failed: {e}")

        if avail.pdftotext:
            cmd = ["pdftotext", _arg(src), _arg(dest)]
            result = subprocess.run(cmd, capture_output=True, check=False)
            if result.returncode == 0:
                return ConversionResult(
                    success=True,
                    output_path=dest,
                    converter_used="pdftotext",
                    warnings=warnings,
                )
            return ConversionResult(
                success=False,
                output_path=None,
                converter_used="pdftotext",
                error=_diagnostic_preview(result.stderr, "pdftotext", 300),
                warnings=warnings,
            )

        return ConversionResult(
            success=False,
            output_path=None,
            converter_used=self.name,
            error=warnings.pop()
            if warnings
            else "No PDF→text converter available. Install: pypdf (pip) or poppler-utils (pdftotext)",
            warnings=warnings,
        )


def _markdown_table_row(cells: list[str]) -> str:
    """Render literal cell text, keeping line breaks inside the table row."""
    escaped = []
    for text in cells:
        text = html.escape(text, quote=False)
        for character in "\\|*_~`[]":
            text = text.replace(character, "\\" + character)
        escaped.append(text.replace("\n", "<br>"))
    return "| " + " | ".join(escaped) + " |"


def _docx_to_text(src: Path, *, markdown: bool) -> str:
    lines: list[str] = []
    for block in read_docx(src):
        if markdown and lines:
            lines.append("")
        if isinstance(block, DocxParagraph):
            number = f"{block.number} " if block.number and block.text.strip() else ""
            lines.append(_para_to_md(block) if markdown else number + block.text)
        elif markdown and block:
            rows = [_markdown_table_row(row) for row in block]
            separator = "| " + " | ".join(["---"] * len(block[0])) + " |"
            lines.extend([rows[0], separator, *rows[1:]])
        else:
            lines.extend("\t".join(row) for row in block)
    return "\n".join(lines)


#: Maximum total expanded package size before document conversion refuses it.
#: A DOCX is a zip, so a small attachment can expand into a large working set:
#: measured 2026-11-05, 110 KB of input declaring 25 MB of body XML cost 421 MB
#: peak RSS and 9.2 s, while an ordinary 37 KB document cost 44 MB and 0.09 s.
#: The bound is on *expanded* work, because input bytes do not predict it: the
#: same expanded XML compressed into 46 KB or stored as 4 MB costs the same.
#: Use the whole package, not a fixed body path: DOCX relationships can relocate
#: the body, and backends also load styles, headers, media and other parts.
#: This deliberately counts embedded media too; a small body is not proof that
#: the package is cheap to load. Non-ZIP documents retain backend-owned handling.
MAX_DOCX_EXPANDED_BYTES = 16 * 1024 * 1024


def _docx_expanded_size_error(src: Path) -> str | None:
    """Refuse a document package declaring more than the expanded-size budget.

    Reads only the zip central directory, so the check costs no inflation and
    runs before any backend spends memory on the document. Malformed archives
    are left to the backends, which report them with their own errors.
    """
    try:
        with zipfile.ZipFile(src) as archive:
            declared = sum(info.file_size for info in archive.infolist())
    except (
        OSError,
        zipfile.BadZipFile,
        NotImplementedError,
        UnicodeDecodeError,
    ):
        return None
    if declared <= MAX_DOCX_EXPANDED_BYTES:
        return None
    return (
        f"Document package expands to {declared / (1024 * 1024):.1f} MB, "
        f"above the {MAX_DOCX_EXPANDED_BYTES // (1024 * 1024)} MB conversion limit"
    )


def _reads_built_in(src: Path) -> bool:
    """Whether our own reader converts this document, not LibreOffice."""
    # LibreOffice keeps more of a text document than our reader does.
    return is_document(src) and not (
        src.suffix.lower() == ".odt" and get_availability().libreoffice
    )


def _package_size_error(src: Path) -> str | None:
    """Why this document is too large to convert to text, if it is."""
    if src.suffix.lower() == ".docx" or not _reads_built_in(src):
        return _docx_expanded_size_error(src)
    return None


class DocumentToTextConverter(Converter):
    """Word, Excel, PowerPoint and OpenDocument → text; DOC via LibreOffice."""

    name = "document-to-text"
    supported = [
        ("application/vnd.openxmlformats-officedocument.wordprocessingml", "txt"),
        ("application/vnd.openxmlformats-officedocument.wordprocessingml", "md"),
        ("application/msword", "txt"),
        ("application/msword", "md"),
    ]

    def is_available(self, avail: ToolAvailability) -> bool:
        return True  # DOCX needs nothing installed

    def can_handle(self, src_mime: str, dest_ext: str) -> bool:
        doc_mimes = (
            "application/vnd.openxmlformats-officedocument.",
            "application/vnd.ms-excel.sheet.macroenabled",
            "application/msword",
            "application/vnd.oasis.opendocument.",
        )
        return src_mime.lower().startswith(doc_mimes) and dest_ext.lstrip(
            "."
        ).lower() in ("txt", "md")

    def _convert(
        self,
        src: Path,
        dest: Path,
        quality: str = "medium",
        **kwargs,
    ) -> ConversionResult:
        if failure := _check_destination(dest):
            return failure

        if error := _source_error(src):
            return ConversionResult(False, None, self.name, error=error)
        avail = get_availability()
        warnings: list[str] = []
        suffix = src.suffix.lower()
        built_in = _reads_built_in(src)
        if error := _package_size_error(src):
            return ConversionResult(False, None, self.name, error=error)

        if built_in:
            try:
                if suffix == ".docx":
                    text = _docx_to_text(src, markdown=dest.suffix.lower() == ".md")
                else:
                    doc = document_to_text(src)
                    text = doc.text
                    if doc.truncated:
                        # The text stops at a marker; `success` alone would
                        # read as the whole document.
                        warnings.append(
                            f"{src.name} was too large to convert whole ({doc.summary}): "
                            "the text in the output file is cut off."
                        )
            except (DocumentError, OSError) as e:
                if suffix != ".docx":
                    # LibreOffice writes only text documents to text, and it
                    # has none of our limits on what a package may expand to.
                    return ConversionResult(False, None, self.name, error=str(e))
                warnings.append(str(e))
            else:
                try:
                    dest.write_text(text, encoding="utf-8")
                except OSError as e:
                    return ConversionResult(
                        success=False,
                        output_path=None,
                        converter_used="built-in",
                        error=f"Could not write {dest}: {e}",
                        warnings=warnings,
                    )
                return ConversionResult(
                    success=True,
                    output_path=dest,
                    converter_used="built-in",
                    warnings=warnings,
                )

        if avail.libreoffice:
            with tempfile.TemporaryDirectory() as tmpdir:
                cmd = [
                    "libreoffice",
                    "--headless",
                    "--convert-to",
                    "txt:Text (encoded):UTF8",
                    "--outdir",
                    tmpdir,
                    _arg(src),
                ]
                result = subprocess.run(cmd, capture_output=True, check=False)
                if result.returncode == 0:
                    out_files = list(Path(tmpdir).glob("*.txt"))
                    if out_files:
                        try:
                            # Stage on the destination filesystem before replacing
                            # so cross-device output and failed copies are safe.
                            with tempfile.TemporaryDirectory(dir=dest.parent) as stage:
                                staged = Path(stage) / "output.txt"
                                shutil.copyfile(out_files[0], staged)
                                staged.replace(dest)
                        except OSError as e:
                            return ConversionResult(
                                success=False,
                                output_path=None,
                                converter_used="libreoffice",
                                error=f"Could not write {dest}: {e}",
                                warnings=warnings,
                            )
                        return ConversionResult(
                            success=True,
                            output_path=dest,
                            converter_used="libreoffice",
                            warnings=warnings,
                        )
                return ConversionResult(
                    success=False,
                    output_path=None,
                    converter_used="libreoffice",
                    error=(
                        "libreoffice completed but produced no output: "
                        if result.returncode == 0
                        else "libreoffice failed: "
                    )
                    + _diagnostic_preview(result.stderr, "libreoffice", 200),
                    warnings=warnings,
                )

        return ConversionResult(
            success=False,
            output_path=None,
            converter_used=self.name,
            error=warnings.pop()
            if built_in
            else f"Converting {src.suffix!r} files requires LibreOffice (not installed)",
            warnings=warnings,
        )


class VideoThumbnailConverter(Converter):
    """Video → JPEG thumbnail via FFmpeg."""

    name = "video-thumbnail"
    requires = "FFmpeg"
    supported = [
        ("video/", "jpg"),
        ("video/", "jpeg"),
        ("video/", "png"),
    ]

    def is_available(self, avail: ToolAvailability) -> bool:
        return avail.ffmpeg

    def can_handle(self, src_mime: str, dest_ext: str) -> bool:
        return src_mime.startswith("video/") and dest_ext.lstrip(".").lower() in (
            "jpg",
            "jpeg",
            "png",
        )

    def _convert(
        self,
        src: Path,
        dest: Path,
        quality: str = "medium",
        **kwargs,
    ) -> ConversionResult:
        if failure := _check_destination(dest):
            return failure

        if error := _source_error(src):
            return ConversionResult(False, None, self.name, error=error)
        avail = get_availability()
        if not avail.ffmpeg:
            return ConversionResult(
                success=False,
                output_path=None,
                converter_used=self.name,
                error="FFmpeg not available. Install: ffmpeg",
            )
        # Extract first frame (seek after -i so it works on videos of any length)
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            # Keep protocol-shaped local filenames literal, as for image input.
            str(src.absolute()),
            "-vframes",
            "1",
            # Disable image2's %d/%03d filename expansion for this single output.
            "-update",
            "1",
            _arg(dest),
        ]
        result = subprocess.run(cmd, capture_output=True, check=False)
        if result.returncode == 0:
            return ConversionResult(
                success=True,
                output_path=dest,
                converter_used="ffmpeg",
                lossy=dest.suffix.lower() in (".jpg", ".jpeg"),
            )
        return ConversionResult(
            success=False,
            output_path=None,
            converter_used="ffmpeg",
            error=_diagnostic_preview(result.stderr, "ffmpeg", 300, tail=True),
        )


# ---------------------------------------------------------------------------
# Format router
# ---------------------------------------------------------------------------

# Registry — order matters: first available converter wins
_CONVERTERS: list[Converter] = [
    PDFToImageConverter(),
    PDFToTextConverter(),
    DocumentToTextConverter(),
    VideoThumbnailConverter(),
    ImageConverter(),
]


def _content_mime(path: Path) -> str | None:
    """MIME type from the content; None without a working python-magic."""
    if get_availability().python_magic:
        try:
            import magic

            return magic.from_file(str(path), mime=True) or ""
        except Exception:
            pass
    return None


def _detect_mime(path: Path) -> str:
    """Detect MIME type via python-magic or mimetypes fallback."""
    if (content_mime := _content_mime(path)) is not None:
        return content_mime
    mime, _ = mimetypes.guess_type(str(path))
    return mime or "application/octet-stream"


def find_converter(
    src: Path, dest_ext: str, avail: ToolAvailability | None = None
) -> Converter | None:
    """Select a converter for a regular source; raise ValueError for invalid input."""
    if error := _source_error(src):
        raise ValueError(error)
    if avail is None:
        avail = get_availability()
    src_mime = _detect_mime(src)
    for conv in _CONVERTERS:
        if conv.can_handle(src_mime, dest_ext) and conv.is_available(avail):
            return conv
    return None


def _no_converter_error(src: Path, src_mime: str, dest_ext: str) -> str:
    """Say why nothing can do this conversion, and what would."""
    ext = dest_ext.lower()
    prefix = f"No converter found for {src_mime} → {dest_ext}."
    needed = [conv.requires for conv in _CONVERTERS if conv.can_handle(src_mime, ext)]
    if needed:
        return f"{prefix} Install {' or '.join(needed)}."
    text_exts = ("txt", "text", "md", "csv", "tsv", "json", "html", "docx", "xlsx")
    if src_mime.startswith("image/") and ext in text_exts:
        return (
            f"{prefix} convert does no OCR, so it cannot read text from a picture: "
            "look at it with `view_image` (vision tool) instead."
        )
    if not src.suffix and _content_mime(src) is None:
        return (
            f"{prefix} The type of {src.name} is unknown. Give it its usual file "
            "extension; to detect types without one, `python-magic` and libmagic "
            "must be installed."
        )
    return f"{prefix} This conversion is not supported."


def _is_same_existing_file(src: Path, dest: Path) -> bool:
    """True when src and dest name the same existing inode.

    ``Path.resolve()`` follows symlinks but treats two hardlinks as distinct.
    A missing destination is a new output, not an identity alias.
    """
    try:
        return src.exists() and dest.exists() and src.samefile(dest)
    except OSError:
        return False


def convert_file(
    src: Path,
    dest: Path,
    quality: str = "medium",
    dry_run: bool = False,
    *,
    baseline: _DestinationBaseline | None = None,
    **kwargs,
) -> ConversionResult:
    """Main entry point for file conversion.

    Args:
        src: Source file path.
        dest: Destination file path (extension determines target format).
        quality: One of 'low', 'medium', 'high'.
        dry_run: If True, return converter plan without executing.
        baseline: Destination captured before the confirmation prompt; its
            resolved path is written and it is re-validated before publishing.
    """
    if error := _source_error(src):
        return ConversionResult(False, None, "none", error=error)
    avail = get_availability()
    src_mime = _detect_mime(src)
    dest_ext = dest.suffix.lstrip(".")

    try:
        conv = find_converter(src, dest_ext, avail)
    except ValueError as e:
        return ConversionResult(False, None, "none", error=str(e))
    if conv is None:
        return ConversionResult(
            success=False,
            output_path=None,
            converter_used="none",
            error=_no_converter_error(src, src_mime, dest_ext),
        )

    if _is_same_existing_file(src, dest):
        return ConversionResult(
            success=False,
            output_path=None,
            converter_used="none",
            error="Source and destination paths must be different",
        )

    if failure := _check_destination(dest, conv.name):
        return failure

    if dry_run:
        return ConversionResult(
            success=True,
            output_path=dest,
            converter_used=conv.name,
            metadata={"dry_run": True, "src_mime": src_mime, "dest_ext": dest_ext},
        )

    output = baseline.resolved if baseline is not None else dest
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        return ConversionResult(
            success=False,
            output_path=None,
            converter_used="none",
            error=f"Could not create output directory {output.parent}: {e}",
        )
    # A legacy converter overrides ``convert`` with its own publication path and
    # must keep receiving exactly the caller's kwargs; only pass the baseline
    # when that signature accepts it.
    if (
        baseline is not None
        and "baseline" in inspect.signature(conv.convert).parameters
    ):
        return conv.convert(src, dest, quality=quality, baseline=baseline, **kwargs)
    return conv.convert(src, dest, quality=quality, **kwargs)


# ---------------------------------------------------------------------------
# Structured tool surface (auto-discovered ToolSpec)
# ---------------------------------------------------------------------------


def _show_document(src: Path) -> Message:
    # Loads gptme.config, which `gptme-convert --help` has no use for.
    from ..util.context import document_as_codeblock
    from ..util.screen_text import shorten_for_screen

    if error := _source_error(src):
        return Message("system", f"Error: {error}")
    if not is_document(src):
        return Message(
            "system",
            "Error: `output_path` is required, except to read the text of a PDF, "
            "Word, Excel, PowerPoint or OpenDocument file.",
        )
    if is_scanned_pdf(src):
        # Attached, its pages reach a model that can see as pictures.
        return Message(
            "system", attached_scan_note(src, document_to_text(src)), files=[src]
        )
    text = document_as_codeblock(src)
    shown = shorten_for_screen(text)
    return Message(
        "system", text, terminal_display_content=shown if shown != text else None
    )


def _is_plain_text(src: Path) -> bool:
    """Whether the shell shows this file as it is: Markdown, CSV, code, notes."""
    mime = _detect_mime(src)
    return mime.startswith("text/") and mime not in ("text/html", "text/rtf")


def _execute_convert(
    code: str | None,
    args: list[str] | None,
    kwargs: dict[str, str] | None,
) -> Message:
    """Execute a file conversion from a structured tool call.

    Accepts keyword arguments ``input_path`` (required) and ``output_path``
    (extension selects the target format). Optional ``quality``
    (low/medium/high) and ``dry_run``. Without ``output_path`` the text of a
    document is the answer and nothing is written.
    """
    kwargs = kwargs or {}
    src_raw = kwargs.get("input_path")
    dest_raw = kwargs.get("output_path")
    if not src_raw:
        return Message("system", "Error: `input_path` is required.")

    # Anchor relative paths at the session cwd, not the host process cwd. No
    # resolve(): symlinked names keep their spelling (see _is_same_existing_file).
    src = Path(src_raw).expanduser()
    if not src.is_absolute():
        src = current_workspace() / src
    if not src.exists():
        return Message("system", f"Error: input file not found: {src}")
    # A model that reads notes.md with this tool repeats the call when it only
    # hears "not supported"; say what works.
    if (
        src.is_file()
        and _is_plain_text(src)
        and (ext := Path(dest_raw or "").suffix.lstrip(".").lower())
        in ("", "txt", "text", "md", "markdown")
        and not (ext and find_converter(src, ext))
    ):
        return Message(
            "system",
            f"Error: {src.name} is a plain text file, so there is nothing to convert. "
            f"Read it with `cat -- {shlex.quote(str(src))}` in the shell.",
        )
    if not dest_raw:
        return _show_document(src)
    dest = Path(dest_raw).expanduser()
    if not dest.is_absolute():
        # Relative paths must not traverse out of the workspace; absolute ones
        # are intentional (same intent as the save tool). Lexical, not
        # resolved, so a symlinked directory inside the workspace keeps working.
        relative = os.path.normpath(dest_raw)
        if relative == ".." or relative.startswith(f"..{os.sep}"):
            return Message(
                "system",
                f"Error: output path escapes the workspace: {dest_raw}",
            )
        dest = current_workspace() / dest

    quality = kwargs.get("quality", "medium")
    # `dry_run` may arrive as a JSON boolean or a string; normalize defensively.
    dry_run = str(kwargs.get("dry_run", "false")).strip().lower() in (
        "true",
        "1",
        "yes",
    )

    baseline = None
    if not dry_run:
        # convert writes `dest`, so ask first, like `save` does. A dry run
        # writes nothing and needs no confirmation.
        from ..hooks import ConfirmAction, get_confirmation
        from ..hooks.confirm import declined_message

        # Resolve before the prompt and write to this exact path afterwards, so
        # a destination swapped for a symlink while the prompt is open cannot
        # redirect the approved write.
        try:
            baseline = _DestinationBaseline.capture(dest)
        except ValueError as exc:
            return Message("system", f"Conversion error: {exc}")
        # Name the path that is written, not a symlink that points elsewhere.
        target = baseline.resolved
        action = "Overwrite" if baseline.identity else "Write"
        where = f"{dest} -> {target}" if target != dest else f"{dest}"
        confirm = get_confirmation(
            preview=f"Convert {src}\n{action} {where}",
            workspace=current_workspace(),
            default_confirm=True,
        )
        if confirm.action != ConfirmAction.CONFIRM:
            return declined_message(confirm)

    try:
        result = convert_file(
            src, dest, quality=quality, dry_run=dry_run, baseline=baseline
        )
    except OSError as exc:
        return Message("system", f"Conversion error: {exc}")
    return Message("system", result.summary())


tool = ToolSpec(
    name="convert",
    desc="Read PDF and office files, or convert a file to another format, offline",
    instructions=(
        "Read a PDF, Word, Excel, PowerPoint or OpenDocument file: pass only "
        "`input_path`, and its text is the answer. This writes no file and needs "
        "nothing installed. Not for text files such as .txt, .md, .csv or code: "
        "read those with `cat` in the shell.\n\n"
        "Convert files offline: render PDFs as images, extract document text, "
        "make video thumbnails, or reformat images. Falls back to available "
        "converters. It does no OCR, so it cannot read text from a picture"
        "{% if tools: vision %}: use `view_image` for that{% endif %}.\n\n"
        "To convert, pass `output_path`: its extension selects the format (e.g. "
        "`.png`, `.jpg`, `.txt`, `.md`). Use `quality` low/medium/high where supported. "
        "For each new conversion, first pass `dry_run` = true to inspect "
        "the plan and confirm an available conversion chain."
    ),
    execute=_execute_convert,
    parameters=[
        Parameter(
            name="input_path",
            type="string",
            description="Path to the file to read or convert",
            required=True,
        ),
        Parameter(
            name="output_path",
            type="string",
            description=(
                "Path of the output file; its extension selects the target "
                "format (e.g. .png, .jpg, .txt, .md). Leave it out to read a document"
            ),
        ),
        Parameter(
            name="quality",
            type="string",
            enum=["low", "medium", "high"],
            description="Conversion quality (default: medium)",
        ),
        Parameter(
            name="dry_run",
            type="string",
            # Keep in sync with the truthy set in `_execute_convert`.
            enum=["true", "false", "1", "yes"],
            description=(
                "If true, show the converter plan without executing. "
                "Accepts true/false/1/yes (JSON booleans also work)."
            ),
        ),
    ],
)


# ---------------------------------------------------------------------------
# CLI interface
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    import argparse

    parser = argparse.ArgumentParser(
        prog="gptme-convert",
        description="Offline file format conversion for gptme agents",
    )
    sub = parser.add_subparsers(dest="cmd")

    # convert subcommand
    conv_p = sub.add_parser("convert", help="Convert a file to another format")
    conv_p.add_argument("--input", "-i", required=True, help="Input file path")
    conv_p.add_argument(
        "--output",
        "-o",
        required=True,
        help="Output file path (extension = target format)",
    )
    conv_p.add_argument(
        "--quality",
        "-q",
        choices=["low", "medium", "high"],
        default="medium",
        help="Conversion quality (default: medium)",
    )
    conv_p.add_argument(
        "--dry-run", action="store_true", help="Show converter plan without executing"
    )

    # check-tools subcommand
    sub.add_parser("check-tools", help="Show available conversion tools")

    # list-formats subcommand
    sub.add_parser("list-formats", help="List supported conversion formats")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.cmd == "check-tools":
        avail = get_availability()
        print("Available conversion tools:\n")
        print(avail.report())
        return 0

    if args.cmd == "list-formats":
        print("Supported conversions:")
        avail = get_availability()
        for conv in _CONVERTERS:
            status = "✓" if conv.is_available(avail) else "⚠"
            for src_mime_prefix, dest_ext in conv.supported:
                print(f"  {status} {src_mime_prefix}* → .{dest_ext}  [{conv.name}]")
        return 0

    if args.cmd == "convert":
        src = Path(args.input).expanduser()
        dest = Path(args.output).expanduser()
        if not src.exists():
            print(f"Error: input file not found: {src}")
            return 1
        result = convert_file(src, dest, quality=args.quality, dry_run=args.dry_run)
        print(result.summary())
        return 0 if result.success else 1

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
