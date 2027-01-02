"""Transparent pictures stay readable in every target format, with real backends."""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING

import pytest
from PIL import Image

import gptme.tools.convert as convert_module
from gptme.tools.convert import ToolAvailability, convert_file

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(params=["ffmpeg", "imagemagick"])
def backend(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    name = request.param
    if not shutil.which("convert" if name == "imagemagick" else name):
        pytest.skip(f"{name} is not installed")
    monkeypatch.setattr(
        convert_module,
        "_tool_avail",
        ToolAvailability(
            ffmpeg=name == "ffmpeg",
            imagemagick=name == "imagemagick",
            python_magic=False,
        ),
    )
    return name


def _logo(path: Path, mode: str = "RGBA") -> None:
    """A black square, and a half see-through one, on a transparent background."""
    image = Image.new("RGBA", (96, 64), (0, 0, 0, 0))
    image.paste((0, 0, 0, 255), (32, 16, 64, 48))
    if mode == "RGBA":
        image.paste((0, 0, 0, 128), (72, 16, 96, 48))
        image.save(path)
    else:
        image.quantize().save(path)


@pytest.mark.parametrize("extension", ["jpg", "jpeg", "bmp"])
@pytest.mark.parametrize("mode", ["RGBA", "P"])
def test_transparent_background_becomes_white(
    tmp_path: Path, backend: str, extension: str, mode: str
) -> None:
    src, dest = tmp_path / "logo.png", tmp_path / f"out.{extension}"
    _logo(src, mode)

    result = convert_file(src, dest)

    assert result.success, result.error
    assert result.converter_used == backend
    assert "see-through parts are now white" in result.summary()
    with Image.open(dest) as output:
        pixels = output.convert("RGB")
    assert pixels.getpixel((8, 8)) == pytest.approx((255,) * 3, abs=8)
    assert pixels.getpixel((48, 32)) == pytest.approx((0,) * 3, abs=8)
    if mode == "RGBA":
        assert pixels.getpixel((84, 32)) == pytest.approx((127,) * 3, abs=12)


@pytest.mark.parametrize("extension", ["png", "gif", "webp", "tiff"])
def test_transparency_is_kept_where_the_format_has_it(
    tmp_path: Path, backend: str, extension: str
) -> None:
    src, dest = tmp_path / "logo.png", tmp_path / f"out.{extension}"
    _logo(src)

    result = convert_file(src, dest)

    assert result.success, result.error
    assert result.warnings == []
    with Image.open(dest) as output:
        pixels = output.convert("RGBA")
        alpha = pixels.getchannel("A")
    assert alpha.getpixel((8, 8)) == 0
    assert pixels.getpixel((48, 32)) == pytest.approx((0, 0, 0, 255), abs=8)


@pytest.mark.parametrize("mode", ["RGB", "RGBA"])
def test_opaque_picture_gets_no_note(tmp_path: Path, backend: str, mode: str) -> None:
    src, dest = tmp_path / "photo.png", tmp_path / "out.jpg"
    Image.new(mode, (64, 64), (200, 30, 40)).save(src)

    result = convert_file(src, dest)

    assert result.success, result.error
    assert result.warnings == []
    with Image.open(dest) as output:
        assert output.getpixel((32, 32)) == pytest.approx((200, 30, 40), abs=8)


def test_svg_background_becomes_white(tmp_path: Path, backend: str) -> None:
    """Pillow can't read SVG, so the background is filled without asking it."""
    src, dest = tmp_path / "logo.svg", tmp_path / "out.jpg"
    src.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="96" height="64">'
        '<rect x="32" y="16" width="32" height="32"/></svg>'
    )

    result = convert_file(src, dest)

    if not result.success:
        pytest.skip(f"this {backend} was built without SVG support")
    with Image.open(dest) as output:
        pixels = output.convert("RGB")
    assert pixels.getpixel((8, 8)) == pytest.approx((255,) * 3, abs=8)
    assert pixels.getpixel((48, 32)) == pytest.approx((0,) * 3, abs=8)
