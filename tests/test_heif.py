"""A photo from an iPhone (HEIC) reaches the model as a JPEG."""

import base64
import io
import sys
from pathlib import Path

import pytest
from PIL import Image, UnidentifiedImageError

from gptme.llm.utils import _shrink_image, process_image_file
from gptme.message import Message
from gptme.tools.vision import view_image
from gptme.util.context import embed_attached_file_content, include_paths

# 64x48, the left half red and the right half blue; pi-heif can't write one.
HEIC = base64.b64decode(
    "AAAAHGZ0eXBoZWljAAAAAG1pZjFoZWljbWlhZgAAAX1tZXRhAAAAAAAAACFoZGxyAAAAAAAAAABwaWN0"
    "AAAAAAAAAAAAAAAAAAAAACJpbG9jAAAAAERAAAEAAQAAAAABoQABAAAAAAAAAIUAAAAjaWluZgAAAAAA"
    "AQAAABVpbmZlAgAAAAABAABodmMxAAAAAA5waXRtAAAAAAABAAAA/WlwcnAAAADdaXBjbwAAAHZodmND"
    "AQNwAAAAkAAAAAAAHvAA/P34+AAADwNgAAEAGEABDAH//wNwAAADAJAAAAMAAAMAHroCQGEAAQAqQgEB"
    "A3AAAAMAkAAAAwAAAwAeoCCBBZbq5Ka5uAhoMCAAAAMDIAAAAwAhYgABAAZEAcFzwIkAAAATY29scm5j"
    "bHgAAQANAAaAAAAAFGlzcGUAAAAAAAAAQAAAAEAAAAAoY2xhcAAAAEAAAAABAAAAMAAAAAEAAAAAAAAA"
    "Av////AAAAACAAAAEHBpeGkAAAAAAwgICAAAABhpcG1hAAAAAAAAAAEAAQWBAgMFhAAAAI1tZGF0AAAA"
    "gSgBrwngOSMkv//6ZP//+RbuQ/jDkcF//kbVff5I5v/+83XURjWLKbUUn9Rn1fo85xViMcx1TQzHo5ZS"
    "M8UOMAKcZUQrIeVIwJBbKGjmwAHb4pnfya0pWsD287mtfDWciLacYdsuoiZO90wIrkQpMpR1j7QwupZ0"
    "awmEz3vA+FfkGA=="
)


@pytest.fixture
def photo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "IMG_2042.HEIC"
    path.write_bytes(HEIC)
    return path


def _assert_the_photo(data: bytes, format: str):
    with Image.open(io.BytesIO(data)) as img:
        assert img.format == format
        assert img.size == (64, 48)
        rgb = img.convert("RGB")
        red, blue = rgb.getpixel((8, 24)), rgb.getpixel((56, 24))
    assert isinstance(red, tuple)
    assert isinstance(blue, tuple)
    assert red[0] > 180
    assert red[2] < 80
    assert blue[2] > 180
    assert blue[0] < 80


@pytest.mark.parametrize("name", ["IMG_2042.HEIC", "a.heif", "renamed.jpg"])
def test_a_heic_photo_is_sent_as_jpeg(tmp_path: Path, name: str):
    pytest.importorskip("pi_heif")
    path = tmp_path / name
    path.write_bytes(HEIC)
    parts: list[dict] = []

    result = process_image_file(path, parts)

    assert result is not None
    data, media_type = result
    assert media_type == "image/jpeg"
    _assert_the_photo(base64.b64decode(data), "JPEG")
    assert parts[-1]["text"] == "(re-encoded as a 64x48 JPEG)"


def test_an_attached_heic_photo_stays_a_picture(photo: Path):
    msg = include_paths(Message("user", f"what is on this? @{photo.name}"))
    msg = embed_attached_file_content(msg, photo.parent)
    assert [Path(str(f)).name for f in msg.files] == [photo.name]
    assert "Binary file" not in msg.content


def test_view_image_shows_a_heic_photo(photo: Path):
    pytest.importorskip("pi_heif")
    msg = view_image(photo)
    assert len(msg.files) == 1
    _assert_the_photo(Path(str(msg.files[0])).read_bytes(), "PNG")


def test_many_photos_are_converted_once(tmp_path: Path):
    pytest.importorskip("pi_heif")
    photos = [tmp_path / f"{i}.heic" for i in range(20)]
    for path in photos:
        path.write_bytes(HEIC)
        assert process_image_file(path, [])
    misses = _shrink_image.cache_info().misses
    for path in photos:  # the next request sends them all again
        assert process_image_file(path, [])
    assert _shrink_image.cache_info().misses == misses


@pytest.mark.parametrize("max_size_mb", [5, 0])
def test_without_pi_heif_the_reason_is_said(
    photo: Path, monkeypatch: pytest.MonkeyPatch, max_size_mb: int
):
    """Python 3.15 and Windows on ARM have no pi-heif."""
    monkeypatch.setitem(sys.modules, "pi_heif", None)
    # What an earlier test has registered stays in Pillow. Load its own formats first:
    # it does so only once, and would add them to the list that is thrown away here.
    Image.init()
    monkeypatch.setattr(Image, "ID", [i for i in Image.ID if i != "HEIF"])
    parts: list[dict] = []

    assert process_image_file(photo, parts, max_size_mb=max_size_mb) is None
    assert "a HEIC/HEIF picture that this installation" in parts[-1]["text"]
    with pytest.raises(UnidentifiedImageError, match="Convert other pictures"):
        view_image(photo)


def test_a_damaged_photo_is_not_blamed_on_the_installation(photo: Path):
    """Such as one that iCloud has not finished downloading."""
    pytest.importorskip("pi_heif")
    photo.write_bytes(HEIC[:300])
    parts: list[dict] = []

    assert process_image_file(photo, parts) is None
    assert "may be damaged or incomplete" in parts[-1]["text"]
    assert "installation" not in parts[-1]["text"]
