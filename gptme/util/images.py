"""Get a picture ready for JPEG without losing what it shows."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PIL import Image


def to_8bit_grey(image: Image.Image) -> Image.Image:
    """Scale greyscale of more than 8 bits (scans) to 8; leave other pictures alone.

    Pillow's ``convert()`` clips those values instead, which gives plain white.
    """
    if not image.mode.startswith("I"):
        return image
    brightest = int(image.getextrema()[1])  # type: ignore[arg-type]
    # By the bits in use: 12-bit data in a 16-bit file would come out black.
    scale = 2.0 ** -max(0, brightest.bit_length() - 8)
    return image.point(lambda value: value * scale).convert("L")


def on_white(image: Image.Image) -> Image.Image:
    """Put a transparent picture on white.

    Dropping the alpha channel shows the colour under it instead: usually black,
    also behind black text.
    """
    from PIL import Image  # deferred: slow to import

    rgba = image.convert("RGBA")
    out = Image.new("RGB", rgba.size, "white")
    out.paste(rgba, mask=rgba.getchannel("A"))
    return out
