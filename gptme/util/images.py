"""Get a picture ready for JPEG without losing what it shows."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PIL import Image


def to_8bit_grey(image: Image.Image) -> Image.Image:
    """Scale 16-bit greyscale (scans) to 8 bits; other pictures stay as they are.

    Pillow's ``convert()`` clips those values instead, which gives plain white.
    """
    # Older Pillow versions open a 16-bit PNG as "I", which also holds small values.
    if image.mode.startswith("I;") or (
        image.mode == "I" and image.getextrema()[1] > 255  # type: ignore[operator]
    ):
        return image.point(lambda value: value * (1 / 256)).convert("L")
    return image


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
