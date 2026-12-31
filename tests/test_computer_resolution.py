"""The X11 desktop dimensions must cover the whole screenshot."""

from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image

from gptme.tools import computer as c
from gptme.tools.computer_transport import NativeComputerTransport


def _xrandr_output(width: int, height: int) -> str:
    second_x = 1920 if width == 3840 else 0
    second_y = 1080 if height == 2160 else 0
    return f"""Screen 0: minimum 320 x 200, current {width} x {height}, maximum 16384 x 16384
DP-1 connected primary 1920x1080+0+0 (normal left inverted right x axis y axis)
   1920x1080     60.00*+
DP-2 connected 1920x1080+{second_x}+{second_y} (normal left inverted right x axis y axis)
   1920x1080     60.00*+
"""


@pytest.mark.parametrize("desktop", [(3840, 1080), (1920, 2160), (1920, 1080)])
def test_resolution_covers_desktop(desktop: tuple[int, int]) -> None:
    """Side-by-side, stacked and mirrored monitors use the root screen size."""
    with (
        patch.object(c, "IS_MACOS", False),
        patch.object(
            c.subprocess, "check_output", return_value=_xrandr_output(*desktop)
        ),
    ):
        assert c._get_display_resolution(":7") == desktop


def test_resolution_without_starred_modes() -> None:
    """The root screen remains usable when no per-output current mode is listed."""
    with (
        patch.object(c, "IS_MACOS", False),
        patch.object(
            c.subprocess,
            "check_output",
            return_value="Screen 0: minimum 8 x 8, current 3840 x 1080, maximum 32767 x 32767\n",
        ),
    ):
        assert c._get_display_resolution() == (3840, 1080)


def test_right_monitor_coordinates_match_screenshot() -> None:
    """A point on the right monitor maps back to that monitor, not the left one."""
    with (
        patch.object(c, "IS_MACOS", False),
        patch.object(
            c.subprocess, "check_output", return_value=_xrandr_output(3840, 1080)
        ),
    ):
        assert c._scale_coordinates(c._ScalingSource.API, 1000, 180, 1280, 360) == (
            3000,
            540,
        )
        assert c._scale_coordinates(
            c._ScalingSource.COMPUTER, 3000, 540, 1280, 360
        ) == (1000, 180)


@pytest.mark.parametrize("size", [(0, 0), (640, 480)])
def test_native_screenshot_uses_coordinate_space(
    tmp_path: Path, size: tuple[int, int]
) -> None:
    """Default native screenshots use the same API dimensions as mouse actions."""
    path = tmp_path / "screenshot.png"
    Image.new("RGB", (3840, 1080), color="white").save(path)
    with (
        patch("gptme.tools.screenshot.screenshot", return_value=path),
        patch.object(c, "_get_api_resolution", return_value=(1280, 360)),
        patch("subprocess.run", side_effect=FileNotFoundError("convert")),
    ):
        assert NativeComputerTransport().screenshot(*size) == path
    with Image.open(path) as image:
        assert image.size == (size if all(size) else (1280, 360))
