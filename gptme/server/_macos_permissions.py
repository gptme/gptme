"""Non-prompting permission checks in the macOS gptme-server process."""

import ctypes
import plistlib
import sys
from pathlib import Path
from typing import Literal

Permission = Literal["screen_recording", "accessibility"]
PermissionState = Literal["allowed", "denied", "unknown", "not_applicable"]


def _framework(name: str) -> ctypes.CDLL:
    return ctypes.CDLL(f"/System/Library/Frameworks/{name}.framework/{name}")


def _screen_recording() -> bool:
    check = _framework("CoreGraphics").CGPreflightScreenCaptureAccess
    check.argtypes = []
    check.restype = ctypes.c_bool
    return bool(check())


def _accessibility() -> bool:
    check = _framework("ApplicationServices").AXIsProcessTrusted
    check.argtypes = []
    check.restype = ctypes.c_ubyte  # macOS Boolean
    return bool(check())


def permission_state(permission: Permission) -> PermissionState:
    """Read the serving process's permission without prompting."""
    check = _screen_recording if permission == "screen_recording" else _accessibility
    try:
        return "allowed" if check() else "denied"
    except (OSError, AttributeError, ValueError):
        # Older macOS versions or unavailable framework symbols.
        return "unknown"


def bundled_app_name() -> str | None:
    """Find the app's display name when the server is a bundled sidecar."""
    directory = Path(sys.executable).parent
    contents = directory.parent
    bundle = contents.parent
    if (
        directory.name != "MacOS"
        or contents.name != "Contents"
        or bundle.suffix != ".app"
    ):
        return None
    try:
        with (contents / "Info.plist").open("rb") as file:
            info = plistlib.load(file)
        name = info.get("CFBundleDisplayName") or info.get("CFBundleName")
        if isinstance(name, str) and name:
            return name
    except (OSError, plistlib.InvalidFileException, AttributeError):
        pass
    return bundle.stem
