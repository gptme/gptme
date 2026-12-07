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


def _screen_recording(request: bool) -> bool:
    graphics = _framework("CoreGraphics")
    check = (
        graphics.CGRequestScreenCaptureAccess
        if request
        else graphics.CGPreflightScreenCaptureAccess
    )
    check.argtypes = []
    check.restype = ctypes.c_bool
    return bool(check())


def _accessibility(request: bool) -> bool:
    services = _framework("ApplicationServices")
    if not request:
        check = services.AXIsProcessTrusted
        check.argtypes = []
        check.restype = ctypes.c_ubyte  # macOS Boolean
        return bool(check())

    core = _framework("CoreFoundation")
    create = core.CFDictionaryCreate
    create.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_long,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    create.restype = ctypes.c_void_p
    key = ctypes.c_void_p.in_dll(services, "kAXTrustedCheckOptionPrompt")
    value = ctypes.c_void_p.in_dll(core, "kCFBooleanTrue")
    key_callbacks = ctypes.c_byte.in_dll(core, "kCFTypeDictionaryKeyCallBacks")
    options = create(
        None,
        ctypes.byref(key),
        ctypes.byref(value),
        1,
        ctypes.byref(key_callbacks),
        None,
    )
    if options is None:
        raise OSError("Could not build Accessibility request options")

    release = core.CFRelease
    release.argtypes = [ctypes.c_void_p]
    release.restype = None
    try:
        check = services.AXIsProcessTrustedWithOptions
        check.argtypes = [ctypes.c_void_p]
        check.restype = ctypes.c_ubyte
        return bool(check(options))
    finally:
        release(options)


def permission_state(
    permission: Permission, *, request: bool = False
) -> PermissionState:
    """Read the serving process's permission, or explicitly ask macOS for it."""
    check = _screen_recording if permission == "screen_recording" else _accessibility
    try:
        return "allowed" if check(request) else "denied"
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
