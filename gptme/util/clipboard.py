import logging
import platform
import subprocess
import tempfile
from pathlib import Path

from ..logmanager import LogManager
from . import get_installed_programs

logger = logging.getLogger(__name__)

text = ""


def set_copytext(new_text: str):
    global text
    text = new_text


def copy() -> bool:
    """return True if successful"""

    global text
    if platform.system() == "Linux":
        # check if xclip or wl-clipboard is installed
        installed = get_installed_programs(("xclip", "wl-copy"))
        if "wl-copy" in installed:
            try:
                output = subprocess.run(
                    ["wl-copy"], input=text, text=True, check=False, timeout=10
                )
            except subprocess.TimeoutExpired:
                print("wl-copy timed out.")
                return False
            if output.returncode == 0:
                return True
            print("wl-copy failed to copy to clipboard.")
        if "xclip" in installed:
            try:
                output = subprocess.run(
                    ["xclip", "-selection", "clipboard"],
                    check=False,
                    input=text,
                    text=True,
                    timeout=10,
                )
            except subprocess.TimeoutExpired:
                print("xclip timed out.")
                return False
            if output.returncode != 0:
                print("xclip failed to copy to clipboard.")
                return False
            return True
        if not installed:
            print("No clipboard utility found. Please install xclip or wl-clipboard.")
        return False
    if platform.system() == "Darwin":
        try:
            output = subprocess.run(
                ["pbcopy"], check=False, input=text, text=True, timeout=10
            )
        except subprocess.TimeoutExpired:
            print("pbcopy timed out.")
            return False
        if output.returncode != 0:
            print("pbcopy failed to copy to clipboard.")
            return False
        return True
    if platform.system() == "Windows":
        import ctypes
        from ctypes import wintypes

        CF_UNICODETEXT = 13
        GMEM_MOVEABLE = 0x0002

        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]

        # Declare return/argument types so handles and pointers are not
        # truncated to 32 bits on 64-bit Python.
        user32.OpenClipboard.argtypes = [wintypes.HWND]
        user32.GetActiveWindow.restype = wintypes.HWND
        kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
        kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
        kernel32.GlobalLock.restype = ctypes.c_void_p
        kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalFree.restype = wintypes.HGLOBAL
        kernel32.GlobalFree.argtypes = [wintypes.HGLOBAL]
        user32.SetClipboardData.restype = wintypes.HANDLE
        user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]

        # Allocate and fill the movable buffer (UTF-16 text plus its
        # terminating null) before touching the clipboard, so an allocation or
        # lock failure leaves the user's existing clipboard intact (#5152).
        data = ctypes.create_unicode_buffer(text)
        size = ctypes.sizeof(data)
        handle = kernel32.GlobalAlloc(GMEM_MOVEABLE, size)
        if not handle:
            print("Failed to allocate clipboard memory.")
            return False
        locked = kernel32.GlobalLock(handle)
        if not locked:
            kernel32.GlobalFree(handle)
            print("Failed to lock clipboard memory.")
            return False
        try:
            ctypes.memmove(locked, data, size)
        finally:
            kernel32.GlobalUnlock(handle)

        # Open with an owner window when the thread has one so that
        # EmptyClipboard() leaves a valid owner; fall back to NULL otherwise.
        owner = user32.GetActiveWindow()
        if not user32.OpenClipboard(owner):
            kernel32.GlobalFree(handle)
            print("Failed to open Windows clipboard.")
            return False
        try:
            user32.EmptyClipboard()
            # SetClipboardData takes ownership of the handle on success, so it
            # must only be freed on failure.
            if not user32.SetClipboardData(CF_UNICODETEXT, handle):
                kernel32.GlobalFree(handle)
                print("Failed to set Windows clipboard data.")
                return False
            return True
        finally:
            user32.CloseClipboard()

    return False


def paste_image() -> Path | None:
    """Get image from clipboard and save to a file.

    Saves to <logdir>/attachments/ if a conversation is active,
    otherwise falls back to the system temp directory.

    Returns path to saved image file, or None if no image in clipboard.
    """
    try:
        from PIL import Image, ImageGrab
    except ImportError:
        return None

    try:
        img = ImageGrab.grabclipboard()
        if img is None:
            return None

        # Handle file paths (Windows behavior: grabclipboard returns list of paths)
        if isinstance(img, list):
            for item in img:
                path = Path(item)
                if path.exists() and path.suffix.lower() in (
                    ".png",
                    ".jpg",
                    ".jpeg",
                    ".gif",
                    ".bmp",
                    ".webp",
                    ".heic",
                    ".heif",
                ):
                    return path
            return None

        if isinstance(img, Image.Image):
            # Derive attachments dir from current LogManager (ContextVar)
            manager = LogManager.get_current_log()
            if manager is not None:
                save_dir = manager.logdir / "attachments"
            else:
                save_dir = Path(tempfile.gettempdir())
            save_dir.mkdir(parents=True, exist_ok=True)
            from datetime import datetime, timezone

            filename = f"paste_{datetime.now(tz=timezone.utc).strftime('%Y%m%d_%H%M%S_%f')}.png"
            save_path = save_dir / filename
            img.save(str(save_path), "PNG")
            return save_path

        return None
    except Exception:
        logger.debug("Failed to get image from clipboard", exc_info=True)
        return None


def paste_text() -> str | None:
    """Get text from clipboard.

    Returns text content, or None if failed.
    """
    try:
        if platform.system() == "Linux":
            installed = get_installed_programs(("xclip", "wl-paste"))
            if "wl-paste" in installed:
                # wl-paste ends the text with a newline of its own by default
                result = subprocess.run(
                    ["wl-paste", "--no-newline"],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=10,
                )
                if result.returncode == 0:
                    return result.stdout
            if "xclip" in installed:
                result = subprocess.run(
                    ["xclip", "-selection", "clipboard", "-o"],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=10,
                )
                if result.returncode == 0:
                    return result.stdout
        elif platform.system() == "Darwin":
            result = subprocess.run(
                ["pbpaste"],
                capture_output=True,
                text=True,
                check=False,
                timeout=10,
            )
            if result.returncode == 0:
                return result.stdout
        elif platform.system() == "Windows":
            import ctypes
            from ctypes import wintypes

            CF_UNICODETEXT = 13
            user32 = ctypes.windll.user32  # type: ignore[attr-defined]
            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            user32.OpenClipboard.argtypes = [wintypes.HWND]
            user32.GetClipboardData.argtypes = [wintypes.UINT]
            user32.GetClipboardData.restype = wintypes.HANDLE
            kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
            kernel32.GlobalLock.restype = ctypes.c_void_p
            kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]

            if not user32.OpenClipboard(None):
                return None
            try:
                if not user32.IsClipboardFormatAvailable(CF_UNICODETEXT):
                    return None
                handle = user32.GetClipboardData(CF_UNICODETEXT)
                if not handle:
                    return None
                pointer = kernel32.GlobalLock(handle)
                if not pointer:
                    return None
                try:
                    return ctypes.wstring_at(pointer)
                finally:
                    kernel32.GlobalUnlock(handle)
            finally:
                user32.CloseClipboard()
    except Exception:
        pass
    return None
