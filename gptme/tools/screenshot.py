"""
A simple screenshot tool, using `screencapture` on macOS and `scrot` or `gnome-screenshot` on Linux.
"""

import os
import platform
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from .base import ToolFunction, ToolSpec, ToolUse

OUTPUT_DIR = Path("/tmp/outputs")
IS_MACOS = platform.system() == "Darwin"
IS_WAYLAND = os.environ.get("XDG_SESSION_TYPE") == "wayland"

# TODO: check for screen recording permissions instead of prompting the llm
_MACOS_HINT = (
    "If all you see is a wallpaper, the user may have to allow screen capture in `System Preferences -> Security & Privacy -> Screen Recording`."
    if IS_MACOS
    else ""
)

INSTRUCTIONS = f"""
### When to use screenshot

Use screenshot to capture the current state of the desktop or a running
application — to verify a UI change, observe what the user sees, or document
visual output before and after an action.

Do **not** use screenshot for:
- Viewing an already-saved image file — use the `vision` tool instead
- Capturing a specific webpage — use `browser` with a screenshot action instead

{_MACOS_HINT}
""".strip()


def _is_available() -> bool:
    """Check if any screenshot tool is available on the system.

    Both scrot and gnome-screenshot talk to X11 and need ``$DISPLAY`` on
    non-Wayland hosts. A binary on PATH is not enough on a headless host —
    claiming availability there makes the computer API report
    ``screenshot_available: true`` and then 500 on the first capture.
    """
    if IS_MACOS:
        return shutil.which("screencapture") is not None
    if os.name == "posix":
        if shutil.which("gnome-screenshot") and (
            (IS_WAYLAND and os.environ.get("WAYLAND_DISPLAY"))
            or os.environ.get("DISPLAY")
        ):
            return True
        if not IS_WAYLAND and shutil.which("scrot"):
            return bool(os.environ.get("DISPLAY"))
        return False
    return False


def _validate_screenshot_path(path: Path) -> Path:
    """Validate that screenshot path is within allowed directory.

    Security: Prevents arbitrary file writes via path traversal.
    See: https://github.com/gptme/gptme/issues/1021

    Args:
        path: User-provided path for screenshot

    Returns:
        Resolved path within OUTPUT_DIR

    Raises:
        ValueError: If path would escape OUTPUT_DIR
    """
    # Ensure OUTPUT_DIR exists for path resolution
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Resolve both paths to handle .. and symlinks
    try:
        resolved_output_dir = OUTPUT_DIR.resolve()
        resolved_path = path.resolve()
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"Invalid screenshot path {path}: {exc}") from exc

    # Check if resolved path is within OUTPUT_DIR
    try:
        resolved_path.relative_to(resolved_output_dir)
    except ValueError:
        raise ValueError(
            f"Screenshot path must be within {OUTPUT_DIR}. "
            f"Got: {path} (resolves to {resolved_path}). "
            "Leave the path out to use that directory."
        ) from None

    return resolved_path


def screenshot(path: Path | str | None = None) -> Path:
    """
    Take a screenshot and save it to a file.

    Leave the path out unless you need a certain name. A relative path is a file
    in the output directory.
    """

    if path is None:
        # %f gives microseconds — avoids filename collision when two screenshots
        # are taken within the same second (e.g. in fast test runs).
        timestamp = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        path = OUTPUT_DIR / f"screenshot_{timestamp}.png"
        # Ensure OUTPUT_DIR exists
        path.parent.mkdir(parents=True, exist_ok=True)
        path = path.resolve()
    else:
        # Validate user-provided path stays within OUTPUT_DIR
        # (a plain name, or a relative path, is a file in it)
        path = _validate_screenshot_path(OUTPUT_DIR / path)
        # Ensure parent directory exists within OUTPUT_DIR
        path.parent.mkdir(parents=True, exist_ok=True)

    try:
        if IS_MACOS:
            subprocess.run(
                ["screencapture", str(path)],
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            )
            return path
        if os.name == "posix":
            env = dict(os.environ)
            if not IS_WAYLAND and not env.get("DISPLAY"):
                env["DISPLAY"] = ":1"  # the computer tool's documented default
            # TODO: add support for specifying window/fullscreen?
            if shutil.which("gnome-screenshot"):
                subprocess.run(
                    ["gnome-screenshot", "-f", str(path)],
                    env=env,
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                return path
            if not IS_WAYLAND and shutil.which("scrot"):
                subprocess.run(
                    ["scrot", "--overwrite", str(path)],
                    env=env,
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                return path
            raise NotImplementedError("No supported screenshot method available")
        raise NotImplementedError(
            "Screenshot functionality is only available on macOS and Linux."
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError("Screenshot timed out after 10 seconds") from None
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            f"Screenshot command failed (exit code {e.returncode}): {e.stderr or e.stdout or 'no output'}"
        ) from None


def examples(tool_format) -> str:
    return f"""
To take a screenshot and view it immediately:

{ToolUse("ipython", [], "view_image(screenshot())").to_output(tool_format)}

This will take a screenshot, save it to a file, and include the image in the chat.
    """.strip()


tool = ToolSpec(
    name="screenshot",
    desc="Take a screenshot",
    available=_is_available,
    available_hint=(
        "screenshot needs screencapture (macOS), or scrot or gnome-screenshot "
        "with DISPLAY set (Linux; use xvfb-run on a headless host)"
    ),
    instructions=INSTRUCTIONS,
    functions=[ToolFunction.from_callable(screenshot)],
    examples=examples,
    read_only=True,
)
