"""Give programs started by a packaged gptme the user's environment.

PyInstaller and AppImage point the dynamic linker, Python, GTK and others at
their own private directories through environment variables. Child processes
inherit them: in the AppImage every ``python3`` the shell tool ran died with
"No module named 'encodings'", because ``PYTHONHOME`` named the AppImage.
"""

import os
import sys
from collections.abc import MutableMapping


def restore_user_env(env: MutableMapping[str, str]) -> None:
    """Remove what PyInstaller and AppImage added to *env*, in place."""
    # PyInstaller's bootloader keeps the previous value in *_ORIG.
    original = env.pop("LD_LIBRARY_PATH_ORIG", None)
    if original:
        env["LD_LIBRARY_PATH"] = original
    elif "_PYI_APPLICATION_HOME_DIR" in env:
        env.pop("LD_LIBRARY_PATH", None)

    if "_PYI_APPLICATION_HOME_DIR" in env:
        # The _PYI_* markers say "this process is the child of an onefile
        # launch". A different PyInstaller program started from the shell tool
        # would take our extraction directory for its own and not find its
        # modules. This makes its bootloader start from scratch.
        env["PYINSTALLER_RESET_ENVIRONMENT"] = "1"

    appdir = env.get("APPDIR", "").rstrip("/")
    if not appdir:
        return
    for name, value in list(env.items()):
        if name == "APPDIR" or appdir not in value:
            continue
        parts = value.split(os.pathsep)
        kept = [p for p in parts if p != appdir and not p.startswith(appdir + "/")]
        if len(kept) == len(parts):
            continue
        # AppRun's lists end in ":". An empty entry means the current directory.
        kept = [p for p in kept if p]
        if kept:
            env[name] = os.pathsep.join(kept)
        else:
            del env[name]


def restore_user_env_if_frozen() -> None:
    """Clean ``os.environ`` in a packaged Linux build; do nothing otherwise.

    Safe for this process: glibc read ``LD_LIBRARY_PATH`` when it started.
    """
    if sys.platform == "linux" and getattr(sys, "frozen", False):
        restore_user_env(os.environ)
