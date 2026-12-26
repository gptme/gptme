"""Whether a browser opened on this host would reach the user.

Shared by the server's subscription sign-in and the ``gptme-auth`` CLI, so both
decide the same way.
"""

import os
import sys

from .env_flag import env_flag


def is_headless() -> bool:
    """Return True if no interactive browser is available on this host.

    ``BROWSER`` is an explicit override (the user named a browser command, e.g.
    VS Code Remote-SSH's helper that opens URLs on the local machine). CI,
    ``GPTME_HEADLESS``, SSH without a display, Windows services, and Unix hosts
    without ``DISPLAY``/``WAYLAND_DISPLAY`` are treated as headless. macOS/Windows
    desktops are not assumed to always have a browser: remote/service sessions
    still count as headless.
    """
    if os.environ.get("BROWSER"):
        return False
    if os.environ.get("CI") or env_flag("GPTME_HEADLESS"):
        return True
    has_display = any(os.environ.get(v) for v in ("DISPLAY", "WAYLAND_DISPLAY"))
    if (
        os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_CLIENT")
    ) and not has_display:
        return True
    if sys.platform == "win32":
        return os.environ.get("SESSIONNAME", "").lower() == "services"
    if sys.platform == "darwin":
        return False
    return not has_display


def headless_oauth_hint(port: int) -> str:
    """Guidance for completing a localhost-callback OAuth flow on a headless/SSH host."""
    return (
        f"No local browser detected — forward the callback port "
        f"(`ssh -L {port}:localhost:{port} <host>`) before opening the URL, "
        f"or cancel (Ctrl+C), start setup again, and choose ChatGPT or gptme.ai "
        f"(sign in with a code on any device) or a provider API key."
    )
