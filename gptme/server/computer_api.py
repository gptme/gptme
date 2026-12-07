"""
Computer-use API endpoints for the gptme server.

Provides a lightweight screenshot-polling alternative to VNC streaming,
allowing the web UI to show the current desktop state without requiring
a separate x11vnc + noVNC stack.

Endpoints
---------
``GET /api/v2/computer/screenshot``
    Take a screenshot and return it as a JPEG image.  Returns 503 when
    no screenshot backend is available (``gnome-screenshot`` / ``scrot``
    absent on Linux, or ``screencapture`` absent on macOS).

``GET /api/v2/computer/status``
    Return a JSON status object describing what computer-use backends
    are available on this server.

Designed for issue #216 — the non-Docker local computer-use workflow
where you run ``gptme-server`` on a machine that already has a desktop,
but don't want to set up a full VNC stack just to observe the desktop.
"""

from __future__ import annotations

import logging
import os
import platform
import shutil
import tempfile
from pathlib import Path
from typing import cast

import flask

from ..tools import computer_transport
from ._macos_permissions import Permission, bundled_app_name, permission_state
from .auth import require_auth
from .openapi_docs import ComputerStatusResponse, ErrorResponse, api_doc

logger = logging.getLogger(__name__)

computer_api = flask.Blueprint("computer_api", __name__)


_DISPLAY_UNAVAILABLE_MARKERS = (
    "can't open x display",
    "cannot open display",
    "unable to open display",
    "failed to open display",
    "could not open display",
    "no display",
)


def _is_display_unavailable_error(exc: BaseException) -> bool:
    """Return True when a screenshot failure is 'no usable display', not a 500."""
    import subprocess

    texts = [str(exc).lower()]
    if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
        stderr = exc.stderr
        if isinstance(stderr, bytes):
            stderr = stderr.decode(errors="replace")
        texts.append(stderr.lower())
    return any(
        marker in text for text in texts for marker in _DISPLAY_UNAVAILABLE_MARKERS
    )


def _native_screenshot_available() -> bool:
    """Return True when the native screenshot backend is available.

    Mirrors the logic in ``gptme.tools.screenshot._is_available`` to ensure
    the API endpoint's availability check matches the actual screenshot tool
    backends. scrot is X11-only and needs ``$DISPLAY``; a binary on PATH is
    not enough on a headless host.
    """
    system = platform.system()
    if system == "Linux":
        is_wayland = os.environ.get("XDG_SESSION_TYPE") == "wayland"
        has_display = bool(os.environ.get("DISPLAY"))
        has_wayland_display = bool(os.environ.get("WAYLAND_DISPLAY"))
        has_gnome = bool(shutil.which("gnome-screenshot")) and (
            (is_wayland and has_wayland_display) or has_display
        )
        has_scrot = bool(shutil.which("scrot")) and not is_wayland and has_display
        return has_gnome or has_scrot
    if system == "Darwin":
        return bool(shutil.which("screencapture"))
    return False


def _linux_unavailable_hint() -> str:
    """Actionable 503 body when Linux cannot actually take a screenshot."""
    has_scrot = bool(shutil.which("scrot"))
    has_gnome = bool(shutil.which("gnome-screenshot"))
    is_wayland = os.environ.get("XDG_SESSION_TYPE") == "wayland"
    has_display = bool(os.environ.get("DISPLAY"))
    if not is_wayland and not has_display:
        if has_gnome or has_scrot:
            installed = "gnome-screenshot" if has_gnome else "scrot"
            return (
                f"{installed} is installed but $DISPLAY is unset, so screenshots "
                "cannot be taken. Set DISPLAY to a running X11 server (or start "
                "Xvfb), or use a Wayland session with gnome-screenshot."
            )
    return (
        "No supported Linux screenshot backend available. "
        "Install gnome-screenshot, or install scrot and run under X11/Xvfb."
    )


def _screenshot_available(
    transport: computer_transport.ComputerTransport | None,
) -> bool:
    """Return True when the selected transport can attempt capture."""
    return not _is_native_transport(transport) or _native_screenshot_available()


def _is_native_transport(
    transport: computer_transport.ComputerTransport | None,
) -> bool:
    return transport is None or isinstance(
        transport, computer_transport.NativeComputerTransport
    )


def _local_permission_request() -> bool:
    return flask.request.remote_addr in ("127.0.0.1", "::1")


def _take_screenshot(transport: computer_transport.ComputerTransport | None) -> Path:
    """Take a screenshot and return the path to the saved image file.

    Raises RuntimeError when the screenshot fails.
    """
    from ..tools.screenshot import screenshot as take_native_screenshot

    if transport is None:
        path = take_native_screenshot()
    else:
        path = transport.screenshot()

    if not path.exists():
        raise RuntimeError("Screenshot produced no file")
    return path


@computer_api.route("/api/v2/computer/screenshot")
@require_auth
@api_doc(
    summary="Take screenshot",
    description=(
        "Take a screenshot of the current desktop and return it as a JPEG "
        "(`image/jpeg`). 503 when no display backend is available or "
        "macOS Screen Recording permission is denied."
    ),
    responses={
        200: ["image/jpeg", "image/png"],
        500: ErrorResponse,
        503: ErrorResponse,
    },
    tags=["computer"],
)
def screenshot() -> flask.Response | tuple[flask.Response, int]:
    """Take a screenshot of the current desktop and return it as a JPEG image.

    Returns 503 when no display backend is available or Screen Recording is
    denied. Returns 500 on screenshot failure. On success, returns the image with
    ``Content-Type: image/jpeg``.

    Query parameters
    ----------------
    quality : int, optional
        JPEG quality (1–95, default 80).  Lower values produce smaller
        images with faster polling.
    """
    try:
        transport = computer_transport.get_transport()
        system = platform.system()
        if not _screenshot_available(transport):
            if system == "Linux":
                hint = _linux_unavailable_hint()
            elif system == "Darwin":
                hint = "screencapture not found (unexpected on macOS)"
            else:
                hint = f"Computer-use not supported on {system}"
            return flask.Response(
                response=flask.json.dumps({"error": hint}),
                status=503,
                content_type="application/json",
            )
        if (
            system == "Darwin"
            and _is_native_transport(transport)
            and permission_state("screen_recording") == "denied"
        ):
            return flask.jsonify(
                error="Enable Screen Recording on the Mac running gptme-server"
            ), 503

        quality_raw = flask.request.args.get("quality", "80")
        try:
            quality = max(1, min(95, int(quality_raw)))
        except ValueError:
            quality = 80

        path = _take_screenshot(transport)
        temp_paths = [path]

        try:
            # Convert to JPEG with requested quality using ImageMagick if available,
            # otherwise serve the raw PNG.
            if path.suffix.lower() != ".jpg" and shutil.which("convert"):
                try:
                    import subprocess

                    jpg_fd, jpg_path = tempfile.mkstemp(suffix=".jpg")
                    os.close(jpg_fd)
                    img_path = Path(jpg_path)
                    temp_paths.append(img_path)
                    subprocess.run(
                        [
                            "convert",
                            str(path),
                            "-quality",
                            str(quality),
                            jpg_path,
                        ],
                        check=True,
                        capture_output=True,
                        timeout=10,
                    )
                    content_type = "image/jpeg"
                except Exception:
                    img_path = path
                    content_type = "image/png"
            else:
                img_path = path
                content_type = (
                    "image/jpeg" if path.suffix.lower() == ".jpg" else "image/png"
                )

            data = img_path.read_bytes()
        finally:
            for temp_path in temp_paths:
                temp_path.unlink(missing_ok=True)

        return flask.Response(
            response=data,
            status=200,
            content_type=content_type,
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                "Pragma": "no-cache",
            },
        )
    except Exception as exc:
        logger.exception("Screenshot failed")
        # A missing/dead X display is unavailability (503), not an internal error.
        status = 503 if _is_display_unavailable_error(exc) else 500
        return flask.Response(
            response=flask.json.dumps({"error": str(exc)}),
            status=status,
            content_type="application/json",
        )


@computer_api.route("/api/v2/computer/status")
@require_auth
@api_doc(
    summary="Computer-use status",
    description="Describe which computer-use backends are available.",
    responses={200: ComputerStatusResponse},
    tags=["computer"],
)
def status() -> flask.Response:
    """Return a JSON object describing what computer-use backends are available.

    Response fields
    ---------------
    screenshot_available : bool
        Whether a configured backend is available and Screen Recording is not
        known to be denied. Capture can still fail.
    system : str
        Platform name (Linux / Darwin / Windows).
    display : str | null
        Value of ``$DISPLAY`` on Linux, null elsewhere.
    backends : dict
        Installed backend tools (xdotool, scrot, cliclick, etc.).
    macos_permissions : dict, optional
        Preflight states for the serving process on macOS, with app and request
        context. A remote transport does not use these host permissions.
    """
    system = platform.system()
    display = os.environ.get("DISPLAY") if system == "Linux" else None

    backends: dict[str, bool] = {}
    if system == "Linux":
        backends["xdotool"] = bool(shutil.which("xdotool"))
        backends["scrot"] = bool(shutil.which("scrot"))
        backends["gnome_screenshot"] = bool(shutil.which("gnome-screenshot"))
        backends["imagemagick"] = bool(shutil.which("convert"))
    elif system == "Darwin":
        backends["screencapture"] = bool(shutil.which("screencapture"))
        backends["cliclick"] = bool(shutil.which("cliclick"))
        backends["osascript"] = bool(shutil.which("osascript"))

    try:
        import pyatspi  # noqa: F401

        backends["pyatspi"] = True
    except ImportError:
        if system == "Linux":
            backends["pyatspi"] = False

    try:
        from playwright.sync_api import (
            sync_playwright,  # noqa: F401
        )

        backends["playwright"] = True
    except ImportError:
        backends["playwright"] = False

    screenshot_error = None
    macos_permissions = None
    try:
        transport = computer_transport.get_transport()
        screenshot_available = _screenshot_available(transport)
        if system == "Darwin":
            native = _is_native_transport(transport)
            screen_recording = (
                permission_state("screen_recording") if native else "not_applicable"
            )
            macos_permissions = {
                "screen_recording": screen_recording,
                "accessibility": permission_state("accessibility")
                if native
                else "not_applicable",
                "app": bundled_app_name() if native else None,
                "can_request": native and _local_permission_request(),
            }
            if screen_recording == "denied":
                screenshot_available = False
    except Exception as exc:
        logger.exception("Screenshot availability check failed")
        screenshot_available = False
        screenshot_error = str(exc)

    payload = {
        "screenshot_available": screenshot_available,
        "system": system,
        "display": display,
        "backends": backends,
    }
    if screenshot_error is not None:
        payload["screenshot_error"] = screenshot_error
    if macos_permissions is not None:
        payload["macos_permissions"] = macos_permissions

    return flask.Response(
        response=flask.json.dumps(payload),
        status=200,
        content_type="application/json",
        headers={"Cache-Control": "no-store"},
    )


@computer_api.post("/api/v2/computer/permissions/<permission>")
@require_auth
@api_doc(
    summary="Request a macOS computer permission",
    description="Ask macOS for a native computer permission from a local client.",
    tags=["computer"],
)
def request_permission(permission: str) -> flask.Response | tuple[flask.Response, int]:
    if permission not in ("screen_recording", "accessibility"):
        return flask.jsonify(error="Unknown computer permission"), 404
    if not flask.request.is_json:
        return flask.jsonify(error="Expected a JSON request"), 415
    if not _local_permission_request():
        return flask.jsonify(
            error="Request permission on the Mac running gptme-server"
        ), 403
    if platform.system() != "Darwin" or not _is_native_transport(
        computer_transport.get_transport()
    ):
        return flask.jsonify(
            error="macOS permission does not apply to this backend"
        ), 409
    state = permission_state(cast(Permission, permission), request=True)
    return flask.jsonify(state=state)
