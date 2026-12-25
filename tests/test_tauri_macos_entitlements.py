"""The macOS app must let its bundled gptme-server load its own libraries.

Tauri re-signs the server with the hardened runtime and only the entitlements
named in tauri.conf.json. PyInstaller signs the libraries inside it ad hoc, and
macOS refuses to load those unless library validation is disabled.
"""

import json
import plistlib
from pathlib import Path

TAURI_DIR = Path(__file__).resolve().parents[1] / "tauri/src-tauri"


def test_bundled_server_may_load_adhoc_signed_libraries() -> None:
    config = json.loads((TAURI_DIR / "tauri.conf.json").read_text())
    path = TAURI_DIR / config["bundle"]["macOS"]["entitlements"]
    entitlements = plistlib.loads(path.read_bytes())
    assert entitlements["com.apple.security.cs.disable-library-validation"] is True
