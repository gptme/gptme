"""The desktop app's content security policy allows what the web UI shows."""

import json
from pathlib import Path

CONF = Path(__file__).parent.parent / "tauri" / "src-tauri" / "tauri.conf.json"


def test_pdf_preview_is_allowed():
    """A PDF is an <object> with a blob URL. Chromium (WebView2 on Windows)
    checks frame-src for it as well as object-src."""
    csp = json.loads(CONF.read_text(encoding="utf-8"))["app"]["security"]["csp"]
    policy = {name: rest for name, *rest in map(str.split, csp.split(";"))}
    assert "blob:" in policy["object-src"]
    assert "blob:" in policy["frame-src"]
