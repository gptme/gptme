"""Tool discovery must not eagerly import PIL or requests.

`gptme` start, `gptme --help` and `gptme-util tools list` import every
built-in tool module. PIL (~25 ms) is only needed to view an image and
requests (~25 ms with urllib3/charset_normalizer) only to fetch a URL, so
neither may be imported as a side effect of tool discovery.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = str(Path(__file__).parent.parent)


def _run(code: str, tmp_path: Path) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "PYTHONPATH": _REPO_ROOT,
        "HOME": str(tmp_path),
        "GPTME_MCP_IMPORT": "0",
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "XDG_DATA_HOME": str(tmp_path / "data"),
        "XDG_STATE_HOME": str(tmp_path / "state"),
        "GPTME_LOGS_HOME": str(tmp_path / "logs"),
    }
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        env=env,
        timeout=120,
    )


@pytest.mark.slow
@pytest.mark.parametrize("module", ["PIL", "requests"])
def test_tool_discovery_does_not_import(module: str, tmp_path: Path) -> None:
    code = f"""
import sys
from gptme.tools import get_available_tools
tools = get_available_tools(include_mcp=False)
names = {{t.name for t in tools}}
assert "vision" in names, names
# Browser availability depends on optional backends, but discovery imports it.
assert "gptme.tools.browser" in sys.modules
print("LOADED" if {module!r} in sys.modules else "ABSENT")
"""
    result = _run(code, tmp_path)
    assert result.returncode == 0, result.stderr
    # NB: other gptme modules (e.g. llm_openai) may import requests on their
    # own; this asserts only the tool-discovery path stays clean.
    assert result.stdout.strip().endswith("ABSENT"), result.stdout + result.stderr


@pytest.mark.slow
def test_lazy_requests_attribute_resolves(tmp_path: Path) -> None:
    code = """
import sys
import gptme.tools.browser as b
assert "requests" not in sys.modules
assert b.requests.Session is not None   # first use imports it
assert "requests" in sys.modules
"""
    result = _run(code, tmp_path)
    assert result.returncode == 0, result.stderr


def test_view_image_still_works(tmp_path: Path) -> None:
    from PIL import Image

    from gptme.tools.vision import view_image

    p = tmp_path / "x.png"
    Image.new("RGB", (8, 8), "red").save(p)
    msg = view_image(p)
    assert "Image size: 8x8" in msg.content
