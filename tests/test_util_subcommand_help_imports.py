"""Per-subcommand import budget for `gptme-util <sub> --help`.

test_console_script_imports.py guards each console script, but `gptme-util` is
one script whose subcommands load lazily: `gptme-util review --help` imported the
whole tools package (~90 ms) only to read a constant, and `mcp --help` imported
requests. BUDGET lists the heavy modules each subcommand may still load for its
help (a ratchet: shrink it when a deferral lands; stale entries fail).
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

HEAVY = (
    "gptme.llm",
    "gptme.tools",
    "gptme.config",
    "gptme.message",
    "gptme.logmanager",
    "requests",
    "httpx",
    "tomlkit",
    "yaml",
    "rich",
    "pygments",
    "pydantic",
    "playwright",
)

# subcommand -> heavy modules its --help may load (reason: module-level imports).
BUDGET: dict[str, tuple[str, ...]] = {
    # cmd_mcp imports gptme.config (Config, user config) at module top.
    "mcp": ("gptme.config", "tomlkit"),
}

PROBE = """
import json, sys
sys.argv = ["gptme-util", *sys.argv[1:]]
from gptme.cli.util import main
try:
    main()
except SystemExit as exc:
    if exc.code not in (None, 0):
        raise
print("PROBE:" + json.dumps(sorted(sys.modules)))
"""


def _subcommands() -> list[str]:
    from gptme.cli.util import _LAZY_COMMANDS

    return sorted(_LAZY_COMMANDS)


@pytest.mark.slow
@pytest.mark.parametrize("sub", _subcommands())
def test_util_subcommand_help_import_budget(sub: str) -> None:
    proc = subprocess.run(
        [sys.executable, "-c", PROBE, sub, "--help"],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=ROOT,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-800:]
    line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("PROBE:")), "")
    assert line, proc.stderr[-800:]
    loaded = set(json.loads(line[len("PROBE:") :]))
    tops = {m.split(".")[0] for m in loaded}
    heavy = {m for m in HEAVY if m in loaded or m in tops}
    budget = set(BUDGET.get(sub, ()))
    over = sorted(heavy - budget)
    assert not over, (
        f"gptme-util {sub} --help now loads {over}; defer the import, "
        "or add it to BUDGET with a reason"
    )
    stale = sorted(budget - heavy)
    assert not stale, (
        f"gptme-util {sub} --help no longer loads {stale}; drop it from BUDGET"
    )


@pytest.mark.slow
def test_registry_lazy_requests_compatibility() -> None:
    """Existing requests.get patch targets stay available without eager loading."""
    code = """
import sys
from unittest.mock import patch
from gptme.mcp import registry
assert "requests" not in sys.modules
with patch("gptme.mcp.registry.requests.get") as get:
    registry.requests.get("https://example.invalid")
    get.assert_called_once_with("https://example.invalid")
from requests import RequestException
with (
    patch("requests.get", side_effect=AssertionError("unexpected real requests call")),
    patch("gptme.mcp.registry.requests") as requests_mock,
):
    requests_mock.RequestException = RequestException
    requests_mock.get.return_value.json.side_effect = [
        {"servers": []},
        {"servers": []},
        {"name": "test-server", "description": "patched details"},
    ]
    client = registry.MCPRegistry()
    assert client.search_official_registry("test") == []
    server = client.get_server_details("12345678-1234-1234-1234-123456789012")
    assert server is not None
    assert server.name == "test-server"
    assert requests_mock.get.call_count == 3
try:
    registry.missing_attribute
except AttributeError as exc:
    assert "missing_attribute" in str(exc)
else:
    raise AssertionError("unknown attributes must raise AttributeError")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=ROOT,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.slow
def test_computer_lazy_exports_compatibility() -> None:
    """Risk re-exports and the optional Playwright patch target stay usable."""
    code = """
import importlib.abc
import sys
from unittest.mock import patch
from gptme.cli import cmd_computer
assert "gptme.tools" not in sys.modules
assert "playwright" not in sys.modules

class NoPlaywright(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "playwright" or fullname.startswith("playwright."):
            raise ModuleNotFoundError("browser extra absent")

sys.meta_path.insert(0, NoPlaywright())
assert cmd_computer.sync_playwright is None
with patch("gptme.cli.cmd_computer.sync_playwright", None):
    assert cmd_computer._get_sync_playwright() is None
sentinel = object()
with patch("gptme.cli.cmd_computer.sync_playwright", sentinel):
    assert cmd_computer._get_sync_playwright() is sentinel
assert cmd_computer.sync_playwright is None
from gptme.tools import _computer_gate
for name in cmd_computer.__all__:
    assert getattr(cmd_computer, name) is getattr(_computer_gate, name)
try:
    cmd_computer.missing_attribute
except AttributeError as exc:
    assert "missing_attribute" in str(exc)
else:
    raise AssertionError("unknown attributes must raise AttributeError")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=ROOT,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
