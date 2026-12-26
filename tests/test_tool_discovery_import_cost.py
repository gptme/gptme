"""Tool discovery must not eagerly import PIL or requests.

`gptme` start, `gptme --help` and `gptme-util tools list` import every
built-in tool module. PIL (~25 ms) is only needed to view an image and
requests (~25 ms with urllib3/charset_normalizer) only to fetch a URL, so
neither may be imported as a side effect of tool discovery.
"""

import json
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


def test_builtin_tool_manifest_matches_full_discovery(tmp_path: Path) -> None:
    """Keep gptme/_tool_manifest.py strictly in sync with gptme/tools/.

    Discovery runs in a fresh interpreter: conftest's autouse ``exclude_gh_tool``
    swaps the gh spec for a disabled-by-default copy in this process, and the
    manifest must match the shipped specs, not the test-patched ones.
    """
    code = """
import importlib, json, pkgutil
import gptme.tools
from gptme._tool_manifest import BUILTIN_TOOLS, NON_TOOL_MODULES
from gptme.tools.base import _iter_tool_specs

errors = []
discovered = {}
for _, name, _ in pkgutil.iter_modules(gptme.tools.__path__):
    if name.startswith("_"):
        continue
    full = f"gptme.tools.{name}"
    specs = list(_iter_tool_specs(importlib.import_module(full)))
    if not specs:
        if name not in NON_TOOL_MODULES:
            errors.append(f"{full} exports no ToolSpec; add {name!r} to NON_TOOL_MODULES")
        continue
    if name in NON_TOOL_MODULES:
        errors.append(f"{full} exports ToolSpecs; remove {name!r} from NON_TOOL_MODULES")
    for spec in specs:
        discovered[spec.name] = [
            full,
            bool(spec.disabled_by_default),
            not callable(spec.available) and bool(spec.available),
            list(spec.requires_tools),
        ]
actual = {
    name: [e.module, e.disabled_by_default, e.always_available, list(e.requires_tools)]
    for name, e in BUILTIN_TOOLS.items()
}
for name in sorted(set(actual) | set(discovered)):
    if actual.get(name) != discovered.get(name):
        errors.append(f"{name}: manifest={actual.get(name)} discovered={discovered.get(name)}")
print(json.dumps(errors))
"""
    result = _run(code, tmp_path)
    assert result.returncode == 0, result.stderr
    errors = json.loads(result.stdout.strip().splitlines()[-1])
    assert not errors, (
        "gptme/_tool_manifest.py drifted from gptme/tools/:\n" + "\n".join(errors)
    )


def test_cli_help_static_matches_dynamic(tmp_path: Path) -> None:
    """Keep gptme/cli/_help_static.py in sync with live commands and recommended models."""
    code = """
from gptme.cli._help_static import (
    format_cli_help_commands,
    format_cli_help_model_examples,
)
from gptme.commands import _gen_help
from gptme.llm.models import get_recommended_model

static_cmds = format_cli_help_commands()
live_cmds = "\\n".join(_gen_help(incl_langtags=False))
assert static_cmds == live_cmds, f"Static help drifted:\\n{static_cmds}\\n---\\n{live_cmds}"

expected_models = (
    f"openai/{get_recommended_model('openai')}, "
    f"anthropic/{get_recommended_model('anthropic')}"
)
assert format_cli_help_model_examples() == expected_models
"""
    result = _run(code, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.slow
def test_gptme_help_skips_heavy_imports(tmp_path: Path) -> None:
    """`gptme --help` must not import llm, commands, httpx, or heavy tool modules."""
    code = """
import sys
from click.testing import CliRunner
from gptme.cli.main import main
res = CliRunner().invoke(main, ["--help"])
assert res.exit_code == 0, res.output
assert "Available commands:" in res.output
assert "shell" in res.output
bad = [
    m for m in (
        "gptme.llm",
        "gptme.commands",
        "httpx",
        "gptme.tools.computer",
        "gptme.tools.autocommit",
        "gptme.tools.subagent",
    )
    if m in sys.modules
]
assert not bad, f"gptme --help imported heavy modules: {bad}"
"""
    result = _run(code, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.slow
def test_get_toolchain_explicit_allowlist_is_lazy(tmp_path: Path) -> None:
    """Selecting explicit built-in tools must not import unrelated tool modules."""
    code = """
import sys
from gptme.tools import get_toolchain
tools = get_toolchain(["shell", "save"], include_mcp=False)
assert {t.name for t in tools} == {"shell", "save"}
bad = [
    m for m in (
        "gptme.tools.computer",
        "gptme.tools.browser",
        "gptme.tools.subagent",
        "gptme.tools.autocommit",
    )
    if m in sys.modules
]
assert not bad, f"lazy get_toolchain imported unrelated modules: {bad}"
"""
    result = _run(code, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr


def test_help_static_honors_config_tool_modules_and_entry_point_plugins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`get_cli_help_available_tools()` respects config.toml TOOL_MODULES and plugins."""
    import importlib.metadata
    from types import SimpleNamespace

    from gptme.cli import _help_static

    cfg_dir = tmp_path / "xdg_cfg" / "gptme"
    cfg_dir.mkdir(parents=True)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg_cfg"))
    monkeypatch.delenv("TOOL_MODULES", raising=False)
    monkeypatch.chdir(tmp_path)

    # 1. Third-party entry-point plugin tool appears in help list.
    fake_tool = SimpleNamespace(name="tts_custom", is_available=True)
    fake_plugin = SimpleNamespace(tools=[fake_tool], tool_modules=[], provider=None)
    fake_ep = SimpleNamespace(
        name="tts_custom",
        value="custom_pkg.tts:plugin",
        load=lambda: fake_plugin,
    )
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda **kw: [fake_ep])
    names = _help_static.get_cli_help_available_tools()
    assert "tts_custom" in names
    assert "shell" in names

    # 2. Custom [env].TOOL_MODULES in config.toml falls back to get_available_tools.
    (cfg_dir / "config.toml").write_text(
        '[env]\nTOOL_MODULES = "gptme.tools,custom.tools"\n', encoding="utf-8"
    )
    sentinel = SimpleNamespace(name="from_custom_tool_modules", is_available=True)
    monkeypatch.setattr(
        "gptme.tools.get_available_tools", lambda *, include_mcp=False: [sentinel]
    )
    assert _help_static.get_cli_help_available_tools() == ["from_custom_tool_modules"]


def test_default_get_toolchain_loads_disabled_builtin_required_by_plugin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default get_toolchain(..., include_mcp=False) lazily loads required disabled built-ins."""
    from types import SimpleNamespace

    import gptme.tools as tools_mod
    from gptme.tools.base import ToolSpec

    plugin_tool = ToolSpec(
        name="plugin_needing_read",
        desc="Plugin tool that requires disabled-by-default built-in 'read'",
        requires_tools=["read"],
    )
    fake_plugin = SimpleNamespace(
        name="fake", tools=[plugin_tool], tool_modules=[], provider=None
    )
    monkeypatch.setattr("gptme.plugins.registry.get_all_plugins", lambda: [fake_plugin])
    tools = tools_mod.get_toolchain(None, include_mcp=False, strict=True)
    names = {t.name for t in tools}
    assert "plugin_needing_read" in names
    assert "read" in names


def test_enable_hint_manifest_fallback_respects_glob_allowlist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Manifest fallback uses tool_matches_allowlist so globs don't emit bogus hints."""
    import gptme.tools as tools_mod

    monkeypatch.setattr(tools_mod, "_get_loaded_tools", lambda: [])
    monkeypatch.setattr(tools_mod, "_get_available_tools_cache", lambda: None)
    monkeypatch.setattr(tools_mod, "get_session_allowlist", lambda: ["hash*", "read"])

    # hashline_edit is matched by 'hash*', so no bogus '+hashline_edit' hint.
    assert tools_mod._enable_hint_for_disabled_tool("hashline_edit") == ""
    # computer is NOT matched by ['hash*', 'read'], so it gets the enable hint.
    assert "+computer" in tools_mod._enable_hint_for_disabled_tool("computer")


def test_help_static_plugin_tool_modules_and_unprobed_dynamic_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Entry-point `tool_modules` are discovered, hook plugins are skipped, and a
    dynamic built-in without a lightweight probe falls back to importing its module."""
    import importlib
    import importlib.metadata
    from types import SimpleNamespace

    import gptme.tools
    from gptme.cli import _help_static

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg_cfg"))
    monkeypatch.delenv("TOOL_MODULES", raising=False)
    monkeypatch.chdir(tmp_path)

    loaded_hooks: list[str] = []

    def _hook_load():
        loaded_hooks.append("hook")

    hook_ep = SimpleNamespace(name="h", value="gptme.hooks.x:plugin", load=_hook_load)

    def _broken_load():
        raise RuntimeError("plugin import failed")

    broken_ep = SimpleNamespace(name="b", value="broken_pkg:plugin", load=_broken_load)
    plugin = SimpleNamespace(
        tools=[], tool_modules=["custom_pkg.tools", "custom_pkg.tools"]
    )
    plugin_ep = SimpleNamespace(
        name="p", value="custom_pkg:plugin", load=lambda: plugin
    )
    monkeypatch.setattr(
        importlib.metadata, "entry_points", lambda **kw: [hook_ep, broken_ep, plugin_ep]
    )
    discovered_with: list[list[str]] = []

    def fake_discover(modules: list[str]) -> list[SimpleNamespace]:
        discovered_with.append(list(modules))
        return [
            SimpleNamespace(name="from_plugin_module", is_available=True),
            SimpleNamespace(name="unavailable_plugin_tool", is_available=False),
        ]

    monkeypatch.setattr(gptme.tools, "_discover_tools", fake_discover)
    # No lightweight probe: each dynamic built-in is resolved by importing it.
    monkeypatch.setattr(
        _help_static, "_check_dynamic_builtin_available", lambda n: None
    )
    imported: list[str] = []
    real_import = importlib.import_module
    dynamic = {
        "gptme.tools." + n
        for n in ("browser", "morph", "precommit", "rag", "screenshot", "tmux")
    }

    def fake_import(name: str, package: str | None = None):
        if name not in dynamic:
            return real_import(name, package)
        imported.append(name)
        if name == "gptme.tools.tmux":
            raise ImportError("broken optional dependency")
        return SimpleNamespace(
            tool=SimpleNamespace(name=name.rsplit(".", 1)[1], is_available=True)
        )

    monkeypatch.setattr("importlib.import_module", fake_import)
    real_iter = gptme.tools.base._iter_tool_specs
    monkeypatch.setattr(
        "gptme.tools.base._iter_tool_specs",
        lambda mod: [mod.tool] if isinstance(mod, SimpleNamespace) else real_iter(mod),
    )

    names = _help_static.get_cli_help_available_tools()

    assert loaded_hooks == []  # gptme.hooks.* entry points provide no tools
    assert discovered_with == [["custom_pkg.tools"]]
    assert "from_plugin_module" in names
    assert "unavailable_plugin_tool" not in names
    assert "gptme.tools.browser" in imported
    assert "browser" in names
    assert "tmux" not in names  # import failure is skipped, not raised
