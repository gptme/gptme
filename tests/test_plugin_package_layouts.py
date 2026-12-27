"""Plugin layouts shown in docs/plugins.rst load what they define."""

import importlib
import logging
import sys
import textwrap
from pathlib import Path

import pytest

from gptme.plugins import Plugin, discover_plugins
from gptme.plugins.registry import _folder_plugin_to_gptme_plugin

REGISTER = "import {plugin} as p\ndef register():\n    p.calls.append(__name__)\n"


@pytest.fixture
def make_plugin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request):
    """Write a uniquely named plugin and return it as discovered."""
    name = "layout_" + "".join(c if c.isalnum() else "_" for c in request.node.name)
    monkeypatch.setattr(sys, "path", list(sys.path))

    def make(files: dict[str, str]) -> Plugin:
        root = tmp_path / name
        root.mkdir()
        (root / "__init__.py").write_text("calls = []\n")
        for rel, text in files.items():
            path = root / rel
            path.parent.mkdir(exist_ok=True)
            path.write_text(text.replace("{plugin}", name))
        importlib.invalidate_caches()
        (plugin,) = discover_plugins([tmp_path])
        return plugin

    yield make
    for module in [m for m in sys.modules if m.split(".")[0] == name]:
        del sys.modules[module]


def _registered(plugin: Plugin, kind: str) -> list[str]:
    wrapped = _folder_plugin_to_gptme_plugin(plugin)
    register = getattr(wrapped, f"register_{kind}")
    assert register is not None
    register()
    calls = importlib.import_module(plugin.name).calls
    return sorted(c.removeprefix(plugin.name + ".") for c in calls)


@pytest.mark.parametrize("kind", ["hooks", "commands"])
def test_package_with_only_init(make_plugin, kind: str):
    plugin = make_plugin({f"{kind}/__init__.py": REGISTER})
    assert _registered(plugin, kind) == [kind]


@pytest.mark.parametrize("kind", ["hooks", "commands"])
@pytest.mark.parametrize("init", ["", '"""Docstring."""\n'])
def test_empty_init_registers_each_module(make_plugin, kind: str, init: str):
    plugin = make_plugin(
        {
            f"{kind}/__init__.py": init,
            f"{kind}/one.py": REGISTER,
            f"{kind}/two.py": REGISTER,
            f"{kind}/helper.py": "x = 1\n",
            f"{kind}/_private.py": REGISTER,
        }
    )
    assert _registered(plugin, kind) == [f"{kind}.one", f"{kind}.two"]


@pytest.mark.parametrize("kind", ["hooks", "commands"])
def test_package_register_is_the_only_one_called(make_plugin, kind: str):
    plugin = make_plugin({f"{kind}/__init__.py": REGISTER, f"{kind}/one.py": REGISTER})
    assert _registered(plugin, kind) == [kind]


def test_broken_module_is_named_and_others_still_register(make_plugin, caplog):
    plugin = make_plugin(
        {
            "hooks/__init__.py": "",
            "hooks/bad.py": "import nosuchdep_xyz\n",
            "hooks/good.py": REGISTER,
        }
    )
    with caplog.at_level(logging.WARNING):
        assert _registered(plugin, "hooks") == ["hooks.good"]
    assert "hooks.bad" in caplog.text
    assert "nosuchdep_xyz" in caplog.text


def test_package_without_any_register_warns(make_plugin, caplog):
    plugin = make_plugin({"hooks/__init__.py": "", "hooks/one.py": "x = 1\n"})
    with caplog.at_level(logging.WARNING):
        assert _registered(plugin, "hooks") == []
    assert "has no register() function" in caplog.text


def test_tools_package_with_only_init(make_plugin):
    plugin = make_plugin(
        {
            "tools/__init__.py": textwrap.dedent(
                """
                from gptme.tools.base import ToolSpec
                tool = ToolSpec(name="layout", desc="x")
                """
            )
        }
    )
    assert plugin.tool_modules == [f"{plugin.name}.tools"]


@pytest.mark.parametrize("init", ["", "# Tools init\n", '"""Docstring."""\n'])
def test_package_without_code_is_skipped(make_plugin, init: str):
    assert make_plugin({"tools/__init__.py": init}).tool_modules == []


def test_init_with_syntax_error_is_reported(make_plugin, caplog):
    plugin = make_plugin({"hooks/__init__.py": "def register(:\n"})
    with caplog.at_level(logging.WARNING):
        assert _registered(plugin, "hooks") == []
    assert "Failed to register hooks" in caplog.text
