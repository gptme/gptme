"""Folder plugins match ``[plugins].enabled`` like entry-point plugins.

Entry-point discovery normalizes names (hyphen/underscore- and case-insensitive).
Folder-based discovery used exact string equality, so a contrib plugin folder
such as ``gptme-tts`` was silently skipped by ``enabled = ["gptme_tts"]``.
"""

import sys
from pathlib import Path

import pytest

from gptme.commands.meta import (
    _collect_plugin_entries,
    _complete_plugin,
    _find_plugin_entry,
)
from gptme.config import Config, PluginsConfig, get_config, set_config
from gptme.config.user import UserConfig
from gptme.lessons.index import LessonIndex
from gptme.plugins import (
    GptmePlugin,
    _plugin_cache,
    get_plugin_tool_modules,
    register_plugin_commands,
    register_plugin_hooks,
)
from gptme.plugins.entrypoints import _normalize
from gptme.plugins.registry import clear_registry, discover_all_plugins


def _flat(root: Path, name: str, *, lessons: bool = False) -> Path:
    d = root / name
    (d / "tools").mkdir(parents=True)
    (d / "__init__.py").write_text("")
    (d / "tools" / "__init__.py").write_text("")
    (d / "tools" / "t.py").write_text("")
    if lessons:
        (d / "lessons").mkdir()
        (d / "lessons" / "l.md").write_text("---\nmatch:\n  keywords: [x]\n---\n# x\n")
    return d


def _src(root: Path, dirname: str, pkg: str) -> Path:
    d = root / dirname
    p = d / "src" / pkg
    p.mkdir(parents=True)
    (d / "pyproject.toml").write_text(f'[project]\nname = "{dirname}"\n')
    (p / "__init__.py").write_text("")
    return d


def _marker_module(path: Path, marker: Path) -> None:
    path.write_text(
        "from pathlib import Path\n"
        f"def register():\n    Path({str(marker)!r}).write_text('x')\n"
    )


def _drop_plugin_modules() -> None:
    # Folder plugins are imported by name; drop stale modules from earlier tmp dirs.
    for name in list(sys.modules):
        if name.split(".")[0].startswith(("nrm_", "gptme_tts")):
            del sys.modules[name]


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    # Discovery prepends plugin dirs to sys.path; keep the tmp dirs out of other tests.
    monkeypatch.setattr(sys, "path", list(sys.path))
    _plugin_cache.clear()
    clear_registry()
    _drop_plugin_modules()
    yield
    _drop_plugin_modules()
    _plugin_cache.clear()
    clear_registry()


def _set(paths: list[Path], enabled: list[str]) -> None:
    set_config(
        Config(
            user=UserConfig(
                plugins=PluginsConfig(paths=[str(p) for p in paths], enabled=enabled)
            ),
            project=None,
        )
    )


def test_normalize_alias_is_shared_helper():
    from gptme.plugins.plugin import normalize_plugin_name

    assert _normalize is normalize_plugin_name
    assert normalize_plugin_name("GPTME-TTS") == "gptme_tts"


@pytest.mark.parametrize(
    ("folder", "enabled"),
    [
        ("gptme-tts", "gptme_tts"),
        ("gptme-tts", "GPTME-TTS"),
        ("nrm_my_plugin", "nrm-my-plugin"),
        ("nrm_my_plugin", "Nrm_My_Plugin"),
    ],
)
def test_tool_modules_match_normalized_allowlist(tmp_path, folder, enabled):
    plugins = tmp_path / "plugins"
    if "-" in folder:
        _src(plugins, folder, folder.replace("-", "_"))
        want = folder.replace("-", "_")
    else:
        _flat(plugins, folder)
        want = f"{folder}.tools"
    _flat(plugins, "nrm_other_plugin")

    mods = get_plugin_tool_modules([plugins], enabled_plugins=[enabled])
    assert mods == [want]


def test_tool_modules_empty_allowlist_enables_all(tmp_path):
    plugins = tmp_path / "plugins"
    _flat(plugins, "a_one")
    _flat(plugins, "b_two")
    assert len(get_plugin_tool_modules([plugins], enabled_plugins=[])) == 2
    assert len(get_plugin_tool_modules([plugins], enabled_plugins=None)) == 2


def test_register_hooks_and_commands_match_normalized_allowlist(tmp_path):
    plugins = tmp_path / "plugins"
    d = _flat(plugins, "nrm_my_plugin")
    hook_marker = tmp_path / "hook"
    cmd_marker = tmp_path / "cmd"
    (d / "hooks").mkdir()
    (d / "hooks" / "h.py").write_text("")
    _marker_module(d / "hooks" / "__init__.py", hook_marker)
    (d / "commands").mkdir()
    (d / "commands" / "c.py").write_text("")
    _marker_module(d / "commands" / "__init__.py", cmd_marker)

    register_plugin_hooks([plugins], enabled_plugins=["nrm-other-plugin"])
    register_plugin_commands([plugins], enabled_plugins=["nrm-other-plugin"])
    assert not hook_marker.exists()
    assert not cmd_marker.exists()

    register_plugin_hooks([plugins], enabled_plugins=["nrm-my-plugin"])
    register_plugin_commands([plugins], enabled_plugins=["NRM_MY_PLUGIN"])
    assert hook_marker.exists()
    assert cmd_marker.exists()


def test_discover_all_plugins_matches_normalized_folder_names(tmp_path):
    plugins = tmp_path / "plugins"
    _src(plugins, "gptme-tts", "gptme_tts")
    _flat(plugins, "nrm_my_plugin")
    _flat(plugins, "nrm_other_plugin")

    names = {
        p.name for p in discover_all_plugins([plugins], ["gptme_tts", "nrm-my-plugin"])
    }
    assert "gptme-tts" in names
    assert "nrm_my_plugin" in names
    assert "nrm_other_plugin" not in names


def test_discover_all_plugins_empty_allowlist_loads_no_folder_plugins(tmp_path):
    """``discover_all_plugins`` treats ``[]`` as an empty allowlist (unlike the
    folder helpers, where ``[]`` means all). Normalization must not change that."""
    plugins = tmp_path / "plugins"
    _flat(plugins, "nrm_my_plugin")
    folder_names = {"nrm_my_plugin"}
    assert not folder_names & {p.name for p in discover_all_plugins([plugins], [])}
    assert folder_names <= {p.name for p in discover_all_plugins([plugins], None)}


def test_lesson_index_matches_normalized_allowlist(tmp_path):
    plugins = tmp_path / "plugins"
    tts = _src(plugins, "gptme-tts", "gptme_tts")
    (tts / "lessons").mkdir()
    other = _flat(plugins, "nrm_other_plugin", lessons=True)

    _set([plugins], ["gptme_tts"])
    dirs = {p.resolve() for p in LessonIndex._default_dirs()}
    assert (tts / "lessons").resolve() in dirs
    assert (other / "lessons").resolve() not in dirs


def test_plugin_command_status_matches_normalized_allowlist(tmp_path):
    plugins = tmp_path / "plugins"
    _src(plugins, "gptme-tts", "gptme_tts")
    _flat(plugins, "nrm_my_plugin")
    _set([plugins], ["gptme_tts", "nrm-my-plugin"])

    entries, _, _ = _collect_plugin_entries(
        Config(
            user=UserConfig(
                plugins=PluginsConfig(
                    paths=[str(plugins)], enabled=["gptme_tts", "nrm-my-plugin"]
                )
            ),
            project=None,
        )
    )
    status = {e.name: e.enabled for e in entries if e.source == "folder"}
    assert status == {"gptme-tts": True, "nrm_my_plugin": True}

    completions = dict(_complete_plugin("", ["info"]))
    assert "(disabled)" not in completions["gptme-tts"]
    assert "(disabled)" not in completions["nrm_my_plugin"]


def test_plugin_command_still_reports_disabled_folder_plugin(tmp_path):
    plugins = tmp_path / "plugins"
    _src(plugins, "gptme-tts", "gptme_tts")
    _flat(plugins, "nrm_other_plugin")
    entries, _, _ = _collect_plugin_entries(
        Config(
            user=UserConfig(
                plugins=PluginsConfig(
                    paths=[str(plugins)], enabled=["nrm-other-plugin"]
                )
            ),
            project=None,
        )
    )
    status = {e.name: e.enabled for e in entries if e.source == "folder"}
    assert status == {"gptme-tts": False, "nrm_other_plugin": True}


# -- [plugins].paths pointing directly at a src-layout project --


@pytest.mark.parametrize("enabled", ["nrm-warpgrep", "nrm_warpgrep", "nrm_warp_grep"])
def test_direct_src_layout_path_accepts_directory_and_package_name(tmp_path, enabled):
    """The directory name enables the plugin whether ``paths`` names it or its parent."""
    project = _src(tmp_path, "nrm-warpgrep", "nrm_warp_grep")
    hooks = project / "src" / "nrm_warp_grep" / "hooks"
    hooks.mkdir()
    (hooks / "__init__.py").write_text("")
    marker = tmp_path / "hook-ran"
    _marker_module(hooks / "h.py", marker)
    (hooks / "__init__.py").write_text("from .h import register\n")
    (project / "lessons").mkdir()
    (project / "lessons" / "l.md").write_text(
        "---\nmatch:\n  keywords: [x]\n---\n# x\n"
    )

    assert get_plugin_tool_modules([project], enabled_plugins=[enabled]) == [
        "nrm_warp_grep"
    ]
    register_plugin_hooks([project], enabled_plugins=[enabled])
    assert marker.exists()
    # The package name stays the plugin's name: entry-point dedup compares it.
    assert [
        p.name
        for p in discover_all_plugins([project], enabled_plugins=[enabled])
        if p.name.startswith("nrm")
    ] == ["nrm_warp_grep"]

    _set([project], [enabled])
    assert project / "lessons" in LessonIndex._default_dirs()
    entries, _, _ = _collect_plugin_entries(get_config())
    assert {e.name: e.enabled for e in entries}["nrm_warp_grep"] is True
    found = _find_plugin_entry(entries, enabled)
    assert found is not None
    assert found.name == "nrm_warp_grep"


def test_direct_path_through_symlink_uses_the_configured_name(
    tmp_path, requires_symlinks
):
    """A symlinked project is named after the link, as through its parent path."""
    project = _src(tmp_path, "nrm-checkout", "nrm_warp_grep")
    (project / "lessons").mkdir()
    (project / "lessons" / "l.md").write_text("# x\n")
    links = tmp_path / "plugins"
    links.mkdir()
    for name in ("nrm-first", "nrm-second"):
        (links / name).symlink_to(project, target_is_directory=True)

    # Both links share a target, so a cache keyed by it alone would mix them up.
    for name in ("nrm-first", "nrm-second"):
        assert get_plugin_tool_modules([links / name], enabled_plugins=[name]) == [
            "nrm_warp_grep"
        ]
        _set([links / name], [name])
        dirs = {d.resolve() for d in LessonIndex._default_dirs()}
        assert (project / "lessons").resolve() in dirs


@pytest.mark.parametrize(
    ("enabled", "loaded"),
    [
        # One listed name loads one plugin: the installed entry point.
        (["nrm-warpgrep"], ["nrm_warpgrep"]),
        (["nrm_warp_grep"], ["nrm_warp_grep"]),
    ],
)
def test_directory_name_does_not_load_folder_and_entry_point(
    tmp_path, monkeypatch, enabled, loaded
):
    project = _src(tmp_path, "nrm-warpgrep", "nrm_warp_grep")

    def entry_points(allowed, errors=None):
        # Entry-point discovery matches the entry-point name here.
        listed = {_normalize(name) for name in allowed}
        plugin = GptmePlugin(name="nrm_warpgrep")
        return (plugin,) if plugin.name in listed else ()

    monkeypatch.setattr(
        "gptme.plugins.registry.discover_entrypoint_plugins", entry_points
    )
    plugins = discover_all_plugins([project], enabled_plugins=enabled)
    assert [p.name for p in plugins if p.name.startswith("nrm")] == loaded


def test_direct_src_layout_path_still_honours_allowlist(tmp_path):
    project = _src(tmp_path, "nrm-warpgrep", "nrm_warp_grep")
    assert get_plugin_tool_modules([project], enabled_plugins=["nrm-other"]) == []


_TOOL = "from gptme.tools.base import ToolSpec\ntool = ToolSpec(name={!r}, desc='x')\n"


@pytest.mark.parametrize("via_parent", [False, True])
@pytest.mark.parametrize(
    "location", ["__init__.py", "tools/__init__.py", "tools/t.py", "bare/tools/t.py"]
)
def test_src_layout_tools_load_from_direct_and_parent_path(
    tmp_path, via_parent, location
):
    """A direct path loaded only ``tools/`` submodules, dropping all other tools."""
    from gptme.tools import _discover_tools

    pkg = "nrm_" + location.replace("/", "_").replace(".", "_") + str(int(via_parent))
    project = _src(tmp_path, "nrm-project", pkg)
    root = project / "src" / pkg
    if location != "__init__.py":
        (root / "tools").mkdir()
        # "bare" is a tools/ directory without __init__.py
        if not location.startswith("bare/"):
            (root / "tools" / "__init__.py").write_text("")
    (root / location.removeprefix("bare/")).write_text(_TOOL.format("nrm_tool"))

    mods = get_plugin_tool_modules([tmp_path if via_parent else project])
    assert [t.name for t in _discover_tools(mods)] == ["nrm_tool"]
