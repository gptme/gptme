"""Regression tests for /plugin command, completer, and plugin lesson discovery."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gptme.commands.base import CommandContext
from gptme.commands.meta import _complete_plugin, cmd_plugin
from gptme.config import (
    Config,
    PluginsConfig,
    ProjectConfig,
    get_config,
    set_config,
)
from gptme.config.user import UserConfig
from gptme.lessons.index import LessonIndex
from gptme.plugins import GptmePlugin, _plugin_cache
from gptme.plugins.registry import _all_plugins, clear_registry
from gptme.tools.base import ToolSpec


def _make_plugin(root: Path, name: str, *, with_lessons: bool = False) -> Path:
    plugin_dir = root / name
    (plugin_dir / "tools").mkdir(parents=True)
    (plugin_dir / "__init__.py").write_text("")
    if with_lessons:
        lessons_dir = plugin_dir / "lessons"
        lessons_dir.mkdir()
        (lessons_dir / f"{name}.md").write_text(
            f"---\nmatch:\n  keywords: [{name}]\n---\n# {name}\n"
        )
    return plugin_dir


def _make_ep(
    name: str,
    value: str,
    *,
    dist_name: str | None = None,
    dist_version: str = "0.1.0",
) -> MagicMock:
    ep = MagicMock()
    ep.name = name
    ep.value = value
    ep.module = value.split(":")[0]
    ep.dist = (
        SimpleNamespace(name=dist_name, version=dist_version)
        if dist_name is not None
        else None
    )
    return ep


def _ctx(*args: str) -> CommandContext:
    return CommandContext(args=list(args), full_args=" ".join(args), manager=None)  # type: ignore[arg-type]


@pytest.fixture(autouse=True)
def _restore_config_and_plugin_cache(monkeypatch):
    original = get_config()
    _plugin_cache.clear()
    clear_registry()
    # Isolate tests from any third-party gptme.plugins packages installed in the venv.
    monkeypatch.setattr("importlib.metadata.entry_points", lambda **kwargs: [])
    try:
        yield
    finally:
        set_config(original)
        _plugin_cache.clear()
        clear_registry()


def test_plugin_list_discovers_user_config_plugins(tmp_path, capsys):
    """User-level [plugins].paths must be visible to /plugin list even without project config."""
    user_plugins = tmp_path / "user_plugins"
    _make_plugin(user_plugins, "user_only_plugin")

    set_config(
        Config(
            user=UserConfig(plugins=PluginsConfig(paths=[str(user_plugins)])),
            project=None,
        )
    )

    cmd_plugin(_ctx("list"))
    out = capsys.readouterr().out
    assert "Discovered 1 plugin(s):" in out
    assert "user_only_plugin" in out


def test_plugin_info_discovers_user_config_plugins(tmp_path, capsys):
    """User-level [plugins].paths must be visible to /plugin info <name>."""
    user_plugins = tmp_path / "user_plugins"
    plugin_dir = _make_plugin(user_plugins, "user_info_plugin")

    set_config(
        Config(
            user=UserConfig(plugins=PluginsConfig(paths=[str(user_plugins)])),
            project=None,
        )
    )

    cmd_plugin(_ctx("info", "user_info_plugin"))
    out = capsys.readouterr().out
    assert "Plugin: user_info_plugin" in out
    assert str(plugin_dir) in out


def test_plugin_completer_discovers_user_config_plugins(tmp_path):
    """/plugin info <TAB> must complete plugin names from user-level [plugins].paths."""
    user_plugins = tmp_path / "user_plugins"
    _make_plugin(user_plugins, "alpha_user_plugin")
    _make_plugin(user_plugins, "beta_user_plugin")

    set_config(
        Config(
            user=UserConfig(plugins=PluginsConfig(paths=[str(user_plugins)])),
            project=None,
        )
    )

    all_names = [name for name, _ in _complete_plugin("", ["info"])]
    assert set(all_names) == {"alpha_user_plugin", "beta_user_plugin"}

    filtered = [name for name, _ in _complete_plugin("al", ["info"])]
    assert filtered == ["alpha_user_plugin"]


def test_plugin_commands_layer_user_and_project_plugins(tmp_path, capsys):
    """User and project [plugins].paths are merged and deduplicated."""
    user_plugins = tmp_path / "user_plugins"
    project_plugins = tmp_path / "project_plugins"
    shared_plugins = tmp_path / "shared_plugins"
    _make_plugin(user_plugins, "from_user")
    _make_plugin(project_plugins, "from_project")
    _make_plugin(shared_plugins, "from_shared")

    set_config(
        Config(
            user=UserConfig(
                plugins=PluginsConfig(paths=[str(user_plugins), str(shared_plugins)])
            ),
            project=ProjectConfig(
                plugins=PluginsConfig(
                    paths=[str(shared_plugins), str(project_plugins)]
                ),
                _workspace=tmp_path,
            ),
        )
    )

    cmd_plugin(_ctx("list"))
    out = capsys.readouterr().out
    assert "Discovered 3 plugin(s):" in out
    assert "from_user" in out
    assert "from_shared" in out
    assert "from_project" in out

    names = [name for name, _ in _complete_plugin("", ["info"])]
    assert names == ["from_user", "from_shared", "from_project"]


def test_plugin_commands_resolve_project_relative_path_against_workspace(
    tmp_path, monkeypatch, capsys
):
    """Relative project [plugins].paths resolve against project._workspace, not CWD."""
    workspace = tmp_path / "workspace"
    other_cwd = tmp_path / "other_cwd"
    other_cwd.mkdir()
    _make_plugin(workspace / "local_plugins", "ws_rel_plugin")

    set_config(
        Config(
            user=UserConfig(),
            project=ProjectConfig(
                plugins=PluginsConfig(paths=["local_plugins"]),
                _workspace=workspace,
            ),
        )
    )
    monkeypatch.chdir(other_cwd)

    cmd_plugin(_ctx("list"))
    out = capsys.readouterr().out
    assert "ws_rel_plugin" in out

    cmd_plugin(_ctx("info", "ws_rel_plugin"))
    info_out = capsys.readouterr().out
    assert "Plugin: ws_rel_plugin" in info_out

    assert [name for name, _ in _complete_plugin("", ["info"])] == ["ws_rel_plugin"]


def test_lesson_index_discovers_user_plugin_lessons(tmp_path):
    """LessonIndex._default_dirs() must include lessons/ from user-configured plugins."""
    user_plugins = tmp_path / "user_plugins"
    plugin_dir = _make_plugin(user_plugins, "user_lesson_plugin", with_lessons=True)

    set_config(
        Config(
            user=UserConfig(plugins=PluginsConfig(paths=[str(user_plugins)])),
            project=None,
        )
    )

    discovered = {p.resolve() for p in LessonIndex._default_dirs()}
    assert (plugin_dir / "lessons").resolve() in discovered


def test_lesson_index_plugin_lessons_respects_enabled_allowlist(tmp_path):
    """LessonIndex._default_dirs() must skip lessons from plugins excluded by [plugins].enabled."""
    project_plugins = tmp_path / "project_plugins"
    allowed_dir = _make_plugin(project_plugins, "allowed_plugin", with_lessons=True)
    blocked_dir = _make_plugin(project_plugins, "blocked_plugin", with_lessons=True)

    set_config(
        Config(
            user=UserConfig(),
            project=ProjectConfig(
                plugins=PluginsConfig(
                    paths=[str(project_plugins)],
                    enabled=["allowed_plugin"],
                ),
                _workspace=tmp_path,
            ),
        )
    )

    discovered = {p.resolve() for p in LessonIndex._default_dirs()}
    assert (allowed_dir / "lessons").resolve() in discovered
    assert (blocked_dir / "lessons").resolve() not in discovered


def test_plugin_list_no_paths_configured(capsys):
    """Empty plugin config prints guidance mentioning config.toml and gptme.toml."""
    set_config(Config(user=UserConfig(), project=None))

    cmd_plugin(_ctx("list"))
    out = capsys.readouterr().out
    assert "No plugin paths configured." in out
    assert "config.toml" in out
    assert "gptme.toml" in out


def test_plugin_list_shows_enabled_and_disabled_status(tmp_path, capsys):
    """/plugin list reports enabled vs disabled status when [plugins].enabled is set."""
    plugins_dir = tmp_path / "plugins"
    _make_plugin(plugins_dir, "alpha")
    _make_plugin(plugins_dir, "beta")

    set_config(
        Config(
            user=UserConfig(
                plugins=PluginsConfig(paths=[str(plugins_dir)], enabled=["alpha"])
            ),
            project=None,
        )
    )

    cmd_plugin(_ctx("list"))
    out = capsys.readouterr().out
    assert "Discovered 2 plugin(s) (1 enabled, 1 disabled):" in out
    # Folder plugins are listed in filesystem order, so match each by name.
    assert "\n  alpha\n    status: enabled\n" in out
    assert "\n  beta\n    status: disabled (not in [plugins].enabled)\n" in out


def test_plugin_info_shows_enabled_and_disabled_status(tmp_path, capsys):
    """/plugin info reports source and enabled/disabled status for folder plugins."""
    plugins_dir = tmp_path / "plugins"
    _make_plugin(plugins_dir, "alpha")
    _make_plugin(plugins_dir, "beta")

    set_config(
        Config(
            user=UserConfig(
                plugins=PluginsConfig(paths=[str(plugins_dir)], enabled=["alpha"])
            ),
            project=None,
        )
    )

    cmd_plugin(_ctx("info", "alpha"))
    out_alpha = capsys.readouterr().out
    assert "Plugin: alpha" in out_alpha
    assert "Source: folder" in out_alpha
    assert "Status: enabled" in out_alpha

    cmd_plugin(_ctx("info", "beta"))
    out_beta = capsys.readouterr().out
    assert "Plugin: beta" in out_beta
    assert "Status: disabled (not in [plugins].enabled)" in out_beta


def test_plugin_list_shows_entrypoint_plugins_without_paths(monkeypatch, capsys):
    """Installed gptme.plugins entry points appear in /plugin list even without [plugins].paths."""
    ep_tts = _make_ep(
        "tts", "gptme_tts:plugin", dist_name="gptme-tts", dist_version="0.2.0"
    )
    ep_yt = _make_ep(
        "youtube", "gptme_youtube:tool", dist_name="gptme-youtube", dist_version="0.1.0"
    )
    monkeypatch.setattr(
        "importlib.metadata.entry_points",
        lambda group=None: [ep_yt, ep_tts] if group == "gptme.plugins" else [],
    )
    set_config(Config(user=UserConfig(), project=None))

    cmd_plugin(_ctx("list"))
    out = capsys.readouterr().out
    assert "No plugin paths configured." not in out
    assert "Discovered 2 plugin(s):" in out
    assert "tts" in out
    assert "source: entry point (gptme_tts:plugin)" in out
    assert "package: gptme-tts 0.2.0" in out
    assert "youtube" in out
    assert "source: entry point (gptme_youtube:tool)" in out
    # Must never call ep.load() while listing (security & startup cost invariant)
    ep_tts.load.assert_not_called()
    ep_yt.load.assert_not_called()


def test_plugin_list_entrypoint_respects_enabled_allowlist_without_importing(
    monkeypatch, capsys
):
    """[plugins].enabled filters entry-point plugins using normalized name/package match without loading."""
    ep_tts = _make_ep("tts", "gptme_tts:plugin", dist_name="gptme-tts")
    ep_yt = _make_ep("youtube", "gptme_youtube:tool", dist_name="gptme-youtube")
    monkeypatch.setattr(
        "importlib.metadata.entry_points",
        lambda group=None: [ep_tts, ep_yt] if group == "gptme.plugins" else [],
    )
    # Match by hyphenated package name ("gptme-tts" -> "gptme_tts")
    set_config(
        Config(
            user=UserConfig(plugins=PluginsConfig(enabled=["gptme-tts"])),
            project=None,
        )
    )

    cmd_plugin(_ctx("list"))
    out = capsys.readouterr().out
    assert "Discovered 2 plugin(s) (1 enabled, 1 disabled):" in out
    tts_block, yt_block = out.split("  youtube", 1)
    assert "status: enabled" in tts_block
    assert "status: disabled (not in [plugins].enabled)" in yt_block
    ep_tts.load.assert_not_called()
    ep_yt.load.assert_not_called()


def test_plugin_info_entrypoint_plugin_loaded_unloaded_and_disabled(
    monkeypatch, capsys
):
    """/plugin info shows entry-point metadata and loaded capabilities without calling ep.load()."""
    ep_tts = _make_ep(
        "tts", "gptme_tts:plugin", dist_name="gptme-tts", dist_version="0.2.0"
    )
    ep_yt = _make_ep(
        "youtube", "gptme_youtube:tool", dist_name="gptme-youtube", dist_version="0.1.0"
    )
    ep_unloaded = _make_ep("unloaded_ep", "gptme_unloaded:plugin")
    monkeypatch.setattr(
        "importlib.metadata.entry_points",
        lambda group=None: (
            [ep_tts, ep_yt, ep_unloaded] if group == "gptme.plugins" else []
        ),
    )
    # Simulate tts already loaded in the session registry
    _all_plugins.append(
        GptmePlugin(
            name="tts",
            tools=[ToolSpec(name="speak", desc="Speak text")],
            tool_modules=["gptme_tts.tools.speak"],
            register_hooks=lambda: None,
            register_commands=lambda: None,
        )
    )
    set_config(
        Config(
            user=UserConfig(plugins=PluginsConfig(enabled=["tts", "unloaded_ep"])),
            project=None,
        )
    )

    # Match by normalized package alias too ("gptme-tts" -> ep "tts")
    cmd_plugin(_ctx("info", "gptme-tts"))
    out_tts = capsys.readouterr().out
    assert "Plugin: tts" in out_tts
    assert "Source: entry point (gptme.plugins)" in out_tts
    assert "Target: gptme_tts:plugin" in out_tts
    assert "Package: gptme-tts 0.2.0" in out_tts
    assert "Status: enabled" in out_tts
    assert "Tools (1):" in out_tts
    assert "- speak" in out_tts
    assert "Tool modules (1):" in out_tts
    assert "- gptme_tts.tools.speak" in out_tts
    assert "Hooks: provided" in out_tts
    assert "Commands: provided" in out_tts

    # Disabled entry point: shows metadata + disabled status, never loads
    cmd_plugin(_ctx("info", "youtube"))
    out_yt = capsys.readouterr().out
    assert "Plugin: youtube" in out_yt
    assert "Status: disabled (not in [plugins].enabled)" in out_yt

    # Enabled but not in session registry: shows note, never calls ep.load()
    cmd_plugin(_ctx("info", "unloaded_ep"))
    out_unloaded = capsys.readouterr().out
    assert "Plugin: unloaded_ep" in out_unloaded
    assert "Status: enabled" in out_unloaded
    assert "no loaded plugin matches this name" in out_unloaded

    # /plugin list flags only the enabled entry point that never loaded, so a
    # plugin blocked by the security scan does not read as working.
    cmd_plugin(_ctx("list"))
    out_list = capsys.readouterr().out
    tts_block, rest = out_list.split("\n  unloaded_ep\n")
    unloaded_block, youtube_block = rest.split("\n  youtube\n")
    assert "no loaded plugin matches this name" in unloaded_block
    assert "no loaded plugin matches this name" not in tts_block
    assert "no loaded plugin matches this name" not in youtube_block

    ep_tts.load.assert_not_called()
    ep_yt.load.assert_not_called()
    ep_unloaded.load.assert_not_called()


def test_plugin_completer_includes_entrypoint_plugins_and_disabled_hint(monkeypatch):
    """/plugin info <TAB> completes entry-point plugins and marks disabled ones."""
    ep_tts = _make_ep("tts", "gptme_tts:plugin")
    ep_yt = _make_ep("youtube", "gptme_youtube:tool")
    monkeypatch.setattr(
        "importlib.metadata.entry_points",
        lambda group=None: [ep_tts, ep_yt] if group == "gptme.plugins" else [],
    )
    set_config(
        Config(
            user=UserConfig(plugins=PluginsConfig(enabled=["tts"])),
            project=None,
        )
    )

    completions = dict(_complete_plugin("", ["info"]))
    assert set(completions.keys()) == {"tts", "youtube"}
    assert "entry point: gptme_tts:plugin" in completions["tts"]
    assert "(disabled)" not in completions["tts"]
    assert "(disabled)" in completions["youtube"]
    assert [n for n, _ in _complete_plugin("tt", ["info"])] == ["tts"]
    ep_tts.load.assert_not_called()
    ep_yt.load.assert_not_called()


def test_plugin_list_deduplicates_editable_install_shadowed_by_folder(
    tmp_path, monkeypatch, capsys
):
    """Editable-installed plugins present as both folder and entry point are not listed twice."""
    plugins_dir = tmp_path / "plugins"
    _make_plugin(plugins_dir, "gptme_tts")
    ep_tts = _make_ep("tts", "gptme_tts:plugin", dist_name="gptme-tts")
    monkeypatch.setattr(
        "importlib.metadata.entry_points",
        lambda group=None: [ep_tts] if group == "gptme.plugins" else [],
    )

    # Both enabled -> folder shadows entry point (matches registry.py)
    set_config(
        Config(
            user=UserConfig(plugins=PluginsConfig(paths=[str(plugins_dir)])),
            project=None,
        )
    )
    cmd_plugin(_ctx("list"))
    out = capsys.readouterr().out
    assert "Discovered 1 plugin(s):" in out
    assert "gptme_tts" in out

    # Folder disabled by exact name, entry point enabled by ep.name -> both shown
    set_config(
        Config(
            user=UserConfig(
                plugins=PluginsConfig(paths=[str(plugins_dir)], enabled=["tts"])
            ),
            project=None,
        )
    )
    cmd_plugin(_ctx("list"))
    out2 = capsys.readouterr().out
    assert "Discovered 2 plugin(s) (1 enabled, 1 disabled):" in out2
    assert "gptme_tts" in out2
    assert "\n  tts\n" in out2


def test_plugin_info_not_found_lists_folder_and_entrypoint_plugins(
    tmp_path, monkeypatch, capsys
):
    """/plugin info <unknown> lists both folder and entry-point plugins as available."""
    plugins_dir = tmp_path / "plugins"
    _make_plugin(plugins_dir, "local_plug")
    ep_tts = _make_ep("tts", "gptme_tts:plugin")
    monkeypatch.setattr(
        "importlib.metadata.entry_points",
        lambda group=None: [ep_tts] if group == "gptme.plugins" else [],
    )
    set_config(
        Config(
            user=UserConfig(plugins=PluginsConfig(paths=[str(plugins_dir)])),
            project=None,
        )
    )

    cmd_plugin(_ctx("info", "missing"))
    out = capsys.readouterr().out
    assert "Plugin 'missing' not found." in out
    assert "local_plug" in out
    assert "tts" in out


def test_plugin_list_keeps_entrypoint_loaded_beside_same_package_folder(
    tmp_path, monkeypatch, capsys
):
    """An entry point runtime loaded under its own name is not hidden by its folder."""
    plugins_dir = tmp_path / "plugins"
    _make_plugin(plugins_dir, "gptme_tts")
    ep_tts = _make_ep("tts", "gptme_tts:tool", dist_name="gptme-tts")
    monkeypatch.setattr(
        "importlib.metadata.entry_points",
        lambda group=None: [ep_tts] if group == "gptme.plugins" else [],
    )
    set_config(
        Config(
            user=UserConfig(plugins=PluginsConfig(paths=[str(plugins_dir)])),
            project=None,
        )
    )
    folder = GptmePlugin(name="gptme_tts")

    # Only the folder plugin is loaded: one listing.
    _all_plugins[:] = [folder]
    cmd_plugin(_ctx("list"))
    assert "Discovered 1 plugin(s):" in capsys.readouterr().out

    # A bare ToolSpec export is named after the entry point, so runtime keeps both.
    _all_plugins[:] = [folder, GptmePlugin(name="tts")]
    cmd_plugin(_ctx("list"))
    out = capsys.readouterr().out
    assert "Discovered 2 plugin(s):" in out
    assert "\n  tts\n" in out
    assert "no loaded plugin matches this name" not in out


def test_plugin_info_prefers_plugin_name_over_module_alias(monkeypatch, capsys):
    """A normalized name match wins over an earlier entry's module alias."""
    eps = [_make_ep("aaa", "rag:plugin"), _make_ep("rag", "other_pkg:plugin")]
    monkeypatch.setattr(
        "importlib.metadata.entry_points",
        lambda group=None: eps if group == "gptme.plugins" else [],
    )
    set_config(Config(user=UserConfig(), project=None))

    cmd_plugin(_ctx("info", "RAG"))
    assert "Plugin: rag" in capsys.readouterr().out


@pytest.mark.parametrize("other_ep", [("rag", "other_pkg:plugin"), ("bbb", "rag:b")])
def test_plugin_info_does_not_borrow_another_entrypoints_plugin(
    monkeypatch, capsys, other_ep
):
    """A package name claimed by two entry points can't identify a loaded plugin."""
    eps = [_make_ep("aaa", "rag:plugin"), _make_ep(*other_ep)]
    monkeypatch.setattr(
        "importlib.metadata.entry_points",
        lambda group=None: eps if group == "gptme.plugins" else [],
    )
    monkeypatch.setattr(
        "gptme.plugins.get_all_plugins", lambda: [GptmePlugin(name="rag")]
    )
    set_config(Config(user=UserConfig(), project=None))

    cmd_plugin(_ctx("info", "aaa"))
    assert "no loaded plugin matches this name" in capsys.readouterr().out


def test_plugin_list_and_info_show_entrypoint_capabilities(monkeypatch, capsys):
    """Everything a loaded entry-point plugin provides is listed."""
    ep = _make_ep("full", "full_pkg:plugin", dist_name="full-pkg")
    monkeypatch.setattr(
        "importlib.metadata.entry_points",
        lambda group=None: [ep] if group == "gptme.plugins" else [],
    )
    provider = MagicMock()
    provider.name = "full-llm"
    plugin = GptmePlugin(
        name="full",
        provider=provider,
        tools=[ToolSpec(name="full_tool", desc="test")],
        tool_modules=["full_pkg.tools"],
        register_hooks=lambda: None,
        register_commands=lambda: None,
    )
    monkeypatch.setattr("gptme.plugins.get_all_plugins", lambda: [plugin])
    set_config(Config(user=UserConfig(), project=None))

    cmd_plugin(_ctx("list"))
    out = capsys.readouterr().out
    for line in (
        "package: full-pkg 0.1.0",
        "provider: full-llm",
        "tools: 1 tool(s)",
        "tool modules: 1 module(s)",
        "hooks: provided",
        "commands: provided",
    ):
        assert f"\n    {line}\n" in out

    cmd_plugin(_ctx("info", "full"))
    out = capsys.readouterr().out
    for line in (
        "  Package: full-pkg 0.1.0",
        "  Provider: full-llm",
        "  Tools (1):\n    - full_tool",
        "  Tool modules (1):\n    - full_pkg.tools",
        "  Hooks: provided",
        "  Commands: provided",
    ):
        assert f"\n{line}\n" in out


def test_plugin_list_and_info_show_folder_modules(tmp_path, capsys):
    """Tool, hook and command modules of a folder plugin are listed."""
    plugins_dir = tmp_path / "plugins"
    plugin_dir = _make_plugin(plugins_dir, "alpha")
    for kind in ("tools", "hooks", "commands"):
        (plugin_dir / kind).mkdir(exist_ok=True)
        (plugin_dir / kind / f"my_{kind}.py").write_text("")
    (plugins_dir / "pyproject.toml").write_text('[project]\nname = "alpha"\n')
    set_config(
        Config(
            user=UserConfig(plugins=PluginsConfig(paths=[str(plugins_dir)])),
            project=None,
        )
    )

    cmd_plugin(_ctx("list"))
    out = capsys.readouterr().out
    assert "Discovered 1 plugin(s):\n" in out
    for kind in ("tools", "hooks", "commands"):
        assert f"\n    {kind}: 1 module(s)\n" in out
    assert "Has dependencies (needs installation)" in out

    cmd_plugin(_ctx("info", "alpha"))
    out = capsys.readouterr().out
    for title, kind in (("Tool", "tools"), ("Hook", "hooks"), ("Command", "commands")):
        assert f"\n  {title} modules (1):\n    - " in out
        assert f"my_{kind}\n" in out
    assert f"Plugin package: {plugins_dir}\n" in out
    assert "To install dependencies" in out


def test_plugin_list_survives_broken_package_metadata(tmp_path, monkeypatch, capsys):
    """Folder plugins are still listed if entry points can't be read."""

    def broken(**kwargs):
        raise ValueError("bad metadata")

    monkeypatch.setattr("importlib.metadata.entry_points", broken)
    plugins_dir = tmp_path / "plugins"
    _make_plugin(plugins_dir, "alpha")
    set_config(
        Config(
            user=UserConfig(plugins=PluginsConfig(paths=[str(plugins_dir)])),
            project=None,
        )
    )

    cmd_plugin(_ctx("list"))
    assert "\n  alpha\n    status: enabled\n" in capsys.readouterr().out


def test_plugin_list_survives_unreadable_distribution_metadata(
    tmp_path, monkeypatch, capsys
):
    """An installed package whose METADATA has no Version must not abort /plugin."""

    class _BrokenDist:
        name = "gptme-broken"

        @property
        def version(self) -> str:
            raise KeyError("Version")

    ep = _make_ep("broken", "gptme_broken:plugin")
    ep.dist = _BrokenDist()
    monkeypatch.setattr("importlib.metadata.entry_points", lambda **kwargs: [ep])
    plugins_dir = tmp_path / "plugins"
    _make_plugin(plugins_dir, "alpha")
    set_config(
        Config(
            user=UserConfig(plugins=PluginsConfig(paths=[str(plugins_dir)])),
            project=None,
        )
    )

    cmd_plugin(_ctx("list"))
    out = capsys.readouterr().out
    assert "\n  alpha\n    status: enabled\n" in out
    assert "\n  broken\n" in out
