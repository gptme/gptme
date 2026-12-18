"""Regression tests for /plugin command, completer, and plugin lesson discovery."""

from pathlib import Path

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
from gptme.plugins import _plugin_cache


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


def _ctx(*args: str) -> CommandContext:
    return CommandContext(args=list(args), full_args=" ".join(args), manager=None)  # type: ignore[arg-type]


@pytest.fixture(autouse=True)
def _restore_config_and_plugin_cache():
    original = get_config()
    _plugin_cache.clear()
    try:
        yield
    finally:
        set_config(original)
        _plugin_cache.clear()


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
