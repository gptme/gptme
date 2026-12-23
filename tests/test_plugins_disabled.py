"""Tests for ``[plugins] enabled = []``, which loads no plugins.

Omitting ``enabled`` loads all discovered plugins.
"""

import sys
from types import SimpleNamespace

import pytest
import tomlkit

from gptme.cli.doctor import _check_api_keys, _check_plugins
from gptme.config import (
    Config,
    PluginsConfig,
    ProjectConfig,
    UserConfig,
    _plugins_migration,
    set_config,
)
from gptme.config.user import load_user_config
from gptme.plugins import (
    _enabled_matcher,
    _plugin_cache,
    discover_plugins,
    get_plugin_tool_modules,
)
from gptme.plugins.registry import clear_registry, discover_all_plugins


@pytest.fixture
def env(tmp_path, isolate_user_config, monkeypatch):
    """Temp user config dir + workspace + a folder plugin ``fake_folder``."""
    user_cfg = isolate_user_config
    ws = tmp_path / "ws"
    ws.mkdir()
    plugin = tmp_path / "plugdir" / "fake_folder"
    (plugin / "tools").mkdir(parents=True)
    (plugin / "__init__.py").write_text("")
    (plugin / "tools" / "__init__.py").write_text("")
    (plugin / "tools" / "fake_tool.py").write_text("")
    monkeypatch.chdir(ws)

    e = SimpleNamespace(user_cfg=user_cfg, ws=ws, plugdir=plugin.parent)

    def write_user(body: str = "") -> None:
        user_cfg.write_text(f'[plugins]\npaths = ["{e.plugdir.as_posix()}"]\n{body}')

    def write_project(body: str) -> None:
        (ws / "gptme.toml").write_text("[plugins]\n" + body)

    def load() -> Config:
        cfg = Config.from_workspace(ws)
        set_config(cfg)
        return cfg

    def loaded(cfg: Config) -> list[str]:
        paths, enabled = cfg.get_plugin_config()
        clear_registry()
        return sorted(
            p.name
            for p in discover_all_plugins(
                folder_paths=paths or None, enabled_plugins=enabled
            )
        )

    e.write_user = write_user
    e.write_project = write_project
    e.load = load
    e.loaded = loaded
    return e


def test_disabled_never_scans_legacy_provider_entry_points(env, monkeypatch):
    """``enabled = []`` must not import installed ``gptme.providers`` packages.

    The raw scanner calls ``ep.load()`` on every entry point, so discarding its
    result afterwards is too late: the package's import side effects already ran.
    """
    from gptme.llm import provider_plugins

    calls: list[int] = []

    def fake_raw():
        calls.append(1)
        return ()

    monkeypatch.setattr(provider_plugins, "_discover_provider_plugins_raw", fake_raw)
    env.write_user("enabled = []\n")
    assert env.loaded(env.load()) == []
    assert calls == []

    # Control: with no off switch the scanner is still consulted.
    env.write_user("")
    env.loaded(env.load())
    assert calls == [1]


def test_disabled_doctor_api_key_check_never_scans_legacy_providers(env, monkeypatch):
    """gptme-doctor never initializes the registry, so it hits the raw fallback."""
    from gptme.llm import provider_plugins

    calls: list[int] = []

    def fake_raw():
        calls.append(1)
        return ()

    monkeypatch.setattr(provider_plugins, "_discover_provider_plugins_raw", fake_raw)
    # This tests discovery, not the live credentials in the developer's shell.
    monkeypatch.setattr("gptme.llm.validate.validate_api_key", lambda *a, **kw: True)
    clear_registry()
    env.write_user("enabled = []\n")
    env.load()
    _check_api_keys()
    assert not provider_plugins.is_plugin_provider("some-legacy-provider")
    assert calls == []

    # Control: with no off switch the fallback still scans.
    env.write_user("")
    env.load()
    _check_api_keys()
    assert calls


def test_disabled_leaves_sys_path_untouched(env):
    """Folder discovery inserts plugin parents into ``sys.path``; off means off."""
    env.write_user("enabled = []\n")
    cfg = env.load()
    paths, _ = cfg.get_plugin_config()
    _plugin_cache.clear()
    before = list(sys.path)
    assert env.loaded(cfg) == []
    # /plugin and the lesson index call discover_plugins() directly
    assert discover_plugins(paths) == []
    assert sys.path == before


def test_omitted_enabled_loads_all_plugins(env):
    env.write_user("")
    cfg = env.load()
    assert cfg.get_plugin_config()[1] is None
    names = env.loaded(cfg)
    assert "fake_folder" in names
    # entry-point plugins bundled with gptme are loaded too
    assert "auto_snapshots" in names


def test_user_empty_enabled_loads_no_plugins(env):
    env.write_user("enabled = []\n")
    cfg = env.load()
    assert cfg.get_plugin_config()[1] == []
    assert env.loaded(cfg) == []


@pytest.mark.parametrize(
    ("user", "project", "expected"),
    [
        (None, None, None),
        ([], None, []),
        (None, [], []),
        ([], [], []),
        (["a"], [], ["a"]),
        ([], ["b"], ["b"]),
        (["a"], ["b", "a"], ["a", "b"]),
    ],
)
def test_layers_union_declared_allowlists(user, project, expected):
    cfg = Config(
        user=UserConfig(plugins=PluginsConfig(enabled=user)),
        project=ProjectConfig(plugins=PluginsConfig(enabled=project)),
    )
    assert cfg.get_plugin_config()[1] == expected
    assert cfg.plugins_disabled() is (expected == [])


@pytest.mark.parametrize(
    ("body", "warns"),
    [
        ("paths = []\nenabled = []\n", True),  # written by gptme <= 0.39
        ('paths = ["~/plugins"]\nenabled = []\n', True),
        ("enabled = []\n", False),  # deliberate "none"
        ("paths = []\n", False),
        ('paths = []\nenabled = ["a"]\n', False),
    ],
)
def test_legacy_generated_empty_enabled_warns_once(env, caplog, body, warns):
    _plugins_migration._warned.clear()
    env.user_cfg.write_text("[plugins]\n" + body)
    with caplog.at_level("WARNING", logger="gptme.config._plugins_migration"):
        load_user_config(str(env.user_cfg))
        load_user_config(str(env.user_cfg))
    hits = [r for r in caplog.records if "enables no plugins" in r.getMessage()]
    assert len(hits) == (1 if warns else 0)


@pytest.mark.parametrize("other", ["config.runtime.toml", "config.toml"])
def test_deliberate_empty_enabled_is_quiet_with_other_layers(env, caplog, other):
    """``paths`` from another layer must not make a deliberate "none" warn."""
    _plugins_migration._warned.clear()
    env.user_cfg.write_text("")
    (env.user_cfg.parent / other).write_text("[plugins]\npaths = []\n")
    own = "config.local.toml" if other == "config.toml" else "config.toml"
    (env.user_cfg.parent / own).write_text("[plugins]\nenabled = []\n")
    with caplog.at_level("WARNING", logger="gptme.config._plugins_migration"):
        assert load_user_config(str(env.user_cfg)).plugins.enabled == []
    assert "enables no plugins" not in caplog.text


def test_legacy_project_config_warns(env, caplog):
    """``gptme-agent create`` generated the same two lines in gptme.toml."""
    _plugins_migration._warned.clear()
    env.write_user("")
    env.write_project("paths = []\nenabled = []\n")
    with caplog.at_level("WARNING", logger="gptme.config._plugins_migration"):
        env.load()
        env.load()
    hits = [m for m in caplog.messages if "enables no plugins" in m]
    assert len(hits) == 1
    assert "gptme.toml" in hits[0]
    assert "When trusted" in hits[0]
    assert "on its own" in hits[0]
    assert "Other config scopes may still enable plugins" in hits[0]
    assert "unapproved project list is ignored" in hits[0]


@pytest.mark.parametrize("directory", ["", ".github"])
@pytest.mark.parametrize("local", [None, "deliberate", "generated", "all"])
def test_project_warning_uses_deciding_file(env, caplog, directory, local):
    """Use the real loader: local settings must not be mistaken for main's."""
    _plugins_migration._warned.clear()
    root = env.ws / directory
    root.mkdir(exist_ok=True)
    main = root / "gptme.toml"
    override = root / "gptme.local.toml"
    main.write_text("[plugins]\npaths = []\nenabled = []\n")
    if local is not None:
        override.write_text(
            {
                "deliberate": "[plugins]\nenabled = []\n",
                "generated": "[plugins]\npaths = []\nenabled = []\n",
                "all": '[plugins]\nenabled = ["a"]\n',
            }[local]
        )
    with caplog.at_level("WARNING", logger="gptme.config._plugins_migration"):
        env.load()
        env.load()
    hits = [m for m in caplog.messages if "enables no plugins" in m]
    if local in ("deliberate", "all"):
        assert hits == []
    else:
        assert len(hits) == 1
        source = override if local == "generated" else main
        assert f"{source} has plugins.enabled" in hits[0]


def test_new_agent_config_does_not_turn_plugins_off(env):
    from gptme.agent.workspace import write_agent_config

    path = write_agent_config(env.ws, "bot", ProjectConfig())
    assert "enabled" not in tomlkit.loads(path.read_text()).get("plugins", {})
    assert ProjectConfig.from_dict({}).plugins.enabled is None


def test_new_config_does_not_turn_plugins_off(env):
    """A freshly created config.toml must leave ``enabled`` out."""
    env.user_cfg.unlink(missing_ok=True)
    assert load_user_config(str(env.user_cfg)).plugins.enabled is None
    assert "enabled" not in env.user_cfg.read_text()


def test_folder_tool_loader_honours_empty_allowlist(env):
    env.write_user("")
    paths, _ = env.load().get_plugin_config()
    _plugin_cache.clear()
    assert get_plugin_tool_modules(paths, enabled_plugins=None)  # sanity: found
    env.write_user("enabled = []\n")
    paths, enabled = env.load().get_plugin_config()
    _plugin_cache.clear()
    assert get_plugin_tool_modules(paths, enabled_plugins=enabled) == []


def test_folder_matcher_distinguishes_empty_from_omitted():
    assert _enabled_matcher(None)("any")
    assert not _enabled_matcher([])("any")


def test_project_empty_enabled_requires_trust(env, monkeypatch):
    from gptme.config import trust as trust_mod

    monkeypatch.setattr(trust_mod, "_launcher_trusts_all", False)
    env.write_user("")
    env.write_project("enabled = []\n")
    cfg = env.load()
    # untrusted project: withheld, plugins still load
    assert cfg.project.plugins.enabled is None
    assert "fake_folder" in env.loaded(cfg)


def test_trusted_project_empty_enabled_loads_no_plugins(env, monkeypatch):
    from gptme.config import trust as trust_mod

    monkeypatch.setattr(trust_mod, "_launcher_trusts_all", False)
    env.write_user("")
    env.write_project("enabled = []\n")
    cfg = env.load()
    project = trust_mod.trust_source(cfg.project)
    trust_mod._record(
        trust_mod.compute_project_hash(project), approved=True, workspace=env.ws
    )
    content = trust_mod.project_trust_content(project)
    assert content["plugin_enabled"] == []
    assert any("no plugins" in line for line in trust_mod._project_lines(content))
    trust_mod._session_decisions.clear()
    cfg = env.load()
    assert cfg.project.plugins.enabled == []
    assert env.loaded(cfg) == []


@pytest.fixture
def approved_before_upgrade(env, monkeypatch):
    """A project approved when ``enabled = []`` was not part of the trust hash."""
    from gptme.config import trust as trust_mod

    monkeypatch.setattr(trust_mod, "_launcher_trusts_all", False)
    env.write_user("")
    toml = env.ws / "gptme.toml"
    body = 'context_cmd = "true"\n[env]\nFOO = "bar"\n[plugins]\n'
    toml.write_text(body)
    project = trust_mod.trust_source(env.load().project)
    trust_mod._record(
        trust_mod.compute_project_hash(project), approved=True, workspace=env.ws
    )
    toml.write_text(body + "enabled = []\n")
    trust_mod._session_decisions.clear()
    return trust_mod


def test_old_approval_survives_empty_enabled(env, approved_before_upgrade):
    trust_mod = approved_before_upgrade
    cfg = env.load()
    assert cfg.project.env == {"FOO": "bar"}
    assert trust_mod.check_project_trust(cfg.project, env.ws, interactive=False)
    # Only the new meaning waits for approval, so plugins load as before.
    assert cfg.project.plugins.enabled is None
    assert "fake_folder" in env.loaded(cfg)
    assert trust_mod.trust_source(cfg.project).plugins.enabled == []


def test_old_approval_does_not_cover_other_changes(env, approved_before_upgrade):
    trust_mod = approved_before_upgrade
    toml = env.ws / "gptme.toml"
    toml.write_text(toml.read_text().replace("bar", "changed"))
    cfg = env.load()
    assert cfg.project.env == {}
    assert not trust_mod.check_project_trust(cfg.project, env.ws, interactive=False)


def test_refusing_full_config_revokes_old_approval(
    env, approved_before_upgrade, monkeypatch
):
    trust_mod = approved_before_upgrade
    cfg = env.load()
    assert cfg.project.env == {"FOO": "bar"}
    monkeypatch.setattr(trust_mod, "_can_prompt", lambda interactive: True)
    monkeypatch.setattr(trust_mod, "_prompt_user", lambda *a, **kw: False)
    assert not trust_mod.approve_project_config(True, workspace=env.ws)
    assert cfg.project.env == {}
    # and stays revoked in later unattended runs
    trust_mod._session_decisions.clear()
    assert env.load().project.env == {}


@pytest.mark.parametrize("surface", ["env", "mcp"])
@pytest.mark.parametrize("shell", ["context_cmd", "hook"])
def test_pre_upgrade_refusal_overrides_legacy_shell_approval(
    env, monkeypatch, surface, shell
):
    """Use the real loader and persisted hashes from before empty lists were gated."""
    from gptme.config import trust as trust_mod

    monkeypatch.setattr(trust_mod, "_launcher_trusts_all", False)
    env.write_user("")
    command = (
        'context_cmd = "true"\n'
        if shell == "context_cmd"
        else '[[hooks.scripts]]\nevent = "session.start"\ncommand = "true"\n'
    )
    extras = '[env]\nFOO = "bar"\n' if surface == "env" else "[mcp]\nenabled = true\n"
    path = env.ws / "gptme.toml"
    # Before this PR, enabled=[] was excluded from the hash, exactly like omission.
    path.write_text(command + extras)
    old = trust_mod.trust_source(env.load().project)
    trust_mod._record(
        trust_mod.compute_shell_hash(*trust_mod.commands_from_project(old)),
        approved=True,
        workspace=env.ws,
    )
    trust_mod._record(
        trust_mod.compute_project_hash(old), approved=False, workspace=env.ws
    )
    path.write_text(command + extras + "[plugins]\npaths = []\nenabled = []\n")
    trust_mod._session_decisions.clear()
    cfg = env.load()
    project = trust_mod.trust_source(cfg.project)
    assert trust_mod.compute_project_hash(old) != trust_mod.compute_project_hash(
        project
    )
    assert not trust_mod.check_project_trust(project, env.ws, interactive=False)
    assert not trust_mod.approve_project_config(False, workspace=env.ws)
    assert cfg.project.env == {}
    assert cfg.project.mcp is None


def test_new_full_approval_supersedes_pre_upgrade_refusal(env, monkeypatch):
    from gptme.config import trust as trust_mod

    monkeypatch.setattr(trust_mod, "_launcher_trusts_all", False)
    env.write_user("")
    path = env.ws / "gptme.toml"
    path.write_text('context_cmd = "true"\n[env]\nFOO = "bar"\n')
    old = trust_mod.trust_source(env.load().project)
    trust_mod._record(trust_mod.compute_project_hash(old), False, env.ws)
    path.write_text(path.read_text() + "[plugins]\nenabled = []\n")
    project = trust_mod.trust_source(env.load().project)
    trust_mod._record(trust_mod.compute_project_hash(project), True, env.ws)
    trust_mod._session_decisions.clear()
    cfg = env.load()
    assert cfg.project.env == {"FOO": "bar"}
    assert cfg.project.plugins.enabled == []
    assert trust_mod.check_project_trust(project, env.ws, interactive=False)


def test_doctor_uses_trusted_project_allowlist_not_global_off_switch(env, monkeypatch):
    """Doctor adds cwd config itself; global config initially has only the user."""
    from gptme.config import trust as trust_mod

    monkeypatch.setattr(trust_mod, "_launcher_trusts_all", False)
    env.write_user("enabled = []\n")
    env.write_project('enabled = ["fake_folder"]\n')
    project = trust_mod.trust_source(env.load().project)
    trust_mod._record(trust_mod.compute_project_hash(project), True, env.ws)
    trust_mod._session_decisions.clear()
    set_config(Config(user=load_user_config(str(env.user_cfg))))
    _plugin_cache.clear()
    results = _check_plugins()
    assert not any("No plugins found" in r.message for r in results)
    assert any("fake_folder" in r.name for r in results)


def test_doctor_reports_disabled(env):
    env.write_user("enabled = []\n")
    env.load()
    results = _check_plugins()
    assert [r.name for r in results] == ["Plugin: config"]
    assert "disabled" in results[0].message


def test_local_config_empty_enabled_overrides_allowlist(env):
    """config.local.toml ``enabled = []`` replaces a config.toml allowlist."""
    env.write_user('enabled = ["fake_folder"]\n')
    (env.user_cfg.parent / "config.local.toml").write_text("[plugins]\nenabled = []\n")
    cfg = env.load()
    assert cfg.get_plugin_config()[1] == []
    assert env.loaded(cfg) == []
