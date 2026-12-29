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
from gptme.config.project import get_project_config
from gptme.config.user import load_user_config
from gptme.init import _init_plugins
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
    monkeypatch.setattr(
        "gptme.llm.validate.validate_api_key", lambda *a, **kw: (True, "")
    )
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


@pytest.fixture
def notice(env, monkeypatch, caplog):
    """Start gptme's plugins; returns the notice about those that stay off, if any.

    ``env.installed`` holds the installed plugins as ``(package, name)``.
    """
    monkeypatch.setattr(_plugins_migration, "_generated", {})
    monkeypatch.setattr("gptme.plugins.discover_all_plugins", lambda **_: [])
    for name in ("GPTME_AUTO_SNAPSHOTS", "GPTME_AW_WATCHER_AGENT"):
        monkeypatch.delenv(name, raising=False)

    def _installed(group):
        return [
            SimpleNamespace(name=name, dist=SimpleNamespace(name=package))
            for package, name in env.installed
            if group
            == ("gptme.providers" if "provider" in package else "gptme.plugins")
        ]

    monkeypatch.setattr(_plugins_migration, "entry_points", _installed)

    def start() -> str:
        env.load()
        caplog.clear()
        _plugins_migration._warn_once.cache_clear()
        with caplog.at_level("WARNING", logger=_plugins_migration.__name__):
            _init_plugins()
            _init_plugins()  # like the CLI
        return "\n".join(m for m in caplog.messages if "Plugins not loaded" in m)

    env.installed = [("gptme", "auto_snapshots"), ("gptme-tts", "tts")]
    return start


GENERATED = "[plugins]\npaths = []\nenabled = []\n"  # by gptme <= 0.39


@pytest.mark.parametrize(
    ("body", "warns"),
    [
        (GENERATED, True),
        ("[plugins]\nenabled = []\n", False),  # deliberate "none"
        ("[plugins]\npaths = []\n", False),
        ('[plugins]\npaths = []\nenabled = ["a"]\n', False),
        ("", False),
    ],
)
def test_generated_empty_enabled_names_what_is_not_loaded(env, notice, body, warns):
    env.user_cfg.write_text(body)
    said = notice()
    assert said.count("Plugins not loaded: tts.") == (1 if warns else 0)
    assert (str(env.user_cfg) in said) is warns
    env.user_cfg.write_text("[plugins]\nenabled = []\n")  # as the notice advises
    assert notice() == ""


def test_nothing_is_said_to_users_without_plugins(env, notice):
    """gptme <= 0.39 wrote the two lines for everybody, few have plugins."""
    env.user_cfg.write_text(GENERATED)
    env.installed = [("gptme", "auto_snapshots"), ("gptme", "aw_watcher_agent")]
    assert notice() == ""


@pytest.mark.parametrize("switched_on_by", ["user", "project", "environment"])
def test_a_bundled_plugin_in_use_is_named(env, notice, monkeypatch, switched_on_by):
    env.user_cfg.write_text(GENERATED)
    env.installed = [("gptme", "auto_snapshots"), ("gptme", "aw_watcher_agent")]
    if switched_on_by == "user":
        env.user_cfg.write_text(GENERATED + "[plugin.auto_snapshots]\n")
    elif switched_on_by == "project":
        (env.ws / "gptme.toml").write_text("[plugin.auto_snapshots]\n")
    else:
        monkeypatch.setenv("GPTME_AUTO_SNAPSHOTS", "1")
    assert "Plugins not loaded: auto_snapshots." in notice()


@pytest.mark.parametrize("value", ["0", "false", ""])
def test_a_bundled_plugin_switched_off_is_not_named(env, notice, monkeypatch, value):
    """The variable wins over the section, as in the plugin itself."""
    env.user_cfg.write_text(GENERATED + "[plugin.auto_snapshots]\n")
    env.installed = [("gptme", "auto_snapshots")]
    monkeypatch.setenv("GPTME_AUTO_SNAPSHOTS", value)
    assert notice() == ""


@pytest.mark.parametrize("layout", ["empty", "no plugin", "itself", "src", "child src"])
def test_only_folders_with_plugins_are_named(env, notice, tmp_path, layout):
    folder = tmp_path / "folder"
    package = {
        "empty": folder,
        "no plugin": folder / "notes",
        "itself": folder,
        "src": folder / "src" / "pkg",
        "child src": folder / "child" / "src" / "pkg",
    }[layout]
    package.mkdir(parents=True)
    has_plugin = layout not in ("empty", "no plugin")
    if has_plugin:
        (package / "__init__.py").write_text("")
    if "src" in layout:
        (package.parent.parent / "pyproject.toml").write_text("")
    env.plugdir = folder
    env.write_user("enabled = []\n")
    env.installed = []
    assert (str(folder) in notice()) is has_plugin


def test_a_src_folder_without_a_package_hides_its_siblings(env, notice, tmp_path):
    """Discovery looks no further than ``src/`` in a Python project."""
    project = tmp_path / "project"
    (project / "src").mkdir(parents=True)
    (project / "pyproject.toml").write_text("")
    (project / "tests").mkdir()
    (project / "tests" / "__init__.py").write_text("")
    env.plugdir = project
    env.write_user("enabled = []\n")
    env.installed = []
    assert discover_plugins([project]) == []
    assert notice() == ""


def test_an_impossible_path_does_not_stop_startup(env, notice):
    env.user_cfg.write_text('[plugins]\npaths = ["/no\\u0000where"]\nenabled = []\n')
    env.installed = [("gptme-provider-minimax", "minimax")]
    assert "Plugins not loaded: minimax." in notice()


def test_plugin_folders_and_providers_are_named(env, notice):
    env.write_user("enabled = []\n")
    env.installed = [("gptme-provider-minimax", "minimax")]
    assert f"Plugins not loaded: {env.plugdir}, minimax." in notice()
    env.user_cfg.write_text('[plugins]\npaths = ["/nowhere"]\nenabled = []\n')
    assert "Plugins not loaded: minimax." in notice()


def test_runtime_defaults_are_never_taken_for_generated(env, notice):
    """An operator wrote that file, so its empty allowlist is deliberate."""
    env.user_cfg.write_text("")
    (env.user_cfg.parent / "config.runtime.toml").write_text(GENERATED)
    assert notice() == ""
    assert Config.from_workspace(env.ws).user.plugins.enabled == []


@pytest.mark.parametrize("other", ["config.runtime.toml", "config.toml"])
def test_deliberate_empty_enabled_is_quiet_with_other_layers(env, notice, other):
    """``paths`` from another layer must not make a deliberate "none" warn."""
    env.user_cfg.write_text("")
    (env.user_cfg.parent / other).write_text("[plugins]\npaths = []\n")
    own = "config.local.toml" if other == "config.toml" else "config.toml"
    (env.user_cfg.parent / own).write_text("[plugins]\nenabled = []\n")
    assert notice() == ""
    assert Config.from_workspace(env.ws).user.plugins.enabled == []


@pytest.mark.parametrize("trusted", [True, False])
@pytest.mark.parametrize(
    ("user", "named"),
    [
        ("", ["project"]),
        (GENERATED, ["user", "project"]),
        ("[plugins]\nenabled = []\n", []),  # off on purpose, whatever the project says
        ('[plugins]\nenabled = ["tts"]\n', []),
    ],
)
def test_the_files_to_edit_are_named(env, notice, monkeypatch, user, named, trusted):
    """``gptme-agent create`` generated the same two lines in gptme.toml."""
    monkeypatch.setattr("gptme.config.trust._launcher_trusts_all", trusted)
    env.user_cfg.write_text(user)
    (env.ws / "gptme.toml").write_text(GENERATED)
    said = notice()
    files = {"user": env.user_cfg, "project": env.ws / "gptme.toml"}
    if not trusted:
        named = [name for name in named if name == "user"]
    assert {name for name, file in files.items() if str(file) in said} == set(named)
    assert bool(said) is bool(named)


@pytest.mark.parametrize("directory", ["", ".github"])
@pytest.mark.parametrize("local", [None, "deliberate", "generated", "all"])
def test_project_notice_names_the_deciding_file(env, notice, directory, local):
    """Use the real loader: local settings must not be mistaken for main's."""
    env.write_user("")
    root = env.ws / directory
    root.mkdir(exist_ok=True)
    main = root / "gptme.toml"
    override = root / "gptme.local.toml"
    main.write_text(GENERATED)
    if local is not None:
        override.write_text(
            {
                "deliberate": "[plugins]\nenabled = []\n",
                "generated": GENERATED,
                "all": '[plugins]\nenabled = ["a"]\n',
            }[local]
        )
    said = notice()
    if local in ("deliberate", "all"):
        assert said == ""
    else:
        assert f"into {override if local == 'generated' else main}." in said


def test_a_restored_project_file_is_remembered_again(env, monkeypatch):
    """The parsed config comes from a cache then; the note about its file must not."""
    monkeypatch.setattr(_plugins_migration, "_generated", {})
    file = env.ws / "gptme.toml"
    for body, noted in [
        (GENERATED, True),
        ("[plugins]\nenabled = []\n", False),
        (GENERATED, True),
        ("[plugins]\nenabled = []\n", False),
    ]:
        file.write_text(body)
        get_project_config(env.ws)
        assert (env.ws in _plugins_migration._generated) is noted


@pytest.mark.parametrize("approve", [True, False])
@pytest.mark.parametrize("project", ['[plugins]\nenabled = ["tts"]\n', GENERATED])
def test_the_notice_waits_for_the_trust_decision(
    env, notice, monkeypatch, caplog, approve, project
):
    """The real startup: what the project says counts once it is approved, not before."""
    from gptme import init as init_mod
    from gptme.config import setup_config_from_cli, trust

    class Stop(Exception):
        pass

    def stop(*_, **__):
        raise Stop

    asked = []

    def answer(*_, **__):
        asked.append(1)
        return approve

    monkeypatch.setattr(trust, "_launcher_trusts_all", False)
    monkeypatch.setattr(trust, "_can_prompt", lambda interactive: True)
    monkeypatch.setattr(trust, "_prompt_user", answer)
    monkeypatch.setattr(init_mod, "_init_done", False)
    monkeypatch.setattr(init_mod, "init_model", stop)
    env.user_cfg.write_text(GENERATED)
    (env.ws / "gptme.toml").write_text(project)
    _plugins_migration._warn_once.cache_clear()

    with caplog.at_level("WARNING", logger=_plugins_migration.__name__):
        setup_config_from_cli(
            workspace=env.ws,
            logdir=env.ws / "log",
            interactive=True,
            discover_plugins=True,
        )
        with pytest.raises(Stop):
            init_mod.init(None, True, None, "markdown")

    said = [m for m in caplog.messages if "Plugins not loaded" in m]
    assert asked
    if approve and project != GENERATED:
        assert said == []
    else:
        assert len(said) == 1
        assert (str(env.ws / "gptme.toml") in said[0]) is approve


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
