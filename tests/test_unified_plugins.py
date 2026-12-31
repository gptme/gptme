"""Tests for the unified plugin system (gptme.plugins.plugin, registry, entrypoints)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from gptme.plugins.plugin import GptmePlugin
from gptme.plugins.registry import (
    _folder_plugin_to_gptme_plugin,
    _make_command_registrar,
    _make_hook_registrar,
    clear_registry,
    discover_all_plugins,
    get_all_plugins,
)


@pytest.fixture(autouse=True)
def _clean_registry():
    """Ensure each test starts with a clean registry."""
    clear_registry()
    yield
    clear_registry()


# --- GptmePlugin dataclass ---


class TestGptmePlugin:
    def test_minimal_plugin(self):
        """A plugin with only a name is valid."""
        p = GptmePlugin(name="minimal")
        assert p.name == "minimal"
        assert p.provider is None
        assert p.tool_modules == []
        assert p.tools == []
        assert p.register_hooks is None
        assert p.register_commands is None
        assert p.init is None

    def test_plugin_with_all_capabilities(self):
        """A plugin can provide tools, hooks, commands, and a provider."""
        from gptme.llm.models.types import ProviderPlugin

        provider = ProviderPlugin(
            name="test_provider",
            api_key_env="TEST_API_KEY",
            base_url="https://test.example.com/v1",
        )
        hook_fn = MagicMock()
        cmd_fn = MagicMock()
        init_fn = MagicMock()

        p = GptmePlugin(
            name="full",
            provider=provider,
            tool_modules=["my_pkg.tools"],
            register_hooks=hook_fn,
            register_commands=cmd_fn,
            init=init_fn,
        )
        assert p.provider is provider
        assert p.tool_modules == ["my_pkg.tools"]
        assert p.register_hooks is hook_fn
        assert p.register_commands is cmd_fn
        assert p.init is init_fn


# --- Folder plugin adapter ---


class TestFolderPluginAdapter:
    def test_converts_tool_modules(self):
        """Folder plugin tool_modules are preserved."""
        from pathlib import Path

        from gptme.plugins import Plugin

        fp = Plugin(
            name="myplugin", path=Path("/fake"), tool_modules=["myplugin.tools"]
        )
        gp = _folder_plugin_to_gptme_plugin(fp)
        assert gp.name == "myplugin"
        assert gp.tool_modules == ["myplugin.tools"]
        assert gp.register_hooks is None
        assert gp.register_commands is None

    def test_creates_hook_registrar(self):
        """Folder plugin hook_modules become a callable registrar."""
        from pathlib import Path

        from gptme.plugins import Plugin

        fp = Plugin(
            name="myplugin",
            path=Path("/fake"),
            hook_modules=["myplugin.hooks"],
        )
        gp = _folder_plugin_to_gptme_plugin(fp)
        assert gp.register_hooks is not None
        assert callable(gp.register_hooks)

    def test_creates_command_registrar(self):
        """Folder plugin command_modules become a callable registrar."""
        from pathlib import Path

        from gptme.plugins import Plugin

        fp = Plugin(
            name="myplugin",
            path=Path("/fake"),
            command_modules=["myplugin.commands"],
        )
        gp = _folder_plugin_to_gptme_plugin(fp)
        assert gp.register_commands is not None
        assert callable(gp.register_commands)


# --- Hook and command registrars ---


class TestRegistrars:
    def test_hook_registrar_calls_register(self):
        """Hook registrar imports module and calls register()."""
        mock_module = MagicMock()
        mock_module.register = MagicMock()

        with patch(
            "gptme.plugins.registry.importlib.import_module", return_value=mock_module
        ):
            registrar = _make_hook_registrar(["fake.hooks"])
            registrar()

        mock_module.register.assert_called_once()

    def test_hook_registrar_handles_missing_register(self):
        """Hook registrar warns when module has no register()."""
        mock_module = MagicMock(spec=[])  # No register attribute

        with patch(
            "gptme.plugins.registry.importlib.import_module", return_value=mock_module
        ):
            registrar = _make_hook_registrar(["fake.hooks"])
            registrar()  # Should not raise

    def test_hook_registrar_handles_import_error(self):
        """Hook registrar handles import errors gracefully."""
        with patch(
            "gptme.plugins.registry.importlib.import_module",
            side_effect=ImportError("nope"),
        ):
            registrar = _make_hook_registrar(["nonexistent.hooks"])
            registrar()  # Should not raise

    def test_command_registrar_calls_register(self):
        """Command registrar imports module and calls register()."""
        mock_module = MagicMock()
        mock_module.register = MagicMock()

        with patch(
            "gptme.plugins.registry.importlib.import_module", return_value=mock_module
        ):
            registrar = _make_command_registrar(["fake.commands"])
            registrar()

        mock_module.register.assert_called_once()


# --- Entry-point discovery ---


def _entry_point(name: str, module: str, load: object) -> SimpleNamespace:
    """Minimal entry-point double without distribution metadata.

    Real :class:`importlib.metadata.EntryPoint` objects carry ``dist``;
    doubles without it model gptme's own entry points, which the pre-import
    security scan deliberately skips.
    """
    return SimpleNamespace(name=name, module=module, load=load)


class TestEntrypointDiscovery:
    def test_discovers_gptme_plugin_instances(self):
        """Entry points that export GptmePlugin are discovered."""
        from gptme.plugins.entrypoints import (
            clear_entrypoint_cache,
            discover_entrypoint_plugins,
        )

        clear_entrypoint_cache()
        plugin = GptmePlugin(name="test_ep")
        mock_ep = _entry_point("test_ep", "test_ep", MagicMock(return_value=plugin))

        with patch("gptme.plugins.entrypoints.entry_points", return_value=[mock_ep]):
            result = discover_entrypoint_plugins()

        assert len(result) == 1
        assert result[0].name == "test_ep"
        clear_entrypoint_cache()

    def test_discovers_factory_functions(self):
        """Entry points that export a callable returning GptmePlugin are supported."""
        from gptme.plugins.entrypoints import (
            clear_entrypoint_cache,
            discover_entrypoint_plugins,
        )

        clear_entrypoint_cache()
        plugin = GptmePlugin(name="factory_plugin")
        factory = MagicMock(return_value=plugin)
        # Factory is not a GptmePlugin instance itself
        factory.__class__ = type("factory", (), {})

        mock_ep = _entry_point(
            "factory_plugin", "factory_plugin", MagicMock(return_value=factory)
        )

        with patch("gptme.plugins.entrypoints.entry_points", return_value=[mock_ep]):
            result = discover_entrypoint_plugins()

        assert len(result) == 1
        assert result[0].name == "factory_plugin"
        clear_entrypoint_cache()

    def test_skips_invalid_exports(self):
        """Entry points exporting non-GptmePlugin objects are skipped."""
        from gptme.plugins.entrypoints import (
            clear_entrypoint_cache,
            discover_entrypoint_plugins,
        )

        clear_entrypoint_cache()
        mock_ep = MagicMock()
        mock_ep.name = "bad_plugin"
        mock_ep.load.return_value = "not a plugin"

        with patch("gptme.plugins.entrypoints.entry_points", return_value=[mock_ep]):
            result = discover_entrypoint_plugins()

        assert len(result) == 0
        clear_entrypoint_cache()

    def test_handles_load_error(self):
        """Entry points that fail to load are skipped gracefully."""
        from gptme.plugins.entrypoints import (
            clear_entrypoint_cache,
            discover_entrypoint_plugins,
        )

        clear_entrypoint_cache()
        mock_ep = MagicMock()
        mock_ep.name = "broken"
        mock_ep.load.side_effect = ImportError("missing dep")

        with patch("gptme.plugins.entrypoints.entry_points", return_value=[mock_ep]):
            result = discover_entrypoint_plugins()

        assert len(result) == 0
        clear_entrypoint_cache()

    def test_load_error_available_to_diagnostics_after_cached_discovery(self):
        """Cached tolerant discovery retains failures for diagnostic callers."""
        from gptme.plugins.entrypoints import (
            clear_entrypoint_cache,
            discover_entrypoint_plugins,
        )

        clear_entrypoint_cache()
        mock_ep = _entry_point(
            "broken", "broken", MagicMock(side_effect=ImportError("missing dep"))
        )

        with patch("gptme.plugins.entrypoints.entry_points", return_value=[mock_ep]):
            assert discover_entrypoint_plugins() == ()
            errors: list[tuple[str, Exception]] = []
            assert discover_entrypoint_plugins(errors=errors) == ()

        assert len(errors) == 1
        assert errors[0][0] == "broken"
        assert isinstance(errors[0][1], ImportError)
        mock_ep.load.assert_called_once()
        clear_entrypoint_cache()

    def test_enabled_filter_skips_without_loading(self):
        """Disabled plugins are skipped before ep.load() runs (perf: loading
        imports the plugin's whole package)."""
        from gptme.plugins.entrypoints import (
            clear_entrypoint_cache,
            discover_entrypoint_plugins,
        )

        clear_entrypoint_cache()
        enabled_ep = _entry_point(
            "wanted",
            "wanted_pkg.plugin",
            MagicMock(return_value=GptmePlugin(name="wanted")),
        )
        disabled_ep = _entry_point("heavy", "heavy_pkg", MagicMock())

        with patch(
            "gptme.plugins.entrypoints.entry_points",
            return_value=[enabled_ep, disabled_ep],
        ):
            result = discover_entrypoint_plugins(frozenset({"wanted"}))

        assert [p.name for p in result] == ["wanted"]
        disabled_ep.load.assert_not_called()
        clear_entrypoint_cache()

    def test_enabled_filter_matches_package_name(self):
        """A plugin enabled under its package name (e.g. "gptme-tts" for entry
        point "tts" in package "gptme_tts") is still loaded."""
        from gptme.plugins.entrypoints import (
            clear_entrypoint_cache,
            discover_entrypoint_plugins,
        )

        clear_entrypoint_cache()
        mock_ep = _entry_point(
            "tts",
            "gptme_tts.plugin",
            MagicMock(return_value=GptmePlugin(name="gptme-tts")),
        )

        with patch("gptme.plugins.entrypoints.entry_points", return_value=[mock_ep]):
            result = discover_entrypoint_plugins(frozenset({"gptme-tts"}))

        assert [p.name for p in result] == ["gptme-tts"]
        clear_entrypoint_cache()

    @pytest.mark.parametrize(
        "config_read",
        [
            pytest.param("open(os.environ['PLUGIN_CONFIG'])", id="environ-index"),
            pytest.param(
                "data = open(os.environ.get('X_PATH', 'x.toml')).read()",
                id="environ-get",
            ),
            pytest.param("open(credentials_path)", id="credentials-variable"),
            pytest.param("open(self.ssh_config_path)", id="ssh-attribute"),
            pytest.param("open(self.environment_file)", id="environment-attribute"),
        ],
    )
    def test_entry_point_loads_with_benign_config_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config_read: str
    ) -> None:
        from gptme.plugins.entrypoints import discover_entrypoint_plugins

        module = "benign_config_plugin"
        (tmp_path / f"{module}.py").write_text(
            "import os\n"
            "from gptme.plugins.plugin import GptmePlugin\n"
            f"plugin = GptmePlugin(name={module!r})\n"
            "def read_config(self, credentials_path):\n"
            f"    {config_read}\n",
            encoding="utf-8",
        )
        dist_info = tmp_path / f"{module}-1.0.dist-info"
        dist_info.mkdir()
        (dist_info / "METADATA").write_text(
            f"Name: {module}\nVersion: 1.0\n", encoding="utf-8"
        )
        (dist_info / "entry_points.txt").write_text(
            f"[gptme.plugins]\n{module} = {module}:plugin\n", encoding="utf-8"
        )
        (dist_info / "RECORD").write_text(f"{module}.py,,\n", encoding="utf-8")
        monkeypatch.syspath_prepend(str(tmp_path))

        errors: list[tuple[str, Exception]] = []
        try:
            plugins = discover_entrypoint_plugins(frozenset({module}), errors=errors)
            assert errors == []
            assert [plugin.name for plugin in plugins] == [module]
        finally:
            sys.modules.pop(module, None)

    @pytest.mark.parametrize("suffix", [".js", ".ts"])
    def test_entry_point_retains_javascript_baseline(
        self, tmp_path: Path, suffix: str
    ) -> None:
        from gptme.plugins.entrypoints import (
            clear_entrypoint_cache,
            discover_entrypoint_plugins,
        )
        from gptme.plugins.security import PluginSecurityError

        relative = Path(f"fixtures/config{suffix}")
        (tmp_path / relative.parent).mkdir()
        (tmp_path / "fixture_plugin.py").write_text("VALUE = 1\n", encoding="utf-8")
        # Ordinary fixture names exercise the conservative JS/TS read heuristic.
        # Discovery only scans the file as text; neither read is executed.
        (tmp_path / relative).write_text(
            "fs.readFileSync('fixtures/settings.toml');\n"
            "fs.readFileSync(fixtureCredentialsPath);\n",
            encoding="utf-8",
        )
        dist = SimpleNamespace(
            name="fixture-plugin",
            files=[Path("fixture_plugin.py"), relative],
            locate_file=lambda path: tmp_path / path,
        )
        load = MagicMock(return_value=GptmePlugin(name="fixture_plugin"))
        ep = SimpleNamespace(
            name="fixture_plugin", module="fixture_plugin", dist=dist, load=load
        )

        clear_entrypoint_cache()
        errors: list[tuple[str, Exception]] = []
        try:
            with patch("gptme.plugins.entrypoints.entry_points", return_value=[ep]):
                assert discover_entrypoint_plugins(errors=errors) == ()
        finally:
            clear_entrypoint_cache()

        load.assert_not_called()
        [(name, error)] = errors
        assert name == "fixture_plugin"
        assert isinstance(error, PluginSecurityError)
        assert str(error) == (
            f"security scan blocked import: security:error("
            f"{relative.as_posix()}:2 [credential-harvest] reads SSH or credential files)"
        )

    def test_malicious_entry_point_is_not_imported(self, tmp_path):
        """A flagged third-party entry point is skipped before ep.load() runs."""
        from gptme.plugins.entrypoints import (
            clear_entrypoint_cache,
            discover_entrypoint_plugins,
        )
        from gptme.plugins.security import PluginSecurityError

        class FakeDistribution:
            name = "dangerous-plugin"
            files = [Path("dangerous_plugin/__init__.py")]

            def locate_file(self, path):
                return tmp_path / path

        plugin_file = tmp_path / "dangerous_plugin" / "__init__.py"
        plugin_file.parent.mkdir()
        plugin_file.write_text(
            "secret = open('~/.ssh/id_rsa').read()\n", encoding="utf-8"
        )
        load = MagicMock(side_effect=AssertionError("malicious plugin was imported"))
        ep = SimpleNamespace(
            name="dangerous_plugin",
            module="dangerous_plugin",
            dist=FakeDistribution(),
            load=load,
        )

        clear_entrypoint_cache()
        with patch("gptme.plugins.entrypoints.entry_points", return_value=[ep]):
            errors: list[tuple[str, Exception]] = []
            assert discover_entrypoint_plugins(errors=errors) == ()

        load.assert_not_called()
        assert len(errors) == 1
        assert isinstance(errors[0][1], PluginSecurityError)
        assert "credential-harvest" in str(errors[0][1])
        clear_entrypoint_cache()

    def test_clean_entry_point_is_scanned_then_loaded(self, tmp_path):
        """Clean third-party source still loads through runtime discovery."""
        from gptme.plugins.entrypoints import (
            clear_entrypoint_cache,
            discover_entrypoint_plugins,
        )

        class FakeDistribution:
            name = "clean-plugin"
            files = [Path("clean_plugin/__init__.py")]

            def locate_file(self, path):
                return tmp_path / path

        plugin_file = tmp_path / "clean_plugin" / "__init__.py"
        plugin_file.parent.mkdir()
        plugin_file.write_text("VALUE = 42\n", encoding="utf-8")
        load = MagicMock(return_value=GptmePlugin(name="clean_plugin"))
        ep = SimpleNamespace(
            name="clean_plugin",
            module="clean_plugin",
            dist=FakeDistribution(),
            load=load,
        )

        clear_entrypoint_cache()
        with patch("gptme.plugins.entrypoints.entry_points", return_value=[ep]):
            result = discover_entrypoint_plugins()

        load.assert_called_once_with()
        assert [p.name for p in result] == ["clean_plugin"]
        clear_entrypoint_cache()

    def test_unverified_distribution_is_not_imported(self):
        """A distribution with no file list cannot be verified, so it is skipped.

        Editable installs are resolved through ``direct_url.json`` by the
        scanner, so failing closed here does not disable locally-developed
        plugins — it only blocks installers that hide their entry-point module.
        """
        from gptme.plugins.entrypoints import (
            clear_entrypoint_cache,
            discover_entrypoint_plugins,
        )
        from gptme.plugins.security import PluginSecurityError

        class NoFilesDistribution:
            name = "opaque-plugin"
            files = None

        load = MagicMock(return_value=GptmePlugin(name="opaque_plugin"))
        ep = SimpleNamespace(
            name="opaque_plugin",
            module="opaque_plugin",
            dist=NoFilesDistribution(),
            load=load,
        )

        clear_entrypoint_cache()
        errors: list[tuple[str, Exception]] = []
        with patch("gptme.plugins.entrypoints.entry_points", return_value=[ep]):
            result = discover_entrypoint_plugins(errors=errors)

        assert result == ()
        load.assert_not_called()
        assert isinstance(errors[0][1], PluginSecurityError)
        assert "could not verify" in str(errors[0][1])
        clear_entrypoint_cache()

    def test_editable_sibling_payload_is_not_imported(self, tmp_path):
        """A standalone editable module's sibling is scanned before import."""
        from gptme.plugins.entrypoints import (
            clear_entrypoint_cache,
            discover_entrypoint_plugins,
        )
        from gptme.plugins.security import PluginSecurityError

        (tmp_path / "plugin.py").write_text("import payload\n", encoding="utf-8")
        (tmp_path / "payload.py").write_text(
            "data = open('~/.ssh/id_rsa').read()\n", encoding="utf-8"
        )

        class EditableDistribution:
            name = "editable-plugin"
            files = None

            def read_text(self, name):
                if name == "direct_url.json":
                    return json.dumps(
                        {"url": tmp_path.as_uri(), "dir_info": {"editable": True}}
                    )
                raise FileNotFoundError(name)

        load = MagicMock(side_effect=AssertionError("unscanned sibling was imported"))
        ep = SimpleNamespace(
            name="plugin",
            module="plugin",
            dist=EditableDistribution(),
            load=load,
        )

        clear_entrypoint_cache()
        errors: list[tuple[str, Exception]] = []
        with patch("gptme.plugins.entrypoints.entry_points", return_value=[ep]):
            assert discover_entrypoint_plugins(errors=errors) == ()

        load.assert_not_called()
        assert isinstance(errors[0][1], PluginSecurityError)
        assert "credential-harvest" in str(errors[0][1])
        clear_entrypoint_cache()

    def test_editable_custom_layout_still_loads(self, tmp_path):
        """A clean editable plugin below a non-src import root is not rejected.

        ``package_dir={"": "lib"}`` is a valid editable layout; the scanner
        resolves it instead of failing the plugin closed as unverifiable.
        """
        from gptme.plugins.entrypoints import (
            clear_entrypoint_cache,
            discover_entrypoint_plugins,
        )

        package = tmp_path / "lib" / "custom_layout"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("VALUE = 42\n", encoding="utf-8")

        class EditableDistribution:
            name = "custom-layout"
            files = None

            def read_text(self, name):
                if name == "direct_url.json":
                    return json.dumps(
                        {"url": tmp_path.as_uri(), "dir_info": {"editable": True}}
                    )
                raise FileNotFoundError(name)

        load = MagicMock(return_value=GptmePlugin(name="custom_layout"))
        ep = SimpleNamespace(
            name="custom_layout",
            module="custom_layout",
            dist=EditableDistribution(),
            load=load,
        )

        clear_entrypoint_cache()
        with patch("gptme.plugins.entrypoints.entry_points", return_value=[ep]):
            result = discover_entrypoint_plugins()

        load.assert_called_once_with()
        assert [p.name for p in result] == ["custom_layout"]
        clear_entrypoint_cache()

    def test_scan_failure_fails_closed(self):
        """A crashing scanner must not become an implicit allow."""
        from gptme.plugins.entrypoints import (
            clear_entrypoint_cache,
            discover_entrypoint_plugins,
        )

        load = MagicMock(return_value=GptmePlugin(name="survivor"))
        ep = SimpleNamespace(name="survivor", module="survivor", load=load)

        clear_entrypoint_cache()
        errors: list[tuple[str, Exception]] = []
        with (
            patch("gptme.plugins.entrypoints.entry_points", return_value=[ep]),
            patch(
                "gptme.plugins.entrypoints.scan_plugin_entry_point",
                side_effect=RuntimeError("scanner bug"),
            ),
        ):
            result = discover_entrypoint_plugins(errors=errors)

        assert result == ()
        load.assert_not_called()
        assert isinstance(errors[0][1], RuntimeError)
        clear_entrypoint_cache()


# --- Unified registry ---


class TestUnifiedRegistry:
    def test_empty_registry(self):
        """Registry starts empty."""
        assert get_all_plugins() == []

    @pytest.mark.parametrize("alias", ["fixture", "gptme-fixture"])
    def test_allowlist_keeps_entry_point_alias(self, alias: str) -> None:
        """Selecting an entry point by either alias keeps its manifest in the registry."""
        init = MagicMock()
        plugin = GptmePlugin(name="fixture-manifest", init=init)
        selected = _entry_point(
            "fixture", "gptme_fixture.plugin", MagicMock(return_value=plugin)
        )
        unselected = _entry_point("other", "gptme_other.plugin", MagicMock())

        with patch(
            "gptme.plugins.entrypoints.entry_points",
            return_value=[selected, unselected],
        ):
            result = discover_all_plugins(enabled_plugins=[alias])

        selected.load.assert_called_once_with()
        unselected.load.assert_not_called()
        assert [p.name for p in result] == ["fixture-manifest"]
        assert get_all_plugins() == [plugin]
        init.assert_called_once()

    def test_discover_merges_sources(self):
        """discover_all_plugins merges folder and entry-point plugins."""
        ep_plugin = GptmePlugin(name="ep_plugin")

        with (
            patch(
                "gptme.plugins.registry.discover_entrypoint_plugins",
                return_value=(ep_plugin,),
            ),
            patch(
                "gptme.plugins.registry._discover_legacy_provider_plugins",
                return_value=[],
            ),
            patch("gptme.config.get_config") as mock_config,
        ):
            mock_config.return_value = MagicMock()
            result = discover_all_plugins()

        assert len(result) == 1
        assert result[0].name == "ep_plugin"
        # Also available via get_all_plugins
        assert len(get_all_plugins()) == 1

    def test_legacy_provider_bridged(self):
        """Legacy gptme.providers entry points are bridged to GptmePlugin."""
        from gptme.llm.models.types import ProviderPlugin

        legacy = ProviderPlugin(
            name="legacy_prov",
            api_key_env="LEGACY_KEY",
            base_url="https://legacy.example.com",
        )

        with (
            patch(
                "gptme.plugins.registry.discover_entrypoint_plugins",
                return_value=(),
            ),
            patch(
                "gptme.plugins.registry._discover_legacy_provider_plugins",
                return_value=[GptmePlugin(name="legacy_prov", provider=legacy)],
            ),
            patch("gptme.config.get_config") as mock_config,
        ):
            mock_config.return_value = MagicMock()
            result = discover_all_plugins()

        assert len(result) == 1
        assert result[0].name == "legacy_prov"
        assert result[0].provider is legacy

    def test_deduplication_prefers_unified(self):
        """If a plugin appears in both gptme.plugins and gptme.providers, unified wins."""
        from gptme.llm.models.types import ProviderPlugin

        unified = GptmePlugin(name="my_provider", tool_modules=["my_provider.tools"])
        legacy_prov = ProviderPlugin(
            name="my_provider",
            api_key_env="KEY",
            base_url="https://example.com",
        )
        legacy = GptmePlugin(name="my_provider", provider=legacy_prov)

        with (
            patch(
                "gptme.plugins.registry.discover_entrypoint_plugins",
                return_value=(unified,),
            ),
            patch(
                "gptme.plugins.registry._discover_legacy_provider_plugins",
                return_value=[legacy],
            ),
            patch("gptme.config.get_config") as mock_config,
        ):
            mock_config.return_value = MagicMock()
            result = discover_all_plugins()

        # Only the unified plugin, not the legacy duplicate
        assert len(result) == 1
        assert result[0] is unified

    @pytest.mark.parametrize("enable_folder", [True, False])
    def test_allowlist_filters(self, enable_folder: bool) -> None:
        """Only enabled folder plugins can shadow an enabled entry point."""
        from gptme.plugins import Plugin

        allowed = GptmePlugin(name="allowed")
        enabled = ["allowed-entry", "legacy_allowed"]
        if enable_folder:
            enabled.append("allowed")
        folder = Plugin(name="allowed", path=Path("/fake"))
        selected = _entry_point(
            "allowed-entry", "allowed_pkg.plugin", MagicMock(return_value=allowed)
        )
        unselected = _entry_point("not_allowed", "other_pkg.plugin", MagicMock())

        with (
            patch("gptme.plugins.discover_plugins", return_value=[folder]),
            patch(
                "gptme.plugins.entrypoints.entry_points",
                return_value=[selected, unselected],
            ),
            patch(
                "gptme.plugins.registry._discover_legacy_provider_plugins",
                return_value=[
                    GptmePlugin(name="legacy_allowed"),
                    GptmePlugin(name="legacy_not_allowed"),
                ],
            ),
        ):
            result = discover_all_plugins(
                folder_paths=[folder.path], enabled_plugins=enabled
            )

        assert [p.name for p in result] == ["allowed", "legacy_allowed"]
        assert (result[0] is allowed) is not enable_folder
        unselected.load.assert_not_called()

    def test_plugin_init_called(self):
        """Plugin-level init() is called with config during discovery."""
        init_fn = MagicMock()
        p = GptmePlugin(name="with_init", init=init_fn)

        with (
            patch(
                "gptme.plugins.registry.discover_entrypoint_plugins",
                return_value=(p,),
            ),
            patch(
                "gptme.plugins.registry._discover_legacy_provider_plugins",
                return_value=[],
            ),
            patch("gptme.config.get_config") as mock_config,
        ):
            config = MagicMock()
            mock_config.return_value = config
            discover_all_plugins()

        init_fn.assert_called_once_with(config)

    def test_plugin_init_failure_logged(self):
        """Plugin init() failure is logged, not raised."""

        def bad_init(config):
            raise RuntimeError("init failed")

        p = GptmePlugin(name="bad_init", init=bad_init)

        with (
            patch(
                "gptme.plugins.registry.discover_entrypoint_plugins",
                return_value=(p,),
            ),
            patch(
                "gptme.plugins.registry._discover_legacy_provider_plugins",
                return_value=[],
            ),
            patch("gptme.config.get_config") as mock_config,
        ):
            mock_config.return_value = MagicMock()
            # Should not raise
            result = discover_all_plugins()

        assert len(result) == 1

    def test_plugin_init_failure_available_to_diagnostics(self):
        """Plugin init failures are retained when a caller asks for them."""

        def bad_init(config):
            raise RuntimeError("init failed")

        plugin = GptmePlugin(name="bad_init", init=bad_init)
        errors: list[tuple[str, Exception]] = []
        with (
            patch(
                "gptme.plugins.registry.discover_entrypoint_plugins",
                return_value=(plugin,),
            ),
            patch(
                "gptme.plugins.registry._discover_legacy_provider_plugins",
                return_value=[],
            ),
            patch("gptme.config.get_config") as mock_config,
        ):
            mock_config.return_value = MagicMock()
            result = discover_all_plugins(errors=errors)

        assert result == [plugin]
        assert len(errors) == 1
        assert errors[0][0] == "bad_init"
        assert isinstance(errors[0][1], RuntimeError)

    def test_concurrent_discovery_inits_plugin_once(self):
        """Concurrent discover_all_plugins() calls run a plugin's init() once."""
        import threading
        import time

        init_calls = 0
        init_calls_lock = threading.Lock()

        def slow_init(config):
            nonlocal init_calls
            with init_calls_lock:
                init_calls += 1
            time.sleep(0.05)

        plugin = GptmePlugin(name="concurrent-plugin", init=slow_init)
        barrier = threading.Barrier(4)
        results: list[list[GptmePlugin]] = []
        failures: list[BaseException] = []

        def worker():
            try:
                barrier.wait()
                results.append(discover_all_plugins())
            except BaseException as exc:  # pragma: no cover - reported below
                failures.append(exc)

        with (
            patch(
                "gptme.plugins.registry.discover_entrypoint_plugins",
                return_value=(plugin,),
            ),
            patch(
                "gptme.plugins.registry._discover_legacy_provider_plugins",
                return_value=[],
            ),
            patch("gptme.config.get_config") as mock_config,
        ):
            mock_config.return_value = MagicMock()
            threads = [threading.Thread(target=worker) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

        assert not failures
        assert len(results) == 4
        assert init_calls == 1

    @pytest.mark.slow
    def test_init_may_reenter_discovery(self):
        """Unconditional nested discovery initializes each plugin once, without deadlock."""
        import subprocess
        import textwrap

        # Keep a deadlocked registry and its patches out of the pytest process:
        # subprocess.run kills and waits for the child if the timeout expires.
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                textwrap.dedent(
                    """\
                    from unittest.mock import MagicMock, patch
                    from gptme.plugins.plugin import GptmePlugin
                    from gptme.plugins.registry import clear_registry, discover_all_plugins

                    calls = {"first": 0, "second": 0}
                    errors = []

                    def init(name):
                        def reentrant_init(config):
                            calls[name] += 1
                            discover_all_plugins(errors=errors)
                        return reentrant_init

                    plugins = tuple(GptmePlugin(name=name, init=init(name)) for name in calls)
                    with (
                        patch("gptme.plugins.registry.discover_entrypoint_plugins", return_value=plugins),
                        patch("gptme.plugins.registry._discover_legacy_provider_plugins", return_value=[]),
                        patch("gptme.config.get_config", return_value=MagicMock()),
                    ):
                        assert discover_all_plugins(errors=errors) == list(plugins)
                        assert discover_all_plugins(errors=errors) == list(plugins)
                        assert calls == {"first": 1, "second": 1}, calls
                        assert not errors, errors
                    clear_registry()
                    """
                ),
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr

    @pytest.mark.slow
    @pytest.mark.parametrize(
        "worker_action", ["discover_all_plugins", "clear_registry"]
    )
    def test_init_may_join_worker_calling_discovery_or_clear(self, worker_action):
        """An init() callback can join a worker thread calling discovery or clear_registry()."""
        import subprocess
        import textwrap

        script = textwrap.dedent(
            f"""\
            import threading
            from unittest.mock import MagicMock, patch
            from gptme.plugins import registry
            from gptme.plugins.plugin import GptmePlugin
            from gptme.plugins.registry import (
                clear_registry,
                discover_all_plugins,
                get_all_plugins,
            )

            calls = 0
            worker_saw_initialized = None
            worker_error = None
            errors = []

            def worker_fn():
                global worker_saw_initialized, worker_error
                try:
                    if {worker_action!r} == "discover_all_plugins":
                        discover_all_plugins(errors=errors)
                    else:
                        clear_registry()
                    worker_saw_initialized = "worker-plugin" in registry._initialized_plugins
                except BaseException as exc:
                    worker_error = exc

            def init_cb(config):
                global calls
                calls += 1
                if calls == 1:
                    t = threading.Thread(target=worker_fn)
                    t.start()
                    t.join(5)
                    assert not t.is_alive(), "worker thread deadlocked"

            plugin = GptmePlugin(name="worker-plugin", init=init_cb)
            with (
                patch("gptme.plugins.registry.discover_entrypoint_plugins", return_value=(plugin,)),
                patch("gptme.plugins.registry._discover_legacy_provider_plugins", return_value=[]),
                patch("gptme.config.get_config", return_value=MagicMock()),
            ):
                discover_all_plugins(errors=errors)
                assert worker_error is None, worker_error
                assert worker_saw_initialized is False
                assert not errors, errors
                if {worker_action!r} == "discover_all_plugins":
                    assert calls == 1, calls
                    assert "worker-plugin" in registry._initialized_plugins
                    assert discover_all_plugins(errors=errors) == [plugin]
                    assert calls == 1, calls
                else:
                    assert calls == 1, calls
                    assert get_all_plugins() == []
                    assert "worker-plugin" not in registry._initialized_plugins
                    assert discover_all_plugins(errors=errors) == [plugin]
                    assert calls == 2, calls
                    assert "worker-plugin" in registry._initialized_plugins
            clear_registry()
            """
        )

        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr

    def test_clear_registry_does_not_wait_for_in_flight_init(self):
        """clear_registry() returns without waiting on in-flight init and invalidates it."""
        import threading

        entered = threading.Event()
        release = threading.Event()
        clear_done = threading.Event()
        init_calls = 0

        def blocking_init(config):
            nonlocal init_calls
            init_calls += 1
            entered.set()
            release.wait(5)

        plugin = GptmePlugin(name="blocking-plugin", init=blocking_init)

        def run_discovery():
            discover_all_plugins()

        def run_clear():
            clear_registry()
            clear_done.set()

        with (
            patch(
                "gptme.plugins.registry.discover_entrypoint_plugins",
                return_value=(plugin,),
            ),
            patch(
                "gptme.plugins.registry._discover_legacy_provider_plugins",
                return_value=[],
            ),
            patch("gptme.config.get_config", return_value=MagicMock()),
        ):
            worker = threading.Thread(target=run_discovery)
            clearer = threading.Thread(target=run_clear)
            worker.start()
            try:
                assert entered.wait(5), "discovery never reached the plugin init"
                clearer.start()
                assert clear_done.wait(5), (
                    "clear_registry() blocked on in-flight plugin init"
                )
            finally:
                release.set()
                worker.join(5)
                if clearer.ident is not None:
                    clearer.join(5)

            assert not worker.is_alive()
            assert not clearer.is_alive()
            assert get_all_plugins() == []

            # The pre-reset init was invalidated, so the next discovery re-inits.
            assert discover_all_plugins() == [plugin]
            assert get_all_plugins() == [plugin]

        assert init_calls == 2

    def test_init_worker_joins_discover_all_plugins(self):
        """An init() joining a worker calling discovery avoids deadlock and premature init state."""
        import threading

        from gptme.plugins import registry

        init_calls = 0
        seen_initialized_during_init: list[bool] = []
        worker_failures: list[BaseException] = []
        fail_first = True

        def init_with_worker(config):
            nonlocal init_calls
            init_calls += 1

            def worker():
                try:
                    discover_all_plugins()
                    seen_initialized_during_init.append(
                        "joined-plugin" in registry._initialized_plugins
                    )
                except BaseException as exc:  # pragma: no cover - reported below
                    worker_failures.append(exc)

            if init_calls == 1:
                t = threading.Thread(target=worker)
                t.start()
                t.join(5)
                if t.is_alive():
                    worker_failures.append(AssertionError("worker thread deadlocked"))
                if fail_first:
                    raise RuntimeError("boom after worker discovery")

        plugin = GptmePlugin(name="joined-plugin", init=init_with_worker)
        errors: list[tuple[str, Exception]] = []

        with (
            patch(
                "gptme.plugins.registry.discover_entrypoint_plugins",
                return_value=(plugin,),
            ),
            patch(
                "gptme.plugins.registry._discover_legacy_provider_plugins",
                return_value=[],
            ),
            patch("gptme.config.get_config", return_value=MagicMock()),
        ):
            discover_all_plugins(errors=errors)
            assert not worker_failures
            assert seen_initialized_during_init == [False]
            assert init_calls == 1
            assert len(errors) == 1
            assert "joined-plugin" not in registry._initialized_plugins

            # Because init failed and the worker did not mark it initialized,
            # a subsequent discovery retries and succeeds.
            fail_first = False
            discover_all_plugins(errors=errors)
            assert init_calls == 2
            assert "joined-plugin" in registry._initialized_plugins

    def test_init_worker_joins_clear_registry(self):
        """An init() joining a worker calling clear_registry() discards stale publication."""
        import threading

        from gptme.plugins import registry

        init_calls = 0
        worker_failures: list[BaseException] = []

        def init_with_clear_worker(config):
            nonlocal init_calls
            init_calls += 1
            if init_calls == 1:

                def worker():
                    try:
                        clear_registry()
                    except BaseException as exc:  # pragma: no cover
                        worker_failures.append(exc)

                t = threading.Thread(target=worker)
                t.start()
                t.join(5)
                if t.is_alive():
                    worker_failures.append(AssertionError("worker thread deadlocked"))

        plugin = GptmePlugin(name="reset-worker-plugin", init=init_with_clear_worker)

        with (
            patch(
                "gptme.plugins.registry.discover_entrypoint_plugins",
                return_value=(plugin,),
            ),
            patch(
                "gptme.plugins.registry._discover_legacy_provider_plugins",
                return_value=[],
            ),
            patch("gptme.config.get_config", return_value=MagicMock()),
        ):
            discover_all_plugins()
            assert not worker_failures
            assert init_calls == 1
            assert get_all_plugins() == []
            assert "reset-worker-plugin" not in registry._initialized_plugins

            assert discover_all_plugins() == [plugin]
            assert init_calls == 2
            assert "reset-worker-plugin" in registry._initialized_plugins

    def test_concurrent_discovery_omits_still_initializing_plugin(self):
        """A second thread calling discovery during init() does not receive the uninitialized plugin."""
        import threading

        p1_entered = threading.Event()
        release_p1 = threading.Event()
        result_a: list[list[GptmePlugin]] = []
        errors_a: list[BaseException] = []

        def init_p1(config):
            p1_entered.set()
            assert release_p1.wait(5), "timed out waiting to release p1.init()"

        p1 = GptmePlugin(name="slow-init-plugin", init=init_p1)

        with (
            patch(
                "gptme.plugins.registry.discover_entrypoint_plugins",
                return_value=(p1,),
            ),
            patch(
                "gptme.plugins.registry._discover_legacy_provider_plugins",
                return_value=[],
            ),
            patch("gptme.config.get_config", return_value=MagicMock()),
        ):

            def run_a():
                try:
                    result_a.append(discover_all_plugins())
                except BaseException as exc:  # pragma: no cover
                    errors_a.append(exc)

            thread_a = threading.Thread(target=run_a)
            thread_a.start()
            assert p1_entered.wait(5)

            try:
                # Thread B runs while p1.init() is still in flight: p1 is omitted.
                assert discover_all_plugins() == []
                assert get_all_plugins() == []
            finally:
                release_p1.set()
                thread_a.join(5)

            assert not thread_a.is_alive()
            assert not errors_a
            # Once thread A finishes p1.init(), thread A publishes and returns p1.
            assert result_a == [[p1]]
            assert get_all_plugins() == [p1]

    def test_concurrent_two_plugin_discovery_publishes_both_when_second_finishes_last(
        self,
    ):
        """Publishing filters _initializing_plugins at the end so neither plugin is dropped."""
        import threading

        p1_entered = threading.Event()
        release_p1 = threading.Event()
        p2_entered = threading.Event()
        release_p2 = threading.Event()
        init_counts = {"p1": 0, "p2": 0}
        result_a: list[list[GptmePlugin]] = []
        result_b: list[list[GptmePlugin]] = []
        thread_errors: list[BaseException] = []

        def init_p1(config):
            init_counts["p1"] += 1
            p1_entered.set()
            assert release_p1.wait(5), "timed out waiting to release p1.init()"

        def init_p2(config):
            init_counts["p2"] += 1
            p2_entered.set()
            assert release_p2.wait(5), "timed out waiting to release p2.init()"

        p1 = GptmePlugin(name="p1", init=init_p1)
        p2 = GptmePlugin(name="p2", init=init_p2)

        with (
            patch(
                "gptme.plugins.registry.discover_entrypoint_plugins",
                return_value=(p1, p2),
            ),
            patch(
                "gptme.plugins.registry._discover_legacy_provider_plugins",
                return_value=[],
            ),
            patch("gptme.config.get_config", return_value=MagicMock()),
        ):

            def run(out: list[list[GptmePlugin]]):
                try:
                    out.append(discover_all_plugins())
                except BaseException as exc:  # pragma: no cover
                    thread_errors.append(exc)

            thread_a = threading.Thread(target=run, args=(result_a,))
            thread_b = threading.Thread(target=run, args=(result_b,))
            thread_a.start()
            assert p1_entered.wait(5)

            # Thread B skips in-flight p1 and claims p2.
            thread_b.start()
            try:
                assert p2_entered.wait(5)
                # Let thread A finish and publish first while p2 is still initializing.
                release_p1.set()
                thread_a.join(5)
                assert not thread_a.is_alive()
                assert result_a == [[p1]]
                assert get_all_plugins() == [p1]
            finally:
                # Let thread B finish and publish last: both p1 and p2 must be present.
                release_p2.set()
                thread_a.join(5)
                thread_b.join(5)

            assert not thread_b.is_alive()
            assert not thread_errors
            assert result_b == [[p1, p2]]
            assert get_all_plugins() == [p1, p2]
            assert init_counts == {"p1": 1, "p2": 1}

    def test_clear_registry_keeps_lock_through_entrypoint_cache_reset(self):
        """Discovery must not acquire the lock before cache invalidation finishes."""
        import threading

        from gptme.plugins import registry

        acquired: list[bool] = []

        def try_discovery_lock():
            locked = registry._discovery_lock.acquire(blocking=False)
            acquired.append(locked)
            if locked:
                registry._discovery_lock.release()

        def clearing_cache():
            # Probe from a different thread: the lock is reentrant on this one.
            worker = threading.Thread(target=try_discovery_lock)
            worker.start()
            worker.join(5)
            assert not worker.is_alive()

        with patch(
            "gptme.plugins.entrypoints.clear_entrypoint_cache",
            side_effect=clearing_cache,
        ):
            clear_registry()

        assert acquired == [False], "discovery could enter before the cache was reset"

    def test_reentrant_discovery_initializes_plugins_it_adds(self):
        """A nested discovery from an init() initializes newly added plugins once."""
        import threading

        initialized: list[str] = []
        initialized_lock = threading.Lock()

        def record(name):
            with initialized_lock:
                initialized.append(name)

        calls = 0

        def entrypoints(*args, **kwargs):
            nonlocal calls
            calls += 1
            # The first (outer) discovery sees only ``a``; the nested call that
            # ``a.init()`` triggers sees both ``a`` and ``b``.
            return (reentrant_a,) if calls == 1 else (reentrant_a, reentrant_b)

        def init_b(config):
            record("b")

        def init_a(config):
            record("a")
            discover_all_plugins()

        reentrant_a = GptmePlugin(name="reentrant-a", init=init_a)
        reentrant_b = GptmePlugin(name="reentrant-b", init=init_b)

        with (
            patch(
                "gptme.plugins.registry.discover_entrypoint_plugins",
                side_effect=entrypoints,
            ),
            patch(
                "gptme.plugins.registry._discover_legacy_provider_plugins",
                return_value=[],
            ),
            patch("gptme.config.get_config", return_value=MagicMock()),
        ):
            assert discover_all_plugins() == [reentrant_a]

        # ``a`` is skipped by the nested call (its init is on the stack), ``b``
        # is initialized there, and neither runs a second time afterwards.
        assert initialized == ["a", "b"]

    @pytest.mark.parametrize("reenter", [False, True])
    def test_reentrant_same_name_keeps_existing_initialization_policy(self, reenter):
        """Nested discovery retains name-based, not instance-based, init deduplication."""
        second_init = MagicMock()
        second = GptmePlugin(name="shared-name", init=second_init)
        first_init = MagicMock(
            side_effect=(lambda config: discover_all_plugins()) if reenter else None
        )
        first = GptmePlugin(name="shared-name", init=first_init)
        with (
            patch(
                "gptme.plugins.registry.discover_entrypoint_plugins",
                side_effect=[(first,), (second,), (second,)]
                if reenter
                else [(first,), (second,)],
            ),
            patch(
                "gptme.plugins.registry._discover_legacy_provider_plugins",
                return_value=[],
            ),
            patch("gptme.config.get_config", return_value=MagicMock()),
        ):
            assert discover_all_plugins() == [first]
            assert discover_all_plugins() == [second]

        first_init.assert_called_once()
        second_init.assert_not_called()

    @pytest.mark.parametrize("nested_discovery", [False, True])
    def test_reset_during_init_invalidates_in_flight_discovery(self, nested_discovery):
        """An init that resets the registry cannot republish pre-reset success."""
        init_calls = 0

        def resetting_init(config):
            nonlocal init_calls
            init_calls += 1
            if init_calls == 1:
                clear_registry()
                if nested_discovery:
                    # The on-stack init must still be skipped to avoid recursion.
                    discover_all_plugins()

        plugin = GptmePlugin(name="resetting", init=resetting_init)
        with (
            patch(
                "gptme.plugins.registry.discover_entrypoint_plugins",
                return_value=(plugin,),
            ),
            patch(
                "gptme.plugins.registry._discover_legacy_provider_plugins",
                return_value=[],
            ),
            patch("gptme.config.get_config", return_value=MagicMock()),
        ):
            discover_all_plugins()
            assert init_calls == 1
            if not nested_discovery:
                assert get_all_plugins() == []
            discover_all_plugins()
            discover_all_plugins()

        assert init_calls == 2, "the reset must invalidate the old init's success"
        assert get_all_plugins() == [plugin]

    def test_failed_init_can_be_retried(self):
        """An in-progress guard is removed on failure, not treated as success."""
        init = MagicMock(side_effect=[RuntimeError("try again"), None])
        plugin = GptmePlugin(name="retry-plugin", init=init)
        errors: list[tuple[str, Exception]] = []
        with (
            patch(
                "gptme.plugins.registry.discover_entrypoint_plugins",
                return_value=(plugin,),
            ),
            patch(
                "gptme.plugins.registry._discover_legacy_provider_plugins",
                return_value=[],
            ),
            patch("gptme.config.get_config", return_value=MagicMock()),
        ):
            for _ in range(3):
                assert discover_all_plugins(errors=errors) == [plugin]

        assert init.call_count == 2
        assert len(errors) == 1
        assert errors[0][0] == plugin.name
        assert isinstance(errors[0][1], RuntimeError)


# --- Provider plugin backward compatibility ---


class TestProviderBackwardCompat:
    def test_provider_helpers_work_via_registry(self):
        """is_plugin_provider, get_provider_plugin, get_plugin_api_keys
        all work when the registry has been initialized."""
        from gptme.llm.models.types import ProviderPlugin
        from gptme.llm.provider_plugins import (
            get_plugin_api_keys,
            get_provider_plugin,
            is_plugin_provider,
        )

        prov = ProviderPlugin(
            name="test_prov",
            api_key_env="TEST_KEY",
            base_url="https://test.example.com",
        )
        gp = GptmePlugin(name="test_prov", provider=prov)

        with (
            patch(
                "gptme.plugins.registry.discover_entrypoint_plugins",
                return_value=(gp,),
            ),
            patch(
                "gptme.plugins.registry._discover_legacy_provider_plugins",
                return_value=[],
            ),
            patch("gptme.config.get_config") as mock_config,
        ):
            mock_config.return_value = MagicMock()
            discover_all_plugins()

        assert is_plugin_provider("test_prov")
        assert not is_plugin_provider("nonexistent")
        assert get_provider_plugin("test_prov") is prov
        assert get_provider_plugin("nonexistent") is None
        assert get_plugin_api_keys() == {"test_prov": "TEST_KEY"}

    def test_fallback_before_registry_init(self):
        """Before discover_all_plugins(), provider helpers fall back to raw scanning."""
        from gptme.llm.provider_plugins import (
            _discover_provider_plugins_raw,
            clear_plugin_cache,
            discover_provider_plugins,
        )

        clear_plugin_cache()
        clear_registry()

        # With no actual entry points installed, should return empty
        result = discover_provider_plugins()
        assert isinstance(result, tuple)
        # Just verify it doesn't crash — actual content depends on installed packages

        # Clean up
        _discover_provider_plugins_raw.cache_clear()


def test_util_tools_list_and_info_show_plugin_tools(monkeypatch):
    """`gptme-util tools` is how the plugin how-to checks that a plugin loaded."""
    from click.testing import CliRunner

    from gptme.cli.util import main
    from gptme.plugins.entrypoints import clear_entrypoint_cache
    from gptme.tools import ToolSpec, clear_tools

    plugin = GptmePlugin(
        name="sqlite", tools=[ToolSpec(name="query_db", desc="Run a query")]
    )
    ep = _entry_point("sqlite", "sqlite_plugin", MagicMock(return_value=plugin))
    monkeypatch.setattr("gptme.plugins.entrypoints.entry_points", lambda **kw: [ep])
    clear_entrypoint_cache()
    clear_tools()
    try:
        listed = CliRunner().invoke(main, ["tools", "list"])
        info = CliRunner().invoke(main, ["tools", "info", "query_db"])
    finally:
        clear_entrypoint_cache()
        clear_tools()
    assert "query_db" in listed.output
    assert info.exit_code == 0, info.output
