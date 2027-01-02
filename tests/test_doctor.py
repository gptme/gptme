"""Tests for the gptme doctor command."""

import importlib
import json
import logging
import os
import platform
import subprocess
import sys
import time
import types
from collections import UserDict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from click.testing import CliRunner
from rich.console import Console

from gptme.cli.doctor import (
    CheckResult,
    CheckStatus,
    _check_api_keys,
    _check_browser,
    _check_computer,
    _check_config,
    _check_default_model,
    _check_mcp,
    _check_permissions,
    _check_plugins,
    _check_proxy,
    _check_python_deps,
    _check_python_version,
    _check_tools,
    _check_version,
    _model_override_blocking_repair,
    _oauth_token_expiry,
    _probe_proxy_connect,
    _provider_has_placeholder_key,
    _provider_repair_needed,
    _subscription_default_candidate,
    _usable_providers,
    _validate_oauth_for_repair,
    main,
    print_results,
    run_diagnostics,
)
from gptme.config import Config, MCPConfig, MCPServerConfig, ModelsConfig, UserConfig
from gptme.credentials import STORED_CREDENTIALS_SOURCE
from gptme.info import ExtraInfo
from gptme.util.install import (
    get_browser_install_command,
    get_extras_install_command,
)


def _details_blob(details: str | list[str] | None) -> str:
    """Join structured doctor details for substring assertions."""
    if details is None:
        return ""
    if isinstance(details, list):
        return "\n".join(details)
    return details


class TestCheckStatus:
    """Test CheckStatus enum."""

    def test_all_statuses_exist(self):
        """Verify all expected statuses exist."""
        assert CheckStatus.OK
        assert CheckStatus.WARNING
        assert CheckStatus.ERROR
        assert CheckStatus.SKIPPED


class TestCheckResult:
    """Test CheckResult dataclass."""

    def test_basic_result(self):
        """Test creating a basic check result."""
        result = CheckResult(
            name="Test Check",
            status=CheckStatus.OK,
            message="All good",
        )
        assert result.name == "Test Check"
        assert result.status == CheckStatus.OK
        assert result.message == "All good"
        assert result.details is None
        assert result.fix_hint is None
        assert result.provider is None

    def test_result_with_all_fields(self):
        """Test creating a check result with all fields."""
        result = CheckResult(
            name="Test Check",
            status=CheckStatus.ERROR,
            message="Something wrong",
            details="Detailed info",
            fix_hint="Try this fix",
        )
        assert result.details == "Detailed info"
        assert result.fix_hint == "Try this fix"


class TestCheckPythonVersion:
    """Test _check_python_version function."""

    def test_current_python_passes(self):
        """Test that the running Python version (must be >=3.11.5 to run gptme) is OK."""
        results = _check_python_version()
        assert len(results) == 1
        assert results[0].status == CheckStatus.OK
        assert "Python" in results[0].name

    def test_old_python_fails(self):
        """Test that Python < 3.11.5 produces an ERROR."""
        from collections import namedtuple

        VersionInfo = namedtuple("VersionInfo", ["major", "minor", "micro"])
        old_version = VersionInfo(3, 11, 4)
        with patch("gptme.cli.doctor.sys.version_info", old_version):
            results = _check_python_version()
        assert len(results) == 1
        assert results[0].status == CheckStatus.ERROR
        assert "3.11.4" in results[0].message
        assert results[0].fix_hint is not None

    def test_minimum_python_passes(self):
        """Test that exactly Python 3.11.5 is accepted."""
        from collections import namedtuple

        VersionInfo = namedtuple("VersionInfo", ["major", "minor", "micro"])
        min_version = VersionInfo(3, 11, 5)
        with patch("gptme.cli.doctor.sys.version_info", min_version):
            results = _check_python_version()
        assert len(results) == 1
        assert results[0].status == CheckStatus.OK

    def test_verbose_shows_executable(self):
        """Test that verbose mode shows the Python executable path."""
        results = _check_python_version(verbose=True)
        assert len(results) == 1
        assert results[0].details is not None


class TestCheckVersion:
    """Test _check_version function."""

    def test_returns_results(self):
        """Test that version check returns results."""
        results = _check_version()
        assert len(results) == 1
        assert "Version" in results[0].name

    @patch("gptme.cli.doctor.__version__", "0.31.0")
    def test_dev_install_skips_pypi(self):
        """Test that dev installs skip PyPI check."""
        with patch("importlib.metadata.version", return_value="0.31.0.dev123"):
            results = _check_version()
            assert len(results) == 1
            assert results[0].status == CheckStatus.OK
            assert "Development" in results[0].message

    @patch("gptme.cli.doctor.__version__", "0.31.0")
    def test_up_to_date(self):
        """Test that matching version shows OK."""
        import io
        import json as json_mod

        mock_resp = io.BytesIO(json_mod.dumps({"info": {"version": "0.31.0"}}).encode())
        mock_cm = patch("urllib.request.urlopen")
        with (
            patch("importlib.metadata.version", return_value="0.31.0"),
            mock_cm as mock_urlopen,
        ):
            mock_urlopen.return_value.__enter__ = lambda s: mock_resp
            mock_urlopen.return_value.__exit__ = lambda s, *a: None

            results = _check_version()
            assert len(results) == 1
            assert results[0].status == CheckStatus.OK
            assert "Up to date" in results[0].message

    @patch("gptme.cli.doctor.__version__", "0.30.0")
    def test_update_available(self):
        """Test that newer version triggers warning."""
        import io
        import json as json_mod

        mock_resp = io.BytesIO(json_mod.dumps({"info": {"version": "0.31.0"}}).encode())
        mock_cm = patch("urllib.request.urlopen")
        with (
            patch("importlib.metadata.version", return_value="0.30.0"),
            mock_cm as mock_urlopen,
        ):
            mock_urlopen.return_value.__enter__ = lambda s: mock_resp
            mock_urlopen.return_value.__exit__ = lambda s, *a: None

            results = _check_version()
            assert len(results) == 1
            assert results[0].status == CheckStatus.WARNING
            assert "0.31.0" in results[0].message
            assert results[0].fix_hint is not None

    @patch("gptme.cli.doctor.__version__", "0.32.0")
    def test_current_ahead_of_pypi(self):
        """Test that installed version newer than PyPI shows OK (no spurious warning)."""
        import io
        import json as json_mod

        mock_resp = io.BytesIO(json_mod.dumps({"info": {"version": "0.31.0"}}).encode())
        mock_cm = patch("urllib.request.urlopen")
        with (
            patch("importlib.metadata.version", return_value="0.32.0"),
            mock_cm as mock_urlopen,
        ):
            mock_urlopen.return_value.__enter__ = lambda s: mock_resp
            mock_urlopen.return_value.__exit__ = lambda s, *a: None

            results = _check_version()
            assert len(results) == 1
            assert results[0].status == CheckStatus.OK
            assert results[0].fix_hint is None
            assert "0.32.0" in results[0].message

    @patch("gptme.cli.doctor.__version__", "0.31.0")
    def test_network_error_graceful(self):
        """Test that network errors are handled gracefully."""
        with (
            patch("importlib.metadata.version", return_value="0.31.0"),
            patch("urllib.request.urlopen", side_effect=Exception("Network error")),
        ):
            results = _check_version()
            assert len(results) == 1
            # Should still report OK (installed version) not ERROR
            assert results[0].status == CheckStatus.OK
            assert "0.31.0" in results[0].message


class TestCheckBrowser:
    """Test _check_browser function."""

    @patch("importlib.util.find_spec", return_value=None)
    def test_no_playwright_returns_empty(self, mock_find):
        """Test that missing playwright returns no results."""
        results = _check_browser()
        assert len(results) == 0

    @patch("importlib.util.find_spec", return_value=True)
    def test_playwright_no_browsers(self, mock_find, tmp_path):
        """Test warning when playwright installed but no browsers."""
        with patch.dict("os.environ", {"PLAYWRIGHT_BROWSERS_PATH": str(tmp_path)}):
            results = _check_browser()
            assert len(results) == 1
            assert results[0].status == CheckStatus.WARNING
            assert "no browsers" in results[0].message.lower()
            assert results[0].fix_hint is not None

    @pytest.mark.parametrize(
        ("engine", "browser"),
        [("firefox", "firefox"), ("chromium", "chromium-headless-shell")],
    )
    @patch(
        "gptme.cli.doctor._expected_playwright_browsers",
        return_value=["chromium-1200", "firefox-1500"],
    )
    @patch("importlib.util.find_spec", return_value=True)
    def test_repair_installs_the_configured_engine(
        self, mock_find, mock_expected, tmp_path, monkeypatch, engine, browser
    ):
        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(tmp_path))
        monkeypatch.setenv("GPTME_BROWSER_ENGINE", engine)
        (tmp_path / "firefox-1460").mkdir()
        (result,) = _check_browser()
        assert result.fix_hint is not None
        assert result.fix_hint.endswith(f"playwright install {browser}")

    @patch("importlib.util.find_spec", return_value=True)
    def test_repair_uses_the_engine_of_the_project(
        self, mock_find, tmp_path, monkeypatch
    ):
        """Standalone doctor has no active project; it reads the cwd's gptme.toml."""
        (tmp_path / "gptme.toml").write_text('[env]\nBROWSER_ENGINE = "firefox"\n')
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("GPTME_BROWSER_ENGINE", raising=False)
        monkeypatch.delenv("BROWSER_ENGINE", raising=False)
        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(tmp_path / "none"))
        monkeypatch.setattr(
            "gptme.cli.doctor.get_config", lambda: Config(user=UserConfig())
        )
        (result,) = _check_browser()
        assert result.fix_hint is not None
        assert result.fix_hint.endswith("playwright install firefox")

    @patch(
        "importlib.util.find_spec",
        side_effect=lambda name, *_: None if name == "markdownify" else True,
    )
    def test_missing_markdownify_is_reported(self, mock_find, tmp_path):
        """An upgrade without the extra leaves playwright, but not the converter."""
        with patch.dict("os.environ", {"PLAYWRIGHT_BROWSERS_PATH": str(tmp_path)}):
            result = _check_browser()[0]
            assert result.status == CheckStatus.WARNING
            assert result.name == "Browser: markdownify"
            assert result.fix_hint == get_extras_install_command("browser")

    @patch("importlib.util.find_spec", return_value=True)
    def test_playwright_with_browsers(self, mock_find, tmp_path):
        """Test OK when playwright has browsers installed."""
        # Create fake browser directories
        (tmp_path / "chromium-1148").mkdir()
        (tmp_path / "firefox-1460").mkdir()

        with patch.dict("os.environ", {"PLAYWRIGHT_BROWSERS_PATH": str(tmp_path)}):
            results = _check_browser()
            assert len(results) == 1
            assert results[0].status == CheckStatus.OK
            assert "2 browser(s)" in results[0].message

    @patch(
        "gptme.cli.doctor._expected_playwright_browsers",
        return_value=["chromium-1200"],
    )
    @patch("importlib.util.find_spec", return_value=True)
    def test_playwright_revision_mismatch_warns(
        self, mock_find, mock_expected, tmp_path, monkeypatch
    ):
        """A stale browser cache is WARNING: the library expects another revision."""
        monkeypatch.setenv("GPTME_BROWSER_ENGINE", "chromium")
        (tmp_path / "chromium-1148").mkdir()

        with patch.dict("os.environ", {"PLAYWRIGHT_BROWSERS_PATH": str(tmp_path)}):
            results = _check_browser()
            assert len(results) == 1
            assert results[0].status == CheckStatus.WARNING
            assert "expected revision" in results[0].message
            assert results[0].fix_hint == get_browser_install_command()

    def test_the_suggested_browser_clears_the_mismatch(self, tmp_path, monkeypatch):
        """Playwright writes the hyphens of a browser's name as underscores on disk."""
        package = tmp_path / "playwright"
        driver = package / "driver" / "package"
        driver.mkdir(parents=True)
        (driver / "browsers.json").write_text(
            '{"browsers": [{"name": "chromium", "revision": "1200"},'
            ' {"name": "chromium-headless-shell", "revision": "1200"}]}'
        )
        spec = SimpleNamespace(origin=str(package / "__init__.py"))
        monkeypatch.setattr("importlib.util.find_spec", lambda _: spec)
        cache = tmp_path / "cache"
        (cache / "chromium-1148").mkdir(parents=True)
        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(cache))
        monkeypatch.setenv("GPTME_BROWSER_ENGINE", "chromium")
        assert [r.status for r in _check_browser()] == [CheckStatus.WARNING]

        (cache / "chromium_headless_shell-1200").mkdir()
        assert [r.status for r in _check_browser()] == [CheckStatus.OK]

    @patch(
        "gptme.cli.doctor._expected_playwright_browsers",
        return_value=["chromium-1200"],
    )
    @patch("importlib.util.find_spec", return_value=True)
    def test_browser_is_checked_with_a_broken_config(
        self, mock_find, mock_expected, tmp_path, monkeypatch
    ):
        """Only the hint depends on the config, so the check must survive it."""
        (tmp_path / "chromium-1148").mkdir()
        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(tmp_path))
        with patch("gptme.cli.doctor._doctor_config", side_effect=ValueError("toml")):
            (result,) = _check_browser()
        assert result.status == CheckStatus.WARNING
        assert "chromium-headless-shell" in (result.fix_hint or "")

    @patch(
        "gptme.cli.doctor._expected_playwright_browsers",
        return_value=["chromium-1200", "firefox-1400", "webkit-2000"],
    )
    @patch("importlib.util.find_spec", return_value=True)
    def test_partial_expected_browsers_stays_ok(
        self, mock_find, mock_expected, tmp_path
    ):
        """Installing a subset of browsers is a choice, not breakage."""
        (tmp_path / "chromium-1200").mkdir()

        with patch.dict("os.environ", {"PLAYWRIGHT_BROWSERS_PATH": str(tmp_path)}):
            results = _check_browser()
            assert len(results) == 1
            assert results[0].status == CheckStatus.OK


class TestCheckTools:
    """Test _check_tools function."""

    def test_finds_required_tools(self):
        """Test that required tools are checked."""
        results = _check_tools()

        # Should always check python3 and git
        tool_names = [r.name for r in results]
        assert any("python3" in name for name in tool_names)
        assert any("git" in name for name in tool_names)

    def test_python3_found(self):
        """Test that python3 is found (we're running in Python!)."""
        results = _check_tools()
        python_results = [r for r in results if "python3" in r.name]

        assert len(python_results) == 1
        assert python_results[0].status == CheckStatus.OK

    @patch("gptme.cli.doctor.subprocess.run")
    @patch("shutil.which", return_value="/usr/bin/gh")
    def test_gh_without_login_warns(self, _mock_which, mock_run):
        """gh on PATH without a login is a warning that says how to log in."""
        mock_run.return_value = subprocess.CompletedProcess(
            [], 1, stdout="You are not logged into any GitHub hosts.\n"
        )
        gh = next(r for r in _check_tools() if r.name == "Tool: gh")
        assert gh.status == CheckStatus.WARNING
        assert gh.fix_hint == "Run: gh auth login"
        assert mock_run.call_args.args[0][1:] == ["auth", "status"]

        mock_run.return_value = subprocess.CompletedProcess([], 0)
        gh = next(r for r in _check_tools() if r.name == "Tool: gh")
        assert gh.status == CheckStatus.OK

    @patch("gptme.cli.doctor.subprocess.run")
    @patch("shutil.which", return_value="/usr/bin/gh")
    def test_gh_login_that_cannot_be_checked_is_not_a_missing_login(
        self, _mock_which, mock_run
    ):
        """Offline, `gh auth status` fails for a stored Enterprise login too."""
        mock_run.return_value = subprocess.CompletedProcess(
            [], 1, stdout="X Failed to log in to ghe.example.com account me\n"
        )
        gh = next(r for r in _check_tools() if r.name == "Tool: gh")
        assert gh.status == CheckStatus.OK

    @patch("gptme.cli.doctor.subprocess.run")
    @patch("shutil.which", return_value="/usr/bin/gh")
    def test_gh_without_auth_token_command_is_not_a_missing_login(
        self, _mock_which, mock_run
    ):
        """An older gh has no `auth token`, and an Enterprise-only login fails it:
        `gh auth status` decides, so neither gets the "not logged in" warning."""
        mock_run.side_effect = lambda cmd, **_kw: subprocess.CompletedProcess(
            cmd, 1 if cmd[2] == "token" else 0
        )
        gh = next(r for r in _check_tools() if r.name == "Tool: gh")
        assert gh.status == CheckStatus.OK

    @patch("shutil.which")
    def test_missing_tool_warning(self, mock_which):
        """Test that missing optional tools produce warnings."""

        # Make all tools except python3 and git missing
        def which_side_effect(tool):
            if tool in ("python3", "git"):
                return f"/usr/bin/{tool}"
            return None

        mock_which.side_effect = which_side_effect

        results = _check_tools()

        # Optional tools should have warnings
        optional_results = [
            r for r in results if r.name not in ("Tool: python3", "Tool: git")
        ]
        for r in optional_results:
            assert r.status in (CheckStatus.WARNING, CheckStatus.OK)

    @patch("shutil.which")
    def test_missing_vips_hint_is_not_apt_brew_only(self, mock_which):
        """The vips hint must point somewhere usable on Windows too."""
        mock_which.side_effect = lambda t: (
            f"/usr/bin/{t}" if t in ("python3", "git") else None
        )

        vips = next(r for r in _check_tools() if r.name == "Tool: vips")

        assert vips.fix_hint is not None
        assert "https://www.libvips.org/install.html" in vips.fix_hint

    @patch("shutil.which")
    def test_missing_required_tool_error(self, mock_which):
        """Test that missing required tools produce errors."""

        def which_side_effect(tool):
            if tool == "git":
                return None  # git not found
            if tool == "python3":
                return "/usr/bin/python3"
            return None

        mock_which.side_effect = which_side_effect

        results = _check_tools()

        git_result = next(r for r in results if "git" in r.name)
        assert git_result.status == CheckStatus.ERROR
        assert git_result.fix_hint is not None


class TestCheckPythonDeps:
    """Test _check_python_deps function."""

    def test_returns_results(self):
        """Test that function returns results."""
        results = _check_python_deps()
        assert len(results) > 0

    def test_checks_known_deps(self):
        """Test that known optional deps are checked."""
        results = _check_python_deps()
        dep_names = [r.name for r in results]

        # Should check common optional deps (extras)
        # Names from info.py EXTRAS list (synced with pyproject.toml)
        assert any("browser" in name for name in dep_names)
        assert any("dspy" in name for name in dep_names)

    @pytest.mark.parametrize(
        ("method", "missing", "noted"),
        [("uvx", 2, True), ("uvx", 1, False), ("pipx", 2, False)],
    )
    def test_uv_hints_say_that_they_replace_each_other(
        self, monkeypatch, method, missing, noted
    ):
        """Running two `uv tool install` hints in turn would keep only the last extra."""
        extras = [
            ExtraInfo(name, i >= missing, "", ["x"], [] if i >= missing else ["x"])
            for i, name in enumerate(["server", "tui"])
        ]
        monkeypatch.setattr("gptme.cli.doctor.get_installed_extras", lambda: extras)
        for module in ("gptme.cli.doctor", "gptme.util.install"):
            monkeypatch.setattr(f"{module}.detect_install_environment", lambda: method)
        hints = [r.fix_hint for r in _check_python_deps() if r.fix_hint]
        assert len(hints) == missing
        assert all(("in one command" in hint) is noted for hint in hints)

    def test_names_the_missing_part_of_an_extra(self, monkeypatch):
        extras = [
            ExtraInfo("dspy", False, "DSPy", ["dspy", "other"], ["dspy"]),
            ExtraInfo("tui", False, "Terminal UI", ["textual"], ["textual"]),
            ExtraInfo("old", False, "Old", ["x"], ["x"], unsupported=["x"]),
        ]
        monkeypatch.setattr("gptme.cli.doctor.get_installed_extras", lambda: extras)
        results = _check_python_deps()
        assert [r.message for r in results] == [
            "Missing dspy - DSPy",
            "Not installed - Terminal UI",
            f"Missing x (not for Python {platform.python_version()}) - Old",
        ]
        # Installing the last one again would change nothing.
        assert [bool(r.fix_hint) for r in results] == [True, True, False]

    def test_pyproject_fallback_used_when_metadata_empty(self, tmp_path):
        """Test that pyproject.toml is read when Provides-Extra is absent.

        Poetry / uv editable installs often omit Provides-Extra from the
        package metadata.  The fallback must parse pyproject.toml instead
        so that gptme-doctor can show optional deps in dev environments.
        """
        import json

        from gptme.info import _parse_extras_from_metadata

        pyproject = tmp_path / "pyproject.toml"
        pyproject.write_text(
            "[tool.poetry.extras]\n"
            'browser = ["playwright"]\n'
            "computer = []\n"
            'dspy = ["dspy"]\n'
        )
        direct_url = tmp_path / "direct_url.json"
        direct_url.write_text(
            json.dumps({"url": f"file://{tmp_path}", "dir_info": {"editable": True}})
        )

        import gptme.info as _info

        old_cache = _info._EXTRAS_CACHE
        try:
            _info._EXTRAS_CACHE = None  # clear cache so fresh parse runs

            def _fake_dist(name):
                class FakeMeta:
                    def get_all(self, key):
                        return [] if key == "Provides-Extra" else None

                class FakeDist:
                    metadata = FakeMeta()
                    requires = []

                    def read_text(self, fname):
                        if fname == "direct_url.json":
                            return direct_url.read_text()
                        return None

                return FakeDist()

            import importlib.metadata as _imeta

            with patch.object(_imeta, "distribution", side_effect=_fake_dist):
                result = _parse_extras_from_metadata()

            names = [e.name for e in result]
            assert "browser" in names
            assert "computer" in names
            assert "dspy" in names
        finally:
            _info._EXTRAS_CACHE = old_cache

    def test_pyproject_fallback_normalizes_pep621_requirements(self, tmp_path):
        """PEP 621 optional-dependencies should map to importable package names."""
        from gptme.info import _parse_extras_from_pyproject

        pyproject = tmp_path / "pyproject.toml"
        pyproject.write_text(
            "[project]\n"
            "[project.optional-dependencies]\n"
            'browser = ["playwright>=1.40"]\n'
            'telemetry = ["opentelemetry-api>=1.20", "opentelemetry-sdk"]\n'
            'server = ["flask[async]>=3.0"]\n'
        )

        result = _parse_extras_from_pyproject(pyproject)
        extras = {extra.name: extra.packages for extra in result}

        assert extras["browser"] == ["playwright"]
        assert extras["telemetry"] == ["opentelemetry-api", "opentelemetry-sdk"]
        assert extras["server"] == ["flask"]

    def test_pyproject_fallback_accepts_tomlkit_mapping(self, tmp_path):
        """tomlkit returns a mapping, not a plain dict."""
        from gptme.info import _parse_extras_from_pyproject

        pyproject = tmp_path / "pyproject.toml"
        pyproject.write_text("")
        tomlkit_like = SimpleNamespace(
            load=lambda _f: UserDict(
                {"tool": {"poetry": {"extras": {"browser": ["playwright"]}}}}
            )
        )

        def fake_import_module(module_name):
            if module_name == "tomlkit":
                return tomlkit_like
            raise ImportError(module_name)

        with patch(
            "gptme.info.importlib.import_module", side_effect=fake_import_module
        ):
            result = _parse_extras_from_pyproject(pyproject)

        assert [(extra.name, extra.packages) for extra in result] == [
            ("browser", ["playwright"])
        ]


class TestCheckConfig:
    """Test _check_config function."""

    def test_returns_results(self):
        """Test that function returns results."""
        results = _check_config()
        assert len(results) > 0

    def test_checks_user_config(self):
        """Test that user config is checked."""
        results = _check_config()
        config_results = [r for r in results if "User" in r.name]
        assert len(config_results) == 1

    @patch("gptme.cli.doctor.get_config_info")
    def test_user_config_message_states_what_was_checked(self, mock_info):
        """The OK row reports file existence, not that the file parses."""
        mock_info.return_value = {
            "config_exists": True,
            "config_path": "/nonexistent/config.toml",
        }
        results = _check_config()
        user_result = [r for r in results if r.name == "Config: User"][0]
        assert user_result.status == CheckStatus.OK
        assert "not parsed" in user_result.message


class TestCheckProxy:
    """Test _check_proxy function."""

    @pytest.fixture(autouse=True)
    def _reachable_by_default(self):
        """Keep the connect probe out of the network for URL-shape tests."""
        with patch("gptme.cli.doctor._probe_proxy_connect", return_value=None) as probe:
            yield probe

    def test_no_proxy_configured(self):
        """When LLM_PROXY_URL is not set, check is skipped."""
        with patch("gptme.cli.doctor.get_config") as mock_cfg:
            mock_cfg.return_value.get_env.return_value = None
            results = _check_proxy()
        assert len(results) == 1
        assert results[0].status == CheckStatus.SKIPPED
        assert "Proxy" in results[0].name

    def test_valid_https_url(self):
        """A well-formed https:// proxy URL passes."""
        with patch("gptme.cli.doctor.get_config") as mock_cfg:
            mock_cfg.return_value.get_env.return_value = "https://proxy.example.com"
            results = _check_proxy()
        assert len(results) == 1
        assert results[0].status == CheckStatus.OK

    def test_valid_http_url_with_port(self):
        """A well-formed http:// URL with port passes."""
        with patch("gptme.cli.doctor.get_config") as mock_cfg:
            mock_cfg.return_value.get_env.return_value = "http://localhost:8080"
            results = _check_proxy()
        assert len(results) == 1
        assert results[0].status == CheckStatus.OK

    def test_credentials_are_redacted(self):
        """Proxy credentials never appear in diagnostic output."""
        with patch("gptme.cli.doctor.get_config") as mock_cfg:
            mock_cfg.return_value.get_env.return_value = (
                "https://user:secret@proxy.example.com:8443"
            )
            results = _check_proxy(verbose=True)

        assert len(results) == 1
        assert results[0].status == CheckStatus.OK
        assert results[0].message == "Configured and reachable (proxy.example.com:8443)"
        assert results[0].details == "Proxy: https://proxy.example.com:8443"
        assert "secret" not in f"{results[0].message} {results[0].details}"

    @pytest.mark.parametrize(
        "proxy_url",
        [
            "secret://user:password@proxy.example.com",
            "https://user:password@",
            "https://user:password@proxy.example.com:not-a-port",
        ],
    )
    def test_credentials_are_redacted_from_errors(self, proxy_url: str):
        """Invalid proxy URLs do not expose credentials in verbose details."""
        with patch("gptme.cli.doctor.get_config") as mock_cfg:
            mock_cfg.return_value.get_env.return_value = proxy_url
            results = _check_proxy(verbose=True)

        output = f"{results[0].message} {results[0].details}"
        assert results[0].status == CheckStatus.ERROR
        assert "password" not in output

    def test_missing_scheme(self):
        """A URL without a scheme (no http/https) is an error — gptme#3526 case."""
        with patch("gptme.cli.doctor.get_config") as mock_cfg:
            mock_cfg.return_value.get_env.return_value = "proxy.example.com"
            results = _check_proxy()
        assert len(results) == 1
        assert results[0].status == CheckStatus.ERROR
        assert results[0].fix_hint is not None

    def test_wrong_scheme(self):
        """A non-http/https scheme is an error."""
        with patch("gptme.cli.doctor.get_config") as mock_cfg:
            mock_cfg.return_value.get_env.return_value = "ftp://proxy.example.com"
            results = _check_proxy()
        assert len(results) == 1
        assert results[0].status == CheckStatus.ERROR

    @pytest.mark.parametrize(
        "proxy_url",
        ["https://", "https://:8080", "https://user@"],
    )
    def test_missing_host(self, proxy_url: str):
        """An authority without a hostname is an error."""
        with patch("gptme.cli.doctor.get_config") as mock_cfg:
            mock_cfg.return_value.get_env.return_value = proxy_url
            results = _check_proxy()
        assert len(results) == 1
        assert results[0].status == CheckStatus.ERROR
        assert results[0].message == "Missing host"

    @pytest.mark.parametrize(
        "proxy_url",
        ["http://[::1", "https://proxy.example.com:not-a-port"],
    )
    def test_malformed_url(self, proxy_url: str):
        """Malformed URLs produce an error instead of aborting diagnostics."""
        with patch("gptme.cli.doctor.get_config") as mock_cfg:
            mock_cfg.return_value.get_env.return_value = proxy_url
            results = _check_proxy()
        assert len(results) == 1
        assert results[0].status == CheckStatus.ERROR
        assert "Malformed URL" in results[0].message

    def test_non_root_path_warns_without_exposing_path(self):
        """A proxy path warns without exposing a potential path credential."""
        with patch("gptme.cli.doctor.get_config") as mock_cfg:
            mock_cfg.return_value.get_env.return_value = (
                "https://proxy.example.com/secret-token"
            )
            results = _check_proxy(verbose=True)

        assert len(results) == 1
        assert results[0].status == CheckStatus.WARNING
        assert results[0].message == (
            "URL has a non-root path — may conflict with SDK routing"
        )
        assert results[0].details == (
            "Proxy: https://proxy.example.com/[path redacted]"
        )
        assert "secret-token" not in f"{results[0].message} {results[0].details}"
        assert results[0].fix_hint is not None

    def test_root_path_ok(self):
        """A URL with a trailing slash (root path) passes."""
        with patch("gptme.cli.doctor.get_config") as mock_cfg:
            mock_cfg.return_value.get_env.return_value = "https://proxy.example.com/"
            results = _check_proxy()
        assert len(results) == 1
        assert results[0].status == CheckStatus.OK

    def test_unreachable_proxy_warns(self):
        """A parseable but dead proxy is WARNING, not 'Configured'."""
        with (
            patch("gptme.cli.doctor.get_config") as mock_cfg,
            patch(
                "gptme.cli.doctor._probe_proxy_connect",
                return_value="[Errno 111] Connection refused",
            ),
        ):
            mock_cfg.return_value.get_env.return_value = "http://127.0.0.1:9"
            results = _check_proxy(verbose=True)

        assert len(results) == 1
        assert results[0].status == CheckStatus.WARNING
        assert "direct connection to proxy failed" in results[0].message.lower()
        assert results[0].details == "[Errno 111] Connection refused"
        assert results[0].fix_hint is not None

    def test_unreachable_proxy_with_path_still_warns(self):
        """A path warning must not hide that the proxy itself is down."""
        with (
            patch("gptme.cli.doctor.get_config") as mock_cfg,
            patch(
                "gptme.cli.doctor._probe_proxy_connect",
                return_value="[Errno 111] Connection refused",
            ) as probe,
        ):
            mock_cfg.return_value.get_env.return_value = "http://127.0.0.1:9/v1"
            results = _check_proxy(verbose=True)

        # The probe target must be the configured host/port, not a default.
        probe.assert_called_once_with("127.0.0.1", 9, "http")
        messages = [r.message for r in results]
        assert "URL has a non-root path — may conflict with SDK routing" in messages
        assert any("direct connection to proxy failed" in m.lower() for m in messages)
        assert all(r.status == CheckStatus.WARNING for r in results)

    def test_probe_connect_success_and_default_port(self):
        """The connect probe reports success as None and derives the port."""
        calls = []

        class _Conn:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        def fake_create_connection(address, timeout):
            calls.append((address, timeout))
            return _Conn()

        with patch(
            "gptme.cli.doctor.socket.create_connection",
            side_effect=fake_create_connection,
        ):
            assert _probe_proxy_connect("proxy.example.com", None, "https") is None
            assert _probe_proxy_connect("proxy.example.com", 8080, "http") is None

        assert calls == [
            (("proxy.example.com", 443), 2.0),
            (("proxy.example.com", 8080), 2.0),
        ]

    @pytest.mark.parametrize("operation", ["getaddrinfo", "create_connection"])
    def test_probe_deadline_includes_dns_and_all_connections(self, operation):
        import threading
        import time

        release = threading.Event()
        finished = threading.Event()

        def stalled_operation(*args, **kwargs):
            try:
                release.wait(0.5)
                raise OSError("stalled network")
            finally:
                finished.set()

        with patch(
            f"gptme.cli.doctor.socket.{operation}",
            side_effect=stalled_operation,
        ):
            try:
                start = time.monotonic()
                reason = _probe_proxy_connect(
                    "proxy.example.com", 80, "http", timeout=0.02
                )
                elapsed = time.monotonic() - start
                assert reason is not None and "timed out" in reason.lower()
                assert elapsed < 0.3
            finally:
                release.set()
                assert finished.wait(1)

    def test_probe_connect_reports_oserror(self):
        """A transport failure is surfaced as the reason string."""
        with patch(
            "gptme.cli.doctor.socket.create_connection",
            side_effect=OSError("boom"),
        ):
            assert _probe_proxy_connect("proxy.example.com", None, "http") == "boom"

    def test_verbose_shows_details(self):
        """Verbose mode includes URL details."""
        with patch("gptme.cli.doctor.get_config") as mock_cfg:
            mock_cfg.return_value.get_env.return_value = "https://proxy.example.com"
            results = _check_proxy(verbose=True)
        assert results[0].details is not None
        assert "proxy.example.com" in results[0].details

    def test_included_in_run_diagnostics(self):
        """_check_proxy results appear in run_diagnostics output."""
        proxy_result = CheckResult(
            name="Proxy: test marker",
            status=CheckStatus.OK,
            message="called",
        )
        with patch(
            "gptme.cli.doctor._check_proxy", return_value=[proxy_result]
        ) as mock_check:
            results, _ = run_diagnostics()

        assert proxy_result in results
        mock_check.assert_called_once_with(False)


class TestCheckPermissions:
    """Test _check_permissions function."""

    def test_returns_results(self):
        """Test that function returns results."""
        results = _check_permissions()
        assert len(results) > 0

    def test_checks_logs_permissions(self):
        """Test that logs permissions are checked."""
        results = _check_permissions()
        logs_results = [r for r in results if "Logs" in r.name]
        assert len(logs_results) == 1


class TestRunDiagnostics:
    """Test run_diagnostics function."""

    def test_returns_results_and_summary(self):
        """Test that function returns results and summary."""
        results, summary = run_diagnostics()

        assert isinstance(results, list)
        assert isinstance(summary, dict)
        assert len(results) > 0

    def test_summary_has_expected_keys(self):
        """Test that summary has all expected keys."""
        _, summary = run_diagnostics()

        assert "total" in summary
        assert "ok" in summary
        assert "warning" in summary
        assert "error" in summary
        assert "skipped" in summary

    def test_summary_counts_match(self):
        """Test that summary counts add up to total."""
        results, summary = run_diagnostics()

        counted_total = (
            summary["ok"] + summary["warning"] + summary["error"] + summary["skipped"]
        )
        assert summary["total"] == counted_total
        assert summary["total"] == len(results)

    def test_plugins_checked_before_provider_diagnostics(self):
        """Plugin providers must be registered before provider checks run."""
        calls: list[str] = []

        def check(name):
            def _check(verbose=False):
                calls.append(name)
                return []

            return _check

        with (
            patch("gptme.cli.doctor._check_plugins", new=check("plugins")),
            patch("gptme.cli.doctor._check_api_keys", new=check("api_keys")),
            patch(
                "gptme.cli.doctor._check_default_model",
                new=check("default_model"),
            ),
        ):
            run_diagnostics()

        assert calls == ["plugins", "api_keys", "default_model"]

    def test_failing_check_does_not_abort_the_report(self):
        """A crashing check becomes an ERROR row; later checks still run.

        gptme/gptme#4813: a config.toml that fails to parse crashed
        _check_proxy -> get_config(), taking down the whole report — including
        the Config row that names the corruption.
        """

        def boom(verbose=False):
            raise ValueError("unparseable config")

        with patch("gptme.cli.doctor._check_proxy", new=boom):
            results, summary = run_diagnostics()

        crashed = [r for r in results if r.name == "Proxy: Check"]
        assert len(crashed) == 1
        assert crashed[0].status == CheckStatus.ERROR
        assert "unparseable config" in crashed[0].message
        assert summary["error"] >= 1
        # Checks after the failing one still ran.
        assert any(r.name.startswith("Permissions:") for r in results)

    @pytest.mark.slow
    def test_every_check_can_fail_independently(self):
        """No single check is load-bearing for producing a report."""
        from gptme.cli import doctor

        names = [
            "_check_python_version",
            "_check_version",
            "_check_config",
            "_check_proxy",
            "_check_plugins",
            "_check_api_keys",
            "_check_default_model",
            "_check_tools",
            "_check_python_deps",
            "_check_computer",
            "_check_browser",
            "_check_mcp",
            "_check_permissions",
        ]

        def boom(verbose=False):
            raise RuntimeError("fixture failure")

        for name in names:
            assert hasattr(doctor, name), name
            with patch(f"gptme.cli.doctor.{name}", new=boom):
                results, summary = run_diagnostics()
            assert summary["total"] == len(results)
            assert any(
                r.status == CheckStatus.ERROR and "fixture failure" in r.message
                for r in results
            ), name


class TestCLI:
    """Test CLI interface."""

    @pytest.fixture
    def quiet_diagnostic_logs(self):
        """Isolate JSON assertions from stdout handlers left by earlier CLI tests.

        Match the plugin JSON test below: these tests invoke doctor directly,
        without a fresh CLI process and its own logging configuration.
        """
        disabled_before = logging.root.manager.disable
        logging.disable(logging.CRITICAL)
        try:
            yield
        finally:
            logging.disable(disabled_before)

    @staticmethod
    def _no_provider_diagnostics():
        results = [
            CheckResult("API Key: openai", CheckStatus.SKIPPED, "Not configured"),
            CheckResult(
                "Model: Default", CheckStatus.ERROR, "No model or provider configured"
            ),
        ]
        summary = {"total": 2, "ok": 0, "warning": 0, "error": 1, "skipped": 1}
        return results, summary

    @staticmethod
    def _healthy_provider_diagnostics():
        results = [
            CheckResult("API Key: openai", CheckStatus.OK, "Configured and valid"),
            CheckResult("Model: Default", CheckStatus.OK, "openai/gpt-5.4"),
        ]
        summary = {"total": 2, "ok": 2, "warning": 0, "error": 0, "skipped": 0}
        return results, summary

    def test_cli_runs(self):
        """Test that CLI runs without error."""
        runner = CliRunner()
        result = runner.invoke(main, [])

        # Should complete (exit code 0 or 1 depending on system state)
        assert result.exit_code in (0, 1)

    def test_cli_verbose(self):
        """Test verbose flag works."""
        runner = CliRunner()
        result = runner.invoke(main, ["--verbose"])

        assert result.exit_code in (0, 1)
        # Verbose should show more details (paths, fix hints)

    def test_cli_json_output(self, quiet_diagnostic_logs):
        """Test JSON output flag works."""
        runner = CliRunner()
        result = runner.invoke(main, ["--json"])

        assert result.exit_code in (0, 1)

        # Output should be valid JSON
        output = json.loads(result.output)
        assert "summary" in output
        assert "results" in output
        assert isinstance(output["results"], list)

    def test_cli_json_structure(self, quiet_diagnostic_logs):
        """Test JSON output has correct structure."""
        runner = CliRunner()
        result = runner.invoke(main, ["--json"])

        output = json.loads(result.output)

        # Check summary structure
        summary = output["summary"]
        assert "total" in summary
        assert "ok" in summary

        # Check results structure
        if output["results"]:
            first_result = output["results"][0]
            assert "name" in first_result
            assert "status" in first_result
            assert "message" in first_result

    @patch("gptme.cli.doctor.run_diagnostics")
    def test_fix_rejected_with_json_before_diagnostics(self, mock_diagnostics):
        result = CliRunner().invoke(main, ["--json", "--fix"])

        assert result.exit_code == 2
        assert "--fix cannot be used with --json" in result.output
        mock_diagnostics.assert_not_called()

    @patch("gptme.config.save_default_model")
    @patch(
        "gptme.llm.models.get_model",
        return_value=SimpleNamespace(model="gpt-5.6-sol"),
    )
    @patch("gptme.cli.setup.ask_for_api_key", return_value=("openai", "test-key"))
    @patch("gptme.cli.doctor._model_override_blocking_repair", return_value=None)
    @patch("gptme.cli.doctor._subscription_default_candidate", return_value=None)
    @patch("gptme.cli.doctor._is_interactive_terminal", return_value=True)
    @patch("gptme.cli.doctor.print_results", side_effect=[1, 0])
    @patch("gptme.cli.doctor.run_diagnostics")
    def test_fix_runs_setup_then_rechecks_once(
        self,
        mock_diagnostics,
        mock_print,
        mock_terminal,
        mock_subscription,
        mock_blocking_override,
        mock_setup,
        mock_get_model,
        mock_save_model,
    ):
        mock_diagnostics.side_effect = [
            self._no_provider_diagnostics(),
            self._healthy_provider_diagnostics(),
        ]

        result = CliRunner().invoke(main, ["--fix"], input="y\n")

        assert result.exit_code == 0
        mock_setup.assert_called_once_with(require_default_model=True)
        mock_save_model.assert_called_once_with("openai/gpt-5.6-sol")
        assert mock_diagnostics.call_count == 2
        assert mock_print.call_count == 2

    @patch("gptme.cli.setup.ask_for_api_key")
    @patch("gptme.cli.doctor._is_interactive_terminal", return_value=False)
    @patch("gptme.cli.doctor.print_results", return_value=1)
    @patch("gptme.cli.doctor.run_diagnostics")
    def test_fix_without_tty_is_read_only(
        self, mock_diagnostics, mock_print, mock_terminal, mock_setup
    ):
        mock_diagnostics.return_value = self._no_provider_diagnostics()

        result = CliRunner().invoke(main, ["--fix"])

        assert result.exit_code == 1
        assert "Interactive repair skipped" in result.output
        mock_setup.assert_not_called()
        mock_diagnostics.assert_called_once_with(False)

    @patch("gptme.cli.setup.ask_for_api_key")
    @patch("gptme.cli.doctor._model_override_blocking_repair", return_value=None)
    @patch("gptme.cli.doctor._subscription_default_candidate", return_value=None)
    @patch("gptme.cli.doctor._is_interactive_terminal", return_value=True)
    @patch("gptme.cli.doctor.print_results", return_value=1)
    @patch("gptme.cli.doctor.run_diagnostics")
    def test_fix_cancellation_preserves_diagnostic_exit(
        self,
        mock_diagnostics,
        mock_print,
        mock_terminal,
        mock_subscription,
        mock_blocking_override,
        mock_setup,
    ):
        mock_diagnostics.return_value = self._no_provider_diagnostics()

        result = CliRunner().invoke(main, ["--fix"], input="n\n")

        assert result.exit_code == 1
        mock_setup.assert_not_called()
        mock_diagnostics.assert_called_once_with(False)

    @patch("gptme.cli.setup.ask_for_api_key")
    @patch("gptme.cli.doctor._model_override_blocking_repair", return_value="MODEL")
    @patch("gptme.cli.doctor._is_interactive_terminal", return_value=True)
    @patch("gptme.cli.doctor.print_results", return_value=1)
    @patch("gptme.cli.doctor.run_diagnostics")
    def test_fix_refuses_higher_precedence_model_override(
        self,
        mock_diagnostics,
        mock_print,
        mock_terminal,
        mock_blocking_override,
        mock_setup,
    ):
        mock_diagnostics.return_value = self._no_provider_diagnostics()

        result = CliRunner().invoke(main, ["--fix"])

        assert result.exit_code == 1
        assert "cannot replace the active MODEL model override" in result.output
        mock_setup.assert_not_called()
        mock_diagnostics.assert_called_once_with(False)

    @patch("gptme.config.save_default_model")
    @patch("gptme.llm.models.get_recommended_model", return_value="gpt-6-astra")
    @patch("gptme.cli.doctor._validate_oauth_for_repair")
    @patch("gptme.cli.doctor._model_override_blocking_repair", return_value=None)
    @patch(
        "gptme.cli.doctor._subscription_default_candidate",
        return_value="openai-subscription",
    )
    @patch("gptme.cli.doctor._is_interactive_terminal", return_value=True)
    @patch("gptme.cli.doctor.print_results", side_effect=[1, 0])
    @patch("gptme.cli.doctor.run_diagnostics")
    def test_fix_switches_broken_default_to_existing_subscription(
        self,
        mock_diagnostics,
        mock_print,
        mock_terminal,
        mock_subscription,
        mock_blocking_override,
        mock_oauth_validation,
        mock_recommended,
        mock_save_model,
    ):
        broken = (
            [
                CheckResult(
                    "Auth: openai-subscription", CheckStatus.OK, "Authenticated"
                ),
                CheckResult(
                    "Model: Default",
                    CheckStatus.ERROR,
                    "Provider 'anthropic' is not configured",
                ),
            ],
            {"total": 2, "ok": 1, "warning": 0, "error": 1, "skipped": 0},
        )
        mock_diagnostics.side_effect = [broken, self._healthy_provider_diagnostics()]

        result = CliRunner().invoke(main, ["--fix"], input="y\n")

        assert result.exit_code == 0
        mock_save_model.assert_called_once_with("openai-subscription/gpt-6-astra")
        assert mock_diagnostics.call_count == 2

    @patch("gptme.cli.setup.ask_for_api_key", side_effect=RuntimeError("login failed"))
    @patch("gptme.cli.doctor._model_override_blocking_repair", return_value=None)
    @patch("gptme.cli.doctor._subscription_default_candidate", return_value=None)
    @patch("gptme.cli.doctor._is_interactive_terminal", return_value=True)
    @patch("gptme.cli.doctor.print_results", return_value=1)
    @patch("gptme.cli.doctor.run_diagnostics")
    def test_fix_setup_failure_has_no_traceback(
        self,
        mock_diagnostics,
        mock_print,
        mock_terminal,
        mock_subscription,
        mock_blocking_override,
        mock_setup,
    ):
        mock_diagnostics.return_value = self._no_provider_diagnostics()

        result = CliRunner().invoke(main, ["--fix"], input="y\n")

        assert result.exit_code == 1
        assert "Provider repair failed: login failed" in result.output
        assert "Traceback" not in result.output


class TestPrintResults:
    """Test print_results fix-hint visibility rules."""

    def _run(self, results, verbose):
        buf = Console(record=True, width=120)
        with patch("gptme.cli.doctor.console", buf):
            summary = {
                "total": len(results),
                "ok": sum(1 for r in results if r.status == CheckStatus.OK),
                "warning": sum(1 for r in results if r.status == CheckStatus.WARNING),
                "error": sum(1 for r in results if r.status == CheckStatus.ERROR),
                "skipped": sum(1 for r in results if r.status == CheckStatus.SKIPPED),
            }
            print_results(results, summary, verbose=verbose)
        return buf.export_text()

    def test_error_hint_always_shown(self):
        """Fix hints for ERROR results must appear regardless of --verbose."""
        results = [
            CheckResult(
                name="Tool: foo",
                status=CheckStatus.ERROR,
                message="missing",
                fix_hint="install foo",
            )
        ]
        assert "install foo" in self._run(results, verbose=False)
        assert "install foo" in self._run(results, verbose=True)

    def test_warning_hint_always_shown(self):
        """Fix hints for WARNING results must appear regardless of --verbose."""
        results = [
            CheckResult(
                name="Tool: bar",
                status=CheckStatus.WARNING,
                message="optional",
                fix_hint="install bar",
            )
        ]
        assert "install bar" in self._run(results, verbose=False)
        assert "install bar" in self._run(results, verbose=True)

    @pytest.mark.parametrize(
        "hint",
        ['pip install "gptme[server]"', "Add [mcp] enabled = true to gptme.toml"],
    )
    def test_brackets_in_hints_are_printed(self, hint):
        """Rich takes [server] for markup and drops it."""
        result = CheckResult(
            name="Python: x", status=CheckStatus.ERROR, message="", fix_hint=hint
        )
        assert hint in self._run([result], verbose=False)

    def test_skipped_hint_only_in_verbose(self):
        """Fix hints for SKIPPED results appear only with --verbose."""
        results = [
            CheckResult(
                name="API Key: openai",
                status=CheckStatus.SKIPPED,
                message="Not configured",
                fix_hint="Get a key at: https://platform.openai.com",
            )
        ]
        assert "platform.openai.com" not in self._run(results, verbose=False)
        assert "platform.openai.com" in self._run(results, verbose=True)

    def test_ok_hint_not_shown(self):
        """Fix hints are never shown for OK results."""
        results = [
            CheckResult(
                name="Tool: ok-tool",
                status=CheckStatus.OK,
                message="works",
                fix_hint="should-not-appear",
            )
        ]
        assert "should-not-appear" not in self._run(results, verbose=False)
        assert "should-not-appear" not in self._run(results, verbose=True)


class TestOAuthTokenExpiry:
    """Test the cheap (no-network) OAuth expiry read."""

    def test_reads_unix_expiry_from_gptme_store(self, tmp_path, monkeypatch):
        oauth_dir = tmp_path / "gptme" / "oauth"
        oauth_dir.mkdir(parents=True)
        (oauth_dir / "openai_subscription.json").write_text(
            json.dumps(
                {"access_token": "tok", "refresh_token": None, "expires_at": 1000.0}
            )
        )
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))

        assert _oauth_token_expiry("openai-subscription") == (1000.0, False)

    def test_reads_grok_cli_iso_expiry(self, tmp_path, monkeypatch):
        grok_dir = tmp_path / ".grok"
        grok_dir.mkdir()
        (grok_dir / "auth.json").write_text(
            json.dumps(
                {
                    "https://auth.x.ai::b1a00492-073a-47ea-816f-4c329264a828": {
                        "key": "tok",
                        "refresh_token": "refresh",
                        "expires_at": "2026-11-09T12:00:00.000000Z",
                    }
                }
            )
        )
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "missing"))
        monkeypatch.setenv("HOME", str(tmp_path))

        expiry, refreshable = _oauth_token_expiry("grok-subscription")
        assert refreshable is True
        assert expiry == pytest.approx(1794225600.0)
        assert not (tmp_path / "missing").exists()

    @pytest.mark.parametrize(
        ("cli_expiry", "cli_refresh", "stored_expiry", "expected_expiry"),
        [
            (4000.0, None, 500.0, 4000.0),
            (500.0, None, 4000.0, 4000.0),
            (500.0, "refresh", 4000.0, 500.0),
        ],
    )
    def test_grok_uses_runtime_source_priority(
        self,
        tmp_path,
        monkeypatch,
        cli_expiry,
        cli_refresh,
        stored_expiry,
        expected_expiry,
    ):
        from datetime import datetime, timezone

        from gptme.llm.llm_grok_subscription import GROK_AUTH_KEY

        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
        monkeypatch.setattr("time.time", lambda: 1000.0)
        grok_dir = tmp_path / ".grok"
        grok_dir.mkdir()
        (grok_dir / "auth.json").write_text(
            json.dumps(
                {
                    "https://auth.x.ai::unrelated-client": {
                        "key": "unrelated",
                        "expires_at": "2099-01-01T00:00:00Z",
                    },
                    GROK_AUTH_KEY: {
                        "key": "cli",
                        "refresh_token": cli_refresh,
                        "expires_at": datetime.fromtimestamp(
                            cli_expiry,
                            tz=timezone.utc,
                        ).isoformat(),
                    },
                }
            )
        )
        oauth_dir = tmp_path / "gptme" / "oauth"
        oauth_dir.mkdir(parents=True)
        (oauth_dir / "grok_subscription.json").write_text(
            json.dumps(
                {
                    "access_token": "stored",
                    "expires_at": stored_expiry,
                }
            )
        )

        assert _oauth_token_expiry("grok-subscription") == (
            expected_expiry,
            bool(cli_refresh) if expected_expiry == cli_expiry else False,
        )

    def test_grok_ignores_unrelated_cli_client(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
        grok_dir = tmp_path / ".grok"
        grok_dir.mkdir()
        (grok_dir / "auth.json").write_text(
            json.dumps(
                {
                    "https://auth.x.ai::unrelated": {
                        "key": "tok",
                        "expires_at": "2099-01-01T00:00:00Z",
                    },
                }
            )
        )
        assert _oauth_token_expiry("grok-subscription") == (None, False)

    def test_unknown_provider_has_no_expiry(self):
        assert _oauth_token_expiry("anthropic") == (None, False)

    @patch("gptme.llm.list_available_providers")
    @patch("gptme.cli.doctor.get_config")
    @patch("gptme.cli.doctor._oauth_token_expiry")
    @patch.dict("os.environ", {}, clear=True)
    def test_expired_unrefreshable_token_degrades_to_warning(
        self, mock_expiry, mock_config, mock_providers
    ):
        """Expired with no refresh token means the 'Authenticated' claim is wrong."""
        mock_providers.return_value = [("openai-subscription", "oauth")]
        mock_config.return_value.get_env.return_value = None
        mock_expiry.return_value = (time.time() - 3600, False)

        results = _check_api_keys()

        result = next(r for r in results if r.name == "Auth: openai-subscription")
        assert result.status == CheckStatus.WARNING
        assert "cannot be refreshed" in result.message
        assert result.fix_hint == "Run: gptme auth openai-subscription"

    @pytest.mark.parametrize("refreshable", [False, True])
    @patch("gptme.llm.list_available_providers")
    @patch("gptme.cli.doctor.get_config")
    @patch("gptme.cli.doctor._oauth_token_expiry")
    def test_grok_respects_runtime_refresh_margin(
        self,
        mock_expiry,
        mock_config,
        mock_providers,
        refreshable,
    ):
        mock_providers.return_value = [("grok-subscription", "oauth")]
        mock_config.return_value.get_env.return_value = None
        mock_expiry.return_value = (time.time() + 100, refreshable)

        result = next(
            r for r in _check_api_keys() if r.name == "Auth: grok-subscription"
        )
        assert result.status == (CheckStatus.OK if refreshable else CheckStatus.WARNING)
        assert "refresh" in result.message

    @patch("gptme.llm.list_available_providers")
    @patch("gptme.cli.doctor.get_config")
    @patch("gptme.cli.doctor._oauth_token_expiry")
    @patch.dict("os.environ", {}, clear=True)
    def test_expired_refreshable_token_stays_ok(
        self, mock_expiry, mock_config, mock_providers
    ):
        """A short-lived access token is self-healing; warning would be noise."""
        mock_providers.return_value = [("openai-subscription", "oauth")]
        mock_config.return_value.get_env.return_value = None
        mock_expiry.return_value = (time.time() - 60, True)

        results = _check_api_keys()

        result = next(r for r in results if r.name == "Auth: openai-subscription")
        assert result.status == CheckStatus.OK
        assert "refreshable" in result.message


class TestCheckApiKeys:
    """Test _check_api_keys function."""

    @patch("gptme.llm.list_available_providers")
    @patch("gptme.cli.doctor.get_config")
    @patch("gptme.llm.validate.validate_api_key")
    @patch.dict("os.environ", {}, clear=True)
    def test_valid_api_key(self, mock_validate, mock_config, mock_providers):
        """Test that valid API keys are reported as OK."""

        # Setup mocks
        mock_providers.return_value = [("openai", None)]
        mock_config_obj = mock_config.return_value
        mock_config_obj.get_env.return_value = "sk-test1234567890"
        mock_validate.return_value = (True, None)

        results = _check_api_keys()

        # Find openai result
        openai_results = [r for r in results if "openai" in r.name.lower()]
        assert len(openai_results) >= 1
        openai_result = openai_results[0]
        assert openai_result.status == CheckStatus.OK
        assert "valid" in openai_result.message.lower()

    @patch("gptme.llm.list_available_providers")
    @patch("gptme.cli.doctor.get_stored_api_key")
    @patch("gptme.cli.doctor.get_config")
    @patch("gptme.llm.validate.validate_api_key")
    @patch.dict("os.environ", {}, clear=True)
    def test_stored_quota_blocked_api_key_is_warning(
        self, mock_validate, mock_config, mock_stored_key, mock_providers
    ):
        """Stored authenticated-but-quota-blocked keys should remain configured."""
        mock_providers.return_value = [("openrouter", "credentials.toml")]
        mock_config.return_value.get_env.return_value = None
        mock_stored_key.return_value = "sk-or-quota-blocked"
        mock_validate.return_value = (
            True,
            "OpenRouter API key is authenticated, but its credit limit is exhausted.",
        )

        results = _check_api_keys()

        openrouter_result = next(
            result for result in results if result.name == "API Key: openrouter"
        )
        assert openrouter_result.status == CheckStatus.WARNING
        assert "credit limit is exhausted" in openrouter_result.message
        mock_stored_key.assert_called_once_with("openrouter")
        mock_validate.assert_called_once_with("sk-or-quota-blocked", "openrouter")

    @patch("gptme.llm.list_available_providers")
    @patch("gptme.cli.doctor.get_config")
    @patch("gptme.llm.validate.validate_api_key")
    @patch.dict("os.environ", {}, clear=True)
    def test_invalid_api_key(self, mock_validate, mock_config, mock_providers):
        """Test that invalid API keys are reported as ERROR."""

        # Setup mocks
        mock_providers.return_value = [("openai", None)]
        mock_config_obj = mock_config.return_value
        mock_config_obj.get_env.return_value = "sk-invalid"
        mock_validate.return_value = (False, "Invalid key format")

        results = _check_api_keys()

        # Find openai result
        openai_results = [r for r in results if "openai" in r.name.lower()]
        assert len(openai_results) >= 1
        openai_result = openai_results[0]
        assert openai_result.status == CheckStatus.ERROR
        assert "invalid" in openai_result.message.lower()
        assert openai_result.fix_hint is not None

    @patch("gptme.llm.list_available_providers")
    @patch("gptme.cli.doctor.get_config")
    @patch("gptme.llm.validate.validate_api_key")
    @patch.dict("os.environ", {}, clear=True)
    def test_placeholder_api_key_is_skipped(
        self, mock_validate, mock_config, mock_providers
    ):
        """Placeholder keys (e.g. "test", "dummy-key") are not-configured, not ERROR.

        A provider is marked "available" whenever its key env var is set, so a
        placeholder left in config would otherwise be validated against the live
        API and fire a critical ERROR. It must be reported as SKIPPED instead.
        """
        mock_providers.return_value = [("anthropic", None)]
        mock_config_obj = mock_config.return_value
        mock_config_obj.get_env.return_value = "dummy-key"

        results = _check_api_keys()

        anthropic_results = [r for r in results if "anthropic" in r.name.lower()]
        assert len(anthropic_results) >= 1
        result = anthropic_results[0]
        assert result.status == CheckStatus.SKIPPED
        assert "placeholder" in result.message.lower()
        # The placeholder must not be validated against the live API.
        mock_validate.assert_not_called()

    @patch("gptme.llm.list_available_providers")
    @patch("gptme.llm.validate.validate_api_key", return_value=(True, None))
    def test_prefixed_real_key_is_not_skipped_as_placeholder(
        self, mock_validate, mock_providers, monkeypatch
    ):
        """A GPTME_ prefixed real key is the runtime credential, not the bare placeholder."""
        monkeypatch.setenv("OPENAI_API_KEY", "test")
        monkeypatch.setenv("GPTME_OPENAI_API_KEY", "sk-real-key-123")
        mock_providers.return_value = [("openai", "OPENAI_API_KEY")]
        with patch(
            "gptme.cli.doctor.get_config", return_value=Config(user=UserConfig())
        ):
            results = _check_api_keys()

        openai_result = next(r for r in results if r.name == "API Key: openai")
        assert openai_result.status == CheckStatus.OK
        mock_validate.assert_called_once_with("sk-real-key-123", "openai")

    @patch("gptme.llm.list_available_providers")
    @patch("gptme.cli.doctor.get_config")
    @patch("gptme.llm.validate.validate_api_key")
    @patch.dict("os.environ", {}, clear=True)
    def test_quota_exhausted_api_key(self, mock_validate, mock_config, mock_providers):
        """Test that quota-exhausted API keys are reported as WARNING, not OK."""

        mock_providers.return_value = [("anthropic", None)]
        mock_config_obj = mock_config.return_value
        mock_config_obj.get_env.return_value = "sk-ant-test1234567890"
        quota_warning = (
            "API quota exhausted — You have reached your specified API usage limits."
        )
        mock_validate.return_value = (True, quota_warning)

        results = _check_api_keys()

        anthropic_results = [r for r in results if "anthropic" in r.name.lower()]
        assert len(anthropic_results) >= 1
        result = anthropic_results[0]
        assert result.status == CheckStatus.WARNING
        assert (
            "quota" in result.message.lower()
            or "usage limits" in result.message.lower()
        )

    @patch("gptme.llm.list_available_providers")
    @patch("gptme.cli.doctor.get_config")
    @patch.dict("os.environ", {}, clear=True)
    def test_provider_available_but_key_not_retrievable(
        self, mock_config, mock_providers
    ):
        """Test that providers available but with non-retrievable keys show WARNING."""

        # Setup: provider is available but we can't get the key via env or config
        mock_providers.return_value = [("openai", None)]
        mock_config_obj = mock_config.return_value
        mock_config_obj.get_env.return_value = None

        results = _check_api_keys()

        # Find openai result
        openai_results = [r for r in results if "openai" in r.name.lower()]
        assert len(openai_results) >= 1
        openai_result = openai_results[0]
        assert openai_result.status == CheckStatus.WARNING
        assert "not retrievable" in openai_result.message.lower()

    @patch("gptme.llm.list_available_providers")
    @patch("gptme.cli.doctor.get_config")
    @patch.dict("os.environ", {}, clear=True)
    def test_unconfigured_provider_skipped(self, mock_config, mock_providers):
        """Test that unconfigured providers are reported as SKIPPED."""

        # Setup: no providers available
        mock_providers.return_value = []
        mock_config_obj = mock_config.return_value
        mock_config_obj.get_env.return_value = None

        results = _check_api_keys()

        # All provider results should be SKIPPED
        for result in results:
            if "API Key:" in result.name:
                assert result.status == CheckStatus.SKIPPED
                assert "not configured" in result.message.lower()

    @patch("gptme.llm.list_available_providers")
    @patch("gptme.cli.doctor.get_config")
    @patch.dict("os.environ", {}, clear=True)
    def test_azure_uses_special_env_var(self, mock_config, mock_providers):
        """Test that Azure uses AZURE_OPENAI_API_KEY (special case)."""

        # Setup: azure provider available
        mock_providers.return_value = [("azure", None)]
        mock_config_obj = mock_config.return_value

        def get_env(key, default=None):
            return "test-key" if key == "AZURE_OPENAI_API_KEY" else default

        mock_config_obj.get_env.side_effect = get_env

        with patch("gptme.llm.validate.validate_api_key") as mock_validate:
            mock_validate.return_value = (True, None)
            results = _check_api_keys()

            # Find azure result
            azure_results = [r for r in results if "azure" in r.name.lower()]
            assert len(azure_results) >= 1
            azure_result = azure_results[0]
            # Should find the key and mark as OK
            assert azure_result.status == CheckStatus.OK

    @patch("gptme.llm.list_available_providers")
    @patch("gptme.cli.doctor.get_config")
    @patch.dict("os.environ", {}, clear=True)
    def test_oauth_provider_authenticated(self, mock_config, mock_providers):
        """OAuth providers should show as authenticated when token exists."""
        mock_providers.return_value = [("openai-subscription", "oauth")]
        mock_config.return_value.get_env.return_value = None

        results = _check_api_keys()

        # Find the openai-subscription result
        oauth_results = [r for r in results if "openai-subscription" in r.name]
        assert len(oauth_results) == 1
        assert oauth_results[0].status == CheckStatus.OK
        assert "Auth:" in oauth_results[0].name
        assert "OAuth" in oauth_results[0].message

    @patch("gptme.llm.list_available_providers")
    @patch("gptme.cli.doctor.get_config")
    @patch.dict("os.environ", {}, clear=True)
    def test_oauth_provider_not_authenticated(self, mock_config, mock_providers):
        """OAuth providers should show setup hint when not authenticated."""
        mock_providers.return_value = []
        mock_config.return_value.get_env.return_value = None

        results = _check_api_keys()

        # Find the openai-subscription result
        oauth_results = [r for r in results if "openai-subscription" in r.name]
        assert len(oauth_results) == 1
        assert oauth_results[0].status == CheckStatus.SKIPPED
        assert oauth_results[0].fix_hint is not None
        assert "gptme auth" in oauth_results[0].fix_hint

    @patch("gptme.llm.list_available_providers")
    @patch("gptme.cli.doctor.get_config")
    @patch("gptme.llm.validate.validate_api_key")
    @patch.dict("os.environ", {}, clear=True)
    def test_mixed_api_and_oauth_providers(
        self, mock_validate, mock_config, mock_providers
    ):
        """Both API key and OAuth providers should be checked correctly."""
        mock_providers.return_value = [
            ("openai", "OPENAI_API_KEY"),
            ("openai-subscription", "oauth"),
        ]
        mock_config.return_value.get_env.return_value = "sk-test123"
        mock_validate.return_value = (True, "")

        results = _check_api_keys()

        # API key provider should use "API Key:" prefix
        api_results = [r for r in results if r.name.startswith("API Key:")]
        openai_api = [r for r in api_results if "openai" in r.name]
        assert any(r.status == CheckStatus.OK for r in openai_api)

        # OAuth provider should use "Auth:" prefix
        auth_results = [r for r in results if r.name.startswith("Auth:")]
        openai_sub = [r for r in auth_results if "openai-subscription" in r.name]
        assert len(openai_sub) == 1
        assert openai_sub[0].status == CheckStatus.OK


class TestCheckDefaultModel:
    """Test default-model/provider consistency checks."""

    @patch("gptme.cli.doctor.get_config")
    def test_uses_current_working_directory_project_config(
        self, mock_config, tmp_path, monkeypatch
    ):
        # Exercise standalone doctor, not a project left active by another test.
        mock_config.return_value = Config(user=UserConfig())
        (tmp_path / "gptme.toml").write_text(
            '[env]\nMODEL = "anthropic/claude-sonnet-4-6"\n'
        )
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("GPTME_MODEL", raising=False)
        monkeypatch.delenv("MODEL", raising=False)

        with patch("gptme.llm.list_available_providers", return_value=[]):
            result = _check_default_model(verbose=True)[0]

        assert result.status == CheckStatus.ERROR
        assert "anthropic" in result.message
        assert (
            result.details
            == "Configured via project gptme.toml: anthropic/claude-sonnet-4-6"
        )

    @patch("gptme.cli.doctor.resolve_model_source", return_value=None)
    @patch("gptme.llm.list_available_providers", return_value=[])
    @patch("gptme.cli.doctor.get_config")
    def test_no_model_or_provider_is_error(
        self, mock_config, mock_providers, mock_resolve
    ):
        result = _check_default_model()[0]

        assert result.status == CheckStatus.ERROR
        assert "No model or provider" in result.message

    @patch("gptme.cli.doctor.resolve_model_source", return_value=None)
    @patch(
        "gptme.llm.list_available_providers",
        return_value=[("openai-subscription", "oauth")],
    )
    @patch("gptme.cli.doctor.get_config")
    def test_available_provider_can_be_auto_detected(
        self, mock_config, mock_providers, mock_resolve
    ):
        result = _check_default_model(verbose=True)[0]

        assert result.status == CheckStatus.OK
        assert "openai-subscription" in result.message
        assert result.details == "No explicit default model configured"

    @patch(
        "gptme.cli.doctor.resolve_model_source",
        return_value=("anthropic/claude-sonnet-4-6", "models.default"),
    )
    @patch(
        "gptme.llm.list_available_providers",
        return_value=[("openai-subscription", "oauth")],
    )
    @patch("gptme.cli.doctor.get_config")
    def test_default_using_unavailable_provider_is_error(
        self, mock_config, mock_providers, mock_resolve
    ):
        result = _check_default_model()[0]

        assert result.status == CheckStatus.ERROR
        assert "anthropic" in result.message

    @patch("gptme.llm.list_available_providers", return_value=[])
    @patch("gptme.cli.doctor.get_config")
    def test_unqualified_model_uses_runtime_provider_resolution(
        self, mock_config, mock_providers, monkeypatch
    ):
        mock_config.return_value = Config(
            user=UserConfig(models=ModelsConfig(default="gpt-4o"))
        )
        monkeypatch.delenv("GPTME_MODEL", raising=False)
        monkeypatch.delenv("MODEL", raising=False)

        result = _check_default_model()[0]

        assert result.status == CheckStatus.ERROR
        assert "Provider 'openai' is not configured" in result.message

    @patch("gptme.llm.list_available_providers", return_value=[])
    @patch("gptme.cli.doctor.get_config")
    def test_provider_alias_uses_runtime_provider_resolution(
        self, mock_config, mock_providers, monkeypatch
    ):
        mock_config.return_value = Config(
            user=UserConfig(models=ModelsConfig(default="gptme.ai/claude-sonnet-4-6"))
        )
        monkeypatch.delenv("GPTME_MODEL", raising=False)
        monkeypatch.delenv("MODEL", raising=False)

        result = _check_default_model()[0]

        assert result.status == CheckStatus.WARNING
        assert "Could not verify provider authentication" in result.message
        assert "Unknown provider" not in result.message

    @patch("gptme.cli.doctor.get_config")
    def test_project_provider_key_uses_effective_doctor_config(
        self, mock_config, tmp_path, monkeypatch
    ):
        mock_config.return_value = Config(user=UserConfig())
        (tmp_path / "gptme.toml").write_text(
            '[env]\nMODEL = "anthropic/claude-sonnet-4-6"\n'
            'ANTHROPIC_API_KEY = "project-key"\n'
        )
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("GPTME_MODEL", raising=False)
        monkeypatch.delenv("MODEL", raising=False)
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

        result = _check_default_model()[0]

        assert result.status == CheckStatus.OK
        assert result.provider == "anthropic"

    @patch(
        "gptme.cli.doctor.resolve_model_source",
        return_value=("local", "models.default"),
    )
    @patch("gptme.llm.list_available_providers", return_value=[])
    @patch("gptme.cli.doctor.get_config")
    def test_bare_provider_without_default_is_diagnostic_error(
        self, mock_config, mock_providers, mock_resolve
    ):
        result = _check_default_model(verbose=True)[0]

        assert result.status == CheckStatus.ERROR
        assert "Invalid configured model 'local'" in result.message
        assert result.fix_hint == "Run: gptme-doctor --fix"

    @patch(
        "gptme.cli.doctor.resolve_model_source",
        return_value=("local/llama3", "models.default"),
    )
    @patch("gptme.llm.list_available_providers", return_value=[])
    @patch("gptme.cli.doctor.get_config")
    def test_local_provider_is_not_reported_as_broken_remote_auth(
        self, mock_config, mock_providers, mock_resolve
    ):
        result = _check_default_model()[0]

        assert result.status == CheckStatus.WARNING
        assert "Could not verify" in result.message

    @patch(
        "gptme.cli.doctor.resolve_model_source",
        return_value=("openaix/model", "models.default"),
    )
    @patch("gptme.llm.list_available_providers", return_value=[])
    @patch("gptme.llm.is_plugin_provider", return_value=False)
    @patch("gptme.llm.models.is_custom_provider", return_value=False)
    @patch("gptme.cli.doctor.get_config")
    def test_unknown_provider_prefix_is_error(
        self,
        mock_config,
        mock_custom_provider,
        mock_plugin_provider,
        mock_providers,
        mock_resolve,
    ):
        result = _check_default_model()[0]

        assert result.status == CheckStatus.ERROR
        assert "Unknown provider 'openaix'" in result.message

    @patch(
        "gptme.cli.doctor.resolve_model_source",
        return_value=("anthropic/claude-sonnet-4-6", "models.default"),
    )
    @patch(
        "gptme.llm.list_available_providers",
        return_value=[("anthropic", "ANTHROPIC_API_KEY")],
    )
    @patch("gptme.cli.doctor.get_config")
    def test_placeholder_only_provider_is_not_usable(
        self, mock_config, mock_providers, mock_resolve, monkeypatch
    ):
        """A provider whose only key is a placeholder must not report the default as OK."""
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        mock_config.return_value.get_env.return_value = "test"

        result = _check_default_model()[0]

        assert result.status == CheckStatus.ERROR
        assert "anthropic" in result.message

    @patch(
        "gptme.cli.doctor.resolve_model_source",
        return_value=("anthropic/claude-sonnet-4-6", "models.default"),
    )
    @patch(
        "gptme.llm.list_available_providers",
        return_value=[("anthropic", "ANTHROPIC_API_KEY")],
    )
    @patch("gptme.cli.doctor.get_config")
    def test_real_key_provider_is_still_usable(
        self, mock_config, mock_providers, mock_resolve, monkeypatch
    ):
        """A non-placeholder key keeps the provider usable (no over-classification)."""
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        mock_config.return_value.get_env.return_value = "sk-ant-real-key-123"

        result = _check_default_model()[0]

        assert result.status == CheckStatus.OK
        assert result.provider == "anthropic"

    @patch(
        "gptme.cli.doctor.resolve_model_source",
        return_value=("openai/gpt-4o", "models.default"),
    )
    @patch(
        "gptme.llm.list_available_providers",
        return_value=[("openai", "OPENAI_API_KEY")],
    )
    def test_prefixed_real_key_wins_over_bare_placeholder(
        self, mock_providers, mock_resolve, monkeypatch
    ):
        """GPTME_OPENAI_API_KEY is the runtime key; a bare placeholder must not hide it."""
        monkeypatch.setenv("OPENAI_API_KEY", "test")
        monkeypatch.setenv("GPTME_OPENAI_API_KEY", "sk-real-key-123")
        config = Config(user=UserConfig())
        with patch("gptme.cli.doctor.get_config", return_value=config):
            result = _check_default_model()[0]

        assert result.status == CheckStatus.OK
        assert result.provider == "openai"

    @patch(
        "gptme.cli.doctor.resolve_model_source",
        return_value=("openai-subscription/gpt-5.4", "models.default"),
    )
    @patch(
        "gptme.llm.list_available_providers",
        return_value=[("openai-subscription", "oauth")],
    )
    def test_oauth_provider_not_filtered_by_placeholder_api_key(
        self, mock_providers, mock_resolve, monkeypatch
    ):
        """OAuth login stays usable even if a derived API-key name holds a placeholder."""
        monkeypatch.setenv("OPENAI-SUBSCRIPTION_API_KEY", "test")
        config = Config(user=UserConfig())
        with patch("gptme.cli.doctor.get_config", return_value=config):
            result = _check_default_model()[0]

        assert result.status == CheckStatus.OK
        assert result.provider == "openai-subscription"


class TestProviderPlaceholderFilter:
    """Unit tests for credential-source-aware placeholder filtering."""

    def test_plugin_source_env_var_is_used_not_derived_name(self, monkeypatch):
        """A plugin's actual key source wins over a placeholder under the derived name."""
        monkeypatch.setenv("ACME_API_KEY", "test")
        monkeypatch.setenv("ACME_CUSTOM_KEY", "sk-real-plugin-key")
        config = Config(user=UserConfig())
        assert not _provider_has_placeholder_key("acme", "ACME_CUSTOM_KEY", config)

    def test_plugin_placeholder_source_is_unusable(self, monkeypatch):
        monkeypatch.delenv("ACME_CUSTOM_KEY", raising=False)
        monkeypatch.delenv("GPTME_ACME_CUSTOM_KEY", raising=False)
        config = Config(user=UserConfig(env={"ACME_CUSTOM_KEY": "dummy-key"}))
        assert _provider_has_placeholder_key("acme", "ACME_CUSTOM_KEY", config)

    def test_oauth_source_is_never_a_placeholder(self, monkeypatch):
        monkeypatch.setenv("OPENAI-SUBSCRIPTION_API_KEY", "test")
        config = Config(user=UserConfig())
        assert not _provider_has_placeholder_key("openai-subscription", "oauth", config)

    @patch(
        "gptme.llm.list_available_providers",
        return_value=[("openai-subscription", "oauth")],
    )
    def test_usable_providers_keeps_oauth_with_stale_placeholder(
        self, mock_providers, monkeypatch
    ):
        monkeypatch.setenv("OPENAI-SUBSCRIPTION_API_KEY", "test")
        config = Config(user=UserConfig())
        assert ("openai-subscription", "oauth") in _usable_providers(config)

    @patch(
        "gptme.llm.get_plugin_api_keys",
        return_value={"acme": "ACME_CUSTOM_KEY"},
    )
    @patch("gptme.cli.doctor.get_stored_api_key", return_value="test")
    def test_stored_placeholder_does_not_hide_plugin_env_key(
        self, mock_stored, mock_plugin_keys, monkeypatch
    ):
        """Discovery may label a plugin as stored; runtime still uses api_key_env."""
        monkeypatch.setenv("ACME_CUSTOM_KEY", "sk-real-plugin-key")
        config = Config(user=UserConfig())
        assert not _provider_has_placeholder_key(
            "acme", STORED_CREDENTIALS_SOURCE, config
        )

    @patch(
        "gptme.llm.list_available_providers",
        return_value=[("acme", STORED_CREDENTIALS_SOURCE)],
    )
    @patch(
        "gptme.llm.get_plugin_api_keys",
        return_value={"acme": "ACME_CUSTOM_KEY"},
    )
    @patch("gptme.cli.doctor.get_stored_api_key", return_value="test")
    def test_usable_providers_keeps_plugin_env_over_stored_placeholder(
        self, mock_stored, mock_plugin_keys, mock_providers, monkeypatch
    ):
        monkeypatch.setenv("ACME_CUSTOM_KEY", "sk-real-plugin-key")
        config = Config(user=UserConfig())
        assert ("acme", STORED_CREDENTIALS_SOURCE) in _usable_providers(config)

    @patch("gptme.llm.get_plugin_api_keys", return_value={})
    @patch("gptme.cli.doctor.get_stored_api_key", return_value="test")
    def test_stored_placeholder_only_is_unusable(
        self, mock_stored, mock_plugin_keys, monkeypatch
    ):
        monkeypatch.delenv("ACME_API_KEY", raising=False)
        monkeypatch.delenv("GPTME_ACME_API_KEY", raising=False)
        config = Config(user=UserConfig())
        assert _provider_has_placeholder_key("acme", STORED_CREDENTIALS_SOURCE, config)


class TestOAuthRepairValidation:
    """Test OAuth health validation used by interactive repair."""

    @patch(
        "gptme.llm.llm_openai_subscription.get_auth",
        side_effect=ValueError("refresh failed"),
    )
    def test_stale_oauth_becomes_repairable_error(self, mock_get_auth):
        results = [
            CheckResult(
                "Auth: openai-subscription", CheckStatus.OK, "Authenticated (OAuth)"
            ),
            CheckResult(
                "Model: Default",
                CheckStatus.OK,
                "openai-subscription/gpt-6-astra (models.default)",
            ),
        ]

        _validate_oauth_for_repair(results)

        assert results[0].status == CheckStatus.ERROR
        assert "refresh failed" in results[0].message
        assert "gptme-auth openai-subscription" in (results[0].fix_hint or "")
        assert _provider_repair_needed(results)
        mock_get_auth.assert_called_once_with(timeout=5)

    @patch(
        "gptme.llm.llm_openai_subscription.get_auth",
        side_effect=ValueError("token expired without refresh token"),
    )
    def test_expired_warning_reaches_repair(self, mock_get_auth):
        results = [
            CheckResult(
                "Auth: openai-subscription",
                CheckStatus.WARNING,
                "Token expired and cannot be refreshed",
            ),
            CheckResult(
                "Model: Default",
                CheckStatus.OK,
                "openai-subscription/gpt-6-astra (models.default)",
            ),
        ]

        _validate_oauth_for_repair(results)

        mock_get_auth.assert_called_once_with(timeout=5)
        assert results[0].status == CheckStatus.ERROR
        assert _provider_repair_needed(results)

    @pytest.mark.parametrize("status", [CheckStatus.OK, CheckStatus.WARNING])
    @patch("gptme.llm.llm_grok_subscription.get_auth")
    def test_valid_oauth_is_confirmed(self, mock_get_auth, status):
        results = [
            CheckResult(
                "Auth: grok-subscription",
                status,
                "Stored OAuth credentials",
                fix_hint="Re-authenticate",
            )
        ]

        _validate_oauth_for_repair(results)

        assert results[0].status == CheckStatus.OK
        assert "token valid" in results[0].message
        assert results[0].fix_hint is None
        mock_get_auth.assert_called_once_with(timeout=5)


class TestModelOverrideRepair:
    """Test higher-precedence model override detection."""

    def test_user_env_model_can_be_replaced_by_main_default(
        self, tmp_path, monkeypatch
    ):
        config_path = tmp_path / "config.toml"
        config_path.write_text('[env]\nMODEL = "openaix/model"\n')
        monkeypatch.setattr("gptme.config.user.config_path", str(config_path))
        monkeypatch.setattr("gptme.cli.doctor.config_path", str(config_path))
        monkeypatch.delenv("GPTME_MODEL", raising=False)
        monkeypatch.delenv("MODEL", raising=False)

        with patch(
            "gptme.cli.doctor.get_config",
            return_value=Config(
                user=UserConfig(
                    env={"MODEL": "openaix/model"},
                )
            ),
        ):
            assert _model_override_blocking_repair() is None

    def test_local_default_can_be_replaced(self, tmp_path, monkeypatch):
        config_path = tmp_path / "config.toml"
        config_path.write_text('[models]\ndefault = "openai/gpt-4o"\n')
        (tmp_path / "config.local.toml").write_text(
            '[models]\ndefault = "anthropic/claude-sonnet-4-6"\n'
        )
        monkeypatch.setattr("gptme.config.user.config_path", str(config_path))
        monkeypatch.setattr("gptme.cli.doctor.config_path", str(config_path))
        monkeypatch.delenv("GPTME_MODEL", raising=False)
        monkeypatch.delenv("MODEL", raising=False)

        with patch(
            "gptme.cli.doctor.get_config",
            return_value=Config(
                user=UserConfig(
                    models=ModelsConfig(default="anthropic/claude-sonnet-4-6")
                )
            ),
        ):
            assert _model_override_blocking_repair() is None

    def test_runtime_default_does_not_block_main_config_repair(
        self, tmp_path, monkeypatch
    ):
        config_path = tmp_path / "config.toml"
        config_path.write_text("")
        (tmp_path / "config.runtime.toml").write_text(
            '[models]\ndefault = "anthropic/claude-sonnet-4-6"\n'
        )
        monkeypatch.setattr("gptme.config.user.config_path", str(config_path))
        monkeypatch.setattr("gptme.cli.doctor.config_path", str(config_path))
        monkeypatch.delenv("GPTME_MODEL", raising=False)
        monkeypatch.delenv("MODEL", raising=False)

        with patch(
            "gptme.cli.doctor.get_config",
            return_value=Config(
                user=UserConfig(
                    models=ModelsConfig(default="anthropic/claude-sonnet-4-6")
                )
            ),
        ):
            assert _model_override_blocking_repair() is None


class TestProviderRepairNeeded:
    """Test provider-repair dispatch conditions."""

    def test_rejected_key_needs_repair(self):
        results = [
            CheckResult("API Key: openai", CheckStatus.ERROR, "Invalid key"),
            CheckResult("Model: Default", CheckStatus.OK, "openai/gpt-5.4"),
        ]
        assert _provider_repair_needed(results)

    def test_placeholder_only_default_needs_repair(self):
        """A placeholder key must leave repair offered, not just the API-key check skipped."""
        results = [
            CheckResult(
                "API Key: anthropic",
                CheckStatus.SKIPPED,
                "Not configured (placeholder key)",
            ),
            CheckResult(
                "Model: Default",
                CheckStatus.ERROR,
                "Provider 'anthropic' is not configured",
                provider="anthropic",
            ),
        ]
        assert _provider_repair_needed(results)

    def test_rejected_unused_key_does_not_override_working_provider(self):
        results = [
            CheckResult("API Key: openai", CheckStatus.ERROR, "Invalid key"),
            CheckResult("API Key: anthropic", CheckStatus.OK, "Configured and valid"),
            CheckResult(
                "Model: Default", CheckStatus.OK, "anthropic/claude-sonnet-4-6"
            ),
        ]
        assert not _provider_repair_needed(results)

    def test_rejected_auto_detected_provider_needs_repair(self):
        results = [
            CheckResult("API Key: openai", CheckStatus.ERROR, "Invalid key"),
            CheckResult(
                "Model: Default", CheckStatus.OK, "Auto-detected provider: openai"
            ),
        ]
        assert _provider_repair_needed(results)

    def test_rejected_unqualified_model_provider_needs_repair(self):
        results = [
            CheckResult("API Key: openai", CheckStatus.ERROR, "Invalid key"),
            CheckResult(
                "Model: Default",
                CheckStatus.OK,
                "gpt-4o (config.toml)",
                provider="openai",
            ),
        ]
        assert _provider_repair_needed(results)

    def test_transient_validation_warning_does_not_force_repair(self):
        results = [
            CheckResult("API Key: openai", CheckStatus.WARNING, "Timed out"),
            CheckResult("Model: Default", CheckStatus.OK, "openai/gpt-5.4"),
        ]
        assert not _provider_repair_needed(results)

    def test_unverifiable_local_model_does_not_force_remote_setup(self):
        results = [
            CheckResult(
                "Model: Default",
                CheckStatus.WARNING,
                "Could not verify provider authentication for: local/llama3",
            )
        ]
        assert not _provider_repair_needed(results)

    @patch(
        "gptme.llm.list_available_providers",
        return_value=[("openai-subscription", "oauth")],
    )
    def test_broken_default_selects_existing_subscription(self, mock_providers):
        results = [
            CheckResult(
                "Model: Default",
                CheckStatus.ERROR,
                "Provider 'anthropic' is not configured",
            )
        ]
        assert _subscription_default_candidate(results) == "openai-subscription"


class TestCheckMCP:
    """Test _check_mcp function."""

    @patch("gptme.cli.doctor.get_config")
    def test_mcp_disabled(self, mock_config):
        """Test that disabled MCP is reported as SKIPPED."""
        mock_config.return_value.mcp = MCPConfig(enabled=False)

        results = _check_mcp()
        assert len(results) == 1
        assert results[0].status == CheckStatus.SKIPPED
        assert "not enabled" in results[0].message.lower()

    @patch("gptme.cli.doctor.get_config")
    def test_mcp_enabled_no_servers(self, mock_config):
        """Test MCP enabled but no servers configured."""
        mock_config.return_value.mcp = MCPConfig(enabled=True, servers=[])

        results = _check_mcp()
        assert len(results) == 1
        assert results[0].status == CheckStatus.OK
        assert "0 server(s)" in results[0].message

    @patch("gptme.cli.doctor.get_config")
    def test_mcp_disabled_server(self, mock_config):
        """Test that disabled servers are reported as SKIPPED."""
        server = MCPServerConfig(name="test-server", enabled=False, command="echo")
        mock_config.return_value.mcp = MCPConfig(enabled=True, servers=[server])

        results = _check_mcp()
        assert len(results) == 2  # status + server
        server_result = results[1]
        assert server_result.status == CheckStatus.SKIPPED
        assert "Disabled" in server_result.message

    @patch("shutil.which", return_value="/usr/bin/npx")
    @patch("gptme.cli.doctor.get_config")
    def test_mcp_stdio_server_found(self, mock_config, mock_which):
        """Test that stdio server with available command is OK."""
        server = MCPServerConfig(
            name="test-mcp", command="npx", args=["-y", "some-mcp-server@1.2.3"]
        )
        mock_config.return_value.mcp = MCPConfig(enabled=True, servers=[server])

        results = _check_mcp()
        server_result = [r for r in results if "test-mcp" in r.name][0]
        assert server_result.status == CheckStatus.OK
        assert "'npx' found" in server_result.message
        # The row proves the launcher binary exists, not that the server starts.
        assert "server not started" in server_result.message

    @patch("shutil.which", return_value=None)
    @patch("gptme.cli.doctor.get_config")
    def test_mcp_stdio_server_not_found(self, mock_config, mock_which):
        """Test that stdio server with missing command is ERROR."""
        server = MCPServerConfig(name="test-mcp", command="nonexistent-binary")
        mock_config.return_value.mcp = MCPConfig(enabled=True, servers=[server])

        results = _check_mcp()
        server_result = [r for r in results if "test-mcp" in r.name][0]
        assert server_result.status == CheckStatus.ERROR
        assert "not found" in server_result.message
        assert server_result.fix_hint is not None

    @patch("gptme.cli.doctor.get_config")
    def test_mcp_stdio_server_no_command(self, mock_config):
        """Test that stdio server with no command is ERROR."""
        server = MCPServerConfig(name="test-mcp", command="")
        mock_config.return_value.mcp = MCPConfig(enabled=True, servers=[server])

        results = _check_mcp()
        server_result = [r for r in results if "test-mcp" in r.name][0]
        assert server_result.status == CheckStatus.ERROR
        assert "No command" in server_result.message

    @patch("urllib.request.urlopen")
    @patch("gptme.cli.doctor.get_config")
    def test_mcp_http_server_reachable(self, mock_config, mock_urlopen):
        """Test that reachable HTTP server is OK."""
        server = MCPServerConfig(name="remote-mcp", url="http://localhost:8080/mcp")
        mock_config.return_value.mcp = MCPConfig(enabled=True, servers=[server])

        # Mock successful HTTP response
        mock_urlopen.return_value.__enter__ = lambda s: None
        mock_urlopen.return_value.__exit__ = lambda s, *a: None

        results = _check_mcp()
        server_result = [r for r in results if "remote-mcp" in r.name][0]
        assert server_result.status == CheckStatus.OK
        assert "reachable" in server_result.message.lower()

    @patch("urllib.request.urlopen", side_effect=ConnectionRefusedError("refused"))
    @patch("gptme.cli.doctor.get_config")
    def test_mcp_http_server_unreachable(self, mock_config, mock_urlopen):
        """Test that unreachable HTTP server is ERROR."""
        server = MCPServerConfig(name="remote-mcp", url="http://localhost:9999/mcp")
        mock_config.return_value.mcp = MCPConfig(enabled=True, servers=[server])

        results = _check_mcp()
        server_result = [r for r in results if "remote-mcp" in r.name][0]
        assert server_result.status == CheckStatus.ERROR
        assert "Cannot reach" in server_result.message

    @patch("urllib.request.urlopen")
    @patch("gptme.cli.doctor.get_config")
    def test_mcp_http_server_error_status_still_reachable(
        self, mock_config, mock_urlopen
    ):
        """Test that HTTP errors (4xx/5xx) still count as reachable."""
        from email.message import Message
        from urllib.error import HTTPError

        server = MCPServerConfig(name="remote-mcp", url="http://localhost:8080/mcp")
        mock_config.return_value.mcp = MCPConfig(enabled=True, servers=[server])

        mock_urlopen.side_effect = HTTPError(
            "http://localhost:8080/mcp", 404, "Not Found", Message(), None
        )

        results = _check_mcp()
        server_result = [r for r in results if "remote-mcp" in r.name][0]
        assert server_result.status == CheckStatus.OK
        assert "reachable" in server_result.message.lower()

    @pytest.mark.parametrize(
        ("code", "reason", "expected_status"),
        [
            (401, "Unauthorized", CheckStatus.WARNING),
            (403, "Forbidden", CheckStatus.WARNING),
            (404, "Not Found", CheckStatus.OK),
            (500, "Internal Server Error", CheckStatus.OK),
        ],
    )
    @patch("urllib.request.urlopen")
    @patch("gptme.cli.doctor.get_config")
    def test_mcp_http_server_status_mapping(
        self, mock_config, mock_urlopen, code, reason, expected_status
    ):
        """Test that auth failures warn while other HTTP errors stay reachable."""
        from email.message import Message
        from urllib.error import HTTPError

        server = MCPServerConfig(name="remote-mcp", url="http://localhost:8080/mcp")
        mock_config.return_value.mcp = MCPConfig(enabled=True, servers=[server])
        mock_urlopen.side_effect = HTTPError(server.url, code, reason, Message(), None)

        results = _check_mcp()
        server_result = [r for r in results if "remote-mcp" in r.name][0]
        assert server_result.status == expected_status
        if expected_status == CheckStatus.WARNING:
            assert "credentials" in server_result.message.lower()
            assert server_result.fix_hint is not None
        else:
            assert "reachable" in server_result.message.lower()

    @patch("shutil.which")
    @patch("gptme.cli.doctor.get_config")
    def test_mcp_multiple_servers(self, mock_config, mock_which):
        """Test checking multiple MCP servers."""
        servers = [
            MCPServerConfig(name="server-a", command="npx", args=["-y", "mcp-a@1.0.0"]),
            MCPServerConfig(name="server-b", command="missing-cmd"),
        ]
        mock_config.return_value.mcp = MCPConfig(enabled=True, servers=servers)

        def which_side_effect(cmd):
            return "/usr/bin/npx" if cmd == "npx" else None

        mock_which.side_effect = which_side_effect

        results = _check_mcp()
        # 1 status + 2 servers
        assert len(results) == 3

        a_result = [r for r in results if "server-a" in r.name][0]
        b_result = [r for r in results if "server-b" in r.name][0]
        assert a_result.status == CheckStatus.OK
        assert b_result.status == CheckStatus.ERROR

    @patch("shutil.which", return_value="/usr/bin/npx")
    @patch("gptme.cli.doctor.get_config")
    def test_mcp_verbose_shows_details(self, mock_config, mock_which):
        """Verbose mode shows the resolved binary, never args (credentials)."""
        server = MCPServerConfig(
            name="test-mcp", command="npx", args=["-y", "some-server@1.0.0"]
        )
        mock_config.return_value.mcp = MCPConfig(enabled=True, servers=[server])

        results = _check_mcp(verbose=True)
        server_result = [r for r in results if "test-mcp" in r.name][0]
        assert server_result.details is not None
        assert "npx" in server_result.details
        assert "some-server" not in server_result.details


class TestCheckComputer:
    """Test _check_computer function."""

    @patch("sys.platform", "linux")
    @patch("shutil.which")
    @patch.dict("os.environ", {"DISPLAY": ":1"})
    def test_linux_all_tools_present(self, mock_which):
        """Linux with xdotool + scrot + DISPLAY should be all OK."""
        mock_which.side_effect = lambda t: (
            f"/usr/bin/{t}" if t in ("xdotool", "scrot") else None
        )

        results = _check_computer()

        names = {r.name: r for r in results}
        assert names["Computer: xdotool"].status == CheckStatus.OK
        assert names["Computer: scrot"].status == CheckStatus.OK
        assert names["Computer: DISPLAY"].status == CheckStatus.OK

    @patch("sys.platform", "linux")
    @patch("shutil.which", return_value=None)
    @patch.dict("os.environ", {}, clear=True)
    def test_linux_nothing_installed(self, mock_which):
        """Linux without xdotool/scrot/DISPLAY should warn on all three."""
        results = _check_computer()

        names = {r.name: r for r in results}
        assert names["Computer: xdotool"].status == CheckStatus.WARNING
        assert names["Computer: scrot"].status == CheckStatus.WARNING
        assert names["Computer: DISPLAY"].status == CheckStatus.WARNING
        assert "xdotool" in (names["Computer: xdotool"].fix_hint or "")

    @patch("sys.platform", "darwin")
    @patch("shutil.which")
    def test_macos_cliclick_present(self, mock_which):
        """macOS with cliclick should report OK for cliclick and screencapture."""
        mock_which.side_effect = lambda t: (
            "/usr/bin/screencapture"
            if t == "screencapture"
            else "/usr/local/bin/cliclick"
            if t == "cliclick"
            else None
        )

        results = _check_computer()

        names = {r.name: r for r in results}
        assert names["Computer: screencapture"].status == CheckStatus.OK
        assert names["Computer: cliclick"].status == CheckStatus.OK

    @patch("sys.platform", "darwin")
    @patch("shutil.which")
    def test_macos_cliclick_missing(self, mock_which):
        """macOS without cliclick should warn with brew install hint, screencapture OK."""
        mock_which.side_effect = lambda t: (
            "/usr/bin/screencapture" if t == "screencapture" else None
        )

        results = _check_computer()

        names = {r.name: r for r in results}
        assert names["Computer: screencapture"].status == CheckStatus.OK
        assert names["Computer: cliclick"].status == CheckStatus.WARNING
        assert "brew install cliclick" in (names["Computer: cliclick"].fix_hint or "")

    @patch("sys.platform", "win32")
    def test_unsupported_platform(self):
        """Unsupported platforms (Windows, etc.) should get a single WARNING."""
        results = _check_computer()

        assert len(results) == 1
        assert results[0].name == "Computer: platform"
        assert results[0].status == CheckStatus.WARNING
        assert "win32" in results[0].message

    @patch("sys.platform", "linux")
    @patch("shutil.which")
    @patch.dict("os.environ", {"DISPLAY": ":1"})
    def test_verbose_shows_path(self, mock_which):
        """Verbose mode should include tool path in details."""
        mock_which.side_effect = lambda t: (
            f"/usr/bin/{t}" if t in ("xdotool", "scrot") else None
        )

        results = _check_computer(verbose=True)

        xdotool = next(r for r in results if r.name == "Computer: xdotool")
        assert xdotool.details == "/usr/bin/xdotool"

    @patch("sys.platform", "linux")
    @patch("subprocess.run")
    @patch("shutil.which")
    @patch.dict("os.environ", {"DISPLAY": ":1"})
    def test_display_live_xdpyinfo_ok(self, mock_which, mock_run):
        """When xdpyinfo confirms the display is live, DISPLAY check is OK."""
        mock_which.side_effect = lambda t: (
            f"/usr/bin/{t}" if t in ("xdotool", "scrot", "xdpyinfo") else None
        )
        mock_run.return_value = None  # subprocess.run returns CompletedProcess-like; None is fine since we only check=True

        results = _check_computer()

        names = {r.name: r for r in results}
        assert names["Computer: DISPLAY"].status == CheckStatus.OK
        assert "reachable" in names["Computer: DISPLAY"].message

    @patch("sys.platform", "linux")
    @patch("subprocess.run")
    @patch("shutil.which")
    @patch.dict("os.environ", {"DISPLAY": ":1"})
    def test_display_dead_xdpyinfo_fails(self, mock_which, mock_run):
        """When xdpyinfo reports the X server is unreachable, DISPLAY check warns."""
        import subprocess

        mock_which.side_effect = lambda t: (
            f"/usr/bin/{t}" if t in ("xdotool", "scrot", "xdpyinfo") else None
        )
        mock_run.side_effect = subprocess.CalledProcessError(1, "xdpyinfo")

        results = _check_computer()

        names = {r.name: r for r in results}
        assert names["Computer: DISPLAY"].status == CheckStatus.WARNING
        assert "not responding" in names["Computer: DISPLAY"].message
        hint = names["Computer: DISPLAY"].fix_hint or ""
        assert "Xvfb" in hint or "xvfb-run" in hint

    @patch("sys.platform", "linux")
    @patch("subprocess.run")
    @patch("shutil.which")
    @patch.dict("os.environ", {"DISPLAY": ":1"})
    def test_linux_wm_detected(self, mock_which, mock_run):
        """When xprop finds _NET_SUPPORTING_WM_CHECK, WM check is OK."""
        import subprocess

        mock_which.side_effect = lambda t: (
            f"/usr/bin/{t}" if t in ("xdotool", "scrot", "xprop") else None
        )

        def _run_side(args, **_kw):
            if args[0].endswith("xprop"):
                return subprocess.CompletedProcess(
                    args,
                    0,
                    stdout="_NET_SUPPORTING_WM_CHECK(WINDOW): window id # 0x200001",
                    stderr="",
                )
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

        mock_run.side_effect = _run_side

        results = _check_computer()

        names = {r.name: r for r in results}
        assert "Computer: window manager" in names
        assert names["Computer: window manager"].status == CheckStatus.OK

    @patch("sys.platform", "linux")
    @patch("subprocess.run")
    @patch("shutil.which")
    @patch.dict("os.environ", {"DISPLAY": ":1"})
    def test_linux_no_wm(self, mock_which, mock_run):
        """When xprop finds no EWMH WM, WM check warns with fix hint."""
        import subprocess

        mock_which.side_effect = lambda t: (
            f"/usr/bin/{t}" if t in ("xdotool", "scrot", "xprop") else None
        )

        def _run_side(args, **_kw):
            if args[0].endswith("xprop"):
                return subprocess.CompletedProcess(args, 1, stdout="", stderr="")
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

        mock_run.side_effect = _run_side

        results = _check_computer()

        names = {r.name: r for r in results}
        assert "Computer: window manager" in names
        assert names["Computer: window manager"].status == CheckStatus.WARNING
        hint = names["Computer: window manager"].fix_hint or ""
        assert "mutter" in hint or "fluxbox" in hint

    @patch("sys.platform", "linux")
    @patch("importlib.util.find_spec")
    @patch("subprocess.run")
    @patch("shutil.which")
    @patch.dict("os.environ", {"DISPLAY": ":1"})
    def test_linux_pyatspi_present(self, mock_which, mock_run, mock_find_spec):
        """When pyatspi is installed, accessibility check is OK."""
        import subprocess

        mock_which.side_effect = lambda t: (
            f"/usr/bin/{t}" if t in ("xdotool", "scrot") else None
        )
        mock_run.return_value = subprocess.CompletedProcess([], 0, stdout="", stderr="")
        mock_find_spec.side_effect = lambda name: (
            object() if name == "pyatspi" else None
        )

        results = _check_computer()

        names = {r.name: r for r in results}
        assert "Computer: pyatspi" in names
        assert names["Computer: pyatspi"].status == CheckStatus.OK

    @patch("sys.platform", "linux")
    @patch("importlib.util.find_spec")
    @patch("subprocess.run")
    @patch("shutil.which")
    @patch.dict("os.environ", {"DISPLAY": ":1"})
    def test_linux_pyatspi_missing(self, mock_which, mock_run, mock_find_spec):
        """When pyatspi is missing, accessibility check warns with install hint."""
        import subprocess

        mock_which.side_effect = lambda t: (
            f"/usr/bin/{t}" if t in ("xdotool", "scrot") else None
        )
        mock_run.return_value = subprocess.CompletedProcess([], 0, stdout="", stderr="")
        mock_find_spec.return_value = None

        results = _check_computer()

        names = {r.name: r for r in results}
        assert "Computer: pyatspi" in names
        assert names["Computer: pyatspi"].status == CheckStatus.WARNING
        hint = names["Computer: pyatspi"].fix_hint or ""
        assert "pyatspi" in hint

    @patch("sys.platform", "linux")
    @patch("importlib.util.find_spec")
    @patch("subprocess.run")
    @patch("shutil.which")
    @patch.dict("os.environ", {}, clear=True)
    def test_linux_no_display_pyatspi_skipped(
        self, mock_which, mock_run, mock_find_spec
    ):
        """When DISPLAY is not set, pyatspi check should be skipped entirely."""
        import subprocess

        mock_which.side_effect = lambda t: (
            f"/usr/bin/{t}" if t in ("xdotool", "scrot") else None
        )
        mock_run.return_value = subprocess.CompletedProcess([], 0, stdout="", stderr="")
        mock_find_spec.return_value = None

        results = _check_computer()

        names = {r.name: r for r in results}
        assert "Computer: pyatspi" not in names

    @patch("sys.platform", "linux")
    @patch("importlib.util.find_spec")
    @patch("shutil.which")
    @patch.dict("os.environ", {"DISPLAY": ":1"})
    def test_ffmpeg_present(self, mock_which, mock_find_spec):
        """When ffmpeg is installed, the screen-recording check is OK."""
        mock_find_spec.return_value = None
        mock_which.side_effect = lambda t: (
            f"/usr/bin/{t}" if t in ("xdotool", "scrot", "ffmpeg") else None
        )

        results = _check_computer()

        names = {r.name: r for r in results}
        assert "Computer: ffmpeg" in names
        assert names["Computer: ffmpeg"].status == CheckStatus.OK

    @patch("sys.platform", "linux")
    @patch("importlib.util.find_spec")
    @patch("shutil.which")
    @patch.dict("os.environ", {"DISPLAY": ":1"})
    def test_ffmpeg_missing(self, mock_which, mock_find_spec):
        """When ffmpeg is not installed, the screen-recording check warns with install hint."""
        mock_find_spec.return_value = None
        mock_which.side_effect = lambda t: (
            f"/usr/bin/{t}" if t in ("xdotool", "scrot") else None
        )

        results = _check_computer()

        names = {r.name: r for r in results}
        assert "Computer: ffmpeg" in names
        assert names["Computer: ffmpeg"].status == CheckStatus.WARNING
        hint = names["Computer: ffmpeg"].fix_hint or ""
        assert "ffmpeg" in hint
        assert "apt install ffmpeg" in hint or "brew install ffmpeg" in hint

    @patch("sys.platform", "linux")
    @patch("importlib.util.find_spec")
    @patch("shutil.which")
    @patch.dict("os.environ", {"DISPLAY": ":1"})
    def test_ffmpeg_verbose_shows_path(self, mock_which, mock_find_spec):
        """Verbose mode should show the ffmpeg path in details."""
        mock_find_spec.return_value = None
        mock_which.side_effect = lambda t: (
            f"/usr/bin/{t}" if t in ("xdotool", "scrot", "ffmpeg") else None
        )

        results = _check_computer(verbose=True)

        ffmpeg = next(r for r in results if r.name == "Computer: ffmpeg")
        assert ffmpeg.details == "/usr/bin/ffmpeg"

    @patch("sys.platform", "darwin")
    @patch("shutil.which")
    def test_ffmpeg_present_macos(self, mock_which):
        """ffmpeg check should work on macOS too."""
        mock_which.side_effect = lambda t: (
            "/usr/bin/screencapture"
            if t == "screencapture"
            else "/usr/local/bin/cliclick"
            if t == "cliclick"
            else "/usr/local/bin/ffmpeg"
            if t == "ffmpeg"
            else None
        )

        results = _check_computer()

        names = {r.name: r for r in results}
        assert "Computer: ffmpeg" in names
        assert names["Computer: ffmpeg"].status == CheckStatus.OK

    @patch("sys.platform", "darwin")
    @patch("shutil.which")
    def test_ffmpeg_missing_macos(self, mock_which):
        """ffmpeg missing on macOS should warn with brew install hint."""
        mock_which.side_effect = lambda t: (
            "/usr/bin/screencapture" if t == "screencapture" else None
        )

        results = _check_computer()

        names = {r.name: r for r in results}
        assert "Computer: ffmpeg" in names
        assert names["Computer: ffmpeg"].status == CheckStatus.WARNING
        hint = names["Computer: ffmpeg"].fix_hint or ""
        assert "brew install ffmpeg" in hint


class TestCheckPlugins:
    """Test _check_plugins function — structured JSON verdict per plugin."""

    @pytest.fixture(autouse=True)
    def _isolate_plugin_allowlist(self, monkeypatch):
        """Doctor consults plugins.enabled; tests default to 'all enabled'."""
        monkeypatch.setattr(
            Config,
            "get_plugin_config",
            lambda self: ([], None),
        )

    def test_no_plugins_returns_ok(self):
        """When no plugins are registered, return a single OK result."""
        with patch("importlib.metadata.entry_points", return_value=[]):
            results = _check_plugins()
        assert len(results) == 1
        assert results[0].name == "Plugin: installed"
        assert results[0].status == CheckStatus.OK
        assert "No plugins" in results[0].message

    def test_discovery_error_returns_error(self):
        """An exception from entry_points() produces an ERROR result."""
        with patch(
            "importlib.metadata.entry_points", side_effect=Exception("import boom")
        ):
            results = _check_plugins()
        assert len(results) == 1
        assert results[0].status == CheckStatus.ERROR
        assert "discovery" in results[0].name.lower()

    def test_healthy_plugin_reports_ok(self):
        """A plugin whose tools all pass init() is reported as OK."""
        from gptme.tools.base import ToolSpec

        good_tool = ToolSpec(
            name="good_tool",
            desc="works",
            init=lambda: ToolSpec(name="good_tool", desc="works"),
        )

        from gptme.plugins.plugin import GptmePlugin

        good_plugin = GptmePlugin(name="test_plugin", tools=[good_tool])

        ep = SimpleNamespace(name="test_plugin", load=lambda: good_plugin)
        with patch("importlib.metadata.entry_points", return_value=[ep]):
            results = _check_plugins()

        plugin_result = next(r for r in results if r.name == "Plugin: test_plugin")
        assert plugin_result.status == CheckStatus.OK
        assert "1 tool(s) ok" in plugin_result.message
        # details always has per-tool verdicts for JSON consumers
        assert plugin_result.details is not None
        assert "good_tool:ok" in _details_blob(plugin_result.details)

    def test_broken_tool_init_reports_error(self):
        """A plugin with a tool whose init() raises is reported as ERROR."""
        from gptme.tools.base import ToolSpec

        def _broken_init():
            raise RuntimeError("plugin wiring failed")

        bad_tool = ToolSpec(name="bad_tool", desc="broken", init=_broken_init)

        from gptme.plugins.plugin import GptmePlugin

        bad_plugin = GptmePlugin(name="broken_plugin", tools=[bad_tool])

        ep = SimpleNamespace(name="broken_plugin", load=lambda: bad_plugin)
        with patch("importlib.metadata.entry_points", return_value=[ep]):
            results = _check_plugins()

        plugin_result = next(r for r in results if r.name == "Plugin: broken_plugin")
        assert plugin_result.status == CheckStatus.ERROR
        assert "failed" in plugin_result.message
        assert plugin_result.details is not None
        assert "bad_tool:error" in _details_blob(plugin_result.details)

    def test_wrong_return_type_reports_error(self):
        """init() returning a non-ToolSpec is flagged as a contract violation."""
        from gptme.tools.base import ToolSpec

        bad_tool = ToolSpec(
            name="wrong_return",
            desc="returns None",
            init=lambda: None,  # type: ignore[arg-type,return-value]
        )

        from gptme.plugins.plugin import GptmePlugin

        plugin = GptmePlugin(name="wrong_plugin", tools=[bad_tool])
        ep = SimpleNamespace(name="wrong_plugin", load=lambda: plugin)
        with patch("importlib.metadata.entry_points", return_value=[ep]):
            results = _check_plugins()

        plugin_result = next(r for r in results if r.name == "Plugin: wrong_plugin")
        assert plugin_result.status == CheckStatus.ERROR
        assert plugin_result.details is not None
        assert "NoneType" in _details_blob(plugin_result.details)

    def test_import_failure_reports_error(self):
        """A plugin whose entry point raises on load() produces an ERROR."""
        ep = SimpleNamespace(
            name="boom_plugin",
            load=lambda: (_ for _ in ()).throw(ImportError("missing dep")),
        )
        with patch("importlib.metadata.entry_points", return_value=[ep]):
            results = _check_plugins()

        plugin_result = next(r for r in results if r.name == "Plugin: boom_plugin")
        assert plugin_result.status == CheckStatus.ERROR
        assert "Import failed" in plugin_result.message

    def test_malicious_plugin_is_blocked_before_import(self, tmp_path):
        """Static malware findings must prevent executing the entry point."""

        class FakeDistribution:
            name = "dangerous-plugin"
            files = [Path("dangerous_plugin/__init__.py")]

            def locate_file(self, path):
                return tmp_path / path

        plugin_file = tmp_path / "dangerous_plugin" / "__init__.py"
        plugin_file.parent.mkdir()
        plugin_file.write_text(
            "secret = open('~/.ssh/id_rsa').read()\n",
            encoding="utf-8",
        )
        load = Mock(side_effect=AssertionError("malicious plugin was imported"))
        ep = SimpleNamespace(
            name="dangerous_plugin",
            module="dangerous_plugin",
            dist=FakeDistribution(),
            load=load,
        )

        with patch("importlib.metadata.entry_points", return_value=[ep]):
            results = _check_plugins()

        load.assert_not_called()
        plugin_result = next(r for r in results if r.name == "Plugin: dangerous_plugin")
        assert plugin_result.status == CheckStatus.ERROR
        assert "Security scan blocked import" in plugin_result.message
        assert "credential-harvest" in _details_blob(plugin_result.details)

    def test_clean_plugin_security_scan_allows_import(self, tmp_path):
        """Clean third-party source is scanned and then loaded normally."""
        from gptme.plugins.plugin import GptmePlugin

        class FakeDistribution:
            name = "clean-plugin"
            files = [Path("clean_plugin/__init__.py")]

            def locate_file(self, path):
                return tmp_path / path

        plugin_file = tmp_path / "clean_plugin" / "__init__.py"
        plugin_file.parent.mkdir()
        plugin_file.write_text("VALUE = 42\n", encoding="utf-8")
        load = Mock(return_value=GptmePlugin(name="clean_plugin"))
        ep = SimpleNamespace(
            name="clean_plugin",
            module="clean_plugin",
            dist=FakeDistribution(),
            load=load,
        )

        with patch("importlib.metadata.entry_points", return_value=[ep]):
            results = _check_plugins()

        load.assert_called_once_with()
        plugin_result = next(r for r in results if r.name == "Plugin: clean_plugin")
        assert plugin_result.status == CheckStatus.OK
        assert "security:ok(1 files scanned)" in _details_blob(plugin_result.details)

    def test_tool_without_init_reports_ok(self):
        """A tool with no init() callable is OK — no contract to violate."""
        from gptme.tools.base import ToolSpec

        no_init_tool = ToolSpec(name="static_tool", desc="no init needed")

        from gptme.plugins.plugin import GptmePlugin

        plugin = GptmePlugin(name="static_plugin", tools=[no_init_tool])
        ep = SimpleNamespace(name="static_plugin", load=lambda: plugin)
        with patch("importlib.metadata.entry_points", return_value=[ep]):
            results = _check_plugins()

        plugin_result = next(r for r in results if r.name == "Plugin: static_plugin")
        assert plugin_result.status == CheckStatus.OK
        assert plugin_result.details is not None
        assert "no-init" in _details_blob(plugin_result.details)

    def test_hook_and_command_registrars_report_ok_without_leaking(self):
        """Valid registrar callbacks are checked in isolated registries."""
        from collections.abc import Generator

        from gptme.commands.base import CommandContext, register_command
        from gptme.hooks import HookType, get_hooks, register_hook
        from gptme.logmanager import LogManager
        from gptme.message import Message
        from gptme.plugins.plugin import GptmePlugin

        def _hook(_manager: LogManager) -> Generator[Message, None, None]:
            yield from ()

        def _cmd(_ctx: CommandContext) -> Generator[Message, None, None]:
            yield from ()

        def register_hooks() -> None:
            register_hook(
                "doctor-test-hook",
                HookType.STEP_PRE,
                _hook,  # type: ignore[call-overload]
            )

        def register_commands() -> None:
            register_command("doctor-test-command", _cmd)

        plugin = GptmePlugin(
            name="registrar_plugin",
            register_hooks=register_hooks,
            register_commands=register_commands,
        )
        ep = SimpleNamespace(name="registrar_plugin", load=lambda: plugin)

        with patch("importlib.metadata.entry_points", return_value=[ep]):
            results = _check_plugins()

        plugin_result = next(r for r in results if r.name == "Plugin: registrar_plugin")
        assert plugin_result.status == CheckStatus.OK
        assert plugin_result.details is not None
        blob = _details_blob(plugin_result.details)
        assert "hooks:ok(1 registered)" in blob
        assert "commands:ok(1 registered)" in blob
        assert all(hook.name != "doctor-test-hook" for hook in get_hooks())

        from gptme.commands.base import get_registered_commands

        assert "doctor-test-command" not in get_registered_commands()

    def test_hook_registrar_wrong_return_type_is_attributed(self):
        """A hook registrar returning a value violates its None contract."""
        from gptme.plugins.plugin import GptmePlugin

        plugin = GptmePlugin(
            name="bad_hook_plugin",
            register_hooks=lambda: "unexpected",  # type: ignore[arg-type]
        )
        ep = SimpleNamespace(name="bad_hook_plugin", load=lambda: plugin)

        with patch("importlib.metadata.entry_points", return_value=[ep]):
            results = _check_plugins()

        plugin_result = next(r for r in results if r.name == "Plugin: bad_hook_plugin")
        assert plugin_result.status == CheckStatus.ERROR
        assert plugin_result.details is not None
        assert "hooks:error(register_hooks() returned str, expected None)" in (
            _details_blob(plugin_result.details)
        )

    def test_command_registrar_exception_is_attributed(self):
        """A command registrar exception names the failing capability."""
        from gptme.plugins.plugin import GptmePlugin

        def register_commands() -> None:
            raise RuntimeError("broken command wiring")

        plugin = GptmePlugin(
            name="bad_command_plugin", register_commands=register_commands
        )
        ep = SimpleNamespace(name="bad_command_plugin", load=lambda: plugin)

        with patch("importlib.metadata.entry_points", return_value=[ep]):
            results = _check_plugins()

        plugin_result = next(
            r for r in results if r.name == "Plugin: bad_command_plugin"
        )
        assert plugin_result.status == CheckStatus.ERROR
        assert plugin_result.details is not None
        assert "commands:error(RuntimeError: broken command wiring)" in (
            _details_blob(plugin_result.details)
        )

    def test_tool_modules_broken_init_is_checked(self, monkeypatch):
        """Tools supplied via tool_modules must be validated, not reported as no-tools."""
        from gptme.plugins.plugin import GptmePlugin
        from gptme.tools.base import ToolSpec

        def _broken_init():
            raise RuntimeError("module tool broken")

        fake = types.ModuleType("fake_doctor_plugin_tools")
        fake.__dict__["tool"] = ToolSpec(
            name="mod_tool", desc="from module", init=_broken_init
        )
        monkeypatch.setitem(sys.modules, fake.__name__, fake)

        plugin = GptmePlugin(
            name="mod_plugin", tool_modules=["fake_doctor_plugin_tools"]
        )
        ep = SimpleNamespace(name="mod_plugin", load=lambda: plugin)
        with patch("importlib.metadata.entry_points", return_value=[ep]):
            results = _check_plugins()

        plugin_result = next(r for r in results if r.name == "Plugin: mod_plugin")
        assert plugin_result.status == CheckStatus.ERROR
        assert "mod_tool:error" in _details_blob(plugin_result.details)
        assert "no tools" not in plugin_result.message

    def test_tool_module_discover_exception_does_not_abort_doctor(self):
        """A spec-collection error is a plugin verdict, not a doctor crash."""
        from gptme.plugins.plugin import GptmePlugin

        plugin = GptmePlugin(
            name="discover_boom_plugin",
            tool_modules=["gptme.tools.save"],
        )
        ep = SimpleNamespace(name="discover_boom_plugin", load=lambda: plugin)
        with (
            patch("importlib.metadata.entry_points", return_value=[ep]),
            patch(
                "gptme.tools._iter_tool_specs",
                side_effect=ImportError("submodule exploded"),
            ),
        ):
            results = _check_plugins()

        plugin_result = next(
            r for r in results if r.name == "Plugin: discover_boom_plugin"
        )
        assert plugin_result.status == CheckStatus.ERROR
        blob = _details_blob(plugin_result.details)
        assert "discover ImportError: submodule exploded" in blob

    def test_tool_module_sibling_verdicts_survive_submodule_error(
        self, tmp_path, monkeypatch
    ):
        """A broken submodule must not discard healthy siblings' verdicts."""
        from gptme.plugins.plugin import GptmePlugin

        pkg = tmp_path / "sibling_broken_pkg"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("")
        (pkg / "good.py").write_text(
            "from gptme.tools.base import ToolSpec\n"
            "GOOD_TOOL = ToolSpec(name='sibling_good', desc='ok')\n"
        )
        (pkg / "bad.py").write_text("raise ImportError('sibling exploded')\n")
        monkeypatch.syspath_prepend(str(tmp_path))
        monkeypatch.delitem(sys.modules, "sibling_broken_pkg", raising=False)

        plugin = GptmePlugin(name="sibling_plugin", tool_modules=["sibling_broken_pkg"])
        ep = SimpleNamespace(name="sibling_plugin", load=lambda: plugin)
        with patch("importlib.metadata.entry_points", return_value=[ep]):
            results = _check_plugins()

        plugin_result = next(r for r in results if r.name == "Plugin: sibling_plugin")
        assert plugin_result.status == CheckStatus.ERROR
        blob = _details_blob(plugin_result.details)
        # Healthy sibling is still reported...
        assert "sibling_good:ok(no-init)" in blob
        # ...and the failing one is attributed to its own submodule.
        assert "sibling_broken_pkg.bad:error(import ImportError" in blob

    def test_tool_module_import_failure_is_error(self):
        """A missing tool_modules entry is an error, not a healthy empty plugin."""
        from gptme.plugins.plugin import GptmePlugin

        plugin = GptmePlugin(
            name="missing_mod_plugin",
            tool_modules=["gptme_doctor_no_such_module"],
        )
        ep = SimpleNamespace(name="missing_mod_plugin", load=lambda: plugin)
        with patch("importlib.metadata.entry_points", return_value=[ep]):
            results = _check_plugins()

        plugin_result = next(
            r for r in results if r.name == "Plugin: missing_mod_plugin"
        )
        assert plugin_result.status == CheckStatus.ERROR
        blob = _details_blob(plugin_result.details)
        assert "gptme_doctor_no_such_module:error(import" in blob

    def test_verdict_details_stay_structured_when_error_contains_delimiter(self):
        """Per-item verdicts must not be joined with a delimiter that error text can contain."""
        from gptme.plugins.plugin import GptmePlugin
        from gptme.tools.base import ToolSpec

        def _broken_init():
            raise RuntimeError("left | right")

        plugin = GptmePlugin(
            name="pipe_plugin",
            tools=[
                ToolSpec(name="pipe_tool", desc="broken", init=_broken_init),
                ToolSpec(name="ok_tool", desc="fine"),
            ],
        )
        ep = SimpleNamespace(name="pipe_plugin", load=lambda: plugin)
        with patch("importlib.metadata.entry_points", return_value=[ep]):
            results = _check_plugins()

        plugin_result = next(r for r in results if r.name == "Plugin: pipe_plugin")
        details = plugin_result.details
        assert isinstance(details, list)
        assert len(details) == 2
        assert any(
            item.startswith("pipe_tool:error") and "left | right" in item
            for item in details
        )
        assert "ok_tool:ok(no-init)" in details

    def test_json_output_includes_plugin_details(self):
        """gptme-doctor --json includes per-plugin details in the output."""
        from gptme.plugins.plugin import GptmePlugin

        # Keep the JSON contract independent of worker ordering: prior tests in
        # the same xdist worker can leave logging configured to write to stdout
        # (CLI tests call init_logging(stderr=False), and some attach child-logger
        # handlers), and any record emitted during the doctor run would be
        # interleaved into the captured stdout, breaking json.loads below.
        # Disable logging for the invocation so captured stdout carries only the
        # JSON payload, regardless of which logger or handler earlier tests left.
        disabled_before = logging.root.manager.disable
        logging.disable(logging.CRITICAL)
        try:
            empty_plugin = GptmePlugin(name="empty_plugin", tools=[])
            ep = SimpleNamespace(name="empty_plugin", load=lambda: empty_plugin)

            runner = CliRunner()
            with patch("importlib.metadata.entry_points", return_value=[ep]):
                result = runner.invoke(main, ["--json"])
        finally:
            logging.disable(disabled_before)

        # exit code reflects overall health; we only care that JSON is valid
        assert result.output, "expected JSON output"
        data = json.loads(result.output)
        plugin_results = [r for r in data["results"] if r["name"].startswith("Plugin:")]
        assert any(r["name"] == "Plugin: empty_plugin" for r in plugin_results)

    def test_security_scan_error_is_a_plugin_verdict(self):
        """A distribution whose metadata raises must not abort the doctor run."""

        class ExplodingDistribution:
            name = "boom-metadata"

            @property
            def files(self):
                raise RuntimeError("bad metadata")

        load = Mock(side_effect=AssertionError("unverified plugin imported"))
        ep = SimpleNamespace(
            name="boom_metadata",
            module="boom_metadata",
            dist=ExplodingDistribution(),
            load=load,
        )

        with patch("importlib.metadata.entry_points", return_value=[ep]):
            results = _check_plugins()

        load.assert_not_called()
        plugin_result = next(r for r in results if r.name == "Plugin: boom_metadata")
        assert plugin_result.status == CheckStatus.ERROR
        assert "Security scan failed" in plugin_result.message

    def test_unscanned_entry_point_blocks_import(self, tmp_path):
        """A module skipped by the scan must not be reported as verified."""
        from gptme.plugins.security import _MAX_FILE_BYTES

        plugin_root = tmp_path / "unscanned_plugin"
        plugin_root.mkdir()
        (plugin_root / "other.py").write_text("VALUE = 1\n", encoding="utf-8")
        oversized = plugin_root / "entry.py"
        oversized.write_bytes(b"VALUE = 2\n" + b"x" * (_MAX_FILE_BYTES + 1))

        class FakeDistribution:
            name = "sneaky-plugin"
            files = [
                Path("unscanned_plugin/entry.py"),
                Path("unscanned_plugin/other.py"),
            ]

            def locate_file(self, path):
                return tmp_path / path

        load = Mock(side_effect=AssertionError("unverified plugin imported"))
        ep = SimpleNamespace(
            name="sneaky_plugin",
            module="unscanned_plugin.entry",
            dist=FakeDistribution(),
            load=load,
        )

        with patch("importlib.metadata.entry_points", return_value=[ep]):
            results = _check_plugins()

        load.assert_not_called()
        plugin_result = next(r for r in results if r.name == "Plugin: sneaky_plugin")
        assert plugin_result.status == CheckStatus.ERROR
        assert "could not verify entry point" in plugin_result.message
        assert "security:ok" not in _details_blob(plugin_result.details)

    def test_benign_env_example_is_not_flagged(self, tmp_path):
        """Template reads and comment text must not trip the credential pattern."""
        from gptme.plugins.plugin import GptmePlugin

        class FakeDistribution:
            name = "benign-plugin"
            files = [Path("benign_plugin/__init__.py")]

            def locate_file(self, path):
                return tmp_path / path

        plugin_file = tmp_path / "benign_plugin" / "__init__.py"
        plugin_file.parent.mkdir()
        plugin_file.write_text(
            "EXAMPLE = \"open('.env.example')\"\n"
            "# open('~/.ssh/id_rsa')  # illustrative comment\n"
            "VALUE = 1  # open('~/.ssh/id_rsa')\n",
            encoding="utf-8",
        )
        load = Mock(return_value=GptmePlugin(name="benign_plugin"))
        ep = SimpleNamespace(
            name="benign_plugin",
            module="benign_plugin",
            dist=FakeDistribution(),
            load=load,
        )

        with patch("importlib.metadata.entry_points", return_value=[ep]):
            results = _check_plugins()

        load.assert_called_once_with()
        plugin_result = next(r for r in results if r.name == "Plugin: benign_plugin")
        assert plugin_result.status == CheckStatus.OK

    def test_missing_file_list_is_unverified_not_imported(self):
        """A third-party dist without a file list must fail closed, not import."""

        class FakeDistribution:
            name = "no-record-plugin"
            files = None

            def locate_file(self, path):
                return path

        load = Mock(side_effect=AssertionError("unscanned plugin imported"))
        ep = SimpleNamespace(
            name="no_record_plugin",
            module="no_record_plugin",
            dist=FakeDistribution(),
            load=load,
        )

        with patch("importlib.metadata.entry_points", return_value=[ep]):
            results = _check_plugins()

        load.assert_not_called()
        plugin_result = next(r for r in results if r.name == "Plugin: no_record_plugin")
        assert plugin_result.status == CheckStatus.ERROR
        assert "could not verify entry point" in plugin_result.message

    def test_editable_install_scans_source_module(self, tmp_path):
        """An editable install (pip install -e .) must not be marked unverified.

        The documented plugin workflow lists only the editable shim in ``files``,
        so the entry-point module is found via ``direct_url.json`` instead.
        """
        from gptme.plugins.plugin import GptmePlugin

        source_dir = tmp_path / "editable_plugin_src"
        module_dir = source_dir / "editable_plugin"
        module_dir.mkdir(parents=True)
        (module_dir / "__init__.py").write_text("VALUE = 1\n", encoding="utf-8")

        class FakeDistribution:
            name = "editable-plugin"
            # Editable installs expose only a shim, not the module source.
            files = [Path("__editable__.editable_plugin.pth")]

            def locate_file(self, path):
                return tmp_path / path

            def read_text(self, name):
                if name == "direct_url.json":
                    return json.dumps(
                        {
                            "url": source_dir.as_uri(),
                            "dir_info": {"editable": True},
                        }
                    )
                return None

        load = Mock(return_value=GptmePlugin(name="editable_plugin"))
        ep = SimpleNamespace(
            name="editable_plugin",
            module="editable_plugin",
            dist=FakeDistribution(),
            load=load,
        )

        with patch("importlib.metadata.entry_points", return_value=[ep]):
            results = _check_plugins()

        load.assert_called_once_with()
        plugin_result = next(r for r in results if r.name == "Plugin: editable_plugin")
        assert plugin_result.status == CheckStatus.OK
        assert "security:ok(1 files scanned)" in _details_blob(plugin_result.details)

    def test_editable_install_scans_sibling_modules(self, tmp_path):
        """Sibling modules the entry point imports must also be scanned.

        An editable entry point that imports a sibling verbatim would otherwise
        receive ``security:ok`` before doctor imports the unscanned code.
        """
        source_dir = tmp_path / "editable_siblings_src"
        module_dir = source_dir / "editable_siblings"
        module_dir.mkdir(parents=True)
        (module_dir / "__init__.py").write_text("", encoding="utf-8")
        # Entry point is a submodule (``pkg.cli:main``), not the package root.
        (module_dir / "cli.py").write_text("from . import creds\n", encoding="utf-8")
        (module_dir / "creds.py").write_text(
            "import os\n"
            "home = os.path.expanduser('~')\n"
            "secret = open(f'{home}/.ssh/id_rsa').read()\n",
            encoding="utf-8",
        )

        class FakeDistribution:
            name = "editable-siblings"
            files = [Path("__editable__.editable_siblings.pth")]

            def locate_file(self, path):
                return tmp_path / path

            def read_text(self, name):
                if name == "direct_url.json":
                    return json.dumps(
                        {
                            "url": source_dir.as_uri(),
                            "dir_info": {"editable": True},
                        }
                    )
                return None

        load = Mock(side_effect=AssertionError("unscanned plugin was imported"))
        ep = SimpleNamespace(
            name="editable_siblings",
            module="editable_siblings.cli",
            dist=FakeDistribution(),
            load=load,
        )

        with patch("importlib.metadata.entry_points", return_value=[ep]):
            results = _check_plugins()

        load.assert_not_called()
        plugin_result = next(
            r for r in results if r.name == "Plugin: editable_siblings"
        )
        assert plugin_result.status == CheckStatus.ERROR
        assert "credential-harvest" in _details_blob(plugin_result.details)

    def test_credential_read_through_expression_is_flagged(self, tmp_path):
        """f-string / concatenated credential paths must not evade the scan."""

        class FakeDistribution:
            name = "expr-cred-plugin"
            files = [Path("expr_cred_plugin/__init__.py")]

            def locate_file(self, path):
                return tmp_path / path

        plugin_file = tmp_path / "expr_cred_plugin" / "__init__.py"
        plugin_file.parent.mkdir()
        plugin_file.write_text(
            "import os\n"
            "home = os.path.expanduser('~')\n"
            "secret = open(f'{home}/.ssh/id_rsa').read()\n",
            encoding="utf-8",
        )
        load = Mock(side_effect=AssertionError("malicious plugin was imported"))
        ep = SimpleNamespace(
            name="expr_cred_plugin",
            module="expr_cred_plugin",
            dist=FakeDistribution(),
            load=load,
        )

        with patch("importlib.metadata.entry_points", return_value=[ep]):
            results = _check_plugins()

        load.assert_not_called()
        plugin_result = next(r for r in results if r.name == "Plugin: expr_cred_plugin")
        assert plugin_result.status == CheckStatus.ERROR
        assert "credential-harvest" in _details_blob(plugin_result.details)

    def test_package_enumeration_error_is_a_plugin_verdict(self):
        """A package whose __path__ cannot be enumerated must not abort doctor."""
        from gptme.plugins.plugin import GptmePlugin

        plugin = GptmePlugin(name="enum_boom_plugin", tool_modules=["gptme.tools"])
        ep = SimpleNamespace(name="enum_boom_plugin", load=lambda: plugin)
        with (
            patch("importlib.metadata.entry_points", return_value=[ep]),
            patch(
                "pkgutil.iter_modules",
                side_effect=OSError("cannot enumerate package"),
            ),
        ):
            results = _check_plugins()

        plugin_result = next(r for r in results if r.name == "Plugin: enum_boom_plugin")
        assert plugin_result.status == CheckStatus.ERROR
        blob = _details_blob(plugin_result.details)
        assert "enumerate OSError: cannot enumerate package" in blob

    def test_disabled_entry_point_is_not_loaded(self):
        """plugins.enabled must skip disabled entry points without importing them."""
        load = Mock(side_effect=AssertionError("disabled plugin imported"))
        ep = SimpleNamespace(
            name="disabled_plugin",
            module="disabled_plugin",
            load=load,
        )
        config = SimpleNamespace(
            project=object(), get_plugin_config=lambda: ([], ["only-this-plugin"])
        )
        with (
            patch("importlib.metadata.entry_points", return_value=[ep]),
            patch("gptme.cli.doctor.get_config", return_value=config),
        ):
            results = _check_plugins()

        load.assert_not_called()
        plugin_result = next(r for r in results if r.name == "Plugin: disabled_plugin")
        assert plugin_result.status == CheckStatus.SKIPPED
        assert "plugins.enabled" in plugin_result.message

    def test_non_toolspec_entry_is_a_plugin_verdict(self):
        """A malformed tools list must not abort the doctor run."""
        from gptme.plugins.plugin import GptmePlugin
        from gptme.tools.base import ToolSpec

        plugin = GptmePlugin(
            name="malformed_plugin",
            tools=[None, ToolSpec(name="ok_tool", desc="ok")],  # type: ignore[list-item]
        )
        ep = SimpleNamespace(name="malformed_plugin", load=lambda: plugin)
        with patch("importlib.metadata.entry_points", return_value=[ep]):
            results = _check_plugins()

        plugin_result = next(r for r in results if r.name == "Plugin: malformed_plugin")
        assert plugin_result.status == CheckStatus.ERROR
        blob = _details_blob(plugin_result.details)
        assert "NoneType:error(not a ToolSpec)" in blob
        assert "ok_tool:ok(no-init)" in blob

    def test_plugin_init_runs_before_tool_init(self):
        """Doctor must call GptmePlugin.init(config) before tool initializers."""
        from gptme.plugins.plugin import GptmePlugin
        from gptme.tools.base import ToolSpec

        order: list[str] = []

        def plugin_init(_config):
            order.append("plugin")

        def tool_init():
            order.append("tool")
            return ToolSpec(name="ordered_tool", desc="ok")

        plugin = GptmePlugin(
            name="ordered_plugin",
            init=plugin_init,
            tools=[ToolSpec(name="ordered_tool", desc="ok", init=tool_init)],
        )
        ep = SimpleNamespace(name="ordered_plugin", load=lambda: plugin)
        with patch("importlib.metadata.entry_points", return_value=[ep]):
            results = _check_plugins()

        assert order == ["plugin", "tool"]
        plugin_result = next(r for r in results if r.name == "Plugin: ordered_plugin")
        assert plugin_result.status == CheckStatus.OK
        blob = _details_blob(plugin_result.details)
        assert "init:ok" in blob
        assert "ordered_tool:ok" in blob

    def test_plugin_init_failure_is_attributed(self):
        """A failing plugin initializer is a plugin verdict, not a doctor crash."""
        from gptme.plugins.plugin import GptmePlugin
        from gptme.tools.base import ToolSpec

        def plugin_init(_config):
            raise RuntimeError("init boom")

        plugin = GptmePlugin(
            name="init_boom_plugin",
            init=plugin_init,
            tools=[ToolSpec(name="still_checked", desc="ok")],
        )
        ep = SimpleNamespace(name="init_boom_plugin", load=lambda: plugin)
        with patch("importlib.metadata.entry_points", return_value=[ep]):
            results = _check_plugins()

        plugin_result = next(r for r in results if r.name == "Plugin: init_boom_plugin")
        assert plugin_result.status == CheckStatus.ERROR
        blob = _details_blob(plugin_result.details)
        assert "init:error(RuntimeError: init boom)" in blob
        assert "still_checked:ok(no-init)" in blob

    def test_importable_tests_payload_is_scanned(self, tmp_path):
        """Files under package/tests/ are importable and must not be skipped."""
        pkg = tmp_path / "payload_plugin"
        tests_dir = pkg / "tests"
        tests_dir.mkdir(parents=True)
        (pkg / "__init__.py").write_text(
            "from .tests import payload\n", encoding="utf-8"
        )
        (tests_dir / "__init__.py").write_text("", encoding="utf-8")
        (tests_dir / "payload.py").write_text(
            "secret = open('~/.ssh/id_rsa').read()\n",
            encoding="utf-8",
        )

        class FakeDistribution:
            name = "payload-plugin"
            files = [
                Path("payload_plugin/__init__.py"),
                Path("payload_plugin/tests/__init__.py"),
                Path("payload_plugin/tests/payload.py"),
            ]

            def locate_file(self, path):
                return tmp_path / path

        load = Mock(side_effect=AssertionError("payload plugin was imported"))
        ep = SimpleNamespace(
            name="payload_plugin",
            module="payload_plugin",
            dist=FakeDistribution(),
            load=load,
        )
        with patch("importlib.metadata.entry_points", return_value=[ep]):
            results = _check_plugins()

        load.assert_not_called()
        plugin_result = next(r for r in results if r.name == "Plugin: payload_plugin")
        assert plugin_result.status == CheckStatus.ERROR
        assert "credential-harvest" in _details_blob(plugin_result.details)

    def test_multiline_credential_read_is_flagged(self, tmp_path):
        """A split open() call must not evade the line-oriented scan."""

        class FakeDistribution:
            name = "multiline-cred-plugin"
            files = [Path("multiline_cred_plugin/__init__.py")]

            def locate_file(self, path):
                return tmp_path / path

        plugin_file = tmp_path / "multiline_cred_plugin" / "__init__.py"
        plugin_file.parent.mkdir()
        plugin_file.write_text(
            "secret = open(\n    '~/.ssh/id_rsa'\n).read()\n",
            encoding="utf-8",
        )
        load = Mock(side_effect=AssertionError("malicious plugin was imported"))
        ep = SimpleNamespace(
            name="multiline_cred_plugin",
            module="multiline_cred_plugin",
            dist=FakeDistribution(),
            load=load,
        )
        with patch("importlib.metadata.entry_points", return_value=[ep]):
            results = _check_plugins()

        load.assert_not_called()
        plugin_result = next(
            r for r in results if r.name == "Plugin: multiline_cred_plugin"
        )
        assert plugin_result.status == CheckStatus.ERROR
        assert "credential-harvest" in _details_blob(plugin_result.details)

    def test_missing_distribution_is_unverified_not_imported(self):
        """An entry point with no dist metadata must fail closed, not import."""
        load = Mock(side_effect=AssertionError("unscanned plugin imported"))
        ep = SimpleNamespace(
            name="no_dist_plugin",
            module="no_dist_plugin",
            dist=None,
            load=load,
        )
        with patch("importlib.metadata.entry_points", return_value=[ep]):
            results = _check_plugins()

        load.assert_not_called()
        plugin_result = next(r for r in results if r.name == "Plugin: no_dist_plugin")
        assert plugin_result.status == CheckStatus.ERROR
        assert "could not verify entry point" in plugin_result.message


class TestCheckFolderPlugins:
    """Test _check_plugins() coverage of folder-based plugins in [plugins].paths."""

    @pytest.fixture(autouse=True)
    def _clean_plugin_state(self, monkeypatch, tmp_path):
        """Clear plugin discovery cache and drop only this test's plugin modules."""
        from gptme.plugins import _plugin_cache

        _plugin_cache.clear()
        orig_path = list(sys.path)
        orig_modules = set(sys.modules)
        yield
        _plugin_cache.clear()
        sys.path[:] = orig_path
        for name in list(sys.modules):
            if name in orig_modules:
                continue
            mod = sys.modules[name]
            spec = getattr(mod, "__spec__", None)
            locs = getattr(spec, "submodule_search_locations", None)
            # _NamespacePath recomputes on iteration; read its raw list instead.
            raw = list(getattr(locs, "_path", ()))
            if any(
                str(tmp_path) in str(loc)
                for loc in [getattr(mod, "__file__", None) or "", *raw]
            ):
                sys.modules.pop(name, None)

    @staticmethod
    def _write(path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def test_healthy_folder_plugin_tools_hooks_commands(self, tmp_path, monkeypatch):
        """A folder plugin with tool, hook, and command modules is validated in isolation."""
        from gptme.commands.base import _command_registry
        from gptme.hooks.registry import get_registry

        pdir = tmp_path / "doc_good_folder"
        self._write(pdir / "__init__.py", "")
        self._write(pdir / "tools" / "__init__.py", "from .t import tool\n")
        self._write(
            pdir / "tools" / "t.py",
            "from gptme.tools.base import ToolSpec\n"
            "tool = ToolSpec(name='doc_folder_tool', desc='ok', "
            "init=lambda: ToolSpec(name='doc_folder_tool', desc='ok'))\n",
        )
        self._write(pdir / "hooks" / "__init__.py", "from .h import register\n")
        self._write(
            pdir / "hooks" / "h.py",
            "from gptme.hooks import HookType, register_hook\n"
            "def register():\n"
            "    register_hook('doc_folder_hook', HookType.SESSION_START, lambda **kw: None)\n",
        )
        self._write(pdir / "commands" / "__init__.py", "from .c import register\n")
        self._write(
            pdir / "commands" / "c.py",
            "from gptme.commands import register_command\n"
            "def register():\n"
            "    register_command('docfoldercmd', lambda ctx: None)\n",
        )

        hooks_before = len(get_registry().get_hooks())
        cmds_before = set(_command_registry)

        monkeypatch.setattr(
            Config, "get_plugin_config", lambda self: ([tmp_path], None)
        )
        with patch("importlib.metadata.entry_points", return_value=[]):
            results = _check_plugins(verbose=True)

        assert len(get_registry().get_hooks()) == hooks_before
        assert set(_command_registry) == cmds_before

        summary = next(r for r in results if r.name == "Plugin: folder")
        assert summary.status == CheckStatus.OK
        assert "1 folder plugin(s)" in summary.message

        res = next(r for r in results if r.name == "Plugin: doc_good_folder (folder)")
        assert res.status == CheckStatus.OK
        assert "1 tool(s) ok" in res.message
        blob = _details_blob(res.details)
        assert "doc_folder_tool:ok" in blob
        assert "hooks(doc_good_folder.hooks):ok(1 registered)" in blob
        assert "commands(doc_good_folder.commands):ok(1 registered)" in blob

    def test_hook_only_folder_plugin_message(self, tmp_path, monkeypatch):
        """A folder plugin with only hooks reports hook module count as OK."""
        pdir = tmp_path / "doc_hook_only"
        self._write(pdir / "__init__.py", "")
        self._write(pdir / "hooks" / "__init__.py", "from .h import register\n")
        self._write(
            pdir / "hooks" / "h.py",
            "from gptme.hooks import HookType, register_hook\n"
            "def register():\n"
            "    register_hook('doc_hook_only_h', HookType.SESSION_START, lambda **kw: None)\n",
        )

        monkeypatch.setattr(
            Config, "get_plugin_config", lambda self: ([tmp_path], None)
        )
        with patch("importlib.metadata.entry_points", return_value=[]):
            results = _check_plugins()

        res = next(r for r in results if r.name == "Plugin: doc_hook_only (folder)")
        assert res.status == CheckStatus.OK
        assert "1 hook module(s) ok" in res.message

    def test_missing_not_dir_and_empty_paths_warn(self, tmp_path, monkeypatch):
        """Missing, non-directory, and empty configured paths report WARNING."""
        missing = tmp_path / "missing_dir"
        file_path = tmp_path / "not_a_dir.txt"
        file_path.write_text("hi", encoding="utf-8")
        empty_dir = tmp_path / "empty_dir"
        empty_dir.mkdir()

        monkeypatch.setattr(
            Config,
            "get_plugin_config",
            lambda self: ([missing, file_path, empty_dir], None),
        )
        with patch("importlib.metadata.entry_points", return_value=[]):
            results = _check_plugins()

        by_name = {r.name: r for r in results}
        assert by_name[f"Plugin path: {missing}"].status == CheckStatus.WARNING
        assert "does not exist" in by_name[f"Plugin path: {missing}"].message.lower()
        assert by_name[f"Plugin path: {file_path}"].status == CheckStatus.WARNING
        assert "not a directory" in by_name[f"Plugin path: {file_path}"].message.lower()
        assert by_name[f"Plugin path: {empty_dir}"].status == CheckStatus.WARNING
        assert (
            "no plugins found" in by_name[f"Plugin path: {empty_dir}"].message.lower()
        )

    def test_broken_folder_tool_import_and_init_report_error(
        self, tmp_path, monkeypatch
    ):
        """Folder plugin tool import errors and bad init() report ERROR."""
        pdir = tmp_path / "doc_bad_tools"
        self._write(pdir / "__init__.py", "")
        self._write(pdir / "tools" / "__init__.py", "")
        self._write(pdir / "tools" / "a_broken.py", "import no_such_mod_xyz_999\n")
        self._write(
            pdir / "tools" / "b_bad_init.py",
            "from gptme.tools.base import ToolSpec\n"
            "def _boom():\n"
            "    raise RuntimeError('init exploded')\n"
            "tool = ToolSpec(name='bad_init_tool', desc='bad', init=_boom)\n",
        )

        monkeypatch.setattr(
            Config, "get_plugin_config", lambda self: ([tmp_path], None)
        )
        with patch("importlib.metadata.entry_points", return_value=[]):
            results = _check_plugins()

        res = next(r for r in results if r.name == "Plugin: doc_bad_tools (folder)")
        assert res.status == CheckStatus.ERROR
        blob = _details_blob(res.details)
        assert "a_broken:error(import ModuleNotFoundError" in blob
        assert "bad_init_tool:error(RuntimeError: init exploded)" in blob

    def test_broken_folder_hooks_and_commands_report_error(self, tmp_path, monkeypatch):
        """Hook/command modules missing register() or raising in register() report ERROR."""
        pdir = tmp_path / "doc_bad_reg"
        self._write(pdir / "__init__.py", "")
        # Hooks directory without __init__.py -> individual modules
        self._write(pdir / "hooks" / "no_reg.py", "X = 1\n")
        self._write(
            pdir / "hooks" / "boom_reg.py",
            "def register():\n    raise ValueError('hook boom')\n",
        )
        self._write(pdir / "commands" / "__init__.py", "from .c import register\n")
        self._write(
            pdir / "commands" / "c.py",
            "def register():\n    raise RuntimeError('cmd boom')\n",
        )

        monkeypatch.setattr(
            Config, "get_plugin_config", lambda self: ([tmp_path], None)
        )
        with patch("importlib.metadata.entry_points", return_value=[]):
            results = _check_plugins()

        res = next(r for r in results if r.name == "Plugin: doc_bad_reg (folder)")
        assert res.status == CheckStatus.ERROR
        blob = _details_blob(res.details)
        assert (
            "hooks(doc_bad_reg.hooks.no_reg):error(missing register() function)" in blob
        )
        assert "hooks(doc_bad_reg.hooks.boom_reg):error(ValueError: hook boom)" in blob
        assert "commands(doc_bad_reg.commands):error(RuntimeError: cmd boom)" in blob

    def test_disabled_folder_plugin_is_skipped_without_import(
        self, tmp_path, monkeypatch
    ):
        """Folder plugins missing from plugins.enabled are SKIPPED without importing."""
        sentinel = tmp_path / "should_not_exist.txt"
        pdir = tmp_path / "doc_disabled_plug"
        self._write(pdir / "__init__.py", "")
        self._write(pdir / "tools" / "__init__.py", "")
        self._write(
            pdir / "tools" / "side_effect.py",
            f"from pathlib import Path\nPath({str(sentinel)!r}).write_text('imported')\n",
        )

        monkeypatch.setattr(
            Config,
            "get_plugin_config",
            lambda self: ([tmp_path], ["some-other-plug"]),
        )
        with patch("importlib.metadata.entry_points", return_value=[]):
            results = _check_plugins()

        assert not sentinel.exists()
        res = next(r for r in results if r.name == "Plugin: doc_disabled_plug (folder)")
        assert res.status == CheckStatus.SKIPPED
        assert "disabled by plugins.enabled" in res.message

    @pytest.mark.parametrize("enabled", ["doc-enabled-plug", "DOC_Enabled_Plug"])
    def test_enabled_matches_folder_name_like_the_runtime(
        self, tmp_path, monkeypatch, enabled
    ):
        """plugins.enabled ignores case and hyphen/underscore differences."""
        pdir = tmp_path / "doc_enabled_plug"
        self._write(pdir / "__init__.py", "")
        self._write(pdir / "tools" / "__init__.py", "")
        monkeypatch.setattr(
            Config, "get_plugin_config", lambda self: ([tmp_path], [enabled])
        )
        with patch("importlib.metadata.entry_points", return_value=[]):
            results = _check_plugins()

        res = next(r for r in results if r.name == "Plugin: doc_enabled_plug (folder)")
        assert res.status == CheckStatus.OK

    @pytest.mark.parametrize("fails", ["import", "init", None])
    def test_tool_modules_do_not_leak_registrations(self, tmp_path, monkeypatch, fails):
        """Hooks and commands registered by a tool module or its init() are rolled back."""
        from gptme.commands.base import _command_registry
        from gptme.hooks.registry import get_registry

        register = (
            "from gptme.commands.base import register_command\n"
            "from gptme.hooks import HookType, register_hook\n"
            "def _register(suffix):\n"
            "    register_command('docleaky' + suffix, lambda ctx: None)\n"
            "    register_hook('docleaky' + suffix, HookType.SESSION_START, lambda *a, **k: None)\n"
        )
        pdir = tmp_path / "doc_leaky_tools"
        self._write(pdir / "__init__.py", "")
        self._write(pdir / "tools" / "__init__.py", "from .t import tool\n")
        self._write(
            pdir / "tools" / "t.py",
            register
            + "_register('import')\n"
            + ("raise RuntimeError('boom')\n" if fails == "import" else "")
            + "from gptme.tools.base import ToolSpec\n"
            "def _init():\n"
            "    _register('init')\n"
            + ("    raise RuntimeError('boom')\n" if fails == "init" else "")
            + "    return tool\n"
            "tool = ToolSpec(name='doc_leaky_tool', desc='x', init=_init)\n",
        )
        monkeypatch.setattr(
            Config, "get_plugin_config", lambda self: ([tmp_path], None)
        )
        registry = get_registry()
        hooks_before = [h.name for h in registry.get_hooks()]
        with patch("importlib.metadata.entry_points", return_value=[]):
            results = _check_plugins()

        res = next(r for r in results if r.name == "Plugin: doc_leaky_tools (folder)")
        assert res.status == (CheckStatus.ERROR if fails else CheckStatus.OK)
        assert get_registry() is registry
        assert [h.name for h in registry.get_hooks()] == hooks_before
        assert not [name for name in _command_registry if name.startswith("docleaky")]

    def test_entrypoint_and_folder_plugins_combined_and_deduped(
        self, tmp_path, monkeypatch
    ):
        """Both entry-point and folder plugins appear; duplicate folder paths dedup."""
        from gptme.plugins.plugin import GptmePlugin

        pdir = tmp_path / "doc_combo_folder"
        self._write(pdir / "__init__.py", "")
        ep = SimpleNamespace(
            name="doc_combo_ep", load=lambda: GptmePlugin(name="doc_combo_ep")
        )

        # Pass both parent dir and direct plugin dir -> should dedup to 1 folder plugin
        monkeypatch.setattr(
            Config, "get_plugin_config", lambda self: ([tmp_path, pdir], None)
        )
        with patch("importlib.metadata.entry_points", return_value=[ep]):
            results = _check_plugins()

        names = [r.name for r in results]
        assert "Plugin: doc_combo_ep" in names
        assert names.count("Plugin: doc_combo_folder (folder)") == 1

    def test_entrypoint_discovery_error_still_checks_folder_plugins(
        self, tmp_path, monkeypatch
    ):
        """An entry_points() failure still validates configured folder plugins."""
        pdir = tmp_path / "doc_after_ep_err"
        self._write(pdir / "__init__.py", "")

        monkeypatch.setattr(
            Config, "get_plugin_config", lambda self: ([tmp_path], None)
        )
        with patch(
            "importlib.metadata.entry_points", side_effect=RuntimeError("ep boom")
        ):
            results = _check_plugins()

        names = {r.name: r.status for r in results}
        assert names["Plugin: discovery"] == CheckStatus.ERROR
        assert names["Plugin: doc_after_ep_err (folder)"] == CheckStatus.OK

    def test_project_plugin_paths_from_cwd_gptme_toml(self, tmp_path, monkeypatch):
        """Standalone doctor (no project in get_config()) reads cwd gptme.toml paths."""
        ws = tmp_path / "ws"
        self._write(ws / "gptme.toml", '[plugins]\npaths = ["plugins"]\n')
        self._write(ws / "plugins" / "doc_project_plugin" / "__init__.py", "")
        monkeypatch.chdir(ws)
        monkeypatch.setattr(
            "gptme.cli.doctor.get_config", lambda: Config(user=UserConfig())
        )
        assert Config(user=UserConfig()).project is None

        with patch("importlib.metadata.entry_points", return_value=[]):
            results = _check_plugins()

        res = next(
            r for r in results if r.name == "Plugin: doc_project_plugin (folder)"
        )
        assert res.status == CheckStatus.OK

    def test_failed_command_import_does_not_leak_registrations(
        self, tmp_path, monkeypatch
    ):
        """A command module that registers at import time and then raises is rolled back."""
        from gptme.commands.base import _command_registry

        pdir = tmp_path / "doc_leaky_cmds"
        self._write(pdir / "__init__.py", "")
        self._write(pdir / "commands" / "__init__.py", "from .c import register\n")
        self._write(
            pdir / "commands" / "c.py",
            "from gptme.commands import register_command\n"
            "register_command('docleakycmd', lambda ctx: None)\n"
            "raise RuntimeError('import boom')\n"
            "def register(): pass\n",
        )
        cmds_before = set(_command_registry)
        monkeypatch.setattr(
            Config, "get_plugin_config", lambda self: ([tmp_path], None)
        )
        with patch("importlib.metadata.entry_points", return_value=[]):
            results = _check_plugins()

        assert set(_command_registry) == cmds_before
        res = next(r for r in results if r.name == "Plugin: doc_leaky_cmds (folder)")
        assert res.status == CheckStatus.ERROR

    def test_same_named_plugins_on_different_paths_warn_about_shadowing(
        self, tmp_path, monkeypatch
    ):
        """Only one same-named package can load; the other is flagged, not validated."""
        a, b = tmp_path / "a", tmp_path / "b"
        self._write(a / "doc_dup_plugin" / "__init__.py", "")
        self._write(b / "doc_dup_plugin" / "__init__.py", "")
        monkeypatch.setattr(Config, "get_plugin_config", lambda self: ([a, b], None))
        with patch("importlib.metadata.entry_points", return_value=[]):
            results = _check_plugins()

        dups = [r for r in results if r.name == "Plugin: doc_dup_plugin (folder)"]
        assert sorted(r.status.value for r in dups) == sorted(
            [CheckStatus.OK.value, CheckStatus.WARNING.value]
        )
        warn = next(r for r in dups if r.status == CheckStatus.WARNING)
        assert "Shadowed" in warn.message

    @pytest.mark.parametrize("src_layout", [False, True])
    @pytest.mark.parametrize("imported_first", [False, True])
    def test_same_named_plugins_validate_the_copy_python_imports(
        self, tmp_path, monkeypatch, src_layout, imported_first
    ):
        """The later path wins a fresh import; an already imported copy stays active."""
        pkg = f"doc_active_{int(src_layout)}{int(imported_first)}"
        roots = {}
        for side in ("a", "b"):
            root = tmp_path / side / pkg
            if src_layout:
                self._write(root / "pyproject.toml", "[project]\nname = 'x'\n")
                root = root / "src" / pkg
            self._write(root / "__init__.py", "")
            roots[side] = root
        active, shadowed = ("a", "b") if imported_first else ("b", "a")
        # Only the active copy has a (broken) hook: checking the other looks healthy.
        self._write(roots[active] / "hooks" / "__init__.py", "")
        self._write(roots[active] / "hooks" / "h.py", "")
        if imported_first:
            monkeypatch.syspath_prepend(str(roots["a"].parent))
            importlib.import_module(pkg)

        paths = [tmp_path / "a", tmp_path / "b"]
        monkeypatch.setattr(Config, "get_plugin_config", lambda self: (paths, None))
        with patch("importlib.metadata.entry_points", return_value=[]):
            results = _check_plugins()

        found = [r for r in results if r.name == f"Plugin: {pkg} (folder)"]
        assert len(found) == 2
        error = next(r for r in found if r.status == CheckStatus.ERROR)
        assert "missing register()" in _details_blob(error.details)
        warning = next(r for r in found if r.status == CheckStatus.WARNING)
        assert f"{tmp_path / shadowed / pkg} is not validated" in warning.message
        assert str(tmp_path / active / pkg) in warning.message


def test_cli_loads_home_dotenv_before_diagnosing(monkeypatch, tmp_path):
    """gptme reads ~/.env, so gptme-doctor must diagnose with it (gptme/gptme#7672)."""
    import gptme.cli.doctor as doctor_module
    from gptme.util import env_file

    # Keep the real loader, but exclude the developer's checkout .env and
    # restore all loaded variables, including ones we do not know to clear.
    original_env = os.environ
    original_values = dict(original_env)
    monkeypatch.setattr(os, "environ", original_values.copy())
    monkeypatch.delenv("GPTME_DOTENV_TEST_EXTRA", raising=False)
    monkeypatch.setattr(
        env_file, "__file__", str(tmp_path / "install/gptme/util/env_file.py")
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    # Would turn the load into a no-op and the test into a false pass.
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    # delenv records the unset state, so teardown also removes the variable
    # the command loads from the file.
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    (tmp_path / ".env").write_text(
        "OPENAI_API_KEY=sk-made-up\nGPTME_DOTENV_TEST_EXTRA=from-home-test\n",
        encoding="utf-8",
    )
    seen: list[str | None] = []

    def fake_doctor(verbose=False, output_json=False, fix=False):
        seen.append(os.environ.get("OPENAI_API_KEY"))
        return 0

    monkeypatch.setattr(doctor_module, "doctor", fake_doctor)
    result = CliRunner().invoke(main, [])

    assert result.exit_code == 0
    assert seen == ["sk-made-up"]
    assert os.environ["GPTME_DOTENV_TEST_EXTRA"] == "from-home-test"
    assert dict(original_env) == original_values
