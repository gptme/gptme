"""`gptme-util tools setup browser`: each step only when needed, then a real start."""

import os
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest
from click.testing import CliRunner

from gptme.cli.util import main
from gptme.util import install


@pytest.fixture
def machine(monkeypatch):
    """Record the commands run; the browser starts on the n-th try (0 = never)."""
    state: dict[str, Any] = {"shell": [], "checks": 0, "starts_on": 1, "fail": ()}

    def run(command, *args, **kwargs):
        if isinstance(command, str):
            state["shell"].append(command)
            failed = any(word in command for word in state["fail"])
            return subprocess.CompletedProcess(command, 1 if failed else 0)
        state["checks"] += 1
        started = state["starts_on"] and state["checks"] >= state["starts_on"]
        return subprocess.CompletedProcess(
            command,
            0 if started else 1,
            "",
            "The browser needs system libraries that are not installed (libnss3.so)",
        )

    for name in ("ENGINE", "EXECUTABLE_PATH", "CDP_URL"):
        monkeypatch.delenv(f"GPTME_BROWSER_{name}", raising=False)
    # Only the environment counts here, not the config files of this computer.
    config = SimpleNamespace(get_env=lambda key: os.environ.get(f"GPTME_{key}"))
    monkeypatch.setattr("gptme.config.get_config", lambda: config)
    monkeypatch.setattr(install.subprocess, "run", run)
    monkeypatch.setattr(install, "detect_install_environment", lambda: "venv")
    monkeypatch.setattr(install.sys, "platform", "linux")
    monkeypatch.setattr(install.os, "geteuid", lambda: 1000, raising=False)
    monkeypatch.setattr(install, "get_extras_install_command", lambda *e: "EXTRA")
    libatomic = {"value": "libatomic.so.1"}
    monkeypatch.setattr(
        install.ctypes.util, "find_library", lambda name: libatomic["value"]
    )
    monkeypatch.setattr(install.shutil, "which", lambda name: "/usr/bin/" + name)
    state["libatomic"] = libatomic
    has_playwright = {"value": True}
    real_find_spec = install.importlib.util.find_spec
    monkeypatch.setattr(
        install.importlib.util,
        "find_spec",
        lambda name: (
            (object() if has_playwright["value"] else None)
            if name == "playwright"
            else real_find_spec(name)
        ),
    )
    state["has_playwright"] = has_playwright
    return state


def test_with_playwright_there_only_the_browser_is_downloaded(machine):
    assert install.setup_browser()
    assert len(machine["shell"]) == 1
    assert machine["shell"][0].endswith("-m playwright install chromium-headless-shell")
    assert machine["checks"] == 1


def test_without_playwright_the_extra_comes_first(machine):
    machine["has_playwright"]["value"] = False
    assert install.setup_browser()
    assert machine["shell"][0] == "EXTRA"
    assert "playwright install" in machine["shell"][1]


def test_setup_works_in_a_python_without_playwright():
    """The command installs Playwright, so nothing it imports may need it."""
    code = (
        "import sys; sys.modules['playwright'] = None\n"
        "import importlib.util; find = importlib.util.find_spec\n"
        "importlib.util.find_spec = "
        "lambda n, *a: None if n == 'playwright' else find(n, *a)\n"
        "from gptme.util.install import setup_browser\n"
        "assert setup_browser(dry_run=True)"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr


def test_missing_libraries_are_installed_with_sudo_then_checked_again(machine):
    machine["starts_on"] = 2
    assert install.setup_browser()
    assert machine["shell"][-1].startswith("sudo ")
    assert "install-deps chromium-headless-shell" in machine["shell"][-1]
    assert sys.executable in machine["shell"][-1]
    assert machine["checks"] == 2


def test_without_libatomic_apt_installs_it_before_the_download(machine):
    machine["libatomic"]["value"] = None
    assert install.setup_browser()
    assert machine["shell"][0] == (
        "sudo apt-get update -qq && sudo apt-get install -y libatomic1"
    )
    assert "playwright install" in machine["shell"][1]


def test_a_browser_that_never_starts_shows_why(machine, capsys):
    machine["starts_on"] = 0
    assert not install.setup_browser()
    assert "libnss3.so" in capsys.readouterr().out


def test_a_failed_download_stops_before_the_check(machine):
    machine["fail"] = ("playwright install",)
    assert not install.setup_browser()
    assert machine["checks"] == 0


def test_dry_run_runs_nothing(machine):
    machine["has_playwright"]["value"] = False
    assert install.setup_browser(dry_run=True)
    assert machine["shell"] == [] and machine["checks"] == 0


def test_uvx_from_the_cache_only_prints_the_commands(machine, monkeypatch, capsys):
    monkeypatch.setattr(install, "detect_install_environment", lambda: "uvx")
    monkeypatch.setattr(install, "_runs_from_uv_cache", lambda: True)
    assert not install.setup_browser()
    assert machine["shell"] == []
    assert "uvx --from" in capsys.readouterr().out


def test_cli_exit_code_follows_the_result(machine):
    machine["starts_on"] = 0
    result = CliRunner().invoke(main, ["tools", "setup", "browser"])
    assert result.exit_code == 1
    machine["starts_on"] = 1
    machine["checks"] = 0
    assert CliRunner().invoke(main, ["tools", "setup", "browser"]).exit_code == 0


def test_the_configured_engine_is_downloaded(machine, monkeypatch):
    monkeypatch.setenv("GPTME_BROWSER_ENGINE", "firefox")
    assert install.setup_browser()
    assert machine["shell"][0].endswith("-m playwright install firefox")


@pytest.mark.parametrize(
    ("name", "value"),
    [("EXECUTABLE_PATH", "/usr/bin/chromium"), ("CDP_URL", "http://127.0.0.1:9222")],
)
def test_a_browser_of_your_own_needs_no_download(machine, monkeypatch, name, value):
    monkeypatch.setenv(f"GPTME_BROWSER_{name}", value)
    assert install.setup_browser()
    assert machine["shell"] == []
    assert machine["checks"] == 1


def test_custom_firefox_executable_skips_download_and_uses_firefox_deps(
    machine, monkeypatch
):
    monkeypatch.setenv("GPTME_BROWSER_ENGINE", "/usr/local/bin/camoufox")
    machine["starts_on"] = 2
    assert install.setup_browser()
    assert not any("playwright install " in command for command in machine["shell"])
    assert len(machine["shell"]) == 1
    assert "install-deps firefox" in machine["shell"][0]
    assert machine["checks"] == 2


def test_the_check_starts_the_browser_that_gptme_is_set_to_use(monkeypatch):
    pytest.importorskip("playwright")
    monkeypatch.delenv("GPTME_BROWSER_CDP_URL", raising=False)
    monkeypatch.delenv("BROWSER_CDP_URL", raising=False)
    monkeypatch.setenv("GPTME_BROWSER_EXECUTABLE_PATH", "/missing/browser")
    check = install._browser_starts()
    assert check.returncode != 0
    assert "Custom browser executable not found: /missing/browser" in check.stderr


@pytest.mark.parametrize(
    "message",
    [
        "RuntimeError: Custom browser executable not found: /missing/browser.",
        "connect ECONNREFUSED 127.0.0.1:9222",
        "no start in 120 s",
    ],
)
def test_only_missing_libraries_are_a_reason_for_sudo(
    machine, monkeypatch, capsys, message
):
    monkeypatch.setattr(
        install,
        "_browser_starts",
        lambda: subprocess.CompletedProcess([], 1, "", message),
    )
    assert not install.setup_browser()
    assert not any("install-deps" in command for command in machine["shell"])
    assert message in capsys.readouterr().out
