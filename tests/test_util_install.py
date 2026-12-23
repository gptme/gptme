"""Tests for util/install.py - installation environment detection and command generation."""

import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from gptme.util.install import (
    detect_install_environment,
    get_browser_install_command,
    get_extras_install_command,
    get_upgrade_command,
)


class TestDetectInstallEnvironment:
    """Tests for detect_install_environment()."""

    def test_pipx_via_env_var(self, monkeypatch):
        """PIPX_HOME env var indicates pipx installation."""
        monkeypatch.setenv("PIPX_HOME", "/home/user/.local/pipx")
        monkeypatch.delenv("UV_HOME", raising=False)
        assert detect_install_environment() == "pipx"

    def test_pipx_via_prefix(self, monkeypatch):
        """sys.prefix containing 'pipx/venvs' indicates pipx installation."""
        monkeypatch.delenv("PIPX_HOME", raising=False)
        monkeypatch.delenv("UV_HOME", raising=False)
        with (
            patch.object(sys, "prefix", "/home/user/.local/pipx/venvs/gptme"),
            patch.object(sys, "base_prefix", "/usr"),
        ):
            assert detect_install_environment() == "pipx"

    def test_uvx_via_env_var(self, monkeypatch):
        """UV_HOME env var indicates uvx installation."""
        monkeypatch.delenv("PIPX_HOME", raising=False)
        monkeypatch.setenv("UV_HOME", "/home/user/.uv")
        with (
            patch.object(sys, "prefix", "/home/user/other"),
            patch.object(sys, "base_prefix", "/usr"),
        ):
            assert detect_install_environment() == "uvx"

    def test_uvx_via_prefix_dotslash(self, monkeypatch):
        """sys.prefix containing '/.uv/' indicates uvx installation."""
        monkeypatch.delenv("PIPX_HOME", raising=False)
        monkeypatch.delenv("UV_HOME", raising=False)
        with (
            patch.object(sys, "prefix", "/home/user/.uv/python/cpython-3.12/lib"),
            patch.object(sys, "base_prefix", "/usr"),
        ):
            assert detect_install_environment() == "uvx"

    def test_uvx_via_prefix_slash_uv(self, monkeypatch):
        """sys.prefix containing '/uv/' indicates uvx installation."""
        monkeypatch.delenv("PIPX_HOME", raising=False)
        monkeypatch.delenv("UV_HOME", raising=False)
        with (
            patch.object(sys, "prefix", "/home/user/.local/uv/envs/gptme"),
            patch.object(sys, "base_prefix", "/usr"),
        ):
            assert detect_install_environment() == "uvx"

    def test_venv_via_prefix(self, monkeypatch):
        """Different sys.prefix vs base_prefix indicates venv installation."""
        monkeypatch.delenv("PIPX_HOME", raising=False)
        monkeypatch.delenv("UV_HOME", raising=False)
        with (
            patch.object(sys, "prefix", "/home/user/myproject/.venv"),
            patch.object(sys, "base_prefix", "/usr"),
        ):
            assert detect_install_environment() == "venv"

    def test_system_when_prefix_equals_base_prefix(self, monkeypatch):
        """Same sys.prefix and base_prefix indicates system installation."""
        monkeypatch.delenv("PIPX_HOME", raising=False)
        monkeypatch.delenv("UV_HOME", raising=False)
        with (
            patch.object(sys, "prefix", "/usr"),
            patch.object(sys, "base_prefix", "/usr"),
        ):
            assert detect_install_environment() == "system"

    def test_pipx_takes_precedence_over_uv(self, monkeypatch):
        """PIPX_HOME takes precedence when both are set."""
        monkeypatch.setenv("PIPX_HOME", "/home/user/.local/pipx")
        monkeypatch.setenv("UV_HOME", "/home/user/.uv")
        assert detect_install_environment() == "pipx"

    def test_return_type_is_string(self, monkeypatch):
        """Return value is always a string."""
        monkeypatch.delenv("PIPX_HOME", raising=False)
        monkeypatch.delenv("UV_HOME", raising=False)
        result = detect_install_environment()
        assert isinstance(result, str)

    def test_return_value_in_valid_set(self, monkeypatch):
        """Return value is always one of the known environment types."""
        monkeypatch.delenv("PIPX_HOME", raising=False)
        monkeypatch.delenv("UV_HOME", raising=False)
        result = detect_install_environment()
        assert result in {"pipx", "uvx", "venv", "system"}


@pytest.fixture
def installed_with(monkeypatch, tmp_path):
    """Pretend that gptme was installed with pipx, uv, pip in a venv, or pip."""

    def _installed_with(method: str, extras: str = "") -> None:
        monkeypatch.delenv("PIPX_HOME", raising=False)
        monkeypatch.delenv("UV_HOME", raising=False)
        prefix = tmp_path / {"pipx": "pipx/venvs/gptme", "uv": "uv/tools/gptme"}.get(
            method, "somewhere"
        )
        prefix.mkdir(parents=True)
        if method == "uv":
            requirement = f'{{ name = "gptme", extras = [{extras}] }}'
            (prefix / "uv-receipt.toml").write_text(
                f"[tool]\nrequirements = [{requirement}]\n"
            )
        monkeypatch.setattr(sys, "prefix", str(prefix))
        base = str(prefix) if method == "pip --user" else "/usr"
        monkeypatch.setattr(sys, "base_prefix", base)

    return _installed_with


@pytest.mark.parametrize(
    ("method", "add_server", "upgrade"),
    [
        ("pipx", 'pipx inject gptme "gptme[server]"', "pipx upgrade gptme"),
        ("uv", 'uv tool install "gptme[server]"', "uv tool upgrade gptme"),
        ("venv", 'pip install "gptme[server]"', "pip install --upgrade gptme"),
        (
            "pip --user",
            'pip install --user "gptme[server]"',
            "pip install --user --upgrade gptme",
        ),
    ],
)
def test_commands_fit_how_gptme_was_installed(
    installed_with, method, add_server, upgrade
):
    installed_with(method)
    assert get_extras_install_command("server") == add_server
    assert get_upgrade_command() == upgrade


def test_adding_an_extra_with_uv_keeps_the_others(installed_with):
    """`uv tool install "gptme[server]"` alone would remove the browser extra."""
    installed_with("uv", extras='"browser", "server"')
    command = 'uv tool install "gptme[acp,browser,server,tui]"'
    assert get_extras_install_command("tui", "acp") == command


# Receipts as written by uv 0.13.7.
@pytest.mark.parametrize(
    ("requirements", "arguments"),
    [
        ('{ name = "gptme", specifier = "==0.39.0" }', '"gptme[server]==0.39.0"'),
        (
            '{ name = "gptme", extras = ["browser"], editable = "/src/gptme" }',
            '--editable "/src/gptme[browser,server]"',
        ),
        ('{ name = "gptme", directory = "/src/gptme" }', '"/src/gptme[server]"'),
        (
            '{ name = "gptme", git = "https://github.com/gptme/gptme" }',
            '"gptme[server] @ git+https://github.com/gptme/gptme"',
        ),
        (
            '{ name = "gptme", git = "https://github.com/gptme/gptme?rev=master" }',
            '"gptme[server] @ git+https://github.com/gptme/gptme@master"',
        ),
        (
            '{ name = "gptme" }, { name = "tomli", specifier = ">=2" },'
            ' { name = "gptme-plug", editable = "/src/plug" }',
            '--with "tomli>=2" --with-editable "/src/plug" "gptme[server]"',
        ),
    ],
)
def test_adding_an_extra_with_uv_keeps_the_source(
    installed_with, requirements, arguments
):
    """A checkout, a pinned version or a plugin must survive following the hint."""
    installed_with("uv")
    receipt = Path(sys.prefix) / "uv-receipt.toml"
    receipt.write_text(f"[tool]\nrequirements = [{requirements}]\n")
    assert get_extras_install_command("server") == f"uv tool install {arguments}"


@pytest.mark.skipif(sys.platform == "win32", reason="quoting for POSIX shells")
def test_uv_hint_survives_the_shell(installed_with):
    """The shell must hand uv the paths as they are, not expand them."""
    installed_with("uv")
    (Path(sys.prefix) / "uv-receipt.toml").write_text(
        "[tool]\nrequirements = ["
        "{ name = 'gptme', editable = '/src/$work/`id`/gptme' },"
        " { name = 'plug', directory = '/src/$HOME/plug' }]\n"
    )
    command = get_extras_install_command("server").replace("uv tool install", "")
    printed = subprocess.run(
        ["sh", "-c", f"printf '%s\\n' {command}"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert printed.stdout.splitlines() == [
        "--with",
        "/src/$HOME/plug",
        "--editable",
        "/src/$work/`id`/gptme[server]",
    ]


@pytest.mark.parametrize("receipt", [None, "not toml", "[tool]\n", "tool = 1\n"])
def test_unreadable_uv_receipt_is_no_obstacle(installed_with, receipt):
    installed_with("uv")
    path = Path(sys.prefix) / "uv-receipt.toml"
    path.unlink() if receipt is None else path.write_text(receipt)
    assert get_extras_install_command("server") == 'uv tool install "gptme[server]"'


def test_browser_is_installed_through_gptmes_own_python(monkeypatch):
    monkeypatch.setattr(sys, "executable", "/home/a b/bin/python")
    install = "-m playwright install"
    quote = '"' if sys.platform == "win32" else "'"
    python = f"{quote}/home/a b/bin/python{quote}"
    assert (
        get_browser_install_command() == f"{python} {install} chromium-headless-shell"
    )
    assert get_browser_install_command("firefox") == f"{python} {install} firefox"
