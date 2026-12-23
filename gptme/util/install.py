"""Utilities for detecting installation environment and generating install commands."""

import os
import shlex
import subprocess
import sys
from pathlib import Path

import tomllib


def detect_install_environment() -> str:
    """
    Detect how gptme is installed.

    Returns:
        Environment type: 'pipx', 'uvx', 'venv', or 'system'
    """
    # Check for pipx
    if os.environ.get("PIPX_HOME") or "pipx/venvs" in sys.prefix:
        return "pipx"

    # Check for uvx (comprehensive cross-platform detection to avoid false positives)
    if (
        "/.uv/" in sys.prefix
        or "\\.uv\\" in sys.prefix
        or "/uv/" in sys.prefix
        or "\\uv\\" in sys.prefix
        or sys.prefix.endswith("/.uv")
        or sys.prefix.endswith("\\.uv")
        or sys.prefix.endswith("/uv")
        or sys.prefix.endswith("\\uv")
        or os.environ.get("UV_HOME")
    ):
        return "uvx"

    # Check for virtualenv
    if sys.prefix != sys.base_prefix:
        return "venv"

    return "system"


def _uv_tool_extras() -> set[str]:
    """The extras gptme was installed with, from the receipt that `uv tool` keeps."""
    try:
        receipt = tomllib.loads((Path(sys.prefix) / "uv-receipt.toml").read_text())
        return {
            extra
            for requirement in receipt["tool"]["requirements"]
            if requirement["name"] == "gptme"
            for extra in requirement.get("extras", [])
        }
    except (OSError, ValueError, KeyError, TypeError):
        return set()


def get_extras_install_command(*extras: str) -> str:
    """The command that adds extras such as "server" to this installation of gptme."""
    env = detect_install_environment()
    if env == "uvx":
        # `uv tool install` replaces the list, so repeat the extras that are there.
        extras = tuple(sorted({*extras, *_uv_tool_extras()}))
    prefix = {
        "pipx": "pipx inject gptme",
        "uvx": "uv tool install",
        "venv": "pip install",
    }.get(env, "pip install --user")
    return f'{prefix} "gptme[{",".join(extras)}]"'


def get_upgrade_command() -> str:
    """The command that upgrades this installation of gptme."""
    return {
        "pipx": "pipx upgrade gptme",
        "uvx": "uv tool upgrade gptme",
        "venv": "pip install --upgrade gptme",
    }.get(detect_install_environment(), "pip install --user --upgrade gptme")


def get_browser_install_command(browser: str = "chromium-headless-shell") -> str:
    """The command that downloads a browser for the Playwright gptme uses.

    It goes through gptme's own Python: after a pipx or uv install, `playwright` is not
    on the PATH, and every version of it needs its own build of the browser.
    """
    command = [sys.executable, "-m", "playwright", "install", browser]
    return subprocess.list2cmdline(command) if os.name == "nt" else shlex.join(command)
