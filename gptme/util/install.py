"""Utilities for detecting installation environment and generating install commands."""

import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlsplit, urlunsplit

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


def _uv_tool_requirements() -> list[dict[str, Any]]:
    """What gptme was installed with, from the receipt that `uv tool` keeps."""
    try:
        receipt = tomllib.loads((Path(sys.prefix) / "uv-receipt.toml").read_text())
        requirements = receipt["tool"]["requirements"]
        return [r for r in requirements if isinstance(r["name"], str)]
    except (OSError, ValueError, KeyError, TypeError):
        return []


def _quote(argument: str) -> str:
    """Quote one argument for the shell the user pastes the command into."""
    if os.name != "nt" and any(c in argument for c in '$`"\\!'):
        return shlex.quote(argument)
    return f'"{argument}"'


def _uv_requirement(requirement: dict[str, Any]) -> str:
    """Write a requirement from the receipt the way `uv tool install` takes it."""
    extras = ",".join(sorted(requirement.get("extras", [])))
    extras = f"[{extras}]" if extras else ""
    for key in ("editable", "directory", "path"):
        if key in requirement:
            return f"{requirement[key]}{extras}"
    name = f"{requirement['name']}{extras}"
    if "git" in requirement:
        url = urlsplit(requirement["git"])
        query = dict(parse_qsl(url.query))
        ref = query.get("rev") or query.get("tag") or query.get("branch")
        source = urlunsplit(url._replace(query="", fragment=""))
        subdirectory = query.get("subdirectory")
        return (
            f"{name} @ git+{source}"
            + (f"@{ref}" if ref else "")
            + (f"#subdirectory={subdirectory}" if subdirectory else "")
        )
    if "url" in requirement:
        return f"{name} @ {requirement['url']}"
    return f"{name}{requirement.get('specifier', '')}"


def _uv_install_command(extras: tuple[str, ...]) -> str:
    """`uv tool install` replaces everything, so repeat what is there already."""
    gptme: dict[str, Any] = {"name": "gptme"}
    command = "uv tool install"
    for requirement in _uv_tool_requirements():
        if requirement["name"] == "gptme":
            gptme = requirement
        else:
            option = "--with-editable" if "editable" in requirement else "--with"
            command += f" {option} {_quote(_uv_requirement(requirement))}"
    if "editable" in gptme:
        command += " --editable"
    gptme = {**gptme, "extras": {*extras, *gptme.get("extras", [])}}
    return f"{command} {_quote(_uv_requirement(gptme))}"


def get_extras_install_command(*extras: str) -> str:
    """The command that adds extras such as "server" to this installation of gptme."""
    env = detect_install_environment()
    if env == "uvx":
        return _uv_install_command(extras)
    prefix = {
        "pipx": "pipx inject gptme",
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
