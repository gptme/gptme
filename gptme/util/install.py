"""Utilities for detecting installation environment and generating install commands."""

import ctypes.util
import importlib.util
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlsplit, urlunsplit

import tomllib

# On a line of its own: zsh hands a comment after a command to that command, and gptme
# would take it as the first message.
_START_NOTE = "# From now on, start gptme like this:"


def detect_install_environment() -> str:
    """
    Detect how gptme is installed.

    pipx and uv each leave a file in the environments they make. Variables such as
    PIPX_HOME or a "uv" in the path only say that the tool is used on this computer.

    Returns:
        Environment type: 'pipx', 'uvx' (also for `uv tool install`), 'venv', or 'system'
    """
    prefix = Path(sys.prefix)
    if (prefix / "pipx_metadata.json").exists():
        return "pipx"
    if (prefix / "uv-receipt.toml").exists() or _runs_from_uv_cache():
        return "uvx"
    if sys.prefix != sys.base_prefix:
        return "venv"
    return "system"


def _runs_from_uv_cache() -> bool:
    """Whether gptme was started with `uvx`, so there is no installed tool to change."""
    # uv marks its cache with CACHEDIR.TAG and keeps each environment in archive-v0/<id>.
    archive = Path(sys.prefix).parent
    return (
        archive.name.startswith("archive-v")
        and (archive.parent / "CACHEDIR.TAG").exists()
    )


def _uvx_package(*extras: str) -> str:
    """gptme for `uvx --from`, which starts from nothing: repeat the extras in use."""
    from ..info import get_complete_extras

    names = sorted({*extras, *get_complete_extras()})
    return f"gptme[{','.join(names)}]" if names else "gptme"


def _uv_tool_requirements() -> list[dict[str, Any]]:
    """What gptme was installed with, from the receipt that `uv tool` keeps."""
    try:
        receipt = tomllib.loads(
            (Path(sys.prefix) / "uv-receipt.toml").read_text(encoding="utf-8")
        )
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


def _is_folder(requirement: dict[str, Any], folder: Path) -> bool:
    """Whether a requirement from the receipt was installed from this folder."""
    source = requirement.get("editable") or requirement.get("directory")
    # Unlike Path.resolve(), realpath doesn't raise on a loop of links.
    return source is not None and os.path.realpath(source) == os.path.realpath(folder)


def _uv_install_command(
    extras: tuple[str, ...] = (), upgrade: bool = False, plugin: Path | None = None
) -> str:
    """`uv tool install` replaces everything, so repeat what is there already.

    With ``upgrade``, a pinned version of gptme is the one thing left out.
    ``plugin`` is a folder to install next to gptme.
    """
    gptme: dict[str, Any] = {"name": "gptme"}
    plugin_extras: set[str] = set()
    command = "uv tool install" + (" --upgrade" if upgrade else "")
    for requirement in _uv_tool_requirements():
        if requirement["name"] == "gptme":
            gptme = requirement
        elif plugin and _is_folder(requirement, plugin):
            plugin_extras.update(requirement.get("extras", []))  # added below
        else:
            option = "--with-editable" if "editable" in requirement else "--with"
            command += f" {option} {_quote(_uv_requirement(requirement))}"
    if plugin:
        folder = {"editable": plugin, "extras": plugin_extras}
        command += f" --with-editable {_quote(_uv_requirement(folder))}"
    if "editable" in gptme:
        command += " --editable"
    gptme = {**gptme, "extras": {*extras, *gptme.get("extras", [])}}
    if upgrade:
        gptme.pop("specifier", None)
    return f"{command} {_quote(_uv_requirement(gptme))}"


def _pip_install_command(env: str) -> str:
    """Install into the Python that runs gptme, not into the first pip on the PATH."""
    if importlib.util.find_spec("pip") is None:  # uv makes venvs without pip
        # No --user here: uv refuses it.
        return _shell_join(["uv", "pip", "install", "--python", sys.executable])
    user = [] if env == "venv" else ["--user"]
    return _shell_join([sys.executable, "-m", "pip", "install", *user])


def get_extras_install_command(*extras: str) -> str:
    """The command that adds extras such as "server" to this installation of gptme."""
    package = f'"gptme[{",".join(extras)}]"'
    env = detect_install_environment()
    if env == "uvx":
        if _runs_from_uv_cache():
            return f'uvx --from "{_uvx_package(*extras)}" gptme'
        try:
            return _uv_install_command(extras)
        except (TypeError, ValueError, AttributeError):  # a receipt we can't read
            return f"uv tool install {package}"
    if env == "pipx":
        # Without --force, some versions of pipx (1.7) skip a package that is there.
        return f"pipx inject --force gptme {package}"
    return f"{_pip_install_command(env)} {package}"


def get_plugin_install_command(plugin: Path) -> str:
    """The command that installs a plugin's folder next to this installation of gptme.

    With `uvx` there is a line before it that says to start gptme like this.
    """
    folder = _quote(str(plugin))
    env = detect_install_environment()
    if env == "uvx":
        if _runs_from_uv_cache():
            # Nothing to install into: the plugin comes with the command that starts gptme.
            command = f'uvx --with-editable {folder} --from "{_uvx_package()}" gptme'
            return f"{_START_NOTE}\n{command}"
        try:
            return _uv_install_command(plugin=plugin)
        except (TypeError, ValueError, AttributeError):  # a receipt we can't read
            return f'uv tool install --with-editable {folder} "gptme"'
    if env == "pipx":
        return f"pipx inject --force --editable gptme {folder}"
    return f"{_pip_install_command(env)} -e {folder}"


def _is_pinned(requirement: dict[str, Any]) -> bool:
    """Whether the version asked for at install time keeps `uv tool upgrade` back."""
    specifier = str(requirement.get("specifier", ""))
    return any(operator in specifier for operator in ("==", "~=", "<"))


def get_upgrade_command() -> str:
    """The command that upgrades this installation of gptme."""
    env = detect_install_environment()
    if env == "uvx":
        if _runs_from_uv_cache():
            package = _uvx_package()
            if package == "gptme":
                return "uvx gptme@latest"
            return f'uvx --from "{package}@latest" gptme'
        try:
            if any(
                r["name"] == "gptme" and _is_pinned(r) for r in _uv_tool_requirements()
            ):
                return _uv_install_command((), upgrade=True)
        except (TypeError, ValueError, AttributeError):  # a receipt we can't read
            pass
        return "uv tool upgrade gptme"
    if env == "pipx":
        return "pipx upgrade gptme"
    return f"{_pip_install_command(env)} --upgrade gptme"


def _shell_join(command: list[str]) -> str:
    return subprocess.list2cmdline(command) if os.name == "nt" else shlex.join(command)


def get_browser_install_command(browser: str = "chromium-headless-shell") -> str:
    """The command that downloads a browser for the Playwright gptme uses.

    It goes through gptme's own Python: after a pipx or uv install, `playwright` is not
    on the PATH, and every version of it needs its own build of the browser.
    """
    return _shell_join([sys.executable, "-m", "playwright", "install", browser])


def get_browser_deps_command(browser: str = "chromium-headless-shell") -> str:
    """The command that installs a browser's system libraries (Debian and Ubuntu)."""
    return _shell_join([sys.executable, "-m", "playwright", "install-deps", browser])


def get_browser_setup_commands(browser: str = "chromium-headless-shell") -> str:
    """The commands, one a line, that add the browser extra and download a browser."""
    extra = get_extras_install_command("browser")
    if detect_install_environment() == "uvx" and _runs_from_uv_cache():
        # Nothing to install into: the extra comes with the command that starts gptme,
        # and this Python never gets Playwright, so the download needs its own uvx.
        return (
            'uvx --from "gptme[browser]" python -m playwright install '
            f"{browser}\n{_START_NOTE}\n{extra}"
        )
    return f"{extra}\n{get_browser_install_command(browser)}"


_BROWSER_CHECK = (
    "from playwright.sync_api import sync_playwright\n"
    "with sync_playwright() as p:\n"
    "    p.{engine}.launch().close()\n"
)


def _run(command: str, dry_run: bool) -> bool:
    print(f"$ {command}", flush=True)
    return dry_run or subprocess.run(command, shell=True, check=False).returncode == 0


def _browser_starts(engine: str) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, "-c", _BROWSER_CHECK.format(engine=engine)]
    try:
        return subprocess.run(
            command, capture_output=True, text=True, timeout=120, check=False
        )
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(command, 1, "", "no start in 120 s")


def setup_browser(dry_run: bool = False) -> bool:
    """Make the full browser tool work: the extra, the browser, the system libraries.

    Each step runs only when it is needed, and the browser is started at the end
    to show that it works. Returns whether it does.
    """
    from ..config import get_config

    engine = (get_config().get_env("BROWSER_ENGINE") or "").strip().lower()
    engine = "firefox" if engine == "firefox" else "chromium"
    browser = "firefox" if engine == "firefox" else "chromium-headless-shell"
    if detect_install_environment() == "uvx" and _runs_from_uv_cache():
        print("gptme runs from uvx, so there is nothing to install into. Instead:")
        print(get_browser_setup_commands(browser))
        return False
    if importlib.util.find_spec("playwright") is None and not _run(
        get_extras_install_command("browser"), dry_run
    ):
        return False
    sudo = "" if os.name == "nt" or os.geteuid() == 0 else "sudo "
    if (
        sys.platform.startswith("linux")
        and ctypes.util.find_library("atomic") is None
        and shutil.which("apt-get")
        # Playwright's own driver needs it; slim images such as Debian's lack it.
        and not _run(
            f"{sudo}apt-get update -qq && {sudo}apt-get install -y libatomic1", dry_run
        )
    ):
        return False
    if not _run(get_browser_install_command(browser), dry_run):
        return False
    if dry_run:
        return True
    check = _browser_starts(engine)
    if check.returncode != 0 and sys.platform.startswith("linux"):
        # Most often the system libraries the browser needs are missing.
        deps = _shell_join(
            [sys.executable, "-m", "playwright", "install-deps", browser]
        )
        if _run(sudo + deps, dry_run):
            check = _browser_starts(engine)
    if check.returncode != 0:
        lines = (check.stderr or check.stdout).strip().splitlines()
        print("The browser does not start:", *lines[-5:], sep="\n  ")
        return False
    print("The browser works: gptme can now click, fill in forms and take screenshots.")
    return True
