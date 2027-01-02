"""Tests for util/install.py - installation environment detection and command generation."""

import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from gptme.util.install import (
    detect_install_environment,
    get_browser_install_command,
    get_browser_setup_commands,
    get_extras_install_command,
    get_package_install_command,
    get_plugin_install_command,
    get_upgrade_command,
    missing_module_help,
)


@pytest.mark.parametrize(
    ("marker", "environment"),
    [("pipx_metadata.json", "pipx"), ("uv-receipt.toml", "uvx"), (None, "venv")],
)
def test_environment_is_told_by_what_the_installer_left(
    monkeypatch, tmp_path, marker, environment
):
    """Wherever the tools keep their environments, and whatever is exported."""
    monkeypatch.setenv("PIPX_HOME", "/home/me/pipx")
    monkeypatch.setenv("UV_HOME", "/home/me/uv")
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    monkeypatch.setattr(sys, "base_prefix", "/usr")
    if marker:
        (tmp_path / marker).touch()
    assert detect_install_environment() == environment


def test_a_python_from_uv_is_not_an_installed_tool(monkeypatch, tmp_path):
    """`uv python install` keeps Pythons under .../uv/python; gptme can be in one."""
    prefix = str(tmp_path / "uv" / "python" / "cpython-3.12")
    monkeypatch.setattr(sys, "prefix", prefix)
    monkeypatch.setattr(sys, "base_prefix", prefix)
    assert detect_install_environment() == "system"


@pytest.mark.parametrize("folder", ["archive-viewer/.venv", "archive-v2/.venv"])
def test_a_project_named_like_uvs_cache_is_not_uvx(monkeypatch, tmp_path, folder):
    monkeypatch.setattr(sys, "prefix", str(tmp_path / folder))
    monkeypatch.setattr(sys, "base_prefix", "/usr")
    assert detect_install_environment() == "venv"


@pytest.fixture
def run_with_uvx(monkeypatch, tmp_path):
    """Pretend that gptme was started with uvx, from uv's cache."""
    (tmp_path / "CACHEDIR.TAG").touch()
    prefix = tmp_path / "archive-v0" / "t1SHSaYywpxfisTy"
    monkeypatch.setattr(sys, "prefix", str(prefix))


@pytest.fixture
def installed_with(monkeypatch, tmp_path):
    """Pretend that gptme was installed with pipx, uv, pip in a venv, or pip."""

    def _installed_with(method: str, extras: str = "") -> None:
        prefix = tmp_path / {"pipx": "pipx/venvs/gptme", "uv": "uv/tools/gptme"}.get(
            method, "somewhere"
        )
        prefix.mkdir(parents=True)
        if method == "pipx":
            (prefix / "pipx_metadata.json").touch()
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
        ("pipx", 'pipx inject --force gptme "gptme[server]"', "pipx upgrade gptme"),
        ("uv", 'uv tool install "gptme[server]"', "uv tool upgrade gptme"),
        (
            "venv",
            '/its/python -m pip install "gptme[server]"',
            "/its/python -m pip install --upgrade gptme",
        ),
        (
            "pip --user",
            '/its/python -m pip install --user "gptme[server]"',
            "/its/python -m pip install --user --upgrade gptme",
        ),
    ],
)
def test_commands_fit_how_gptme_was_installed(
    installed_with, monkeypatch, method, add_server, upgrade
):
    installed_with(method)
    monkeypatch.setattr(sys, "executable", "/its/python")
    monkeypatch.setattr("importlib.util.find_spec", lambda _: object())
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


@pytest.mark.parametrize("receipt", ["not toml", "[tool]\n", "tool = 1\n"])
def test_unreadable_uv_receipt_is_no_obstacle(installed_with, receipt):
    installed_with("uv")
    (Path(sys.prefix) / "uv-receipt.toml").write_text(receipt)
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


@pytest.mark.parametrize("method", ["venv", "pip --user"])
def test_a_python_without_pip_gets_a_uv_command(installed_with, monkeypatch, method):
    """Without --user, which `uv pip install` refuses."""
    installed_with(method)
    monkeypatch.setattr(sys, "executable", "/its/python")
    monkeypatch.setattr("importlib.util.find_spec", lambda _: None)
    assert (
        get_extras_install_command("server")
        == 'uv pip install --python /its/python "gptme[server]"'
    )
    assert (
        get_upgrade_command() == "uv pip install --python /its/python --upgrade gptme"
    )


@pytest.mark.parametrize(
    ("specifier", "command"),
    [
        ("==0.39.0", 'uv tool install --upgrade --with "rich" "gptme[server]"'),
        ("<0.40", 'uv tool install --upgrade --with "rich" "gptme[server]"'),
        (">=0.39", "uv tool upgrade gptme"),
    ],
)
def test_upgrade_with_uv_gets_past_a_pinned_version(installed_with, specifier, command):
    """`uv tool upgrade` keeps the pin and says "Nothing to upgrade"."""
    installed_with("uv")
    (Path(sys.prefix) / "uv-receipt.toml").write_text(
        '[tool]\nrequirements = [{ name = "gptme", extras = ["server"], '
        f'specifier = "{specifier}" }}, {{ name = "rich" }}]\n'
    )
    assert get_upgrade_command() == command


def test_commands_when_run_with_uvx(run_with_uvx, monkeypatch):
    """uvx runs from uv's cache: there is no installed tool to upgrade or add to."""
    monkeypatch.setattr("gptme.info.get_complete_extras", list)
    assert get_upgrade_command() == "uvx gptme@latest"
    assert get_extras_install_command("server") == 'uvx --from "gptme[server]" gptme'
    # The download must not go through this Python: it never gets Playwright.
    download, note, start = get_browser_setup_commands().split("\n")
    assert download == (
        'uvx --from "gptme[browser]" python -m playwright install chromium-headless-shell'
    )
    # zsh would hand a comment after the command to gptme, as a message.
    assert note.startswith("#")
    assert start == 'uvx --from "gptme[browser]" gptme'


def test_uvx_commands_keep_the_extras_in_use(run_with_uvx, monkeypatch):
    """`uvx --from` starts from nothing: an extra that isn't named is gone."""
    monkeypatch.setattr("gptme.info.get_complete_extras", lambda: ["server", "tui"])
    assert (
        get_extras_install_command("browser")
        == 'uvx --from "gptme[browser,server,tui]" gptme'
    )
    assert get_upgrade_command() == 'uvx --from "gptme[server,tui]@latest" gptme'


def test_browser_setup_after_an_install(installed_with):
    """The extra goes into the installed gptme, and its Python downloads the browser."""
    installed_with("pipx")
    assert get_browser_setup_commands("chromium").split("\n") == [
        'pipx inject --force gptme "gptme[browser]"',
        get_browser_install_command("chromium"),
    ]


@pytest.mark.parametrize("wrong", ["extras = [1]", "extras = 1", "git = 1"])
def test_unexpected_types_in_the_uv_receipt(installed_with, wrong):
    """The hint is built while another error is reported, and must not hide it."""
    installed_with("uv")
    (Path(sys.prefix) / "uv-receipt.toml").write_text(
        f'[tool]\nrequirements = [{{ name = "gptme", {wrong} }}]\n'
    )
    assert get_extras_install_command("server") == 'uv tool install "gptme[server]"'
    assert get_upgrade_command() == "uv tool upgrade gptme"


@pytest.mark.parametrize(
    ("method", "command"),
    [
        ("pipx", 'pipx inject --force --editable gptme "{plugin}"'),
        ("uv", 'uv tool install --with-editable "{plugin}" "gptme[browser]"'),
        ("venv", '/its/python -m pip install -e "{plugin}"'),
        ("pip --user", '/its/python -m pip install --user -e "{plugin}"'),
    ],
)
def test_a_plugin_goes_next_to_gptme(installed_with, monkeypatch, method, command):
    installed_with(method, extras='"browser"')
    monkeypatch.setattr(sys, "executable", "/its/python")
    monkeypatch.setattr("importlib.util.find_spec", lambda _: object())
    plugin = Path("/my plugins/plug")
    assert get_plugin_install_command(plugin) == command.format(plugin=plugin)


@pytest.mark.parametrize(
    ("receipt", "extras"),
    [
        ('editable = "/src/plug"', ""),
        ('directory = "/src/plug"', ""),
        ('editable = "/src/other/../plug"', ""),
        # uv replaces everything, so an extra that isn't named is gone.
        ('extras = ["b", "a"], editable = "/src/plug"', "[a,b]"),
    ],
)
def test_a_plugin_that_is_there_is_named_once(monkeypatch, tmp_path, receipt, extras):
    (tmp_path / "uv-receipt.toml").write_text(
        '[tool]\nrequirements = [{ name = "gptme" }, { name = "tomli" },'
        f' {{ name = "plug", {receipt} }}]\n'
    )
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    plugin = Path("/src/plug")
    assert get_plugin_install_command(plugin) == (
        f'uv tool install --with "tomli" --with-editable "{plugin}{extras}" "gptme"'
    )


def test_a_plugin_with_uvx_comes_with_the_start_command(run_with_uvx, monkeypatch):
    monkeypatch.setattr("gptme.info.get_complete_extras", lambda: ["browser"])
    plugin = Path("/src/plug")
    command = f'uvx --with-editable "{plugin}" --from "gptme[browser]" gptme'
    note, start = get_plugin_install_command(plugin).split("\n")
    assert note.startswith("#")
    assert start == command


@pytest.mark.skipif(sys.platform == "win32", reason="links need extra rights there")
def test_a_loop_of_links_in_the_receipt_is_no_obstacle(monkeypatch, tmp_path):
    loop = tmp_path / "loop"
    loop.symlink_to(loop)
    (tmp_path / "uv-receipt.toml").write_text(
        '[tool]\nrequirements = [{ name = "gptme" },'
        f' {{ name = "other", editable = "{loop}" }}]\n'
    )
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    plugin = Path("/src/plug")
    assert get_plugin_install_command(plugin) == (
        f'uv tool install --with-editable "{loop}" --with-editable "{plugin}" "gptme"'
    )


def test_the_old_names_still_work_for_plugins(installed_with):
    from gptme import plugins

    installed_with("pipx")
    plugin = Path("/src/plug")
    command = get_plugin_install_command(plugin)
    assert plugins.detect_install_environment() == "pipx"
    assert plugins.get_install_instructions(plugin) == command
    assert plugins.get_install_instructions(plugin, "venv") == command


@pytest.mark.parametrize(
    ("method", "command"),
    [
        ("pipx", 'pipx inject gptme "pandas"'),
        ("uv", 'uv tool install --with "pandas" "gptme[browser]"'),
    ],
)
def test_a_package_goes_next_to_gptme(installed_with, method, command):
    installed_with(method, extras='"browser"')
    assert get_package_install_command("pandas") == command


def test_a_package_with_uvx_comes_with_the_start_command(run_with_uvx, monkeypatch):
    monkeypatch.setattr("gptme.info.get_complete_extras", lambda: ["browser"])
    note, start = get_package_install_command("pandas").split("\n")
    assert note.startswith("#")
    assert start == 'uvx --with "pandas" --from "gptme[browser]" gptme'


def test_a_missing_module_says_how_to_add_it(installed_with, tmp_path, monkeypatch):
    installed_with("pipx")
    error = ModuleNotFoundError("No module named 'nosuch'", name="nosuch.part")
    command = 'pipx inject gptme "nosuch"'
    text = missing_module_help(error, tmp_path / "tool.py")
    assert "a Python of its own" in text
    assert text.endswith(f"\n{command}")

    # The tool is named like the package it needs, or a folder without Python is.
    (tmp_path / "nosuch.py").touch()
    assert command in missing_module_help(error, tmp_path / "nosuch.py")
    (tmp_path / "docker").mkdir()
    (tmp_path / "docker" / "Dockerfile").touch()
    docker = ModuleNotFoundError("No module named 'docker'", name="docker")
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    monkeypatch.delitem(sys.modules, "docker", raising=False)
    assert "PYTHONPATH" not in missing_module_help(docker, tmp_path / "tool.py")


def test_a_package_with_another_name_gets_the_right_command(
    installed_with, tmp_path, monkeypatch
):
    """`docx` on PyPI is a different package from the one `import docx` needs."""
    installed_with("pipx")
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    monkeypatch.delitem(sys.modules, "docx", raising=False)
    error = ModuleNotFoundError("No module named 'docx'", name="docx")
    text = missing_module_help(error, tmp_path / "tool.py")
    assert text.endswith('\npipx inject gptme "python-docx"')


@pytest.mark.parametrize("name", ["google", "google.cloud"])
def test_google_gets_no_ready_command(installed_with, tmp_path, monkeypatch, name):
    """Many packages share that name, and protobuf alone makes it importable."""
    installed_with("pipx")
    monkeypatch.setitem(sys.modules, "google", ModuleType("google"))
    error = ModuleNotFoundError(f"No module named '{name}'", name=name)
    text = missing_module_help(error, tmp_path / "tool.py")
    assert f"the package that has {name} " in text
    assert text.endswith('\npipx inject gptme "<package>"')


@pytest.mark.parametrize("own_code", ["nosuch.py", "nosuch/__init__.py"])
def test_the_tools_own_second_file_is_not_on_pypi(tmp_path, own_code):
    (tmp_path / own_code).parent.mkdir(exist_ok=True)
    (tmp_path / own_code).touch()
    error = ModuleNotFoundError("No module named 'nosuch'", name="nosuch")
    text = missing_module_help(error, tmp_path / "tool.py")
    assert f'Add "{tmp_path}" to PYTHONPATH' in text
    assert "install" not in text.replace(str(tmp_path), "")


def test_pip_shares_its_python(installed_with, tmp_path):
    installed_with("pip in a venv")
    error = ModuleNotFoundError("No module named 'nosuch'", name="nosuch")
    text = missing_module_help(error)
    assert "of its own" not in text
    assert sys.executable in text


@pytest.mark.parametrize(
    "error",
    [
        ModuleNotFoundError("No module named 'gptme.nosuch'", name="gptme.nosuch"),
        ModuleNotFoundError("raised by hand"),
        ImportError("cannot import name 'x' from 'json'", name="json"),
        ValueError("something else"),
    ],
)
def test_other_errors_get_no_install_command(tmp_path, error):
    assert missing_module_help(error, tmp_path) == ""
