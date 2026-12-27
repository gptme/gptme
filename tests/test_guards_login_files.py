"""Reading one of gptme's own login files with the shell tool needs a confirmation.

The paths come from the code that writes the files. A new place where gptme
stores a login belongs in ``login_files``.
"""

import os
from pathlib import Path

import pytest

from gptme.tools.shell_validation import is_allowlisted


@pytest.fixture(
    params=["default", "xdg", "linked-xdg", "dotfiles", "dotfiles-xdg", "macos"]
)
def login_files(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> list[Path]:
    from gptme import credentials, dirs
    from gptme.llm import (
        llm_gptme,
        llm_grok_subscription,
        llm_openai_subscription,
    )
    from gptme.server import token_file

    if os.name == "nt":
        pytest.skip("POSIX paths")
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(home)
    for var, name in (("XDG_CONFIG_HOME", "conf"), ("XDG_DATA_HOME", "data")):
        if request.param in ("default", "dotfiles", "macos"):
            monkeypatch.delenv(var, raising=False)
            continue
        folder = tmp_path / name
        if request.param == "linked-xdg":
            (tmp_path / f"real-{name}").mkdir()
            folder.symlink_to(tmp_path / f"real-{name}")
        monkeypatch.setenv(var, str(folder))
    if request.param == "dotfiles-xdg":
        monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    if request.param in ("dotfiles", "dotfiles-xdg"):
        (home / "dotfiles" / "gptme-config").mkdir(parents=True)
        (home / ".config").mkdir()
        (home / ".config" / "gptme").symlink_to(home / "dotfiles" / "gptme-config")
    if request.param == "macos":
        support = home / "Library" / "Application Support"
        for getter in ("user_config_dir", "user_data_dir"):
            monkeypatch.setattr(dirs, getter, lambda app: str(support / app))
    # Read once at import, so point it at this home.
    monkeypatch.setattr(
        llm_gptme, "_TOKEN_DIR", credentials.get_credentials_dir() / "auth"
    )
    files = [
        credentials.get_credentials_dir() / "config.toml",
        credentials.get_credentials_dir() / "config.local.toml",
        credentials.get_credentials_dir() / "config.runtime.toml",
        credentials._get_credentials_path(),
        llm_gptme._get_token_path(),
        llm_grok_subscription._get_token_storage_path(),
        llm_openai_subscription._get_token_storage_path(),
        token_file.get_token_file(),
    ]
    try:
        from gptme.mcp.oauth import token_storage_path
    except ImportError:
        pass  # needs the optional ``mcp`` extra
    else:
        files.append(token_storage_path("server", "https://example.com/mcp"))
    files += [Path(f"{files[0]}{end}") for end in (".orig", ".20261227T000000Z.bak")]
    for file in files:
        assert file.is_relative_to(tmp_path), file
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("synthetic\n")
    return files


def test_reading_a_login_file_asks(login_files: list[Path]) -> None:
    ran = [
        command
        for file in login_files
        for command in (
            f"cat '{file}'",
            f"cat '{file.resolve()}'",
            f"head -n1 '{file}'",
            f"grep -r . '{file.parent}'",
            f"cd '{file.parent}' && cat {file.name}",
        )
        if is_allowlisted(command)
    ]
    assert ran == []


def test_other_gptme_files_do_not_ask(login_files: list[Path]) -> None:
    from gptme.dirs import get_data_dir

    config, data = login_files[0].parent, get_data_dir()
    (data / "notes.md").write_text("notes\n")
    for command in (f"ls '{config}'", f"cat '{data}/notes.md'"):
        assert is_allowlisted(command), command
