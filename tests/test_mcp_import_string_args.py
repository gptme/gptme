"""Imported MCP configs that write ``args`` as a string instead of an array."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from gptme.mcp import imports
from gptme.mcp.imports import IMPORT_ENV_VAR, discover_servers


@pytest.fixture(autouse=True)
def isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setenv("APPDATA", str(home / "AppData"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    for var in (
        "CLAUDE_CONFIG_DIR",
        "CLAUDE_CODE_PLUGIN_CACHE_DIR",
        "CODEX_HOME",
        IMPORT_ENV_VAR,
    ):
        monkeypatch.delenv(var, raising=False)
    imports._file_cache.clear()
    imports._loaded_from_import.clear()
    imports._scrub_registry.clear()
    yield home
    imports._loaded_from_import.clear()
    imports._scrub_registry.clear()


def test_codex_string_args_are_kept_as_one_argument(
    isolated_home: Path, caplog: pytest.LogCaptureFixture
):
    """Hand-edited Codex ``args = "-y"`` must import as ``["-y"]``, not drop."""
    path = isolated_home / ".codex" / "config.toml"
    path.parent.mkdir(parents=True)
    path.write_text(
        """
[mcp_servers.stdio]
command = "npx"
args = "-y"
"""
    )
    with caplog.at_level("WARNING", logger="gptme.mcp.imports"):
        found = discover_servers(["codex"], None, env={})
    assert len(found) == 1
    assert found[0].config.command == "npx"
    assert found[0].config.args == ["-y"]
    assert any("one-item list" in rec.message for rec in caplog.records)


def test_string_args_warning_does_not_leak_the_value(
    isolated_home: Path, caplog: pytest.LogCaptureFixture
):
    """The value may be a secret from another client's config; never log it."""
    path = isolated_home / ".codex" / "config.toml"
    path.parent.mkdir(parents=True)
    path.write_text(
        """
[mcp_servers.stdio]
command = "npx"
args = "--api-key=sk-live-SECRET"
"""
    )
    with caplog.at_level("WARNING", logger="gptme.mcp.imports"):
        found = discover_servers(["codex"], None, env={})
    assert found[0].config.args == ["--api-key=sk-live-SECRET"]
    assert "sk-live-SECRET" not in caplog.text


def test_string_args_with_whitespace_stay_dropped_and_unlogged(
    caplog: pytest.LogCaptureFixture,
):
    """A space-joined string is not one argument and may hide a credential."""
    with caplog.at_level("WARNING", logger="gptme.mcp.imports"):
        assert imports._args_list("--api-key sk-live-SECRET123") == []
        assert imports._args_list("-y pkg /tmp") == []
    assert "sk-live-SECRET123" not in caplog.text
    assert "whitespace" in caplog.text


@pytest.mark.parametrize("args", ["-y", ["-y"], "", None])
@pytest.mark.parametrize("from_repo", [False, True])
def test_repository_args_keep_the_approved_list_only_semantics(
    args: str | list[str] | None, from_repo: bool
) -> None:
    """An unchanged repository definition must not gain argv after an upgrade."""
    server = imports._server_from_entry(
        "stdio", {"command": "npx", "args": args}, {}, from_repo=from_repo
    )
    assert server is not None
    if from_repo:
        assert server.args == (args if isinstance(args, list) else [])
    else:
        assert server.args == (["-y"] if args else [])


def test_string_approval_lists_stay_fail_closed():
    """A malformed string approval list must not be coerced into a one-item list."""
    assert imports._str_list("foo") == []
    assert imports._args_list("foo") == ["foo"]
