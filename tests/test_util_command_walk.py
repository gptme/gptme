"""Faults met by using gptme-util the way its help describes."""

from unittest.mock import patch

import click
import pytest
from click.testing import CliRunner

from gptme.cli.util import main
from gptme.mcp.registry import MCPRegistry, MCPServerInfo
from gptme.tools.mcp_adapter import search_mcp_servers


def _commands(group: click.Group, path: tuple[str, ...] = ()):
    ctx = click.Context(group)
    for name in group.list_commands(ctx):
        command = group.get_command(ctx, name)
        assert command is not None
        yield (*path, name), command
        if isinstance(command, click.Group):
            yield from _commands(command, (*path, name))


def test_help_keeps_examples_on_their_own_lines() -> None:
    """A doubled backslash before the b prints it and joins the example lines."""
    broken = [
        " ".join(path)
        for path, command in _commands(main)
        if "\\b" in (command.help or "")
    ]
    assert broken == []


def test_journal_is_found_outside_a_git_repository(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    (tmp_path / "notes" / "journal").mkdir(parents=True)
    monkeypatch.chdir(tmp_path / "notes")

    result = CliRunner().invoke(main, ["context", "journal"])

    assert result.exit_code == 0, result.output
    assert "No journal entries found" in result.output


@pytest.mark.parametrize("query", ["s3", " ai "])
def test_short_mcp_search_says_what_is_wrong(query: str) -> None:
    with patch("requests.get") as get:
        result = CliRunner().invoke(main, ["mcp", "search", query, "-r", "official"])
        answer = search_mcp_servers(query, registry="official")
        assert MCPRegistry().get_server_details(query) is None

    get.assert_not_called()
    assert result.exit_code == 2
    for text in (result.output, answer):
        assert f"'{query.strip()}' is too short" in text
        assert "No servers found" not in text


@pytest.mark.parametrize("query", ["s3", " ai "])
@pytest.mark.parametrize("registry", ["all", "mcp.so"])
def test_short_search_still_reaches_other_registries(query: str, registry: str) -> None:
    entry = MCPServerInfo(name="example/s3", description="Other registry result")
    with (
        patch("requests.get") as get,
        patch.object(MCPRegistry, "search_mcp_so", return_value=[entry]) as search,
    ):
        result = CliRunner().invoke(main, ["mcp", "search", query, "-r", registry])
        answer = search_mcp_servers(query, registry=registry)

    get.assert_not_called()
    assert search.call_count == 2
    for call in search.call_args_list:
        assert call.args == (query, 10)
    assert result.exit_code == 0, result.output
    for text in (result.output, answer):
        assert "example/s3" in text
        if registry == "all":
            assert "Skipping official registry" in text
            assert f"'{query.strip()}' is too short" in text
        else:
            assert "too short" not in text


def test_short_combined_search_explains_empty_results() -> None:
    with patch("requests.get") as get:
        result = CliRunner().invoke(main, ["mcp", "search", "s3"])
        answer = search_mcp_servers("s3")

    get.assert_not_called()
    assert result.exit_code == 0, result.output
    for text in (result.output, answer):
        assert "Skipping official registry" in text
        assert "'s3' is too short" in text
        assert "No servers found" in text


def test_blank_mcp_search_lists_servers() -> None:
    """The registry refuses a search of only spaces, so send none."""
    with patch("requests.get") as get:
        get.return_value.json.return_value = {"servers": []}
        MCPRegistry().search_official_registry("  ")

    assert "search" not in get.call_args.kwargs["params"]
