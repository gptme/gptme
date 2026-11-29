"""Subprocess subagents decide optional-tool availability in the child (#5379)."""

import os
from unittest.mock import patch

import pytest

from gptme.config.cli_setup import _normalize_tool_allowlist
from gptme.tools import _allowlist
from gptme.tools.base import ToolSpec
from gptme.tools.subagent.execution import _subprocess_tools_arg

MORPH_UNAVAILABLE = ToolSpec(name="morph", desc="edit", available=False)
SHELL = ToolSpec(name="shell", desc="shell")
PATCH = ToolSpec(name="patch", desc="patch")


def _discover(tools):
    def discover(include_mcp=True):
        return list(tools)

    return discover


@pytest.fixture(autouse=True)
def _reset_deferral(monkeypatch):
    """Each test starts with the one-shot deferral flag unconsumed."""
    monkeypatch.setattr(_allowlist, "_deferral", None)
    monkeypatch.delenv("GPTME_SUBAGENT_TOOL_DEFERRAL", raising=False)


def _strict_toolchain(*available: str):
    """Mimic a strict ``get_toolchain``: raise for anything it cannot resolve."""

    def strict(items, **_):
        name = items[0]
        if name in available:
            return [SHELL]
        raise ValueError(f"Tool '{name}' is not available")

    return strict


def test_parent_sends_a_permitted_tool_it_cannot_run_itself():
    with patch(
        "gptme.tools.subagent.execution.get_available_tools",
        side_effect=_discover([SHELL, MORPH_UNAVAILABLE]),
    ):
        names = _subprocess_tools_arg(None, ["*"]).split(",")
    assert "morph" in names
    assert "shell" in names


def test_parent_still_applies_parent_and_profile_exclusions():
    with patch(
        "gptme.tools.subagent.execution.get_available_tools",
        side_effect=_discover([SHELL, PATCH, MORPH_UNAVAILABLE]),
    ):
        # The parent excludes morph; the profile excludes patch.
        names = _subprocess_tools_arg(["shell", "patch"], ["s*", "m*x"]).split(",")
    assert "morph" not in names
    assert "patch" not in names
    assert "shell" in names
    assert not any(name.startswith("+") for name in names)


@pytest.fixture
def child_tools():
    with patch(
        "gptme.config.cli_setup.get_available_tools",
        side_effect=_discover([SHELL, MORPH_UNAVAILABLE]),
    ):
        yield


def test_managed_child_skips_an_unavailable_permitted_tool(child_tools, monkeypatch):
    monkeypatch.setenv("GPTME_SUBAGENT_TOOL_DEFERRAL", "1")
    # A strict init raises on 'morph' (discovered but unavailable), which is the
    # failure #5379 is about. If the skip branch were removed, this test fails.
    with patch(
        "gptme.config.cli_setup.get_toolchain",
        side_effect=_strict_toolchain("shell"),
    ):
        assert _normalize_tool_allowlist(["shell", "morph"]) == ["shell"]


def test_managed_child_skips_a_tool_it_cannot_discover(child_tools, monkeypatch):
    """A parent-only plugin is unknown here, not merely unavailable (#5379)."""
    monkeypatch.setenv("GPTME_SUBAGENT_TOOL_DEFERRAL", "1")

    with patch(
        "gptme.config.cli_setup.get_toolchain",
        side_effect=_strict_toolchain("shell"),
    ):
        assert _normalize_tool_allowlist(["shell", "parent_only_plugin"]) == ["shell"]


def test_deferral_is_consumed_so_nested_processes_stay_strict(monkeypatch):
    """A gptme launched by the child must not inherit the relaxed contract."""
    monkeypatch.setenv("GPTME_SUBAGENT_TOOL_DEFERRAL", "1")
    assert _allowlist.tool_allowlist_deferral() is True
    assert "GPTME_SUBAGENT_TOOL_DEFERRAL" not in os.environ
    assert _allowlist.tool_allowlist_deferral() is True  # same process, cached


def _tools_command():
    """The real `--tools` option type, on a throwaway command."""
    import click

    from gptme.cli.main import CommaSeparatedChoice, _known_tool_names

    @click.command()
    @click.option(
        "-t",
        "--tools",
        "tool_allowlist",
        multiple=True,
        type=CommaSeparatedChoice(
            lambda: _known_tool_names() + ["none"],
            allow_prefixes=["+", "-", "hint:"],
            lenient_prefixes=["+"],
            tool_allowlist_semantics=True,
        ),
    )
    def cmd(tool_allowlist):
        click.echo(",".join(tool_allowlist))

    return cmd


def _same_type_other_option_command():
    """A different option of the same type, without the --tools flag."""
    import click

    from gptme.cli.main import CommaSeparatedChoice, _known_tool_names

    @click.command()
    @click.option(
        "--other",
        "other",
        multiple=True,
        type=CommaSeparatedChoice(
            lambda: _known_tool_names() + ["none"],
            allow_prefixes=["+", "-", "hint:"],
            lenient_prefixes=["+"],
        ),
    )
    def cmd(other):
        click.echo(",".join(other))

    return cmd


def test_deferral_is_keyed_on_the_option_flag_not_its_name(monkeypatch):
    """Only `--tools` gets the relaxed contract, even with the env flag set.

    Pins the fix for the option-name keying: a sibling option of the same type
    must stay strict regardless of what it is called.
    """
    from click.testing import CliRunner

    monkeypatch.setenv("GPTME_SUBAGENT_TOOL_DEFERRAL", "1")
    result = CliRunner().invoke(
        _same_type_other_option_command(), ["--other", "parent_only_plugin"]
    )
    assert result.exit_code == 2
    assert "invalid choice" in result.output


def test_managed_child_parses_a_name_it_cannot_discover(monkeypatch):
    """Parse-time choices must not reject a parent-sent unknown name (#5379)."""
    from click.testing import CliRunner

    monkeypatch.setenv("GPTME_SUBAGENT_TOOL_DEFERRAL", "1")
    result = CliRunner().invoke(_tools_command(), ["-t", "parent_only_plugin"])
    assert result.exit_code == 0, result.output
    assert result.output.strip() == "parent_only_plugin"


def test_interactive_session_still_rejects_an_unknown_named_tool(monkeypatch):
    from click.testing import CliRunner

    result = CliRunner().invoke(_tools_command(), ["-t", "parent_only_plugin"])
    assert result.exit_code == 2
    assert "invalid choice" in result.output


def test_interactive_session_still_rejects_an_unavailable_named_tool(child_tools):
    with (
        patch(
            "gptme.config.cli_setup.get_toolchain",
            side_effect=_strict_toolchain("shell"),
        ),
        pytest.raises(ValueError, match="morph"),
    ):
        _normalize_tool_allowlist(["shell", "morph"])


def test_managed_child_resolves_availability_once(monkeypatch):
    """One availability read per normalization, not one per allowlist item."""
    monkeypatch.setenv("GPTME_SUBAGENT_TOOL_DEFERRAL", "1")
    calls: list[bool] = []

    def discover(include_mcp: bool = True):
        calls.append(include_mcp)
        return [SHELL, MORPH_UNAVAILABLE]

    with (
        patch("gptme.config.cli_setup.get_available_tools", side_effect=discover),
        patch(
            "gptme.config.cli_setup.get_toolchain",
            side_effect=_strict_toolchain("shell"),
        ),
    ):
        assert _normalize_tool_allowlist(["shell", "morph", "parent_only_plugin"]) == [
            "shell"
        ]
    assert len(calls) == 1
