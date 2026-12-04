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


def _same_type_option_command(param_name: str, *, tool_allowlist_semantics: bool):
    """A throwaway command with one option of the allowlist type.

    The option's *parameter name* and the ``tool_allowlist_semantics`` flag are
    set independently, so a name-keyed implementation and a flag-keyed one
    produce different results.
    """
    import click

    from gptme.cli.main import CommaSeparatedChoice, _known_tool_names

    @click.command()
    @click.option(
        f"--{param_name}",
        param_name,
        multiple=True,
        type=CommaSeparatedChoice(
            lambda: _known_tool_names() + ["none"],
            allow_prefixes=["+", "-", "hint:"],
            lenient_prefixes=["+"],
            tool_allowlist_semantics=tool_allowlist_semantics,
        ),
    )
    def cmd(**kwargs):
        click.echo(",".join(kwargs[param_name]))

    return cmd


def test_deferral_is_keyed_on_the_option_flag_not_its_name(monkeypatch):
    """Only the explicit flag gets the relaxed contract, whatever it is called.

    Pins both directions of the option-name keying: an unflagged option that
    *is* named ``tool_allowlist`` stays strict, and a flagged option with an
    unrelated name is lenient. Name-based keying fails either assertion.
    """
    from click.testing import CliRunner

    monkeypatch.setenv("GPTME_SUBAGENT_TOOL_DEFERRAL", "1")
    runner = CliRunner()

    # Same parameter name as `--tools`, but no flag: name-based keying would
    # wrongly relax this and accept the unknown name.
    strict = runner.invoke(
        _same_type_option_command("tool_allowlist", tool_allowlist_semantics=False),
        ["--tool_allowlist", "parent_only_plugin"],
    )
    assert strict.exit_code == 2
    assert "invalid choice" in strict.output

    # A different name, but the explicit flag: name-based keying would wrongly
    # reject the unknown name.
    lenient = runner.invoke(
        _same_type_option_command("custom_tools", tool_allowlist_semantics=True),
        ["--custom_tools", "parent_only_plugin"],
    )
    assert lenient.exit_code == 0, lenient.output
    assert lenient.output.strip() == "parent_only_plugin"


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


def test_managed_child_reads_availability_once_per_normalization(monkeypatch):
    """The deferral branch reads availability once, not once per allowlist item.

    ``get_toolchain`` is left real so the whole normalization path runs, and the
    two ``get_available_tools`` bindings are counted separately: the read this
    fix hoisted out of the per-item loop is ``_normalize_tool_allowlist``'s own,
    while ``get_toolchain`` keeps doing its internal reads. A regression to a
    per-item read makes ``own_calls`` scale with the three items.
    """
    monkeypatch.setenv("GPTME_SUBAGENT_TOOL_DEFERRAL", "1")
    own_calls: list[bool] = []
    tool_calls: list[bool] = []

    def _discover(sink: list[bool]):
        def discover(include_mcp: bool = True):
            sink.append(include_mcp)
            return [SHELL, MORPH_UNAVAILABLE]

        return discover

    with (
        patch(
            "gptme.config.cli_setup.get_available_tools",
            side_effect=_discover(own_calls),
        ),
        patch("gptme.tools.get_available_tools", side_effect=_discover(tool_calls)),
    ):
        assert _normalize_tool_allowlist(["shell", "morph", "parent_only_plugin"]) == [
            "shell"
        ]

    # One read in _normalize_tool_allowlist, independent of the three items.
    assert len(own_calls) == 1
    # get_toolchain really ran (it consults availability at least once).
    assert tool_calls


def test_empty_allowlist_does_not_discover_tools(monkeypatch):
    """`--tools none` reaches normalization as `[]`: no discovery should run.

    Discovery may attempt MCP connections, and no item reads its result, so a
    child that asked for no tools must not pay for it.
    """
    monkeypatch.setenv("GPTME_SUBAGENT_TOOL_DEFERRAL", "1")
    with patch(
        "gptme.config.cli_setup.get_available_tools",
        side_effect=AssertionError("discovery ran for an empty allowlist"),
    ):
        assert _normalize_tool_allowlist([]) == []


def test_file_path_only_allowlist_does_not_discover_tools(monkeypatch, tmp_path):
    """A child sent only custom tool files reads no availability either."""
    monkeypatch.setenv("GPTME_SUBAGENT_TOOL_DEFERRAL", "1")
    tool_file = tmp_path / "custom.py"
    tool_file.write_text("")
    with patch(
        "gptme.config.cli_setup.get_available_tools",
        side_effect=AssertionError("discovery ran for a file-path-only allowlist"),
    ):
        assert _normalize_tool_allowlist([str(tool_file)]) == [str(tool_file.resolve())]
