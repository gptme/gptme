"""gptme-util: an unknown TOOL_ALLOWLIST entry is a one-line error, not a traceback."""

import pytest
from click.testing import CliRunner

from gptme.cli.util import main
from gptme.tools import UnknownToolError, clear_tools, get_toolchain
from gptme.tools.base import ToolSpec


@pytest.fixture
def isolated_tools(monkeypatch, tmp_path):
    """Keep tool discovery off the developer's real config, before and after."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("GPTME_CHECK_UPDATES", "0")
    # Discovery caches its result in a context var; without a reset the test
    # both reads the machine's config and leaks that cache into later tests.
    clear_tools()
    yield
    clear_tools()


@pytest.fixture
def bad_allowlist(isolated_tools, monkeypatch):
    monkeypatch.setenv("TOOL_ALLOWLIST", "nosuchtool")
    # chats commands only call init_tools() when no tools are loaded yet.
    clear_tools()


def _tool(
    name: str, *, available: bool = True, requires_tools: list[str] | None = None
) -> ToolSpec:
    return ToolSpec(
        name=name,
        desc=name,
        available=available,
        requires_tools=list(requires_tools or []),
    )


def test_unknown_tool_error_is_value_error(isolated_tools):
    """Existing handlers that catch ValueError keep working."""
    with pytest.raises(UnknownToolError) as exc:
        get_toolchain(["nosuchtool"])
    assert isinstance(exc.value, ValueError)
    assert "nosuchtool" in str(exc.value)


@pytest.mark.parametrize(
    "args",
    [["tools", "list"], ["tools", "info", "shell"], ["chats", "list"]],
    ids=lambda a: " ".join(a),
)
def test_util_reports_unknown_tool_allowlist_as_error(bad_allowlist, args):
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert "Error: Tool 'nosuchtool' not found" in result.output
    assert "Traceback" not in result.output


def test_util_reports_invalid_tool_allowlist_as_error(isolated_tools, monkeypatch):
    monkeypatch.setenv("TOOL_ALLOWLIST", "-shell,save")
    result = CliRunner().invoke(main, ["tools", "list"])
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert "Error: Invalid TOOL_ALLOWLIST '-shell,save'" in result.output


def test_util_other_value_errors_still_propagate(isolated_tools, monkeypatch):
    """Only the allowlist error is converted; unrelated ValueErrors are not hidden."""

    def boom(*a, **k):
        raise ValueError("unrelated")

    monkeypatch.setattr("gptme.tools.init_tools", boom)
    result = CliRunner().invoke(main, ["tools", "list"])
    assert isinstance(result.exception, ValueError)
    assert "unrelated" in str(result.exception)


def test_unavailable_tool_raises_unknown_tool_error(isolated_tools, monkeypatch):
    """A discovered-but-unavailable allowlist entry is the same operator error.

    Reproduces the case the PR missed: ``TOOL_ALLOWLIST=browser`` on a machine
    without the browser deps used to raise a bare ValueError, which LazyGroup
    re-raises, so gptme-util printed a traceback.
    """
    monkeypatch.setattr(
        "gptme.tools.get_available_tools",
        lambda **kw: [_tool("browser", available=False)],
    )
    with pytest.raises(UnknownToolError) as exc:
        get_toolchain(["browser"])
    assert "browser" in str(exc.value)


def test_missing_required_tool_raises_unknown_tool_error(isolated_tools, monkeypatch):
    """An allowlisted tool whose companion is absent is an operator config error."""
    monkeypatch.setattr(
        "gptme.tools.get_available_tools",
        lambda **kw: [_tool("depends", requires_tools=["companion"])],
    )
    with pytest.raises(UnknownToolError) as exc:
        get_toolchain(["depends"])
    assert "companion" in str(exc.value)
    assert "not available" in str(exc.value)


def test_unlisted_required_tool_raises_unknown_tool_error(isolated_tools, monkeypatch):
    """A companion left out of the allowlist is an operator config error too."""
    monkeypatch.setattr(
        "gptme.tools.get_available_tools",
        lambda **kw: [
            _tool("depends", requires_tools=["companion"]),
            _tool("companion"),
        ],
    )
    with pytest.raises(UnknownToolError) as exc:
        get_toolchain(["depends"])
    assert "companion" in str(exc.value)
    assert "not permitted" in str(exc.value)


def test_util_reports_unavailable_tool_as_error(isolated_tools, monkeypatch):
    """The CLI catch site covers every UnknownToolError, including unavailable."""
    monkeypatch.setenv("TOOL_ALLOWLIST", "browser")
    monkeypatch.setattr(
        "gptme.tools.get_available_tools",
        lambda **kw: [_tool("browser", available=False)],
    )
    clear_tools()
    result = CliRunner().invoke(main, ["tools", "list"])
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert "is unavailable" in result.output
    assert "Traceback" not in result.output
