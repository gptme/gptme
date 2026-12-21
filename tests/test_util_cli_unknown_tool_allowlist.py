"""gptme-util: an unknown TOOL_ALLOWLIST entry is a one-line error, not a traceback."""

import pytest
from click.testing import CliRunner

from gptme.cli.util import main
from gptme.tools import UnknownToolError, clear_tools, get_toolchain


@pytest.fixture
def bad_allowlist(monkeypatch, tmp_path):
    monkeypatch.setenv("TOOL_ALLOWLIST", "nosuchtool")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("GPTME_CHECK_UPDATES", "0")
    # chats commands only call init_tools() when no tools are loaded yet.
    clear_tools()


def test_unknown_tool_error_is_value_error():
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


def test_util_other_value_errors_still_propagate(monkeypatch):
    """Only the allowlist error is converted; unrelated ValueErrors are not hidden."""

    def boom(*a, **k):
        raise ValueError("unrelated")

    monkeypatch.setattr("gptme.tools.init_tools", boom)
    result = CliRunner().invoke(main, ["tools", "list"])
    assert isinstance(result.exception, ValueError)
    assert "unrelated" in str(result.exception)
