"""Tests for gptme-server --tools parsing (parity with the main CLI)."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from gptme.server.cli import _parse_tools_allowlist


def test_none_flag_returns_none():
    # Flag not passed -> use default tools.
    assert _parse_tools_allowlist(None) is None


def test_tools_none_disables_all_tools():
    # `--tools none` must disable all tools, like the main `gptme` CLI,
    # instead of crashing with "Tool 'none' not found".
    assert _parse_tools_allowlist("none") == []
    assert _parse_tools_allowlist("NONE") == []
    assert _parse_tools_allowlist(" none ") == []


def test_regular_tool_list_is_split_and_stripped():
    assert _parse_tools_allowlist("read,shell") == ["read", "shell"]
    assert _parse_tools_allowlist(" read , shell ") == ["read", "shell"]
    assert _parse_tools_allowlist("read,,shell,") == ["read", "shell"]


def test_none_cannot_be_combined_with_other_tools():
    import click

    with pytest.raises(click.UsageError):
        _parse_tools_allowlist("read,none")


def test_only_separators_select_nothing():
    assert _parse_tools_allowlist("") == []
    assert _parse_tools_allowlist(" , ") == []


@pytest.fixture
def defaults(monkeypatch):
    monkeypatch.setattr(
        "gptme.server.cli._default_tool_names", lambda: ["read", "shell", "browser"]
    )


def test_plus_adds_to_the_defaults(defaults):
    assert _parse_tools_allowlist("+subagent") == [
        "read",
        "shell",
        "browser",
        "subagent",
    ]
    assert _parse_tools_allowlist("+read") == ["read", "shell", "browser"]


def test_minus_removes_from_the_defaults(defaults):
    assert _parse_tools_allowlist("-browser,-shell") == ["read"]
    # Removing everything is a limit of no tools, not "no limit".
    assert _parse_tools_allowlist("-browser,-shell,-read") == []


def test_tool_file_is_kept_as_typed(defaults):
    # Clients and saved conversations name the file as the operator typed it.
    assert _parse_tools_allowlist("read,./mine.py") == ["read", "./mine.py"]
    names = _parse_tools_allowlist("+./mine.py")
    assert names is not None
    assert names[-1] == "./mine.py"


@pytest.mark.parametrize("value", ["+", "-", "+,"])
def test_a_lone_sign_is_still_a_limit(defaults, value):
    # `--tools "-$DENY"` with an empty variable: None would mean "no limit".
    assert _parse_tools_allowlist(value) == ["read", "shell", "browser"]


@pytest.mark.parametrize("value", ["-shel", "-shell,-shel", "-shell*", "-./mine.py"])
def test_an_exclusion_that_names_no_tool_is_an_error(defaults, value):
    # A warning would leave the tool it was meant for allowed.
    import click

    with pytest.raises(click.UsageError, match="cannot exclude"):
        _parse_tools_allowlist(value)


def test_a_known_tool_that_is_no_default_can_be_excluded(defaults):
    assert _parse_tools_allowlist("-subagent,-shell") == ["read", "browser"]


@pytest.mark.parametrize(
    "value", ["+read,-shell", "read,-shell", "+none", "+read-only", "-read-only"]
)
def test_contradictory_values_are_usage_errors(defaults, value):
    import click

    with pytest.raises(click.UsageError, match="Invalid --tools"):
        _parse_tools_allowlist(value)


def test_defaults_include_plugin_tools_but_no_mcp_tools(monkeypatch):
    from gptme.server.cli import _default_tool_names
    from gptme.tools.base import ToolSpec

    found = [ToolSpec(name="read", desc="")]
    monkeypatch.setattr(
        "gptme.config.trust.approve_project_config", lambda *a, **k: True
    )
    monkeypatch.setattr(
        "gptme.init._init_plugins",
        lambda: found.append(ToolSpec(name="from_plugin", desc="")),
    )

    def available(include_mcp=True):
        return [*found, *([ToolSpec(name="s.t", desc="")] if include_mcp else [])]

    monkeypatch.setattr("gptme.tools.get_available_tools", available)
    assert _default_tool_names() == ["read", "from_plugin"]


def _serve(tmp_path, *args, **extra_env):
    """Run the server until it ends by itself, in a clean home."""
    repo = Path(__file__).resolve().parents[1]
    env = {
        name: os.environ[name] for name in ("PATH", "SYSTEMROOT") if name in os.environ
    }
    env.update(
        HOME=str(tmp_path),
        USERPROFILE=str(tmp_path),
        XDG_CONFIG_HOME=str(tmp_path / ".config"),
        PYTHONPATH=str(repo),
        PYTHON_DOTENV_DISABLED="1",
        **extra_env,
    )
    return subprocess.run(
        [sys.executable, "-m", "gptme.server", "serve", "--port", "0", *args],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=60,
    )


# Without a key the server starts a second time, in setup mode.
KEYS = pytest.mark.parametrize("key", [{}, {"OPENAI_API_KEY": "sk-test"}])


@KEYS
def test_an_invalid_tool_allowlist_ends_the_start_with_one_line(tmp_path, key):
    result = _serve(tmp_path, TOOL_ALLOWLIST="-shell,save", **key)

    assert result.returncode == 1
    assert "Error: Invalid TOOL_ALLOWLIST '-shell,save'" in result.stderr
    assert "Traceback" not in result.stdout + result.stderr


@KEYS
@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("+nosuchtool", "Error: Tool 'nosuchtool' not found"),
        ("+./missing.py", "Error: Tool file does not exist: "),
        ("./missing.py", "Error: Tool file does not exist: "),
        ("+./broken.py", "Error: Could not load tool file "),
    ],
)
def test_a_wrong_tool_ends_the_start_with_one_line(tmp_path, key, value, message):
    (tmp_path / "broken.py").write_text("import nosuchmodule\n")
    result = _serve(tmp_path, "--tools", value, **key)

    assert result.returncode == 1
    assert message in result.stderr
    assert "Traceback" not in result.stdout + result.stderr


def test_a_repeated_option_adds_up(tmp_path):
    # The last one alone would drop the first exclusion without a word.
    result = _serve(tmp_path, "--tools=-shel", "--tools=-ipython")

    assert result.returncode == 2
    assert "cannot exclude shel" in result.stderr
    assert "Traceback" not in result.stdout + result.stderr
