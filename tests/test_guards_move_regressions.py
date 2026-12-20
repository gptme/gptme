"""Regression coverage for the shared-guards move; commands are never executed."""

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from gptme.guards import check, secret_path
from gptme.hooks.guardrails import guardrail_hook
from gptme.tools.base import ToolUse


@pytest.mark.parametrize("command", ["cat docs/*.md", "rg TODO"])
def test_reader_reach_keeps_home_workspace_exemption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    home = tmp_path / "home"
    workspace = home / "proj"
    (workspace / "docs").mkdir(parents=True)
    (workspace / "docs" / "a.md").write_text("TODO ordinary documentation\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(secret_path, "_SECRET_ABS_PREFIXES", (str(home) + "/",))
    assert check(command, cwd=workspace).action == "allow"
    (workspace / "docs" / "client.pem").write_text("synthetic\n")
    assert check("cat docs/*", cwd=workspace).action == "deny"


@pytest.mark.parametrize("session", [False, True])
def test_hook_without_workspace_does_not_exempt_shell_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, session: bool
) -> None:
    from gptme.tools.shell import ShellSession
    from gptme.util import workspace as ws

    home = tmp_path / "home"
    project = home / "proj"
    project.mkdir(parents=True)
    private = home / "private" / "token"
    private.parent.mkdir()
    private.write_text("synthetic\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("GPTME_GUARDRAILS", "enforce")
    monkeypatch.setattr(secret_path, "_SECRET_ABS_PREFIXES", (str(home) + "/",))
    monkeypatch.chdir(project)
    shell = SimpleNamespace(_cwd=str(home), get_cwd=lambda: home)
    workspace_token = ws._workspace_cwd.set(str(project) if session else None)
    root_token = ws._sandbox_root.set(str(project) if session else None)
    override_token = ws._workspace_override.set(None)
    shell_token = ws._shell_var.set(cast(ShellSession, shell))
    try:
        result = guardrail_hook(ToolUse("shell", [], f"cat {private}"))
        assert result is not None
        assert result.action.value == "skip"
        assert result.message is not None
        assert "Secret path access blocked" in result.message
    finally:
        ws._shell_var.reset(shell_token)
        ws._workspace_override.reset(override_token)
        ws._sandbox_root.reset(root_token)
        ws._workspace_cwd.reset(workspace_token)


@pytest.mark.parametrize(
    "name",
    [
        "_heredoc_delimiter",
        "_scan_nesting",
        "_position_in_shell_comment",
        "_char_before",
        "_HEREDOC_HEADER",
    ],
)
def test_heredoc_legacy_module_keeps_all_symbols(name: str) -> None:
    from gptme.guards import _shell_heredoc as moved
    from gptme.tools import shell_heredoc as legacy

    assert getattr(legacy, name, None) is getattr(moved, name)


def test_heredoc_legacy_monkeypatch_reaches_moved_scanner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gptme.guards import _shell_heredoc as moved
    from gptme.tools import shell_heredoc as legacy

    original = moved._find_quotes
    monkeypatch.setattr(legacy, "_find_quotes", lambda *args, **kwargs: [])
    assert moved._find_quotes is legacy._find_quotes
    assert moved._find_quotes is not original
