"""Regression coverage for the shared-guards move; commands are never executed."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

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
    tokens: list[tuple[Any, Any]] = [
        (ws._workspace_cwd, ws._workspace_cwd.set(str(project) if session else None)),
        (ws._sandbox_root, ws._sandbox_root.set(str(project) if session else None)),
        (ws._workspace_override, ws._workspace_override.set(None)),
        (ws._shell_var, ws._shell_var.set(cast(Any, shell))),
    ]
    try:
        result = guardrail_hook(ToolUse("shell", [], f"cat {private}"))
        assert result is not None
        assert result.action.value == "skip"
        assert "Secret path access blocked" in (result.message or "")
    finally:
        for var, token in reversed(tokens):
            var.reset(token)


def _hook_in_shell(
    monkeypatch: pytest.MonkeyPatch, workspace: Path, shell_cwd: Path, command: str
) -> Any:
    """Run the shell guardrail with a persistent shell that has ``cd``-ed."""
    from gptme.util import workspace as ws

    monkeypatch.setenv("GPTME_GUARDRAILS", "enforce")
    shell = SimpleNamespace(_cwd=str(shell_cwd), get_cwd=lambda: shell_cwd)
    tokens: list[tuple[Any, Any]] = [
        (ws._workspace_cwd, ws._workspace_cwd.set(str(workspace))),
        (ws._sandbox_root, ws._sandbox_root.set(str(workspace))),
        (ws._workspace_override, ws._workspace_override.set(None)),
        (ws._shell_var, ws._shell_var.set(cast(Any, shell))),
    ]
    try:
        return guardrail_hook(ToolUse("shell", [], command), workspace=workspace)
    finally:
        for var, token in reversed(tokens):
            var.reset(token)


def test_hook_resolves_relative_secret_against_shell_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After ``cd sub``, ``cat files/*`` reads ``sub/files``, not ``<workspace>/files``."""
    workspace = tmp_path / "ws"
    (workspace / "files").mkdir(parents=True)
    (workspace / "files" / "notes.txt").write_text("ordinary\n")
    sub = workspace / "sub"
    (sub / "files").mkdir(parents=True)
    (sub / "files" / "client.pem").write_text("synthetic\n")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))

    result = _hook_in_shell(monkeypatch, workspace, sub, "cat files/*")
    assert result is not None
    assert "Secret path access blocked" in (result.message or "")


def test_hook_gives_plugin_rules_the_shell_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme import guards

    workspace = tmp_path / "ws"
    sub = workspace / "sub"
    sub.mkdir(parents=True)
    seen: list[Path] = []

    def spy(command: str, cwd: Path, env: Any) -> None:
        seen.append(cwd)

    monkeypatch.setattr(guards, "_rules", {**guards._rules, "spy": spy})
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    _hook_in_shell(monkeypatch, workspace, sub, "ls")
    assert seen == [sub]


def test_check_workspace_is_the_exemption_root_not_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    workspace = home / "proj"
    elsewhere = home / "private"
    workspace.mkdir(parents=True)
    elsewhere.mkdir()
    (elsewhere / "token").write_text("synthetic\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(secret_path, "_SECRET_ABS_PREFIXES", (str(home) + "/",))
    command = f"cat {elsewhere / 'token'}"
    # cwd alone is the exemption root, as for a harness that never cd-s.
    assert check(command, cwd=elsewhere).action == "allow"
    # With the session workspace named, a cd-ed shell exempts nothing extra.
    assert check(command, cwd=elsewhere, workspace=workspace).action == "deny"


def test_check_from_filesystem_root_exempts_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``cwd="/"`` (a harness started there, or a removed cwd) is not a workspace."""
    home = tmp_path / "home"
    (home / "notes").mkdir(parents=True)
    (home / "notes" / "token").write_text("synthetic\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(secret_path, "_SECRET_ABS_PREFIXES", (str(home) + "/",))
    command = f"cat {home / 'notes' / 'token'}"
    assert check(command, cwd=Path("/")).action == "deny"
    assert check(command, cwd=home / "notes").action == "allow"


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


def test_secret_path_expands_against_the_command_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``check(env=...)`` is the command's environment, not the guard's."""
    monkeypatch.setenv("HOME", "/home/u")
    monkeypatch.delenv("CFG", raising=False)
    decision = check("cat $CFG/hosts.yml", env={"CFG": "/home/u/.config/gh"})
    assert decision.action == "deny"
    assert decision.rule == secret_path.RULE
    # The guard process's own value must not leak in either way.
    monkeypatch.setenv("CFG", "/home/u/.config/gh")
    assert check("cat $CFG/hosts.yml", env={"CFG": "/tmp/x"}).action == "allow"
    assert check("cat ${CFG}/hosts.yml", env={"CFG": "/tmp/x"}).action == "allow"


@pytest.mark.parametrize(
    "command",
    ["cat ~/.ssh/config", "cat $HOME/.ssh/config", "cat ${HOME}/.aws/credentials"],
)
def test_secret_path_home_comes_from_the_command_env(
    monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    monkeypatch.setenv("HOME", "/home/guard")
    assert check(command, env={"HOME": "/home/u"}).action == "deny"
    # Still denied without HOME in the command env: fall back to the guard's.
    assert check(command, env={}).action == "deny"


def test_secret_home_dirs_follow_the_command_home(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The command's home holds the credentials, whatever the guard's is."""
    monkeypatch.setenv("HOME", "/home/guard")
    command = "cat /home/u/.config/gh/hosts.yml"
    assert check(command, env={"HOME": "/home/u"}).action == "deny"


@pytest.mark.parametrize(
    "command",
    ["cat /home/guard/.aws/config", "cat /home/guard/.config/gh/hosts.yml"],
)
def test_secret_home_dirs_keep_the_guard_home(
    monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """A command env with another HOME still reaches the real home's files."""
    monkeypatch.setenv("HOME", "/home/guard")
    assert check(command, env={"HOME": "/tmp/h"}).action == "deny"


@pytest.mark.parametrize("home", ["/proc", "/sys", "/etc/ssh"])
def test_command_home_does_not_exempt_system_prefixes(home: str) -> None:
    """``check(env={"HOME": "/proc"}, cwd=/proc)`` must not exempt ``/proc/``."""
    command = f"cat {home}/self/environ"
    assert check(command, cwd=Path(home), env={"HOME": home}).action == "deny"


def test_secret_reach_expands_against_the_command_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reader-reach scan (`grep -r ... "$D"`) uses the command env too."""
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True)
    (home / ".ssh" / "config").write_text("synthetic\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("D", raising=False)
    command = 'grep -r Host "$D/"'
    assert check(command, cwd=tmp_path, env={"D": str(home / ".ssh")}).action == (
        "deny"
    )
    assert check(command, cwd=tmp_path, env={"D": str(tmp_path)}).action == "allow"


@pytest.mark.parametrize(
    ("module", "names"),
    [
        (
            "gptme.hooks.guardrails",
            [
                "_SECRET_ABS_PREFIXES",
                "_SECRET_HOME_DIRS",
                "_is_secret_path",
                "_links_to_secret",
                "_find_secret_path_in_cmd",
                "_normalize_path_token",
            ],
        ),
        (
            "gptme.tools.shell_validation",
            [
                "deny_groups",
                "_INTERPRETER_ARGS",
                "_interpreter_args",
                "_interpreter_pipe_problem",
            ],
        ),
    ],
)
def test_moved_rules_have_no_dead_patch_points(module: str, names: list[str]) -> None:
    """A copied binding would accept a monkeypatch that changes nothing.

    Without the copy, ``monkeypatch.setattr`` raises instead.
    """
    import importlib

    mod = importlib.import_module(module)
    for name in names:
        assert not hasattr(mod, name), f"{module}.{name} is a dead re-export"


def test_shell_validation_reexports_the_live_denylist_entry_point() -> None:
    from gptme.guards import denylist
    from gptme.tools import shell_validation

    assert shell_validation.is_denylisted is denylist.is_denylisted


@pytest.mark.parametrize(
    ("command", "denied"),
    [
        # A quoted word always reaches node, so it starts the program's
        # arguments and the later `-i` is one of them (issue #6810).
        ("cat f | node -e 'x' 'a*b' -i", False),
        ("cat f | node -e 'x' \"a*b\" -i", False),
        ("cat f | node -e 'x' a\\*b -i", False),
        ("cat f | node -e 'x' '$y' -i", False),
        ("cat f | node -e 'x' '' -i", False),
        # Unquoted expansions can vanish (nullglob, empty var, "$@"), leaving
        # `-i` as node's option: it would open a REPL on the pipe.
        ("cat f | node -e 'x' a*b -i", True),
        ("cat f | node -e 'x' 'a'* -i", True),
        ("cat f | node -e 'x' $y -i", True),
        ("cat f | node -e 'x' \"$y\" -i", True),
        ("cat f | node -e 'x' \"$@\" -i", True),
        ("cat f | node -e 'x' `y` -i", True),
        # An ordinary variable argument with no option after it is fine.
        ("cat f | node -e 'x' \"$FILE\"", False),
        ("cat f | node -e 'x' $FILE", False),
        ("cat f | node -e 'x' 'a' \"$OPTS\"", False),
        ("cat f | node -e 'x' -i", True),
        ("cat f | node -e 'x' '-i'", True),
        # A quoted script path is opened as spelled; `-` is still stdin.
        ("cat f | python3 'a*b.py'", False),
        ("cat f | python3 a*b.py", True),
        ('cat f | python3 "$s"', True),
        ("cat f | python3 '-'", True),
    ],
)
def test_interpreter_pipe_keeps_quoting(command: str, denied: bool) -> None:
    from gptme.guards.denylist import is_denylisted

    assert is_denylisted(command)[0] is denied
