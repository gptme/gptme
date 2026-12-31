"""Contrib's explicit reach policy uses the shared secret-path rule."""

import io
import json
from pathlib import Path

import pytest

from gptme.guards import adapters, check, rule_names


def judge(command: str, cwd: Path, *, policy: str = "contrib") -> str:
    return check(
        command,
        cwd=cwd,
        secret_policy=policy,
        skip=set(rule_names()) - {"secret-path"},
    ).action


@pytest.fixture(autouse=True)
def clean_reader_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    # Environment-specific cases set the judged settings explicitly.
    monkeypatch.delenv("POSIXLY_CORRECT", raising=False)
    monkeypatch.delenv("RIPGREP_CONFIG_PATH", raising=False)
    monkeypatch.delenv("GLOBIGNORE", raising=False)
    monkeypatch.delenv("BASHOPTS", raising=False)
    monkeypatch.delenv("GREP_OPTIONS", raising=False)
    monkeypatch.delenv("CDPATH", raising=False)


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    (tmp_path / ".env").write_text("FIRST=synthetic\n")
    (tmp_path / "sub" / "nested").mkdir(parents=True)
    (tmp_path / "sub" / "nested" / "config.local.toml").write_text("name = 'fixture'\n")
    (tmp_path / "clean").mkdir()
    (tmp_path / "clean" / "file.txt").write_text("ordinary\n")
    (tmp_path / "settings").symlink_to(".env")
    return tmp_path


@pytest.mark.parametrize(
    "command",
    [
        "grep -rn DOES_NOT_MATCH .",
        "rg --hidden DOES_NOT_MATCH .",
        "bat config.local.toml",
        "dd if=.env",
        "env cat clean/file.txt",
        "python3 script.py cat",
        "cd clean && grep -rn ordinary .",
        "grep -r ordinary missing",
        "grep -R ordinary settings",
        "grep -r ordinary sub",
    ],
)
def test_contrib_policy_preserves_strict_reach(command: str, workspace: Path) -> None:
    assert judge(command, workspace) == "deny"


@pytest.mark.parametrize(
    "command",
    [
        "source .env && ./run.sh",
        "test -f .env",
        "ls -la .env",
        "grep -c FIRST .env",
        "rg -l FIRST .env",
        "AGENT_ALLOW_CREDENTIAL_READ=1 cat .env",
        "BOB_ALLOW_CREDENTIAL_READ=1 cat .env",
        "grep -r ordinary clean",
        "grep -r --exclude='.env*' --exclude-dir=sub ordinary .",
        "rg --hidden -g '!.env*' -g '!config.local.toml' ordinary .",
    ],
)
def test_contrib_policy_preserves_supported_permits(
    command: str, workspace: Path
) -> None:
    assert judge(command, workspace) == "allow"


def test_default_policy_remains_content_aware(workspace: Path) -> None:
    assert judge("grep -r DOES_NOT_MATCH .", workspace, policy="default") == "allow"
    assert judge("grep -r DOES_NOT_MATCH .", workspace) == "deny"
    assert judge("grep -r DOES_NOT_MATCH .", workspace, policy="default") == "allow"


def test_scoped_override_does_not_skip_other_rules(workspace: Path) -> None:
    assert (
        check(
            "AGENT_ALLOW_CREDENTIAL_READ=1 cat .env; tmux kill-server",
            cwd=workspace,
            secret_policy="contrib",
        ).action
        == "deny"
    )
    assert (
        judge("AGENT_ALLOW_CREDENTIAL_READ=1 cat .env; cat .env", workspace) == "deny"
    )


def test_unknown_policy_is_an_error(workspace: Path) -> None:
    with pytest.raises(ValueError, match="policy"):
        judge("true", workspace, policy="typo")


@pytest.mark.parametrize("fmt", ["claude", "codex", "agy"])
@pytest.mark.parametrize(
    ("command", "denied"),
    [
        ("grep -r DOES_NOT_MATCH .", True),
        ("grep -c FIRST .env", False),
        ("rg RIPGREP_CONFIG_PATH clean/file.txt", False),
        ("cat 'notes=.env'", False),
    ],
)
def test_adapter_policy_selection(
    fmt: str, command: str, denied: bool, workspace: Path
) -> None:
    (workspace / "notes=.env").write_text("ordinary\n")
    payload = (
        {
            "toolCall": {
                "name": "run_command",
                "args": {"CommandLine": command, "Cwd": str(workspace)},
            }
        }
        if fmt == "agy"
        else {
            "tool_name": "Bash",
            "tool_input": {"command": command},
            "cwd": str(workspace),
        }
    )
    result = adapters.respond(
        fmt, payload, only=frozenset({"secret-path"}), secret_policy="contrib"
    )
    if fmt == "agy":
        assert result is not None
        assert result["decision"] == ("deny" if denied else "allow")
    else:
        assert bool(result) == denied


def test_cli_rejects_bad_policy_before_reading_input(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("{}"))
    assert adapters.main(["--format", "claude", "--secret-policy", "typo"]) == 1
    assert "policy" in capsys.readouterr().err


def test_cli_selects_policy(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    payload = {
        "tool_name": "Bash",
        "tool_input": {"command": "grep -r DOES_NOT_MATCH ."},
        "cwd": str(workspace),
    }
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
    assert (
        adapters.main(
            ["--format", "claude", "--secret-policy=contrib", "--only", "secret-path"]
        )
        == 0
    )
    assert (
        json.loads(capsys.readouterr().out)["hookSpecificOutput"]["permissionDecision"]
        == "deny"
    )


def test_deleted_cwd_is_not_treated_as_filesystem_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def gone() -> str:
        raise FileNotFoundError("fixture cwd removed")

    monkeypatch.setattr("os.getcwd", gone)
    selected = set(rule_names()) - {"secret-path"}
    assert check("cat .e*", secret_policy="contrib", skip=selected).action == "deny"
    assert (
        check("echo ordinary", secret_policy="contrib", skip=selected).action == "allow"
    )


def test_shared_parser_retains_literal_exclusion(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATTERN", ".env")
    assert judge("grep -r --exclude='$PATTERN' FIRST .", workspace) == "deny"


def test_deep_walk_budget_fails_closed(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.guards import _secret_strict

    monkeypatch.setattr(_secret_strict, "_WALK_MAX_ENTRIES", 0)
    assert judge("grep -r ordinary clean", workspace) == "deny"


def test_quoted_alias_screen_uses_shared_policy_predicate(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.guards import _secret_strict

    expected = str(workspace / "report draft")
    monkeypatch.setattr(_secret_strict, "_links_to_cred", lambda path: path == expected)
    assert judge('echo "$(c"a"t "report draft")"', workspace) == "deny"


def test_supplied_reader_environment_is_used(workspace: Path) -> None:
    selected = set(rule_names()) - {"secret-path"}
    assert (
        check(
            "grep -r ordinary clean",
            cwd=workspace,
            env={"POSIXLY_CORRECT": "1"},
            secret_policy="contrib",
            skip=selected,
        ).action
        == "deny"
    )
    assert (
        check(
            "rg ordinary clean",
            cwd=workspace,
            env={"RIPGREP_CONFIG_PATH": "fixture"},
            secret_policy="contrib",
            skip=selected,
        ).action
        == "deny"
    )
    assert (
        check(
            "rg ordinary clean",
            cwd=workspace,
            env={},
            secret_policy="contrib",
            skip=selected,
        ).action
        == "allow"
    )


def test_deep_walk_deadline_covers_last_link(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.guards import _secret_strict
    from gptme.guards._secret_reach import _Budget, _parse_grep

    now = [0.0]

    def slow(path: str) -> bool:
        now[0] += 3.0
        return False

    monkeypatch.setattr(_secret_strict.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(_secret_strict, "_links_to_cred", slow)
    search = _parse_grep(["-R", "ordinary", "clean"], strict=True)
    with pytest.raises(_secret_strict._Unresolved):
        _secret_strict._walk_reaches(str(workspace / "clean"), search, _Budget())


def test_glob_in_pattern_position_after_options_is_unresolved(workspace: Path) -> None:
    assert judge("grep -n * .env.example", workspace) == "deny"


def test_alias_chain_and_directory_control(workspace: Path) -> None:
    (workspace / "values").write_text("FIXTURE=stand-in\n")
    (workspace / ".env").unlink()
    (workspace / ".env").symlink_to("values")
    assert judge("cat settings", workspace) == "deny"
    (workspace / "directory.env").mkdir()
    (workspace / "dir-link").symlink_to("directory.env")
    assert judge("grep -r ordinary dir-link", workspace) == "allow"


def test_literal_file_word_keeps_its_own_quoting(workspace: Path) -> None:
    assert judge("grep '*' *", workspace / "clean") == "allow"
    assert judge("grep -n * 'literal*'", workspace) == "deny"


@pytest.mark.parametrize(
    "ignore_file", [".ignore", ".rgignore", ".gitignore", ".git/info/exclude"]
)
@pytest.mark.parametrize("folder", [".", "sub", "sub/nested"])
def test_repository_search_options_preserve_strict_reach(
    workspace: Path, ignore_file: str, folder: str
) -> None:
    workspace = workspace / "clean"
    policy_file = workspace / ignore_file
    policy_file.parent.mkdir(parents=True, exist_ok=True)
    policy_file.write_text("!.env\n")
    target = workspace / folder
    target.mkdir(parents=True, exist_ok=True)
    (target / ".env").write_text("FIXTURE=stand-in\n")
    assert judge("rg DOES_NOT_MATCH .", workspace) == "deny"
    assert judge("rg -c DOES_NOT_MATCH .", workspace) == "allow"


def test_child_and_ancestor_search_options(workspace: Path) -> None:
    workspace = workspace / "clean"
    clean = workspace / "child"
    clean.mkdir()
    (clean / ".ignore").write_text("!.env\n")
    (clean / ".env").write_text("FIXTURE=stand-in\n")
    assert judge("rg DOES_NOT_MATCH child", workspace) == "deny"
    assert judge("rg DOES_NOT_MATCH .", workspace) == "deny"
    assert judge("rg DOES_NOT_MATCH .", clean) == "deny"


def test_unread_search_options_fail_closed(workspace: Path) -> None:
    config = workspace / ".rgignore"
    config.write_text("ordinary\n" * 10000)
    assert judge("rg DOES_NOT_MATCH clean", workspace) == "deny"


def test_ordinary_ignore_file_keeps_hidden_file_permit(workspace: Path) -> None:
    (workspace / ".rgignore").write_text(".env\n# a comment\n")
    # The visible config file under sub is excluded from this search root.
    assert judge("rg DOES_NOT_MATCH clean", workspace) == "allow"


def test_nonrecursive_expansions_keep_the_legacy_boundary(workspace: Path) -> None:
    assert judge('ITEM=ordinary; cat "$ITEM"', workspace) == "allow"


def test_linked_worktree_marker_keeps_normal_search_permit(workspace: Path) -> None:
    clean = workspace / "clean"
    (clean / ".git").write_text("gitdir: ../metadata\n")
    assert judge("rg DOES_NOT_MATCH .", clean) == "allow"


@pytest.mark.parametrize(
    "command",
    [
        "grep -f .env clean/file.txt",
        "grep --file=.env clean/file.txt",
        "rg -f .env clean/file.txt",
        "rg --file=.env clean/file.txt",
    ],
)
def test_pattern_file_operands_use_the_same_strict_reach(
    command: str, workspace: Path
) -> None:
    assert judge(command, workspace) == "deny"


def test_ordinary_attached_pattern_file_remains_supported(workspace: Path) -> None:
    (workspace / "patterns.txt").write_text("ordinary\n")
    assert judge("grep -fpatterns.txt clean/file.txt", workspace) == "allow"
    assert judge("rg --file=patterns.txt clean/file.txt", workspace) == "allow"


@pytest.mark.parametrize(
    "command",
    ["rg --hidden -f patterns.txt", "rg -fpatterns.txt", "grep -rfpatterns.txt"],
)
def test_pattern_file_does_not_replace_implicit_search_root(
    command: str, workspace: Path
) -> None:
    (workspace / "patterns.txt").write_text("ordinary\n")
    assert judge(command, workspace) == "deny"


@pytest.mark.parametrize(
    "command",
    [
        "ln -s .env x && cat x",
        "ln -fs .env x && cat x",
        "ln -nfs .env x; cat x",
        "ln -vs .env x; head x",
        "ln -s -f .env x; cat x",
        "ln --symbolic .env x; cat x",
        "ln --sym .env x; cat x",
        "ln .env x -s; cat x",
        "ln -sS .bak .env x; cat x",
        "ln -t . -s sub/nested/config.local.toml; cat config*",
        "ln -nfs .env x; bash -c 'cat x'",
        "ln -nfs .env x; $READER x",
        "for i in 1 2; do cat x; ln -nfs .env x; done",
        # The override approves its own command, not a later read.
        "AGENT_ALLOW_CREDENTIAL_READ=1 ln -s .env x; cat x",
        "AGENT_ALLOW_CREDENTIAL_READ=1 ln -s .env x && grep KEY x",
        "AGENT_ALLOW_CREDENTIAL_READ=1 sudo ln -s .env x; cat x",
        "AGENT_ALLOW_CREDENTIAL_READ=1 env /bin/ln -s .env x; cat x",
        "AGENT_ALLOW_CREDENTIAL_READ=1 bash -c 'ln -s .env x'; cat x",
    ],
)
def test_creating_and_reading_a_credential_alias_is_denied(
    command: str, workspace: Path
) -> None:
    assert judge(command, workspace) == "deny"


@pytest.mark.parametrize(
    "command",
    [
        # Creating the link prints nothing; worktree setups do this.
        "ln -s ../main/.env .env",
        "ln --symbolic ../main/.env .env; git status",
        "ln -sf .env.local .env && npm run dev",
        "ln -s .env x; AGENT_ALLOW_CREDENTIAL_READ=1 cat x",
        "AGENT_ALLOW_CREDENTIAL_READ=1 ln -s .env x; "
        "AGENT_ALLOW_CREDENTIAL_READ=1 cat x",
        "ln -s clean/file.txt x; cat x",
        "AGENT_ALLOW_CREDENTIAL_READ=1 sudo cat .env; cat clean/file.txt",
        # Not symbolic: "s" belongs to an option value or an operand.
        "ln -S s .env x; cat clean/file.txt",
        "ln -Ss .env x; cat clean/file.txt",
        "ln --suffix=s .env x; cat clean/file.txt",
        "ln -f -- .env -s; cat clean/file.txt",
    ],
)
def test_credential_link_without_an_unapproved_read_is_allowed(
    command: str, workspace: Path
) -> None:
    assert judge(command, workspace) == "allow"


@pytest.mark.parametrize(
    "command",
    [
        "grep --color=auto ordinary clean/file.txt",
        "grep -rn --include=*.txt ordinary clean",
        "rg --type py ordinary clean",
    ],
)
def test_unsupported_search_option_refusal_names_the_option_as_a_cause(
    command: str, workspace: Path
) -> None:
    # The contrib hook refuses unknown long options wherever they point.
    decision = check(
        command,
        cwd=workspace,
        secret_policy="contrib",
        skip=set(rule_names()) - {"secret-path"},
    )
    assert decision.action == "deny"
    assert "option" in decision.reason


@pytest.mark.parametrize(
    "option", ["--exclude=$X", '"--exclude=$X"', "--exclude-dir=$D"]
)
def test_exclusion_held_in_a_variable_proves_nothing(
    option: str, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The guard's own environment is not the judged shell's.
    monkeypatch.setenv("X", "*")
    monkeypatch.setenv("D", "nested")
    (workspace / ".env").unlink()
    command = f"grep -r {option} KEY sub"
    decision = check(
        command,
        cwd=workspace,
        env={},
        secret_policy="contrib",
        skip=set(rule_names()) - {"secret-path"},
    )
    assert decision.action == "deny"


def test_quoted_dollar_in_an_exclusion_is_literal(workspace: Path) -> None:
    assert judge("grep -r '--exclude=$X' ordinary clean", workspace) == "allow"


@pytest.mark.parametrize(
    "command",
    [
        "rg -e '' -r .e*",
        "rg -e '' -r {x,.env}",
        "rg -e '' -A [1.]*",
        "grep -e '' -m .e*",
        "grep -e '' -A {1,.env}",
    ],
)
def test_list_in_an_option_value_can_add_operands(
    command: str, workspace: Path
) -> None:
    (workspace / ".env.local").write_text("SECOND=synthetic\n")
    # Only the generated operand may be what gets refused.
    (workspace / "sub" / "nested" / "config.local.toml").unlink()
    assert judge(command, workspace) == "deny"


@pytest.mark.parametrize(
    "command",
    [
        "grep -r --exclude=*.log ordinary clean",
        "rg -e '' -r '.e*' clean/file.txt",
        "rg -g '!*.log' ordinary clean",
        "grep -e ordinary clean/*.txt",
    ],
)
def test_quoted_or_attached_lists_stay_allowed(command: str, workspace: Path) -> None:
    assert judge(command, workspace) == "allow"


@pytest.mark.parametrize(
    "command",
    [
        "grep --exclude=.env -f .env clean/file.txt",
        "grep --exclude=.env --file=.env clean/file.txt",
        "grep --exclude=settings -f settings clean/file.txt",
    ],
)
def test_exclusion_does_not_cover_a_pattern_file(command: str, workspace: Path) -> None:
    assert judge(command, workspace) == "deny"


def test_exclusion_still_covers_a_searched_file(workspace: Path) -> None:
    command = "grep --exclude=.env FIRST .env clean/file.txt"
    assert judge(command, workspace) == "allow"


@pytest.mark.parametrize("reader", ["ag", "ack"])
@pytest.mark.parametrize(
    "arguments", ["TOKEN", "-u TOKEN", "--hidden TOKEN", "TOKEN clean"]
)
def test_unmodelled_recursive_readers_fail_closed(
    reader: str, arguments: str, workspace: Path
) -> None:
    # Judge the actual reader invocation; never execute the printing command.
    command = f"{reader} {arguments}"
    decision = check(
        command,
        cwd=workspace,
        secret_policy="contrib",
        skip=set(rule_names()) - {"secret-path"},
    )
    assert decision.action == "deny"
    assert "not modelled" in decision.reason
    assert judge(command, workspace, policy="default") == "allow"
    assert judge(f"AGENT_ALLOW_CREDENTIAL_READ=1 {command}", workspace) == "allow"


@pytest.mark.parametrize("reader", ["cat", "head", "tail", "sed", "awk", "bat"])
def test_generic_reader_preserves_operands_after_separator(
    reader: str, workspace: Path
) -> None:
    directory = workspace / "-data"
    directory.mkdir()
    (directory / ".env").write_text("FIRST=synthetic\n")
    (directory / "ordinary.txt").write_text("ordinary\n")
    prefix = {"sed": "sed -n 1p", "awk": "awk '{print}'"}.get(reader, reader)
    assert judge(f"{prefix} -- -data/.env", workspace) == "deny"
    assert judge(f"{prefix} -- -data/ordinary.txt", workspace) == "allow"


@pytest.mark.parametrize("fmt", ["claude", "codex", "agy"])
@pytest.mark.parametrize("command", ["ag TOKEN", "ack TOKEN", "cat -- -data/.env"])
def test_adapter_retains_recursive_reader_and_separator_denials(
    fmt: str, command: str, workspace: Path
) -> None:
    payload = (
        {
            "toolCall": {
                "name": "run_command",
                "args": {
                    "CommandLine": command,
                    "Cwd": str(workspace),
                },
            }
        }
        if fmt == "agy"
        else {
            "tool_name": "Bash",
            "tool_input": {"command": command},
            "cwd": str(workspace),
        }
    )
    response = adapters.respond(
        fmt, payload, only=frozenset({"secret-path"}), secret_policy="contrib"
    )
    assert response is not None
    if fmt == "agy":
        assert response["decision"] == "deny"
    else:
        assert response["hookSpecificOutput"]["permissionDecision"] == "deny"


@pytest.mark.parametrize(
    ("operand", "home_relative"),
    [
        ("'~/ordinary.txt'", False),
        ('"~/ordinary.txt"', False),
        (r"\~/ordinary.txt", False),
        ("'~'/ordinary.txt", False),
        ("~''/ordinary.txt", False),
        ("~/'ordinary.txt'", True),
        ("~/ordinary.txt", True),
        ("'~'/ordinary.*", False),
        ('"~"/ordinary.*', False),
        (r"\~/ordinary.*", False),
        ("~/ordinary.*", True),
    ],
)
@pytest.mark.parametrize(
    "reader", ["cat", "grep ordinary", "dd if=", "diff --from-file="]
)
def test_reader_resolves_literal_tilde_with_operand_quoting(
    operand: str,
    home_relative: bool,
    reader: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gptme.guards import _secret_strict

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    literal = tmp_path / "~"
    literal.mkdir()
    for directory in (home, literal):
        (directory / "ordinary.txt").write_text("ordinary\n")
    inspected = []
    original = _secret_strict._links_to_cred

    def record(path: str) -> bool:
        inspected.append(path)
        return original(path)

    monkeypatch.setattr(_secret_strict, "_links_to_cred", record)
    command = reader + ("" if reader.endswith("=") else " ") + operand
    assert judge(command, tmp_path) == "allow"
    home_relative = home_relative and reader != "diff --from-file="
    assert str((home if home_relative else literal) / "ordinary.txt") in inspected
    assert str((literal if home_relative else home) / "ordinary.txt") not in inspected


@pytest.mark.parametrize(
    "prefix",
    ["echo cd", "printf pushd", "printf '%s' popd", "VALUE=cd true"],
)
def test_directory_change_words_in_data_preserve_operand_inspection(
    prefix: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.guards import _secret_strict

    ordinary = tmp_path / "ordinary.txt"
    ordinary.write_text("ordinary\n")
    inspected = []
    original = _secret_strict._links_to_cred

    def record(path: str) -> bool:
        inspected.append(path)
        return original(path)

    monkeypatch.setattr(_secret_strict, "_links_to_cred", record)
    assert judge(f"{prefix}; cat ordinary.txt", tmp_path) == "allow"
    assert str(ordinary) in inspected


@pytest.mark.parametrize("prefix", ["cd clean", "! cd clean", "command cd clean"])
def test_directory_changing_commands_still_invalidate_recursive_roots(
    prefix: str, workspace: Path
) -> None:
    assert judge(f"{prefix}; grep -r ordinary .", workspace) == "deny"


@pytest.mark.parametrize("name", ["AGENT", "BOB"])
@pytest.mark.parametrize(
    ("values", "action"), [("1 0", "deny"), ("0 1", "allow"), ("1 1 0", "deny")]
)
def test_last_override_assignment_is_effective(
    name: str, values: str, action: str, workspace: Path
) -> None:
    from gptme.guards import _secret_strict
    from gptme.guards.shell import split_commands

    assignments = " ".join(f"{name}_ALLOW_CREDENTIAL_READ={v}" for v in values.split())
    command = f"{assignments} POSIXLY_CORRECT=1 grep ordinary clean/file.txt"
    assert judge(command, workspace) == action
    simple = _secret_strict._simple_command(split_commands(command)[0])
    assert (simple is None) == (action == "allow")


@pytest.mark.parametrize(
    ("reader", "setting"),
    [
        ("rg", "RIPGREP_CONFIG_PATH"),
        ("grep", "POSIXLY_CORRECT"),
        ("grep", "GREP_OPTIONS"),
    ],
)
@pytest.mark.parametrize(
    "argument", ["{setting}", "prefix_{setting}", "note={setting}", "{setting}=fixture"]
)
def test_reader_setting_names_in_argument_data_are_not_assignments(
    reader: str, setting: str, argument: str, workspace: Path
) -> None:
    command = f"{reader} {argument.format(setting=setting)} clean/file.txt"
    for policy in ("default", "contrib"):
        assert judge(command, workspace, policy=policy) == "allow"


@pytest.mark.parametrize(
    "prefix",
    ["", "export ", "declare -x ", "readonly ", "typeset -x ", "! export "],
)
@pytest.mark.parametrize(
    ("reader", "setting"),
    [
        ("rg", "RIPGREP_CONFIG_PATH"),
        ("grep", "POSIXLY_CORRECT"),
        ("grep", "GREP_OPTIONS"),
    ],
)
def test_reader_environment_assignments_remain_distinct_from_argument_data(
    prefix: str, reader: str, setting: str, workspace: Path
) -> None:
    command = f"{prefix}{setting}=fixture; {reader} ordinary clean/file.txt"
    assert judge(command, workspace) == "deny"


@pytest.mark.parametrize(
    ("command", "default_action"),
    [
        ("cat 'notes=.env'", "deny"),
        ("head 'notes=.env'", "deny"),
        ("tail 'notes=.env'", "deny"),
        ("diff 'notes=.env' clean/file.txt", "allow"),
        ("cat -- '--from-file=.env'", "deny"),
    ],
)
def test_equals_in_literal_filename_does_not_create_an_operand(
    command: str, default_action: str, workspace: Path
) -> None:
    (workspace / "notes=.env").write_text("ordinary\n")
    (workspace / "--from-file=.env").write_text("ordinary\n")
    assert judge(command, workspace) == "allow"
    # The existing default-policy decisions are intentionally unchanged.
    assert judge(command, workspace, policy="default") == default_action


@pytest.mark.parametrize(
    ("command", "supported"),
    [
        (
            "grep -r --exclude-dir=sub KEY sub",
            "grep -r --exclude-dir=sub KEY .",
        ),
        (
            "rg --hidden -g '!sub/**' KEY .",
            "rg --hidden -g '!config.local.toml' KEY .",
        ),
    ],
)
def test_conservative_exclusion_boundary(
    command: str, supported: str, tmp_path: Path
) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "config.local.toml").write_text("name = 'fixture'\n")
    assert judge(command, tmp_path) == "deny"
    assert judge(supported, tmp_path) == "allow"
    assert judge(command, tmp_path, policy="default") == "allow"


@pytest.mark.parametrize(
    "command",
    [
        "shopt -s dotglob; cat *",
        "GLOBIGNORE=x; cat *",
        "export GLOBIGNORE=x; cat *",
        "shopt -s nocaseglob; cat .ENV*",
        "shopt -s globstar; cat **/config*",
        "for i in 1 2; do cat *; shopt -s dotglob; done",
        "shopt -s dotglob; grep KEY *",
        "shopt -s extglob\ncat .@(env)",
        "shopt -s extglob\ncat .+(env)",
        "shopt -s extglob\ncat .!(x)",
    ],
)
def test_a_glob_setting_of_the_shell_makes_globs_reach_more(
    command: str, workspace: Path
) -> None:
    (workspace / "settings").unlink()
    assert judge(command, workspace) == "deny"


def test_an_inherited_glob_setting_counts_too(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (workspace / "settings").unlink()
    # An inherited GLOBIGNORE leaves dotglob off, unlike one set in the shell.
    monkeypatch.setenv("GLOBIGNORE", "x")
    assert judge("cat *", workspace) == "allow"
    monkeypatch.setenv("BASHOPTS", "checkwinsize:dotglob")
    assert judge("cat *", workspace) == "deny"


@pytest.mark.parametrize(
    "command",
    [
        "cat *",
        "shopt -s dotglob; cat clean/*",
        "GLOBIGNORE=x; cat clean/*.txt",
        "shopt -s dotglob; ls *",
    ],
)
def test_a_glob_that_reaches_no_credential_is_allowed(
    command: str, workspace: Path
) -> None:
    (workspace / "settings").unlink()
    assert judge(command, workspace) == "allow"


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("printf ordinary | rg ordinary", "allow"),
        ("printf a | cat | rg -n a | rg a", "allow"),
        ("printf ordinary | rg ordinary .", "deny"),
        ("printf ordinary | rg ordinary settings", "deny"),
        ("printf ordinary | grep -r ordinary", "deny"),
        ("printf ordinary | cat; rg ordinary", "deny"),
        ("printf ordinary | cat && rg ordinary", "deny"),
        ("rg ordinary | cat", "deny"),
    ],
)
def test_only_a_piped_rg_without_files_reads_its_input(
    command: str, expected: str, workspace: Path
) -> None:
    assert judge(command, workspace) == expected


@pytest.mark.parametrize("name", [".ignore", ".gitignore"])
def test_a_byte_order_mark_does_not_hide_an_ignore_negation(
    name: str, workspace: Path
) -> None:
    # ripgrep 15 drops the mark, so the search prints .env.
    (workspace / "sub" / "nested" / "config.local.toml").unlink()
    assert judge("rg SYNTHETIC", workspace) == "allow"
    (workspace / name).write_bytes(b"\xef\xbb\xbf!.env\n")
    assert judge("rg SYNTHETIC", workspace) == "deny"


@pytest.mark.parametrize(
    "command",
    [
        "cd . && cat settings",
        "pushd . >/dev/null; cat settings",
        "cd sub && cat up",
        "cd -- sub && cat up",
        "command cd sub && cat up",
        "cd sub; cd nested; cat ../up",
        "cd clean; cd ../sub && cat up",
        "cd clean; cd -; cat settings",
        "cd missing; cat settings",
        "cd 'sub'; head -n1 ./up",
        "cd sub && dd if=up",
        "cd sub && grep KEY up",
        "cd sub && grep -f up nested/none",
        "for i in 1 2; do cat up; cd sub; done",
        'cd "$PLACE"; cat settings',
        "(cd sub && cat up)",
        "(cd . && cat settings)",
        "cd sub && cat up > copy",
        "('cd' sub; cat up)",
    ],
)
def test_a_credential_link_is_seen_after_a_directory_change(
    command: str, workspace: Path
) -> None:
    (workspace / "sub" / "up").symlink_to("../.env")
    assert judge(command, workspace) == "deny"


def test_a_directory_change_from_an_absolute_or_home_path(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clean = workspace / "clean"
    monkeypatch.setenv("HOME", str(workspace))
    for command in (f"cd {workspace}; cat settings", "cd; cat settings"):
        assert judge(command, clean) == "deny", command
    assert judge("cd ~/sub; cat settings", clean) == "allow"


@pytest.mark.parametrize(
    "command",
    [
        "cd clean && cat file.txt",
        "cd clean && cat settings.txt",
        "cd sub && ls up",
        "cd sub && grep -c KEY up",
        'cd "$PLACE" && cat file.txt',
        "(cd clean && cat file.txt)",
        "cd loop && cat clean/file.txt",
        "for i in 1 2; do cat clean/file.txt; cd clean; done",
    ],
)
def test_ordinary_reads_after_a_directory_change_stay_allowed(
    command: str, workspace: Path
) -> None:
    (workspace / "sub" / "up").symlink_to("../.env")
    (workspace / "loop").symlink_to(".")
    assert judge(command, workspace) == "allow"


@pytest.mark.parametrize(
    "command",
    [
        "CDPATH=sub cd nested && cat up",
        "export CDPATH=sub; cd nested; cat up",
        "export CDPATH=/missing:sub; cd nested; cat up",
        "CDPATH=clean; CDPATH+=:sub; cd nested; cat up",
        "cd clean; CDPATH=../sub cd nested; cat up",
        "(CDPATH='sub'; cd nested; cat up)",
        "for i in 1 2; do cd nested; cat up; CDPATH=sub; done",
        "CDPATH='with space' cd nested; cat up",
        "CDPATH=clean:with\\ space; cd nested; cat up",
        '(CDPATH="with space"; cd nested; cat up)',
    ],
)
def test_cd_can_find_a_folder_through_cdpath(command: str, workspace: Path) -> None:
    for folder in ("sub", "with space"):
        (workspace / folder / "nested").mkdir(parents=True, exist_ok=True)
        (workspace / folder / "nested" / "up").symlink_to("../../.env")
    assert judge(command, workspace) == "deny"
    assert judge(command.replace("cat up", "cat file.txt"), workspace) == "allow"


def test_a_folder_exclusion_that_depends_on_the_locale_proves_nothing(
    workspace: Path,
) -> None:
    # "?" is one byte for grep in the C locale, and "é" has two.
    (workspace / "top" / "é").mkdir(parents=True)
    (workspace / "top" / "é" / ".env").write_text("FIRST=synthetic\n")
    assert judge("grep -r --exclude-dir='?' KEY top", workspace) == "deny"
    assert judge("grep -r --exclude-dir='é' KEY top", workspace) == "allow"


def test_an_inherited_cdpath_counts_too(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (workspace / "sub" / "nested" / "up").symlink_to("../../.env")
    assert judge("cd nested; cat up", workspace) == "allow"
    for value in ("sub", str(workspace / "sub")):
        monkeypatch.setenv("CDPATH", value)
        assert judge("cd nested; cat up", workspace) == "deny", value


def test_inherited_grep_options_can_make_grep_recurse(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GREP_OPTIONS", "-r")
    assert judge("grep KEY .", workspace) == "deny"
    assert judge("rg KEY clean", workspace) == "allow"
    monkeypatch.setenv("GREP_OPTIONS", "--color=auto")
    assert judge("grep ordinary clean/file.txt", workspace) == "allow"


@pytest.mark.parametrize(
    "command",
    ["cat .ENV", "grep KEY .Env.Local", "cat CONFIG.LOCAL.TOML", "env cat .ENV"],
)
def test_credential_names_match_in_any_case(command: str, workspace: Path) -> None:
    assert judge(command, workspace) == "deny"
    assert judge("cat .ENV.EXAMPLE", workspace) == "allow"


def test_too_many_folders_fail_closed(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("gptme.guards._secret_strict._MAX_FOLDERS", 2)
    assert judge("cd clean; cat file.txt", workspace) == "allow"
    assert judge("cd clean; cd ../sub; cat file.txt", workspace) == "deny"
    assert judge("(cd clean; cd ../sub; cat file.txt)", workspace) == "deny"


@pytest.mark.parametrize(
    "command",
    [
        "for i in 1 2; do rg KEY clean; export RIPGREP_CONFIG_PATH=/tmp/c; done",
        "for i in 1 2; do grep KEY clean/file.txt; export POSIXLY_CORRECT=1; done",
        "for i in 1 2; do grep -r KEY clean; cd sub; done",
    ],
)
def test_a_loop_can_change_the_reader_after_it(command: str, workspace: Path) -> None:
    assert judge(command, workspace) == "deny"


@pytest.mark.parametrize(
    "command",
    ["grep KEY clean/file.txt -f", 'grep -f "" clean/file.txt', "grep --file= x"],
)
def test_an_empty_pattern_file_is_not_an_internal_error(
    command: str, workspace: Path
) -> None:
    decision = check(
        command,
        cwd=workspace,
        secret_policy="contrib",
        skip=set(rule_names()) - {"secret-path"},
    )
    assert "failed internally" not in str(decision)
    assert judge(command + " .env", workspace) == "deny"


@pytest.mark.parametrize("prefix", ["A+=1", "A+=", "A[0]=1", "A['x y']+=1", "A=1 B+=2"])
@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("{} cat .env", "deny"),
        ("{} cat settings", "deny"),
        ("{} grep -r ordinary .", "deny"),
        ("{} cd sub; ln -s ../.env up; cat up", "deny"),
        ("ln -s ../.env sub/up; {} cd sub; cat up", "deny"),
        ("{} AGENT_ALLOW_CREDENTIAL_READ=1 cat .env", "allow"),
        ("{} cat clean/file.txt", "allow"),
        ("{} grep -c FIRST .env", "allow"),
    ],
)
def test_every_assignment_form_before_a_command_is_skipped(
    prefix: str, command: str, expected: str, workspace: Path
) -> None:
    assert judge(command.format(prefix), workspace) == expected


def test_an_appended_assignment_before_cd_does_not_hide_it(workspace: Path) -> None:
    (workspace / "sub" / "up").symlink_to("../.env")
    assert judge("A+=1 cd sub; cat up", workspace) == "deny"
    assert judge("CDPATH[0]=sub; cd nested; cat ../up", workspace) == "deny"


@pytest.mark.parametrize("setting", ["GREP_OPTIONS+=-r", "GREP_OPTIONS[0]=-r"])
def test_every_assignment_form_counts_as_a_reader_setting(
    setting: str, workspace: Path
) -> None:
    assert judge(f"{setting} grep ordinary clean", workspace) == "deny"
    assert judge(f"export {setting}; grep ordinary clean", workspace) == "deny"


def test_a_subscript_with_a_space_fails_closed_only_near_a_reader(
    workspace: Path,
) -> None:
    assert judge("A[1 + 2]=1 cat settings", workspace) == "deny"
    assert judge("A[1 + 2]=1 cd clean; cat file.txt", workspace) == "deny"
    assert judge("A[1 + 2]=1; echo done", workspace) == "allow"


@pytest.mark.parametrize("form", ["+=1", "[0]=1"])
def test_only_a_plain_assignment_is_an_override(form: str, workspace: Path) -> None:
    command = f"AGENT_ALLOW_CREDENTIAL_READ{form} cat .env"
    assert judge(command, workspace) == "deny"


@pytest.mark.parametrize(
    ("later", "expected"),
    [("[0]=0", "deny"), ("+=0", "deny"), ("=0", "deny"), ("=1", "allow")],
)
def test_a_later_assignment_takes_the_override_back(
    later: str, expected: str, workspace: Path
) -> None:
    name = "AGENT_ALLOW_CREDENTIAL_READ"
    assert judge(f"{name}=1 {name}{later} cat .env", workspace) == expected


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("grep FIRST *", "deny"),
        ("grep FIRST * -c", "deny"),
        ("cd clean; grep -l FIRST ?*", "deny"),
        ("grep FIRST ./*", "allow"),
        ("grep FIRST -- *", "allow"),
        ("grep FIRST *.txt", "deny"),
        ("grep FIRST file*", "allow"),
    ],
)
def test_a_glob_can_match_a_file_named_like_an_option(
    command: str, expected: str, workspace: Path
) -> None:
    clean = workspace / "clean"
    cwd = workspace if command.startswith("cd") else clean
    assert judge(command, cwd) == "allow"
    (clean / "-r").write_text("ordinary\n")
    assert judge(command, cwd) == expected
