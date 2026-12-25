"""Tests for the credential value-read guard (gptme.guards.credential_read).

Ported from gptme-contrib test_credential_value_read_guard_hook.py.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

from gptme.guards import credential_read as guard

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(autouse=True)
def clean_reader_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    # Ordinary cases must not depend on the developer's reader configuration.
    # Environment-specific cases below explicitly set the settings they test.
    monkeypatch.delenv("POSIXLY_CORRECT", raising=False)
    monkeypatch.delenv("RIPGREP_CONFIG_PATH", raising=False)


@pytest.fixture()
def tree(tmp_path: Path) -> Path:
    """A workspace with a multiline-valued .env, config, and plain sources."""
    (tmp_path / ".env").write_text(
        'FIRST=1\nPRIVATE_KEY="-----BEGIN\nSECOND_SECRET\n-----END"\n'
    )
    (tmp_path / ".env.example").write_text("FIRST=\n")
    (tmp_path / ".envrc").write_text("use flake\n")
    (tmp_path / "app.py").write_text("print('hi')\n")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "config.local.toml").write_text("key = 'v'\n")
    (tmp_path / "clean").mkdir()
    (tmp_path / "clean" / "a.txt").write_text("x\n")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / ".env").write_text("ignored=1\n")
    return tmp_path


def _decision(command: str, cwd: Path | str | None = None) -> str | None:
    reason = guard.evaluate(command, str(cwd) if cwd is not None else None)
    return "deny" if reason is not None else None


def _denied(command: str, cwd: Path | None = None) -> bool:
    return _decision(command, cwd) == "deny"


# --- Denied: value-printing reads of named files -------------------------

NAMED_READS = [
    "cat .env",
    "cat ./.env.local",
    "/bin/cat .env",
    'c"a"t .env',
    r"\cat .env",
    "head -5 .env",
    "tail -n 3 .env",
    "sed -n 1,20p ~/.config/gptme/config.local.toml",
    "awk -F= '{print $2}' .env",
    "grep KEY .env",
    "grep -n KEY .env.staging",
    "rg KEY .env",
    "cd /tmp && tail .env | cut -d= -f2",
    "less /home/agent/workspace/.env",
    "bat config.local.toml",
    'cat "$HOME/.env"',
    # The 'names only' form leaks continuation lines of multiline values.
    "grep -oE '^[A-Z_]+=' .env",
    "grep -o '^SECOND_SECRET' .env",
    # A pipeline stage that reads the file is judged on its own.
    "cat .env | grep -oE '^[A-Z_]+='",
    "rg -L KEY .env",
    "grep -e KEY .env",
    "grep -A2 -c KEY .env",
    "grep -c --context=3 KEY .env",
]


@pytest.mark.parametrize("command", NAMED_READS)
def test_denies_named_value_reads(command: str) -> None:
    assert _denied(command)


# --- Denied: recursive and glob reach without naming the file ------------


def test_multiline_continuation_recursive_grep_is_denied(tree: Path) -> None:
    # The #2909 bypass: the pattern only matches a line without '='.
    assert _denied("grep -rn SECOND_SECRET .", tree)
    assert _denied("grep -R SECOND_SECRET", tree)
    assert _denied("grep -rn SECOND_SECRET " + str(tree), tree)
    assert _denied("grep --recursive SECOND_SECRET .", tree)
    assert _denied("grep -d recurse SECOND_SECRET .", tree)


def test_recursion_reaches_nested_credential_file(tree: Path) -> None:
    assert _denied("grep -rn key sub", tree)
    assert _denied("cd sub && grep -r key .", tree)


def test_glob_reaches_credential_file(tree: Path) -> None:
    assert _denied("cat .e*", tree)
    assert _denied("cat .env*", tree)
    assert _denied("grep SECOND .env?", tree) is False  # no match, no file read
    assert _denied("cat ./.[e]nv", tree)


@pytest.mark.parametrize(
    "command",
    [
        "~/bin/cat .e*",
        "~/.local/bin/rg --hidden SECRET .",
        "$HOME/bin/grep -rn SECOND_SECRET .",
        "~/bin/grep -R SECOND_SECRET",
    ],
)
def test_reader_behind_a_tilde_or_variable_path_gets_reach_analysis(
    command: str, tree: Path
) -> None:
    # A dynamic head still names its program by basename; without a textual
    # credential mention these used to skip the glob and walk checks.
    assert _denied(command, tree)


def test_dynamic_head_that_can_word_split_is_refused_when_a_credential_is_named(
    tree: Path,
) -> None:
    # `X='cat .env '; $X/grep -c K .env` runs `cat .env /grep -c K .env`.
    assert _denied("$X/grep -c K .env", tree)
    assert _denied("$X/grep -c K ./.env", tree)


def test_dynamic_reader_head_without_reach_is_allowed(tree: Path) -> None:
    assert not _denied("~/bin/cat clean/a.txt", tree)
    assert not _denied("$HOME/bin/grep -rn x clean", tree)


def test_rg_reaches_hidden_credential_files_only_when_hidden(tree: Path) -> None:
    assert _denied("rg --hidden SECOND .", tree)
    assert _denied("rg -uu SECOND .", tree)
    assert _denied("rg -. SECOND .", tree)
    # Default rg skips hidden files, so .env is not reached; sub/config.local.toml is.
    assert not _denied("rg SECOND app.py", tree)
    assert not _denied("rg SECOND clean", tree)
    assert _denied("rg key sub", tree)


def test_unresolvable_or_oversized_walk_fails_closed(
    tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _denied('cd "$WORK" && grep -rn foo .', tree)
    monkeypatch.setattr(guard, "_WALK_MAX_ENTRIES", 0)
    assert _denied("grep -rn foo clean", tree)


def test_disappearing_symlink_is_not_evidence_of_safe_reach(
    tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    alias = tree / "clean" / "settings"
    alias.symlink_to("a.txt")

    def failed_readlink(path: str) -> str:
        raise FileNotFoundError(path)

    monkeypatch.setattr(guard.os, "readlink", failed_readlink)
    assert _denied("cat clean/settings", tree)
    assert _denied("grep -R fixture clean", tree)


def test_walk_deadline_covers_file_link_checks(
    tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [0.0]
    monkeypatch.setattr(guard.time, "monotonic", lambda: now[0])

    def slow_link_check(path: str) -> bool:
        now[0] += guard._WALK_MAX_SECONDS + 1
        return False

    monkeypatch.setattr(guard, "_links_to_cred", slow_link_check)
    search = guard._Search("grep", list(guard.split_commands("-R fixture clean")[0]))
    with pytest.raises(guard._Unresolved):
        guard._walk_reaches(str(tree / "clean"), search)


@pytest.mark.parametrize("option", ["--directories recurse", "--directories=recurse"])
def test_long_directories_option_reaches_multiline_value(
    tree: Path, option: str
) -> None:
    assert _denied(f"grep {option} SECOND_SECRET .", tree)


@pytest.mark.parametrize(
    "prefix", ["cd -P sub", "cd -L sub", "cd -- sub", "pushd -- sub"]
)
def test_directory_change_options(tree: Path, prefix: str) -> None:
    assert _denied(f"{prefix} && grep -r key .", tree)


@pytest.mark.parametrize("prefix", ["cd -", "pushd +1", "popd", "cd missing"])
def test_unknown_directory_changes_fail_closed(tree: Path, prefix: str) -> None:
    assert _denied(f"{prefix}; grep -r key .", tree / "clean")


@pytest.mark.parametrize("command", ["grep -r key missing", "rg key missing"])
def test_missing_recursive_root_fails_closed(tree: Path, command: str) -> None:
    assert _denied(command, tree)


@pytest.mark.parametrize(
    "command",
    [
        "dd if=.env",
        "diff --from-file=.env /dev/null",
        "diff --to-file=.env /dev/null",
        "dd if=sub/config.local.toml",
    ],
)
def test_reader_option_and_assignment_paths(tree: Path, command: str) -> None:
    assert _denied(command, tree)


@pytest.mark.parametrize(
    "command",
    [
        "grep -R key links",
        "grep --dereference-recursive key links",
        "rg --hidden --follow key links",
        "rg --hidden -L key links",
    ],
)
def test_following_recursive_search_refuses_symlink_directories(
    tree: Path, command: str
) -> None:
    (tree / "links").mkdir()
    (tree / "links" / "shared").symlink_to(tree / "sub", target_is_directory=True)
    assert _denied(command, tree)
    assert not _denied("grep -r key links", tree)


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("grep --directories recurse SECOND_SECRET .", "SECOND_SECRET"),
        ("cd -P sub && grep -r key .", "key = 'v'"),
        ("dd if=.env", "SECOND_SECRET"),
        ("diff --from-file=.env /dev/null", "SECOND_SECRET"),
        ("grep -R key links", "key = 'v'"),
    ],
)
def test_review_repros_with_real_readers(
    tree: Path, command: str, expected: str
) -> None:
    # Only synthetic fixtures reach these readers. Capture stdout: never replay
    # credential reads against the developer's workspace.
    (tree / "links").mkdir()
    (tree / "links" / "shared").symlink_to(tree / "sub", target_is_directory=True)
    proc = subprocess.run(
        ["bash", "--noprofile", "--norc", "-c", command],
        cwd=tree,
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    assert expected in proc.stdout
    assert _denied(command, tree)


@pytest.mark.parametrize(
    "command",
    [
        "egrep -rn SECOND_SECRET .",
        "fgrep -r SECOND_SECRET .",
        "cat .env{,.local}",
        "cat {.env,/dev/null}",
        "grep SECOND .{env,x}",
        "function f { cat .env; }; f",
        "false && cd clean; grep -rn SECOND_SECRET .",
        "cd clean | true; grep -rn SECOND_SECRET .",
        "F=.env sh -c 'cat \"$F\"'",
    ],
)
def test_second_review_repros(tree: Path, command: str) -> None:
    assert _denied(command, tree)


@pytest.mark.parametrize(
    "command", ["egrep -c KEY .env", "fgrep -q KEY .env", "FOO=1 $EDITOR notes.txt"]
)
def test_second_review_value_free_commands(command: str) -> None:
    assert not _denied(command)


@pytest.mark.parametrize(
    "prefix",
    [
        "if cd ..; then true; fi",
        "{ cd ..; }",
        "command cd ..",
        "builtin cd ..",
        "command -p builtin cd ..",
        "! cd ..",
    ],
)
def test_prefixed_directory_change_invalidates_cwd(tree: Path, prefix: str) -> None:
    command = f"{prefix}; grep -r SECOND_SECRET ."
    proc = subprocess.run(
        ["bash", "--noprofile", "--norc", "-c", command],
        cwd=tree / "clean",
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    assert "SECOND_SECRET" in proc.stdout
    assert _denied(command, tree / "clean")


@pytest.mark.parametrize(
    "option", ["--recur", "--recursiv", "--derefer", "--dir=recurse", "--dir recurse"]
)
def test_abbreviated_grep_recursion_is_refused(tree: Path, option: str) -> None:
    command = f"grep {option} SECOND_SECRET ."
    proc = subprocess.run(
        ["bash", "--noprofile", "--norc", "-c", command],
        cwd=tree,
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    assert "SECOND_SECRET" in proc.stdout
    assert _denied(command, tree)


def test_bash_negated_bracket_glob_is_refused(tree: Path) -> None:
    command = "cat .[^.]*"
    proc = subprocess.run(
        ["bash", "--noprofile", "--norc", "-c", command],
        cwd=tree,
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    assert "SECOND_SECRET" in proc.stdout
    assert _denied(command, tree)


@pytest.mark.parametrize("inherited", [False, True])
def test_posix_grep_environment_is_refused(
    tree: Path, monkeypatch: pytest.MonkeyPatch, inherited: bool
) -> None:
    command = "grep SECOND_SECRET -c .env"
    if inherited:
        monkeypatch.setenv("POSIXLY_CORRECT", "1")
    else:
        monkeypatch.delenv("POSIXLY_CORRECT", raising=False)
        command = "POSIXLY_CORRECT=1 " + command
    proc = subprocess.run(
        ["bash", "--noprofile", "--norc", "-c", command],
        cwd=tree,
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    assert "SECOND_SECRET" in proc.stdout
    assert _denied(command, tree)


@pytest.mark.parametrize("inherited", [False, True])
def test_rg_config_environment_is_refused(
    tree: Path, monkeypatch: pytest.MonkeyPatch, inherited: bool
) -> None:
    (tree / "hidden-only").mkdir()
    (tree / "hidden-only" / ".env").write_text("SECOND_SECRET\n")
    config = tree / "rg.conf"
    config.write_text("--hidden\n")
    command = "rg SECOND_SECRET hidden-only"
    if inherited:
        monkeypatch.setenv("RIPGREP_CONFIG_PATH", str(config))
    else:
        monkeypatch.delenv("RIPGREP_CONFIG_PATH", raising=False)
        command = f"RIPGREP_CONFIG_PATH={config} " + command
    assert _denied(command, tree)
    if shutil.which("rg"):
        proc = subprocess.run(
            ["bash", "--noprofile", "--norc", "-c", command],
            cwd=tree,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        assert "SECOND_SECRET" in proc.stdout


@pytest.mark.parametrize(
    "command",
    [
        "export POSIXLY_CORRECT=1; grep SECOND_SECRET -c .env",
        "RIPGREP_CONFIG_PATH=rg.conf; rg SECOND_SECRET clean",
    ],
)
def test_reader_environment_set_in_prior_segment_is_refused(
    tree: Path, command: str
) -> None:
    assert _denied(command, tree)


@pytest.mark.parametrize(
    "command",
    [
        "export RIPGREP_CONFIG_PATH=/tmp/rgcfg",
        "export POSIXLY_CORRECT=1",
        "export POSIXLY_CORRECT",
        "declare -x RIPGREP_CONFIG_PATH=/tmp/rgcfg",
        "RIPGREP_CONFIG_PATH=/tmp/rgcfg",
        "FOO=1 POSIXLY_CORRECT=1",
        "cd /tmp && export RIPGREP_CONFIG_PATH=/tmp/rgcfg",
        # Heads that still run in the current shell, and keyword segments.
        "command export POSIXLY_CORRECT=1",
        "builtin export POSIXLY_CORRECT=1",
        "eval export POSIXLY_CORRECT=1",
        "eval 'export POSIXLY_CORRECT'",
        "if true; then export POSIXLY_CORRECT=1; fi",
        "command export RIPGREP_CONFIG_PATH=/tmp/rgcfg",
        # `*` then matches dotfiles, which the guard's glob cannot model.
        "shopt -s dotglob",
        "shopt -s dotglob; grep -n K *",
        "eval shopt -s dotglob",
        "GLOBIGNORE=x; cat *",
        "export GLOBIGNORE=x",
        "printf -v GLOBIGNORE x",
        "eval 'GLOBIGNORE=x'",
        "eval 'RIPGREP_CONFIG_PATH=/tmp/rgcfg'",
        "read POSIXLY_CORRECT",
    ],
)
def test_setting_reader_environment_for_later_calls_is_refused(command: str) -> None:
    # gptme's shell keeps exports between calls; a later `rg` would not see it.
    assert guard.evaluate(command) == guard.READER_SETTING_REASON


@pytest.mark.parametrize(
    "command",
    [
        "unset RIPGREP_CONFIG_PATH",
        "echo $POSIXLY_CORRECT",
        "export FOO=1",
        "export PATH=$PATH:/x",
        "shopt -u dotglob",
        "unset GLOBIGNORE",
        # Prose that only mentions an assignment changes no shell state.
        'git commit -m "fix: refuse GLOBIGNORE=x exports"',
        "grep -rn 'POSIXLY_CORRECT=' src",
    ],
)
def test_reading_or_clearing_reader_environment_is_not_a_setting(
    command: str,
) -> None:
    assert guard.evaluate(command) != guard.READER_SETTING_REASON


@pytest.mark.parametrize("command", ['cat .e"nv" 1>&2', r"cat .e\nv > out"])
def test_unsupported_syntax_screen_accounts_for_literal_quoting(command: str) -> None:
    assert _denied(command)


def test_quoted_glob_metacharacters_in_path_do_not_hide_read(tree: Path) -> None:
    (tree / "[work]").mkdir()
    (tree / "[work]" / ".env").write_text("SECOND_SECRET\n")
    command = "cat '[work]'/.e*"
    proc = subprocess.run(
        ["bash", "--noprofile", "--norc", "-c", command],
        cwd=tree,
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    assert "SECOND_SECRET" in proc.stdout
    assert _denied(command, tree)


@pytest.mark.parametrize("option", ["-g '.env'", "--glob=.env", "--glob .env"])
def test_rg_positive_glob_can_reach_hidden_credentials(tree: Path, option: str) -> None:
    (tree / "hidden-only").mkdir()
    (tree / "hidden-only" / ".env").write_text("SECOND_SECRET\n")
    command = f"rg {option} SECOND_SECRET hidden-only"
    assert _denied(command, tree)
    if shutil.which("rg"):
        proc = subprocess.run(
            ["bash", "--noprofile", "--norc", "-c", command],
            cwd=tree,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        assert "SECOND_SECRET" in proc.stdout


def test_glob_in_grep_pattern_position_can_add_file_operands(tree: Path) -> None:
    root = tree / "pattern-glob"
    root.mkdir()
    (root / ".env").write_text("FIRST=1\n")
    (root / ".env.local").write_text("TOKEN=secret.env\n")
    proc = subprocess.run(
        ["bash", "--noprofile", "--norc", "-c", "grep .env*"],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    assert "TOKEN=secret.env" in proc.stdout
    assert _denied("grep .env*", root)


@pytest.mark.parametrize("root", ["$WORK", '"$WORK"', "$PWD", '"$HOME"'])
def test_variable_recursive_root_fails_closed(
    tree: Path, monkeypatch: pytest.MonkeyPatch, root: str
) -> None:
    for variable in ("WORK", "HOME"):
        monkeypatch.setenv(variable, str(tree))
    command = f"grep -rn SECOND_SECRET {root}"
    proc = subprocess.run(
        ["bash", "--noprofile", "--norc", "-c", command],
        cwd=tree,
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    assert "SECOND_SECRET" in proc.stdout
    assert _denied(command, tree)


@pytest.mark.parametrize(
    "command",
    [
        "command grep -rn SECOND_SECRET .",
        "command -p grep -rn SECOND_SECRET .",
        "time grep -rn SECOND_SECRET .",
        "env grep -r SECOND_SECRET .",
        "env FOO=1 grep -r SECOND_SECRET .",
        "nice cat .e*",
        "nohup grep -rn SECOND_SECRET .",
        "timeout 2 grep -rn SECOND_SECRET .",
    ],
)
def test_wrapper_cannot_hide_reader_reach(tree: Path, command: str) -> None:
    proc = subprocess.run(
        ["bash", "--noprofile", "--norc", "-c", command],
        cwd=tree,
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    assert "SECOND_SECRET" in proc.stdout
    assert _denied(command, tree)


@pytest.mark.parametrize(
    "command",
    [
        "builtin cat .e*",
        "command env nice grep -rn SECOND_SECRET .",
        "sudo grep -rn SECOND_SECRET .",
        "env cat app.py",
        "python3 script.py cat",
        'rg key "$WORK"',
    ],
)
def test_conservative_wrapper_and_recursive_root_boundary(
    tree: Path, command: str
) -> None:
    # No sudo/builtin execution: these pin the deliberate refusal boundary,
    # including harmless reader names supplied as wrapper data.
    assert _denied(command, tree)


# --- Allowed: value-free output, loading, and out-of-scope -----------------

ALLOWED_NAMED = [
    "grep -c KEY .env",
    "grep -l SUPABASE_URL .env",
    "grep -q '^OPENROUTER_API_KEY=' .env && echo set",
    "grep -cn KEY .env.local",
    "rg -l KEY .env",
    "rg -q KEY .env",
    "wc -l .env",
    "source .env && ./run.sh",
    "set -a; . .env; set +a; ./run.sh",
    "test -f .env && echo present",
    "ls -la .env",
    "cat .env.example",
    "cat .env.staging.example | head -20",
    "cat .env.local.template",
    "grep foo .envrc",
    "cat .venv/pyvenv.cfg",
    "git commit -m 'document .env loading'",
    "echo .env",
]


@pytest.mark.parametrize("command", ALLOWED_NAMED)
def test_allows_value_free_loading_and_unrelated(command: str) -> None:
    assert not _denied(command)


def test_allows_recursive_search_that_reaches_no_credential_file(tree: Path) -> None:
    assert not _denied("grep -rn foo clean", tree)
    # Directory-change outcomes aren't modeled; use an absolute search root.
    assert _denied("cd clean && grep -rn foo .", tree)
    assert not _denied("cd clean && grep -rn foo " + str(tree / "clean"), tree)
    assert not _denied("grep -rn foo app.py", tree)


def test_recursive_search_honors_excludes(tree: Path) -> None:
    assert not _denied("grep -rn --exclude='.env*' --exclude-dir=sub foo .", tree)
    assert _denied("grep -rn --exclude=.env foo .", tree)  # sub/config.local.toml
    assert not _denied(
        "grep -rn --exclude='.env*' --exclude=config.local.toml foo .", tree
    )
    assert not _denied("rg --hidden -g '!.env*' -g '!config.local.toml' foo .", tree)


@pytest.mark.parametrize("operand", [".env", ".e*", "work/settings"])
@pytest.mark.parametrize("option", ["-g", "--glob", "--glob="])
def test_rg_explicit_operands_ignore_negative_globs(
    aliased: Path, operand: str, option: str
) -> None:
    pattern = "!settings" if operand == "work/settings" else "!.env"
    separator = "" if option.endswith("=") else " "
    command = f"rg {option}{separator}'{pattern}' KEY {operand}"
    if shutil.which("rg"):
        proc = subprocess.run(
            ["bash", "--noprofile", "--norc", "-c", command],
            cwd=aliased,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        assert "KEY=v" in proc.stdout
    assert _denied(command, aliased)


def test_grep_explicit_operands_honor_exclusions(aliased: Path) -> None:
    assert not _denied("grep --exclude=.env KEY .env", aliased)
    assert not _denied("grep --exclude=settings KEY work/settings", aliased)


def test_does_not_walk_git_directory(tree: Path) -> None:
    # Only .git/.env exists under this root: rg skips hidden .git by default,
    # while grep -rn walks .git unless excluded.
    (tree / "only").mkdir()
    (tree / "only" / ".git").mkdir()
    (tree / "only" / ".git" / ".env").write_text("x=1\n")
    assert not _denied("rg foo only", tree)
    assert not _denied("grep -rn --exclude-dir=.git foo only", tree)
    assert _denied("grep -rn foo only", tree)


# --- Wrappers: nested programs are not interpreted --------------------------

WRAPPED = [
    "bash -c 'cat .env'",
    'sh -c "cat .env"',
    "eval 'cat .env'",
    "env cat .env",
    "FOO=1 env cat .env",
    "sudo cat .env",
    "xargs cat .env",
    "find . -name .env -exec cat {} +",
    "ssh host 'cat .env'",
    "python3 -c \"print(open('.env').read())\"",
    "python3.12 -c \"print(open('.env').read())\"",
    "perl -ne print .env",
    "$READER .env",
    "~/bin/cat .env",
]


@pytest.mark.parametrize("command", WRAPPED)
def test_denies_wrapped_credential_reads(command: str) -> None:
    assert _denied(command)


def test_wrapper_without_credential_mention_is_out_of_scope() -> None:
    assert not _denied("bash -c 'echo hi'")
    assert not _denied("env FOO=1 ./run.sh")
    assert not _denied("python3 script.py")
    assert not _denied("find . -name '*.py'")


# --- Unsupported syntax: refused only when a credential file is mentioned ---

UNSUPPORTED_WITH_CRED = [
    "cat .env > /tmp/out",
    "cat < .env",
    "cat \\\n.env",
    "grep KEY $(echo .env)",
    "cat `echo .env`",
    "echo $(cat .env)",
    "(cat .env)",
    "cat .env &",
    "if true; then cat .env; fi",
    'for f in .env; do cat "$f"; done',
    "{ cat .env; }",
    "cat .env <<EOF\nx\nEOF",
    "cat '.env",
    "x=$'\\x41' cat .env",
    "cat ${DIR}/.env",
    "cat .env 'unbalanced",
]


@pytest.mark.parametrize("command", UNSUPPORTED_WITH_CRED)
def test_unsupported_syntax_mentioning_credentials_is_refused(command: str) -> None:
    assert _denied(command)


def test_unsupported_syntax_without_credential_is_out_of_scope() -> None:
    assert not _denied("git commit -F - <<EOF\nmessage\nEOF")
    assert not _denied("echo $(date)")
    assert not _denied("cat file.txt > out.txt")
    assert not _denied("sleep 1 &")
    assert not _denied("cat .envrc > out.txt")


REDIRECT_SUFFIX_BYPASSES = [
    "grep -rn SECOND_SECRET . 2>/dev/null",
    "grep -rn KEY . 2>&1 | head",
    "cat .e* 2>/dev/null",
    "(grep -r X .)",
    'echo "$(cat .e*)"',
    'echo "$(grep KEY 2>&1 -r .)"',
]


@pytest.mark.parametrize("command", REDIRECT_SUFFIX_BYPASSES)
def test_unparseable_reader_that_can_reach_credentials_is_refused(
    command: str, tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tree)
    assert _denied(command)


def test_harmless_redirect_suffix_is_stripped_not_refused(
    tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tree)
    assert not _denied("grep -n print app.py 2>/dev/null")
    assert not _denied("grep -rn print clean 2>&1 | head")
    assert _denied("cat .env 2>/dev/null")


COMMIT_MESSAGE_HEREDOCS = [
    "git commit -m \"$(cat <<'EOF'\nfix: stop using rg and head [bug]\nEOF\n)\"",
    "gh pr create --body \"$(cat <<'EOF'\nrg and ag, grep * too\nEOF\n)\"",
    "git commit -F - <<'EOF'\nuse ack and head [bug]\nEOF",
    "echo 'x;y' && git commit -F - <<'EOF'\nhead [bug]\nEOF",
    "echo 'x\ny' ; gh pr create --body-file - <<'EOF'\nhead [bug]\nEOF",
]


@pytest.mark.parametrize("command", COMMIT_MESSAGE_HEREDOCS)
def test_message_heredoc_mentioning_readers_is_allowed(
    command: str, tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tree)
    assert not _denied(command)


@pytest.mark.parametrize(
    "command",
    [
        "cat > script.py <<'EOF'\nitems = [1, 2]\nEOF",
        "cat <<'EOF' > README.md\nRun it? Yes.\nEOF",
        "tee config.yaml <<'EOF'\nlist: [a, b]\nEOF",
        "cat <<'EOF'\nUse $(ls -A) to list files.\nEOF",
        "(cat VERSION)\nif [ -f x ]; then echo yes; fi",
    ],
)
def test_reader_arguments_do_not_include_later_lines(command: str, tree: Path) -> None:
    assert not _denied(command, tree)


@pytest.mark.parametrize("argument", ["'x;gh y'", "'x\ngit commit -F -'", r"x\;gh\ y"])
def test_quoted_separators_do_not_disguise_heredoc_consumer(
    argument: str, aliased: Path
) -> None:
    command = f"bash -s {argument} <<'EOF'\ngrep -r KEY .\nEOF"
    proc = subprocess.run(
        ["bash", "--noprofile", "--norc", "-c", command],
        cwd=aliased,
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    )
    assert "KEY=v" in proc.stdout
    assert _denied(command, aliased)


@pytest.mark.parametrize(
    "prefix",
    [
        "git commit -m 'fix #12'; bash ",
        "gh issue list --search '#1'; bash ",
        "git commit -m x # note\nbash ",
        'gh issue list # "\nbash ',
    ],
)
def test_uncertain_heredoc_prefix_keeps_body_for_screening(prefix: str) -> None:
    # An uncertain prefix must not become a message-text exemption merely
    # because an earlier command starts with git/gh. No shell is executed.
    command = prefix + "<<'EOF'\nordinary fixture text\nEOF"
    assert guard._drop_printed_heredocs(command) == command


def test_comment_quotes_do_not_disguise_heredoc_consumer(aliased: Path) -> None:
    command = "# \"\nbash -s 'x\";gh y\"\nz' <<'EOF'\ngrep -r KEY .\nEOF"
    proc = subprocess.run(
        ["bash", "--noprofile", "--norc", "-c", command],
        cwd=aliased,
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    )
    assert "KEY=v" in proc.stdout
    assert _denied(command, aliased)


@pytest.mark.parametrize(
    "operand",
    [
        "'my settings'",
        '"my settings"',
        "'my 'settings",
        'my" settings"',
        r"my\ settings",
    ],
)
@pytest.mark.parametrize("quoted_substitution", [False, True])
def test_unparseable_quoted_alias_with_spaces(
    aliased: Path, operand: str, quoted_substitution: bool
) -> None:
    (aliased / "my settings").symlink_to(".env")
    substitution = f"$(cat {operand})"
    command = (
        f'echo "{substitution}"' if quoted_substitution else f"echo {substitution}"
    )
    proc = subprocess.run(
        ["bash", "--noprofile", "--norc", "-c", command],
        cwd=aliased,
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    )
    assert "KEY=v" in proc.stdout
    assert _denied(command, aliased)


@pytest.mark.parametrize("reader", ['c"a"t', "c'a't", r"c\at", '/bin/c"a"t'])
@pytest.mark.parametrize("context", ["{}", "echo $({})", 'echo "$({})"'])
def test_quoted_alias_screen_normalizes_reader_words(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reader: str,
    context: str,
) -> None:
    # Exercise lexical recognition with inert names and a stub predicate;
    # no shell execution or credential fixture is needed for this boundary.
    checked: list[str] = []
    expected = str(tmp_path / "report draft")

    def marked_path(path: str) -> bool:
        checked.append(str(path))
        return str(path) == expected

    monkeypatch.setattr(guard, "_links_to_cred", marked_path)
    command = context.format(f'{reader} "report draft"')
    assert guard._quoted_alias_risk(command, str(tmp_path))
    assert expected in checked
    assert _denied(command, tmp_path)

    monkeypatch.setattr(guard, "_links_to_cred", lambda path: False)
    assert not guard._quoted_alias_risk(command, str(tmp_path))
    assert not _denied(command, tmp_path)


@pytest.mark.parametrize("name", ["my;settings", "my|settings", "my(settings)", ";"])
def test_unparseable_quoted_alias_with_punctuation(aliased: Path, name: str) -> None:
    (aliased / name).symlink_to(".env")
    command = f"echo \"$(cat '{name}')\""
    proc = subprocess.run(
        ["bash", "--noprofile", "--norc", "-c", command],
        cwd=aliased,
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    )
    assert "KEY=v" in proc.stdout
    assert _denied(command, aliased)


HEREDOC_STILL_RISKY = [
    "bash <<'EOF'\nrg KEY\nEOF",
    "bash -s \\\ngit commit -F - <<'EOF'\nrg --hidden KEY .\nEOF",
    "bash -s \\\ngh x --body-file - <<'EOF'\nrg --hidden KEY .\nEOF",
    "bash -s \\\n\\\ngit commit -F - <<'EOF'\nrg --hidden KEY .\nEOF",
    "git commit -m \"$(cat <<'EOF'\nmsg\nEOF\n)\" && rg KEY .",
    "cat <<'EOF'\nmsg\nEOF\ngrep -r KEY .",
    "cat <<'EOF'\nrg KEY\n",
    "cat <<EOF\n$(rg KEY)\nEOF",
    "git commit -F - <<EOF\n$(grep -r KEY .)\nEOF",
    "cat <<EOF\n`cat .e*`\nEOF",
    "cat <<'EOF' | sh\ngrep -r KEY .\nEOF",
    "bash <(cat <<'EOF'\nrg KEY .\nEOF\n)",
    "$(cat <<'EOF'\nrg KEY .\nEOF\n)",
    "gh x -F - <<'EOF' \"\n\"; rg KEY .\nEOF",
    "git commit -F - <<'EOF' \"\n\"; grep -r KEY .\nEOF",
]


@pytest.mark.parametrize("command", HEREDOC_STILL_RISKY)
def test_heredoc_stripping_keeps_runnable_text(
    command: str, tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tree)
    assert _denied(command)


def test_continued_shell_prefix_runs_heredoc_instead_of_committing(
    aliased: Path,
) -> None:
    if not shutil.which("rg"):
        pytest.skip("ripgrep not installed")
    command = "bash -s \\\ngit commit -F - <<'EOF'\nrg --hidden KEY .\nEOF"
    proc = subprocess.run(
        ["bash", "--noprofile", "--norc", "-c", command],
        cwd=aliased,
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    )
    assert "KEY=v" in proc.stdout
    assert _denied(command, aliased)


@pytest.mark.parametrize(
    "command",
    [
        "AGENT_ALLOW_CREDENTIAL_READ=1 grep -n '^#' .env",
        "BOB_ALLOW_CREDENTIAL_READ=1 cat .env",
        "FOO=1 AGENT_ALLOW_CREDENTIAL_READ=1 cat .env",
        "AGENT_ALLOW_CREDENTIAL_READ=1 cat .env > /tmp/out",
    ],
)
def test_model_written_prefix_is_no_override(command: str) -> None:
    assert _denied(command)


def test_reasons_do_not_offer_an_override() -> None:
    for reason in (
        guard.READ_REASON,
        guard.WRAPPER_REASON,
        guard.UNSUPPORTED_REASON,
        guard.UNRESOLVED_REASON,
        guard.READER_SETTING_REASON,
    ):
        assert "ALLOW_CREDENTIAL_READ" not in reason


# --- Reasons never echo the command ----------------------------------------


@pytest.mark.parametrize(
    "command",
    [
        "cat .env # TOPSECRET-marker",
        "cat .env > TOPSECRET-marker",
        "cat .env 'TOPSECRET-marker",
    ],
)
def test_reasons_do_not_echo_command(command: str) -> None:
    reason = guard.evaluate(command)
    assert reason is not None
    assert "TOPSECRET" not in reason


# --- #2949: exclusion syntax, unknown cwd, symlink aliases ----------------


@pytest.mark.parametrize(
    "option",
    [
        "--exclude='.[^e]nv'",
        "--exclude='.[[:digit:]]nv'",
        r"--exclude='.[\-z]nv'",
    ],
)
def test_exclusion_fnmatch_would_misread_is_refused(tree: Path, option: str) -> None:
    # Everything else reachable is excluded, so only the odd pattern decides.
    assert _denied(
        f"grep -r {option} --exclude='*.toml' --exclude='.env?*' SECOND_SECRET .", tree
    )


@pytest.mark.parametrize(
    "command",
    [
        "grep -r --exclude-dir='[^s]ub' --exclude=.env SECOND_SECRET .",
        "rg --hidden -g '!.[^e]nv' -g '!*.toml' -g '!.env?*' SECOND_SECRET",
        "rg --hidden --glob='!.[^e]nv' -g '!*.toml' -g '!.env?*' SECOND_SECRET",
        "grep -c --exclude='[^a]' SECOND_SECRET .env",
    ],
)
def test_other_exclusion_options_are_refused(tree: Path, command: str) -> None:
    assert _denied(command, tree)


def test_plain_exclusions_are_still_honored(tree: Path) -> None:
    assert not _denied(
        "grep -r --exclude='.[!x]nv' --exclude='.env.*' --exclude='*.toml' key .", tree
    )


def _no_cwd(monkeypatch: pytest.MonkeyPatch) -> None:
    def gone() -> str:
        raise FileNotFoundError("cwd deleted")

    monkeypatch.setattr(guard.os, "getcwd", gone)


@pytest.mark.parametrize(
    "command", ["grep -r KEY .", "rg KEY", "cat .e*", "cat .env", "grep -rn KEY"]
)
def test_unavailable_cwd_fails_closed(
    monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    _no_cwd(monkeypatch)
    assert _denied(command)


@pytest.mark.parametrize("command", ["ls", "cat notes.txt", "git status"])
def test_unavailable_cwd_leaves_unrelated_commands_alone(
    monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    _no_cwd(monkeypatch)
    assert not _denied(command)


def test_hook_process_in_deleted_cwd_denies(tmp_path: Path) -> None:
    gone = tmp_path / "gone"
    gone.mkdir()
    result = subprocess.run(
        [
            "bash",
            "-c",
            'cd "$1" && rmdir "$1" && exec "$2" -c "from gptme.guards import credential_read; print(credential_read.evaluate(\'grep -r KEY .\') or \'\')"',
            "_",
            str(gone),
            sys.executable,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == guard.UNRESOLVED_REASON


@pytest.fixture()
def aliased(tmp_path: Path) -> Path:
    """Links to a .env that is itself a link to an unremarkably named file."""
    (tmp_path / "values").write_text("KEY=v\n")
    (tmp_path / ".env").symlink_to("values")
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "settings").symlink_to("../.env")
    (tmp_path / "work" / "again").symlink_to(tmp_path / "work" / "settings")
    return tmp_path


@pytest.mark.parametrize(
    "command",
    [
        "cat work/settings",
        "cat work/again",
        "cat work/sett*",
        "grep KEY work/settings",
        "dd if=work/settings",
        "grep -R KEY work",
        "rg -L KEY work",
        "grep -R --exclude=values KEY work",
    ],
)
def test_symlink_alias_of_credential_file_is_denied(
    aliased: Path, command: str
) -> None:
    assert _denied(command, aliased)


@pytest.mark.parametrize(
    "command",
    [
        # grep -r and rg without -L do not open links met during the walk.
        "grep -r KEY work",
        "rg KEY work",
        # Exclusions apply to the link's own name.
        "grep -R --exclude=settings --exclude=again KEY work",
        "grep -c KEY work/settings",
        "wc -l work/settings",
    ],
)
def test_symlink_alias_unread_or_value_free_is_allowed(
    aliased: Path, command: str
) -> None:
    assert not _denied(command, aliased)


@pytest.mark.parametrize(
    "command",
    [
        'echo "$(cat work/settings)"',
        'echo "$(dd if=work/settings)"',
        "cat<work/settings",
        "cat 0<work/again",
        "(head work/again)",
        "cat work/settings > out.txt",
    ],
)
def test_unparseable_existing_alias_read_is_denied(aliased: Path, command: str) -> None:
    proc = subprocess.run(
        ["bash", "--noprofile", "--norc", "-c", command],
        cwd=aliased,
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    )
    printed = (aliased / "out.txt").read_text() if ">" in command else proc.stdout
    assert "KEY=v" in printed
    assert _denied(command, aliased)


def test_same_command_symlink_creation_is_outside_snapshot_boundary(
    aliased: Path,
) -> None:
    command = "ln -s .env s && cat s"
    # The hook does not simulate mutations or their execution outcomes.
    assert not _denied(command, aliased)
    proc = subprocess.run(
        ["bash", "--noprofile", "--norc", "-c", command],
        cwd=aliased,
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    )
    assert "KEY=v" in proc.stdout
    assert _denied("cat s", aliased)


def test_absolute_alias_is_denied_after_cd(aliased: Path) -> None:
    assert _denied(f"cd /tmp && cat {aliased}/work/settings", aliased)


def test_link_to_directory_named_like_credential_file_is_walked(
    tmp_path: Path,
) -> None:
    (tmp_path / ".env").mkdir()  # a virtualenv, not a values file
    (tmp_path / "venv").symlink_to(".env")
    assert not _denied("grep -r KEY venv", tmp_path)


def test_ordinary_symlink_and_link_loop_are_allowed(tmp_path: Path) -> None:
    (tmp_path / "a").write_text("x\n")
    (tmp_path / "link").symlink_to("a")
    (tmp_path / "loop").symlink_to("loop")
    assert not _denied("cat link loop", tmp_path)


# --- #2949: forms the unparseable path used to allow ----------------------

UNPARSEABLE_REACH = [
    "(/usr/bin/grep -r KEY .)",
    "(grep \\\n -r KEY .)",
    "(gr\\\nep -r KEY .)",
    "cat .en\\\nv",
    "# note\\\nrg KEY > out",
    "(grep --directories recurse KEY .)",
    "(grep -nd recurse KEY .)",
    "(grep KEY . -d recurse)",
    "cat $(ls -A)",
    "cat $(\nls -A\n)",
    "head $(\nfind . -type f\n)",
    "cat `ls -A`",
    "grep K $(find . -type f)",
    "head $(git ls-files)",
    'echo "$(find . -type f -exec cat {} +)"',
    'echo "$(find . -type f -exec /bin/cat {} \\;)"',
    'echo "$(find . -type f | xargs cat)"',
    'echo "$(find . -type f -print0 | xargs -0 -n 1 head)"',
    "cat VERSION $(rg KEY .)",
    # An escaped backslash does not continue the line.
    "echo a\\\\\nrg KEY > out",
    # A continuation must not erase the heredoc terminator Bash honors.
    "git commit -F - <<'EOF'\ntext \\\nEOF\nrg KEY .\nEOF\n",
]


def test_multiline_listing_substitution_reaches_synthetic_credentials(
    aliased: Path,
) -> None:
    command = "cat $(\nls -A\n)"
    proc = subprocess.run(
        ["bash", "--noprofile", "--norc", "-c", command],
        cwd=aliased,
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    assert "KEY=v" in proc.stdout
    assert _denied(command, aliased)


@pytest.mark.parametrize("command", UNPARSEABLE_REACH)
def test_unparseable_unnamed_reach_is_denied(command: str) -> None:
    assert _denied(command)


@pytest.mark.parametrize(
    "command",
    [
        'echo "$(cat VERSION)"',
        'grep -n "$(git rev-parse HEAD)" notes.txt',
        'echo "$(find . -name x | xargs wc -l)"',
        'echo "$(find . -type f -exec wc -l {} +)"',
        "ls $(find . -type d)",
    ],
)
def test_unparseable_without_reader_reach_is_allowed(command: str) -> None:
    assert not _denied(command)


def test_recursive_walk_does_not_skip_unexcluded_dirs(tmp_path: Path) -> None:
    for subdir in ("node_modules/pkg", ".venv"):
        target = tmp_path / subdir
        target.mkdir(parents=True)
        (target / "config.local.toml").write_text("KEY = 'secret'\n", encoding="utf-8")

    assert _denied("grep -rn KEY .", tmp_path)
    assert _denied("grep -rn --exclude-dir=node_modules KEY .", tmp_path)
    assert not _denied(
        "grep -rn --exclude-dir=node_modules --exclude-dir=.venv KEY .", tmp_path
    )


@pytest.mark.parametrize(
    "command",
    [
        "ag KEY .",
        "ag KEY",
        "ack KEY .",
        "ack KEY",
    ],
)
def test_unmodeled_recursive_searchers_denied(tmp_path: Path, command: str) -> None:
    (tmp_path / "config.local.toml").write_text("KEY = 'secret'\n", encoding="utf-8")
    assert _denied(command, tmp_path)


@pytest.mark.parametrize(
    "env", [{"GLOBIGNORE": "x"}, {"BASHOPTS": "cmdhist:dotglob:globasciiranges"}]
)
def test_inherited_dotglob_refuses_a_glob_operand(
    tree: Path, env: dict[str, str]
) -> None:
    # `cat *` expands to .env under dotglob/GLOBIGNORE; glob.glob skips it.
    assert guard.evaluate("cat *", cwd=str(tree), env=env) == guard.UNRESOLVED_REASON
    assert guard.evaluate("cat clean/a.txt", cwd=str(tree), env=env) is None


@pytest.mark.parametrize(
    "command",
    [
        "diff -ruN old new",
        "diff -r old new",
        "diff --recursive old new",
        "diff --recur old new",
        "diff -r -x '*.log' old new",
    ],
)
def test_recursive_diff_reaching_a_credential_file_is_denied(
    tmp_path: Path, command: str
) -> None:
    # diff -r prints differing lines, and all of a one-sided file with -N.
    (tmp_path / "old").mkdir()
    (tmp_path / "new").mkdir()
    (tmp_path / "old" / ".env").write_text("KEY=secret\n", encoding="utf-8")
    assert _denied(command, tmp_path)


def test_recursive_diff_of_clean_trees_and_plain_diff_are_allowed(
    tmp_path: Path,
) -> None:
    (tmp_path / "old").mkdir()
    (tmp_path / "new").mkdir()
    (tmp_path / "old" / "a.txt").write_text("x\n", encoding="utf-8")
    assert not _denied("diff -ruN old new", tmp_path)
    assert not _denied("diff old/a.txt new/a.txt", tmp_path)


@pytest.mark.parametrize(
    "command",
    [
        "grep --color=never TODO src/a.py",
        "grep -rn --include='*.py' foo src",
        "rg --no-heading foo src",
        "rg --max-count=5 --type=py foo src",
        "diff -r -x '*.log' src src",
        "diff -ru --exclude=*.pyc src src",
        "diff -r -U 3 src src",
    ],
)
def test_reach_neutral_options_do_not_make_a_clean_search_unresolvable(
    tmp_path: Path, command: str
) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x\n", encoding="utf-8")
    assert not _denied(command, tmp_path)


@pytest.mark.parametrize(
    "command",
    [
        "grep --color=never -rn KEY .",
        "grep -rn --include='*.py' KEY .",
        "rg --no-heading --hidden KEY .",
        "diff -r -x '*.log' old new",
        "diff -ru --exclude=*.pyc old new",
    ],
)
def test_reach_neutral_options_still_deny_a_reachable_credential(
    tmp_path: Path, command: str
) -> None:
    for d in ("old", "new"):
        (tmp_path / d).mkdir()
    (tmp_path / "old" / ".env").write_text("KEY=secret\n", encoding="utf-8")
    (tmp_path / ".env").write_text("KEY=secret\n", encoding="utf-8")
    assert _denied(command, tmp_path)


@pytest.mark.parametrize(
    "command",
    [
        "rg --type py foo src",
        "rg --max-count 5 foo src",
        "grep -rn --include '*.py' foo src",
        "diff -r --exclude '*.pyc' src src",
    ],
)
def test_separate_value_of_a_neutral_option_is_not_a_path(
    tmp_path: Path, command: str
) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x\n", encoding="utf-8")
    assert not _denied(command, tmp_path)


@pytest.mark.parametrize(
    "command",
    ["diff -r --from-file .env src", "diff -rN --to-file=.env src"],
)
def test_recursive_diff_from_to_file_credential_is_denied(
    tmp_path: Path, command: str
) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / ".env").write_text("KEY=secret\n", encoding="utf-8")
    assert _denied(command, tmp_path)


def test_no_messages_keeps_a_names_only_search_value_free(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("KEY=secret\n", encoding="utf-8")
    assert not _denied("grep -l --no-messages KEY .env", tmp_path)


def test_exclude_from_file_never_hides_a_credential(tmp_path: Path) -> None:
    # The command can empty the exclude file before grep reads it.
    (tmp_path / ".env").write_text("KEY=secret\n", encoding="utf-8")
    (tmp_path / "ex").write_text(".env\n", encoding="utf-8")
    assert _denied("cp /dev/null ex && grep -rn --exclude-from=ex KEY .", tmp_path)
    assert _denied("grep -rn --exclude-from ex KEY .", tmp_path)


def test_later_include_can_re_include_an_excluded_credential(tmp_path: Path) -> None:
    nested = tmp_path / "a" / "b" / "c"
    nested.mkdir(parents=True)
    (nested / ".env").write_text("KEY=secret\n", encoding="utf-8")
    assert _denied("grep -rn --exclude='.e*' --include='.en?' KEY .", tmp_path)
    assert not _denied("grep -rn --exclude='.e*' KEY .", tmp_path)
