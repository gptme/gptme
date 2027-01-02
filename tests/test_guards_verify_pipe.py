"""Tests for the verification-pipeline guard (gptme.guards.verify_pipe).

Ported from gptme-contrib test_verify_pipe_before_commit_guard_hook.py.
"""

from __future__ import annotations

import shutil
import subprocess
import time
from typing import TYPE_CHECKING

import pytest

from gptme.guards import shell as shell_tokens
from gptme.guards import verify_pipe as guard

if TYPE_CHECKING:
    from pathlib import Path

MASKED = guard.MASKED_REASON
UNSUPPORTED = guard.UNSUPPORTED_REASON


# --- Shared tokenizer: pipeline structure and redirections ------------------


def _shape(command: str) -> list[tuple[list[list[str]], str]]:
    return [
        ([[w.value for w in stage] for stage in p.stages], p.separator)
        for p in shell_tokens.split_pipelines(command, redirects=True)
    ]


def test_split_pipelines_keeps_list_operators() -> None:
    assert _shape("printf '%s' 'a|b' |\n cat && echo y || echo n; echo z") == [
        ([["printf", "%s", "a|b"], ["cat"]], "&&"),
        ([["echo", "y"]], "||"),
        ([["echo", "n"]], ";"),
        ([["echo", "z"]], ""),
    ]


@pytest.mark.parametrize(
    ("command", "words"),
    [
        ("pytest 2>&1 | tail", [["pytest"], ["tail"]]),
        ('pytest > "$LOG" 2>&1', [["pytest"]]),
        ("pytest >> log 2> err < in", [["pytest"]]),
        ("pytest &> log", [["pytest"]]),
        ("pytest &>> log", [["pytest"]]),
        ("pytest >&2", [["pytest"]]),
        ("pytest >| log", [["pytest"]]),
        ("pytest 2>|log | tail", [["pytest"], ["tail"]]),
    ],
)
def test_redirections_are_consumed(command: str, words: list[list[str]]) -> None:
    assert [stages for stages, _ in _shape(command)] == [words]


@pytest.mark.parametrize(
    "command",
    [
        "cat <<EOF\nx\nEOF",
        "cat <<< x",
        "diff <(a) b",
        "a >(b)",
        "a &>| b",
        "a >>| b",
        "a >&| b",
        "a |& b",
        "x>y",
        "a >",
        "a > ; b",
        "a |",
        "&& b",
        "a && || b",
        "a & b",
    ],
)
def test_unsupported_redirection_and_operator_forms(command: str) -> None:
    with pytest.raises(shell_tokens.Unsupported):
        shell_tokens.split_pipelines(command, redirects=True)


def test_redirections_stay_refused_without_opt_in() -> None:
    with pytest.raises(shell_tokens.Unsupported):
        shell_tokens.split_commands("pytest 2>&1")
    with pytest.raises(shell_tokens.Unsupported):
        shell_tokens.split_pipelines("pytest &> log")


# --- `>|` writes a file even under noclobber; it is not a pipe (#7661) -------


@pytest.mark.parametrize(
    "command",
    [
        "pytest -q >| log && git push",
        "pytest -q >|log && git push",
        "pytest -q 2>| err && git push",
        "pytest -q 1>|log 2>&1 && git commit -m x",
        "pytest -q \\\\>| log && git push",  # an escaped backslash, then `>|`
        # Outside the grammar: the text fallback reads `>|` as a redirect too.
        "(pytest -q >| log) && git push",
        "{ pytest -q 2>| err; } && git push",
    ],
)
def test_clobber_redirection_is_not_a_pipe(command: str) -> None:
    assert guard.evaluate(command) is None


@pytest.mark.parametrize(
    ("command", "reason"),
    [
        ("pytest -q | tee log && git push", MASKED),
        ("pytest -q >| log | tail && git push", MASKED),
        ("pytest -q 2>| err | tee log && git push", MASKED),
        # A quoted or escaped `>` is a word, so the bar after it is a pipe.
        ("pytest -q \\>| tee log && git push", MASKED),
        ("pytest -q '>'| tee log && git push", MASKED),
        ("(pytest -q \\>| tee log) && git push", UNSUPPORTED),
        ("(pytest -q '>'| tee log) && git push", UNSUPPORTED),
        ("(pytest -q 2>| err | tee log) && git push", UNSUPPORTED),
        # Bash rejects these, so their bar is not read as a redirect.
        ("pytest -q &>| tee log && git push", UNSUPPORTED),
        ("pytest -q >>| tee log && git push", UNSUPPORTED),
    ],
)
def test_pipe_next_to_clobber_redirection_still_denies(
    command: str, reason: str
) -> None:
    assert guard.evaluate(command) == reason


def test_rewrite_keeps_clobber_redirection() -> None:
    command = "pytest -q >| log | tail && git push"
    assert guard.rewrite(command) == (
        "{ ( set -o pipefail; pytest -q >| log | tail ); "
        "case $? in 0) ;; *) exit $? ;; esac; } && git push"
    )


# --- Acceptance cases from gptme/gptme-contrib#2930 and #2941 ----------------


def test_unbuffered_python_module_pytest_is_masked() -> None:
    # #2941 P1: the verification-word table missed ``python3 -u -m pytest``.
    assert guard.evaluate("python3 -u -m pytest | tail && git push") == MASKED


def test_keyword_compound_publication_is_refused() -> None:
    command = "if true; then pytest; fi | tail; git push"
    assert guard.evaluate(command) == UNSUPPORTED


def test_backgrounded_pipefail_is_not_parent_state() -> None:
    # #2909 P1: ``set -o pipefail &`` runs in a background subshell.
    command = "set -o pipefail & pytest | tail -1 && git commit -m x"
    assert guard.evaluate(command) == UNSUPPORTED


# --- Masked pipelines --------------------------------------------------------


@pytest.mark.parametrize(
    "command",
    [
        "pytest -q | tail -1 && git commit -m sample",
        "git diff --check | cat && git commit -m x",
        "git diff --exit-code | cat && git push",
        "git diff --exit-c | cat && git push",
        "git diff --quiet | cat && git push",
        "git diff --no-index expected actual | cat && git push",
        "git ls-files --error-unmatch missing.txt | cat && git commit -m x",
        "git ls-files --error-unmat missing.txt | cat && git commit -m x",
        'action=push; pytest | cat && git "$action"',
        'pytest | cat && git "$action"',
        "jq -e '.success == true' result.json | cat && git push",
        "pytest -q | tail -1; git commit -m sample",
        "pytest -q | tail -1 || git push",
        "pytest -q | tail -1\ngit push",
        "set -o pipefail; pytest | cat && echo ok; git push",
        "set -o pipefail; pytest | cat && echo ok || git push",
        "pytest 2>&1 | tail -5 && git commit -m sample",
        "npm --prefix web run test:unit | cat && git push",
        "uvx --from ruff ruff check . | cat && git push",
        "timeout 60 env FOO=1 nice -n 5 pytest | cat && git -C repo commit",
        "FOO=1 grep x f | cat && git push",
        "/usr/bin/cat f | cat && git push",
        "./run-tests | cat && git push",
        "$RUNNER | cat && git push",
        "pytest | cat && env git push",
        "pytest | cat && $GIT push",
        "pytest | cat && g'i't pu\\sh",
        "pytest | cat && gh -R owner/repo pr create --fill",
        "pytest | cat && gh pr merge 12 --squash",
        "cd pkg && pytest | cat && cd .. && git commit -m x",
    ],
)
def test_denies_masked_pipeline_before_publication(command: str) -> None:
    assert guard.evaluate(command) == MASKED


@pytest.mark.parametrize("prefix", ["", "set -o pipefail; "])
@pytest.mark.parametrize(
    "command",
    [
        "pytest | git commit -F -",
        "pytest | cat | git commit -F -",
        "git push | pytest",
        "git commit -m x | git push",
    ],
)
def test_publication_inside_a_pipeline_with_a_check(prefix: str, command: str) -> None:
    assert guard.evaluate(prefix + command) == MASKED


# --- Pipefail proof ----------------------------------------------------------


def _pipefail(command: str) -> list[bool]:
    pipelines = shell_tokens.split_pipelines(command, redirects=True)
    result: list[bool] = guard._pipefail_before(pipelines)
    return result


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("set -o pipefail; printf x | cat", [False, True]),
        ("set -euo pipefail &&\n printf x | cat", [False, True]),
        ("set -e -o pipefail; printf x | cat", [False, True]),
        ("set -o pipefail; set +o pipefail; printf x | cat", [False, True, False]),
        ("printf '%s' 'set -o pipefail'; cat", [False, False]),
        ("set -o pipefail | cat; cat", [False, False]),
        ("set -o pipefail; true | set +o pipefail; cat", [False, True, False]),
        ("true && set -o pipefail; cat", [False, False, False]),
        ("true && set -o pipefail && cat", [False, False, True]),
        ("true && set -o pipefail && a || b", [False, False, True, False]),
        ("true || set -o pipefail; cat", [False, False, False]),
        ("set -o pipefail; true && set +o pipefail; cat", [False, True, True, False]),
        ("set -oe pipefail; cat", [False, False]),
        # Option parsing stops at the first positional word.
        ("set -e x -o pipefail; cat", [False, False]),
        ("set -- -o pipefail; cat", [False, False]),
        ("set -o $OPT; cat", [False, False]),
        ("set -o pipefail; source env.sh; cat", [False, True, False]),
        ("set -o pipefail; shopt -u -o pipefail; cat", [False, True, False]),
        ("X=1 set -o pipefail; cat", [False, False]),
    ],
)
def test_pipefail_state_across_foreground_commands(
    command: str, expected: list[bool]
) -> None:
    assert _pipefail(command) == expected


@pytest.mark.parametrize(
    "command",
    [
        "set -o pipefail; pytest | tail -1 && git commit -m x",
        "set -euo pipefail\npytest 2>&1 | tail && git push",
        "cd pkg && set -o pipefail && pytest | tail && git push",
        "set +o pipefail && set -o pipefail && pytest | cat && git push",
        "set -o pipefail; pytest | cat && echo ok && git push",
        "set -o pipefail; pytest | cat && git push; echo done",
        "set -o pipefail; (pytest | tail) && git push",
        "set -o pipefail; [ a != b ] && (pytest | tail) && git push",
    ],
)
def test_proven_pipefail_allows(command: str) -> None:
    assert guard.evaluate(command) is None


@pytest.mark.parametrize(
    "command",
    [
        "true || set -o pipefail; pytest | tail && git push",
        "set -o pipefail | cat; pytest | tail && git push",
        "set -o pipefail; set +o pipefail; pytest | tail && git push",
        "cd pkg && set -o pipefail; pytest | tail && git push",
        "set -e x -o pipefail; pytest | tail && git push",
        "set -o pipefail < /nonexistent/guard-input; pytest | tail && git push",
        "set -o pipefail > /nonexistent/guard-output; pytest | tail && git push",
        "2>&9 set -o pipefail; pytest | tail && git push",
        "shopt -s lastpipe; set -o pipefail; true | set +o pipefail; pytest | cat && git push",
        "set -o pipefail -1; pytest | tail && git push",
        "set -o pipefail --invalid; pytest | tail && git push",
        "set -z -o pipefail; pytest | tail && git push",
        "set -zo pipefail; pytest | tail && git push",
        "set -o not-a-bash-option -o pipefail; pytest | tail && git push",
    ],
)
def test_unproven_pipefail_still_denies(command: str) -> None:
    assert guard.evaluate(command) == MASKED


@pytest.mark.parametrize(
    "command",
    [
        "set -o pipefail; ! (pytest | tail) && git push",
        "set -o pipefail; echo ok && ! (pytest | tail) && git push",
        "set -o pipefail; ! (echo ok && pytest | tail) && git push",
    ],
)
def test_negation_defeats_the_pipefail_proof(command: str) -> None:
    # `!` turns the failure pipefail exposes into success, so git push still runs.
    assert guard.evaluate(command) == UNSUPPORTED


@pytest.mark.parametrize(
    "change",
    [
        "command set +o pipefail",
        "builtin set +o pipefail",
        "command builtin set +o pipefail",
        "eval set +o pipefail",
        'eval "$X"',
        '"$RUNNER" +o pipefail',
    ],
)
def test_indirect_option_changes_invalidate_pipefail(change: str) -> None:
    command = f"set -o pipefail; {change}; pytest | tail && git commit -m x"
    assert guard.evaluate(command) == (
        UNSUPPORTED if change.startswith("eval") else MASKED
    )
    assert _pipefail(command) == [False, True, False, False]


@pytest.mark.parametrize("separator", [";", "\n", "||"])
@pytest.mark.parametrize("middle", ["", "true && "])
def test_pipefail_requires_success_chain_to_later_action(
    separator: str, middle: str
) -> None:
    command = f"set -o pipefail; pytest | cat {separator} {middle}git push"
    assert guard.evaluate(command) == MASKED


@pytest.mark.parametrize(
    "producer",
    [
        "grep -q PASSED report.txt",
        "grep -Eq PASSED report.txt",
        "egrep --quiet PASSED report.txt",
        "fgrep --silent PASSED report.txt",
        "rg -q PASSED report.txt",
        "sort -c CODEOWNERS",
        "sort -C CODEOWNERS",
        "sort --check=quiet CODEOWNERS",
        "git rev-parse --verify HEAD",
        "git rev-parse --ver HEAD",
        "find tests -name 'test_*.py' -exec pytest {} +",
        "find tests -execdir pytest {} +",
    ],
)
def test_explicit_check_modes_are_not_benign(producer: str) -> None:
    assert guard.evaluate(f"{producer} | cat && git push") == MASKED


# --- Allowed -----------------------------------------------------------------


@pytest.mark.parametrize(
    "command",
    [
        "pytest -q | tail -1",
        "pytest -q | tail -1 && echo ok",
        "pytest -q > log 2>&1 && git commit -m x",
        "pytest -q && git commit -m x",
        "git diff --stat | tail -3 && git commit -m x",
        "git status --short | head; git push",
        "git log --oneline | head -5 && git push",
        "printf '%s\\n' msg | git commit -F -",
        "echo msg | tee m.txt | git commit -F -",
        "grep -E 'a|b' notes | sort | uniq && git push",
        "git push && pytest | tail",
        "echo 'pytest | tail && git push'",
        "ls | head",
        "for f in a b; do pytest $f | tail; done",
        "cat $(ls) | head",
        # Reading a repo publishes nothing, whatever syntax surrounds it.
        "F=$(git ls-files | grep manager.rs); sed -n 1,20p $F",
        'cd "$(git rev-parse --show-toplevel)" && pytest | head',
        'pytest | tail; git -C "$WT" status',
        "cat >> notes.md <<'EOF'\n(then commit | push)\nEOF\nls | head",
        "sed -n 1,9p f | head; git commit -m x",
        "find . -name '*.py' | head && git push",
    ],
)
def test_allows(command: str) -> None:
    assert guard.evaluate(command) is None


# --- Unsupported syntax in a relevant command ---------------------------------


@pytest.mark.parametrize(
    "command",
    [
        "pytest | tail && (git push)",
        "{ pytest | tail; } && git push",
        'pytest | tail && git commit -m "$(date)"',
        "pytest | tail <<EOF && git push\nx\nEOF",
        "pytest |& tail && git push",
        "pytest | tail \\\n && git push",
        "for f in a; do pytest | tail; done && git push",
        "! pytest | tail && git push",
        "pytest | { git push; }",
        "bash -c 'pytest | tail' && git push",
        "sh -c 'pytest | tail && git push'",
        "eval 'pytest | tail' && git push",
        "pytest | tail && bash -c 'git push'",
        "(cd web && npx vitest run 2>&1 | tail -5); git add a && git commit -m x",
        "(pytest -q; ruff check .) 2>&1 | tail -3; git push",
        "if [ -f x ]; then make test; fi | tail -3; git push",
        "while ! git push; do pytest | tail -1; done",
        'git commit -m "$(pytest | tail -1)"',
        "D=$(pwd); .venv/bin/python -m pytest | tail -1; git push",
        "D=$(pwd); find . -name 'test_*' -exec pytest {} + | tail; git push",
        "D=$(pwd); npm --prefix web run test:unit | tail; git push",
        # pipefail alone does not stop what follows a `;`.
        "set -o pipefail; (pytest | tail -1); git push",
        "set -euo pipefail; set +e; (pytest | tail -1); git push",
        "D=$(pwd); set -euo pipefail; pytest | tail -1 && echo ok; git push",
        # An unknown check in plain syntax, next to a keyword that changes nothing.
        "./run-tests | tail -1; git push; [[ -f x ]] && echo y",
        "time ls; ./run-tests | tail -1; git push",
        "time ./run-tests | tail -1 && git push",
        "{ ./run-tests | cat; } && git push",
        # A variable can hold the option letter that turns pipefail off.
        'set -o pipefail; flag=o; set +"$flag" pipefail; (pytest | tail) && git push',
        # A loop can run the publication before the check, then again after it.
        "set -o pipefail; until git push; do pytest | tail; done",
        "{ ./run-tests | cat; }; git push",
        "set -euo pipefail; if pytest | tail; then echo ok; fi; git push",
        "trap 'set +o pipefail' DEBUG; set -o pipefail; pytest | cat && git push",
        "D=$(pwd); pytest | tail && git commit -m 'Document PIPESTATUS'",
        "D=$(pwd); pytest | tail; echo PIPESTATUS; git push",
        "D=$(pwd); false && set -o pipefail; pytest | tail && git push",
        "set -e x -o pipefail; (pytest | tail -1) && git push",
        "set -- -o pipefail; (pytest | tail -1) && git push",
        "set -o bogus -o pipefail; (pytest | tail -1) && git push",
        "set -o pipefail; bash -c 'pytest | tail && git push'",
        "set -o pipefail; /bin/bash -c 'pytest | tail && git push'",
        "set -o pipefail; /usr/bin/env sh -c 'pytest | tail && git push'",
        "set -o pipefail; (pytest | git commit -F -)",
        'git commit -m "$(cd repo; pytest | tail -1)"',
        'set -o pipefail; git commit -m "$(pytest | tail -1)"',
        'set -o pipefail; git commit -m "`pytest | tail -1`"',
        # The check's pipe is in the substitution; a later pipe is outside it.
        'set -o pipefail; git commit -m "$(pytest | tail)" | cat',
        'set -o pipefail; echo "$(pytest | tail)" | ruff check . | cat && git push',
        "set -o pipefail; git commit -F <(pytest | tail)",
        "set -o pipefail; (pytest | git push | cat)",
        'set -o pipefail; git commit -m "$(cd repo; pytest | tail -1)"',
        "(pytest>logs/results.txt | tail) && git push",
        "pytest>logs/results.txt | tail && git push",
        'cd repo; git commit -m "$(cd a; pytest | tail -1)"',
        "set -o pipefail; (pytest | tail) && (ruff check . | git commit -F -)",
        "./run-tests | cat && git push; echo bash",
        "if false; then set -o pipefail; fi; pytest | tail && git push",
        # Reading the status alone is not proof that publication depends on it.
        "pytest | tail -1; [ ${PIPESTATUS[0]} = 0 ] && git push",
        "set -o pipefail; time set +o pipefail; pytest | cat && git push",
        "set -o pipefail; time set +o pipefail; ./run-tests | cat && git push",
        "set -o pipefail; source env.sh; pytest | tail && git push",
        "set -o pipefail; . env.sh; pytest | tail && git push",
        "pytest>test.log | tail && git push",
    ],
)
def test_refuses_relevant_unsupported_syntax(command: str) -> None:
    assert guard.evaluate(command) == UNSUPPORTED


@pytest.mark.parametrize(
    "command",
    [
        "git diff --exit-code | cat && git push; bash -c true",
        "./run-tests | cat && git push; trap 'rm -f tmp' EXIT",
        "trap 'rm -f tmp' EXIT; ./run-tests | cat && git push",
    ],
)
def test_masked_pipeline_beside_outside_stage_still_blocked(
    command: str,
) -> None:
    assert guard.evaluate(command) == MASKED


@pytest.mark.parametrize(
    "command",
    [
        'git commit -m "$(cat msg)"',
        "(cd repo && git push)",
        "git push &",
        "if git diff --cached --quiet; then echo none; else git commit -m x; fi",
        "for r in a b; do git -C $r push; done",
        "{ git add f; git commit -m x; }",
    ],
)
def test_unsupported_syntax_without_a_masking_pipe_is_out_of_scope(
    command: str,
) -> None:
    assert guard.evaluate(command) is None


@pytest.mark.parametrize(
    "command",
    [
        # No known check is piped, so the unread syntax hides nothing likely.
        "ls | grep sh && git push",
        "pip list | grep bash; git push",
        # A package named like a check is shown, not run.
        "D=$(pwd); pip show pytest | head; git push",
        "D=$(pwd); python -m pip show pytest | head -3; git push",
        "D=$(pwd); uv pip install ruff | tail -1; git push",
        "grep -rn eval src | head -5 && git commit -m x",
        'B=$(git branch --show-current); git log | head -3; git push origin "$B"',
        "for f in a b; do wc -l $f | cut -d' ' -f1; done; git push",
        "(cd x && grep -rn pytest . | head); git push",
        'gh pr create --title "$(cat t)" --body "run pytest" 2>&1 | tail -1',
        "D=$(pwd); pytest -q; git log | head -1; git push",
        "D=$(pwd); git diff --name-only | xargs ruff check && git push",
        # A script written to a file or read by python is not this shell's code.
        "python3 - <<'E'\nx = 'pytest | tail'\nE\nD=$(pwd); git push",
        # Nothing is published after the check.
        "git push; (pytest | tail -1)",
        # The command handles the hidden status itself.
        "set -euo pipefail; (pytest | tail -1) && git push",
        "set -o pipefail; (pytest | tail -1) && git push",
        "set -o pipefail; (pytest | tail -1) && (ruff check . | tail -1) && git push",
        "set -o pipefail; (pytest tests/bash/ | tail -1) && git push",
        'git push; echo "$(cd repo; pytest | tail -1)"',
        "(cat </tmp/pytest | tail) && git push",
    ],
)
def test_unread_syntax_is_refused_only_for_a_known_check(command: str) -> None:
    assert guard.evaluate(command) is None


@pytest.mark.parametrize(
    "unit",
    ["make ", "( ", ") | ", "$(", "`x` | ", "set -o ", "pytest $( | x; ", "a() { "],
)
def test_unread_syntax_is_judged_in_linear_time(unit: str) -> None:
    start = time.perf_counter()
    guard.evaluate(f"$(x) git status; {unit * 8000} | x; git push")
    assert time.perf_counter() - start < 2


def test_reasons_never_echo_the_command() -> None:
    secret = "sk-test-0123456789"
    for command in (
        f"pytest {secret} | tail && git push",
        f'pytest | tail && git commit -m "$({secret})"',
    ):
        reason = guard.evaluate(command)
        assert reason is not None and secret not in reason


# --- Entry points: subprocess JSON and in-process main ----------------------


@pytest.mark.parametrize(
    "command",
    [
        # A `|` only inside quoted message text is data, not a pipeline.
        "gh pr create --title t --body \"$(cat <<'EOF'\n| a | b |\n|---|---|\nEOF\n)\"",
        "git commit -F - <<'EOF'\nfeat: x | y\nEOF",
        "git commit -m \"$(cat <<'EOF'\nfeat: a | b\nEOF\n)\" -m 'a|b'",
        "git commit -m 'feat: a | b'",
    ],
)
def test_pipe_in_quoted_message_text_is_allowed(command: str) -> None:
    assert guard.evaluate(command) is None


def test_real_pipe_beside_a_heredoc_message_is_still_refused() -> None:
    command = "pytest -q | tail -3; git commit -F - <<'EOF'\nfeat: x\nEOF"
    assert guard.evaluate(command) == guard.MASKED_REASON


def test_data_option_quote_cannot_hide_a_real_pipe() -> None:
    command = 'echo " -m \'"; (pytest | tail) && git push; echo "\'"'
    assert guard.evaluate(command) == guard.UNSUPPORTED_REASON


@pytest.mark.parametrize(
    "command",
    [
        "git commit -F - <<'EOF'; pytest | tail && git commit -m \"$(date)\"\nmsg\nEOF",
        "git commit -F - <<'EOF'; pytest | tail && bash -c 'git push'\nmsg\nEOF",
    ],
)
def test_heredoc_header_line_is_live_code(command: str) -> None:
    # Text after `<<'EOF'` on the same line runs; only the body is data.
    assert guard.evaluate(command) is not None


@pytest.mark.parametrize(
    "command",
    [
        "bash <<'EOF'\npytest -q | tail -1 && git commit -m x\nEOF",
        "sh <<'EOF'\npytest | tail && git push\nEOF",
        "env bash <<'EOF'\npytest | tail && git push\nEOF",
        "source /dev/stdin <<'EOF'\npytest | tail && git push\nEOF",
        "cat <<'EOF' | bash\npytest | tail && git push\nEOF",
    ],
)
def test_masked_pipeline_in_a_heredoc_fed_to_a_shell_is_refused(command: str) -> None:
    # The body is code when a shell reads it, so a pipe in it is not message text.
    assert guard.evaluate(command) == guard.UNSUPPORTED_REASON


@pytest.mark.parametrize(
    "command",
    [
        "ssh host <<'EOF'\npytest | tail && git push\nEOF",
        "ssh host 'bash -s' <<'EOF'\npytest | tail && git push\nEOF",
        "sudo -s <<'EOF'\npytest | tail && git push\nEOF",
        "fish <<'EOF'\npytest | tail && git push\nEOF",
    ],
)
def test_heredoc_fed_to_any_other_consumer_is_not_message_text(command: str) -> None:
    assert guard.evaluate(command) == guard.UNSUPPORTED_REASON


@pytest.mark.parametrize(
    "unit",
    ["gh pr ", "git ", "$a ", "git -C a ", "-C git ", "--git-dir ", "-C ", "-x "],
)
def test_screen_is_linear_in_the_command_length(unit: str) -> None:
    # 200 kB finishes in milliseconds; a backtracking pattern would take minutes.
    command = "git " + unit * (200_000 // len(unit)) + "| cat"
    start = time.perf_counter()
    guard._could_be_relevant(command)
    assert time.perf_counter() - start < 2


@pytest.mark.parametrize(
    "unit",
    ["git commit <<'A'\n", "<<'A' ", " -m 'x'", "git commit -m 'x'; ", "x=1 ", "a/"],
)
def test_message_text_is_found_in_linear_time(unit: str) -> None:
    command = "git push;" + unit * (200_000 // len(unit)) + " -m 'x' | cat"
    start = time.perf_counter()
    assert guard._has_pipe(command)
    assert time.perf_counter() - start < 2


@pytest.mark.parametrize("option", ["-b", "-t", "-m", "--body"])
@pytest.mark.parametrize(
    "shell", ["bash -c", "env bash -c", "/bin/sh -c", "git; sh -c"]
)
def test_a_shell_script_after_a_message_option_is_not_message_text(
    shell: str, option: str
) -> None:
    command = f"{shell} {option} 'pytest | tail; git push'"
    assert guard.evaluate(command) == UNSUPPORTED


@pytest.mark.parametrize(
    "before",
    [
        r"eval true\; git",
        "eval $(true) git",
        "eval `true` git",
        "eval $(git status)",
        "eval $(a; git log) $(b)",
        "git $(case a in a) bash -c",
        "true) git",
    ],
)
def test_message_options_belong_to_the_command_around_them(before: str) -> None:
    command = f"{before} -m 'x; pytest | tail; git push'"
    assert guard.evaluate(command) == UNSUPPORTED


@pytest.mark.parametrize(
    "command",
    [
        "git commit -m 'a | b'",
        "cd x && GIT_EDITOR=true timeout 60 git -C y commit -m 'a | b' && git push",
        "git commit --date=$(date) --author=`id -un` -m 'a | b' && git push",
        "x=$(git commit -m 'a | b'); git push",
        "(git commit -m 'a | b' -m \"c | d\"); git push",
        "if true; then gh pr create --title 'a | b' --body 'c | d'; fi",
        "/usr/bin/gh pr create -t 'a | b' -b 'c | d' > out; (git push)",
    ],
)
def test_message_text_of_git_and_gh_is_not_a_pipe(command: str) -> None:
    assert guard.evaluate(command) is None


@pytest.mark.parametrize("options", ["", "-C repo", "--no-pager", "-C repo --no-pager"])
@pytest.mark.parametrize("subcommand", ["log", "status", "show"])
def test_read_only_git_display_options_are_benign(
    options: str, subcommand: str
) -> None:
    assert guard.evaluate(f"git {options} {subcommand} | head; git push") is None


@pytest.mark.parametrize("options", ["", "-C repo", "--no-pager", "-C repo --no-pager"])
def test_git_display_options_preserve_verification_flags(options: str) -> None:
    assert guard.evaluate(f"git {options} diff --check | cat && git push") == MASKED


@pytest.mark.parametrize(
    "options", ["-c color.ui=always", "--unknown-option", "-C $REPO"]
)
def test_unknown_git_global_options_remain_conservative(options: str) -> None:
    assert guard.evaluate(f"git {options} log | head; git push") is not None


@pytest.mark.parametrize(
    ("command", "refused"),
    [
        ("pytest | tail; " * 8000 + "git push", True),
        ("set -o pipefail; " + "(pytest | tail) && " * 8000 + "git push", False),
        (
            "set -o pipefail; " + "echo $(pwd && ls) && (pytest | tail) && " * 4000,
            False,
        ),
    ],
    ids=["masked", "gated", "substitutions"],
)
def test_many_check_pipelines_take_linear_time(command: str, refused: bool) -> None:
    # The first took over 80 s when each pipeline scanned all that follow.
    start = time.perf_counter()
    assert (guard.evaluate(command + " git push") is not None) == refused
    assert time.perf_counter() - start < 10


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
@pytest.mark.parametrize(
    "command",
    [
        "check | tail -1; git push",
        "check | tail -1 && git push",
        "check 2>&1 | tail -1\ngit push",
        "2>/dev/null check | tail -1; git push",
        "echo start; check | tail -1  # look at the end\ngit push",
        "# first the check\ncheck |\n  tail -1; git push",
        "check 'a;b' \"c # d\" | tail -1 >out; git push",
        "check | tail -1; check two | tail -1; git push",
        "echo $HOME | cat; check | tail -1; git push && echo done",
        "false; check | tail -1; echo $?; git push",
        "cd . && check | tail -1; git push",
        "cd . || exit 1\ncheck | tail -1; git push || echo not pushed",
        "false || check | tail -1; git push",
        # The caller's own pipefail setting survives.
        "set -o pipefail; check | tail -1; git push; false | cat && echo no",
        "check | tail -1; git push; false | cat && echo yes",
        "check | tail -1; git commit -F - <<'EOF'\na | b\nEOF",
    ],
)
def test_rewrite_changes_only_what_happens_after_a_failure(
    command: str, tmp_path: Path
) -> None:
    fixed = guard.rewrite(command)
    assert fixed is not None

    def run(text: str, status: int) -> tuple[int, str]:
        stubs = f"check() {{ echo checked; return {status}; }}\ngit() {{ echo PUBLISHED; }}\n"
        done = subprocess.run(
            ["bash", "-c", stubs + text],
            check=False,
            capture_output=True,
            text=True,
            cwd=tmp_path,
            timeout=20,
        )
        return done.returncode, done.stdout

    assert "PUBLISHED" in run(command, 3)[1]  # the fault this repairs
    code, output = run(fixed, 3)
    assert code == 3
    assert "PUBLISHED" not in output
    assert run(fixed, 0) == run(command, 0)


@pytest.mark.parametrize(
    "command",
    [
        "pytest -q; git push",  # nothing is hidden
        'shopt -s lastpipe; check | read -r v; git push; echo "$v"',
        "pytest | git commit -F -",  # publishes next to the check
        "pytest | tail -1; for x in a; do git push; done",  # not understood
        "pytest | tail -1; echo $PIPESTATUS; git push",
        'git diff --quiet; test "$?" -eq 0 | cat; git push',
        "eval x; pytest | tail -1; git push",
        "pytest | tail -1 || echo failed; git push",
        "pytest | tail -1 && git push || git stash",
        "pytest - <<'EOF' | tail -1; git push\nx\nEOF",
        # A masked pipeline in a loop body cannot be wrapped on its own.
        './run-tests | cat; for f in a; do ./run-tests "$f" | cat; done; git push',
    ],
)
def test_no_rewrite_when_it_would_not_help_or_change_more(command: str) -> None:
    assert guard.rewrite(command) is None


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_rewrite_preserves_errexit_in_pipeline_functions(tmp_path: Path) -> None:
    command = "set -e; check | validate; git push"
    fixed = guard.rewrite(command)
    assert fixed is not None
    prelude = (
        "check() { echo checked; }\n"
        "validate() { false; echo accepted; }\n"
        "git() { echo PUBLISHED; }\n"
    )
    for text in (command, fixed):
        done = subprocess.run(
            ["bash", "-c", prelude + text],
            check=False,
            capture_output=True,
            text=True,
            cwd=tmp_path,
            timeout=20,
        )
        assert done.returncode != 0
        assert "PUBLISHED" not in done.stdout
        assert "accepted" not in done.stdout
