"""Tests for the verification-pipeline guard (gptme.guards.verify_pipe).

Ported from gptme-contrib test_verify_pipe_before_commit_guard_hook.py.
"""

from __future__ import annotations

import pytest

from gptme.guards import shell as shell_tokens
from gptme.guards import verify_pipe as guard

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
        "a >| b",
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


# --- Acceptance cases from gptme/gptme-contrib#2930 and #2941 ----------------


def test_unbuffered_python_module_pytest_is_masked() -> None:
    # #2941 P1: the verification-word table missed ``python3 -u -m pytest``.
    assert guard.evaluate("python3 -u -m pytest | tail && git push") == MASKED


def test_keyword_compound_publication_is_refused() -> None:
    assert guard.evaluate("if true; then git push; fi | pytest") == UNSUPPORTED


def test_claim_with_unrelated_later_pipe_is_allowed() -> None:
    # #2941 P2 false positive: the claim itself is not piped.
    command = (
        "coordination work-claim owner artifact:x 2>&1; git status | head; echo done"
    )
    assert guard.evaluate(command) is None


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
        "make test | tail && git-safe-commit --scope-only f.py",
        "npm --prefix web run test:unit | cat && git push",
        "uvx --from ruff ruff check . | cat && git push",
        "timeout 60 env FOO=1 nice -n 5 pytest | cat && git -C repo commit",
        "FOO=1 grep x f | cat && git push",
        "/usr/bin/cat f | cat && git push",
        "./run-tests | cat && git push",
        "$RUNNER | cat && git push",
        "git -C repo status | cat && git push",
        "pytest | cat && env git push",
        "pytest | cat && $GIT push",
        "pytest | cat && g'i't pu\\sh",
        "pytest | cat && gh -R owner/repo pr create --fill",
        "pytest | cat && gh pr merge 12 --squash",
        "pytest | cat && git-safe-push-master",
        "cd pkg && pytest | cat && cd .. && git commit -m x",
    ],
)
def test_denies_masked_pipeline_before_publication(command: str) -> None:
    assert guard.evaluate(command) == MASKED


@pytest.mark.parametrize(
    "command",
    [
        "coordination work-claim owner artifact:x | cat && echo go",
        "coordination work-claim owner artifact:x | cat; sed -i s/a/b/ f",
        "python3 scripts/claim-github-issue.py o/r#1 | tee log && edit",
        "uv run coordination work-claim owner a 2>&1 | tail -1\necho next",
        "python3 seed-idea-backlog.py --claim 3 | cat && echo go",
    ],
)
def test_denies_masked_claim_before_any_later_command(command: str) -> None:
    assert guard.evaluate(command) == MASKED


@pytest.mark.parametrize("prefix", ["", "set -o pipefail; "])
@pytest.mark.parametrize(
    "command",
    [
        "pytest | git commit -F -",
        "pytest | cat | git commit -F -",
        "git push | pytest",
        "coordination work-claim owner a | git commit -F -",
        "gh pr create --fill | coordination work-claim owner a",
        "git commit -m x | git push",
        "git-safe-commit --scope-only f | git-safe-push-master",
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
        "set -o pipefail; coordination work-claim owner a | cat && echo go",
        "set +o pipefail && set -o pipefail && pytest | cat && git push",
        "set -o pipefail; pytest | cat && echo ok && git push",
        "set -o pipefail; pytest | cat && git push; echo done",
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
@pytest.mark.parametrize("claim", [False, True])
def test_pipefail_requires_success_chain_to_later_action(
    separator: str, middle: str, claim: bool
) -> None:
    producer = "coordination work-claim owner a" if claim else "pytest"
    action = "echo edit" if claim else "git push"
    command = f"set -o pipefail; {producer} | cat {separator} {middle}{action}"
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
        "coordination work-claim owner artifact:x | tail -1",
        "echo 'pytest | tail && git push'",
        "ls | head",
        "for f in a b; do pytest $f | tail; done",
        "cat $(ls) | head",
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
        "grep -rn eval src | head -5 && git commit -m x",
        "pip list | grep bash; git push",
        "ls | grep sh && git push",
        "trap 'set +o pipefail' DEBUG; set -o pipefail; pytest | cat && git push",
        "set -o pipefail; time set +o pipefail; pytest | cat && git push",
    ],
)
def test_refuses_relevant_unsupported_syntax(command: str) -> None:
    assert guard.evaluate(command) == UNSUPPORTED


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
