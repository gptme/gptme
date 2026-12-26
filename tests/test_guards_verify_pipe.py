"""Tests for the verification-pipeline guard (gptme.guards.verify_pipe).

Ported from gptme-contrib test_verify_pipe_before_commit_guard_hook.py.
"""

from __future__ import annotations

import time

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


@pytest.mark.parametrize(
    "unit",
    ["gh pr ", "git ", "$a ", "git -C a ", "--git-dir ", "-C ", "-x "],
)
def test_screen_is_linear_in_the_command_length(unit: str) -> None:
    # 200 kB finishes in milliseconds; a backtracking pattern would take minutes.
    command = "git " + unit * (200_000 // len(unit)) + "| cat"
    start = time.perf_counter()
    guard._could_be_relevant(command)
    assert time.perf_counter() - start < 2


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


# --- Message heredocs next to a pipe ------------------------------------------

_BODY = "$(cat <<'EOF'\nfix: don't drop a | b\n\ngit push | \"x\" (`y`)\nEOF\n)"


@pytest.mark.parametrize(
    "command",
    [
        f'git commit -m "{_BODY}" && git status --short | head -3',
        f'git add . && git commit -qm "{_BODY}"; git log --oneline | head -1',
        f'git commit -m "{_BODY}" 2>&1 | tail -3',
        f'gh pr create --title t \\\n  --body "{_BODY}" 2>&1 | tail -5',
        f'git commit -m "{_BODY}" && gh pr create --body="{_BODY}" | cat',
        "git commit -m \"$(cat <<-'EOF'\n\tx\n\tEOF\n)\" && git log | head -1",
    ],
)
def test_message_heredoc_does_not_make_a_harmless_pipe_unsupported(
    command: str,
) -> None:
    assert guard.evaluate(command) is None


@pytest.mark.parametrize(
    ("command", "reason"),
    [
        (f'pytest | tail -1 && git commit -m "{_BODY}"', MASKED),
        (f'git commit -m "{_BODY}"; pytest | tail -1; git push', MASKED),
        (f'git commit -m "{_BODY}" | tail -1 && git push', MASKED),
        ("pytest | tail \\\n && git push", MASKED),
        ("pytest \\\n  -q | tail -1 && \\\n  git push", MASKED),
        # Bash removes the backslash and the newline, so a word can be split.
        ("pytest -q | tail -1 && git com\\\nmit -m x", MASKED),
        ("pytest -q | tail -1 && gi\\\nt pu\\\nsh", MASKED),
        # In single quotes the backslash and the newline stay: not `pipefail`.
        ("set -o 'pipe\\\nfail'; pytest | cat && git push", MASKED),
        # A comment does not continue on the next line.
        ("git status # note \\\npytest | tail -1; git push", MASKED),
        # A backslash in a quoted heredoc body does not join the delimiter line.
        (
            "git commit -F - <<'EOF'\nmsg \\\nEOF\npytest | tail && git push\nEOF\n",
            MASKED,
        ),
        (
            "git commit -m \"$(cat <<'EOF'\nmsg \\\nEOF\n)\"; pytest | tail; git push",
            MASKED,
        ),
        # Not message text: a shell runs it, or the shell expands it.
        ("bash -c \"$(cat <<'EOF'\npytest | tail; git push\nEOF\n)\"", UNSUPPORTED),
        ("bash -m \"$(cat <<'EOF'\npytest | tail; git push\nEOF\n)\"", UNSUPPORTED),
        ('git commit -m "$(cat <<EOF\n$(pytest | tail)\nEOF\n)"', UNSUPPORTED),
        ("git commit -m \"$(cat <<'EOF'\nx\nEOF\npytest | tail)\"", UNSUPPORTED),
        # Bash 5.2 ends the body at `EOF)` inside the substitution.
        (
            'git commit -m "$(cat <<\'EOF\'\nx\nEOF)" && pytest -q | tail -1 && git push\nEOF\n)" && git log | head -1',
            UNSUPPORTED,
        ),
        # An indented delimiter does not end a plain `<<` body.
        (
            "git commit -m \"$(cat <<'EOF'\nx\n EOF\n)\"; pytest | tail; git push\nEOF\n",
            UNSUPPORTED,
        ),
        # The opening quote sits inside a string that a shell runs.
        (
            "bash -c ' git commit -m \"$(cat <<'EOF'\nx\nEOF\n)\"; pytest | tail; git push'",
            UNSUPPORTED,
        ),
    ],
)
def test_message_heredoc_does_not_hide_a_masked_check(
    command: str, reason: str
) -> None:
    assert guard.evaluate(command) == reason


@pytest.mark.parametrize(
    "command",
    [
        "; ".join([f'git commit -m "{_BODY}"'] * 4000) + "; git log | head",
        "git commit" + f' -m "{_BODY}"' * 4000 + " | head",
        "git commit -m \"$(cat <<'EOF'\n" * 8000 + "| x",
    ],
    ids=["commands", "options", "unterminated"],
)
def test_many_message_heredocs_are_inlined_in_linear_time(command: str) -> None:
    start = time.perf_counter()
    guard._inline_message_heredocs(command)
    assert time.perf_counter() - start < 2


# --- Unsupported syntax, but every pipe comes after the last publication ------


@pytest.mark.parametrize(
    "command",
    [
        "H=$(git rev-parse HEAD); git push; gh pr checks 1 | grep fail",
        "git push 2>&1 | tail -3; git show $(git rev-parse HEAD) | head",
        "(cd pkg && git push) 2>&1 | tail -1",
        'git push; echo "at $(git rev-parse HEAD)" | cat',
        "id=$(gh run list --event push); gh run view $id | head",
    ],
)
def test_pipe_after_the_last_publication_is_allowed(command: str) -> None:
    assert guard.evaluate(command) is None


@pytest.mark.parametrize(
    "command",
    [
        "git push; (pytest | tail -1) && git push",
        "git push; H=$(pytest | tail -1); $GIT push",
        'git commit -m "$(pytest | tail -1)"',
        "git commit -m $(pytest | tail -1)",
        'git commit -m "$(echo "$(pytest | tail -1)")"',
        "git commit -m `pytest | tail -1`",
        "git commit -F <(pytest | tail -1)",
        "git push & pytest | tail -1",
        "H=$(date); pytest | tail -1; echo | xargs -t 'git' push",
        "git push; H=$(date); pytest | tail -1; xargs git <<'EOF'\npush\nEOF",
        "git push origin $(echo ${x:-)}; pytest | tail -1 >&2; echo main)",
        "git push origin $(echo $'\\')' \\'; pytest | tail -1 >&2; echo main)",
        # The commit is text in the body of another heredoc.
        "cat <<'X'\ngit commit -m \"$(cat <<'EOF'\nX\npytest | tail -1; git push\nEOF\n)\"",
        "echo ':)'; git commit -m $(pytest | tail -1)",
        "git commit -m $(echo ')'; pytest | tail -1)",
        'git commit -m $(echo ")"; pytest | tail -1)',
        'git commit -m "$(echo ")"; pytest | tail -1)"',
        "git commit -m $(echo \\); pytest | tail -1)",
        "git commit -m $(echo x # )\npytest | tail -1)",
        "git commit -m $(cat <<E\n)\nE\npytest | tail -1)",
        "for i in 1 2; do git push; pytest | tail -1; done",
        "while ! git push; do pytest | tail -1; done",
        "f() { git push; }; pytest | tail -1; f",
        "trap 'git push' EXIT; (pytest | tail -1)",
        "alias p='git push'; (pytest | tail -1); p",
        "bash -c 'git push' <(pytest | tail -1)",
        # Process substitution does not wait: the push can land after the check.
        "(git push) | pytest -q",
        "git push | pytest; H=$(date)",
        "H=$(date); pytest | git push",
        "pytest | tail -1; (git push) | cat",
        ": <(sleep 1; git push); pytest -q | tail -1",
        "echo hi > >(sleep 2; git push); pytest -q | tail -1",
    ],
)
def test_pipe_that_can_run_before_a_publication_is_refused(command: str) -> None:
    assert guard.evaluate(command) == UNSUPPORTED
