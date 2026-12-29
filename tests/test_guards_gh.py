"""Tests for the gh body quoting rule and the strict tokenizer.

Ported from gptme-contrib. These pin the supported and refused boundary.
"""

from __future__ import annotations

import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

from gptme.guards import gh
from gptme.guards import shell as shell_tokens

if TYPE_CHECKING:
    from pathlib import Path


def _is_denied(command: str) -> bool:
    return gh.evaluate(command) is not None


# --- Denied: active expansions inside gh text or path arguments -----------

DENIED_EXPANSIONS = [
    # Exact mixed-prefix bypass: literal prefix, then a command substitution.
    "gh pr comment 1 --body 'x '\"$(cmd)\"",
    # Reverse ordering.
    "gh pr comment 1 --body \"$(cmd)\"'x'",
    # Unquoted prefix, then double-quoted backticks.
    'gh pr comment 1 --body x"`cmd`"',
    # Flag name split out as its own quoted word.
    "gh pr comment 1 '--body' \"x $(cmd)\"",
    'g"h" pr comment 1 --body "$(cmd)"',
    r'g\h pr comment 1 --body "$(cmd)"',
    '(g"h" pr comment 1 --body "$(cmd)")',
    "g''h pr comment 1 --body \"$(cmd)\"",
    "g$''h pr comment 1 --body \"$(printf changed)\"",
    r'''g$'\x68' pr comment 1 --body "$(printf changed)"''',
    r'''$'\x67\x68' pr comment 1 --body "$(printf changed)"''',
    # Computed name with a short flag only: the unquoted $'...' word is the evidence.
    r"""$'\x67\x68' api repos/x -f body="$(foo)" 2>&1""",
    'coproc gh pr comment 1 --body "$HOME"',
    'g$()h pr comment 1 --body "$(cmd)"',
    'g`true`h pr comment 1 --body "$HOME"',
    'gh pr comment 1 --body="$(cmd)"',
    'gh pr comment 1 -b"$(cmd)"',
    'gh pr comment 1 -b="$(cmd)"',
    'g"h" pr comment 1 -b "$(cmd)"',
    'gh pr create -t "$(cmd)"',
    'gh release create v1 -n "$(cmd)"',
    'gh api -F title="$(cmd)"',
    'gh pr create --title "$(cmd)"',
    'gh release create v1 --notes "`cmd`"',
    'gh api -fbody="$(cmd)"',
    'gh api -f body="$(cmd)"',
    'gh api -F body="$HOME"',
    'gh api --field=body="$(cmd)"',
    'gh pr comment 1 --body "$5"',
    "gh pr comment 1 --body $HOME",
    'g\\\nh pr comment 1 --body "$(printf changed)"',
    "gh api repos/owner/repo/issues/1 -X PATCH -f body=~",
    "gh api -f body=prefix:~",
    "gh pr comment 1 --body x --body-file $NOTES",
    "gh pr comment 1 --body *",
    "gh pr comment 1 --body {a,b}",
]


@pytest.mark.parametrize("command", DENIED_EXPANSIONS)
def test_active_expansion_in_gh_text_is_denied(command: str) -> None:
    assert _is_denied(command)


# --- Denied: unsupported shell syntax for a gh command ---------------------

DENIED_UNSUPPORTED = [
    'gh pr comment 1 --body "unterminated',
    "gh pr comment 1 --body 'unterminated",
    "gh pr comment 1 --body x \\\n  y",
    "gh pr comment 1 --body `cmd`",
    "gh pr comment 1 --body ${HOME}",
    "gh pr comment 1 --body $'x'",
    'gh pr comment 1 --body $"x"',
    "{ gh pr comment 1 --body x; }",
    "(gh pr comment 1 --body x)",
    "gh pr comment 1 --body x &",
    "gh pr comment 1 --body-file - <<EOF\nx\nEOF",
    "gh pr comment 1 --body-file - <<< x",
    "if true; then gh pr comment 1 --body x; fi",
    "gh pr comment 1 --body x && echo $(date)",
    'echo ok; gh pr comment 1 --body x && gh pr comment 2 --body "$(x)"',
    "$HOME/bin/gh pr comment 1 --body 'x'",
]


@pytest.mark.parametrize("command", DENIED_UNSUPPORTED)
def test_unsupported_gh_syntax_is_denied_not_allowed(command: str) -> None:
    assert _is_denied(command)


# --- Denied: gh behind wrappers the guard does not interpret ---------------

DENIED_WRAPPERS = [
    "env gh pr comment 1 --body x",
    "/usr/bin/env gh pr comment 1 --body 'x'",
    "command gh pr comment 1 --body x",
    "timeout 5 gh pr comment 1 --body x",
    "xargs gh pr comment 1 --body x",
    "bash -c 'gh pr comment 1 --body x'",
    "GH_TOKEN=abc gh pr comment 1 --body 'x'",
    "echo ok && env X=1 gh pr close 1",
]


@pytest.mark.parametrize("command", DENIED_WRAPPERS)
def test_gh_behind_wrapper_is_denied(command: str) -> None:
    assert _is_denied(command)


# --- Reads carry no text, so how they are written does not matter -----------

ALLOWED_READS = [
    "for n in 1 2; do gh pr checks $n --repo o/r; done",
    "timeout 40 gh pr view 1 --json title",
    "echo ok && env X=1 gh pr view 1",
    "GH_TOKEN=abc gh run list",
    "head=$(gh pr view 1 --json headRefOid -q .headRefOid)",
    'gh -R "$REPO" issue view "$N" --comments',
    'gh api repos/o/r/pulls/1/comments --jq ".[] | .id" | wc -l',
    'gh api "repos/$R/pulls/$n/comments" --jq ".[] | .id" | wc -l',
    "gh api -X GET search/code -q .total_count --paginate > $OUT",
    "gh api graphql -f query='{ viewer { login } }'",
    'mv "$TMP" "$OUT" && gh pr comment 1 --body \'done\'',
    "git commit -m 'use gh' && cp $A $B",
    "$MAKE release",
    '"$PYTHON" -m pytest -k api',
    "$CC -o repo repo.c",
    'gh pr view 1 && "$PYTHON" -m pytest -k api',
    "git commit -m 'gh: fix' && $MAKE release",
    "gh pr list; $CC -o repo repo.c",
    # Subcommands that gh shares with other tools.
    "gh pr checks 1; $UV run pytest",
    "git commit -m 'gh: fix' && $NPM run build",
    "gh pr view 1; $PIP cache purge",
    "gh pr view 1; $CLOUD auth login",
    'if gh auth status; then gh search prs --author "$ME"; fi',
]


@pytest.mark.parametrize("command", ALLOWED_READS)
def test_reads_are_allowed_in_any_shell_syntax(command: str) -> None:
    assert gh.evaluate(command) is None


NOT_ONLY_READS = [
    # A write next to, inside or after a read.
    'gh pr view 1; gh pr comment 1 --body "$(cmd)"',
    'gh pr view $(gh pr comment 1 -b "`cmd`")',
    'for n in 1; do gh pr view $n; g"h" pr comment $n -b "`cmd`"; done',
    'G=gh; gh pr view 1; $G pr comment 1 -b "`cmd`"',
    'gh pr view 1; g$()h pr comment 1 --body "$(cmd)"',
    # The write does not look like gh.
    'gh pr view 1; $GH pr comment 1 -b "$(cmd)"',
    'gh pr view 1; $GH {pr,} comment 1 -b "$(cmd)"',
    'gh pr view 1; $GH secret set TOKEN -b "$(cmd)"',
    'gh pr view 1; $GH ssh-key add "$(cmd)"',
    'gh pr view 1; $GH gpg-key add "$(cmd)"',
    'gh pr view 1; $GH agent-task create "$(cmd)"',
    'gh pr view 1; $GH codespace create -R o/r --display-name "$(cmd)"',
    'gh pr view 1; $GH cs create -R o/r --display-name "$(cmd)"',
    'gh pr view 1; $GH variable set TOKEN -b "$(cmd)"',
    """gh pr view 1; g$'h' pr comment 1 -b "$(cmd)\"""",
    'gh pr view 1; g$()h issue create -t "$(cmd)"',
    'gh pr view 1; $GH api repos/o/r/issues -f title="$(cmd)"',
    'gh pr view 1; $GH pr $SUB 1 -b "$(cmd)"',
    'x=$($GH pr $SUB 1 -b "$(cmd)"); gh pr view 1',
    'gh pr view 1; $GH workflow run build -f value="$VALUE"',
    "gh api repos/o/r/issues --jq $FILTER",
    "gh api repos/o/r/issues --header $HEADER",
    'gh pr view 1; $GH $X 1 -b "$(cmd)"',
    'gh pr view 1; $GH p$()r comment 1 -b "$(cmd)"',
    'gh pr view 1; $GH pr -R o/r comment 1 -b "$(cmd)"',
    'gh pr view 1; $GH -R o/r pr $SUB 1 -b "$(cmd)"',
    'gh pr view 1; timeout 9 g$()h issue $SUB -t "$(cmd)"',
    'gh pr view 1; $(printf gh) pr $SUB 1 -b "$(cmd)"',
    'gh pr view 1; `printf gh` pr $SUB 1 -b "$(cmd)"',
    'gh pr view 1; $($A $(b)) release $SUB -n "$(cmd)"',
    # The subcommand itself is computed, or only starts like a read.
    'gh pr $ACTION 1 -b "`cmd`"',
    'gh pr view-x 1 -b "`cmd`"',
    'gh $X pr view 1 -b "`cmd`"',
    # API calls that send something.
    'gh api repos/o/r/issues/1/comments -f body="$(cmd)"',
    'gh api repos/o/r/issues/1/comments -if body="$(cmd)"',
    'gh api repos/o/r/issues/1/comments -fbody="$(cmd)"',
    'gh api repos/o/r/issues/1/comments --raw-field=body="$(cmd)"',
    'gh api repos/o/r/issues/1/comments -f "$FIELD"',
    "gh api -XPATCH repos/o/r/issues/1 $ARGS",
    "gh api --method=POST repos/o/r/issues/1 $ARGS",
    "echo $BODY | gh api repos/o/r/issues/1/comments --input - > $OUT",
    'gh api graphql -f query="mutation { x(body: \\"$(cmd)\\") }"',
    # The operation may be a mutation even without that word in this command.
    'gh api graphql -f query="$QUERY"',
    'gh api graphql --raw-field=query="$QUERY"',
    'gh api graphql -F query="$QUERY"',
    "gh api graphql -f query=$(cat operation.graphql)",
    "x=$(gh api graphql -f query='{ viewer { login } }' -F n=$N)",
    'gh api repos/graphql/x/issues -f text="$(cmd)"',
    # An expansion can hold the flags that turn a read into a post.
    "gh api $ARGS",
    'gh api "$ARGS"',
    'gh api "$URL" --paginate --jq "$FILTER" > $OUT',
    "gh api repos/o/r/issues/1/comments $ARGS",
    'gh api repos/o/r/issues/1/comments "$@"',
    'gh api repos/o/r/issues/1/comments --paginate "${FLAGS[@]}"',
    "gh api repos/o/r/issues/1/comments $(cat args)",
    'gh api "$@"',
    "gh api repos/o/r/issues/1/comments 2>&1 $ARGS",
    "gh api repos/o/r/issues/1/comments --jq '.[] | .id' $ARGS",
    "x=$(gh api repos/o/r/issues/1/comments --jq 'map(.id)' $ARGS)",
    "bash -c 'gh api repos/o/r/issues/1/comments --jq \".[] | .id\" $ARGS'",
]


@pytest.mark.parametrize("command", NOT_ONLY_READS)
def test_a_write_is_still_checked_next_to_a_read(command: str) -> None:
    assert _is_denied(command)


# --- Denied: malformed text flags -------------------------------------------

DENIED_MALFORMED = [
    "gh pr comment 1 --body",
    "gh pr comment 1 -b",
    "gh pr create --title",
    "gh api -f",
    "gh api -f body",
    "gh api -F body",
    "gh api -fbody",
    "gh api --field body",
]


@pytest.mark.parametrize("command", DENIED_MALFORMED)
def test_missing_text_flag_value_is_denied(command: str) -> None:
    assert _is_denied(command)


# --- Denied: a later command in a sequence is still checked -----------------

DENIED_LATER_COMMAND = [
    'echo ok && gh pr comment 1 --body "$(cmd)"',
    'git status; gh pr comment 1 --body "$(cmd)"',
    "echo hi | gh issue comment 1 --body $X",
    'true\ngh pr comment 1 --body "`cmd`"',
    "echo ok || gh pr comment 1 --body 'fine' --body \"$(cmd)\"",
]


@pytest.mark.parametrize("command", DENIED_LATER_COMMAND)
def test_later_gh_command_in_sequence_is_checked(command: str) -> None:
    assert _is_denied(command)


# --- Allowed: literal text, including single quotes and escapes -------------

ALLOWED_GH = [
    "gh pr comment 1 --body 'x `cmd` $5 $(not) ${NOPE}'",
    "gh pr comment 1 --body '$(cmd)'",
    "gh pr comment 1 --body-file notes.md",
    "gh repo edit --description '--body'",
    "gh repo edit --description '--title'",
    "gh pr comment 1 --body-file -",
    "gh pr comment 1 --body-file=notes.md",
    "gh pr comment 1 --body \\`x\\`",
    "gh pr comment 1 --body 'it'\\''s fine'",
    'gh pr comment 1 --body "cost \\$5 and \\`x\\`"',
    'gh pr comment 1 --body "plain text"',
    "gh pr comment 1 --body 'the \"--body\" flag'",
    "gh pr comment 1 '--body' 'literal $5'",
    "gh pr comment 1 --body=plain",
    "gh pr comment 1 -b plain",
    "gh pr comment 1 -bplain",
    "gh pr comment 1 -b=plain",
    "gh pr create -t 'Title' -b 'Body'",
    "gh release create v1 -n 'notes'",
    "gh api -fbody='hi'",
    "gh api -f body='hi $5'",
    "gh api -F body=@notes.md",
    "gh api repos/{owner}/{repo}/issues -f body='x'",
    "gh pr view 1 --json number,title",
    "gh pr review 12 --body 'LGTM' --comment",
    "gh browse 12 -n",
    "gh pr comment 1 --body-file '--body'",
    "gh pr view 1 --json title --template '--body'",
    "gh pr view 1 --json title -t '--body'",
    "gh api -f body='~'",
    "/usr/bin/gh pr comment 1 --body 'x'",
    "gh -R owner/repo pr comment 1 --body 'x'",
    "gh --repo=owner/repo pr comment 1 --body 'x'",
    "gh pr comment 1 --body 'x' # $(cmd) \"unbalanced",
    "gh pr comment 1 --body x#y",
    "echo ok && gh pr comment 1 --body 'x' ; echo done",
    "gh pr comment 1 --body 'safe' && gh pr comment 2 --body 'also $5'",
]


@pytest.mark.parametrize("command", ALLOWED_GH)
def test_literal_gh_text_is_allowed(command: str) -> None:
    assert gh.evaluate(command) is None


# --- Allowed: commands that merely mention gh --------------------------------

ALLOWED_NON_GH = [
    "echo 'gh pr comment 1 --body \"$(cmd)\"'",
    'echo "gh pr comment 1 --body x"',
    "git commit -m 'use gh pr comment --body x'",
    "echo gh is great",
    "ls ghost ghostty",
    "echo $(date)",
    "ls `pwd`",
    'echo "$HOME" && make test',
    # Unsupported syntax is not gh evidence merely because common tools use
    # options beginning with (or exactly equal to) gh's short text flags.
    "find . -name '*.py' 2>/dev/null",
    "find . -type f -follow -newer stamp 2>/dev/null",
    "head -n 20 log.txt 2>&1",
    "pytest -n auto 2>&1 | tail",
    "tail -f out > x",
    "rm -f $(ls *.tmp)",
    "sort -t : input > output",
    "grep -b needle input 2>/dev/null",
    "awk -F : '{print $1}' input > output",
    "grep -n 'TODO$' src/x.py 2>/dev/null",
    'grep "^foo$" log > out',
    # A variable executable plus an end-anchored regex later in the pipeline:
    # the `$'` there is inside quotes and is not gh evidence.
    "\"$PYTHON\" -m pytest 2>&1 | grep 'passed$'",
    '"$PYTHON" -m pytest 2>&1 | grep "passed$"',
    # An assignment prefix does not turn gh-as-data into a gh invocation.
    "LC_ALL=C grep -rn gh docs",
    "GIT_EDITOR=true git commit -m 'use gh api'",
    r"IFS=$'\n' read -r a < f",
    r"printf $'hello\n' > out",
    'printf $"hello" > out',
    # -t is the boolean --show-token here, not a title flag.
    "gh auth status -t",
    "command -v gh",
    "command -V gh",
    "sudo apt install gh",
]


@pytest.mark.parametrize("command", ALLOWED_NON_GH)
def test_non_gh_commands_are_not_affected(command: str) -> None:
    assert gh.evaluate(command) is None


def test_unsupported_non_gh_command_with_gh_word_is_denied() -> None:
    # Documented false positive: unsupported syntax plus a standalone gh word
    # is denied even when gh is only prose. Fail closed rather than guess.
    assert _is_denied("echo $(date) and gh")


# --- Safety: the hook never executes the command it inspects ----------------


def test_command_substitution_is_never_executed(tmp_path: Path) -> None:
    marker = tmp_path / "executed"
    command = f'gh pr comment 1 --body "$(touch {marker})"'
    assert _is_denied(command)
    assert not marker.exists()


def test_deny_reason_does_not_echo_raw_command() -> None:
    reason = gh.evaluate('gh pr comment 1 --body "SECRET$(printf token)"')
    assert reason
    assert "SECRET" not in reason
    assert "printf" not in reason


# --- shell_tokens: tokenizer structure --------------------------------------


def test_split_commands_separators() -> None:
    commands = shell_tokens.split_commands("a; b && c || d | e\nf")
    assert [cmd[0].value for cmd in commands] == ["a", "b", "c", "d", "e", "f"]


def test_single_quote_escape_join_keeps_fragment_structure() -> None:
    (cmd,) = shell_tokens.split_commands("gh pr comment 1 --body 'it'\\''s'")
    word = cmd[-1]
    assert word.value == "it's"
    assert [(f.kind, f.text) for f in word.fragments] == [
        ("single", "it"),
        ("escaped", "'"),
        ("single", "s"),
    ]


def test_double_quoted_dollar_is_flagged_single_quoted_is_not() -> None:
    (double,) = shell_tokens.split_commands('echo "x$HOME"')
    (single,) = shell_tokens.split_commands("echo 'x$HOME'")
    assert double[1].value == "x$HOME"
    assert double[1].expands is True
    assert single[1].value == "x$HOME"
    assert single[1].expands is False


def test_unquoted_glob_is_dynamic_quoted_glob_is_not() -> None:
    (globbed,) = shell_tokens.split_commands("ls *")
    (quoted,) = shell_tokens.split_commands("ls '*'")
    assert globbed[1].dynamic is True
    assert quoted[1].dynamic is False


def test_trailing_comment_is_dropped() -> None:
    (cmd,) = shell_tokens.split_commands("a b # c $(d)")
    assert [w.value for w in cmd] == ["a", "b"]


@pytest.mark.parametrize(
    "command",
    [
        "echo $(x)",
        "echo `x`",
        "echo ${X}",
        "echo $'x'",
        "echo 'open",
        'echo "open',
        "a &",
        "(a)",
        "a > b",
        "a < b",
        "a \\\n b",
    ],
)
def test_unsupported_syntax_raises(command: str) -> None:
    with pytest.raises(shell_tokens.Unsupported):
        shell_tokens.split_commands(command)


@pytest.mark.parametrize(
    "command",
    [
        "cat > notes.md <<'EOF'\nuse --body-file FILE\nEOF",
        "cat > notes.md <<'EOF'\nuse --title X\nEOF",
        "git commit -m 'docs: explain --title' 2>&1",
        "mytool --body-file x > out",
    ],
)
def test_text_flags_in_data_do_not_mean_gh(command: str) -> None:
    assert gh.evaluate(command) is None


@pytest.mark.parametrize(
    "command",
    [
        'sudo --user root gh pr comment 1 --body "$HOME"',
        'sudo --group wheel gh pr comment 1 --body "$HOME"',
        'sudo -Eu root gh pr comment 1 --body "$HOME"',
        'sudo -u root gh pr comment 1 --body "$HOME"',
    ],
)
def test_sudo_option_values_are_not_the_program(command):
    assert gh.evaluate(command) is not None


def test_sudo_runs_other_program_is_still_allowed():
    assert gh.evaluate('sudo -u root echo gh "$HOME"') is None


@pytest.mark.parametrize("wrapper", sorted(shell_tokens.WRAPPERS))
def test_every_tokenizer_wrapper_is_seen_through(wrapper: str) -> None:
    """The gh rule must not treat a wrapper the tokenizer unwraps as data."""
    assert _is_denied(f'{wrapper} gh pr comment 1 --body "$HOME"'), wrapper


@pytest.mark.parametrize(
    "command",
    [
        "# user's note\n" + r"""$'\x67\x68' pr create -b "$HOME" """,
        "# it's here\n" + r"""$'\x67\x68' api repos/x -f body="$(foo)" """,
    ],
)
def test_comment_quotes_do_not_hide_dollar_quote_head(command: str) -> None:
    assert _is_denied(command), command


def test_comment_hash_inside_word_is_not_a_comment() -> None:
    assert shell_tokens.tokenize("echo a#b $'x'") is not None


@pytest.mark.parametrize(
    "command",
    [
        "gh pr comment 1 --body 'literal text' 2>&1",
        "gh pr view 1 > /tmp/gh-notes",
        "gh pr comment 1 --body x > /tmp/out",
        "gh pr comment 1 --body x 2>&1",
        "gh pr comment 1 --body-file - <<'EOF'\nliteral $HOME and `text`\nEOF",
        "cat <<'EOF' | gh pr comment 1 --body-file -\nliteral text\nEOF",
    ],
)
def test_contrib_supported_redirects_and_heredocs(command: str) -> None:
    """The shared rule must retain the local hook's normal posting workflow."""
    assert gh.evaluate(command) is None


@pytest.mark.parametrize(
    "invocation",
    ["bash", "sh", "ssh host", "gh cs ssh", "cat | sh"],
)
def test_quoted_heredoc_is_not_assumed_to_be_data(invocation: str) -> None:
    assert gh.evaluate(f"{invocation} <<'EOF'\ngh pr close 1\nEOF") is not None


def test_quoted_heredoc_bodies_keep_pipeline_stage_order() -> None:
    (pipeline,) = shell_tokens.split_pipelines(
        "cat <<'A' | tee <<-'B'\nfirst\nA\n\tsecond\n\tB\n",
        redirects=True,
        heredocs=True,
    )
    assert pipeline.heredoc_bodies == (("first",), ("second",))


@pytest.mark.parametrize(
    "command",
    [
        "gh pr edit 1 --add-label '--body'",
        "gh issue edit 1 --remove-label '--title'",
        "gh pr create --title 'T' --body 'B' --base '--body'",
        "gh issue list --search '--body'",
        "gh -R owner/repo pr comment 1 --body-file - <<'EOF'\nsee gh docs\nEOF",
        "cat <<'EOF'\ngh pr comment 1 --body \"$(literal)\"\nEOF",
        # Short spellings of the same value options: the value is data, so a
        # literal that looks like a text flag is not re-parsed as one.
        "gh pr edit 1 -l '--body'",
        "gh pr create -B '--body'",
        "gh issue edit 1 -m '--title'",
        "gh pr edit 1 -F '--title'",
        "gh issue create -F '--body'",
        "gh pr comment 1 -F '--title'",
        "gh release create v1 -n '--title'",
        # -b is --body, already a text flag: its literal value is consumed too.
        "gh pr edit 1 -b '--title'",
        # `gh pr merge` reads --body-file from stdin too.
        "gh pr merge 1 --squash --body-file - <<'EOF'\nUpdate gh docs\nEOF",
    ],
)
def test_contrib_literal_option_values_and_data_sinks(command: str) -> None:
    assert gh.evaluate(command) is None


@pytest.mark.parametrize(
    "command",
    [
        "gh pr comment 1 --body x <<EOF\n$(text)\nEOF",
        "gh pr comment 1 --body x <<'EOF'\nunterminated",
        "cat <<'EOF'\ndata\nEOF\ngh pr comment 1 --body \"$(text)\"",
        "gh -R owner/repo cs ssh <<'EOF'\ngh pr close 1\nEOF",
        "gh pr comment 1 --body-file - < $NOTES",
        "gh pr comment 1 --body-file - < *.md",
        "gh pr comment 1 --body-file - < ~/notes.md",
        "gh pr close 1 > $OUT",
        "cat <<'EOF' > $OUT\ngh pr close 1\nEOF",
        # A short option that is a value option for one subcommand is a boolean
        # for another: `gh pr merge -m` is --merge, so it must not swallow the
        # word after it.
        "gh pr merge 1 -m --body",
        # A dynamic redirect target that could name gh, behind an unverifiable
        # head, is not readable by the guard.
        "env > gh*",
        "$CMD > gh*",
    ],
)
def test_redirect_support_does_not_skip_unverifiable_commands(command: str) -> None:
    assert gh.evaluate(command) is not None


@pytest.mark.parametrize(
    "command",
    [
        # A literal redirect target naming gh is a filename, not an invocation.
        "env > gh",
        "echo hi > gh",
    ],
)
def test_literal_gh_named_redirect_target_is_allowed(command: str) -> None:
    assert gh.evaluate(command) is None


@pytest.mark.parametrize(
    "command",
    [
        "for n in 1 2; do gh pr view $n && awk '{print $1, $2}' file; done",
        'for n in 1 2; do gh pr list --json number && python3 script.py "$1" "$2"; done',
        'for n in 1 2; do gh pr view $n && echo "$a" "$b"; done',
        'for n in 1 2; do gh pr view $n && printf \'%s %s\\n\' "$a" "$b"; done',
    ],
)
def test_plain_program_with_computed_args_next_to_gh_read_is_allowed(
    command: str,
) -> None:
    assert gh.evaluate(command) is None


@pytest.mark.parametrize(
    "command",
    [
        'for n in 1; do gh pr view $n; $GH $SUB 1 -b "$BODY"; done',
        "for n in 1; do gh pr view $n; env FOO=1 $GH $SUB 1; done",
        "for n in 1; do gh pr view $n; timeout 10 $GH $SUB 1; done",
        "for n in 1; do gh pr view $n; FOO=1 $GH pr comment 1; done",
        "for n in 1; do gh pr view $n; if true; then $GH pr comment 1; fi; done",
        "for n in 1; do gh pr view $n; /usr/bin/env $GH pr comment 1; done",
    ],
)
def test_computed_head_and_wrappers_next_to_gh_read_stay_refused(
    command: str,
) -> None:
    assert gh.evaluate(command) is not None


def test_many_variables_in_an_endpoint_do_not_hang() -> None:
    # In a subprocess: a regex that backtracks for hours cannot be interrupted here.
    names = "/".join(f"$ABCDEFGHIJKLMNOPQRS{n}" for n in range(9))
    code = (
        "import sys; from gptme.guards import gh\n"
        "for end in ('...$(git rev-parse HEAD)\"', '\"?x'):\n"
        "    gh.evaluate('gh api \"repos/' + sys.argv[1] + end)\n"
    )
    subprocess.run([sys.executable, "-c", code, names], check=True, timeout=30)
