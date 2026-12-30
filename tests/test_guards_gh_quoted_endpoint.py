"""A variable inside a quoted ``gh api`` endpoint does not hide an option."""

from __future__ import annotations

import pytest

from gptme.guards import gh


@pytest.mark.parametrize(
    "command",
    [
        'gh api "repos/o/r/commits/$SHA/check-runs?per_page=100" --jq ".x"',
        'gh api "repos/$REPO/pulls/${N}/comments" | head -3',
        'for n in 1 2; do gh api "repos/o/r/pulls/$n" --jq .state; done',
        'H=$(gh api "repos/o/r/pulls/$N" --jq .head.sha); echo "$H"',
        'gh api -H "Accept: application/json" "search/issues?q=created:>=$D"',
        'cd ~/src/use-case && gh api "repos/o/r/pulls/$N" --jq .case',
        'cd /tmp && timeout 20 gh api --paginate "repos/o/r/issues/$1/comments"',
        "echo 'it is'; if gh api \"repos/o/r/pulls/$N\" >/dev/null; then echo y; fi",
        'echo "head: $(gh api "repos/o/r/pulls/$N" --jq .head.sha)"',
    ],
)
def test_a_read_of_a_quoted_endpoint_is_allowed(command: str) -> None:
    assert gh.evaluate(command) is None


@pytest.mark.parametrize(
    "command",
    [
        # Not one plain argument.
        "gh api repos/o/r/pulls/$N/comments",
        'gh api "$URL"',
        'gh api "repos/$@"',
        'gh api "repos/${ARGS[@]}"',
        'gh api "repos/o/r"$ARGS',
        # Another argument is only an expansion.
        'gh api "repos/o/r/issues/$N/comments" $ARGS',
        'gh api "repos/o/r/issues/$N/comments" "$FLAG"',
        'gh api "repos/$A"; gh api repos/$B',
        # The call posts.
        'gh api "repos/o/r/issues/$N/comments" -f "body=$B"',
        'gh api "repos/o/r/issues/$N/comments" --input "$F"',
        'gh api -X DELETE "repos/o/r/issues/$N" $ARGS',
        # A second shell reads the endpoint, so its quotes are gone or were text.
        'bash -c "gh api \\"repos/o/r/issues/$N\\""',
        'bash -c "gh api "repos/o/r/issues/$N" -q x"',
        'bash -c "true; gh api "repos/o/r/issues/$N" -q x"',
        # Quotes that are not quotes: a comment, a heredoc, a case pattern.
        'true # "\nbash -c "; gh api "repos/$N" -q x" # "',
        'cat <<E\n"\nE\nbash -c "; gh api "repos/$N" -q x"',
        '"$(case a in a) bash -c "; gh api "repos/$N" -q x";; esac)"',
        '"$(ca\\\nse a in a) bash -c "; gh api "repos/$N" -q x";; esac)"',
    ],
)
def test_an_endpoint_that_can_hide_options_is_still_refused(command: str) -> None:
    assert gh.evaluate(command) is not None
