"""gh commands that are not read-only ask for confirmation before running."""

from unittest.mock import patch

import pytest

from gptme.constants import DECLINED_CONTENT
from gptme.hooks import ConfirmationResult
from gptme.tools.gh import _is_read_only, execute_gh


def _run(args=None, code=None, kwargs=None) -> str:
    return "\n".join(m.content for m in execute_gh(code, args, kwargs))


MUTATING = [
    "gist create secrets.env --public",
    "release download v1 -D /tmp/x",
    "repo delete o/r --yes",
    "issue create --body-file notes.txt",
    "auth token",
    "api -X POST repos/o/r/issues",
    "api repos/o/r/issues -f title=x",
    "api repos/o/r/issues --input=body.json",
    # Short flags can be bundled, so the method hides behind -i.
    "api repos/o/r -iXDELETE",
    "api repos/o/r -iX DELETE",
    "api repos/o/r/issues -if title=x",
    # A flag value in front of the action is not the action.
    "issue -R list -R o/r delete 5 --yes",
    "release --repo view --repo=o/r delete v1 --yes",
    "-R search issue -R o/r delete 5 --yes",
    "pr -R view -R o/r close 5",
    # jq reads the environment, API keys included.
    "api user --jq env",
    "pr list --json number -q $ENV",
    "api user -iq [env]",
    "api user -qenv",
    "api user -iqenv",
    "api user -q=env",
    "api user -q$ENV",
    # So can auth status, in a form that the redaction does not know.
    "auth status --show-token --json hosts --jq .hosts[][].token|@base64",
    "auth status -at",
    # Not GitHub: gh would send the request there.
    "api https://example.com/x",
    "api user --hostname example.com",
    # Unknown shapes are not assumed to be harmless.
    "issue --unknown list delete 5",
    "issue create --title --help",
]


@pytest.mark.parametrize("command", MUTATING)
def test_declined_confirmation_stops_passthrough(command):
    with (
        patch(
            "gptme.hooks.get_confirmation", return_value=ConfirmationResult.skip()
        ) as confirm,
        patch("gptme.tools.gh.subprocess.run") as run,
    ):
        out = _run(command.split())
    confirm.assert_called_once()
    run.assert_not_called()
    assert DECLINED_CONTENT in out


def test_code_form_also_confirms():
    with (
        patch("gptme.hooks.get_confirmation", return_value=ConfirmationResult.skip()),
        patch("gptme.tools.gh.subprocess.run") as run,
    ):
        _run(code="gh gist create secrets.env --public")
    run.assert_not_called()


@pytest.mark.parametrize(
    ("args", "kwargs"),
    [
        (["pr", "merge", "o/r#123", "--rebase"], None),
        (
            ["pr", "merge", "--rebase"],
            {"url": "https://github.com/o/r/pull/123"},
        ),
    ],
)
def test_declined_confirmation_stops_pr_merge(args, kwargs):
    """The prompt names the pull request, also when it comes from ``url``."""
    with (
        patch(
            "gptme.hooks.get_confirmation", return_value=ConfirmationResult.skip()
        ) as confirm,
        patch("gptme.tools.gh.merge_github_pr") as merge,
    ):
        out = _run(args, kwargs=kwargs)
    merge.assert_not_called()
    assert DECLINED_CONTENT in out
    prompt = confirm.call_args.kwargs["preview"]
    assert "gh pr merge 123 --repo o/r --rebase" in prompt


@pytest.mark.parametrize(
    "command",
    [
        "repo view o/r",
        "issue list --limit 5",
        "issue -R o/r list",
        "-R o/r pr diff 5",
        "search issues bug",
        "status",
        "auth status --active",
        "run watch 123",
        "api repos/o/r/pulls",
        "api repos/o/r/pulls --paginate --jq .[].number",
        "api -H Accept:application/json -iq .x repos/o/r",
        "api https://api.github.com/repos/o/r",
        "api repos/o/r/actions/variables --jq .env",
        "issue list --label env",
        "pr create --help",
        "--version",
    ],
)
def test_read_only_commands_do_not_prompt(command):
    assert _is_read_only(command.split())
