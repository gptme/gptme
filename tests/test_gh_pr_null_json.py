"""Tests for null JSON fields in get_github_pr_content."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from gptme.util.gh import get_github_pr_content


class _FakeResult:
    def __init__(self, stdout: str, returncode: int = 0) -> None:
        self.stdout = stdout
        self.returncode = returncode
        self.stderr = ""


def _make_fake_run(
    *,
    graphql_stdout: str = '{"data": {"repository": {"pullRequest": {"reviewThreads": {"nodes": []}}}}}',
    pr_details_stdout: str = "",
    review_comments_stdout: str | None = None,
):
    pr_view_stdout = "PR #42: Test PR"
    if review_comments_stdout is None:
        review_comments_stdout = (
            '[{"id": 101, "user": {"login": "alice"}, "body": "Looks good", '
            '"path": "foo.py", "line": 7, "diff_hunk": ""}]'
        )

    def fake_run(cmd: list[str], **_kwargs: object) -> _FakeResult:
        joined = " ".join(cmd)
        if "pr" in cmd and "view" in cmd:
            return _FakeResult(pr_view_stdout)
        if "graphql" in cmd:
            return _FakeResult(graphql_stdout)
        if "pulls/42/comments" in joined:
            return _FakeResult(review_comments_stdout)
        if "repos/gptme/gptme/pulls/42" in joined:
            return _FakeResult(pr_details_stdout)
        return _FakeResult("")

    return fake_run


@pytest.mark.parametrize(
    "graphql_stdout",
    [
        "null",
        '{"data": null}',
        '{"data": {"repository": null}}',
        '{"data": {"repository": {"pullRequest": null}}}',
        '{"data": {"repository": {"pullRequest": {"reviewThreads": null}}}}',
        '{"data": {"repository": {"pullRequest": {"reviewThreads": {"nodes": null}}}}}',
        '{"data": {"repository": {"pullRequest": {"reviewThreads": {"nodes": [null]}}}}}',
        '{"data": {"repository": {"pullRequest": {"reviewThreads": {"nodes": [{"isResolved": true, "comments": null}]}}}}}',
        '{"data": {"repository": {"pullRequest": {"reviewThreads": {"nodes": [{"isResolved": true, "comments": {"nodes": null}}]}}}}}',
        '{"data": {"repository": {"pullRequest": {"reviewThreads": {"nodes": [{"isResolved": true, "comments": {"nodes": [null]}}]}}}}}',
    ],
)
def test_get_github_pr_content_handles_null_graphql_review_threads(
    graphql_stdout: str,
) -> None:
    fake_run = _make_fake_run(graphql_stdout=graphql_stdout)
    with (
        patch("gptme.util.gh.shutil.which", return_value="/usr/bin/gh"),
        patch("gptme.util.gh.subprocess.run", side_effect=fake_run),
    ):
        content = get_github_pr_content("https://github.com/gptme/gptme/pull/42")

    assert content is not None
    assert "PR #42: Test PR" in content
    assert "**@alice** on foo.py:7 (ID: 101):" in content


@pytest.mark.parametrize("pr_details_stdout", ["null", '{"head": null}'])
def test_get_github_pr_content_handles_null_pr_details_head(
    pr_details_stdout: str,
) -> None:
    fake_run = _make_fake_run(pr_details_stdout=pr_details_stdout)
    with (
        patch("gptme.util.gh.shutil.which", return_value="/usr/bin/gh"),
        patch("gptme.util.gh.subprocess.run", side_effect=fake_run),
    ):
        content = get_github_pr_content("https://github.com/gptme/gptme/pull/42")

    assert content is not None
    assert "PR #42: Test PR" in content
    assert "GitHub Actions Status" not in content


@pytest.mark.parametrize(
    ("review_comments_stdout", "expected_snippet"),
    [
        ("null", None),
        ("[null]", None),
        (
            '[{"id": 101, "user": null, "body": null, "path": null, "line": null, '
            '"diff_hunk": "@@ -1 +1 @@\\n+x"}]',
            "**@unknown** on  (ID: 101):",
        ),
        (
            '[{"id": 101, "user": {"login": "alice"}, "body": "Looks good", '
            '"path": "foo.py", "line": 7, "diff_hunk": null}, null]',
            "**@alice** on foo.py:7 (ID: 101):",
        ),
    ],
)
def test_get_github_pr_content_handles_null_review_comments(
    review_comments_stdout: str,
    expected_snippet: str | None,
) -> None:
    fake_run = _make_fake_run(review_comments_stdout=review_comments_stdout)
    with (
        patch("gptme.util.gh.shutil.which", return_value="/usr/bin/gh"),
        patch("gptme.util.gh.subprocess.run", side_effect=fake_run),
    ):
        content = get_github_pr_content("https://github.com/gptme/gptme/pull/42")

    assert content is not None
    assert "PR #42: Test PR" in content
    if expected_snippet is not None:
        assert expected_snippet in content
