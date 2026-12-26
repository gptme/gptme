"""Tests for handling GitHub PR/issue comments from deleted (ghost) accounts where user is null."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from gptme.cli.cmd_review_watch import (
    _build_review_prompt,
    _verify_comment_reviewer,
)
from gptme.util.gh import get_github_pr_content, is_bot_user, is_trusted_reviewer
from gptme.util.review import ReviewFinding


def test_is_bot_user_handles_none_and_null_fields() -> None:
    assert not is_bot_user(None)
    assert not is_bot_user({"type": None, "login": None})


@pytest.mark.parametrize("comment", [{"user": None}, {"user": {}}, {}])
def test_is_trusted_reviewer_rejects_unknown_author(comment: dict) -> None:
    """An unidentified author is untrusted, whatever the association says."""
    assert not is_trusted_reviewer({**comment, "author_association": "OWNER"})


def test_from_github_comment_handles_null_user() -> None:
    comment = {
        "id": 123,
        "body": "Please fix this",
        "path": "gptme/util/gh.py",
        "line": 42,
        "user": None,
    }
    finding = ReviewFinding.from_github_comment(comment)
    assert finding.reviewer == ""
    assert finding.body == "Please fix this"
    assert finding.github_comment_id == 123


def test_build_review_prompt_handles_null_user() -> None:
    inline = [
        {
            "path": "foo.py",
            "line": 10,
            "user": None,
            "body": "Nit: rename variable",
        }
    ]
    conversation = [
        {
            "user": None,
            "body": "Looks good overall",
        }
    ]
    prompt = _build_review_prompt(
        owner="gptme",
        repo="gptme",
        pr_num=1,
        pr_branch="fix/test",
        inline_comments=inline,
        conversation_comments=conversation,
    )
    assert "**reviewer** on `foo.py` line 10:" in prompt
    assert "**reviewer:**" in prompt


def test_verify_comment_reviewer_handles_null_user() -> None:
    with patch(
        "gptme.cli.cmd_review_watch.run_gh_json",
        return_value={"id": 99, "user": None, "author_association": "MEMBER"},
    ):
        ok, body = _verify_comment_reviewer(
            owner="gptme",
            repo="gptme",
            comment_id=99,
            expected_reviewer="ghost",
        )
    assert ok is False
    assert body == ""


def test_get_github_pr_content_handles_null_review_comment_user() -> None:
    pr_view_stdout = (
        '{"number": 42, "title": "Test PR", "body": "PR body", '
        '"author": {"login": "alice"}, "state": "OPEN", "comments": []}'
    )
    review_comments_stdout = (
        '[{"id": 101, "user": null, "body": "Ghost comment", '
        '"path": "foo.py", "line": 7, "diff_hunk": ""}]'
    )
    graphql_stdout = (
        '{"data": {"repository": {"pullRequest": {"reviewThreads": {"nodes": []}}}}}'
    )

    class FakeResult:
        def __init__(self, stdout: str, returncode: int = 0) -> None:
            self.stdout = stdout
            self.returncode = returncode
            self.stderr = ""

    def fake_run(cmd: list[str], **_kwargs: object) -> FakeResult:
        if "pr" in cmd and "view" in cmd:
            return FakeResult(pr_view_stdout)
        if "graphql" in cmd:
            return FakeResult(graphql_stdout)
        if "pulls/42/comments" in " ".join(cmd):
            return FakeResult(review_comments_stdout)
        return FakeResult("")

    with (
        patch("gptme.util.gh.shutil.which", return_value="/usr/bin/gh"),
        patch("gptme.util.gh.subprocess.run", side_effect=fake_run),
    ):
        content = get_github_pr_content("https://github.com/gptme/gptme/pull/42")

    assert content is not None
    assert "**@unknown** on foo.py:7 (ID: 101):" in content
    assert "Ghost comment" in content
