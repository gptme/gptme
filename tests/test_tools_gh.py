"""Unit tests for the gh tool (gptme/tools/gh.py).

Tests _get_pr_check_runs, _wait_for_checks, _format_check_results,
_extract_url, _handle_pr_status, _handle_pr_merge, _resolve_ref,
execute_gh, and pass-through with mocked subprocess.
"""

import json
import subprocess
import time
from unittest.mock import MagicMock, patch

import pytest

from gptme.tools.gh import (
    _extract_url,
    _format_check_results,
    _get_checks_timeout,
    _get_pr_check_runs,
    _handle_pr_merge,
    _handle_pr_status,
    _passthrough_gh,
    _resolve_ref,
    _wait_for_checks,
    execute_gh,
)


class _GhTime:
    """Stand-in for the ``time`` module as imported by ``gptme.tools.gh``.

    ``patch("gptme.tools.gh.time.sleep")`` resolves ``gptme.tools.gh.time`` to
    the real ``time`` module and patches ``sleep`` on it — process-wide. Any
    background thread that happens to sleep during the test is then counted by
    ``mock_sleep``, so ``assert_not_called()`` fails with sleeps the poll loop
    never made (observed in CI: "Expected 'sleep' to not have been called.
    Called 544 times." — all ``call(0.05)``, while the poll interval is 10s).

    Patching the *name* ``time`` in gh's own namespace scopes the mock to gh
    while leaving real ``time.time``/``time.strftime`` available.
    """

    def __init__(self):
        self.sleep = MagicMock(name="gh.time.sleep")

    def __getattr__(self, name):
        return getattr(time, name)


def patch_gh_sleep(func):
    """Patch only gh's own ``time``; injects the sleep mock as the last arg."""
    return patch("gptme.tools.gh.time", new_callable=_GhTime)(func)


# --- Fixtures ---


def _make_check_run(
    name: str,
    status: str = "completed",
    conclusion: str | None = "success",
    run_id: int = 1,
    html_url: str = "",
) -> dict:
    """Helper to create a check run dict."""
    run: dict = {
        "name": name,
        "status": status,
        "conclusion": conclusion,
        "id": run_id,
    }
    if html_url:
        run["html_url"] = html_url
    return run


def _mock_subprocess_run(stdout: str, returncode: int = 0):
    """Create a mock subprocess response, including the API pagination envelope."""
    try:
        data = json.loads(stdout)
    except json.JSONDecodeError:
        pass  # Retain deliberately malformed responses.
    else:
        if isinstance(data, dict) and "check_runs" in data:
            data.setdefault("total_count", len(data["check_runs"]))
            # Older fixtures reused the default ID; real check runs have unique IDs.
            for index, run in enumerate(data["check_runs"]):
                run["id"] = index + 1
            stdout = json.dumps(data)
    result = MagicMock()
    result.stdout = stdout
    result.stderr = ""
    result.returncode = returncode
    return result


# --- _extract_url ---


class TestExtractUrl:
    def test_from_args(self):
        url = _extract_url(["pr", "status", "https://github.com/o/r/pull/1"], None)
        assert url == "https://github.com/o/r/pull/1"

    def test_from_kwargs(self):
        url = _extract_url(None, {"url": "https://github.com/o/r/pull/2"})
        assert url == "https://github.com/o/r/pull/2"

    def test_from_args_with_offset(self):
        url = _extract_url(
            ["checks", "https://github.com/o/r/pull/3"], None, arg_offset=1
        )
        assert url == "https://github.com/o/r/pull/3"

    def test_no_url_none_args(self):
        assert _extract_url(None, None) is None

    def test_no_url_short_args(self):
        assert _extract_url(["pr", "status"], None) is None

    def test_no_url_empty_kwargs(self):
        assert _extract_url(None, {}) is None


# --- _get_pr_check_runs ---


class TestGetPrCheckRuns:
    @patch("gptme.tools.gh.subprocess.run")
    def test_success(self, mock_run):
        pr_data = {"head": {"sha": "abc1234def"}}
        check_data = {
            "check_runs": [
                _make_check_run("build", "completed", "success"),
                _make_check_run("test", "completed", "failure"),
            ]
        }
        mock_run.side_effect = [
            _mock_subprocess_run(json.dumps(pr_data)),
            _mock_subprocess_run(json.dumps(check_data)),
        ]

        sha, runs, error = _get_pr_check_runs("owner", "repo", 42)
        assert sha == "abc1234def"
        assert runs is not None
        assert len(runs) == 2
        assert error is None

    @patch("gptme.tools.gh.subprocess.run")
    def test_missing_head_sha(self, mock_run):
        pr_data: dict = {"head": {}}  # No sha field
        mock_run.return_value = _mock_subprocess_run(json.dumps(pr_data))

        sha, runs, error = _get_pr_check_runs("owner", "repo", 1)
        assert sha is None
        assert runs is None
        assert error == "Could not get HEAD commit SHA"

    @patch("gptme.tools.gh.subprocess.run")
    def test_api_error(self, mock_run):
        mock_run.side_effect = subprocess.CalledProcessError(1, "gh")

        sha, runs, error = _get_pr_check_runs("owner", "repo", 1)
        assert sha is None
        assert runs is None
        assert error is not None
        assert "Failed to fetch check status" in error

    @patch("gptme.tools.gh.subprocess.run")
    def test_json_decode_error(self, mock_run):
        mock_run.return_value = _mock_subprocess_run("not json")

        sha, runs, error = _get_pr_check_runs("owner", "repo", 1)
        assert sha is None
        assert runs is None
        assert error is not None
        assert "Failed to parse check data" in error

    @patch("gptme.tools.gh.subprocess.run")
    def test_empty_check_runs(self, mock_run):
        pr_data: dict = {"head": {"sha": "abc123"}}
        check_data: dict = {"check_runs": []}
        mock_run.side_effect = [
            _mock_subprocess_run(json.dumps(pr_data)),
            _mock_subprocess_run(json.dumps(check_data)),
        ]

        sha, runs, error = _get_pr_check_runs("owner", "repo", 1)
        assert sha == "abc123"
        assert runs == []
        assert error is None


# --- _format_check_results ---


class TestFormatCheckResults:
    def test_all_passed(self):
        runs = [
            _make_check_run("build", "completed", "success"),
            _make_check_run("test", "completed", "success"),
            _make_check_run("lint", "completed", "success"),
        ]
        result = _format_check_results(runs, "abc1234def5678", 42)
        assert "PR #42" in result
        assert "abc1234" in result
        assert "✅ 3 passed" in result
        assert "❌" not in result

    def test_with_failures(self):
        runs = [
            _make_check_run("build", "completed", "success"),
            _make_check_run(
                "test",
                "completed",
                "failure",
                run_id=99,
                html_url="https://github.com/o/r/actions/runs/12345/jobs/99",
            ),
        ]
        result = _format_check_results(runs, "abc1234", 10)
        assert "✅ 1 passed" in result
        assert "❌ 1 failed" in result
        assert "test" in result
        assert "12345" in result  # run ID from URL

    def test_in_progress(self):
        runs = [
            _make_check_run("build", "completed", "success"),
            _make_check_run("test", "in_progress", None),
            _make_check_run("lint", "queued", None),
        ]
        result = _format_check_results(runs, "abc1234", 5)
        assert "✅ 1 passed" in result
        assert "🔄 2 in progress" in result
        assert "test" in result  # in_progress run name shown

    def test_cancelled_and_skipped(self):
        runs = [
            _make_check_run("build", "completed", "success"),
            _make_check_run("optional", "completed", "cancelled"),
            _make_check_run("skip-me", "completed", "skipped"),
        ]
        result = _format_check_results(runs, "abc1234", 7)
        assert "✅ 1 passed" in result
        assert "🚫 1 cancelled" in result
        assert "⏭️ 1 skipped" in result

    def test_empty_check_runs(self):
        result = _format_check_results([], "abc1234", 1)
        assert "Total: 0" in result

    @pytest.mark.parametrize(
        ("conclusion", "expected"),
        [
            ("success", "1 passed"),
            ("failure", "1 failed"),
            ("cancelled", "1 cancelled"),
            ("neutral", "1 neutral"),
            ("skipped", "1 skipped"),
            ("timed_out", "1 failed"),
            ("action_required", "1 failed"),
            ("stale", "1 failed"),
            ("startup_failure", "1 failed"),
            ("future_conclusion", "1 failed"),
            (None, "1 failed"),
            ("pending", "1 failed"),
        ],
    )
    def test_terminal_conclusions(self, conclusion, expected):
        runs = [
            _make_check_run(
                "build",
                "completed",
                conclusion,
                html_url="https://github.com/o/r/actions/runs/123/jobs/456",
            )
        ]
        result = _format_check_results(runs, "abc1234", 1)
        assert expected in result
        if conclusion != "success":
            assert "1 passed" not in result
        if expected == "1 failed":
            assert "build" in result
            assert str(conclusion) in result
            assert "run 123" in result

    @pytest.mark.parametrize(
        "url",
        [
            "https://ci.example.test/build/123",
            "https://ci.example.test/actions/runs/123",
        ],
    )
    def test_external_failure_preserves_url(self, url):
        runs = [
            _make_check_run(
                "external",
                conclusion="failure",
                run_id=789,
                html_url=url,
            )
        ]
        result = _format_check_results(runs, "abc1234", 1)
        assert url in result
        assert "gh run view" not in result
        assert "run 789" not in result

    def test_failed_check_with_null_url(self):
        run = _make_check_run("build", conclusion="failure", run_id=789)
        run["html_url"] = None
        result = _format_check_results([run], "abc1234", 1)
        assert "1 failed" in result
        assert "build (failure)" in result
        assert "gh run view" not in result
        assert "run 789" not in result

    def test_pending_status(self):
        runs = [_make_check_run("deploy", "pending", None)]
        result = _format_check_results(runs, "abc1234", 3)
        assert "🔄 1 in progress" in result


# --- _get_checks_timeout ---


class TestGetChecksTimeout:
    def test_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("GPTME_GH_CHECKS_TIMEOUT", raising=False)
        assert _get_checks_timeout() == 60.0

    def test_zero_returns_immediately(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GPTME_GH_CHECKS_TIMEOUT", "0")
        assert _get_checks_timeout() == 0.0

    @pytest.mark.parametrize("raw", ["nope", "-1", "nan", "inf", ""])
    def test_invalid_falls_back(
        self, monkeypatch: pytest.MonkeyPatch, raw: str
    ) -> None:
        monkeypatch.setenv("GPTME_GH_CHECKS_TIMEOUT", raw)
        assert _get_checks_timeout() == 60.0


# --- _wait_for_checks ---


class TestWaitForChecks:
    @patch_gh_sleep
    @patch("gptme.tools.gh.subprocess.run")
    def test_failed_check_with_null_url(self, mock_run, gh_time):
        run = _make_check_run("build", conclusion="failure", run_id=789)
        run["html_url"] = None
        mock_run.return_value = _mock_subprocess_run(json.dumps({"check_runs": [run]}))
        result = list(_wait_for_checks("o", "r", "", commit_sha="abc1234"))[-1].content
        assert "Checks failed" in result
        assert "build (failure)" in result
        assert "gh run view" not in result
        assert "run 789" not in result
        gh_time.sleep.assert_not_called()

    @pytest.mark.parametrize(
        "url",
        [
            "https://ci.example.test/build/123",
            "https://ci.example.test/actions/runs/123",
        ],
    )
    @patch_gh_sleep
    @patch("gptme.tools.gh.subprocess.run")
    def test_external_failure_preserves_url(self, mock_run, gh_time, url):
        runs = [
            _make_check_run(
                "external",
                conclusion="failure",
                run_id=789,
                html_url=url,
            )
        ]
        mock_run.return_value = _mock_subprocess_run(json.dumps({"check_runs": runs}))
        result = list(_wait_for_checks("o", "r", "", commit_sha="abc1234"))[-1].content
        assert url in result
        assert "gh run view" not in result
        assert "run 789" not in result
        gh_time.sleep.assert_not_called()

    @pytest.mark.parametrize(
        ("conclusion", "expected"),
        [
            ("success", "All checks passed"),
            ("failure", "Checks failed"),
            ("cancelled", "Checks cancelled"),
            ("neutral", "1 neutral"),
            ("skipped", "1 skipped"),
            ("timed_out", "Checks failed"),
            ("action_required", "Checks failed"),
            ("stale", "Checks failed"),
            ("startup_failure", "Checks failed"),
            ("future_conclusion", "Checks failed"),
            (None, "Checks failed"),
            ("pending", "Checks failed"),
        ],
    )
    @patch_gh_sleep
    @patch("gptme.tools.gh.subprocess.run")
    def test_terminal_conclusions(self, mock_run, gh_time, conclusion, expected):
        runs = [
            _make_check_run(
                "build",
                "completed",
                conclusion,
                html_url="https://github.com/o/r/actions/runs/123/jobs/456",
            )
        ]
        mock_run.return_value = _mock_subprocess_run(json.dumps({"check_runs": runs}))
        messages = list(_wait_for_checks("o", "r", "", commit_sha="abc1234"))
        result = "\n".join(m.content for m in messages)
        assert expected in messages[-1].content
        if conclusion != "success":
            assert "All checks passed" not in result
            assert "1 passed" not in result
        if expected == "Checks failed":
            assert "build" in messages[-1].content
            assert str(conclusion) in messages[-1].content
            assert "run 123" in messages[-1].content
        gh_time.sleep.assert_not_called()

    @pytest.mark.parametrize(
        "status", ["queued", "pending", "in_progress", "waiting", "requested"]
    )
    @patch_gh_sleep
    @patch("gptme.tools.gh.subprocess.run")
    def test_pending_states_keep_polling(self, mock_run, gh_time, status):
        pending = [_make_check_run("build", status, None)]
        complete = [_make_check_run("build", "completed", "success")]
        mock_run.side_effect = [
            _mock_subprocess_run(json.dumps({"check_runs": pending})),
            _mock_subprocess_run(json.dumps({"check_runs": complete})),
        ]
        messages = list(_wait_for_checks("o", "r", "", commit_sha="abc1234"))
        assert "in progress" in messages[1].content
        assert "All checks passed" in messages[-1].content
        gh_time.sleep.assert_called_once_with(10)

    @patch_gh_sleep
    @patch("gptme.tools.gh.subprocess.run")
    @patch("gptme.tools.gh._get_pr_check_runs")
    def test_all_pass_immediately(self, mock_get_pr, mock_run, gh_time):
        """All checks already completed successfully."""
        check_runs = [
            _make_check_run("build", "completed", "success"),
            _make_check_run("test", "completed", "success"),
        ]
        mock_get_pr.return_value = ("abc1234", check_runs, None)
        # The poll loop also calls subprocess.run directly
        mock_run.return_value = _mock_subprocess_run(
            json.dumps({"check_runs": check_runs})
        )

        url = "https://github.com/owner/repo/pull/1"
        messages = list(_wait_for_checks("owner", "repo", url))

        # Should have: waiting message, status update, final success
        assert any("Waiting for checks" in m.content for m in messages)
        assert any("All checks passed" in m.content for m in messages)
        gh_time.sleep.assert_not_called()

    @patch_gh_sleep
    @patch("gptme.tools.gh.subprocess.run")
    @patch("gptme.tools.gh._get_pr_check_runs")
    def test_failure_detected(self, mock_get_pr, mock_run, gh_time):
        """Checks complete with failures."""
        check_runs = [
            _make_check_run("build", "completed", "success"),
            _make_check_run(
                "test",
                "completed",
                "failure",
                run_id=555,
                html_url="https://github.com/o/r/actions/runs/777/jobs/555",
            ),
        ]
        mock_get_pr.return_value = ("abc1234", check_runs, None)
        mock_run.return_value = _mock_subprocess_run(
            json.dumps({"check_runs": check_runs})
        )

        url = "https://github.com/owner/repo/pull/2"
        messages = list(_wait_for_checks("owner", "repo", url))

        assert any("Checks failed" in m.content for m in messages)
        assert any("test" in m.content for m in messages)
        assert any("777" in m.content for m in messages)  # run ID from URL

    @patch_gh_sleep
    @patch("gptme.tools.gh.subprocess.run")
    @patch("gptme.tools.gh._get_pr_check_runs")
    def test_in_progress_then_complete(self, mock_get_pr, mock_run, gh_time):
        """Checks transition from in_progress to completed."""
        initial_runs = [
            _make_check_run("build", "completed", "success"),
            _make_check_run("test", "in_progress", None),
        ]
        final_runs = [
            _make_check_run("build", "completed", "success"),
            _make_check_run("test", "completed", "success"),
        ]
        mock_get_pr.return_value = ("abc1234", initial_runs, None)
        mock_run.side_effect = [
            _mock_subprocess_run(json.dumps({"check_runs": initial_runs})),
            _mock_subprocess_run(json.dumps({"check_runs": final_runs})),
        ]

        url = "https://github.com/owner/repo/pull/3"
        messages = list(_wait_for_checks("owner", "repo", url))

        assert any("in progress" in m.content for m in messages)
        assert any("All checks passed" in m.content for m in messages)
        gh_time.sleep.assert_called_once_with(10)

    @patch_gh_sleep
    @patch("gptme.tools.gh.subprocess.run")
    def test_with_commit_sha(self, mock_run, gh_time):
        """Using explicit commit SHA bypasses PR lookup."""
        check_runs = [_make_check_run("build", "completed", "success")]
        mock_run.return_value = _mock_subprocess_run(
            json.dumps({"check_runs": check_runs})
        )

        url = "https://github.com/owner/repo/pull/4"
        messages = list(_wait_for_checks("owner", "repo", url, commit_sha="deadbeef"))

        assert any(
            "Waiting for checks on commit deadbee" in m.content for m in messages
        )
        assert any("All checks passed" in m.content for m in messages)
        gh_time.sleep.assert_not_called()

    @patch("gptme.tools.gh._get_pr_check_runs")
    def test_error_from_get_pr(self, mock_get_pr):
        """Error fetching PR check runs."""
        mock_get_pr.return_value = (None, None, "API rate limited")

        url = "https://github.com/owner/repo/pull/5"
        messages = list(_wait_for_checks("owner", "repo", url))

        assert len(messages) == 1
        assert "API rate limited" in messages[0].content

    def test_invalid_url(self):
        """Invalid GitHub URL returns error."""
        messages = list(_wait_for_checks("owner", "repo", "https://invalid.com"))

        assert len(messages) == 1
        assert "Could not parse PR number" in messages[0].content

    @patch("gptme.tools.gh._get_pr_check_runs")
    def test_no_checks_found(self, mock_get_pr):
        """PR has no check runs."""
        mock_get_pr.return_value = ("abc1234", [], None)

        url = "https://github.com/owner/repo/pull/6"
        messages = list(_wait_for_checks("owner", "repo", url))

        assert any("No checks found" in m.content for m in messages)

    @patch_gh_sleep
    @patch("gptme.tools.gh.subprocess.run")
    @patch("gptme.tools.gh._get_pr_check_runs")
    def test_cancelled_checks(self, mock_get_pr, mock_run, gh_time):
        """All checks complete but some cancelled."""
        check_runs = [
            _make_check_run("build", "completed", "success"),
            _make_check_run("deploy", "completed", "cancelled"),
        ]
        mock_get_pr.return_value = ("abc1234", check_runs, None)
        mock_run.return_value = _mock_subprocess_run(
            json.dumps({"check_runs": check_runs})
        )

        url = "https://github.com/owner/repo/pull/7"
        messages = list(_wait_for_checks("owner", "repo", url))

        assert any("cancelled" in m.content.lower() for m in messages)

    @patch_gh_sleep
    @patch("gptme.tools.gh.subprocess.run")
    @patch("gptme.tools.gh._get_pr_check_runs")
    def test_poll_api_error(self, mock_get_pr, mock_run, gh_time):
        """API error during polling loop."""
        initial_runs = [_make_check_run("build", "in_progress", None)]
        mock_get_pr.return_value = ("abc1234", initial_runs, None)
        mock_run.side_effect = subprocess.CalledProcessError(1, "gh")

        url = "https://github.com/owner/repo/pull/8"
        messages = list(_wait_for_checks("owner", "repo", url))

        assert any("Error fetching checks" in m.content for m in messages)
        gh_time.sleep.assert_not_called()

    @patch_gh_sleep
    @patch("gptme.tools.gh.subprocess.run")
    def test_failed_and_pending_returns_early(self, mock_run, gh_time):
        """A known failure returns immediately even if other checks are pending."""
        runs = [
            _make_check_run(
                "typecheck",
                "completed",
                "failure",
                run_id=1,
                html_url="https://github.com/o/r/actions/runs/111/jobs/1",
            ),
            _make_check_run("test", "in_progress", None, run_id=2),
        ]
        mock_run.return_value = _mock_subprocess_run(json.dumps({"check_runs": runs}))
        messages = list(_wait_for_checks("o", "r", "", commit_sha="abc1234"))
        result = messages[-1].content
        assert "Checks failed" in result
        assert "1 still running" in result
        assert "typecheck (failure)" in result
        assert "run 111" in result
        assert "gh run view 111 --log-failed" in result
        assert "Still running: test" in result
        gh_time.sleep.assert_not_called()

    @patch_gh_sleep
    @patch("gptme.tools.gh.subprocess.run")
    def test_pending_beyond_wait_budget(self, mock_run, gh_time, monkeypatch):
        """All-pending checks return a snapshot once the wait budget elapses."""
        monkeypatch.setenv("GPTME_GH_CHECKS_TIMEOUT", "0")
        runs = [
            _make_check_run("lint", "in_progress", None, run_id=1),
            _make_check_run("test", "queued", None, run_id=2),
        ]
        mock_run.return_value = _mock_subprocess_run(json.dumps({"check_runs": runs}))
        messages = list(_wait_for_checks("o", "r", "", commit_sha="abc1234"))
        result = messages[-1].content
        joined = "\n".join(m.content for m in messages)
        assert "Stopped waiting after 0s" in result
        assert "2 checks still running" in result
        assert "in progress" in result
        assert "Still running:" in result
        assert "lint" in result
        assert "test" in result
        assert "All checks passed" not in joined
        assert "Checks failed" not in joined
        gh_time.sleep.assert_not_called()

    @patch_gh_sleep
    @patch("gptme.tools.gh.subprocess.run")
    def test_exhausted_budget_skips_extra_fetch(
        self, mock_run, gh_time, monkeypatch: pytest.MonkeyPatch
    ):
        """After sleeping the remaining budget, do not start another API poll."""
        monkeypatch.setenv("GPTME_GH_CHECKS_TIMEOUT", "5")
        runs = [_make_check_run("lint", "in_progress", None, run_id=1)]
        mock_run.return_value = _mock_subprocess_run(json.dumps({"check_runs": runs}))
        # start_time, remaining check, post-sleep deadline check
        gh_time.time = MagicMock(side_effect=[0.0, 0.0, 5.0])

        messages = list(_wait_for_checks("o", "r", "", commit_sha="abc1234"))
        result = messages[-1].content
        assert "Stopped waiting after 5s" in result
        assert "still running" in result
        gh_time.sleep.assert_called_once_with(5)
        assert mock_run.call_count == 1

    @patch_gh_sleep
    @patch("gptme.tools.gh.subprocess.run")
    def test_all_success_completion(self, mock_run, gh_time):
        """All-success completion still returns a passing result."""
        runs = [
            _make_check_run("build", "completed", "success", run_id=1),
            _make_check_run("test", "completed", "success", run_id=2),
        ]
        mock_run.return_value = _mock_subprocess_run(json.dumps({"check_runs": runs}))
        messages = list(_wait_for_checks("o", "r", "", commit_sha="abc1234"))
        assert any("All checks passed" in m.content for m in messages)
        gh_time.sleep.assert_not_called()


# --- _handle_pr_status ---


class TestHandlePrStatus:
    @patch("gptme.tools.gh._get_pr_check_runs")
    def test_success(self, mock_get_pr):
        runs = [_make_check_run("build", "completed", "success")]
        mock_get_pr.return_value = ("abc1234", runs, None)

        messages = list(
            _handle_pr_status(
                ["pr", "status", "https://github.com/owner/repo/pull/1"], None
            )
        )
        assert len(messages) == 1
        assert "PR #1" in messages[0].content
        assert "✅" in messages[0].content

    def test_no_url(self):
        messages = list(_handle_pr_status(["pr", "status"], None))
        assert len(messages) == 1
        assert "No PR reference provided" in messages[0].content

    def test_invalid_url(self):
        messages = list(
            _handle_pr_status(["pr", "status", "https://invalid.com"], None)
        )
        assert len(messages) == 1
        assert "Could not parse GitHub reference" in messages[0].content

    @patch("gptme.tools.gh._get_pr_check_runs")
    def test_error(self, mock_get_pr):
        mock_get_pr.return_value = (None, None, "Network error")

        messages = list(
            _handle_pr_status(
                ["pr", "status", "https://github.com/owner/repo/pull/1"], None
            )
        )
        assert len(messages) == 1
        assert "Network error" in messages[0].content

    @patch("gptme.tools.gh._get_pr_check_runs")
    def test_no_checks(self, mock_get_pr):
        mock_get_pr.return_value = ("abc1234", [], None)

        messages = list(
            _handle_pr_status(
                ["pr", "status", "https://github.com/owner/repo/pull/1"], None
            )
        )
        assert len(messages) == 1
        assert "No checks found" in messages[0].content

    @patch("gptme.tools.gh.subprocess.run")
    def test_with_commit_sha(self, mock_run):
        """Status check with explicit commit SHA."""
        check_runs = [_make_check_run("build", "completed", "success")]
        mock_run.return_value = _mock_subprocess_run(
            json.dumps({"check_runs": check_runs})
        )

        messages = list(
            _handle_pr_status(
                [
                    "pr",
                    "status",
                    "https://github.com/owner/repo/pull/1",
                    "deadbeef",
                ],
                None,
            )
        )
        assert len(messages) == 1
        assert "PR #1" in messages[0].content

    @patch("gptme.tools.gh.subprocess.run")
    def test_commit_sha_api_error(self, mock_run):
        """API error when checking specific commit SHA."""
        mock_run.side_effect = subprocess.CalledProcessError(1, "gh")

        messages = list(
            _handle_pr_status(
                [
                    "pr",
                    "status",
                    "https://github.com/owner/repo/pull/1",
                    "deadbeef",
                ],
                None,
            )
        )
        assert len(messages) == 1
        assert "Failed to fetch checks" in messages[0].content


# --- execute_gh ---


class TestExecuteGh:
    @patch("gptme.tools.gh._handle_pr_status")
    def test_dispatch_status(self, mock_status):
        """gh pr status dispatches to _handle_pr_status."""
        mock_status.return_value = iter([])
        list(execute_gh(None, ["pr", "status", "url"], None))
        mock_status.assert_called_once()

    @patch("gptme.tools.gh._wait_for_checks")
    def test_dispatch_checks(self, mock_wait):
        """gh pr checks dispatches to _wait_for_checks."""
        mock_wait.return_value = iter([])
        list(
            execute_gh(
                None,
                ["pr", "checks", "https://github.com/owner/repo/pull/1"],
                None,
            )
        )
        mock_wait.assert_called_once()

    @patch("gptme.tools.gh._passthrough_gh")
    def test_unknown_command_passes_through_to_cli(self, mock_passthrough):
        """Unknown commands dispatch to the gh CLI pass-through."""
        mock_passthrough.return_value = iter([])
        list(execute_gh(None, ["unknown", "command"], None))
        mock_passthrough.assert_called_once_with(["unknown", "command"], None)

    def test_pr_checks_no_url(self):
        messages = list(execute_gh(None, ["pr", "checks"], None))
        assert len(messages) == 1
        assert "No PR reference provided" in messages[0].content

    def test_pr_view_no_url(self):
        messages = list(execute_gh(None, ["pr", "view"], None))
        assert len(messages) == 1
        assert "No PR reference provided" in messages[0].content

    @patch("gptme.tools.gh.get_github_pr_content")
    def test_pr_view_success(self, mock_content):
        """gh pr view returns content."""
        mock_content.return_value = "PR content here"
        messages = list(
            execute_gh(
                None,
                ["pr", "view", "https://github.com/owner/repo/pull/1"],
                None,
            )
        )
        assert len(messages) == 1
        assert messages[0].content == "PR content here"

    @patch("gptme.tools.gh.get_github_pr_content")
    def test_pr_view_invalid_url(self, mock_content):
        """gh pr view with invalid URL."""
        mock_content.return_value = None
        messages = list(execute_gh(None, ["pr", "view", "https://invalid.com"], None))
        assert len(messages) == 1
        assert "Could not parse GitHub reference" in messages[0].content

    @patch("gptme.tools.gh.get_github_pr_content")
    def test_pr_view_fetch_failure(self, mock_content):
        """gh pr view when fetch fails but URL is valid."""
        mock_content.return_value = None
        messages = list(
            execute_gh(
                None,
                ["pr", "view", "https://github.com/owner/repo/pull/1"],
                None,
            )
        )
        assert len(messages) == 1
        assert "Failed to fetch PR content" in messages[0].content

    def test_pr_checks_invalid_url(self):
        """gh pr checks with invalid URL."""
        messages = list(execute_gh(None, ["pr", "checks", "https://invalid.com"], None))
        assert len(messages) == 1
        assert "Could not parse GitHub reference" in messages[0].content

    # --- gh issue view ---

    def test_issue_view_no_ref(self):
        """gh issue view with no reference."""
        messages = list(execute_gh(None, ["issue", "view"], None))
        assert len(messages) == 1
        assert "No issue reference provided" in messages[0].content

    def test_issue_view_invalid_url(self):
        """gh issue view with invalid URL."""
        messages = list(
            execute_gh(None, ["issue", "view", "https://invalid.com"], None)
        )
        assert len(messages) == 1
        assert "Could not parse GitHub reference" in messages[0].content

    def test_issue_view_rejects_pr_url(self):
        """gh issue view rejects PR references with a helpful message."""
        messages = list(
            execute_gh(
                None,
                ["issue", "view", "https://github.com/owner/repo/pull/42"],
                None,
            )
        )
        assert len(messages) == 1
        assert "Reference is not a GitHub issue" in messages[0].content
        assert "Use `gh pr view` for pull requests" in messages[0].content

    @patch("gptme.tools.gh.get_github_issue_content")
    def test_issue_view_success(self, mock_content):
        """gh issue view returns content."""
        mock_content.return_value = "Issue content here"
        messages = list(
            execute_gh(
                None,
                ["issue", "view", "https://github.com/owner/repo/issues/42"],
                None,
            )
        )
        assert len(messages) == 1
        assert messages[0].content == "Issue content here"
        mock_content.assert_called_once_with("owner", "repo", "42")

    @patch("gptme.tools.gh.get_github_issue_content")
    def test_issue_view_shorthand_ref(self, mock_content):
        """gh issue view with owner/repo#N shorthand."""
        mock_content.return_value = "Issue body"
        messages = list(execute_gh(None, ["issue", "view", "owner/repo#42"], None))
        assert len(messages) == 1
        assert messages[0].content == "Issue body"
        mock_content.assert_called_once_with("owner", "repo", "42")

    @patch("gptme.tools.gh.get_github_issue_content")
    def test_issue_view_fetch_failure(self, mock_content):
        """gh issue view when fetch fails."""
        mock_content.return_value = None
        messages = list(
            execute_gh(
                None,
                ["issue", "view", "https://github.com/owner/repo/issues/42"],
                None,
            )
        )
        assert len(messages) == 1
        assert "Failed to fetch issue content" in messages[0].content

    # --- gh run view ---

    def test_run_view_no_id(self):
        """gh run view with no run ID."""
        messages = list(execute_gh(None, ["run", "view"], None))
        assert len(messages) == 1
        assert "No run ID provided" in messages[0].content

    def test_run_view_invalid_id(self):
        """gh run view with non-numeric ID."""
        messages = list(execute_gh(None, ["run", "view", "not-a-number"], None))
        assert len(messages) == 1
        assert "Invalid run ID" in messages[0].content

    @patch("gptme.tools.gh.get_github_run_logs")
    def test_run_view_success(self, mock_logs):
        """gh run view returns formatted logs."""
        mock_logs.return_value = "## Run 12345: Test\n\n❌ test: failure"
        messages = list(execute_gh(None, ["run", "view", "12345"], None))
        assert len(messages) == 1
        assert "Run 12345" in messages[0].content
        mock_logs.assert_called_once_with("12345")

    @pytest.mark.parametrize(
        "argv",
        [
            ["run", "view", "12345", "--repo", "other/repo"],
            ["run", "view", "12345", "--repo=other/repo"],
            ["run", "view", "12345", "-R", "other/repo"],
            ["run", "view", "12345", "-Rother/repo"],
            ["run", "view", "12345", "-R=other/repo"],
            ["run", "view", "12345", "--repo", "first/repo", "-R", "other/repo"],
        ],
    )
    @patch("gptme.tools.gh.get_github_run_logs")
    def test_run_view_forwards_explicit_repo(self, mock_logs, argv):
        """An explicit --repo/-R reaches get_github_run_logs (positional args)."""
        mock_logs.return_value = "## Run 12345: Test"
        messages = list(execute_gh(None, argv, None))
        assert len(messages) == 1
        assert "Run 12345" in messages[0].content
        mock_logs.assert_called_once_with("12345", repo="other/repo")

    @pytest.mark.parametrize(
        "command",
        [
            "run view 12345 --repo other/repo",
            "run view 12345 --repo=other/repo",
            "run view 12345 -R other/repo",
            "run view 12345 -Rother/repo",
        ],
    )
    @patch("gptme.tools.gh.get_github_run_logs")
    def test_run_view_forwards_explicit_repo_structured(self, mock_logs, command):
        """An explicit --repo/-R reaches get_github_run_logs (structured command)."""
        mock_logs.return_value = "## Run 12345: Test"
        messages = list(execute_gh(None, None, {"command": command}))
        assert len(messages) == 1
        mock_logs.assert_called_once_with("12345", repo="other/repo")

    @pytest.mark.parametrize(
        "argv",
        [
            ["run", "view", "12345", "--repo"],
            ["run", "view", "12345", "-R"],
            ["run", "view", "12345", "--repo="],
            ["run", "view", "12345", "-R="],
            ["run", "view", "12345", "-R", ""],
            ["run", "view", "12345", "--repo", "--log-failed"],
            ["run", "view", "12345", "--repo", "noslash"],
            ["run", "view", "12345", "--repo", "a/b/c/d"],
            ["run", "view", "12345", "-R", "owner/"],
            ["run", "view", "12345", "--repo", "-owner/repo"],
            ["run", "view", "12345", "--repo", "owner/repo\n"],
        ],
    )
    @patch("gptme.util.gh.subprocess.run")
    @patch("gptme.tools.gh.get_github_run_logs")
    def test_run_view_rejects_bad_repo_before_spend(self, mock_logs, mock_run, argv):
        """Missing/malformed repo values fail without any subprocess call."""
        messages = list(execute_gh(None, argv, None))
        assert len(messages) == 1
        assert "repo" in messages[0].content.lower()
        assert "Error" in messages[0].content
        mock_logs.assert_not_called()
        mock_run.assert_not_called()

    @patch("gptme.tools.gh.get_github_run_logs")
    def test_run_view_without_repo_keeps_old_call(self, mock_logs):
        """No repo flag: the utility is called exactly as before."""
        mock_logs.return_value = "## Run 12345: Test"
        list(execute_gh(None, None, {"command": "run view 12345"}))
        mock_logs.assert_called_once_with("12345")

    @patch("gptme.tools.gh.get_github_run_logs")
    def test_run_view_fetch_failure(self, mock_logs):
        """gh run view when fetch fails."""
        mock_logs.return_value = None
        messages = list(execute_gh(None, ["run", "view", "12345"], None))
        assert len(messages) == 1
        assert "Failed to fetch run" in messages[0].content

    # --- pass-through ---

    @patch("gptme.tools.gh.subprocess.run")
    def test_unknown_command_passes_through(self, mock_run):
        """Unknown commands pass through to gh CLI."""
        mock_run.return_value = MagicMock(
            stdout="output from gh", stderr="", returncode=0
        )
        messages = list(execute_gh(None, ["issue", "list", "--repo", "o/r"], None))
        assert len(messages) == 1
        assert messages[0].content == "output from gh"
        mock_run.assert_called_once()
        cmd = mock_run.call_args[0][0]
        assert cmd == ["gh", "issue", "list", "--repo", "o/r"]

    @patch("gptme.tools.gh.subprocess.run")
    def test_passthrough_error(self, mock_run):
        """Pass-through reports gh CLI errors, including partial stdout."""
        mock_run.return_value = MagicMock(
            stdout="partial results", stderr="not found", returncode=1
        )
        messages = list(execute_gh(None, ["bad", "command"], None))
        assert len(messages) == 1
        assert "Error (exit 1)" in messages[0].content
        assert "stderr:\nnot found" in messages[0].content
        assert "stdout:\npartial results" in messages[0].content

    @patch("gptme.tools.gh.subprocess.run")
    def test_passthrough_code_string(self, mock_run):
        """Code-string invocations are parsed and passed to gh."""
        mock_run.return_value = MagicMock(stdout="ok", stderr="", returncode=0)
        messages = list(_passthrough_gh(None, 'gh issue list --repo "o/r"'))
        assert len(messages) == 1
        assert messages[0].content == "ok"
        mock_run.assert_called_once_with(
            ["gh", "issue", "list", "--repo", "o/r"],
            cwd=None,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            check=False,
        )

    @patch("gptme.tools.gh.subprocess.run")
    def test_passthrough_runs_in_session_cwd(self, mock_run, tmp_path):
        """gh infers the repo from its cwd: use the session's, not the host's."""
        import contextvars

        from gptme.util.workspace import set_workspace_cwd

        mock_run.return_value = MagicMock(stdout="ok", stderr="", returncode=0)

        def run() -> None:
            set_workspace_cwd(str(tmp_path))
            list(_passthrough_gh(["pr", "list"], None))

        contextvars.copy_context().run(run)
        assert mock_run.call_args.kwargs["cwd"] == str(tmp_path)

    def test_passthrough_parse_error(self):
        """Malformed code-string invocations return a parse error."""
        messages = list(_passthrough_gh(None, 'gh issue comment --body "unterminated'))
        assert len(messages) == 1
        assert "Error parsing command" in messages[0].content

    @patch("gptme.tools.gh.subprocess.run")
    def test_passthrough_timeout(self, mock_run):
        """Pass-through reports timeouts cleanly."""
        mock_run.side_effect = subprocess.TimeoutExpired(["gh", "issue"], timeout=60)
        messages = list(_passthrough_gh(["issue", "list"], None))
        assert len(messages) == 1
        assert "timed out after 60 seconds" in messages[0].content

    @patch("gptme.tools.gh.subprocess.run")
    def test_passthrough_missing_cli(self, mock_run):
        """Pass-through reports missing gh CLI cleanly."""
        mock_run.side_effect = FileNotFoundError
        messages = list(_passthrough_gh(["issue", "list"], None))
        assert len(messages) == 1
        assert "gh CLI not found" in messages[0].content

    def test_passthrough_deleted_session_cwd(self, tmp_path):
        """A missing workspace is not misreported as a missing executable."""
        import contextvars

        from gptme.util.workspace import set_workspace_cwd

        ws = tmp_path / "deleted-workspace"
        ws.mkdir()
        ws.rmdir()

        def run():
            set_workspace_cwd(str(ws))
            return list(_passthrough_gh(["--version"], None))

        messages = contextvars.copy_context().run(run)
        assert len(messages) == 1
        assert "working directory" in messages[0].content
        assert str(ws) in messages[0].content
        assert "gh CLI not found" not in messages[0].content

    def test_passthrough_session_cwd_is_a_file(self, tmp_path):
        """A workspace replaced by a file is reported, not raised.

        POSIX raises NotADirectoryError here, as Windows does for a missing
        directory too, so this covers that handler on every platform.
        """
        import contextvars

        from gptme.util.workspace import set_workspace_cwd

        ws = tmp_path / "workspace"
        ws.write_text("not a directory", encoding="utf-8")

        def run():
            set_workspace_cwd(str(ws))
            return list(_passthrough_gh(["--version"], None))

        messages = contextvars.copy_context().run(run)
        assert len(messages) == 1
        assert "working directory" in messages[0].content
        assert str(ws) in messages[0].content

    def test_passthrough_no_command(self):
        """Pass-through rejects empty invocations explicitly."""
        messages = list(_passthrough_gh(None, None))
        assert len(messages) == 1
        assert messages[0].content == "Error: No command provided"

    @patch("gptme.tools.gh.subprocess.run")
    def test_passthrough_no_output(self, mock_run):
        """Successful pass-throughs with empty stdout report no output explicitly."""
        mock_run.return_value = MagicMock(stdout="", stderr="", returncode=0)
        messages = list(_passthrough_gh(["issue", "list"], None))
        assert len(messages) == 1
        assert messages[0].content == "(no output)"

    @patch("gptme.tools.gh.subprocess.run")
    def test_passthrough_oversized_stdout_is_saved(self, mock_run, tmp_path):
        """Oversized successful stdout is kept on disk, not just omitted."""
        from gptme.tools.gh import DEFAULT_LOG_MAX_TOKENS

        big = "x" * (DEFAULT_LOG_MAX_TOKENS * 4 + 100)
        mock_run.return_value = MagicMock(stdout=big, stderr="", returncode=0)
        manager = MagicMock(logdir=tmp_path)
        with patch("gptme.logmanager.LogManager.get_current_log", return_value=manager):
            messages = list(_passthrough_gh(["api", "repos/o/r/issues"], None))
        assert len(messages) == 1
        content = messages[0].content
        assert "was omitted" in content
        assert "Do not repeat a mutating command" in content
        saved = list((tmp_path / "tool-outputs" / "gh").glob("*.txt"))
        assert len(saved) == 1
        assert big in saved[0].read_text()
        assert str(saved[0]) in content

    @patch("gptme.tools.gh.subprocess.run")
    def test_passthrough_redacts_credentials_inline(self, mock_run, monkeypatch):
        """``gh auth token`` style output is redacted in the inline message."""
        monkeypatch.delenv("GPTME_SHELL_REDACT_SECRETS", raising=False)
        token = "ghp_" + "a1B2c3D4" * 5
        mock_run.return_value = MagicMock(stdout=token + "\n", stderr="", returncode=0)
        messages = list(_passthrough_gh(["auth", "token"], None))
        assert token not in messages[0].content
        assert "[REDACTED]" in messages[0].content

    @patch("gptme.tools.gh.subprocess.run")
    def test_passthrough_oversized_output_is_redacted_before_save(
        self, mock_run, tmp_path, monkeypatch
    ):
        """The retained file holds the redacted representation, not the raw text."""
        from gptme.tools.gh import DEFAULT_LOG_MAX_TOKENS

        monkeypatch.delenv("GPTME_SHELL_REDACT_SECRETS", raising=False)
        token = "ghp_" + "a1B2c3D4" * 5
        big = f"GITHUB_TOKEN={token}\n" + "x" * (DEFAULT_LOG_MAX_TOKENS * 4 + 100)
        mock_run.return_value = MagicMock(stdout=big, stderr="", returncode=0)
        manager = MagicMock(logdir=tmp_path)
        with patch("gptme.logmanager.LogManager.get_current_log", return_value=manager):
            messages = list(_passthrough_gh(["api", "repos/o/r/issues"], None))
        saved = list((tmp_path / "tool-outputs" / "gh").glob("*.txt"))
        assert len(saved) == 1
        text = saved[0].read_text()
        assert token not in text
        assert "GITHUB_TOKEN=[REDACTED]" in text
        # Oversized success returns a notice, not an inline payload preview.
        assert (
            "stdout exceeded the response limit and was omitted" in messages[0].content
        )
        assert str(saved[0]) in messages[0].content

    @patch("gptme.tools.gh.subprocess.run")
    def test_passthrough_failure_streams_redacted_before_save(
        self, mock_run, tmp_path, monkeypatch
    ):
        """A failed call's saved head and inline tail are both redacted."""
        from gptme.tools.gh import DEFAULT_LOG_MAX_TOKENS

        monkeypatch.delenv("GPTME_SHELL_REDACT_SECRETS", raising=False)
        token = "ghp_" + "a1B2c3D4" * 5
        tail_token = "ghp_" + "z9Y8x7W6" * 5
        big_err = (
            f"GH_TOKEN={token}\n"
            + "x" * (DEFAULT_LOG_MAX_TOKENS * 4 + 100)
            + f"\nTAIL_TOKEN={tail_token}"
        )
        mock_run.return_value = MagicMock(stdout="", stderr=big_err, returncode=1)
        manager = MagicMock(logdir=tmp_path)
        with patch("gptme.logmanager.LogManager.get_current_log", return_value=manager):
            messages = list(_passthrough_gh(["api", "repos/o/r/issues"], None))
        saved = list((tmp_path / "tool-outputs" / "gh").glob("*.txt"))
        assert len(saved) == 1
        text = saved[0].read_text()
        assert token not in text
        assert tail_token not in text
        assert "GH_TOKEN=[REDACTED]" in text
        assert "TAIL_TOKEN=[REDACTED]" in text
        assert token not in messages[0].content
        assert tail_token not in messages[0].content
        assert "TAIL_TOKEN=[REDACTED]" in messages[0].content

    @patch("gptme.tools.gh.subprocess.run")
    def test_passthrough_redaction_switch_disables(self, mock_run, monkeypatch):
        """``GPTME_SHELL_REDACT_SECRETS=0`` disables it, as for shell."""
        monkeypatch.setenv("GPTME_SHELL_REDACT_SECRETS", "0")
        token = "ghp_" + "a1B2c3D4" * 5
        mock_run.return_value = MagicMock(stdout=token, stderr="", returncode=0)
        messages = list(_passthrough_gh(["auth", "token"], None))
        assert token in messages[0].content

    @patch("gptme.tools.gh.subprocess.run")
    def test_passthrough_oversized_stdout_without_logdir(self, mock_run):
        """Without a conversation directory the notice keeps the query advice."""
        from gptme.tools.gh import DEFAULT_LOG_MAX_TOKENS

        big = "x" * (DEFAULT_LOG_MAX_TOKENS * 4 + 100)
        mock_run.return_value = MagicMock(stdout=big, stderr="", returncode=0)
        with patch("gptme.logmanager.LogManager.get_current_log", return_value=None):
            messages = list(_passthrough_gh(["api", "repos/o/r/issues"], None))
        assert len(messages) == 1
        assert "--jq/--limit" in messages[0].content
        assert "saved to" not in messages[0].content

    @patch("gptme.tools.gh.subprocess.run")
    def test_passthrough_failure_saves_truncated_streams(self, mock_run, tmp_path):
        """A failed call saves each stream whose head the inline tail dropped."""
        from gptme.tools.gh import DEFAULT_LOG_MAX_TOKENS

        pad = "x" * (DEFAULT_LOG_MAX_TOKENS * 4 + 100)
        big_err = "ERR-BEGIN\n" + pad + "\nERR-END"
        big_out = "OUT-BEGIN\n" + pad + "\nOUT-END"
        mock_run.return_value = MagicMock(stdout=big_out, stderr=big_err, returncode=1)
        manager = MagicMock(logdir=tmp_path)
        with patch("gptme.logmanager.LogManager.get_current_log", return_value=manager):
            messages = list(_passthrough_gh(["api", "repos/o/r/issues"], None))
        assert len(messages) == 1
        content = messages[0].content
        assert content.startswith("Error (exit 1)")
        # The tails, where the failure usually is, stay inline; the heads do not.
        assert "ERR-END" in content and "OUT-END" in content
        assert "ERR-BEGIN" not in content and "OUT-BEGIN" not in content
        saved = sorted((tmp_path / "tool-outputs" / "gh").glob("*.txt"))
        assert len(saved) == 2
        by_stream = {
            ("stderr" if "ERR-BEGIN" in p.read_text() else "stdout"): p for p in saved
        }
        assert big_err in by_stream["stderr"].read_text()
        assert big_out in by_stream["stdout"].read_text()
        assert f"full stderr saved to {by_stream['stderr']}" in content
        assert f"full stdout saved to {by_stream['stdout']}" in content

    @patch("gptme.tools.gh.subprocess.run")
    def test_passthrough_failure_small_stream_not_saved(self, mock_run, tmp_path):
        """Only a truncated stream is saved; a short one stays inline only."""
        from gptme.tools.gh import DEFAULT_LOG_MAX_TOKENS

        big_err = "x" * (DEFAULT_LOG_MAX_TOKENS * 4 + 100)
        mock_run.return_value = MagicMock(
            stdout="partial results", stderr=big_err, returncode=2
        )
        manager = MagicMock(logdir=tmp_path)
        with patch("gptme.logmanager.LogManager.get_current_log", return_value=manager):
            messages = list(_passthrough_gh(["issue", "list"], None))
        content = messages[0].content
        assert content.startswith("Error (exit 2)")
        assert "stdout:\npartial results" in content
        saved = list((tmp_path / "tool-outputs" / "gh").glob("*.txt"))
        assert len(saved) == 1
        assert saved[0].read_text().count("x") >= len(big_err)
        assert "full stderr saved to" in content
        assert "full stdout saved to" not in content

    @patch("gptme.tools.gh.subprocess.run")
    def test_passthrough_failure_without_logdir_keeps_tail(self, mock_run):
        """Without a conversation directory a failure keeps the plain tail marker."""
        from gptme.tools.gh import DEFAULT_LOG_MAX_TOKENS

        big_err = "x" * (DEFAULT_LOG_MAX_TOKENS * 4 + 100) + "FAILURE_AT_END"
        mock_run.return_value = MagicMock(stdout="", stderr=big_err, returncode=1)
        with patch("gptme.logmanager.LogManager.get_current_log", return_value=None):
            messages = list(_passthrough_gh(["issue", "list"], None))
        content = messages[0].content
        assert content.startswith("Error (exit 1)")
        assert "FAILURE_AT_END" in content
        assert "chars omitted]" in content
        assert "saved to" not in content

    @patch("gptme.tools.gh._handle_pr_status")
    def test_command_kwarg_dispatches_native_handler(self, mock_status):
        """A structured `command` kwarg is split and dispatched natively.

        Regression: native ("tool"-format) callers pass the command as a single
        kwarg and leave `args` empty; before the fix every such call fell
        through to the pass-through and failed with "No command provided".
        """
        mock_status.return_value = iter([])
        list(execute_gh(None, None, {"command": "pr status owner/repo#1"}))
        mock_status.assert_called_once()
        assert mock_status.call_args[0][0] == ["pr", "status", "owner/repo#1"]

    @patch("gptme.tools.gh._passthrough_gh")
    def test_command_kwarg_passes_through(self, mock_passthrough):
        """A structured `command` kwarg is split before reaching the CLI."""
        mock_passthrough.return_value = iter([])
        list(execute_gh(None, None, {"command": "issue list --repo owner/repo"}))
        mock_passthrough.assert_called_once_with(
            ["issue", "list", "--repo", "owner/repo"], None
        )

    def test_command_kwarg_unclosed_quote_reports_parse_error(self):
        """Malformed quoting is reported, not swallowed or crashed on."""
        messages = list(execute_gh(None, None, {"command": "pr view 'unclosed"}))
        assert len(messages) == 1
        assert "Error parsing command" in messages[0].content

    def test_no_args_no_command_reports_usage_error(self):
        """Empty invocations keep reporting the explicit usage error."""
        messages = list(execute_gh(None, None, None))
        assert len(messages) == 1
        assert messages[0].content == "Error: No command provided"

    def test_tool_spec_exposes_command_parameter(self):
        """The structured schema advertises `command` as required and `url` as optional."""
        from gptme.tools.gh import tool

        param_names = [p.name for p in tool.parameters]
        assert "command" in param_names
        assert "url" in param_names
        command_param = next(p for p in tool.parameters if p.name == "command")
        assert command_param.required
        url_param = next(p for p in tool.parameters if p.name == "url")
        assert not url_param.required

    def test_examples_use_command_kwarg_in_tool_format(self):
        """Tool-format examples render the `command` parameter, not `{}`."""
        from gptme.tools.gh import examples

        output = examples("tool")
        assert '"command"' in output
        assert output.count("@gh:") >= 1


# --- _resolve_ref ---


class TestResolveRef:
    def test_success_with_url(self):
        """Valid GitHub URL resolves to github_info."""
        info, err = _resolve_ref(
            ["pr", "view", "https://github.com/owner/repo/pull/42"],
            None,
            "pull",
        )
        assert err is None
        assert info is not None
        assert info["owner"] == "owner"
        assert info["repo"] == "repo"
        assert info["number"] == "42"

    def test_success_with_short_ref(self):
        """Short reference owner/repo#N resolves correctly."""
        info, err = _resolve_ref(
            ["issue", "view", "owner/repo#99"],
            None,
            "issues",
        )
        assert err is None
        assert info is not None
        assert info["owner"] == "owner"
        assert info["repo"] == "repo"

    def test_no_ref_provided(self):
        """Missing ref returns error with custom entity name."""
        info, err = _resolve_ref(["pr", "view"], None, "pull", "PR reference")
        assert info is None
        assert err is not None
        assert "No PR reference provided" in err.content

    def test_no_ref_default_entity(self):
        """Missing ref uses default entity name."""
        info, err = _resolve_ref(["pr", "view"], None, "pull")
        assert info is None
        assert err is not None
        assert "No reference provided" in err.content

    def test_invalid_ref(self):
        """Unparseable ref returns error."""
        info, err = _resolve_ref(["pr", "view", "https://invalid.com"], None, "pull")
        assert info is None
        assert err is not None
        assert "Could not parse GitHub reference" in err.content

    def test_from_kwargs(self):
        """Ref can be provided via kwargs."""
        info, err = _resolve_ref(
            None,
            {"url": "https://github.com/owner/repo/pull/1"},
            "pull",
        )
        assert err is None
        assert info is not None
        assert info["owner"] == "owner"


# --- _handle_pr_merge unit tests ---


class TestHandlePrMerge:
    @patch("gptme.tools.gh.merge_github_pr")
    def test_success_with_sha(self, mock_merge):
        """Success output includes merge SHA."""
        mock_merge.return_value = {
            "success": True,
            "message": "✓ Merged",
            "url": "https://github.com/o/r/pull/1",
            "sha": "deadbeef",
        }
        messages = list(
            _handle_pr_merge(["pr", "merge", "https://github.com/o/r/pull/1"], None)
        )
        assert len(messages) == 1
        assert "deadbeef" in messages[0].content

    @patch("gptme.tools.gh.merge_github_pr")
    def test_success_without_sha(self, mock_merge):
        """Success output works without SHA (auto-merge case)."""
        mock_merge.return_value = {
            "success": True,
            "message": "✓ Auto-merge enabled",
            "url": "https://github.com/o/r/pull/1",
        }
        messages = list(
            _handle_pr_merge(
                ["pr", "merge", "https://github.com/o/r/pull/1", "--auto"], None
            )
        )
        assert len(messages) == 1
        assert "Auto-merge" in messages[0].content
        assert "Merge commit" not in messages[0].content

    @patch("gptme.tools.gh.merge_github_pr")
    def test_failure(self, mock_merge):
        """Failure output starts with Error:."""
        mock_merge.return_value = {
            "success": False,
            "message": "Cannot merge: conflicts",
        }
        messages = list(
            _handle_pr_merge(["pr", "merge", "https://github.com/o/r/pull/1"], None)
        )
        assert len(messages) == 1
        assert messages[0].content.startswith("Error:")

    def test_no_ref(self):
        """Missing reference gives error."""
        messages = list(_handle_pr_merge(["pr", "merge"], None))
        assert len(messages) == 1
        assert "No PR reference provided" in messages[0].content

    @patch("gptme.tools.gh.merge_github_pr")
    def test_all_flags_combined(self, mock_merge):
        """All flags can be combined."""
        mock_merge.return_value = {"success": True, "message": "Merged"}
        list(
            _handle_pr_merge(
                [
                    "pr",
                    "merge",
                    "o/r#42",
                    "--rebase",
                    "--auto",
                    "--delete-branch",
                    "--match-head-commit",
                    "sha123",
                ],
                None,
            )
        )
        assert mock_merge.call_args[1]["method"] == "rebase"
        assert mock_merge.call_args[1]["auto"] is True
        assert mock_merge.call_args[1]["delete_branch"] is True
        assert mock_merge.call_args[1]["match_head_commit"] == "sha123"


# --- --repo/-R on native ref commands ---


class TestNativeRefRepoFlag:
    """``--repo``/``-R`` must pick the repo and never fill a positional slot."""

    @pytest.mark.parametrize(
        "argv",
        [
            ["pr", "checks", "4451", "--repo", "other/repo"],
            ["pr", "checks", "--repo", "other/repo", "4451"],
            ["pr", "checks", "#4451", "-R", "other/repo"],
            ["pr", "checks", "4451", "--repo=other/repo"],
            ["pr", "checks", "4451", "-Rother/repo"],
            ["pr", "checks", "4451", "--repo", "github.com/other/repo"],
            ["pr", "checks", "4451", "--repo=https://github.com/other/repo"],
            ["pr", "checks", "4451", "-R", "https://github.com/other/repo/"],
        ],
    )
    @patch("gptme.tools.gh._wait_for_checks")
    def test_pr_checks_uses_repo_flag(self, mock_wait, argv):
        mock_wait.return_value = iter([])
        list(execute_gh(None, argv, None))
        mock_wait.assert_called_once_with(
            "other",
            "repo",
            "https://github.com/other/repo/pull/4451",
            commit_sha=None,
        )

    @patch("gptme.tools.gh._wait_for_checks")
    def test_pr_checks_commit_sha_survives_repo_flag(self, mock_wait):
        mock_wait.return_value = iter([])
        argv = ["pr", "checks", "--repo", "other/repo", "42", "deadbeef"]
        list(execute_gh(None, argv, None))
        assert mock_wait.call_args.kwargs["commit_sha"] == "deadbeef"

    @patch("gptme.tools.gh._wait_for_checks")
    def test_structured_command_honors_repo_flag(self, mock_wait):
        mock_wait.return_value = iter([])
        list(execute_gh(None, None, {"command": "pr checks 7 --repo other/repo"}))
        assert mock_wait.call_args.args[:2] == ("other", "repo")

    @patch("gptme.tools.gh.get_github_issue_content")
    def test_issue_view_uses_repo_flag(self, mock_content):
        mock_content.return_value = "body"
        list(execute_gh(None, ["issue", "view", "42", "-R", "other/repo"], None))
        mock_content.assert_called_once_with("other", "repo", "42")

    @patch("gptme.tools.gh.get_github_pr_content")
    def test_pr_view_uses_repo_flag(self, mock_content):
        mock_content.return_value = "body"
        list(execute_gh(None, ["pr", "view", "42", "--repo", "other/repo"], None))
        mock_content.assert_called_once_with("https://github.com/other/repo/pull/42")

    @patch("gptme.tools.gh.merge_github_pr")
    def test_pr_merge_targets_repo_flag(self, mock_merge):
        mock_merge.return_value = {"success": True, "message": "merged"}
        argv = ["pr", "merge", "42", "--repo", "other/repo", "--rebase"]
        list(execute_gh(None, argv, None))
        assert mock_merge.call_args.args == ("other", "repo", "42")
        assert mock_merge.call_args.kwargs["method"] == "rebase"

    @patch("gptme.tools.gh._wait_for_checks")
    def test_explicit_ref_wins_over_repo_flag(self, mock_wait):
        mock_wait.return_value = iter([])
        argv = ["pr", "checks", "owner/repo#5", "--repo", "other/repo"]
        list(execute_gh(None, argv, None))
        assert mock_wait.call_args.args[:2] == ("owner", "repo")

    @pytest.mark.parametrize(
        "argv",
        [
            ["pr", "checks", "42", "--repo"],
            ["pr", "view", "42", "--repo", "noslash"],
            # Native handlers only reach github.com; another host must not
            # silently resolve against it.
            ["pr", "view", "42", "--repo", "ghe.example.com/other/repo"],
            ["pr", "view", "42", "--repo", "github.com/a/b/c"],
        ],
    )
    def test_invalid_repo_flag_errors(self, argv):
        messages = list(execute_gh(None, argv, None))
        assert len(messages) == 1
        assert "Invalid or missing repository" in messages[0].content


class TestUnsupportedFlagsPassThrough:
    """Native reads implement --repo/-R; run view also keeps --log/--log-failed."""

    @pytest.mark.parametrize(
        "args",
        [
            ["run", "view", "123", "--repo", "o/r", "--job", "9", "--json", "jobs"],
            ["pr", "view", "5", "--json", "title", "--jq", ".title"],
            ["pr", "checks", "5", "--json", "name,state"],
            ["pr", "status", "--json", "currentBranch"],
            ["issue", "view", "7", "--comments"],
        ],
    )
    def test_unsupported_flag_reaches_gh_cli(self, args):
        with (
            patch("gptme.tools.gh._passthrough_gh") as passthrough,
            patch("gptme.tools.gh.get_github_run_logs") as native_run,
            patch("gptme.tools.gh._resolve_ref") as resolve,
        ):
            passthrough.return_value = iter([])
            list(execute_gh(None, args, None))
        passthrough.assert_called_once_with(args, None)
        native_run.assert_not_called()
        resolve.assert_not_called()

    @pytest.mark.parametrize(
        ("command", "url", "expected"),
        [
            (
                "pr view --json title",
                "https://github.com/other/repo/pull/42",
                [
                    "pr",
                    "view",
                    "https://github.com/other/repo/pull/42",
                    "--json",
                    "title",
                ],
            ),
            (
                "pr checks --json name,state",
                "https://github.com/other/repo/pull/42",
                [
                    "pr",
                    "checks",
                    "https://github.com/other/repo/pull/42",
                    "--json",
                    "name,state",
                ],
            ),
            (
                "issue view --comments -R other/repo",
                "https://github.com/other/repo/issues/7",
                [
                    "issue",
                    "view",
                    "https://github.com/other/repo/issues/7",
                    "--comments",
                    "-R",
                    "other/repo",
                ],
            ),
        ],
    )
    @patch("gptme.tools.gh.subprocess.run")
    def test_structured_url_survives_passthrough(self, run, command, url, expected):
        run.return_value = _mock_subprocess_run("requested target")
        messages = list(execute_gh(None, None, {"command": command, "url": url}))
        run.assert_called_once_with(
            ["gh", *expected],
            cwd=None,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            check=False,
        )
        assert messages[0].content == "requested target"

    @pytest.mark.parametrize(
        ("command", "expected"),
        [
            (
                "pr view https://github.com/explicit/repo/pull/5 --json title",
                [
                    "pr",
                    "view",
                    "https://github.com/explicit/repo/pull/5",
                    "--json",
                    "title",
                ],
            ),
            (
                "pr view -R explicit/repo 5 --json title",
                ["pr", "view", "-R", "explicit/repo", "5", "--json", "title"],
            ),
            (
                "pr view --json title feature/branch",
                ["pr", "view", "--json", "title", "feature/branch"],
            ),
            (
                "run view 123 --job 9",
                ["run", "view", "123", "--job", "9"],
            ),
        ],
    )
    @patch("gptme.tools.gh.subprocess.run")
    def test_passthrough_keeps_explicit_target_or_ignores_unrelated_url(
        self, run, command, expected
    ):
        run.return_value = _mock_subprocess_run("explicit target")
        list(
            execute_gh(
                None,
                None,
                {"command": command, "url": "https://github.com/other/repo/pull/42"},
            )
        )
        run.assert_called_once_with(
            ["gh", *expected],
            cwd=None,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            check=False,
        )

    @pytest.mark.parametrize(
        ("command", "url", "expected"),
        [
            (
                "pr status --json title,statusCheckRollup",
                "https://github.com/other/repo/pull/42",
                [
                    "pr",
                    "view",
                    "https://github.com/other/repo/pull/42",
                    "--json",
                    "title,statusCheckRollup",
                ],
            ),
            (
                "pr status -R explicit/repo 5 --json statusCheckRollup",
                "https://github.com/other/repo/pull/42",
                [
                    "pr",
                    "view",
                    "-R",
                    "explicit/repo",
                    "5",
                    "--json",
                    "statusCheckRollup",
                ],
            ),
            (
                "pr status owner/repo#42 --json=statusCheckRollup",
                None,
                [
                    "pr",
                    "view",
                    "https://github.com/owner/repo/pull/42",
                    "--json=statusCheckRollup",
                ],
            ),
            (
                "pr status --json title -R explicit/repo",
                None,
                ["pr", "status", "--json", "title", "-R", "explicit/repo"],
            ),
        ],
    )
    @patch("gptme.tools.gh.subprocess.run")
    def test_flagged_status_uses_view_only_with_a_pr_target(
        self, run, command, url, expected
    ):
        run.return_value = _mock_subprocess_run("requested status")
        kwargs = {"command": command}
        if url:
            kwargs["url"] = url
        messages = list(execute_gh(None, None, kwargs))
        run.assert_called_once_with(
            ["gh", *expected],
            cwd=None,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            check=False,
        )
        assert messages[0].content == "requested status"

    @pytest.mark.parametrize("command", ["status", "checks"])
    @pytest.mark.parametrize("suffix", ["deadbeef --json name", "--json name deadbeef"])
    @patch("gptme.tools.gh.subprocess.run")
    def test_flagged_commit_specific_read_fails_explicitly(self, run, command, suffix):
        messages = list(
            execute_gh(None, ["pr", command, "o/r#42", *suffix.split()], None)
        )
        run.assert_not_called()
        assert "commit SHA" in messages[0].content
        assert "Remove the extra flags" in messages[0].content

    @pytest.mark.parametrize("flag", ["--author", "--assignee"])
    @patch("gptme.tools.gh.subprocess.run")
    def test_status_filter_values_are_not_pr_targets(self, run, flag):
        run.return_value = _mock_subprocess_run("CLI response")
        args = ["pr", "status", flag, "octocat", "--json", "title"]
        list(execute_gh(None, args, None))
        run.assert_called_once_with(
            ["gh", *args],
            cwd=None,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            check=False,
        )

    @pytest.mark.parametrize("kind", ["issue", "pr"])
    @pytest.mark.parametrize("ref", ["owner/repo#42", "#42"])
    @patch("gptme.tools.gh.subprocess.run")
    def test_flagged_read_translates_native_shorthand(self, run, kind, ref):
        run.return_value = _mock_subprocess_run("requested target")
        flag = "--comments" if kind == "issue" else "--json=title"
        list(execute_gh(None, [kind, "view", flag, ref], None))
        target = (
            f"https://github.com/owner/repo/{'issues' if kind == 'issue' else 'pull'}/42"
            if ref.startswith("owner/")
            else "42"
        )
        run.assert_called_once_with(
            ["gh", kind, "view", flag, target],
            cwd=None,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            check=False,
        )

    def test_run_view_with_only_repo_flag_stays_native(self):
        with (
            patch("gptme.tools.gh._passthrough_gh") as passthrough,
            patch("gptme.tools.gh.get_github_run_logs", return_value="logs") as native,
        ):
            messages = list(execute_gh(None, ["run", "view", "123", "-R", "o/r"], None))
        passthrough.assert_not_called()
        native.assert_called_once_with("123", repo="o/r")
        assert messages[0].content == "logs"

    @pytest.mark.parametrize(
        "args",
        [
            ["run", "view", "123", "--log-failed"],
            ["run", "view", "--log-failed", "123", "-R", "o/r"],
        ],
    )
    def test_run_view_log_flags_stay_native(self, args):
        with (
            patch("gptme.tools.gh._passthrough_gh") as passthrough,
            patch("gptme.tools.gh.get_github_run_logs", return_value="logs") as native,
        ):
            messages = list(execute_gh(None, args, None))
        passthrough.assert_not_called()
        if "-R" in args:
            native.assert_called_once_with("123", repo="o/r")
        else:
            native.assert_called_once_with("123")
        assert messages[0].content == "logs"

    @patch("gptme.tools.gh.subprocess.run")
    def test_run_view_full_logs_use_cli(self, mock_run):
        mock_run.return_value = _mock_subprocess_run("successful job logs")
        messages = list(execute_gh(None, ["run", "view", "123", "--log"], None))
        mock_run.assert_called_once_with(
            ["gh", "run", "view", "123", "--log"],
            cwd=None,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            check=False,
        )
        assert messages[0].content == "successful job logs"

    @patch("gptme.tools.gh.subprocess.run")
    def test_passthrough_oversized_json_is_not_returned_as_partial_json(self, mock_run):
        mock_run.return_value = _mock_subprocess_run('{"body":"' + "x" * 100_000 + '"}')
        with patch("gptme.logmanager.LogManager.get_current_log", return_value=None):
            messages = list(
                _passthrough_gh(["pr", "view", "5", "--json", "body"], None)
            )
        assert messages[0].content.startswith("Command succeeded (exit 0)")
        assert "shell" in messages[0].content
        assert '"body"' not in messages[0].content

    @patch("gptme.tools.gh.subprocess.run")
    def test_passthrough_tail_caps_large_cli_output(self, mock_run):
        from gptme.util.gh import DEFAULT_LOG_MAX_TOKENS

        tail = "TRACEBACK_AT_END"
        mock_run.return_value = MagicMock(
            stdout="x" * 100_000 + tail, stderr="", returncode=0
        )
        with patch("gptme.logmanager.LogManager.get_current_log", return_value=None):
            messages = list(_passthrough_gh(["issue", "list"], None))
        content = messages[0].content
        assert content.startswith("Command succeeded (exit 0)")
        assert "shell" in content
        assert len(content) < DEFAULT_LOG_MAX_TOKENS * 4 + 80

    @patch("gptme.tools.gh.subprocess.run")
    def test_oversized_mutation_response_does_not_recommend_retry(self, mock_run):
        mock_run.return_value = _mock_subprocess_run('{"body":"' + "x" * 100_000 + '"}')
        with patch("gptme.logmanager.LogManager.get_current_log", return_value=None):
            messages = list(
                _passthrough_gh(["api", "repos/o/r/issues", "-f", "title=test"], None)
            )
        mock_run.assert_called_once()
        content = messages[0].content
        assert content.startswith("Command succeeded (exit 0)")
        assert "Do not repeat" in content
        assert "read-only" in content
        assert not content.startswith("Error")

    @pytest.mark.parametrize(
        "repo_flag", [["--repo=o/r"], ["-Ro/r"], ["--repo", "o/r"]]
    )
    def test_repo_flag_forms_are_not_unsupported(self, repo_flag):
        from gptme.tools.gh import _has_unsupported_flags

        assert not _has_unsupported_flags(["pr", "view", "5", *repo_flag])

    def test_pr_merge_keeps_its_own_flag_handling(self):
        from gptme.tools.gh import _NATIVE_REPO_FLAG_ONLY

        assert ("pr", "merge") not in _NATIVE_REPO_FLAG_ONLY


def test_gh_tool_has_available_hint():
    from gptme.tools.gh import tool

    assert tool.available_hint
    assert "gh" in tool.available_hint.lower()


@pytest.mark.parametrize(
    ("text", "tool_format", "expected"),
    [
        (
            '```gh issue comment 5 --repo o/r --body "Fixed it"\n```',
            "markdown",
            ["issue", "comment", "5", "--repo", "o/r", "--body", "Fixed it"],
        ),
        (
            "```gh api repos/o/r/pulls --jq '.[].title'\n```",
            "markdown",
            ["api", "repos/o/r/pulls", "--jq", ".[].title"],
        ),
        (
            '<tool-use>\n<gh args="api repos/o/r/pulls">\n</gh>\n</tool-use>',
            "xml",
            ["api", "repos/o/r/pulls"],
        ),
    ],
)
def test_arguments_are_read_like_a_shell_command(text, tool_format, expected):
    from gptme.tools import ToolUse, init_tools

    init_tools(["gh"])
    [use] = ToolUse.iter_from_content(text, tool_format)
    with patch("gptme.tools.gh._passthrough_gh", return_value=iter(())) as run:
        list(use.execute())
    assert run.call_args.args[0] == expected


@pytest.mark.parametrize(
    "args",
    [
        ["issue", "comment", "5", "--body", 'say "hi" twice'],
        ["issue", "comment", "5", "--body", "don't"],
        ["api", "repos/o/r/pulls", "--jq", '.[]."foo-bar"'],
    ],
)
@pytest.mark.parametrize("as_tool_use", [False, True])
def test_arguments_that_are_already_split_stay_as_they_are(args, as_tool_use):
    from gptme.tools import ToolUse, init_tools

    init_tools(["gh"])
    with patch("gptme.tools.gh._passthrough_gh", return_value=iter(())) as run:
        if as_tool_use:
            list(ToolUse("gh", args, None).execute())
        else:
            list(execute_gh(None, args, None))
    assert run.call_args.args[0] == args


@pytest.mark.parametrize(
    ("text", "tool_format"),
    [
        ('```gh issue close 5 --comment "Fixed\n```', "markdown"),
        (
            '<tool-use>\n<gh args="issue close 5 --comment \'Fixed">\n</gh>\n</tool-use>',
            "xml",
        ),
    ],
)
def test_an_unclosed_quote_in_the_arguments_is_reported(text, tool_format):
    from gptme.tools import ToolUse, init_tools

    init_tools(["gh"])
    [use] = ToolUse.iter_from_content(text, tool_format)
    with patch("gptme.tools.gh._passthrough_gh") as run:
        msgs = list(use.execute())
    assert any("Error parsing command" in msg.content for msg in msgs)
    run.assert_not_called()
