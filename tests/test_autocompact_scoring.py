"""Tests for autocompact scoring functions.

Tests the semantic importance and reference potential scoring used in
extractive compression to determine which sentences to preserve.
"""

from typing import Literal

from gptme.tools.autocompact import (
    _score_reference_potential,
    _score_semantic_importance,
    score_sentence,
)

# --- _score_semantic_importance tests ---


class TestScoreSemanticImportance:
    """Tests for _score_semantic_importance scoring patterns."""

    # Decision patterns (+2.0)

    def test_decision_well_use(self):
        assert (
            _score_semantic_importance("We'll use PostgreSQL for the database") >= 2.0
        )

    def test_decision_we_will_use(self):
        assert _score_semantic_importance("We will use Redis for caching") >= 2.0

    def test_decision_decided_to(self):
        assert _score_semantic_importance("We decided to go with FastAPI") >= 2.0

    def test_decision_going_with(self):
        assert _score_semantic_importance("Going with the simpler approach") >= 2.0

    def test_decision_choosing(self):
        assert _score_semantic_importance("Choosing SQLAlchemy as the ORM") >= 2.0

    def test_decision_solution_is(self):
        assert (
            _score_semantic_importance("The solution is to use connection pooling")
            >= 2.0
        )

    def test_decision_approach_is(self):
        assert _score_semantic_importance("The approach is to batch requests") >= 2.0

    def test_decision_we_chose(self):
        assert _score_semantic_importance("We chose this because of performance") >= 2.0

    def test_decision_case_insensitive(self):
        assert _score_semantic_importance("DECIDED TO use a queue") >= 2.0
        assert _score_semantic_importance("The SOLUTION IS clear") >= 2.0

    # Conclusion patterns (+1.5)

    def test_conclusion_therefore(self):
        score = _score_semantic_importance("Therefore, we should refactor the module")
        assert score >= 1.5

    def test_conclusion_in_summary(self):
        score = _score_semantic_importance("In summary, the migration was successful")
        assert score >= 1.5

    def test_conclusion_the_result_is(self):
        score = _score_semantic_importance("The result is a 3x speedup")
        assert score >= 1.5

    def test_conclusion_this_means(self):
        score = _score_semantic_importance("This means we can scale horizontally")
        assert score >= 1.5

    def test_conclusion_confirmed_that(self):
        score = _score_semantic_importance("Tests confirmed that the fix works")
        assert score >= 1.5

    def test_conclusion_in_conclusion(self):
        score = _score_semantic_importance("In conclusion, the approach is viable")
        assert score >= 1.5

    def test_conclusion_key_finding(self):
        score = _score_semantic_importance("The key finding was the memory leak")
        assert score >= 1.5

    # Commitment patterns (+1.5)

    def test_commitment_ill(self):
        score = _score_semantic_importance("I'll implement the caching layer next")
        assert score >= 1.5

    def test_commitment_i_will_implement(self):
        score = _score_semantic_importance("I will implement the retry logic")
        assert score >= 1.5

    def test_commitment_i_will_fix(self):
        score = _score_semantic_importance("I will fix the race condition")
        assert score >= 1.5

    def test_commitment_next_steps(self):
        score = _score_semantic_importance("Next steps: deploy to staging")
        assert score >= 1.5

    def test_commitment_action_items(self):
        score = _score_semantic_importance("Action items: review the PR")
        assert score >= 1.5

    def test_commitment_todo(self):
        score = _score_semantic_importance("TODO: add error handling")
        assert score >= 1.5

    def test_commitment_will_implement(self):
        score = _score_semantic_importance("We will implement this in phase 2")
        assert score >= 1.5

    def test_commitment_plan_to(self):
        score = _score_semantic_importance("We plan to release next week")
        assert score >= 1.5

    def test_commitment_going_to_create(self):
        score = _score_semantic_importance("Going to create a new module for this")
        assert score >= 1.5

    # Action result patterns (+1.0)

    def test_action_created_file(self):
        score = _score_semantic_importance("Created file src/utils.py")
        assert score >= 1.0

    def test_action_fixed(self):
        score = _score_semantic_importance("Fixed the null pointer issue")
        assert score >= 1.0

    def test_action_updated(self):
        score = _score_semantic_importance("Updated the configuration file")
        assert score >= 1.0

    def test_action_implemented(self):
        score = _score_semantic_importance("Implemented the new caching strategy")
        assert score >= 1.0

    def test_action_completed(self):
        score = _score_semantic_importance("Completed the migration to v2")
        assert score >= 1.0

    def test_action_merged(self):
        score = _score_semantic_importance("Merged the feature branch")
        assert score >= 1.0

    # No pattern matches (should return 0.0)

    def test_no_match_generic(self):
        assert _score_semantic_importance("This is a generic sentence") == 0.0

    def test_no_match_filler(self):
        assert _score_semantic_importance("Let me look at that") == 0.0

    def test_no_match_empty(self):
        assert _score_semantic_importance("") == 0.0

    # Multiple category matches (should accumulate)

    def test_multiple_categories_decision_and_conclusion(self):
        # "decided to" (+2.0 decision) + "therefore" (+1.5 conclusion)
        score = _score_semantic_importance(
            "Therefore, we decided to use the new approach"
        )
        assert score >= 3.5

    def test_multiple_categories_commitment_and_action(self):
        # "I'll" (+1.5 commitment) + "fixed" (+1.0 action)
        score = _score_semantic_importance("I'll verify that I fixed the issue")
        assert score >= 2.5

    def test_no_double_counting_within_category(self):
        # Multiple decision patterns should only count once (+2.0, not +4.0)
        score = _score_semantic_importance(
            "We decided to go with choosing the solution is clear"
        )
        # Should have decision (+2.0) but NOT 2x decision
        assert score < 6.0  # Max possible is 2.0+1.5+1.5+1.0 = 6.0


# --- _score_reference_potential tests ---


class TestScoreReferencePotential:
    """Tests for _score_reference_potential scoring patterns."""

    # File path patterns (+1.0)

    def test_unix_path(self):
        score = _score_reference_potential("Check the file at /home/user/config.yaml")
        assert score >= 1.0

    def test_unix_path_tilde(self):
        score = _score_reference_potential("Located at ~/projects/myapp/main.py")
        assert score >= 1.0

    def test_unix_path_no_extension(self):
        score = _score_reference_potential("Run /usr/bin/python3")
        assert score >= 1.0

    def test_windows_path_backslash(self):
        score = _score_reference_potential(r"Open C:\Users\dev\project\main.py")
        assert score >= 1.0

    def test_windows_path_forward_slash(self):
        score = _score_reference_potential("Open C:/Users/dev/project/main.py")
        assert score >= 1.0

    # URL patterns (+0.5)

    def test_https_url(self):
        score = _score_reference_potential(
            "See https://docs.python.org/3/library/re.html"
        )
        assert score >= 0.5

    def test_http_url(self):
        score = _score_reference_potential("Visit http://localhost:8080/api/v1")
        assert score >= 0.5

    # Error indicator patterns (+1.5)

    def test_error_keyword(self):
        score = _score_reference_potential("Got an error when connecting to the DB")
        assert score >= 1.5

    def test_exception_keyword(self):
        score = _score_reference_potential("Got an exception in module handler")
        assert score >= 1.5

    def test_traceback_keyword(self):
        score = _score_reference_potential("Traceback (most recent call last):")
        assert score >= 1.5

    def test_failed_keyword(self):
        score = _score_reference_potential("Test suite failed with 3 failures")
        assert score >= 1.5

    def test_failure_keyword(self):
        score = _score_reference_potential("Build failure on CI pipeline")
        assert score >= 1.5

    def test_error_case_insensitive(self):
        score = _score_reference_potential("ERROR: connection refused")
        assert score >= 1.5
        score2 = _score_reference_potential("TRACEBACK in module")
        assert score2 >= 1.5

    # No match (should return 0.0)

    def test_no_match_generic(self):
        assert _score_reference_potential("This is a plain sentence") == 0.0

    def test_no_match_empty(self):
        assert _score_reference_potential("") == 0.0

    # Combined patterns

    def test_file_path_and_error(self):
        # File path (+1.0) + error (+1.5) = 2.5
        score = _score_reference_potential(
            "Error reading /etc/config.yml: permission denied"
        )
        assert score >= 2.5

    def test_url_and_error(self):
        # URL (+0.5) + error (+1.5) = 2.0
        score = _score_reference_potential(
            "Failed to fetch https://api.example.com/data"
        )
        assert score >= 2.0

    def test_file_path_and_url(self):
        # File path (+1.0) + URL (+0.5) = 1.5
        score = _score_reference_potential(
            "Saved from https://example.com to /tmp/output.json"
        )
        assert score >= 1.5

    def test_all_three_combined(self):
        # File path (+1.0) + URL (+0.5) + error (+1.5) = 3.0
        score = _score_reference_potential(
            "Error downloading https://api.example.com to /tmp/data.json"
        )
        assert score >= 3.0

    def test_no_double_counting_error(self):
        # Multiple error keywords should only match once (+1.5 not +3.0)
        score = _score_reference_potential(
            "Error: exception caused failure in the module"
        )
        # error + exception + failure are all error indicators, but break after first
        # Plus no file path or URL, so max from errors is 1.5
        assert score == 1.5


# --- Integration: score_sentence with semantic/reference scoring ---


class TestScoreSentenceIntegration:
    """Test how semantic and reference scoring integrates with score_sentence."""

    def test_decision_boosts_middle_sentence(self):
        """A decision in middle position should score higher than generic middle."""
        decision = score_sentence("We decided to use PostgreSQL", 3, 7)
        generic = score_sentence("The database is running fine", 3, 7)
        assert decision > generic

    def test_error_with_path_high_score(self):
        """Error + file path should produce high score even in middle position."""
        score = score_sentence(
            "Error in /home/user/app/server.py: connection timeout", 5, 10
        )
        generic = score_sentence("Things are going well today", 5, 10)
        assert score > generic + 2.0  # Should be significantly higher

    def test_conclusion_at_end_very_high(self):
        """Conclusion at end position should combine positional and semantic bonuses."""
        score = score_sentence("In conclusion, the refactor was successful", 9, 10)
        # Should get: last position (+1.5) + conclusion (+1.5) + action "successful" doesn't match
        assert score >= 3.0

    def test_commitment_with_todo(self):
        """Commitment with TODO keyword should score well."""
        score = score_sentence("TODO: implement the retry logic", 4, 10)
        # commitment (+1.5) + key term "TODO" (+0.5)
        assert score >= 2.0

    def test_generic_filler_low_score(self):
        """Generic filler in middle should score low."""
        score = score_sentence("Let me take a look at that for you", 5, 10)
        assert score < 1.0


# ---------------------------------------------------------------------------
# Phase-0 tool-output relevance scoring tests
# ---------------------------------------------------------------------------


def _msg(role: Literal["system", "user", "assistant"], content: str, **kw):
    from datetime import datetime, timezone

    from gptme.message import Message

    return Message(role, content, datetime.now(tz=timezone.utc), **kw)


def _tool(content: str, call_id: str = "call-1", **kw):
    return _msg("system", content, call_id=call_id, **kw)


class TestExtractFilePathsFiltering:
    """Regression guards for clean file-path extraction in Phase-0 scoring."""

    def test_rejects_html_tags_urls_ratios_and_attributes(self):
        from gptme.tools.autocompact.scoring import _extract_file_paths

        noisy = (
            "</div> </think> </h2> </th> </b> "
            "https://news.ycombinator.com/item?id=123 // comment "
            "score 5/10 /dev/null /api /sources "
            "files.........................................................Passed "
            "collections.abc msg.role msg.content self.n textareaRef.current github.com"
        )
        assert _extract_file_paths(noisy) == set()

    def test_preserves_real_paths_and_known_extensions(self):
        from gptme.tools.autocompact.scoring import _extract_file_paths

        text = (
            "Edited /home/user/project/config.py, ~/proj/main.ts, "
            r"C:\dev\app\handler.go, src/utils/parser.tsx, README.md., "
            "pyproject.toml and data1.csv."
        )
        found = _extract_file_paths(text)
        assert "/home/user/project/config.py" in found
        assert "~/proj/main.ts" in found
        assert r"C:\dev\app\handler.go" in found
        assert "src/utils/parser.tsx" in found
        assert "README.md" in found
        assert "pyproject.toml" in found
        assert "data1.csv" in found

    def test_redos_linear_time_on_pathological_inputs(self):
        import time

        from gptme.tools.autocompact.scoring import _extract_file_paths

        t0 = time.perf_counter()
        assert _extract_file_paths("a" * 100_000) == set()
        assert _extract_file_paths("aa." * 20_000) == set()
        assert _extract_file_paths("a/" * 20_000) == set()
        assert time.perf_counter() - t0 < 2.0


class TestToolErrorDetection:
    """Distinguish actual tool execution errors from source code & benign stderr."""

    def test_file_read_containing_error_identifiers_is_not_error(self):
        from gptme.tools.autocompact.scoring import _is_tool_error

        cat_py = (
            "Ran allowlisted command: `cat gptme/eval/run.py`\n\n"
            "```stdout\n"
            "try:\n"
            "    run()\n"
            "except Exception as err:\n"
            "    logger.error('failed: %s', err)\n"
            "```\n"
        )
        assert not _is_tool_error(cat_py)

        fenced_py = (
            "````src/handler.py\n1\tclass CustomError(Exception):\n2\t    pass\n````"
        )
        assert not _is_tool_error(fenced_py)

    def test_benign_stderr_progress_and_info_logs_not_errors(self):
        from gptme.tools.autocompact.scoring import _is_tool_error

        curl_out = (
            "Ran command: `curl https://example.com/api | jq`\n\n"
            '```stdout\n{"ok": true}\n```\n'
            "```stderr\n"
            "  % Total    % Received % Xferd  Average Speed\n"
            "100  1234  100  1234    0     0   9000      0 --:--:--\n"
            "```\n"
        )
        assert not _is_tool_error(curl_out)

        info_log = (
            "Ran command: `python train.py`\n\n"
            "```stdout\nDone.\n```\n"
            "```stderr\n"
            "2026-01-01 10:00:00 - INFO - optimizer - Starting optimization...\n"
            "From github.com:org/repo\n"
            "   abc1234..def5678  master -> origin/master\n"
            "```\n"
        )
        assert not _is_tool_error(info_log)

        zero_exit = (
            "**Job #1** - Finished (exit code: 0) (2.1s)\n"
            "Command: `pytest tests/test_ok.py`\n"
            "```stdout\n10 passed in 2.1s\n```\n"
            "```stderr\nDeprecationWarning: old API\n```\n"
        )
        assert not _is_tool_error(zero_exit)

    def test_real_errors_detected(self):
        from gptme.tools.autocompact.scoring import _is_tool_error

        assert _is_tool_error("Error: command not found")
        assert _is_tool_error(
            "Ran command: `pytest`\n\n```stdout\nFAILED tests/test_a.py::test_x\n```"
        )
        assert _is_tool_error("Ran command: `false`\nReturn code: 1\n```stdout\n```")
        assert _is_tool_error(
            "Ran command: `python app.py`\n\n```stderr\n"
            "Traceback (most recent call last):\n"
            "  File 'app.py', line 1\n"
            "ValueError: bad input\n```"
        )
        assert _is_tool_error(
            "Error during execution: Patch failed: original chunk not found in file"
        )


class TestPhase0SupersessionAndRecency:
    """Tests for Phase-0 supersession, recency window, snapshot & error expiry."""

    def test_superseded_full_file_read_drops_while_latest_stays(self):
        from gptme.tools.autocompact.scoring import score_tool_output_relevance

        read1 = _tool(
            "Ran allowlisted command: `cat src/worker.py`\n\n```stdout\nv1\n```"
        )
        read2 = _tool(
            "Ran allowlisted command: `cat src/worker.py`\n\n```stdout\nv2\n```"
        )
        padding = [_msg("user", f"step {i}") for i in range(4)]
        latest = _msg("user", "Now check src/worker.py")
        log = [read1, _msg("assistant", "ok"), read2, *padding, latest]

        assert score_tool_output_relevance(read1, 0, log) < 1.0
        assert score_tool_output_relevance(read2, 2, log) == 5.0

    def test_file_read_superseded_by_later_write(self):
        from gptme.tools.autocompact.scoring import score_tool_output_relevance

        read1 = _tool(
            "Ran allowlisted command: `cat src/worker.py`\n\n```stdout\nold\n```"
        )
        patch_call = _msg(
            "assistant",
            "```patch src/worker.py\n<<<<<<< ORIGINAL\nold\n=======\nnew\n>>>>>>> UPDATED\n```",
        )
        patch_ok = _tool("Patch successfully applied to src/worker.py")
        padding = [_msg("user", f"step {i}") for i in range(4)]
        latest = _msg("user", "Inspect src/worker.py")
        log = [read1, patch_call, patch_ok, *padding, latest]

        assert score_tool_output_relevance(read1, 0, log) < 1.0

    def test_partial_slice_read_does_not_supersede_full_or_disjoint_slice(self):
        from gptme.tools.autocompact.scoring import score_tool_output_relevance

        full_read = _tool(
            "Ran command: `cat src/worker.py`\n\n```stdout\nall lines\n```"
        )
        slice_a = _tool(
            "Ran command: `sed -n '1,50p' src/worker.py`\n\n```stdout\nlines 1-50\n```"
        )
        slice_b = _tool(
            "Ran command: `sed -n '200,250p' src/worker.py`\n\n```stdout\nlines 200-250\n```"
        )
        fenced_partial = _tool(
            "````src/worker.py\n100\tdef later():\n101\t    pass\n````"
        )
        padding = [_msg("user", f"step {i}") for i in range(4)]
        latest = _msg("user", "Review src/worker.py")
        log = [full_read, slice_a, slice_b, fenced_partial, *padding, latest]

        # None of the partial reads should supersede the full read or disjoint slice_a
        assert score_tool_output_relevance(full_read, 0, log) == 5.0
        assert score_tool_output_relevance(slice_a, 1, log) == 5.0

    def test_identical_slice_read_supersedes_earlier_same_slice(self):
        from gptme.tools.autocompact.scoring import score_tool_output_relevance

        slice1 = _tool(
            "Ran command: `sed -n '1,50p' src/worker.py`\n\n```stdout\nv1\n```"
        )
        slice2 = _tool(
            "Ran command: `sed -n '1,50p' src/worker.py`\n\n```stdout\nv2\n```"
        )
        padding = [_msg("user", f"step {i}") for i in range(4)]
        latest = _msg("user", "Review src/worker.py")
        log = [slice1, slice2, *padding, latest]

        assert score_tool_output_relevance(slice1, 0, log) < 1.0
        assert score_tool_output_relevance(slice2, 1, log) == 5.0

    def test_ambiguous_basename_does_not_cross_supersede(self):
        from gptme.tools.autocompact.scoring import score_tool_output_relevance

        read_a = _tool("Ran command: `cat pkg_a/__init__.py`\n\n```stdout\na = 1\n```")
        read_b = _tool("Ran command: `cat pkg_b/__init__.py`\n\n```stdout\nb = 2\n```")
        padding = [_msg("user", f"step {i}") for i in range(4)]
        latest = _msg("user", "Check pkg_a/__init__.py")
        log = [read_a, read_b, *padding, latest]

        assert score_tool_output_relevance(read_a, 0, log) == 5.0

    def test_superseded_repeatable_shell_command_drops(self):
        from gptme.tools.autocompact.scoring import score_tool_output_relevance

        fail_test = _tool(
            "Ran command: `uv run pytest tests/test_a.py`\nReturn code: 1\n"
            "```stdout\nFAILED tests/test_a.py::test_1\n```"
        )
        other_test = _tool(
            "Ran command: `uv run pytest tests/test_b.py`\n```stdout\n1 passed\n```"
        )
        pass_test = _tool(
            "Ran command: `uv run pytest tests/test_a.py`\n```stdout\n1 passed\n```"
        )
        padding = [_msg("user", f"step {i}") for i in range(4)]

        # Different target test_b does NOT supersede failing test_a
        log_unresolved = [fail_test, other_test, *padding]
        assert score_tool_output_relevance(fail_test, 0, log_unresolved) == 5.0

        # Later run of same target test_a DOES supersede earlier failing run
        log_resolved = [fail_test, pass_test, *padding]
        assert score_tool_output_relevance(fail_test, 0, log_resolved) < 1.0

    def test_resolved_patch_failed_drops_even_with_long_patch_call(self):
        from gptme.tools.autocompact.scoring import score_tool_output_relevance

        long_patch_call = _msg(
            "assistant",
            "```patch src/large_mod.py\n<<<<<<< ORIGINAL\n"
            + ("x = 1\n" * 600)
            + "=======\nx = 2\n>>>>>>> UPDATED\n```",
        )
        patch_fail = _tool(
            "Error during execution: Patch failed: original chunk not found in file\n"
            "Here are the actual file contents:\n```original\n...\n```"
        )
        patch_ok = _tool("Patch successfully applied to src/large_mod.py")
        padding = [_msg("user", f"step {i}") for i in range(4)]

        log_unresolved = [long_patch_call, patch_fail, *padding]
        assert score_tool_output_relevance(patch_fail, 1, log_unresolved) == 5.0

        log_resolved = [long_patch_call, patch_fail, patch_ok, *padding]
        assert score_tool_output_relevance(patch_fail, 1, log_resolved) < 1.0

    def test_stale_reference_outside_recency_window_does_not_keep(self):
        from gptme.tools.autocompact.scoring import (
            _REF_RECENCY_WINDOW,
            score_tool_output_relevance,
        )

        read_old = _tool("Ran command: `cat src/old_module.py`\n\n```stdout\ncode\n```")
        early_ref = _msg("assistant", "Looked at src/old_module.py")
        unrelated = [
            _msg("user", f"unrelated turn {i}") for i in range(_REF_RECENCY_WINDOW + 2)
        ]
        log = [read_old, early_ref, *unrelated]

        assert score_tool_output_relevance(read_old, 0, log) < 1.0

    def test_snapshot_expires_after_max_age_and_bare_dir_ignored(self):
        from gptme.tools.autocompact.scoring import (
            _SNAPSHOT_MAX_AGE,
            score_tool_output_relevance,
        )

        # Bare repo directory mention must not keep an unrelated command alive
        dir_cmd = _tool(
            "Ran command: `cd ~/Programming/myrepo && ls -la`\n```stdout\nfoo\n```"
        )
        padding = [_msg("user", f"msg {i}") for i in range(4)]
        dir_ref = _msg("user", "Check ~/Programming/myrepo again")
        log_dir = [dir_cmd, *padding, dir_ref]
        assert score_tool_output_relevance(dir_cmd, 0, log_dir) < 1.0

        # Non-file-read snapshot older than _SNAPSHOT_MAX_AGE expires even if file is active
        old_grep = _tool("Ran command: `rg foo src/active.py`\n```stdout\n1:foo\n```")
        gap = [_msg("user", f"msg {i}") for i in range(_SNAPSHOT_MAX_AGE)]
        active_ref = _msg("user", "Still editing src/active.py")
        log_snap = [old_grep, *gap, active_ref]
        assert score_tool_output_relevance(old_grep, 0, log_snap) < 1.0

    def test_ancient_error_expires_when_unreferenced_or_file_modified(self):
        from gptme.tools.autocompact.scoring import (
            _ERROR_MAX_AGE,
            score_tool_output_relevance,
        )

        err = _tool("Error: failed compiling src/broken.py")
        gap = [_msg("user", f"msg {i}") for i in range(_ERROR_MAX_AGE + 2)]

        # Ancient + unreferenced -> drops
        assert score_tool_output_relevance(err, 0, [err, *gap]) < 1.0

        # Ancient + active unmodified file ref -> kept
        active_ref = _msg("user", "Still debugging src/broken.py")
        assert score_tool_output_relevance(err, 0, [err, *gap, active_ref]) == 5.0

        # Ancient + file modified since the error -> drops
        fix = _tool("Patch successfully applied to src/broken.py")
        assert score_tool_output_relevance(err, 0, [err, fix, *gap, active_ref]) < 1.0

    def test_precomputed_context_matches_direct_scoring_and_structured_tool_guard(self):
        from gptme.tools.autocompact.scoring import (
            build_log_scoring_context,
            score_tool_output_relevance,
        )

        # Structured @read / @patch tool calls
        read_call = _msg("assistant", '@read(call_1): {"path": "src/foo.py"}')
        read_res = _tool("1\tdef foo():\n2\t    return 1\n", call_id="call_1")
        patch_call = _msg("assistant", '@patch(call_2): {"path": "src/foo.py"}')
        patch_res = _tool("Patch successfully applied to src/foo.py", call_id="call_2")
        padding = [_msg("user", f"msg {i}") for i in range(4)]
        latest = _msg("user", "Check src/foo.py")
        log = [read_call, read_res, patch_call, patch_res, *padding, latest]

        ctx = build_log_scoring_context(log)
        for i, m in enumerate(log):
            assert score_tool_output_relevance(
                m, i, log
            ) == score_tool_output_relevance(m, i, log, _ctx=ctx)
        # Superseded read_res drops
        assert score_tool_output_relevance(read_res, 1, log, _ctx=ctx) < 1.0

    def test_is_tool_output_guard_rejects_prose_before_tool_detection(
        self, monkeypatch
    ):
        from gptme.tools.autocompact import engine

        # The detector would say "tool use"; only the fast guard can reject.
        monkeypatch.setattr(engine, "message_contains_tool_use", lambda msg: True)
        plain_assistant = _msg("assistant", "Just a plain response with no tools.")
        assert not engine._is_tool_output(
            _msg("system", "system instruction"), plain_assistant
        )

    def test_is_tool_output_guard_allows_structured_at_calls(self, monkeypatch):
        from gptme.tools.autocompact import engine

        called_with = []

        def fake_contains(msg):
            called_with.append(msg.content)
            return True

        monkeypatch.setattr(engine, "message_contains_tool_use", fake_contains)
        at_call = _msg("assistant", '@shell(call_abc): {"command": "ls"}')
        assert engine._is_tool_output(_msg("system", "output"), at_call)
        assert called_with == [at_call.content]

    def test_relative_path_at_sentence_end_is_extracted_and_protects_read(self):
        from gptme.tools.autocompact.scoring import (
            _extract_file_paths,
            score_tool_output_relevance,
        )

        paths = _extract_file_paths(
            "I'll update src/worker.py. Looked at gptme/tools/shell.py."
        )
        assert "src/worker.py" in paths
        assert "gptme/tools/shell.py" in paths

        read_msg = _tool("Ran command: `cat src/worker.py`\n\n```stdout\nx = 1\n```")
        padding = [_msg("user", f"step {i}") for i in range(4)]
        latest = _msg("assistant", "I'll update src/worker.py.")
        log = [read_msg, *padding, latest]
        assert score_tool_output_relevance(read_msg, 0, log) == 5.0

    def test_cross_directory_same_basename_never_cross_supersedes(self):
        from gptme.tools.autocompact.scoring import score_tool_output_relevance

        read_a = _tool(
            "Ran command: `cat pkg_a/models.py`\n\n```stdout\nclass A: pass\n```"
        )
        patch_b = _tool("Patch successfully applied to pkg_b/models.py")
        read_b = _tool(
            "Ran command: `cat pkg_b/models.py`\n\n```stdout\nclass B: pass\n```"
        )
        padding = [_msg("user", f"step {i}") for i in range(4)]
        latest = _msg("user", "Check pkg_a/models.py")
        log = [read_a, patch_b, read_b, *padding, latest]

        # Reading or patching pkg_b/models.py must NOT supersede pkg_a/models.py
        assert score_tool_output_relevance(read_a, 0, log) == 5.0

    def test_multi_patch_assistant_message_does_not_mark_failed_second_target_written(
        self,
    ):
        from gptme.tools.autocompact.scoring import score_tool_output_relevance

        read_b = _tool("Ran command: `cat src/b.py`\n\n```stdout\nb = 1\n```")
        multi_patch = _msg(
            "assistant",
            "```patch src/a.py\n<<<<<<< ORIGINAL\na\n=======\nA\n>>>>>>> UPDATED\n```\n"
            "```patch src/b.py\n<<<<<<< ORIGINAL\nb\n=======\nB\n>>>>>>> UPDATED\n```",
        )
        ok_a = _tool("Patch successfully applied to src/a.py")
        fail_b = _tool(
            "Error during execution: Patch failed: original chunk not found in file"
        )
        padding = [_msg("user", f"step {i}") for i in range(4)]
        latest = _msg("user", "Inspect src/b.py")
        log = [read_b, multi_patch, ok_a, fail_b, *padding, latest]

        # ok_a succeeded on a.py only; failed patch on b.py must NOT supersede read_b
        assert score_tool_output_relevance(read_b, 0, log) == 5.0

    def test_command_supersession_preserves_cd_directory_and_git_diff_args(self):
        from gptme.tools.autocompact.scoring import (
            _normalize_command_key,
            score_tool_output_relevance,
        )

        assert _normalize_command_key(
            "cd ~/repoA && git status"
        ) != _normalize_command_key("cd ~/repoB && git status")
        assert _normalize_command_key(
            "git diff HEAD~5 -- src/core.py"
        ) != _normalize_command_key("git diff --stat")

        fail_repo_a = _tool(
            "Ran command: `cd ~/repoA && pytest`\nReturn code: 1\n```stdout\nFAILED\n```"
        )
        pass_repo_b = _tool(
            "Ran command: `cd ~/repoB && pytest`\n```stdout\n1 passed\n```"
        )
        padding = [_msg("user", f"step {i}") for i in range(4)]
        log = [fail_repo_a, pass_repo_b, *padding]

        # pytest in repoB must NOT supersede failing pytest in repoA
        assert score_tool_output_relevance(fail_repo_a, 0, log) == 5.0


class TestPhase0ReviewFollowups:
    """Regressions for the second review round on gptme/gptme#5944."""

    def test_extensionless_well_known_file_read_is_protected(self):
        from gptme.tools.autocompact.scoring import (
            _extract_file_paths,
            _is_concrete_file_path,
            score_tool_output_relevance,
        )

        for text, path in [
            ("cat Makefile", "Makefile"),
            ("fix the Makefile.", "Makefile"),
            ("cat docker/Dockerfile", "docker/Dockerfile"),
            ("cat .env", ".env"),
        ]:
            assert path in _extract_file_paths(text)
            assert _is_concrete_file_path(path)
        # Not a well-known name, not a directory
        assert _extract_file_paths("MyMakefile Makefile.am bin/run") == set()

        body = "\n".join(f"\t$(CC) -o target{i} src{i}.c" for i in range(200))
        read = _tool(f"Ran command: `cat Makefile`\n\n```stdout\n{body}\n```")
        log = [
            read,
            *[_msg("user", f"step {i}") for i in range(4)],
            _msg("assistant", "Now fix the Makefile target"),
        ]
        assert score_tool_output_relevance(read, 0, log) == 5.0

    def test_command_supersession_respects_persistent_shell_cd(self):
        from gptme.tools.autocompact.scoring import score_tool_output_relevance

        fail_a = _tool("Ran command: `pytest`\nReturn code: 1\n```stdout\nFAILED\n```")
        cd_b = _tool("Ran command: `cd ../repoB`\n")
        pass_b = _tool("Ran command: `pytest`\n```stdout\n1 passed\n```")
        padding = [_msg("user", f"step {i}") for i in range(4)]

        # A separate cd call in between: the later pytest ran elsewhere.
        assert (
            score_tool_output_relevance(fail_a, 0, [fail_a, cd_b, pass_b, *padding])
            == 5.0
        )
        # Same directory: the later run supersedes.
        assert score_tool_output_relevance(fail_a, 0, [fail_a, pass_b, *padding]) < 1.0
        # An absolute inline cd names its directory, so it still supersedes
        # across an unrelated directory change.
        abs_fail = _tool(
            "Ran command: `cd ~/repoA && pytest`\nReturn code: 1\n```stdout\nFAILED\n```"
        )
        abs_pass = _tool(
            "Ran command: `cd ~/repoA && pytest`\n```stdout\n1 passed\n```"
        )
        log = [abs_fail, cd_b, abs_pass, *padding]
        assert score_tool_output_relevance(abs_fail, 0, log) < 1.0

    def test_bare_basename_not_superseded_by_relative_qualified_path(self):
        from gptme.tools.autocompact.scoring import score_tool_output_relevance

        cd_a = _tool("Ran command: `cd pkg_a`\n")
        read_bare = _tool(
            "Ran command: `cat models.py`\n\n```stdout\nclass A: pass\n```"
        )
        read_b = _tool(
            "Ran command: `cat pkg_b/models.py`\n\n```stdout\nclass B: pass\n```"
        )
        padding = [_msg("user", f"step {i}") for i in range(4)]
        log = [cd_a, read_bare, read_b, *padding, _msg("user", "Check models.py")]
        assert score_tool_output_relevance(read_bare, 1, log) == 5.0

    def test_patch_failed_target_ignores_paths_in_dumped_contents(self):
        from gptme.tools.autocompact.scoring import score_tool_output_relevance

        patch_call = _msg("assistant", "```patch src/app.ts\n...\n```")
        patch_fail = _tool(
            "Error during execution: Patch failed: original chunk not found in file\n"
            "Here are the actual file contents:\n```original\n"
            "import x from './utils/helpers.ts'\n```"
        )
        save_helpers = _tool("Saved to src/utils/helpers.ts")
        patch_ok = _tool("Patch successfully applied to `src/app.ts`")
        padding = [_msg("user", f"step {i}") for i in range(4)]

        # Saving the unrelated imported file does not resolve the failure.
        log = [patch_call, patch_fail, save_helpers, *padding]
        assert score_tool_output_relevance(patch_fail, 1, log) == 5.0
        # Patching the real target (backticked confirmation) does.
        log = [patch_call, patch_fail, patch_ok, *padding]
        assert score_tool_output_relevance(patch_fail, 1, log) < 1.0

    def test_line_range_read_starting_at_line_1_is_partial(self):
        from gptme.tools.autocompact.scoring import (
            _fenced_read_is_full,
            score_tool_output_relevance,
        )

        partial_content = (
            "```src/big.py (lines 1-50 of 2000)\n1\timport os\n2\tx = 1\n```"
        )
        assert _fenced_read_is_full(partial_content) is False

        full_read = _tool("Ran command: `cat src/big.py`\n\n```stdout\nfull file\n```")
        partial_read = _tool(partial_content)
        padding = [_msg("user", f"step {i}") for i in range(4)]
        log = [full_read, partial_read, *padding, _msg("user", "Check src/big.py")]
        assert score_tool_output_relevance(full_read, 0, log) == 5.0

    def test_canonical_path_preserves_leading_slash(self):
        from gptme.tools.autocompact.scoring import _canonical_path

        assert _canonical_path("/shared/models.py") == "/shared/models.py"
        assert _canonical_path("./shared/models.py") == "shared/models.py"
        assert _canonical_path("././a/b.py") == "a/b.py"

    def test_multi_tool_assistant_shell_result_not_attributed_as_write(self):
        from gptme.tools.autocompact.scoring import _extract_written_paths

        assistant = _msg(
            "assistant",
            "```shell\npytest\n```\n\n```patch src/foo.py\n<<<<<<< ORIGINAL\na\n=======\nb\n>>>>>>> UPDATED\n```",
        )
        pytest_result = _tool("Ran command: `pytest`\n```stdout\n1 passed\n```")
        assert _extract_written_paths(pytest_result, assistant) == set()

    def test_multi_tool_markdown_second_result_is_tool_output(self):
        from gptme.tools.autocompact.engine import (
            _is_tool_output,
            _previous_visible_message,
        )

        assistant = _msg(
            "assistant",
            "```shell\necho one\n```\n\n```shell\necho two\n```",
        )
        res1 = _msg("system", "Ran command: `echo one`\n```stdout\none\n```")
        res2 = _msg("system", "Ran command: `echo two`\n```stdout\ntwo\n```")
        log = [assistant, res1, res2]
        assert _is_tool_output(res1, _previous_visible_message(log, 1)) is True
        assert _is_tool_output(res2, _previous_visible_message(log, 2)) is True

    def test_system_message_past_last_multi_tool_result_is_barrier(self):
        from gptme.tools.autocompact.engine import (
            _is_tool_output,
            _previous_visible_message,
        )

        assistant = _msg(
            "assistant",
            "```shell\necho one\n```\n\n```shell\necho two\n```",
        )
        res1 = _msg("system", "Ran command: `echo one`\n```stdout\none\n```")
        res2 = _msg("system", "Ran command: `echo two`\n```stdout\ntwo\n```")
        notice = _msg("system", "Follow these additional instructions.")
        knowledge = _msg("system", "knowledge file\n" * 50)
        log = [assistant, res1, res2, notice, knowledge]
        assert _is_tool_output(knowledge, _previous_visible_message(log, 4)) is False
