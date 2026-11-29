"""Exercise the release workflow's CI gate with offline GitHub API fixtures."""

import os
import subprocess
from pathlib import Path

import pytest

WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/release.yml"


@pytest.mark.parametrize(
    ("scenario", "expected", "diagnostic"),
    [
        ("scheduled_failure", "true", ""),
        # test.yml runs in the merge queue, not on push: a failed Test run
        # there must still block a release.
        ("merge_group_failure", "false", "failures or cancelled"),
        ("second_page_failure", "false", "failures or cancelled"),
        ("pending", "false", "still running"),
        ("suites_error", "false", "API rate limit exceeded"),
        ("checks_error", "false", "API rate limit exceeded"),
        ("suites_partial_error", "false", "API rate limit exceeded"),
        ("checks_partial_error", "false", "API rate limit exceeded"),
        # `--paginate` returns one JSON document per page. A multi-page check
        # payload with no Test check runs must count as zero Test runs; a
        # per-page count ("0\n0") made the numeric test error out and release.
        ("checks_second_page_no_test", "false", "No Test run on HEAD"),
        ("empty", "false", "unavailable"),
        # A commit pushed straight to master (deploy-key version bump, admin
        # bypass, revert) has no merge_group run and no push-triggered Test run
        # any more: only Lint/Docs are green, so the gate must not release it.
        ("no_test_run", "false", "No Test run on HEAD"),
        # A manual Test re-run counts as "a Test run exists", so its result
        # must be judged too — otherwise a failed (or still running) manual run
        # would let a release through when there is no merge-queue/nightly run.
        ("manual_test_failure", "false", "failures or cancelled"),
        ("manual_test_pending", "false", "still running"),
        # A dispatched run has a suite id before its check runs exist. Until
        # they do, there is no Test result to judge and the gate must not
        # treat the run as satisfying the requirement.
        ("manual_test_not_started", "false", "No Test run on HEAD"),
        # A green merge-queue run must not mask a failing manual/nightly Test
        # run on the same commit.
        ("merge_group_ok_manual_failure", "false", "failures or cancelled"),
    ],
)
def test_release_ci_gate(
    tmp_path: Path, scenario: str, expected: str, diagnostic: str
) -> None:
    # Execute the actual workflow snippet, not a second implementation of it.
    workflow = WORKFLOW.read_text()
    snippet = workflow.split("          # Verify CI is green on HEAD\n", 1)[1]
    snippet = snippet.split("\n  # ── Prepare", 1)[0]
    snippet = "\n".join(line[10:] for line in snippet.splitlines())
    snippet = snippet.replace("${{ github.repository }}", "gptme/gptme")
    fake_gh = tmp_path / "gh"
    fake_gh.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "scenario = os.environ['SCENARIO']\n"
        "assert os.environ['EXPECTED_SHA'] in sys.argv[2], sys.argv\n"
        "suites = 'actions/runs?' in sys.argv[2]\n"
        "if scenario == ('suites_error' if suites else 'checks_error'):\n"
        "    print('gh: API rate limit exceeded', file=sys.stderr)\n"
        "    sys.exit(1)\n"
        "if suites:\n"
        "    event = sys.argv[2].split('event=', 1)[1].split('&', 1)[0]\n"
        "    assert event in (\n"
        "        'push', 'merge_group', 'schedule', 'workflow_dispatch'), event\n"
        "    runs = {\n"
        "        'push': [{'check_suite_id': 1, 'name': 'Lint'}],\n"
        "        'merge_group': [{'check_suite_id': 2, 'name': 'Test'}],\n"
        "        'schedule': [{'check_suite_id': 3, 'name': 'Model Freshness'}],\n"
        "        'workflow_dispatch': [],\n"
        "    }[event]\n"
        "    if event == 'merge_group' and scenario != 'merge_group_failure':\n"
        "        runs = [{'check_suite_id': 1, 'name': 'Test'}]\n"
        "    if scenario == 'no_test_run' and event != 'push':\n"
        "        runs = []\n"
        "    # Manual Test re-run with no merge-queue or nightly run behind it,\n"
        "    # or alongside a green merge-queue run.\n"
        "    if scenario.startswith('manual_test_') or scenario == (\n"
        "            'merge_group_ok_manual_failure'):\n"
        "        if event == 'workflow_dispatch':\n"
        "            runs = [{'check_suite_id': 4, 'name': 'Test'}]\n"
        "        elif scenario.startswith('manual_test_') and event != 'push':\n"
        "            runs = []\n"
        "    if scenario == 'second_page_failure' and '--paginate' in sys.argv:\n"
        "        runs = runs + [{'check_suite_id': 2, 'name': 'Test'}]\n"
        "    # The Test suite exists but no check run has started in it yet.\n"
        "    if (scenario == 'checks_second_page_no_test'\n"
        "            and event == 'merge_group'):\n"
        "        runs = [{'check_suite_id': 2, 'name': 'Test'}]\n"
        "    query = sys.argv[sys.argv.index('--jq') + 1]\n"
        "    if 'select(' in query:\n"
        "        runs = [run for run in runs if run['name'] == 'Test']\n"
        "    ids = [run['check_suite_id'] for run in runs]\n"
        "    if query.startswith('['):\n"
        "        print(json.dumps(ids))\n"
        "    else:\n"
        "        for run in runs: print(f\"{run['check_suite_id']} {run['name']}\")\n"
        "else:\n"
        "    checks = [] if scenario == 'empty' else [\n"
        "        {'app': {'slug': 'github-actions'}, 'check_suite': {'id': 1},\n"
        "         'name': 'test', 'conclusion': None if scenario == 'pending' else 'success'},\n"
        "        {'app': {'slug': 'github-actions'}, 'check_suite': {'id': 2},\n"
        "         'name': 'test', 'conclusion': 'failure'},\n"
        "        {'app': {'slug': 'github-actions'}, 'check_suite': {'id': 3},\n"
        "         'name': 'model freshness', 'conclusion': 'failure'},\n"
        "        {'app': {'slug': 'github-actions'}, 'check_suite': {'id': 1},\n"
        "         'name': 'API tests external', 'conclusion': 'failure'},\n"
        "    ]\n"
        "    # A dispatched run's check runs only exist once its jobs start.\n"
        "    if scenario in ('manual_test_failure', 'manual_test_pending',\n"
        "                    'merge_group_ok_manual_failure'):\n"
        "        checks.append({\n"
        "            'app': {'slug': 'github-actions'},\n"
        "            'check_suite': {'id': 4}, 'name': 'test',\n"
        "            'conclusion': ('failure' if scenario != 'manual_test_pending'\n"
        "                           else None)})\n"
        "    # Two pages of check runs, none in the Test suite: the count must be\n"
        "    # aggregated across pages, not emitted once per page.\n"
        "    if scenario == 'checks_second_page_no_test':\n"
        "        checks = [\n"
        "            {'app': {'slug': 'github-actions'},\n"
        "             'check_suite': {'id': 1}, 'name': 'lint',\n"
        "             'conclusion': 'success'},\n"
        "            {'app': {'slug': 'github-actions'},\n"
        "             'check_suite': {'id': 3}, 'name': 'model freshness',\n"
        "             'conclusion': 'success'},\n"
        "        ]\n"
        "    print(json.dumps({'check_runs': checks}))\n"
        "    if scenario == 'checks_second_page_no_test':\n"
        "        print(json.dumps({'check_runs': [\n"
        "            {'app': {'slug': 'github-actions'},\n"
        "             'check_suite': {'id': 3}, 'name': 'model freshness',\n"
        "             'conclusion': 'success'}]}))\n"
        "if scenario == ('suites_partial_error' if suites else 'checks_partial_error'):\n"
        "    print('gh: API rate limit exceeded', file=sys.stderr)\n"
        "    sys.exit(1)\n"
    )
    fake_gh.chmod(0o755)
    output = tmp_path / "output"
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "SCENARIO": scenario,
        "EXPECTED_SHA": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=WORKFLOW.parents[2], text=True
        ).strip(),
        "GITHUB_OUTPUT": str(output),
    }
    result = subprocess.run(
        ["bash", "-e", "-c", snippet],
        cwd=WORKFLOW.parents[2],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert output.read_text().strip() == f"should_release={expected}"
    assert diagnostic in result.stdout + result.stderr
