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
        # The nightly failed Windows on the parent; a docs commit then passed
        # the merge queue, which has no Windows or py3.15 jobs.
        ("nightly_failure_on_ancestor", "false", "failed or unfinished non-API"),
        ("nightly_api_failure", "true", ""),
        # Only the latest completed nightly on an ancestor counts.
        ("nightly_recovered", "true", ""),
        ("nightly_newer_off_branch", "false", "failed or unfinished non-API"),
        ("nightly_newer_in_progress", "false", "failed or unfinished non-API"),
        ("nightly_rerun_in_progress", "false", "failed or unfinished non-API"),
        ("nightly_missing", "false", "No completed nightly Test run"),
        ("nightly_no_jobs", "false", "failed or unfinished non-API"),
        # If the schedule silently stops, the last green nightly must age out.
        ("nightly_almost_stale", "true", ""),
        ("nightly_stale", "false", "not under 48h old"),
        # A re-run does not make an old commit's nightly fresh again.
        ("nightly_stale_rerun", "false", "not under 48h old"),
        # jq renders a JSON null as the literal string "null", which
        # fromdateiso8601 rejects: that is the unreadable-timestamp path.
        ("nightly_unreadable_date", "false", "not under 48h old"),
        # An empty timestamp is the same clean stale skip as an unreadable one,
        # including under `set -u` or an expansion outside a command
        # substitution, where an unset-variable error would abort the step.
        ("nightly_empty_date", "false", "not under 48h old"),
        # Exactly 48h is stale ("under 48h" is the requirement, and the fixture
        # timestamp is truncated to whole seconds, so it can only be older).
        ("nightly_exactly_stale", "false", "not under 48h old"),
        # A fresh nightly anywhere proves the schedule is alive. A stable cut
        # pins source_ref to an older queue-tested commit, whose nightly is
        # legitimately old while newer nightlies run on descendants; refusing
        # it would block the documented stable-cut path.
        ("nightly_old_ancestor_fresh_newer", "true", ""),
        # The max is order-independent: a fresh nightly returned after an old
        # one still proves the schedule is alive.
        ("nightly_fresh_after_old", "true", ""),
        # The way out of a stale nightly: a manual run on the release commit,
        # which has no age limit — and says so in the log, so the bypass is
        # auditable rather than silent.
        (
            "manual_full_run_with_stale_nightly",
            "true",
            "manual dispatch on this commit",
        ),
        # A green full run on the release commit itself unblocks a fixed head.
        ("manual_full_run_after_nightly_failure", "true", ""),
        ("full_runs_error", "false", "API rate limit exceeded"),
        ("jobs_error", "false", "API rate limit exceeded"),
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

    # A private history (CI checkouts are shallow): root - parent - HEAD, plus
    # a commit on a side branch that is not an ancestor of HEAD.
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args: str) -> str:
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
        return subprocess.check_output(
            ["git", *identity, "-c", "commit.gpgsign=false", *args],
            cwd=repo,
            text=True,
        ).strip()

    def commit(message: str) -> str:
        git("commit", "-q", "--allow-empty", "--no-verify", "-m", message)
        return git("rev-parse", "HEAD")

    git("init", "-q")
    root = commit("root")
    parent = commit("parent")
    git("checkout", "-q", "-b", "side")
    side = commit("side")
    git("checkout", "-q", "--detach", parent)
    head = commit("head")

    fake_gh = tmp_path / "gh"
    fake_gh.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, subprocess, sys\n"
        "from datetime import datetime, timedelta, timezone\n"
        "scenario = os.environ['SCENARIO']\n"
        f"root, parent, side, head = {(root, parent, side, head)!r}\n"
        "url = sys.argv[2]\n"
        "def fail():\n"
        "    print('gh: API rate limit exceeded', file=sys.stderr)\n"
        "    sys.exit(1)\n"
        "def run(id, sha, status='completed', attempt=1, age=9,\n"
        "        event='schedule'):\n"
        "    created = datetime.now(timezone.utc) - timedelta(hours=age)\n"
        "    return {'id': id, 'head_sha': sha, 'status': status,\n"
        "            'run_attempt': attempt, 'event': event,\n"
        "            'created_at': created.strftime('%Y-%m-%dT%H:%M:%SZ')}\n"
        "if 'actions/workflows/test.yml/runs?' in url:\n"
        "    if scenario == 'full_runs_error':\n"
        "        fail()\n"
        "    if 'event=workflow_dispatch' in url:\n"
        "        assert head in url, url\n"
        "        runs = ([run(300, head, age=100, event='workflow_dispatch')]\n"
        "                if scenario.startswith('manual_full_run_') else [])\n"
        "    else:\n"
        "        assert 'event=schedule' in url and 'head_sha' not in url, url\n"
        "        green, red = run(100, parent), run(200, parent)\n"
        "        runs = {\n"
        "            'nightly_failure_on_ancestor': [red],\n"
        "            'manual_full_run_after_nightly_failure': [red],\n"
        "            'nightly_api_failure': [run(400, parent)],\n"
        "            'nightly_recovered': [green, run(200, root)],\n"
        "            'nightly_newer_off_branch': [run(100, side), red],\n"
        "            'nightly_newer_in_progress': [\n"
        "                run(100, parent, 'in_progress'), red],\n"
        "            'nightly_rerun_in_progress': [\n"
        "                run(500, parent, 'in_progress', 2), run(100, root)],\n"
        "            'nightly_missing': [run(100, side)],\n"
        "            'nightly_no_jobs': [run(600, parent)],\n"
        "            'nightly_almost_stale': [run(100, parent, age=47)],\n"
        "            'nightly_stale': [run(100, parent, age=49)],\n"
        "            # A re-run moves run_started_at/updated_at, not created_at.\n"
        "            # Carrying recent values for those fields pins the field\n"
        "            # choice: switching the gate to either one fails this test.\n"
        "            'nightly_stale_rerun': [\n"
        "                {**run(100, parent, attempt=2, age=100),\n"
        "                 'run_started_at': run(0, parent, age=0)['created_at'],\n"
        "                 'updated_at': run(0, parent, age=0)['created_at']}],\n"
        "            'nightly_unreadable_date': [\n"
        "                {**green, 'created_at': None}],\n"
        "            'nightly_empty_date': [\n"
        "                {**green, 'created_at': ''}],\n"
        "            'nightly_old_ancestor_fresh_newer': [\n"
        "                run(700, side, age=5), run(100, parent, age=100)],\n"
        "            # Newest-first is a property of the API response, not of the\n"
        "            # gate: an out-of-order page must still yield the max.\n"
        "            'nightly_fresh_after_old': [\n"
        "                run(100, parent, age=100), run(700, side, age=5)],\n"
        "            'nightly_exactly_stale': [run(100, parent, age=48)],\n"
        "            'manual_full_run_with_stale_nightly': [\n"
        "                run(100, parent, age=100)],\n"
        "        }.get(scenario, [green])\n"
        "    query = sys.argv[sys.argv.index('--jq') + 1]\n"
        "    subprocess.run(['jq', '-r', query], check=True, text=True,\n"
        "                   input=json.dumps({'workflow_runs': runs}))\n"
        "    sys.exit(0)\n"
        "if url.endswith('/jobs?per_page=100'):\n"
        "    if scenario == 'jobs_error':\n"
        "        fail()\n"
        "    run_id = int(url.split('actions/runs/', 1)[1].split('/', 1)[0])\n"
        "    windows = {200: 'failure', 500: None}.get(run_id, 'success')\n"
        "    api = 'failure' if run_id == 400 else 'success'\n"
        "    jobs = [] if run_id == 600 else [\n"
        "        {'name': 'Test without API keys', 'conclusion': 'success'},\n"
        "        {'name': 'API tests with some/model', 'conclusion': api}]\n"
        "    print(json.dumps({'jobs': jobs}))\n"
        "    # Windows arrives on a second page.\n"
        "    if jobs and '--paginate' in sys.argv:\n"
        "        print(json.dumps({'jobs': [\n"
        "            {'name': 'Test Windows path/config slice',\n"
        "             'conclusion': windows}]}))\n"
        "    sys.exit(0)\n"
        "assert head in url, sys.argv\n"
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
        "    if (scenario.startswith('manual_full_run_')\n"
        "            and event == 'workflow_dispatch'):\n"
        "        runs = [{'check_suite_id': 4, 'name': 'Test'}]\n"
        "    # Manual Test re-run with no merge-queue or nightly run behind it,\n"
        "    # or alongside a green merge-queue run.\n"
        "    if scenario.startswith('manual_test_') or scenario == (\n"
        "            'merge_group_ok_manual_failure'):\n"
        "        if event == 'workflow_dispatch':\n"
        "            runs = [{'check_suite_id': 4, 'name': 'Test'}]\n"
        "        elif scenario.startswith('manual_test_') and event != 'push':\n"
        "            runs = []\n"
        "    if (scenario == 'second_page_failure' and event == 'merge_group'\n"
        "            and '--paginate' in sys.argv):\n"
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
        "                    'merge_group_ok_manual_failure',\n"
        "                    'manual_full_run_after_nightly_failure',\n"
        "                    'manual_full_run_with_stale_nightly'):\n"
        "        checks.append({\n"
        "            'app': {'slug': 'github-actions'},\n"
        "            'check_suite': {'id': 4}, 'name': 'test',\n"
        "            'conclusion': {'manual_test_pending': None,\n"
        "                'manual_full_run_after_nightly_failure': 'success',\n"
        "                'manual_full_run_with_stale_nightly': 'success',\n"
        "            }.get(scenario, 'failure')})\n"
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
        "GITHUB_OUTPUT": str(output),
    }
    result = subprocess.run(
        ["bash", "-e", "-c", snippet],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert output.read_text().strip() == f"should_release={expected}"
    assert diagnostic in result.stdout + result.stderr
