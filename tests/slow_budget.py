"""Report tests that run slowly without the ``slow`` marker.

PR CI deselects ``slow`` tests (``make test`` without ``SLOW``), so a slow test
that nobody marked runs on every PR. Enough of them pushed the PR job to ~38 min
(gptme/gptme#5622). ``pytest --durations`` only shows the worst few and mixes in
tests that are already marked, so it does not say which tests to mark.

Set ``GPTME_UNMARKED_SLOW_SECONDS`` to a number of seconds to list every test
without the ``slow`` marker whose setup + call + teardown took at least that
long. The report is a warning only: CI timing is noisy, so it never fails a run.

Loaded as a plugin by ``tests/conftest.py`` (and directly, via ``-p
slow_budget``, by ``tests/test_slow_budget.py``).
"""

import os
from collections import defaultdict

ENV_VAR = "GPTME_UNMARKED_SLOW_SECONDS"
_MAX_LISTED = 50

# nodeid -> phase -> duration. A retried phase overwrites the earlier attempt, so
# a flaky test is judged by one run, not the sum of its attempts.
_durations: dict[str, dict[str, float]] = defaultdict(dict)


def threshold() -> float:
    """Return the configured budget in seconds, or 0 when the report is off."""
    try:
        value = float(os.environ.get(ENV_VAR, "") or 0)
    except ValueError:
        return 0.0
    return value if value > 0 else 0.0


def pytest_runtest_logreport(report):
    if threshold() <= 0 or "slow" in report.keywords:
        return
    _durations[report.nodeid][report.when] = report.duration


def pytest_terminal_summary(terminalreporter):
    budget = threshold()
    if budget <= 0:
        return
    offenders = sorted(
        ((sum(phases.values()), nodeid) for nodeid, phases in _durations.items()),
        reverse=True,
    )
    offenders = [(d, n) for d, n in offenders if d >= budget]
    if not offenders:
        return
    terminalreporter.section(f"tests over {budget:g}s not marked slow")
    for duration, nodeid in offenders[:_MAX_LISTED]:
        terminalreporter.write_line(f"{duration:7.2f}s  {nodeid}")
    if len(offenders) > _MAX_LISTED:
        terminalreporter.write_line(f"... and {len(offenders) - _MAX_LISTED} more")
    terminalreporter.write_line(
        f"{len(offenders)} test(s) without @pytest.mark.slow took {budget:g}s or "
        "more. PR CI runs every unmarked test; mark these slow so they run in "
        "the merge queue and nightly instead."
    )
