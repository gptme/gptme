"""Heavy Test/Build jobs must skip draft PRs (ci-runner-demand-budget step 4)."""

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent

HEAVY_TEST_JOBS = (
    "test-no-api-shard",
    "test-no-api",
    "test-minimal-shard",
    "test-minimal",
    "test-py315",
    "test-windows",
    "test-macos",
    "test-uv",
    "test-api",
)
HEAVY_BUILD_JOBS = ("build-docker", "build-pyinstaller")

# Exact guard text. Both workflows use the same condition; test.yml ANDs it
# with the job's own trigger condition, build.yml uses it on its own.
DRAFT_GUARD = (
    "(github.event_name != 'pull_request' || github.event.pull_request.draft == false)"
)


def _on_block(workflow: str) -> str:
    """Return the body of the top-level ``on:`` trigger block."""
    lines = workflow.splitlines()
    start = next((i for i, line in enumerate(lines) if line.rstrip() == "on:"), None)
    if start is None:
        raise AssertionError("workflow has no top-level on: block")
    body: list[str] = []
    for line in lines[start + 1 :]:
        # A top-level key ends the block (triggers are all indented under it).
        if line and not line[0].isspace():
            break
        body.append(line)
    return "\n".join(body)


def _job_block(workflow: str, job_id: str) -> str:
    """Return the YAML body of a top-level job, up to the next job or EOF."""
    marker = f"  {job_id}:"
    start = workflow.index(marker)
    rest = workflow[start + len(marker) :]
    idx = 0
    while True:
        pos = rest.find("\n", idx)
        if pos == -1:
            return rest
        line = rest[pos + 1 :].split("\n", 1)[0]
        # A sibling job is a 2-space identifier, not a nested 4-space key.
        if (
            line.startswith("  ")
            and not line.startswith("    ")
            and not line.startswith("  #")
            and not line.startswith("  -")
            and line.rstrip().endswith(":")
            and " " not in line.strip()[:-1]
        ):
            return rest[:pos]
        idx = pos + 1


def _job_if(workflow: str, job_id: str) -> str:
    block = _job_block(workflow, job_id)
    # Collect a single-line `if:` or a `|`-folded block until a non-indented-more key.
    lines = block.splitlines()
    collected: list[str] = []
    in_if = False
    if_indent = 0
    for line in lines:
        stripped = line.lstrip(" ")
        indent = len(line) - len(stripped)
        if not in_if:
            if stripped.startswith("if:"):
                in_if = True
                if_indent = indent
                collected.append(stripped[len("if:") :].strip())
                if collected[-1] == "|":
                    collected[-1] = ""
                continue
            continue
        if stripped == "" or stripped.startswith("#"):
            continue
        if indent <= if_indent:
            break
        collected.append(stripped)
    return " ".join(part for part in collected if part)


def _is_single_parenthesized(expr: str) -> bool:
    """True if ``expr`` is one parenthesized group and nothing else.

    ``&&`` binds tighter than ``||`` in GitHub expressions, so the draft guard
    is only a leading conjunct when everything after it is a single group.
    ``(guard) && push || code`` would parse as ``(guard && push) || code`` and
    re-run the heavy job on every draft PR with a code change.
    """
    if not (expr.startswith("(") and expr.endswith(")")):
        return False
    depth = 0
    for i, char in enumerate(expr):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0 and i != len(expr) - 1:
                return False
            if depth < 0:
                return False
    return depth == 0


def _assert_leading_draft_guard(expr: str, job_id: str) -> None:
    """The skip must be the leading AND-ed conjunct, not a nested substring.

    A bare substring check also passes for inverted logic such as
    ``(github.event_name != 'pull_request' && github.event.pull_request.draft == false)``,
    which keeps the heavy jobs off every non-draft PR.
    """
    bare_guard = DRAFT_GUARD[1:-1]
    prefix = DRAFT_GUARD + " && "
    rest = expr[len(prefix) :] if expr.startswith(prefix) else None
    assert expr == bare_guard or (
        rest is not None and _is_single_parenthesized(rest)
    ), f"{job_id} draft guard is not AND-ed as the leading conjunct: {expr}"


def test_test_yml_retriggers_when_draft_is_marked_ready() -> None:
    text = (ROOT / ".github/workflows/test.yml").read_text()
    assert "ready_for_review" in text
    assert "types: [opened, synchronize, reopened, ready_for_review]" in text


def test_build_yml_retriggers_when_draft_is_marked_ready() -> None:
    text = (ROOT / ".github/workflows/build.yml").read_text()
    assert "ready_for_review" in text
    assert "types: [opened, synchronize, reopened, ready_for_review]" in text


@pytest.mark.parametrize(
    ("name", "job_id", "only_if"),
    [
        ("test.yml", "changes", DRAFT_GUARD[1:-1]),
        ("benchmark.yml", "benchmark", DRAFT_GUARD[1:-1]),
        ("docs.yml", "build", DRAFT_GUARD[1:-1]),
        ("docs-linkcheck.yml", "linkcheck", DRAFT_GUARD[1:-1]),
        (
            "build.yml",
            "changes",
            "github.event_name == 'pull_request' && github.event.pull_request.draft == false",
        ),
    ],
)
def test_small_jobs_skip_drafts_too(name: str, job_id: str, only_if: str) -> None:
    """A job of one minute waits as long for a runner as one of ten."""
    text = (ROOT / ".github/workflows" / name).read_text()
    assert _job_if(text, job_id) == only_if
    assert "types: [opened, synchronize, reopened, ready_for_review]" in text


def test_heavy_test_jobs_skip_draft_pull_requests() -> None:
    text = (ROOT / ".github/workflows/test.yml").read_text()
    for job_id in HEAVY_TEST_JOBS:
        expr = _job_if(text, job_id)
        assert expr, f"{job_id} has no job-level if:"
        _assert_leading_draft_guard(expr, job_id)


def test_heavy_build_jobs_skip_draft_pull_requests() -> None:
    text = (ROOT / ".github/workflows/build.yml").read_text()
    for job_id in HEAVY_BUILD_JOBS:
        expr = _job_if(text, job_id)
        assert expr, f"{job_id} has no job-level if:"
        _assert_leading_draft_guard(expr, job_id)


@pytest.mark.parametrize("name", ["webui.yml", "tauri.yml"])
def test_webui_and_tauri_retrigger_when_draft_is_marked_ready(name: str) -> None:
    text = (ROOT / ".github/workflows" / name).read_text()
    assert "types: [opened, synchronize, reopened, ready_for_review]" in text


def test_tauri_heavy_jobs_skip_draft_pull_requests() -> None:
    text = (ROOT / ".github/workflows/tauri.yml").read_text()
    # e2e tolerates a skipped `test` job, so it needs the guard itself.
    for job_id in ("test", "e2e", "build"):
        _assert_leading_draft_guard(_job_if(text, job_id), job_id)


def test_webui_drafts_run_only_the_lint_steps() -> None:
    workflow = yaml.safe_load((ROOT / ".github/workflows/webui.yml").read_text())
    guard = DRAFT_GUARD[1:-1]
    steps = workflow["jobs"]["build"]["steps"]
    on_drafts = [s.get("name", s.get("uses")) for s in steps if s.get("if") != guard]
    assert on_drafts == [
        "actions/checkout@v7",
        "Use Node.js ${{ matrix.node-version }}",
        "Install dependencies",
        "Type check",
        "Lint",
        "Unused files and dependencies",
        "Upload dist artifact",  # master only
    ]
    # test_ci_no_repeated_work.py pins the status check in front of the guard.
    assert workflow["jobs"]["e2e"]["if"].endswith(f"&& {DRAFT_GUARD} }}}}")
    assert "draft == false" in workflow["jobs"]["screenshots"]["if"]


def test_draft_guard_check_rejects_inverted_logic() -> None:
    """Guard against the guard: a substring-only check would pass this form."""
    inverted = (
        "(github.event_name != 'pull_request' && "
        "github.event.pull_request.draft == false) && "
        "(github.event_name == 'push')"
    )
    with pytest.raises(AssertionError):
        _assert_leading_draft_guard(inverted, "example")


def test_draft_guard_check_rejects_unparenthesized_remainder() -> None:
    """A dropped outer paren makes the guard a non-leading conjunct."""
    dropped = (
        DRAFT_GUARD
        + " && github.event_name == 'push' || needs.changes.outputs.code == 'true'"
    )
    with pytest.raises(AssertionError):
        _assert_leading_draft_guard(dropped, "example")


def test_draft_skip_does_not_drop_merge_queue_or_nightly() -> None:
    """The skip is AND-ed with existing triggers; merge_group and nightly stay live."""
    text = (ROOT / ".github/workflows/test.yml").read_text()
    nightly = (
        "github.event_name == 'schedule' || github.event_name == 'workflow_dispatch'"
    )
    for job_id in (
        "test-no-api-shard",
        "test-no-api",
        "test-minimal-shard",
        "test-minimal",
        "test-uv",
    ):
        expr = _job_if(text, job_id)
        assert nightly in expr, job_id
        assert "github.event_name == 'merge_group'" in expr, job_id
    # test-py315 is nightly-or-deps; test-windows, test-macos and test-api are
    # nightly or path-gated PRs. None run in the merge queue: do not add a
    # Windows or macOS queue job.
    for job_id in ("test-py315", "test-windows", "test-macos", "test-api"):
        expr = _job_if(text, job_id)
        assert nightly in expr, job_id
        assert "merge_group" not in expr, job_id


def test_test_yml_keeps_its_triggers() -> None:
    """The triggers must exist, not only the job-level `if:` that depend on them.

    Every job guard below names `schedule`/`workflow_dispatch`/`merge_group`, so
    deleting one of those triggers leaves the guards dead while all the other
    assertions still pass — the nightly would simply never run.
    """
    text = (ROOT / ".github/workflows/test.yml").read_text()
    triggers = _on_block(text)
    for trigger in ("schedule", "workflow_dispatch", "pull_request", "merge_group"):
        assert re.search(rf"^  {trigger}:", triggers, re.MULTILINE), (
            f"test.yml lost its {trigger} trigger"
        )
    assert re.search(r"^    - cron: '[0-9*/,\- ]+'$", triggers, re.MULTILINE), (
        "test.yml schedule has no cron entry"
    )
    assert not re.search(r"^  push:", triggers, re.MULTILINE), (
        "test.yml re-added a push trigger"
    )
    # A dispatch restricted to some other branch could not re-run Test on
    # master, which is the whole point of the manual trigger (re-run the
    # nightly-only suites on a release candidate). Assert the trigger has no
    # nested block at all, rather than parsing one out: `workflow_dispatch:`
    # with no body is the only form that is unrestricted.
    assert re.search(
        r"^  workflow_dispatch:[ \t]*\n(?!    )", triggers, re.MULTILINE
    ), "test.yml restricts workflow_dispatch; it must be startable on master"


def test_master_push_trigger_is_gone_and_slow_runs_outside_prs() -> None:
    """The merge queue already tests the commit master fast-forwards to."""
    text = (ROOT / ".github/workflows/test.yml").read_text()
    assert "github.event_name == 'push'" not in text
    assert "\n  push:" not in text
    block = _job_block(text, "test-no-api-shard")
    assert block.count("github.event_name != 'pull_request' && 'SLOW=true'") == 2
