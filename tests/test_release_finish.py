"""A stable release becomes "latest" only when its files are there.

Exercises scripts/release_finish.py with a fake `gh`, and checks the workflow
wiring around it.
"""

import importlib.util
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "release_finish_under_test", ROOT / "scripts/release_finish.py"
)
assert _spec and _spec.loader
rf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rf)

TAG = "v0.40.2"
FULL = [
    "gptme_0.40.2_amd64.AppImage",
    "gptme_0.40.2_amd64.AppImage.sig",
    "gptme_0.40.2_amd64.deb",
    "gptme_0.40.2_x64-setup.exe",
    "gptme_0.40.2_aarch64.dmg",
    "gptme_0.40.2_aarch64.app.tar.gz",
    "gptme_0.40.2_universal.apk",
    "gptme_acp-0.40.2-py3-none-any.whl",
    "latest.json",
]
MANIFEST_ALL: dict[str, dict[str, dict]] = {
    "platforms": {
        "linux-x86_64": {},
        "windows-x86_64": {},
        "darwin-aarch64": {},
    }
}


def without(*parts: str) -> list[str]:
    return [n for n in FULL if not any(p in n for p in parts)]


def test_complete_release_has_nothing_missing() -> None:
    assert rf.missing_files(set(FULL), MANIFEST_ALL) == {}


def test_macos_missing_names_the_mac_files() -> None:
    manifest: dict[str, dict[str, dict]] = {
        "platforms": {"linux-x86_64": {}, "windows-x86_64": {}}
    }
    miss = rf.missing_files(set(without("aarch64")), manifest)
    assert list(miss) == ["macOS"]
    assert "gptme_*_aarch64.dmg" in miss["macOS"]
    assert "latest.json: darwin-aarch64" in miss["macOS"]


def test_latest_json_without_windows() -> None:
    manifest: dict[str, dict[str, dict]] = {
        "platforms": {"linux-x86_64": {}, "darwin-aarch64": {}}
    }
    assert rf.missing_files(set(FULL), manifest) == {
        "Windows": ["latest.json: windows-x86_64"]
    }


def test_no_latest_json_at_all_is_missing_for_every_desktop_system() -> None:
    miss = rf.missing_files(set(without("latest.json")), None)
    assert set(miss) == {"Linux", "Windows", "macOS"}


def test_android_is_in_the_list() -> None:
    assert list(rf.missing_files(set(without("apk")), MANIFEST_ALL)) == ["Android"]


def test_dev_release_names_match_whatever_version_they_carry() -> None:
    # The desktop app is 0.39.1-dev.1, the Android build 0.39.1.dev1.
    names = {
        "gptme_0.39.1-dev.1_amd64.AppImage",
        "gptme_0.39.1-dev.1_amd64.deb",
        "gptme_0.39.1-dev.1_x64-setup.exe",
        "gptme_0.39.1-dev.1_aarch64.dmg",
        "gptme_0.39.1-dev.1_aarch64.app.tar.gz",
        "gptme_0.39.1.dev1_universal.apk",
        "latest.json",
    }
    assert rf.missing_files(names, MANIFEST_ALL) == {}


def test_an_older_release_is_not_made_latest_over_a_newer_one() -> None:
    assert rf.newer_stable_is_latest("v0.40.1", "v0.40.2")
    assert not rf.newer_stable_is_latest("v0.40.2", "v0.40.1")
    assert not rf.newer_stable_is_latest("v0.40.2", None)
    assert not rf.newer_stable_is_latest("v0.40.2", "v0.40.2")


class FakeGh:
    """gh, with a release whose files come and go as the test says."""

    def __init__(
        self,
        names: list[str],
        *,
        age_hours: float = 1.0,
        commit_older_by_hours: float = 0.0,
        published: bool = True,
        prerelease: bool = False,
        latest: str | None = "v0.40.1",
        manifest: dict | None = None,
    ) -> None:
        self.names = names
        self.age_hours = age_hours
        # createdAt is the date of the tagged commit, which can be older
        self.commit_older_by_hours = commit_older_by_hours
        self.published = published
        self.prerelease = prerelease
        self.latest = latest
        self.manifest = MANIFEST_ALL if manifest is None else manifest
        self.calls: list[tuple[str, ...]] = []
        self.issues: list[str] = []
        self.comments: list[str] = []
        self.bodies: list[str] = []
        # gh calls that fail this many times before they work: (prefix) -> count
        self.flaky: dict[tuple[str, ...], int] = {}
        self.flaky_error = "HTTP 502: Bad Gateway"

    def __call__(self, *args: str, check: bool = True) -> str:
        self.calls.append(args)
        for prefix, left in self.flaky.items():
            if args[: len(prefix)] == prefix and left:
                self.flaky[prefix] = left - 1
                raise RuntimeError(f"gh {' '.join(args)}: {self.flaky_error}")
        if args[:2] == ("release", "view") and len(args) > 3 and args[2] == TAG:
            now = datetime.now(timezone.utc)
            published = now - timedelta(hours=self.age_hours)
            created = published - timedelta(hours=self.commit_older_by_hours)
            return json.dumps(
                {
                    "assets": [{"name": n} for n in self.names],
                    "isPrerelease": self.prerelease,
                    "isDraft": False,
                    "createdAt": created.isoformat().replace("+00:00", "Z"),
                    "publishedAt": (
                        published.isoformat().replace("+00:00", "Z")
                        if self.published
                        else ""
                    ),
                }
            )
        if args[:2] == ("release", "view"):
            if self.latest is None:
                raise RuntimeError("release not found")
            return json.dumps({"tagName": self.latest})
        if args[:2] == ("release", "download"):
            return json.dumps(self.manifest)
        if args[:2] == ("release", "edit"):
            self.latest = args[2]
            return ""
        if args[:2] == ("issue", "list"):
            return json.dumps(
                [{"number": i + 1, "title": t} for i, t in enumerate(self.issues)]
            )
        if args[:2] == ("issue", "comment"):
            self.comments.append(args[2])
            return ""
        if args[:2] == ("issue", "create"):
            self.issues.append(args[args.index("--title") + 1])
            self.bodies.append(args[args.index("--body") + 1])
            return ""
        if args[:2] == ("workflow", "run"):
            return "https://github.com/gptme/gptme/actions/runs/1\n"
        raise AssertionError(f"unexpected gh call: {args}")

    def ran(self, *prefix: str) -> list[tuple[str, ...]]:
        return [c for c in self.calls if c[: len(prefix)] == prefix]


def test_complete_release_becomes_latest() -> None:
    gh = FakeGh(FULL)
    assert rf.finish(TAG, gh=gh, checks_passed=True) == 0
    assert gh.latest == TAG
    assert not gh.ran("workflow", "run")


def test_incomplete_release_is_not_latest_and_a_mac_job_is_started_again() -> None:
    gh = FakeGh(without("aarch64"), manifest={"platforms": {"linux-x86_64": {}}})
    assert rf.finish(TAG, gh=gh, checks_passed=True, wait=False) == 0
    assert gh.latest == "v0.40.1"
    (run,) = gh.ran("workflow", "run")
    assert "macos_only=true" in run
    assert "macos_attempt=1" in run
    assert "--ref" in run and run[run.index("--ref") + 1] == "master"


def test_the_retry_stops_after_five_attempts() -> None:
    gh = FakeGh(without("aarch64"))
    assert rf.finish(TAG, gh=gh, checks_passed=True, wait=False, attempt=5) == 0
    assert not gh.ran("workflow", "run")


def test_no_retry_when_the_checks_failed() -> None:
    gh = FakeGh(without("aarch64"))
    assert rf.finish(TAG, gh=gh, checks_passed=False, wait=False) == 1
    assert not gh.ran("workflow", "run")


def test_no_retry_for_a_missing_windows_file() -> None:
    gh = FakeGh(without("x64-setup"))
    assert rf.finish(TAG, gh=gh, checks_passed=True, wait=False) == 0
    assert not gh.ran("workflow", "run")


def test_the_run_waits_for_the_mac_and_then_marks_latest() -> None:
    gh = FakeGh(without("aarch64"))
    sleeps: list[float] = []

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        gh.names = FULL  # the recovery run uploaded the Mac files

    assert rf.finish(TAG, gh=gh, checks_passed=True, sleep=sleep) == 0
    assert sleeps == [300.0]
    assert gh.latest == TAG
    assert not gh.issues


def test_after_three_hours_the_release_is_latest_without_the_mac_and_a_person_hears() -> (
    None
):
    gh = FakeGh(
        without("aarch64"),
        age_hours=2.99,
        manifest={"platforms": {"linux-x86_64": {}, "windows-x86_64": {}}},
    )

    def sleep(seconds: float) -> None:
        gh.age_hours = 3.1

    assert rf.finish(TAG, gh=gh, checks_passed=True, sleep=sleep) == 1
    assert gh.latest == TAG
    assert len(gh.issues) == 1
    assert TAG in gh.issues[0]


def test_a_tag_on_an_old_commit_still_gets_the_whole_wait() -> None:
    """createdAt is the tagged commit's date: here a day older than the release,
    which was published 1 h ago. Counting from createdAt would give up at once."""
    gh = FakeGh(without("aarch64"), age_hours=1.0, commit_older_by_hours=24.0)
    sleeps: list[float] = []

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        gh.names = FULL

    assert rf.finish(TAG, gh=gh, checks_passed=True, sleep=sleep) == 0
    assert sleeps and gh.latest == TAG
    assert not gh.issues


def test_without_a_publish_date_the_age_comes_from_createdat() -> None:
    gh = FakeGh(without("aarch64"), age_hours=3.5, published=False)
    # Asked directly: finish() also returns 1 with an issue if the date is unreadable.
    assert rf.snapshot(TAG, gh).age == pytest.approx(3.5, abs=0.01)


def test_red_lint_or_test_leaves_the_release_alone_and_says_so() -> None:
    """No installers will come: the job neither waits nor promotes, but the
    release was created not-latest, so a person must hear it stays that way."""
    gh = FakeGh([], age_hours=0.1, manifest={})
    assert rf.finish(TAG, gh=gh, checks_passed=False) == 1
    assert gh.latest == "v0.40.1"
    assert not gh.ran("workflow", "run")
    assert gh.issues == [f"Release {TAG} is not latest: lint or test failed"]
    assert "lint or test failed" in gh.bodies[0]


def test_red_lint_or_test_on_a_prerelease_opens_no_issue() -> None:
    gh = FakeGh([], age_hours=0.1, manifest={}, prerelease=True)
    assert rf.finish(TAG, gh=gh, checks_passed=False) == 0
    assert not gh.issues


def test_a_crash_in_the_job_opens_an_issue_instead_of_a_bare_traceback() -> None:
    gh = FakeGh(FULL)

    def boom(*args: str, check: bool = True) -> str:
        if args[:2] == ("release", "download"):
            raise TypeError("manifest is not a mapping")
        return gh(*args, check=check)

    assert rf.finish(TAG, gh=boom, checks_passed=True) == 1
    assert gh.issues == [f"Release {TAG} is not latest: the release job crashed"]


def test_a_release_with_no_installers_is_not_made_latest_after_three_hours() -> None:
    """latest.json is what the updater reads: without it, latest would break it."""
    gh = FakeGh(["gptme-0.40.2.tar.gz"], age_hours=3.5, manifest={})
    assert rf.finish(TAG, gh=gh, checks_passed=True) == 1
    assert gh.latest == "v0.40.1"
    assert not gh.ran("release", "edit")
    assert "is not latest" in gh.issues[0]


def test_an_open_issue_is_not_opened_twice() -> None:
    gh = FakeGh(without("aarch64"), age_hours=3.5)
    gh.issues.append(f"Release {TAG} was made latest without all of its files")
    assert rf.finish(TAG, gh=gh, checks_passed=True) == 1
    assert len(gh.issues) == 1
    assert not gh.comments  # same outcome as the open issue: nothing to add


def test_a_rerun_with_a_new_outcome_comments_on_the_issue_instead_of_a_second() -> None:
    """First run: no latest.json, not promoted. Rerun: latest.json there, still no Mac."""
    gh = FakeGh(without("aarch64"), age_hours=3.5)
    gh.issues.append(f"Release {TAG} is not latest: its files are missing")
    assert rf.finish(TAG, gh=gh, checks_passed=True) == 1
    assert gh.latest == TAG  # this time promoted, so the old title is wrong
    assert len(gh.issues) == 1
    assert gh.comments == ["1"]


def test_an_issue_of_a_longer_tag_does_not_count_as_this_tags_issue() -> None:
    gh = FakeGh(without("aarch64"), age_hours=3.5)
    gh.issues.append("Release v0.40.20 is not latest: its files are missing")
    assert rf.finish(TAG, gh=gh, checks_passed=True) == 1
    assert len(gh.issues) == 2 and not gh.comments


def test_a_recovery_run_does_not_wait_or_give_up() -> None:
    gh = FakeGh(without("aarch64"), age_hours=5)
    assert rf.finish(TAG, gh=gh, checks_passed=True, wait=False, attempt=2) == 0
    assert gh.latest == "v0.40.1"
    assert not gh.issues


def test_a_prerelease_is_never_made_latest_and_not_waited_for() -> None:
    gh = FakeGh(FULL, prerelease=True)
    assert rf.finish(TAG, gh=gh, checks_passed=True) == 0
    assert not gh.ran("release", "edit")
    gh = FakeGh(without("aarch64"), prerelease=True)
    assert rf.finish(TAG, gh=gh, checks_passed=True) == 0
    assert not gh.issues


def test_a_recovery_of_an_old_release_does_not_take_latest_from_a_newer_one() -> None:
    gh = FakeGh(FULL, latest="v0.41.0")
    assert rf.finish(TAG, gh=gh, wait=False) == 0
    assert gh.latest == "v0.41.0"


def test_one_api_error_does_not_end_the_three_hour_wait() -> None:
    """gh fails once in the middle of the wait; the files then arrive."""
    gh = FakeGh(without("aarch64"))
    gh.flaky[("release", "view", TAG)] = 0
    ticks: list[float] = []

    def sleep(seconds: float) -> None:
        ticks.append(seconds)
        if len(ticks) == 1:
            gh.flaky[("release", "view", TAG)] = 1  # the next poll fails
        else:
            gh.names = FULL

    assert rf.finish(TAG, gh=gh, checks_passed=True, sleep=sleep) == 0
    assert len(ticks) == 2
    assert gh.latest == TAG
    assert not gh.issues


def test_api_errors_through_the_deadline_still_end_in_a_give_up_and_an_issue() -> None:
    gh = FakeGh(without("aarch64"), age_hours=2.9)
    seen = {"n": 0}

    def sleep(seconds: float) -> None:
        seen["n"] += 1
        gh.flaky[("release", "view", TAG)] = 99  # every poll fails from here on

    assert rf.finish(TAG, gh=gh, checks_passed=True, sleep=sleep, poll_seconds=900) == 1
    assert seen["n"] <= 2  # the age advances even when a poll fails
    assert len(gh.issues) == 1


def test_an_unreadable_release_at_the_start_opens_an_issue_and_fails() -> None:
    gh = FakeGh(FULL)
    gh.flaky[("release", "view", TAG)] = 99
    assert rf.finish(TAG, gh=gh, checks_passed=True, sleep=lambda s: None) == 1
    assert not gh.ran("release", "edit")
    assert "could not read" in gh.issues[0]


def test_a_failed_latest_lookup_does_not_let_an_older_release_take_latest() -> None:
    """The recovery of v0.40.2 while v0.41.0 is latest, and the lookup keeps failing."""
    gh = FakeGh(FULL, latest="v0.41.0")
    gh.flaky[("release", "view", "--json")] = 99
    assert rf.finish(TAG, gh=gh, wait=False, sleep=lambda s: None) == 1
    assert not gh.ran("release", "edit")
    assert gh.latest == "v0.41.0"
    assert "could not mark it" in gh.issues[0]


def test_a_latest_lookup_that_fails_once_is_asked_again() -> None:
    gh = FakeGh(FULL, latest="v0.41.0")
    gh.flaky[("release", "view", "--json")] = 1
    assert rf.finish(TAG, gh=gh, wait=False, sleep=lambda s: None) == 0
    assert gh.latest == "v0.41.0"  # still the newer one: the retry read it


def test_a_repository_without_any_latest_release_takes_this_one() -> None:
    gh = FakeGh(FULL, latest=None)
    assert rf.finish(TAG, gh=gh, wait=False) == 0
    assert gh.latest == TAG


def test_a_failed_manifest_download_is_not_read_as_no_manifest() -> None:
    """A 502 on latest.json must not make a good release look unusable."""
    gh = FakeGh(without("aarch64"), age_hours=3.5)
    gh.flaky[("release", "download")] = 99
    # Every poll fails to read the manifest: the run ends as unreadable (issue,
    # nothing promoted by a wrong "latest.json names no desktop system" verdict).
    assert rf.finish(TAG, gh=gh, checks_passed=True, sleep=lambda s: None) == 1
    assert not gh.ran("release", "edit")
    assert "could not read" in gh.issues[0]
    assert "names no desktop system" not in gh.issues[0]


def test_a_failed_poll_counts_the_time_it_really_took(monkeypatch) -> None:
    """Each failed poll took sleep + a 120 s timeout, not just the sleep."""
    gh = FakeGh(without("aarch64"), age_hours=0.0)
    gh.flaky[("release", "view", TAG)] = 0
    clock = {"t": 0.0}
    monkeypatch.setattr(rf.time, "monotonic", lambda: clock["t"])
    polls = {"n": 0}

    def sleep(seconds: float) -> None:
        polls["n"] += 1
        clock["t"] += seconds
        gh.flaky[("release", "view", TAG)] = 99
        if polls["n"] > 1:
            clock["t"] += 120  # the failed call before it raised

    # The first sleep is followed by a failed read with no timeout, later ones
    # take 120 s more: the deadline is reached in fewer polls than 3 h / 300 s.
    monkeypatch.setattr(rf.time, "monotonic", lambda: clock["t"])
    assert rf.finish(TAG, gh=gh, checks_passed=True, sleep=sleep) == 1
    assert polls["n"] < 36


def test_files_that_arrived_during_failed_polls_are_found_by_the_last_reading() -> None:
    """Mac files land, then the last poll hits a 502: the release is complete."""
    gh = FakeGh(without("aarch64"), age_hours=2.9)

    def sleep(seconds: float) -> None:
        gh.names = FULL
        gh.flaky[("release", "view", TAG)] = 1  # the next read fails

    assert rf.finish(TAG, gh=gh, checks_passed=True, sleep=sleep, poll_seconds=900) == 0
    assert gh.latest == TAG
    assert not gh.issues


def test_the_issue_does_not_claim_latest_when_a_newer_release_was_left_alone() -> None:
    gh = FakeGh(without("aarch64"), age_hours=3.5, latest="v0.41.0")
    assert rf.finish(TAG, gh=gh, checks_passed=True) == 1
    assert gh.latest == "v0.41.0"
    assert "was made latest" not in gh.issues[0]
    assert gh.ran("issue", "create")


def test_a_failed_promotion_reports_the_reading_it_was_decided_on() -> None:
    """The Mac files arrive, then gh keeps failing to edit: nothing is missing."""
    gh = FakeGh(without("aarch64"), age_hours=1.0)

    def sleep(seconds: float) -> None:
        gh.names = FULL
        gh.flaky[("release", "edit")] = 99

    assert rf.finish(TAG, gh=gh, checks_passed=True, sleep=sleep) == 1
    body = gh.bodies[0]
    assert "Missing" not in body
    assert "aarch64" not in body
    assert "stayed incomplete" not in body
    assert f"{TAG} is complete" in body


def test_an_unreadable_release_does_not_claim_it_waited_or_lacks_files() -> None:
    gh = FakeGh(FULL)
    gh.flaky[("release", "view", TAG)] = 99
    assert rf.finish(TAG, gh=gh, checks_passed=True, sleep=lambda s: None) == 1
    body = gh.bodies[0]
    assert "wait limit" not in body
    assert "Missing" not in body
    assert "could not be checked" in body


def test_a_gh_timeout_is_a_runtime_error_not_a_crash(monkeypatch) -> None:
    import subprocess

    def boom(*a, **k):
        raise subprocess.TimeoutExpired(cmd="gh", timeout=120)

    monkeypatch.setattr(rf.subprocess, "run", boom)
    with pytest.raises(RuntimeError, match="timed out"):
        rf.run_gh("release", "view")


WORKFLOW = yaml.safe_load((ROOT / ".github/workflows/tauri.yml").read_text())


def test_finish_release_comes_after_every_upload_job() -> None:
    job = WORKFLOW["jobs"]["finish-release"]
    assert set(job["needs"]) >= {"release", "release-android", "lint", "test"}
    env = job["steps"][-1]["env"]
    assert "needs.lint.result == 'success'" in env["CHECKS_PASSED"]
    assert "needs.test.result == 'success'" in env["CHECKS_PASSED"]
    assert "!cancelled()" in job["if"]
    assert job["permissions"] == {
        "contents": "write",
        "actions": "write",
        "issues": "write",
    }
    # The job waits up to three hours: its limit must be longer.
    assert job["timeout-minutes"] > 3 * 60


def test_the_recovery_run_can_carry_its_attempt_count() -> None:
    inputs = WORKFLOW[True]["workflow_dispatch"]["inputs"]
    assert inputs["macos_attempt"]["default"] == 0


def test_a_stable_release_is_created_as_not_latest() -> None:
    script = (ROOT / "scripts/publish_release.sh").read_text()
    assert 'PRERELEASE_FLAG="--latest=false"' in script
    # All three `gh release create` calls take the flag.
    assert script.count("$PRERELEASE_FLAG") >= 3


@pytest.mark.parametrize("path", ["scripts/release_finish.py"])
def test_the_script_has_no_third_party_imports(path: str) -> None:
    """It runs on a bare runner with only python3."""
    text = (ROOT / path).read_text()
    assert "import yaml" not in text and "import requests" not in text
