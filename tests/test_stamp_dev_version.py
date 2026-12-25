"""Non-release builds get the dev version of their commit, not master's stale one."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/stamp_dev_version.sh"
WORKFLOW = ROOT / ".github/workflows/build.yml"

pytestmark = pytest.mark.skipif(
    shutil.which("bash") is None or os.name == "nt", reason="needs bash"
)


def git(repo: Path, *args: str, date: str | None = None) -> str:
    env = dict(os.environ)
    if date:
        env["GIT_AUTHOR_DATE"] = env["GIT_COMMITTER_DATE"] = date
    return subprocess.check_output(
        ["git", "-C", str(repo), *args], text=True, env=env
    ).strip()


def commit(repo: Path, name: str, date: str = "2026-12-07T10:00:00Z") -> None:
    (repo / name).write_text(name)
    git(repo, "add", name)
    git(repo, "commit", "-m", name, date=date)


def set_version(repo: Path, version: str) -> None:
    (repo / "pyproject.toml").write_text(
        f'[project]\nname = "gptme"\nversion = "{version}"\n'
    )
    git(repo, "add", "pyproject.toml")


LOCK = """version = 1

[[package]]
name = "gitpython"
version = "3.1.45"

[[package]]
name = "gptme"
version = "0.35.1"
source = { editable = "." }

[[package]]
name = "gptme-rag"
version = "0.35.1"
"""


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """master stuck at 0.35.1 while releases are tagged on bump commits off it,
    as publish_release.sh does (tag pushed, bump commit never merged)."""
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", "-b", "master", str(repo)], check=True)
    git(repo, "config", "core.hooksPath", "/dev/null")
    git(repo, "config", "commit.gpgsign", "false")
    git(repo, "config", "tag.gpgsign", "false")
    git(repo, "config", "user.name", "Release Test")
    git(repo, "config", "user.email", "release@example.test")
    (repo / "scripts").mkdir()
    shutil.copy(SCRIPT, repo / "scripts" / SCRIPT.name)
    git(repo, "add", "scripts")
    (repo / "uv.lock").write_text(LOCK)
    git(repo, "add", "uv.lock")
    set_version(repo, "0.35.1")
    git(repo, "commit", "-m", "initial")
    git(repo, "tag", "v0.35.1")
    for version in ("0.39.0", "0.39.1.dev20261204"):
        git(repo, "switch", "-q", "--detach", "master")
        set_version(repo, version)
        git(repo, "commit", "-m", f"chore: bump version to {version}")
        git(repo, "tag", f"v{version}")
    git(repo, "switch", "-q", "master")
    # Late in the day UTC: the date must not follow the local timezone.
    commit(repo, "feature", date="2026-12-07T23:30:00Z")
    return repo


def stamp(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", "scripts/stamp_dev_version.sh", *args],
        cwd=repo,
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "TZ": "Pacific/Kiritimati"},  # UTC+14
    )


def pyproject_version(repo: Path) -> str:
    for line in (repo / "pyproject.toml").read_text().splitlines():
        if line.startswith("version = "):
            return line.split('"')[1]
    raise AssertionError("no version line")


def test_master_build_gets_dev_version_of_its_commit(repo: Path) -> None:
    sha = git(repo, "rev-parse", "--short=8", "HEAD")
    result = stamp(repo)
    assert result.returncode == 0, result.stderr
    expected = f"0.39.1.dev20261207+g{sha}"
    assert result.stdout.strip() == expected
    assert pyproject_version(repo) == expected
    # Only the root package entry of the lock follows, as `uv lock` would.
    assert (repo / "uv.lock").read_text() == LOCK.replace(
        'name = "gptme"\nversion = "0.35.1"', f'name = "gptme"\nversion = "{expected}"'
    )


def test_dry_run_leaves_pyproject_alone(repo: Path) -> None:
    result = stamp(repo, "--dry-run")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().startswith("0.39.1.dev20261207+g")
    assert pyproject_version(repo) == "0.35.1"
    assert (repo / "uv.lock").read_text() == LOCK


def test_release_tag_checkout_is_left_as_is(repo: Path) -> None:
    git(repo, "switch", "-q", "--detach", "v0.39.0")
    result = stamp(repo)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "0.39.0"
    assert pyproject_version(repo) == "0.39.0"


def test_without_release_tags_it_fails(repo: Path) -> None:
    for tag in git(repo, "tag").split():
        git(repo, "tag", "-d", tag)
    result = stamp(repo)
    assert result.returncode != 0
    assert "fetch the tags" in result.stderr
    assert pyproject_version(repo) == "0.35.1"


@pytest.mark.parametrize(
    "build_step",
    ["    - name: Set up Docker Buildx", "    - name: Install dependencies"],
)
def test_build_workflow_stamps_before_building(build_step: str) -> None:
    """The Docker and PyInstaller jobs stamp after checkout, before building."""
    workflow = WORKFLOW.read_text()
    target = workflow.index(build_step)
    checkout = workflow.rindex("- uses: actions/checkout@", 0, target)
    step = workflow[checkout:target]
    assert "./scripts/stamp_dev_version.sh" in step
    # Rebuilds of release tags (some predate the script) must not stamp.
    assert "if: inputs.tag == '' && !startsWith(github.ref, 'refs/tags/')" in step


def test_script_changes_trigger_both_build_jobs() -> None:
    filters = WORKFLOW.read_text().split("filters: |", 1)[1].split("\n  build-", 1)[0]
    packaging, docker = filters.split("docker:", 1)
    assert "'scripts/stamp_dev_version.sh'" in packaging
    assert "'scripts/stamp_dev_version.sh'" in docker
