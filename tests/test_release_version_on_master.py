"""Keep master's package version in step with the newest stable release notes.

Releases are published by tag only (master requires the merge queue), so the
version bump never reaches master on its own. The post-release docs PR carries
it. This test makes that PR fail without it (gptme/gptme#5761).
"""

import re
from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parents[1]


def _latest_release_notes() -> str:
    versions = [
        tuple(map(int, match.groups()))
        for path in (ROOT / "docs" / "releases").glob("v*.md")
        if (match := re.fullmatch(r"v(\d+)\.(\d+)\.(\d+)\.md", path.name))
    ]
    assert versions, "No stable release notes found"
    return ".".join(map(str, max(versions)))


def _project_version(path: Path) -> str:
    return tomllib.loads(path.read_text(encoding="utf-8"))["project"]["version"]


def _locked_version(name: str) -> str:
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    return next(p["version"] for p in lock["package"] if p["name"] == name)


def test_master_version_matches_latest_release_notes() -> None:
    latest = _latest_release_notes()
    found = {
        "pyproject.toml": _project_version(ROOT / "pyproject.toml"),
        "packages/gptme-acp/pyproject.toml": _project_version(
            ROOT / "packages" / "gptme-acp" / "pyproject.toml"
        ),
        "uv.lock (gptme)": _locked_version("gptme"),
    }
    stale = {where: v for where, v in found.items() if v != latest}
    assert not stale, (
        f"Newest stable release notes are v{latest}, but {stale}. "
        "Set the version in the release docs PR (see docs/contributing.rst)."
    )
