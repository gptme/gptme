"""Release builds must carry the release tag's version (desktop and Android)."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parent.parent
SCRIPT = ROOT / "tauri/scripts/set-version.py"
FILES = [
    "tauri/src-tauri/tauri.conf.json",
    "tauri/package.json",
    "tauri/src-tauri/Cargo.toml",
]


@pytest.mark.parametrize(
    ("tag", "expected"),
    [
        ("v0.39.0", "0.39.0"),
        ("v0.39.1.dev20261217", "0.39.1-dev.20261217"),
        ("v0.40.0rc1", "0.40.0-rc.1"),
    ],
)
def test_set_version_stamps_every_file(tmp_path: Path, tag: str, expected: str):
    for name in FILES:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / name, tmp_path / name)

    subprocess.run([sys.executable, str(SCRIPT), tag], cwd=tmp_path, check=True)

    for name in FILES[:2]:
        assert json.loads((tmp_path / name).read_text())["version"] == expected
    assert f'version = "{expected}"' in (tmp_path / FILES[2]).read_text()


@pytest.mark.parametrize(
    ("job", "build_step"),
    [
        ("release", "Build and publish release"),
        ("build-android", "Build Android APK + AAB"),
    ],
)
def test_release_jobs_stamp_version_before_building(job: str, build_step: str):
    """v0.39.0's APK shipped as 0.31.0 because only the desktop job did this."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/tauri.yml").read_text())
    steps = workflow["jobs"][job]["steps"]
    stamp = next(i for i, s in enumerate(steps) if "set-version.py" in s.get("run", ""))
    build = next(
        i for i, s in enumerate(steps) if s.get("name", "").startswith(build_step)
    )
    assert stamp < build
    # A release build that skips the stamp ships the stale version in git.
    assert steps[stamp].get("if") in (None, steps[build].get("if"))
