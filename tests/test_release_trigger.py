"""Exercise the release workflow's artifact-build trigger with a fake gh."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/release.yml"


@pytest.mark.skipif(not shutil.which("bash"), reason="needs bash")
@pytest.mark.parametrize(
    ("build", "tauri", "expected", "diagnostic"),
    [
        ("url", "url", 0, ""),
        ("fail", "url", 1, "Failed to trigger build.yml"),
        ("url", "silent", 1, "tauri.yml was dispatched but no run URL"),
    ],
)
def test_trigger_uses_returned_run_url(
    tmp_path: Path, build: str, tauri: str, expected: int, diagnostic: str
) -> None:
    steps = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]["publish"][
        "steps"
    ]
    script = next(s["run"] for s in steps if s.get("name") == "Trigger artifact builds")
    # `gh run list` never shows the new run, as in the v0.39.0 release.
    gh = tmp_path / "gh"
    gh.write_text(
        """#!/bin/bash
echo "$*" >> "$GH_LOG"
[ "$1 $2" = "workflow run" ] || { echo "[]"; exit 0; }
case "$3" in build.yml) mode=$BUILD ;; *) mode=$TAURI ;; esac
[ "$mode" = fail ] && exit 1
[ "$mode" = url ] && echo "https://github.com/gptme/gptme/actions/runs/123"
exit 0
""",
        encoding="utf-8",
    )
    gh.chmod(0o755)
    log = tmp_path / "gh.log"
    result = subprocess.run(
        ["bash", "-e", "-c", script],
        env={
            **os.environ,
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "GH_LOG": str(log),
            "TAG": "v1.2.3",
            "BUILD": build,
            "TAURI": tauri,
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == expected, result.stdout + result.stderr
    assert diagnostic in result.stdout
    # A failed first dispatch must not stop the second.
    assert "workflow run tauri.yml -f tag=v1.2.3" in log.read_text(encoding="utf-8")
