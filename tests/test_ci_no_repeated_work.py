"""Work that CI jobs leave out must still be covered somewhere else."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def test_lint_runs_in_the_merge_queue_not_again_on_master() -> None:
    wf = yaml.safe_load((ROOT / ".github/workflows/lint.yml").read_text())
    triggers = wf[True]
    assert "push" not in triggers
    assert {"merge_group", "pull_request", "workflow_dispatch"} <= set(triggers)


def test_webui_build_runs_tsc_once() -> None:
    wf = yaml.safe_load((ROOT / ".github/workflows/webui.yml").read_text())
    steps = {s.get("name"): s.get("run", "") for s in wf["jobs"]["build"]["steps"]}
    assert steps["Type check"].strip() == "npm run typecheck"
    assert steps["Lint"].strip() == "npx eslint ."
    assert steps["Build"].strip() == "npx vite build"

    # The npm scripts must hold nothing else that these steps would miss.
    scripts = json.loads((ROOT / "webui/package.json").read_text())["scripts"]
    typecheck = scripts["typecheck"].strip()
    assert scripts["lint"].strip() == f"eslint . && {typecheck}"
    assert scripts["build"].strip() == f"{typecheck} && vite build"


def test_built_webui_is_cached_by_its_inputs_and_never_for_releases() -> None:
    wf = yaml.safe_load((ROOT / ".github/workflows/build.yml").read_text())
    steps = wf["jobs"]["build-pyinstaller"]["steps"]
    cache = next(s for s in steps if s.get("id") == "webui-dist-cache")
    assert cache["with"]["path"] == "webui/dist"
    assert "hashFiles('webui/**', 'media/chime.wav')" in cache["with"]["key"]
    assert "refs/tags/" in cache["if"]

    release_steps = wf["jobs"]["release-macos-server"]["steps"]
    assert not any(s.get("id") == "webui-dist-cache" for s in release_steps)
