"""A dead Anthropic key must not switch off requires_api tests for other models.

CI job ``test-api`` ran 17 real-model tests for months as "17 skipped" because
tests/conftest.py asked Anthropic directly whenever ANTHROPIC_API_KEY was set,
also for ``openai/...`` and ``openrouter/anthropic/...`` models that never use it.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from conftest import _check_anthropic_quota_exhausted

ROOT = Path(__file__).resolve().parent.parent


def _matrix_models() -> list[str]:
    workflow = yaml.safe_load((ROOT / ".github/workflows/test.yml").read_text())
    job = workflow["jobs"]["test-api"]
    return [entry["model"] for entry in job["strategy"]["matrix"]["include"]]


@pytest.mark.parametrize(
    "model",
    [
        *_matrix_models(),
        "openrouter/anthropic/claude-haiku-5.5",
        "gpt-6-luna",
        "gpt-4o",
        "o3",
        "openai",
    ],
)
def test_dead_anthropic_key_does_not_skip_other_providers(
    model: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With a key set, a non-Anthropic MODEL must return before any network call."""
    import anthropic

    probed = []

    def _no_network(*_args, **_kwargs):
        import httpx2 as httpx

        probed.append(True)
        raise anthropic.AuthenticationError(
            "invalid API key",
            response=httpx.Response(
                401,
                request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"),
            ),
            body=None,
        )

    monkeypatch.setattr(anthropic, "Anthropic", _no_network)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-dead")
    monkeypatch.setenv("MODEL", model)
    assert _check_anthropic_quota_exhausted() is False
    assert not probed, "asked Anthropic although MODEL does not use it"


@pytest.mark.parametrize(
    "model", ["anthropic/claude-haiku-5-5", "claude-haiku-5-5", "anthropic", ""]
)
def test_direct_anthropic_model_still_probes(
    model: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import anthropic

    probed = []

    def _probe(*_args, **_kwargs):
        probed.append(True)
        raise RuntimeError("stop after the probe")

    monkeypatch.setattr(anthropic, "Anthropic", _probe)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-dead")
    monkeypatch.setenv("MODEL", model)
    assert _check_anthropic_quota_exhausted() is False
    assert probed


def test_luna_default_tool_format() -> None:
    from gptme.llm.models import get_model

    assert get_model("openai/gpt-6-luna").default_tool_format == "tool"


@pytest.mark.slow
@pytest.mark.parametrize("has_marker", [False, True])
def test_make_test_api_never_falls_back_to_cwd(
    tmp_path: Path, has_marker: bool
) -> None:
    """Run the workflow's actual make target against a small source tree."""
    (tmp_path / "Makefile").write_text((ROOT / "Makefile").read_text())
    for directory in ("gptme", "tests", "scripts", "bin"):
        (tmp_path / directory).mkdir()
    # This file must never be collected, even when the file search is empty.
    (tmp_path / "test_unrelated.py").write_text("raise RuntimeError('collected cwd')\n")
    (tmp_path / "tests/test_ sample.py").write_text(
        "import pytest\n@pytest.mark.requires_api\ndef test_api(): pass\n"
        "def test_not_api(): raise AssertionError('unmarked test ran')\n"
        if has_marker
        else "def test_unit(): pass\n"
    )
    # A textual false positive may be collected, but -m must deselect its tests.
    if has_marker:
        (tmp_path / "tests/test_comment.py").write_text(
            "# requires_api is mentioned only in a comment\n"
            "def test_unit(): raise AssertionError('comment-only test ran')\n"
        )
    uv = tmp_path / "bin/uv"
    uv.write_text(f'#!/bin/sh\nshift\nexec "{sys.executable}" -m "$@"\n')
    uv.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"}
    env.pop("PYTEST_ADDOPTS", None)
    result = subprocess.run(
        ["make", "test-api"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    output = result.stdout + result.stderr
    assert "collected cwd" not in output, output
    if has_marker:
        assert result.returncode == 0, output
        assert "1 passed, 2 deselected" in output
    else:
        assert result.returncode != 0
        assert "No test files containing requires_api" in output
        assert not (tmp_path / "junit.xml").exists()


@pytest.mark.slow
@pytest.mark.parametrize(
    ("report", "message", "exit_code"),
    [
        (None, "API test report junit.xml is missing", 1),
        (
            '<testsuites><testsuite tests="2" skipped="2"/></testsuites>',
            "No requires_api test ran",
            1,
        ),
        ('<testsuite tests="2" skipped="1"/>', "2 collected, 1 skipped", 0),
    ],
)
def test_workflow_api_report_guard(
    tmp_path: Path, report: str | None, message: str, exit_code: int
) -> None:
    """Execute the workflow run block, rather than a copy of its XML logic."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/test.yml").read_text())
    step = next(
        s
        for s in workflow["jobs"]["test-api"]["steps"]
        if s.get("name") == "Fail if no API test ran"
    )
    if report is not None:
        (tmp_path / "junit.xml").write_text(report)
    result = subprocess.run(
        ["bash", "-e", "-c", step["run"]],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == exit_code
    assert message in result.stdout + result.stderr
    assert "Traceback" not in result.stderr
