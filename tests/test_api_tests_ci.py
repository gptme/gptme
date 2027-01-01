"""A dead Anthropic key must not switch off requires_api tests for other models.

CI job ``test-api`` ran 17 real-model tests for months as "17 skipped" because
tests/conftest.py asked Anthropic directly whenever ANTHROPIC_API_KEY was set,
also for ``openai/...`` and ``openrouter/anthropic/...`` models that never use it.
"""

from pathlib import Path

import pytest
import yaml

from tests.conftest import _check_anthropic_quota_exhausted

ROOT = Path(__file__).resolve().parent.parent


def _matrix_models() -> list[str]:
    workflow = yaml.safe_load((ROOT / ".github/workflows/test.yml").read_text())
    job = workflow["jobs"]["test-api"]
    return [entry["model"] for entry in job["strategy"]["matrix"]["include"]]


@pytest.mark.parametrize("model", _matrix_models())
def test_dead_anthropic_key_does_not_skip_other_providers(
    model: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With a key set, a non-Anthropic MODEL must return before any network call."""
    import anthropic

    probed = []

    def _no_network(*_args, **_kwargs):
        probed.append(True)
        raise RuntimeError("stop after the probe")

    monkeypatch.setattr(anthropic, "Anthropic", _no_network)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-dead")
    monkeypatch.setenv("MODEL", model)
    assert _check_anthropic_quota_exhausted() is False
    assert not probed, "asked Anthropic although MODEL does not use it"


def test_direct_anthropic_model_still_probes(monkeypatch: pytest.MonkeyPatch) -> None:
    import anthropic

    probed = []

    def _probe(*_args, **_kwargs):
        probed.append(True)
        raise RuntimeError("stop after the probe")

    monkeypatch.setattr(anthropic, "Anthropic", _probe)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-dead")
    monkeypatch.setenv("MODEL", "anthropic/claude-haiku-5-5")
    assert _check_anthropic_quota_exhausted() is False
    assert probed


def test_test_api_job_blanks_anthropic_key_and_is_not_on_prs() -> None:
    workflow = yaml.safe_load((ROOT / ".github/workflows/test.yml").read_text())
    job = workflow["jobs"]["test-api"]
    assert job["env"]["ANTHROPIC_API_KEY"] == ""
    assert "github.event_name == 'schedule'" in job["if"]
    assert "api-related" not in job["if"]
    assert "openrouter/anthropic/claude-haiku-5.5" in _matrix_models()
