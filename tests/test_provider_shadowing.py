"""Custom provider name collisions warn without loading the inference stack."""

import logging
import subprocess
import sys

import pytest

from gptme.config.user import _parse_providers
from gptme.llm.models import PROVIDERS


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("name", PROVIDERS)
def test_builtin_provider_name_warns(
    caplog: pytest.LogCaptureFixture, name: str, strict: bool
) -> None:
    entries = [
        {"name": name, "base_url": "http://localhost:9991/v1"},
        {"name": "my-gateway", "base_url": "http://localhost:9991/v1"},
    ]
    with caplog.at_level(logging.WARNING, logger="gptme.config.user"):
        parsed = _parse_providers(entries, strict=strict)
    assert [p.name for p in parsed] == [name, "my-gateway"]
    assert [p.base_url for p in parsed] == [entry["base_url"] for entry in entries]
    warnings = [r.getMessage() for r in caplog.records if r.name == "gptme.config.user"]
    assert len(warnings) == 1
    assert repr(name) in warnings[0]
    assert "built-in" in warnings[0]
    assert "different name" in warnings[0]


def test_distinct_provider_name_is_quiet(caplog: pytest.LogCaptureFixture) -> None:
    parsed = _parse_providers(
        [{"name": "my-gateway", "base_url": "http://localhost:9991/v1"}], strict=False
    )
    assert len(parsed) == 1
    assert not caplog.records


@pytest.mark.slow
def test_provider_warning_does_not_import_llm() -> None:
    # A fresh interpreter is essential: the test process already imported models.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from gptme.config.user import _parse_providers; "
            "_parse_providers([{'name': 'groq', 'base_url': 'http://localhost/v1'}], strict=False); "
            "assert 'gptme.llm' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "built-in" in result.stderr
