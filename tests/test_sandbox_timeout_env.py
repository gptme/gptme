"""A malformed or empty GPTME_SANDBOX_TIMEOUT must not break SandboxConfig.from_env()."""

import pytest

from gptme.sandbox import SandboxConfig


@pytest.mark.parametrize("backend", ["none", "docker", "wasmtime"])
@pytest.mark.parametrize("value", ["", "  ", "abc", "1.5", "0", "-5"])
def test_invalid_sandbox_timeout_falls_back(monkeypatch, backend, value):
    monkeypatch.setenv("GPTME_SANDBOX", backend)
    monkeypatch.setenv("GPTME_SANDBOX_TIMEOUT", value)
    assert SandboxConfig.from_env().timeout == 30


def test_valid_sandbox_timeout_is_used(monkeypatch):
    monkeypatch.setenv("GPTME_SANDBOX", "docker")
    monkeypatch.setenv("GPTME_SANDBOX_TIMEOUT", "7")
    assert SandboxConfig.from_env().timeout == 7
