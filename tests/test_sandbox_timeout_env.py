"""A malformed or empty GPTME_SANDBOX_TIMEOUT must not break SandboxConfig.from_env()."""

import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import pytest

from gptme.sandbox import SandboxConfig, sandbox_exec_python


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


@pytest.mark.parametrize("backend", ["docker", "wasmtime"])
@pytest.mark.parametrize(
    "value",
    [
        "2147484",
        "999999999",
        "1" + "0" * 400,
        # Longer than sys.get_int_max_str_digits() (4300): int() raises
        # ValueError here, but the value is unambiguously oversized.
        "9" * 5000,
    ],
)
def test_oversized_sandbox_timeout_clamps(
    monkeypatch: pytest.MonkeyPatch, backend: str, value: str
) -> None:
    monkeypatch.setenv("GPTME_SANDBOX", backend)
    monkeypatch.setenv("GPTME_SANDBOX_TIMEOUT", value)
    assert SandboxConfig.from_env().timeout == 2_147_483


@pytest.mark.parametrize("backend", ["docker", "wasmtime"])
@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("00000030", 30),
        ("00000007", 7),
        ("00000000", 30),
        ("+00000030", 30),
        ("0" * 5000 + "7", 7),
        ("+" + "0" * 5000 + "7", 7),
        ("²" * 8, 30),
        ("+" + "9" * 5000, 2_147_483),
    ],
)
def test_padded_and_nondecimal_timeout_values(
    monkeypatch: pytest.MonkeyPatch, backend: str, value: str, expected: int
) -> None:
    monkeypatch.setenv("GPTME_SANDBOX", backend)
    monkeypatch.setenv("GPTME_SANDBOX_TIMEOUT", value)
    assert SandboxConfig.from_env().timeout == expected


@pytest.mark.parametrize("backend", ["docker", "wasmtime"])
def test_largest_poll_safe_timeout_is_used(
    monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    monkeypatch.setenv("GPTME_SANDBOX", backend)
    monkeypatch.setenv("GPTME_SANDBOX_TIMEOUT", "2147483")
    assert SandboxConfig.from_env().timeout == 2_147_483


@pytest.mark.slow
def test_large_env_timeout_does_not_break_python_execution(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("GPTME_SANDBOX", "docker")
    monkeypatch.setenv("GPTME_SANDBOX_TIMEOUT", "999999999")
    config = SandboxConfig.from_env(workspace=tmp_path)
    real_popen = subprocess.Popen

    # Replace only Docker startup: retain real pipes and communicate() so the
    # environment value reaches CPython's polling timeout conversion.
    with ExitStack() as processes:

        def start_local_python(cmd: list[str], **kwargs: Any) -> subprocess.Popen[str]:
            assert cmd[:2] == ["docker", "run"]
            return processes.enter_context(
                real_popen(
                    [
                        sys.executable,
                        "-c",
                        "import time; time.sleep(0.05); print('ok')",
                    ],
                    **kwargs,
                )
            )

        monkeypatch.setattr("gptme.sandbox.subprocess.Popen", start_local_python)
        assert sandbox_exec_python(config, "print('ok')") == ("ok\n", "", 0)


@pytest.mark.parametrize(
    ("value", "backend"),
    [("", "none"), ("  ", "none"), (" docker ", "docker"), ("BWRAP\n", "bwrap")],
)
def test_sandbox_backend_parses_like_the_enabled_check(monkeypatch, value, backend):
    from gptme.sandbox import sandbox_enabled_from_env

    monkeypatch.setenv("GPTME_SANDBOX", value)
    config = SandboxConfig.from_env()  # raised ValueError for these values
    assert config.backend == backend
    assert sandbox_enabled_from_env() == (backend != "none")
