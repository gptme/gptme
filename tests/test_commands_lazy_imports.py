"""Regression tests for lazy LLM/tool imports in gptme.commands."""

from __future__ import annotations

import subprocess
import sys
from unittest.mock import patch

import pytest


def _run_py(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    "module_name",
    [
        "gptme.commands",
        "gptme.commands.base",
        "gptme.commands.account",
        "gptme.commands.rag",
    ],
)
def test_importing_commands_does_not_eagerly_import_llm_or_tools(
    module_name: str,
) -> None:
    """Importing gptme.commands (or its submodules) must not pull in gptme.llm or gptme.tools."""
    proc = _run_py(
        f"import sys, {module_name}; "
        "loaded = [m for m in ('gptme.llm', 'gptme.tools') if m in sys.modules]; "
        "assert not loaded, f'eagerly loaded: {loaded}'"
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


@pytest.mark.parametrize(
    "order",
    [
        ("gptme.commands", "gptme.config", "gptme.llm", "gptme.chat"),
        ("gptme.config", "gptme.commands", "gptme.chat", "gptme.llm"),
        ("gptme.chat", "gptme.commands", "gptme.config", "gptme.llm"),
        ("gptme.llm", "gptme.config", "gptme.commands", "gptme.chat"),
    ],
)
def test_commands_config_llm_chat_import_orders_have_no_cycle(
    order: tuple[str, ...],
) -> None:
    """No config/llm/commands/chat import cycle, whichever module loads first."""
    code = "; ".join(f"import {m}" for m in order)
    proc = _run_py(code)
    assert proc.returncode == 0, f"order={order}: {proc.stderr}"


def test_commands_account_lazy_helpers() -> None:
    """account._get_available_providers and _set_default_model work with lazy imports."""
    from gptme.commands.account import _get_available_providers, _set_default_model

    with patch(
        "gptme.llm.list_available_providers",
        return_value=[("openai", "env"), ("anthropic", "credentials")],
    ):
        assert _get_available_providers() == [
            ("anthropic", "credentials"),
            ("openai", "env"),
        ]

    with (
        patch.dict(
            "gptme.llm.PROVIDER_DEFAULT_MODELS",
            {"openai": "openai/gpt-5"},
            clear=False,
        ),
        patch("gptme.config.set_config_value") as mock_set,
    ):
        _set_default_model("openai")
    mock_set.assert_called_once_with("env.MODEL", "openai/gpt-5")
