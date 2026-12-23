"""Tests for prompt helpers in gptme.constants."""

import os
import subprocess
import sys

import pytest
from rich.console import Console

from gptme.constants import _env_float, prompt_assistant, prompt_user


def _render(markup: str) -> str:
    """Render a Rich markup string to plain text (tags parsed, no color)."""
    console = Console(record=True, width=80, color_system=None)
    console.print(markup)
    return console.export_text()


def test_prompt_assistant_escapes_markup_in_name():
    """An agent name containing Rich markup syntax renders literally.

    Regression: prompt_assistant interpolated the name verbatim, so a name
    like "Agent [v2]" had "[v2]" swallowed by Rich as a (malformed) markup
    tag — the brackets and their content vanished from the rendered output.
    prompt_user already escaped its name; prompt_assistant now matches.
    """
    raw = prompt_assistant("Agent [v2]")
    # The opening bracket is backslash-escaped so Rich treats it as literal.
    assert "\\[v2]" in raw
    # The surrounding style tags stay literal (not escaped).
    assert "[bold " in raw
    # Round-trip through Rich: the full name, brackets included, is visible.
    rendered = _render(raw)
    assert "Agent [v2]" in rendered
    assert "[v2]" in rendered  # brackets survived (the buggy path dropped them)


def test_prompt_assistant_default_name(monkeypatch):
    """Falls back to GPTME_AGENT_NAME when no name is passed."""
    monkeypatch.setenv("GPTME_AGENT_NAME", "DefaultBot")
    assert "DefaultBot" in prompt_assistant(None)


def test_prompt_assistant_escapes_like_prompt_user():
    """Both prompt helpers escape user-controlled text identically."""
    name = "C++ [dev]"
    assert prompt_assistant(name).count("\\[") == prompt_user(name).count("\\[")


@pytest.mark.parametrize("value", ["", "hot", "nan", "inf", "1e999"])
@pytest.mark.parametrize("name", ["TEMPERATURE", "TOP_P"])
def test_import_survives_invalid_sampling_env(name, value):
    """TEMPERATURE/TOP_P are generic names other tools export; a bad value must not
    make 'import gptme.constants' (and so every gptme command) raise."""
    code = "import gptme.constants as c; print(c.TEMPERATURE, c.TOP_P)"
    # Drop both sampling vars first: if the shell exports the other one, the
    # default assertion below would fail even though the import behaves.
    env = {k: v for k, v in os.environ.items() if k not in ("TEMPERATURE", "TOP_P")}
    env[name] = value
    out = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 0, out.stderr
    temperature, top_p = map(float, out.stdout.split())
    assert (temperature, top_p) == (0.0, 0.1)


def test_valid_sampling_env_still_applies():
    code = "import gptme.constants as c; print(c.TEMPERATURE, c.TOP_P)"
    env = {**os.environ, "TEMPERATURE": "0.7", "TOP_P": "0.9"}
    out = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.stdout.split() == ["0.7", "0.9"]


@pytest.mark.parametrize("value", ["", "hot", "nan", "inf", "1e999"])
def test_env_float_falls_back_on_unusable_value(monkeypatch, value):
    """Direct (in-process) coverage of the import-time env parsing helper."""
    monkeypatch.setenv("GPTME_TEST_ENV_FLOAT", value)
    assert _env_float("GPTME_TEST_ENV_FLOAT", 0.25) == 0.25


def test_env_float_reads_valid_value(monkeypatch):
    monkeypatch.setenv("GPTME_TEST_ENV_FLOAT", "0.7")
    assert _env_float("GPTME_TEST_ENV_FLOAT", 0.25) == 0.7


def test_env_float_uses_default_when_unset(monkeypatch):
    monkeypatch.delenv("GPTME_TEST_ENV_FLOAT", raising=False)
    assert _env_float("GPTME_TEST_ENV_FLOAT", 0.25) == 0.25
