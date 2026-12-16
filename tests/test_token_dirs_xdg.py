"""LLM token stores must ignore an empty or relative XDG_CONFIG_HOME (#6003).

Before the fix, the gptme.ai Device Flow store and the subscription OAuth
stores used the raw env value, so an empty or relative XDG_CONFIG_HOME put
tokens under the current directory.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from gptme.cli.doctor import _oauth_token_expiry
from gptme.llm import list_available_providers
from gptme.llm import llm_grok_subscription as grok_sub
from gptme.llm import llm_openai_subscription as openai_sub

INVALID_XDG = ["", "   ", "relative/cfg"]


@pytest.fixture
def isolated(monkeypatch, tmp_path: Path):
    home = tmp_path / "home"
    home.mkdir()
    cwd = tmp_path / "project"
    cwd.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(cwd)
    return home, cwd


@pytest.mark.parametrize("xdg", INVALID_XDG)
def test_subscription_token_paths_not_relative_to_cwd(monkeypatch, isolated, xdg):
    home, cwd = isolated
    monkeypatch.setenv("XDG_CONFIG_HOME", xdg)
    expected = home / ".config" / "gptme" / "oauth"

    assert openai_sub._get_token_storage_path().parent == expected
    assert grok_sub._get_token_storage_path().parent == expected
    assert not any(cwd.iterdir()), f"token dir created under CWD: {list(cwd.iterdir())}"


@pytest.mark.parametrize("xdg", INVALID_XDG)
def test_device_flow_token_dir_not_relative_to_cwd(isolated, xdg):
    # _TOKEN_DIR is computed at import time, so check it in a fresh interpreter.
    home, cwd = isolated
    env = {**os.environ, "HOME": str(home), "XDG_CONFIG_HOME": xdg}
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "from gptme.llm import llm_gptme; print(llm_gptme._TOKEN_DIR)",
        ],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert Path(out) == home / ".config" / "gptme" / "auth"


@pytest.mark.parametrize("xdg", INVALID_XDG)
def test_token_readers_find_store_under_home(monkeypatch, isolated, xdg):
    home, cwd = isolated
    monkeypatch.setenv("XDG_CONFIG_HOME", xdg)
    oauth = home / ".config" / "gptme" / "oauth"
    oauth.mkdir(parents=True)
    (oauth / "openai_subscription.json").write_text(
        json.dumps(
            {"access_token": "a", "expires_at": 4102444800, "refresh_token": "r"}
        )
    )

    assert ("openai-subscription", "oauth") in list_available_providers()
    assert _oauth_token_expiry("openai-subscription") == (4102444800, True)
