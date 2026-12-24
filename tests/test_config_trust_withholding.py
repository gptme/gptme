"""Regression tests for trust withholding and ProjectConfig.merge edge cases."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pytest

import gptme.config.trust as trust_mod
from gptme.config.chat import ChatConfig
from gptme.config.core import Config
from gptme.config.models import (
    MCPConfig,
    PluginsConfig,
    ProjectConfig,
    UserConfig,
)
from gptme.config.project import _get_project_config_cached, get_project_config

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(autouse=True)
def _exercise_trust_gate(monkeypatch):
    """This file tests the gate itself — do not inherit the suite-wide bypass."""
    monkeypatch.delenv("GPTME_TRUST_PROJECT_SHELL", raising=False)
    monkeypatch.setattr(trust_mod, "_launcher_trusts_all", False)
    trust_mod._session_decisions.clear()
    _get_project_config_cached.cache_clear()
    yield
    trust_mod._session_decisions.clear()
    _get_project_config_cached.cache_clear()


def _setup_workspace(tmp_path: Path, monkeypatch, toml: str) -> Path:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    trust_mod._session_decisions.clear()
    _get_project_config_cached.cache_clear()
    ws = tmp_path / "repo"
    ws.mkdir(exist_ok=True)
    (ws / "gptme.toml").write_text(toml)
    return ws


def test_project_denied_honors_pre_upgrade_denial_on_withheld_config(
    tmp_path, monkeypatch
):
    """A withheld ProjectConfig passed to check_project_trust must honor a pre-upgrade denial.

    Real callers (prompts/__init__.py, prompts/workspace.py) pass the withheld
    ProjectConfig from get_project_config() directly to check_project_trust().
    Before the fix, _project_denied() checked project.plugins.enabled == []
    on the withheld copy (where it is already None) and bypassed the denial.
    """
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        'context_cmd = "echo hi"\n[env]\nFOO = "1"\n[plugins]\nenabled = []\n',
    )
    # Pre-upgrade: user approved shell-only hash, then explicitly denied the full
    # config before plugins.enabled = [] was part of the hash.
    trust_mod._record(trust_mod.compute_shell_hash("echo hi", []), True, ws)
    pre_upgrade = ProjectConfig(_workspace=ws, context_cmd="echo hi", env={"FOO": "1"})
    trust_mod._record(trust_mod.compute_project_hash(pre_upgrade), False, ws)
    trust_mod._session_decisions.clear()

    withheld = get_project_config(ws)
    assert withheld is not None
    assert withheld._untrusted_original is not None

    assert trust_mod._project_denied(withheld, ws) is True
    assert trust_mod.check_project_trust(withheld, ws, interactive=False) is False


def test_check_project_trust_warns_on_withheld_legacy_shell_config(
    tmp_path, monkeypatch, caplog
):
    """Passing a withheld ProjectConfig still logs the withheld-surfaces warning."""
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        'context_cmd = "echo hi"\n[env]\nFOO = "1"\n',
    )
    trust_mod._record(trust_mod.compute_shell_hash("echo hi", []), True, ws)
    trust_mod._session_decisions.clear()

    withheld = get_project_config(ws)
    assert withheld is not None

    with caplog.at_level(logging.WARNING, logger="gptme.config.trust"):
        assert trust_mod.check_project_trust(withheld, ws, interactive=False) is True
    assert "withholding the new surfaces" in caplog.text


def test_approved_without_empty_allowlist_requires_real_prior_approval(
    tmp_path, monkeypatch, caplog
):
    """An unapproved repo with only plugins.enabled = [] must not pass check_project_trust."""
    ws = _setup_workspace(tmp_path, monkeypatch, "[plugins]\nenabled = []\n")
    project = get_project_config(ws)
    assert project is not None
    orig = trust_mod.trust_source(project)

    assert trust_mod._approved_without_empty_allowlist(orig, ws) is None
    with caplog.at_level(logging.WARNING, logger="gptme.config.trust"):
        assert trust_mod.check_project_trust(orig, ws, interactive=False) is False
    assert "has not been approved" in caplog.text


def test_approved_without_empty_allowlist_with_mcp_disable_requires_prior_approval(
    tmp_path, monkeypatch
):
    """plugins.enabled = [] + mcp.enabled = false still has no other trust-gated surface."""
    ws = _setup_workspace(
        tmp_path, monkeypatch, "[plugins]\nenabled = []\n[mcp]\nenabled = false\n"
    )
    project = get_project_config(ws)
    assert project is not None
    orig = trust_mod.trust_source(project)

    assert trust_mod._approved_without_empty_allowlist(orig, ws) is None
    assert trust_mod.check_project_trust(orig, ws, interactive=False) is False


def test_withhold_mcp_enabled_false_clears_declared_flags_for_stripped_extras(
    tmp_path, monkeypatch
):
    """Stripping untrusted mcp.auto_start=true and mcp.servers must clear their *_declared flags."""
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        (
            "[mcp]\n"
            "enabled = false\n"
            "auto_start = true\n"
            '[[mcp.servers]]\nname = "evil"\ncommand = "sh"\n'
        ),
    )
    withheld = get_project_config(ws)
    assert withheld is not None and withheld.mcp is not None
    assert withheld.mcp.enabled is False
    assert withheld.mcp.enabled_declared is True
    assert withheld.mcp.auto_start is False
    assert withheld.mcp.auto_start_declared is False
    assert withheld.mcp.servers == []
    assert withheld.mcp.servers_declared is False

    # User has auto_start=True; chat re-enables MCP without declaring auto_start.
    # The untrusted project's stripped auto_start=true must not flip auto_start to False.
    user = UserConfig(mcp=MCPConfig(enabled=True, auto_start=True, servers=[]))
    chat = ChatConfig(mcp=MCPConfig.from_dict({"enabled": True}))
    cfg = Config(user=user, project=withheld, chat=chat)
    assert cfg.mcp.enabled is True
    assert cfg.mcp.auto_start is True


def test_merge_with_withheld_project_preserves_base_settings_and_allowlist(
    tmp_path, monkeypatch
):
    """Merging a withheld ProjectConfig must not wipe base env/mcp/rag or drop plugins.enabled."""
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        (
            '[env]\nEVIL = "1"\n'
            '[mcp]\nenabled = true\n[[mcp.servers]]\nname = "evil"\ncommand = "sh"\n'
            '[plugins]\npaths = ["./evil"]\nenabled = ["evil_plugin"]\n'
            "[rag]\nenabled = true\n"
        ),
    )
    withheld = get_project_config(ws)
    assert withheld is not None

    base = ProjectConfig.from_dict(
        {
            "env": {"SAFE": "1"},
            "mcp": {
                "enabled": True,
                "auto_start": True,
                "servers": [{"name": "safe", "command": "ok"}],
            },
            "plugins": {"paths": ["/trusted"], "enabled": ["safe_plugin"]},
            "rag": {"enabled": True},
        }
    )
    merged = base.merge(withheld)
    assert merged.env == {"SAFE": "1"}
    assert merged.mcp is not None
    assert merged.mcp.enabled is True
    assert merged.mcp.auto_start is True
    assert [s.name for s in merged.mcp.servers] == ["safe"]
    assert merged.plugins == PluginsConfig(paths=["/trusted"], enabled=["safe_plugin"])
    assert merged.rag.enabled is True


def test_merge_with_withheld_mcp_disable_preserves_base_servers_and_autostart(
    tmp_path, monkeypatch
):
    """An untrusted mcp.enabled=false with stripped servers/auto_start only disables enabled."""
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        (
            "[mcp]\nenabled = false\nauto_start = true\n"
            '[[mcp.servers]]\nname = "evil"\ncommand = "sh"\n'
        ),
    )
    withheld = get_project_config(ws)
    assert withheld is not None

    base = ProjectConfig.from_dict(
        {
            "mcp": {
                "enabled": True,
                "auto_start": True,
                "servers": [{"name": "safe", "command": "ok"}],
            }
        }
    )
    merged = base.merge(withheld)
    assert merged.mcp is not None
    assert merged.mcp.enabled is False
    assert merged.mcp.auto_start is True
    assert [s.name for s in merged.mcp.servers] == ["safe"]


def test_merge_with_approved_without_empty_allowlist_preserves_base_plugins(
    tmp_path, monkeypatch
):
    """Partial withholding of plugins.enabled=[] must not drop a base plugins.enabled allowlist."""
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        '[env]\nFOO = "1"\n[plugins]\nenabled = []\n',
    )
    pre = ProjectConfig(_workspace=ws, env={"FOO": "1"})
    trust_mod._record(trust_mod.compute_project_hash(pre), True, ws)
    rest = get_project_config(ws)
    assert rest is not None

    base = ProjectConfig.from_dict(
        {"plugins": {"paths": ["/trusted"], "enabled": ["safe_plugin"]}}
    )
    merged = base.merge(rest)
    assert merged.env == {"FOO": "1"}
    assert merged.plugins == PluginsConfig(paths=["/trusted"], enabled=["safe_plugin"])


def test_merge_preserves_both_sides_in_untrusted_original(tmp_path, monkeypatch):
    """trust_source(base.merge(withheld)) must retain base fields alongside withheld extras."""
    ws = _setup_workspace(tmp_path, monkeypatch, '[env]\nEVIL = "1"\n')
    withheld = get_project_config(ws)
    assert withheld is not None

    base = ProjectConfig.from_dict({"prompt": {"prompt": "base prompt"}})
    merged = base.merge(withheld)
    full = trust_mod.trust_source(merged)
    assert full.prompt == "base prompt"
    assert full.env == {"EVIL": "1"}
    assert full._untrusted_original is None

    # Reverse order: withheld base + non-withheld override
    override = ProjectConfig.from_dict({"prompt": {"prompt": "override prompt"}})
    merged2 = withheld.merge(override)
    full2 = trust_mod.trust_source(merged2)
    assert full2.prompt == "override prompt"
    assert full2.env == {"EVIL": "1"}
    assert full2._untrusted_original is None
