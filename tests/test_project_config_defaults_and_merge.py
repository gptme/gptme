"""Regression tests for ProjectConfig sparse serialization, fresh-context shadowing, and unknown-key warnings."""

import logging
from pathlib import Path

import pytest
import tomlkit

from gptme.agent.workspace import _merge_project_config
from gptme.config.core import Config, set_config
from gptme.config.models import (
    AgentConfig,
    ContextConfig,
    ProjectConfig,
    UserConfig,
)
from gptme.config.project import _get_project_config_cached, get_project_config
from gptme.config.user import _serialize_user_config
from gptme.util.context import use_fresh_context


def test_bare_project_config_to_dict_omits_defaults():
    """Bare ProjectConfig() should serialize to {} rather than freezing 28 defaults."""
    assert ProjectConfig().to_dict() == {}

    agent_only = ProjectConfig(agent=AgentConfig(name="MyAgent"))
    assert agent_only.to_dict() == {"agent": {"name": "MyAgent"}}


def test_fresh_agent_merge_project_config_stays_sparse(tmp_path: Path):
    """_merge_project_config on a fresh workspace must not dump [context], [rag], etc."""
    _merge_project_config(tmp_path, "MyAgent", None)
    doc = tomlkit.parse((tmp_path / "gptme.toml").read_text())
    assert dict(doc) == {"agent": {"name": "MyAgent"}}


def test_project_config_system_round_trips_through_to_dict(
    caplog: pytest.LogCaptureFixture,
):
    """ProjectConfig.from_dict(cfg.to_dict()) must preserve system without unknown-key warnings."""
    cfg = ProjectConfig(prompt="hi", system="short", files=["README.md"])
    with caplog.at_level(logging.WARNING, logger="gptme.config.models"):
        reloaded = ProjectConfig.from_dict(cfg.to_dict())
    assert reloaded.system == "short"
    assert reloaded.prompt == "hi"
    assert reloaded.files == ["README.md"]
    assert "Unknown keys" not in caplog.text


def test_use_fresh_context_not_shadowed_by_bare_gptme_toml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A gptme.toml without [context].enabled must not shadow GPTME_FRESH=1."""
    (tmp_path / "gptme.toml").write_text('files = ["README.md"]\n')
    _get_project_config_cached.cache_clear()
    pc = get_project_config(tmp_path, quiet=True)
    set_config(Config(user=UserConfig(), project=pc))

    monkeypatch.setenv("GPTME_FRESH", "1")
    assert use_fresh_context() is True

    monkeypatch.delenv("GPTME_FRESH", raising=False)
    assert use_fresh_context() is False


def test_use_fresh_context_honors_explicit_project_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """An explicit [context] enabled = false in gptme.toml still overrides GPTME_FRESH=1."""
    (tmp_path / "gptme.toml").write_text("[context]\nenabled = false\n")
    _get_project_config_cached.cache_clear()
    pc = get_project_config(tmp_path, quiet=True)
    assert pc is not None
    assert pc.context._enabled_declared is True
    set_config(Config(user=UserConfig(), project=pc))

    monkeypatch.setenv("GPTME_FRESH", "1")
    assert use_fresh_context() is False

    # Round-trip preserves explicit enabled = false
    dumped = pc.to_dict()
    assert dumped == {"context": {"enabled": False}}
    reloaded = ProjectConfig.from_dict(dumped)
    assert reloaded.context._enabled_declared is True
    assert reloaded.context.enabled is False


def test_unknown_keys_warn_in_prompt_lessons_plugins(caplog: pytest.LogCaptureFixture):
    """Typos in [prompt], [lessons], and [plugins] should warn instead of being silently dropped."""
    with caplog.at_level(logging.WARNING, logger="gptme.config.models"):
        ProjectConfig.from_dict(
            {
                "prompt": {"files": ["README.md"], "filess": ["typo.md"]},
                "lessons": {"dirs": [], "dir": ["typo"]},
                "plugins": {"paths": [], "path": ["typo"]},
            }
        )
    assert "Unknown keys in prompt config: ['filess']" in caplog.text
    assert "Unknown keys in lessons config: ['dir']" in caplog.text
    assert "Unknown keys in plugins config: ['path']" in caplog.text


@pytest.mark.parametrize(
    "toml_text",
    [
        "[context]\nbudget = 0.85\n",
        '[context]\nscout_model = "openai/gpt-4o-mini"\nkeep_recent_tokens = 5000\n',
        "[context.selector]\nmax_candidates = 3\n",
    ],
)
def test_nondefault_context_round_trip_keeps_fresh_unshadowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, toml_text: str
):
    """Saving a non-default [context] without `enabled` must not write enabled=false."""
    (tmp_path / "gptme.toml").write_text(toml_text)
    _get_project_config_cached.cache_clear()
    pc = get_project_config(tmp_path, quiet=True)
    assert pc is not None
    assert pc.context._enabled_declared is False

    dumped = pc.to_dict()
    assert "enabled" not in dumped["context"]
    reloaded = ProjectConfig.from_dict(dumped)
    assert reloaded.context._enabled_declared is False

    set_config(Config(user=UserConfig(), project=reloaded))
    monkeypatch.setenv("GPTME_FRESH", "1")
    assert use_fresh_context() is True


def test_null_context_enabled_inherits_env_before_and_after_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    payload = {"context": {"enabled": None, "budget": 0.5}}
    config = ProjectConfig.from_dict(payload)
    monkeypatch.setenv("GPTME_FRESH", "1")
    set_config(Config(user=UserConfig(), project=config))
    assert use_fresh_context() is True
    assert config.context.enabled is False
    assert config.context._enabled_declared is False
    _merge_project_config(tmp_path, "null-enabled", config)
    saved = tomlkit.parse((tmp_path / "gptme.toml").read_text()).unwrap()
    reloaded = ProjectConfig.from_dict(saved)
    set_config(Config(user=UserConfig(), project=reloaded))
    assert use_fresh_context() is True
    assert "enabled" not in saved.get("context", {})


def test_merge_explicit_empty_list_clears_inherited_value():
    """An explicit ``exclude = []`` in the override must still clear the base's list."""
    base = ProjectConfig(exclude=["generated/**"])
    override = ProjectConfig.from_dict({"exclude": []})

    assert override.to_dict() == {"exclude": []}
    assert base.merge(override).exclude == []


@pytest.mark.parametrize(
    ("payload", "inherited"),
    [
        ({"exclude": []}, {"exclude": ["generated/**"]}),
        (
            {"hooks": {"scripts": []}},
            {"hooks": {"scripts": [{"event": "session.start", "command": "true"}]}},
        ),
        (
            {"context": {"keep_recent_tokens": 20000}},
            {"context": {"keep_recent_tokens": 5000}},
        ),
        ({"plugins": {"enabled": []}}, {"plugins": {"enabled": ["retrieval"]}}),
    ],
)
def test_explicit_reset_survives_workspace_write_and_remerge(
    tmp_path: Path, payload: dict, inherited: dict
):
    """The writer must preserve explicit default resets for subsequent layering."""
    from copy import deepcopy

    override = ProjectConfig.from_dict(deepcopy(payload))
    _merge_project_config(tmp_path, "reset", override)
    saved = tomlkit.parse((tmp_path / "gptme.toml").read_text()).unwrap()
    for key, value in payload.items():
        assert saved[key] == value
    reloaded = ProjectConfig.from_dict(saved)
    base = ProjectConfig.from_dict(deepcopy(inherited))
    merged = base.merge(reloaded).to_dict()
    expected = base.merge(override).to_dict()
    for key in payload:
        assert merged[key] == expected[key]


def test_code_built_agent_presence_survives_composition_and_writer(tmp_path: Path):
    """The actual writer must apply an avatar inherited by a composed override."""
    base = ProjectConfig(agent=AgentConfig(name="A", avatar="face.png"))
    composed = base.merge(ProjectConfig.from_dict({"agent": {"name": "B"}}))
    (tmp_path / "gptme.toml").write_text(
        '[agent]\nname = "template"\navatar = "template.png"\n'
    )
    _merge_project_config(tmp_path, "B", composed)
    saved = tomlkit.parse((tmp_path / "gptme.toml").read_text())
    assert saved["agent"]["avatar"] == "face.png"


def test_merge_keeps_flat_system_prompt():
    """A flat top-level ``system`` key must survive merge (it is not in [prompt])."""
    merged = ProjectConfig.from_dict({"files": ["A"]}).merge(
        ProjectConfig.from_dict({"system": "short"})
    )
    assert merged.system == "short"
    assert merged.files == ["A"]


def test_merged_context_stays_typed_and_serializable():
    """Merging an override that sets only ``exclude`` must not turn ``context`` into a dict."""
    merged = ProjectConfig(agent=AgentConfig(name="a")).merge(
        ProjectConfig.from_dict({"exclude": ["x/**"]})
    )
    assert not isinstance(merged.context, dict)
    assert merged.to_dict()["exclude"] == ["x/**"]


@pytest.mark.parametrize("writer", ["write_agent_config", "_merge_project_config"])
def test_failing_serialization_leaves_existing_gptme_toml_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, writer: str
):
    """Both workspace writers serialize before truncating gptme.toml."""
    from gptme.agent import workspace

    original = '[agent]\nname = "keep"\n'
    (tmp_path / "gptme.toml").write_text(original)

    def boom(self):
        raise RuntimeError("serialization failed")

    monkeypatch.setattr(ProjectConfig, "to_dict", boom)
    with pytest.raises(RuntimeError):
        if writer == "write_agent_config":
            workspace.write_agent_config(tmp_path, "keep", ProjectConfig())
        else:
            workspace._merge_project_config(
                tmp_path, "keep", ProjectConfig(exclude=["x"])
            )
    assert (tmp_path / "gptme.toml").read_text() == original


def test_serialize_user_config_omits_private_context_enabled_declared():
    """asdict() includes ContextConfig._enabled_declared; user config writes must not."""
    dumped = _serialize_user_config(UserConfig())
    assert "_enabled_declared" not in dumped.get("context", {})

    dumped = _serialize_user_config(
        UserConfig(context=ContextConfig(enabled=True, _enabled_declared=True))
    )
    assert "_enabled_declared" not in dumped.get("context", {})
    assert dumped["context"]["enabled"] is True


def _disabled_context_override() -> ProjectConfig:
    """A code-built config (no presence record) declaring [context] enabled=false."""
    return ProjectConfig(context=ContextConfig.from_dict({"enabled": False}))


@pytest.mark.parametrize(
    "base",
    [
        ProjectConfig.from_dict({"context": {"enabled": True, "budget": 0.5}}),
        ProjectConfig(context=ContextConfig(enabled=True, budget=0.5)),
    ],
    ids=["parsed-base", "code-built-base"],
)
def test_merge_code_built_override_applies_declared_context_disable(
    base: ProjectConfig,
):
    merged = base.merge(_disabled_context_override())
    assert merged.context.enabled is False
    assert merged.context._enabled_declared is True
    assert merged.context.budget == 0.5


def test_merge_keeps_code_built_base_context_disable_for_later_merges():
    """Merging a parsed config onto a code-built base must not lose the declaration."""
    composed = _disabled_context_override().merge(
        ProjectConfig.from_dict({"prompt": "hi"})
    )
    enabled = ProjectConfig.from_dict({"context": {"enabled": True}})

    assert enabled.merge(composed).context.enabled is False


def test_merge_code_built_undeclared_context_inherits():
    base = ProjectConfig.from_dict({"context": {"enabled": True}})

    merged = base.merge(ProjectConfig(context=ContextConfig(budget=0.5)))

    assert merged.context.enabled is True
    assert merged.context.budget == 0.5
