"""Regression tests for ProjectConfig / UserConfig drop-means-open bugs.

Covers four paths where malformed config values silently widened defaults or
dropped lower-layer restrictions:
1. Non-scalar [env] in gptme.local.toml clobbering gptme.toml restrictions
   (e.g. TOOL_ALLOWLIST) because _drop_malformed_env_entries ran after merge.
2. Non-boolean [[mcp.servers]].enabled in gptme.local.toml silently skipped
   by _merge_config_data instead of failing closed.
3. Explicit enabled = false on a [[mcp.servers]] override with an unknown key
   silently dropped by _merge_config_data in both user and project local configs.
4. Non-boolean context.enabled / context.selector.enabled /
   context.selector.lesson_use_yaml_metadata and non-table context.selector
   accepted as truthy or crashing with AttributeError.
"""

from pathlib import Path
from unittest.mock import patch

import pytest

from gptme.config.project import _get_project_config_cached, get_project_config
from gptme.config.user import InvalidConfigError, load_user_config
from gptme.context.config import ContextConfig
from gptme.logmanager import list_conversations


def _load_trusted_project(workspace: Path):
    _get_project_config_cached.cache_clear()
    with patch("gptme.config.trust.is_project_trusted", return_value=True):
        return get_project_config(workspace, quiet=True)


def test_project_local_non_scalar_env_preserves_base_allowlist(tmp_path: Path, caplog):
    (tmp_path / "gptme.toml").write_text(
        '[env]\nTOOL_ALLOWLIST = "read,save"\n', encoding="utf-8"
    )
    (tmp_path / "gptme.local.toml").write_text(
        '[env]\nTOOL_ALLOWLIST = ["read"]\n', encoding="utf-8"
    )
    with caplog.at_level("WARNING"):
        proj = _load_trusted_project(tmp_path)
    assert proj is not None
    assert proj.env.get("TOOL_ALLOWLIST") == "read,save"
    assert "gptme.local.toml" in caplog.text


@pytest.mark.parametrize("bad_val", ['"false"', '"true"', "0", "1"])
def test_project_local_non_bool_mcp_server_enabled_fails_closed(
    tmp_path: Path, bad_val: str
):
    (tmp_path / "gptme.toml").write_text(
        "[mcp]\nenabled = true\n"
        '[[mcp.servers]]\nname = "s"\ncommand = "echo"\nenabled = true\n',
        encoding="utf-8",
    )
    (tmp_path / "gptme.local.toml").write_text(
        f'[[mcp.servers]]\nname = "s"\nenabled = {bad_val}\n',
        encoding="utf-8",
    )
    with pytest.raises(InvalidConfigError, match="must be true or false") as exc:
        _load_trusted_project(tmp_path)
    assert "gptme.local.toml" in str(exc.value)


def test_user_local_mcp_disable_honoured_despite_unknown_key(tmp_path: Path, caplog):
    cfg = tmp_path / "config.toml"
    cfg.write_text(
        "[mcp]\nenabled = true\n"
        '[[mcp.servers]]\nname = "s"\ncommand = "echo"\nenabled = true\n',
        encoding="utf-8",
    )
    (tmp_path / "config.local.toml").write_text(
        '[[mcp.servers]]\nname = "s"\nenabled = false\ntypo_key = 1\n',
        encoding="utf-8",
    )
    with caplog.at_level("WARNING"):
        user = load_user_config(str(cfg))
    assert user.mcp is not None
    assert user.mcp.servers[0].enabled is False
    assert "honouring enabled=false" in caplog.text


def test_project_local_mcp_disable_honoured_despite_unknown_key(tmp_path: Path, caplog):
    (tmp_path / "gptme.toml").write_text(
        "[mcp]\nenabled = true\n"
        '[[mcp.servers]]\nname = "s"\ncommand = "echo"\nenabled = true\n',
        encoding="utf-8",
    )
    (tmp_path / "gptme.local.toml").write_text(
        '[[mcp.servers]]\nname = "s"\nenabled = false\ntypo_key = 1\n',
        encoding="utf-8",
    )
    with caplog.at_level("WARNING"):
        proj = _load_trusted_project(tmp_path)
    assert proj is not None and proj.mcp is not None
    assert proj.mcp.servers[0].enabled is False
    assert "honouring enabled=false" in caplog.text


@pytest.mark.parametrize(
    ("toml_text", "match"),
    [
        ('[context]\nenabled = "false"\n', "context.enabled must be true or false"),
        (
            '[context]\nenabled = true\n[context.selector]\nenabled = "false"\n',
            "context.selector.enabled must be true or false",
        ),
        (
            '[context]\nenabled = true\n[context.selector]\nlesson_use_yaml_metadata = "false"\n',
            "context.selector.lesson_use_yaml_metadata must be true or false",
        ),
        (
            '[context]\nenabled = true\nselector = "bad"\n',
            "context.selector must be a table",
        ),
    ],
)
def test_project_context_malformed_flags_rejected(
    tmp_path: Path, toml_text: str, match: str
):
    (tmp_path / "gptme.toml").write_text(toml_text, encoding="utf-8")
    with pytest.raises(InvalidConfigError, match=match):
        _load_trusted_project(tmp_path)


@pytest.mark.parametrize(
    ("toml_text", "match"),
    [
        (
            '[context]\nenabled = true\n[context.selector]\nenabled = "false"\n',
            "context.selector.enabled must be true or false",
        ),
        (
            '[context]\nenabled = true\n[context.selector]\nlesson_use_yaml_metadata = "false"\n',
            "context.selector.lesson_use_yaml_metadata must be true or false",
        ),
        (
            '[context]\nenabled = true\nselector = "bad"\n',
            "context.selector must be a table",
        ),
    ],
)
def test_user_context_selector_malformed_flags_rejected(
    tmp_path: Path, toml_text: str, match: str
):
    cfg = tmp_path / "config.toml"
    cfg.write_text(toml_text, encoding="utf-8")
    with pytest.raises(InvalidConfigError, match=match):
        load_user_config(str(cfg))


@pytest.mark.parametrize(
    "bad",
    [
        '[context.selector]\nenabled = "false"\n',
        '[context]\nselector = "bad"\n',
    ],
)
def test_user_context_selector_error_names_the_layer_with_the_bad_value(
    tmp_path: Path, bad: str
):
    # The bad value lives in the *local* layer while a plain [context] table
    # sits in config.toml. Only the dotted-path walk in _blame resolves this to
    # the local file; the old fallback blamed config.toml. Putting the bad value
    # in config.toml (the old direction) passes under both, so it gave no signal.
    cfg = tmp_path / "config.toml"
    cfg.write_text("[context]\nenabled = true\n", encoding="utf-8")
    local = tmp_path / "config.local.toml"
    local.write_text(bad, encoding="utf-8")
    with pytest.raises(InvalidConfigError) as exc_info:
        load_user_config(str(cfg))
    message = str(exc_info.value)
    assert str(local) in message
    assert str(cfg) not in message


@pytest.mark.parametrize(
    "bad",
    [
        '[context]\nbudget = "abc"\n',
        "[context]\nkeep_recent_tokens = -1\n",
        "[context.selector]\nmax_input_bytes = 3\n",
        "[context.selector]\nmax_provider_requests = 3\n",
    ],
)
def test_user_context_from_dict_error_names_the_layer_with_the_bad_value(
    tmp_path: Path, bad: str
):
    # ContextConfig.from_dict validates several keys in one call; the wrapper
    # must blame the layer that set the offending key, not the highest-precedence
    # layer that merely has a [context] table. A plain [context] in the local
    # layer used to steal the blame from the bad value in config.toml.
    cfg = tmp_path / "config.toml"
    cfg.write_text(bad, encoding="utf-8")
    local = tmp_path / "config.local.toml"
    local.write_text("[context]\nenabled = true\n", encoding="utf-8")
    with pytest.raises(InvalidConfigError) as exc_info:
        load_user_config(str(cfg))
    message = str(exc_info.value)
    assert str(cfg) in message
    assert str(local) not in message


def test_context_null_flags_from_the_api_mean_omitted():
    defaults = ContextConfig.from_dict({})
    assert ContextConfig.from_dict({"enabled": None, "selector": None}) == defaults
    flags = {"enabled": None, "lesson_use_yaml_metadata": None}
    assert ContextConfig.from_dict({"selector": flags}) == defaults


def test_rejected_agent_config_does_not_hide_other_conversations(
    tmp_path: Path, monkeypatch, caplog
):
    logs = tmp_path / "logs"
    monkeypatch.setenv("GPTME_LOGS_HOME", str(logs))
    agent = tmp_path / "agent"
    agent.mkdir()
    (agent / "gptme.toml").write_text('[context]\nenabled = "true"\n')
    for name, config in (
        ("good", "[chat]\n"),
        ("bad", f"[chat]\nagent = {str(agent)!r}\n"),
    ):
        (logs / name).mkdir(parents=True)
        (logs / name / "conversation.jsonl").write_text(
            '{"role": "user", "content": "hi", "timestamp": "2026-01-01T00:00:00"}\n'
        )
        (logs / name / "config.toml").write_text(config)

    assert {c.id for c in list_conversations(10)} == {"good", "bad"}
    assert "Ignoring agent config for bad" in caplog.text
