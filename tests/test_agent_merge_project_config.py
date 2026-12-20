"""Tests for gptme.toml handling when creating an agent from a template."""

from pathlib import Path

import pytest
import tomlkit

from gptme.agent.workspace import _merge_project_config, write_agent_config
from gptme.config.models import (
    AgentConfig,
    ProjectConfig,
    RagConfig,
    SubagentConfig,
)
from gptme.config.project import get_project_config

TEMPLATE_TOML = """\
[agent]
name = "MyAgent"

[prompt]
files = [
  "README.md",
  # "WORKFLOW.md",  # rendered at run time
]
context_cmd = "scripts/context.sh"
"""


def test_existing_config_is_preserved(tmp_path: Path):
    config_path = tmp_path / "gptme.toml"
    config_path.write_text(TEMPLATE_TOML)

    _merge_project_config(tmp_path, "MyAgent", None)

    # Byte-identical: [prompt] section, comments and unset defaults untouched
    assert config_path.read_text() == TEMPLATE_TOML
    config = get_project_config(tmp_path)
    assert config is not None
    assert config.files == ["README.md"]
    assert config.context_cmd == "scripts/context.sh"


def test_missing_agent_name_is_added_in_place(tmp_path: Path):
    config_path = tmp_path / "gptme.toml"
    config_path.write_text(TEMPLATE_TOML.replace('[agent]\nname = "MyAgent"\n\n', ""))

    _merge_project_config(tmp_path, "MyAgent", None)

    doc = tomlkit.parse(config_path.read_text())
    assert doc["agent"]["name"] == "MyAgent"
    assert "prompt" in doc
    assert '# "WORKFLOW.md"' in config_path.read_text()
    assert "context" not in doc  # no defaults frozen into the file


def test_no_config_creates_default(tmp_path: Path):
    _merge_project_config(tmp_path, "MyAgent", None)

    config = get_project_config(tmp_path)
    assert config is not None
    assert config.agent is not None
    assert config.agent.name == "MyAgent"


def test_project_config_override_keeps_types_and_template_fields(tmp_path: Path):
    """POST /api/v2/agents with a project_config over a template's gptme.toml
    used to raise AttributeError: merge() turned ``agent`` into a dict."""
    config_path = tmp_path / "gptme.toml"
    config_path.write_text(TEMPLATE_TOML)

    _merge_project_config(
        tmp_path, "Renamed", ProjectConfig(agent=AgentConfig(name="Renamed"))
    )

    config = get_project_config(tmp_path)
    assert config is not None
    assert config.agent is not None
    assert config.agent.name == "Renamed"
    assert config.files == ["README.md"]
    assert config.context_cmd == "scripts/context.sh"


def test_project_config_merge_keeps_fields_other_leaves_unset():
    base = ProjectConfig(agent=AgentConfig(name="A"), plugin={"retrieval": {"k": 3}})

    merged = base.merge(ProjectConfig(agent=AgentConfig(name="B")))

    assert isinstance(merged.agent, AgentConfig)
    assert merged.agent.name == "B"
    assert merged.plugin == {"retrieval": {"k": 3}}


HOOKED_TEMPLATE_TOML = (
    TEMPLATE_TOML
    + """
exclude = ["generated/**"]

[[hooks.scripts]]
event = "session.start"
command = "echo started"
"""
)


def _written(tmp_path: Path) -> dict:
    return tomlkit.parse((tmp_path / "gptme.toml").read_text()).unwrap()


def test_explicit_empty_section_clears_template_value(tmp_path: Path):
    """An API project_config that sets ``hooks.scripts = []`` removes the
    template's hooks; comparing with the default used to keep them."""
    (tmp_path / "gptme.toml").write_text(HOOKED_TEMPLATE_TOML)

    _merge_project_config(
        tmp_path,
        "MyAgent",
        ProjectConfig.from_dict({"hooks": {"scripts": []}, "exclude": []}),
    )

    written = _written(tmp_path)
    assert written.get("hooks", {}).get("scripts", []) == []
    assert written.get("exclude", []) == []
    assert written["files"] == ["README.md"]


def test_omitted_section_keeps_template_value(tmp_path: Path):
    (tmp_path / "gptme.toml").write_text(HOOKED_TEMPLATE_TOML)

    _merge_project_config(
        tmp_path, "Renamed", ProjectConfig.from_dict({"agent": {"name": "Renamed"}})
    )

    written = _written(tmp_path)
    assert written["agent"]["name"] == "Renamed"
    assert written["hooks"]["scripts"] == [
        {
            "event": "session.start",
            "command": "echo started",
            "timeout": 30,
            "priority": 0,
        }
    ]
    assert written["exclude"] == ["generated/**"]
    assert written["context_cmd"] == "scripts/context.sh"


@pytest.mark.parametrize(
    "payload",
    [
        {
            "agent": {"name": "X"},
            "hooks": None,
            "files": None,
            "context_cmd": None,
            "mcp": None,
        },
        {
            "agent": {"name": "X"},
            "hooks": None,
            "prompt": {"files": None, "context_cmd": None, "exclude": None},
            "mcp": None,
        },
        {"agent": {"name": "X"}, "prompt": None},
    ],
)
def test_null_project_config_fields_keep_template_values(tmp_path: Path, payload: dict):
    """Use the API's parsed project_config on the workspace rewrite path."""
    template = (
        HOOKED_TEMPLATE_TOML
        + """
[mcp]
enabled = false
auto_start = false
[[mcp.servers]]
name = "inert"
command = "/bin/false"
"""
    )
    config_path = tmp_path / "gptme.toml"
    config_path.write_text(template)
    expected = ProjectConfig.from_dict(tomlkit.parse(template).unwrap()).to_dict()
    expected["agent"]["name"] = "X"

    _merge_project_config(
        tmp_path, "X", ProjectConfig.from_dict(payload, workspace=tmp_path)
    )

    assert _written(tmp_path) == expected


def test_parsed_override_can_reset_to_default():
    base = ProjectConfig.from_dict({"rag": {"enabled": True}, "files": ["a.md"]})

    merged = base.merge(ProjectConfig.from_dict({"rag": {"enabled": False}}))

    assert merged.rag.enabled is False
    assert merged.files == ["a.md"]


def test_prompt_table_keys_count_as_explicit():
    base = ProjectConfig.from_dict({"prompt": {"files": ["a.md"], "context_cmd": "x"}})

    merged = base.merge(ProjectConfig.from_dict({"prompt": {"files": []}}))

    assert merged.files == []
    assert merged.context_cmd == "x"


MCP_TEMPLATE_TOML = (
    HOOKED_TEMPLATE_TOML
    + """
[mcp]
enabled = true
auto_start = true
[[mcp.servers]]
name = "inert"
command = "/bin/false"
"""
)


def test_mcp_servers_payload_keeps_template_enabled_flags(tmp_path: Path):
    """``{"mcp": {"servers": [...]}}`` must not disable MCP for the new agent."""
    (tmp_path / "gptme.toml").write_text(MCP_TEMPLATE_TOML)
    payload = {
        "agent": {"name": "X"},
        "mcp": {"servers": [{"name": "added", "command": "/bin/false"}]},
    }

    _merge_project_config(
        tmp_path, "X", ProjectConfig.from_dict(payload, workspace=tmp_path)
    )

    written = _written(tmp_path)
    assert written["mcp"]["enabled"] is True
    assert written["mcp"]["auto_start"] is True
    assert [s["name"] for s in written["mcp"]["servers"]] == ["added"]
    config = get_project_config(tmp_path)
    assert config is not None and config.mcp is not None
    assert config.mcp.enabled is True


def test_mcp_explicit_enabled_false_overrides_template(tmp_path: Path):
    (tmp_path / "gptme.toml").write_text(MCP_TEMPLATE_TOML)
    payload = {"agent": {"name": "X"}, "mcp": {"enabled": False}}

    _merge_project_config(
        tmp_path, "X", ProjectConfig.from_dict(payload, workspace=tmp_path)
    )

    written = _written(tmp_path)
    assert written["mcp"]["enabled"] is False
    assert written["mcp"]["auto_start"] is True
    assert [s["name"] for s in written["mcp"]["servers"]] == ["inert"]


def test_empty_mcp_table_keeps_template_mcp(tmp_path: Path):
    """``{"mcp": {}}`` declares no MCP keys, so it clears nothing."""
    (tmp_path / "gptme.toml").write_text(MCP_TEMPLATE_TOML)
    expected = ProjectConfig.from_dict(
        tomlkit.parse(MCP_TEMPLATE_TOML).unwrap()
    ).to_dict()
    expected["agent"]["name"] = "X"

    _merge_project_config(
        tmp_path,
        "X",
        ProjectConfig.from_dict(
            {"agent": {"name": "X"}, "mcp": {}}, workspace=tmp_path
        ),
    )

    assert _written(tmp_path) == expected


def test_clear_survives_chained_merge_with_code_built_config():
    """A parsed ``exclude = []`` still clears after a programmatic merge."""
    cleared = ProjectConfig.from_dict({"exclude": []})
    chained = cleared.merge(ProjectConfig(agent=AgentConfig(name="B")))
    assert chained.agent is not None and chained.agent.name == "B"

    base = ProjectConfig.from_dict({"exclude": ["generated/**"]})

    assert base.merge(chained).exclude == []


def test_clear_survives_chained_merge_onto_code_built_config():
    """A code-built base keeps a parsed override's explicit clears and resets."""
    chained = ProjectConfig(agent=AgentConfig(name="A")).merge(
        ProjectConfig.from_dict({"exclude": [], "rag": {"enabled": False}})
    )
    assert chained.agent is not None and chained.agent.name == "A"

    base = ProjectConfig.from_dict(
        {"exclude": ["generated/**"], "rag": {"enabled": True, "paths": ["docs"]}}
    )
    merged = base.merge(chained)

    assert merged.exclude == []
    assert merged.rag.enabled is False
    assert merged.rag.paths == ["docs"]
    assert merged.agent is not None and merged.agent.name == "A"


def test_code_built_section_inserted_into_empty_base_keeps_metadata():
    """A code-built agent added where the base has none records its keys."""
    a = ProjectConfig.from_dict({}).merge(
        ProjectConfig(agent=AgentConfig(name="A", avatar="custom.png"))
    )
    b = a.merge(ProjectConfig.from_dict({"agent": {"name": "B"}}))
    assert b.agent is not None and b.agent.avatar == "custom.png"

    template = ProjectConfig(agent=AgentConfig(name="T", avatar="template.png"))
    applied = template.merge(b)
    assert applied.agent is not None
    assert applied.agent.name == "B"
    assert applied.agent.avatar == "custom.png"


def test_explicit_empty_mcp_servers_clears_template_servers(tmp_path: Path):
    (tmp_path / "gptme.toml").write_text(MCP_TEMPLATE_TOML)
    payload = {"agent": {"name": "X"}, "mcp": {"servers": []}}

    _merge_project_config(
        tmp_path, "X", ProjectConfig.from_dict(payload, workspace=tmp_path)
    )

    written = _written(tmp_path)
    assert written["mcp"]["servers"] == []
    assert written["mcp"]["enabled"] is True


SECTIONS_TEMPLATE_TOML = """\
files = ["README.md"]

[agent]
name = "Template"
avatar = "face.png"

[rag]
enabled = true
paths = ["docs"]

[env]
A = "1"

[plugin.retrieval]
k = 3
mode = "dense"

[context]
enabled = true
budget = 0.5

[context.selector]
strategy = "rule"
max_selected = 7

[lessons]
dirs = ["lessons"]

[plugins]
paths = ["plugins"]
enabled = ["a"]

[subagent]
max_concurrent = 4

[shell]
spool_quota_mb = 64

[[hooks.scripts]]
event = "session.start"
command = "echo started"
"""


def _template() -> ProjectConfig:
    return ProjectConfig.from_dict(tomlkit.parse(SECTIONS_TEMPLATE_TOML).unwrap())


def test_partial_rag_table_keeps_template_siblings(tmp_path: Path):
    """``{"rag": {"max_tokens": 500}}`` must not reset the template's
    ``enabled`` and ``paths`` to their defaults (silently disabling RAG)."""
    (tmp_path / "gptme.toml").write_text(SECTIONS_TEMPLATE_TOML)

    _merge_project_config(
        tmp_path, "X", ProjectConfig.from_dict({"rag": {"max_tokens": 500}})
    )

    config = get_project_config(tmp_path)
    assert config is not None
    assert config.rag.enabled is True
    assert config.rag.paths == ["docs"]
    assert config.rag.max_tokens == 500


def test_partial_env_table_keeps_template_keys(tmp_path: Path):
    (tmp_path / "gptme.toml").write_text(SECTIONS_TEMPLATE_TOML)

    _merge_project_config(
        tmp_path, "X", ProjectConfig.from_dict({"env": {"B": "2", "A": "9"}})
    )

    config = get_project_config(tmp_path)
    assert config is not None
    assert config.env == {"A": "9", "B": "2"}


def test_partial_plugin_namespace_layers_per_key():
    merged = _template().merge(
        ProjectConfig.from_dict({"plugin": {"retrieval": {"k": 5}, "other": {"x": 1}}})
    )

    assert merged.plugin == {
        "retrieval": {"k": 5, "mode": "dense"},
        "other": {"x": 1},
    }


def test_partial_context_and_selector_tables_layer_per_key():
    merged = _template().merge(
        ProjectConfig.from_dict(
            {"context": {"budget": 0.9, "selector": {"max_selected": 2}}}
        )
    )

    assert merged.context.enabled is True
    assert merged.context.budget == 0.9
    assert merged.context.selector.strategy == "rule"
    assert merged.context.selector.max_selected == 2


def test_partial_agent_table_keeps_template_name():
    merged = _template().merge(ProjectConfig.from_dict({"agent": {"name": "New"}}))

    assert merged.agent is not None
    assert merged.agent.name == "New"
    assert merged.agent.avatar == "face.png"


@pytest.mark.parametrize(
    "section", ["rag", "env", "hooks", "plugin", "context", "plugins", "lessons"]
)
def test_empty_table_changes_nothing(section: str):
    """``{"mcp": {}}`` clears nothing; every other section now agrees."""
    base = _template()

    merged = base.merge(ProjectConfig.from_dict({section: {}}))

    assert merged.to_dict() == base.to_dict()


def test_other_sections_keep_template_values_when_one_is_partial():
    merged = _template().merge(ProjectConfig.from_dict({"rag": {"max_tokens": 1}}))

    assert merged.lessons.dirs == ["lessons"]
    assert merged.plugins.paths == ["plugins"]
    assert merged.subagent.max_concurrent == 4
    assert merged.shell.spool_quota_mb == 64
    assert [h.command for h in merged.hooks.scripts] == ["echo started"]


def test_explicit_empty_list_inside_section_still_clears():
    merged = _template().merge(
        ProjectConfig.from_dict(
            {"rag": {"paths": []}, "plugins": {"enabled": []}, "hooks": {"scripts": []}}
        )
    )

    assert merged.rag.paths == []
    assert merged.rag.enabled is True
    assert merged.plugins.enabled == []
    assert merged.plugins.paths == ["plugins"]
    assert merged.hooks.scripts == []


def test_explicit_default_value_inside_section_overrides():
    merged = _template().merge(ProjectConfig.from_dict({"rag": {"enabled": False}}))

    assert merged.rag.enabled is False
    assert merged.rag.paths == ["docs"]


def test_null_value_inside_section_is_treated_as_omitted():
    merged = _template().merge(
        ProjectConfig.from_dict({"rag": {"paths": None, "max_tokens": 5}})
    )

    assert merged.rag.paths == ["docs"]
    assert merged.rag.max_tokens == 5


@pytest.mark.parametrize(
    "plugin",
    [{"retrieval": {"k": None}}, {"retrieval": None}],
    ids=["null-key", "null-namespace"],
)
def test_null_value_inside_plugin_is_treated_as_omitted(plugin):
    merged = _template().merge(ProjectConfig.from_dict({"plugin": plugin}))

    assert merged.plugin["retrieval"] == {"k": 3, "mode": "dense"}


def test_code_built_sections_layer_per_key():
    """A config built in code has no presence record: a field counts as set
    when it differs from its default."""
    base = _template()

    merged = base.merge(
        ProjectConfig(
            rag=RagConfig(max_tokens=500),
            env={"B": "2"},
            plugin={"retrieval": {"k": 9}},
            subagent=SubagentConfig(max_concurrent=1),
        )
    )

    assert merged.rag.enabled is True
    assert merged.rag.paths == ["docs"]
    assert merged.rag.max_tokens == 500
    assert merged.env == {"A": "1", "B": "2"}
    assert merged.plugin["retrieval"] == {"k": 9, "mode": "dense"}
    assert merged.subagent.max_concurrent == 1
    assert merged.lessons.dirs == ["lessons"]


def test_section_keys_survive_chained_merges():
    """The presence record is carried through a merge, so a later explicit
    clear of a section key is still an override."""
    first = _template().merge(ProjectConfig(rag=RagConfig(max_tokens=500)))

    merged = first.merge(ProjectConfig.from_dict({"rag": {"paths": []}}))

    assert merged.rag.paths == []
    assert merged.rag.max_tokens == 500
    assert merged.rag.enabled is True


def test_legacy_context_selector_table_layers_per_key():
    merged = _template().merge(
        ProjectConfig.from_dict({"context_selector": {"max_selected": 3}})
    )

    assert merged.context.selector.max_selected == 3
    assert merged.context.selector.strategy == "rule"
    # The migrated table never set ``enabled``; the template's value stays.
    assert merged.context.enabled is True
    assert merged.context.budget == 0.5


@pytest.mark.parametrize("agent_data", [{}, {"avatar": "face.png"}])
def test_partial_agent_parsing_is_opt_in(agent_data):
    """Ordinary project files still require a name; merge overrides do not."""
    with pytest.raises(ValueError, match="name"):
        ProjectConfig.from_dict({"agent": agent_data.copy()})
    override = ProjectConfig.from_dict({"agent": agent_data.copy()}, partial=True)
    merged = ProjectConfig.from_dict({"agent": {"name": "Template"}}).merge(override)
    assert merged.agent is not None
    assert merged.agent.name == "Template"
    assert merged.agent.avatar == agent_data.get("avatar")


@pytest.mark.parametrize("write_config", [_merge_project_config, write_agent_config])
def test_partial_agent_fallback_name_preserves_metadata(tmp_path, write_config):
    override = ProjectConfig.from_dict({"agent": {"avatar": "face.png"}}, partial=True)
    write_config(tmp_path, "NewAgent", override)
    saved = tomlkit.parse((tmp_path / "gptme.toml").read_text())
    assert saved["agent"]["name"] == "NewAgent"
    assert saved["agent"]["avatar"] == "face.png"
