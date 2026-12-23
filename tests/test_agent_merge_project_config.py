"""Tests for gptme.toml handling when creating an agent from a template."""

from copy import deepcopy
from pathlib import Path

import pytest
import tomlkit

from gptme.agent.workspace import _merge_project_config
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


@pytest.mark.parametrize(
    "section", ["context", "rag", "lessons", "plugins", "subagent", "shell"]
)
def test_empty_section_table_keeps_template_section(tmp_path: Path, section: str):
    """``{"<section>": {}}`` declares no keys, so it clears nothing (like ``mcp``).

    ``hooks`` is excluded: a bare ``[hooks]`` clears the inherited scripts
    (gptme/gptme#6827, tests/test_config.py).
    """
    template = (
        HOOKED_TEMPLATE_TOML
        + "\n[context]\nenabled = true\n\n[rag]\nenabled = true\n"
        + '\n[lessons]\ndirs = ["lessons"]\n'
        + '\n[plugins]\npaths = ["plugins"]\nenabled = ["example"]\n'
        + "\n[subagent]\nmax_concurrent = 3\n"
        + "\n[shell]\nspool_quota_mb = 64\n"
    )
    (tmp_path / "gptme.toml").write_text(template)
    expected = ProjectConfig.from_dict(tomlkit.parse(template).unwrap()).to_dict()
    expected["agent"]["name"] = "X"

    _merge_project_config(
        tmp_path,
        "X",
        ProjectConfig.from_dict(
            {"agent": {"name": "X"}, section: {}}, workspace=tmp_path
        ),
    )

    written = _written(tmp_path)
    assert written == expected
    assert written["hooks"]["scripts"][0]["command"] == "echo started"
    assert written["context"]["enabled"] is True
    assert written["rag"]["enabled"] is True


@pytest.mark.parametrize(
    ("section", "extra"),
    [
        ("env", '[env]\nFOO = "1"\n'),
        ("plugin", "[plugin.retrieval]\nk = 3\n"),
    ],
)
def test_empty_table_keeps_template_env_and_plugin(
    tmp_path: Path, section: str, extra: str
):
    """``{"env": {}}`` / ``{"plugin": {}}`` declare no keys, like ``mcp = {}``.

    Exact payloads from the review finding: a template with ``[env] FOO = "1"``
    or ``[plugin.retrieval] k = 3``, plus an API object for the empty table.
    """
    template = HOOKED_TEMPLATE_TOML + extra
    (tmp_path / "gptme.toml").write_text(template)
    expected = ProjectConfig.from_dict(tomlkit.parse(template).unwrap()).to_dict()
    expected["agent"]["name"] = "X"

    _merge_project_config(
        tmp_path,
        "X",
        ProjectConfig.from_dict(
            {"agent": {"name": "X"}, section: {}}, workspace=tmp_path
        ),
    )

    written = _written(tmp_path)
    assert written == expected
    if section == "env":
        assert written["env"]["FOO"] == "1"
    elif section == "plugin":
        assert written["plugin"]["retrieval"]["k"] == 3


def test_clear_survives_chained_merge_with_code_built_config():
    """A parsed ``exclude = []`` still clears after a programmatic merge."""
    cleared = ProjectConfig.from_dict({"exclude": []})
    chained = cleared.merge(ProjectConfig(agent=AgentConfig(name="B")))
    assert chained.agent is not None and chained.agent.name == "B"

    base = ProjectConfig.from_dict({"exclude": ["generated/**"]})

    assert base.merge(chained).exclude == []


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
    "section", ["rag", "env", "plugin", "context", "plugins", "lessons"]
)
def test_empty_table_changes_nothing(section: str):
    """``{"mcp": {}}`` clears nothing; every other section but ``hooks`` agrees."""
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


@pytest.mark.parametrize(
    "payload",
    [
        {"context": {"budget": 0.5}},
        {"agent": {"name": "X"}},
        {"env": {"BAR": "2"}},
        {"lessons": {"dir": ["x"]}},
        {"hooks": {"script": []}},
        {"env": {"FOO": None}},
        {"mcp": {"enabled": None}},
        {"mcp": {"auto_start": None}},
        {"mcp": {"servers": None}},
        {"context_selector": {"max_selected": 3}},
        {"plugin": {"retrieval": {"k": None}}},
        {"plugin": {"retrieval": None}},
    ],
)
def test_review_payload_keeps_template_siblings(tmp_path: Path, payload: dict) -> None:
    """Use the actual agent-creation writer, then reload its TOML output."""
    template = """
[agent]
name = "MyAgent"
avatar = "avatar.png"
[agent.urls]
website = "https://example.com"
[context]
enabled = true
[context.selector]
max_candidates = 17
[env]
FOO = "1"
[lessons]
dirs = ["lessons"]
[[hooks.scripts]]
event = "session.start"
command = "echo started"
[mcp]
enabled = true
auto_start = true
[[mcp.servers]]
name = "local"
command = "local-server"
[plugin.retrieval]
k = 3
"""
    path = tmp_path / "gptme.toml"
    path.write_text(template)
    _merge_project_config(
        tmp_path, "MyAgent", ProjectConfig.from_dict(deepcopy(payload))
    )
    written = tomlkit.parse(path.read_text())
    assert written["context"]["enabled"] is True
    assert written["context"]["selector"]["max_candidates"] == 17
    assert written["agent"]["avatar"] == "avatar.png"
    assert written["agent"]["urls"]["website"] == "https://example.com"
    assert written["env"]["FOO"] == "1"
    assert written["lessons"]["dirs"] == ["lessons"]
    assert written["hooks"]["scripts"][0]["command"] == "echo started"
    assert written["mcp"]["enabled"] is True
    assert written["mcp"]["auto_start"] is True
    assert written["mcp"]["servers"][0]["name"] == "local"
    assert written["plugin"]["retrieval"]["k"] == 3
    if "budget" in payload.get("context", {}):
        assert written["context"]["budget"] == 0.5
    if "BAR" in payload.get("env", {}):
        assert written["env"]["BAR"] == "2"


def test_explicit_context_disable_survives_layer_and_write(tmp_path: Path) -> None:
    path = tmp_path / "gptme.toml"
    path.write_text("[context]\nenabled = true\nbudget = 0.5\n")
    _merge_project_config(
        tmp_path, "MyAgent", ProjectConfig.from_dict({"context": {"enabled": False}})
    )
    written = tomlkit.parse(path.read_text())
    assert written["context"]["enabled"] is False
    assert written["context"]["budget"] == 0.5


@pytest.mark.parametrize("payload", [{"exclude": []}, {"context": {"enabled": False}}])
def test_programmatic_base_keeps_parsed_clear_on_remerge(payload: dict) -> None:
    composed = ProjectConfig().merge(ProjectConfig.from_dict(deepcopy(payload)))
    template = ProjectConfig.from_dict(
        {"exclude": ["generated/**"], "context": {"enabled": True}}
    )
    result = template.merge(composed)
    if "exclude" in payload:
        assert result.exclude == []
    else:
        assert result.context.enabled is False
        assert result.to_dict()["context"]["enabled"] is False


def test_mcp_roundtrip_keeps_omitted_servers() -> None:
    partial = ProjectConfig.from_dict({"mcp": {"enabled": False}})
    roundtripped = ProjectConfig.from_dict(
        tomlkit.parse(tomlkit.dumps(partial.to_dict())).unwrap()
    )
    template = ProjectConfig.from_dict(
        {"mcp": {"enabled": True, "servers": [{"name": "local", "command": "local"}]}}
    )
    result = template.merge(roundtripped)
    assert result.mcp is not None
    assert result.mcp.enabled is False
    assert [s.name for s in result.mcp.servers] == ["local"]
