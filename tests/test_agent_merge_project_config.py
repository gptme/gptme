"""Tests for gptme.toml handling when creating an agent from a template."""

from pathlib import Path

import pytest
import tomlkit

from gptme.agent.workspace import _merge_project_config
from gptme.config.models import AgentConfig, ProjectConfig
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
    "section", ["hooks", "context", "rag", "lessons", "plugins", "subagent", "shell"]
)
def test_empty_section_table_keeps_template_section(tmp_path: Path, section: str):
    """``{"<section>": {}}`` declares no keys, so it clears nothing (like ``mcp``)."""
    template = (
        HOOKED_TEMPLATE_TOML + "\n[context]\nenabled = true\n\n[rag]\nenabled = true\n"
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
