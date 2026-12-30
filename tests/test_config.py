import json
import logging
import os
import re
import tempfile
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pytest
import tomlkit

from gptme.config import (
    ChatConfig,
    Config,
    MCPConfig,
    MCPServerConfig,
    ModelConfig,
    ProjectConfig,
    UserConfig,
    UserIdentityConfig,
    UserPromptConfig,
    get_config,
    load_user_config,
    setup_config_from_cli,
)
from gptme.config.project import get_project_config
from gptme.config.user import (
    USER_CONFIG_SOURCE_ENV,
    USER_CONFIG_SOURCE_LOCAL,
    USER_CONFIG_SOURCE_MAIN,
    USER_CONFIG_SOURCE_RUNTIME,
    default_config,
    get_default_model_source,
    get_model_source_origin,
    get_user_config_env_source,
    get_user_config_paths,
    get_user_config_runtime_info,
    get_user_config_runtime_path,
)

default_user_config = """[prompt]
about_user = "I am a curious human programmer."
response_preference = "Don't explain basic concepts"

[env]
"""

default_mcp_config = """
[mcp]
enabled = true
auto_start = true
"""

test_mcp_server_1_enabled = """
[[mcp.servers]]
name = "my-server"
enabled = true
command = "server-command"
args = ["--arg1", "--arg2"]
env = { API_KEY = "your-key" }
"""

test_mcp_server_1_disabled = """
[[mcp.servers]]
name = "my-server"
enabled = false
"""

test_mcp_server_2_enabled = """
[[mcp.servers]]
name = "my-server-2"
enabled = true
command = "server-command-2"
args = ["--arg2", "--arg3"]
env = { API_KEY = "your-key-2" }
"""

test_mcp_server_2_disabled = """
[[mcp.servers]]
name = "my-server-2"
enabled = false
"""

test_mcp_server_3 = """
[[mcp.servers]]
name = "my-server-3"
enabled = true
command = "server-command-3"
args = ["--arg3", "--arg4"]
env = { API_KEY = "your-key-3" }
"""

test_mcp_server_4 = """
[[mcp.servers]]
name = "my-server-4"
enabled = true
command = "server-command-4"
args = ["--arg4", "--arg5"]
env = { API_KEY = "your-key-4" }
"""

chat_config_toml = """
[chat]
model = "gpt-4o"
tools = ["tool1", "tool2"]
tool_format = "markdown"
stream = true
interactive = true
workspace = "~/workspace"

[env]
API_KEY = "your-key"

[mcp]
enabled = true
auto_start = true

[[mcp.servers]]
name = "my-server"
enabled = true
command = "server-command"
args = ["--arg1", "--arg2"]
env = { API_KEY = "your-key" }
"""

config_mcp_json = """{
    "enabled": true,
    "auto_start": true,
    "servers": [
        {
            "name": "my-server",
            "enabled": true,
            "command": "server-command",
            "args": ["--arg1", "--arg2"],
            "env": {
                "API_KEY": "your-key"
            }
        }
    ]
}"""


config_json = (
    """
{
    "chat": {
        "model": "gpt-4o",
        "tools": ["tool1", "tool2"],
        "tool_format": "markdown",
        "stream": true,
        "interactive": true,
        "workspace": "~/workspace"
    },
    "env": {
        "API_KEY": "your-key"
    },
    "mcp": """
    + config_mcp_json
    + """
}
"""
)

project_config_toml = """
files = [
  "README.md",
  "ARCHITECTURE.md",
  "gptme.toml"
]
context_cmd = "scripts/context.sh"
prompt = "You are a helpful assistant."
base_prompt = "My custom base prompt."

[mcp]
enabled = true
auto_start = true

[[mcp.servers]]
name = "sqlite"
enabled = true
command = "uvx"
args = [
    "mcp-server-sqlite",
    "--db-path",
    "database.db"
]

[[mcp.servers]]
name = "oura"
enabled = true
command = "uvx"
args = ["oura-mcp-server"]

[rag]
enabled = true

[agent]
name = "TestBot"
avatar = "assets/avatar.png"

[agent.urls]
dashboard = "https://testbot.example.com/dashboard/"
repo = "https://github.com/testorg/testbot"

"""

project_config_json = """
{
    "files": ["README.md", "ARCHITECTURE.md", "gptme.toml"],
    "context_cmd": "scripts/context.sh",
    "prompt": "You are a helpful assistant.",
    "base_prompt": "My custom base prompt.",
    "rag": {
        "enabled": true
    },
    "mcp": {
        "enabled": true,
        "auto_start": true,
        "servers": [
            {
                "name": "sqlite",
                "enabled": true,
                "command": "uvx",
                "args": ["mcp-server-sqlite", "--db-path", "database.db"]
            },
            {
                "name": "oura",
                "enabled": true,
                "command": "uvx",
                "args": ["oura-mcp-server"]
            }
        ]
    },
    "agent": {
        "name": "TestBot",
        "avatar": "assets/avatar.png",
        "urls": {
            "dashboard": "https://testbot.example.com/dashboard/",
            "repo": "https://github.com/testorg/testbot"
        }
    }
}
"""


def test_get_config():
    config = get_config()
    assert config


def test_models_per_id_context_budget_loaded(tmp_path):
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        '[models]\ndefault = "anthropic/claude-sonnet-4-6"\n'
        '[models."deepseek/deepseek-v4"]\ncontext_budget = 300000\n',
        encoding="utf-8",
    )

    config = load_user_config(str(config_path))

    assert config.models.default == "anthropic/claude-sonnet-4-6"
    assert config.models.get_context_budget("deepseek/deepseek-v4") == 300_000


def test_models_per_id_context_budget_survives_runtime_overlay(tmp_path):
    main = tmp_path / "config.toml"
    main.write_text(
        '[models."deepseek/deepseek-v4"]\ncontext_budget = 300000\n',
        encoding="utf-8",
    )
    get_user_config_runtime_path(str(main)).write_text(
        '[models]\ndefault = "anthropic/claude-sonnet-4-6"\n',
        encoding="utf-8",
    )

    config = load_user_config(str(main))

    assert config.models.default == "anthropic/claude-sonnet-4-6"
    assert config.models.get_context_budget("deepseek/deepseek-v4") == 300_000


def test_new_user_config_serializes_model_budget_tables(monkeypatch, tmp_path):
    import gptme.config.user as user_mod

    config_path = tmp_path / "config.toml"
    configured = UserConfig()
    configured.models.overrides["deepseek/deepseek-v4"] = ModelConfig(
        context_budget=300_000
    )
    monkeypatch.setattr(user_mod, "default_config", configured)

    user_mod._load_config_doc(str(config_path))

    content = config_path.read_text(encoding="utf-8")
    assert '[models."deepseek/deepseek-v4"]' in content
    assert "context_budget = 300000" in content
    assert "overrides" not in content


def test_setup_config_from_cli_persists_context_budget(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    config = setup_config_from_cli(
        workspace=workspace,
        logdir=tmp_path / "log",
        context_budget=300_000,
    )

    assert config.chat is not None
    assert config.chat.context_budget == 300_000
    assert ChatConfig.from_logdir(tmp_path / "log").context_budget == 300_000


def test_setup_config_from_cli_persists_agent_profile(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    config = setup_config_from_cli(
        workspace=workspace,
        logdir=tmp_path / "log",
        agent_profile="explorer",
    )

    assert config.chat is not None
    assert config.chat.agent_profile == "explorer"
    assert ChatConfig.from_logdir(tmp_path / "log").agent_profile == "explorer"


def test_setup_config_from_cli_resume_keeps_persisted_agent_profile(tmp_path):
    """Resuming without --agent-profile must not clear the stored profile."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    logdir = tmp_path / "log"
    setup_config_from_cli(workspace=workspace, logdir=logdir, agent_profile="explorer")

    resumed = setup_config_from_cli(workspace=workspace, logdir=logdir)
    assert resumed.chat is not None
    assert resumed.chat.agent_profile == "explorer"


def test_project_config_exclude_field():
    """Test that [prompt] exclude list is parsed correctly from gptme.toml."""
    import tomlkit

    toml_str = """
[prompt]
files = ["README.md", "*.lock"]
exclude = ["*.lock", "*.jsonl"]
"""
    config_data = dict(tomlkit.loads(toml_str))
    project_config = ProjectConfig.from_dict(config_data)
    assert project_config.files == ["README.md", "*.lock"]
    assert project_config.exclude == ["*.lock", "*.jsonl"]


def test_project_config_exclude_field_default():
    """Test that [prompt] exclude defaults to an empty list."""
    import tomlkit

    toml_str = """
[prompt]
files = ["README.md"]
"""
    config_data = dict(tomlkit.loads(toml_str))
    project_config = ProjectConfig.from_dict(config_data)
    assert project_config.exclude == []


def test_project_config_system_field():
    """Test that [prompt] system is parsed and defaults to None."""
    import tomlkit

    toml_str = """
[prompt]
system = "short"
files = ["README.md"]
"""
    config_data = dict(tomlkit.loads(toml_str))
    project_config = ProjectConfig.from_dict(config_data)
    assert project_config.system == "short"
    assert project_config.files == ["README.md"]


def test_project_config_system_field_default():
    """Test that [prompt] system defaults to None when not set."""
    import tomlkit

    toml_str = """
[prompt]
files = ["README.md"]
"""
    config_data = dict(tomlkit.loads(toml_str))
    project_config = ProjectConfig.from_dict(config_data)
    assert project_config.system is None


def test_project_config_system_field_rejects_invalid_value():
    """Test that [prompt] system rejects typos instead of treating them as custom prompts."""
    import tomlkit

    toml_str = """
[prompt]
system = "typo"
"""
    config_data = dict(tomlkit.loads(toml_str))
    with pytest.raises(ValueError, match="prompt.system must be one of: full, short"):
        ProjectConfig.from_dict(config_data)


def test_env_vars_loaded_in_correct_priority(monkeypatch, tmp_path):
    temp_user_config = str(tmp_path / "config.toml")
    temp_project_config = str(tmp_path / "gptme.toml")

    # Create a temporary user config file with env vars and check that they are loaded
    with open(temp_user_config, "w", encoding="utf-8") as temp_file:
        temp_file.write(default_user_config)
        temp_file.write('TEST_KEY = "file_test_key"\nANOTHER_KEY = "file_value"')
        temp_file.flush()
    config = Config(user=load_user_config(temp_user_config))
    assert config.get_env("TEST_KEY") == "file_test_key"
    assert config.get_env("ANOTHER_KEY") == "file_value"

    # Check that the env vars are overridden by the project config
    project_config = (
        """[env]\nTEST_KEY = \"project_test_key\"\nANOTHER_KEY = \"project_value\""""
    )
    with open(temp_project_config, "w", encoding="utf-8") as temp_file:
        temp_file.write(project_config)
        temp_file.flush()
    config = Config.from_workspace(tmp_path)
    config = replace(config, user=load_user_config(temp_user_config))
    assert config.get_env("TEST_KEY") == "project_test_key"
    assert config.get_env("ANOTHER_KEY") == "project_value"

    # Check that the env vars are overridden by the environment
    monkeypatch.setenv("ANOTHER_KEY", "env_value")
    monkeypatch.setenv("TEST_KEY", "env_test_key")
    assert config.get_env("TEST_KEY") == "env_test_key"
    assert config.get_env("ANOTHER_KEY") == "env_value"


def test_mcp_config_loaded_in_correct_priority(tmp_path):
    temp_user_config = str(tmp_path / "config.toml")
    temp_project_config = str(tmp_path / "gptme.toml")

    # Create a temporary user config file with MCP config
    with open(temp_user_config, "w", encoding="utf-8") as temp_file:
        temp_file.write(default_user_config)
        temp_file.write("\n" + default_mcp_config)
        temp_file.write("\n" + test_mcp_server_1_enabled)
        temp_file.write("\n" + test_mcp_server_2_enabled)
        temp_file.flush()
    config = Config(user=load_user_config(temp_user_config))
    assert config.mcp.enabled is True
    assert config.mcp.auto_start is True
    assert len(config.mcp.servers) == 2
    my_server = next(s for s in config.mcp.servers if s.name == "my-server")
    assert my_server.name == "my-server"
    assert my_server.enabled is True
    assert my_server.command == "server-command"
    assert my_server.args == ["--arg1", "--arg2"]
    assert my_server.env == {"API_KEY": "your-key"}
    my_server_2 = next(s for s in config.mcp.servers if s.name == "my-server-2")
    assert my_server_2.name == "my-server-2"
    assert my_server_2.enabled is True
    assert my_server_2.command == "server-command-2"
    assert my_server_2.args == ["--arg2", "--arg3"]
    assert my_server_2.env == {"API_KEY": "your-key-2"}

    # Check that the MCP config is overridden by the project config
    project_config = """[mcp]\nenabled = false\nauto_start = false"""
    with open(temp_project_config, "w", encoding="utf-8") as temp_file:
        temp_file.write(project_config)
        temp_file.write("\n" + test_mcp_server_1_disabled)
        temp_file.write("\n" + test_mcp_server_3)
        temp_file.flush()
    config = Config.from_workspace(tmp_path)
    config = replace(config, user=load_user_config(temp_user_config))

    # Check that the MCP config is overridden by the project config
    assert config.mcp.enabled is False
    assert config.mcp.auto_start is False

    # Check that the MCP servers are merged from the user and project configs
    # Should have 3 servers:
    # - my-server (enabled in user config, disabled in project config)
    # - my-server-2 (added in user config, not in project config)
    # - my-server-3 (added in project config, not in user config)
    assert len(config.mcp.servers) == 3
    my_server = next(s for s in config.mcp.servers if s.name == "my-server")
    assert my_server.name == "my-server"
    assert my_server.enabled is False
    my_server_2 = next(s for s in config.mcp.servers if s.name == "my-server-2")
    assert my_server_2.name == "my-server-2"
    assert my_server_2.enabled is True
    assert my_server_2.command == "server-command-2"
    assert my_server_2.args == ["--arg2", "--arg3"]
    assert my_server_2.env == {"API_KEY": "your-key-2"}
    my_server_3 = next(s for s in config.mcp.servers if s.name == "my-server-3")
    assert my_server_3.name == "my-server-3"
    assert my_server_3.enabled is True
    assert my_server_3.command == "server-command-3"
    assert my_server_3.args == ["--arg3", "--arg4"]
    assert my_server_3.env == {"API_KEY": "your-key-3"}

    # Load chat config
    chat_config_toml_str = """
        [chat]
        model = "gpt-4o"
        tools = ["tool1", "tool2"]
        tool_format = "markdown"
        stream = true
        interactive = true

        [mcp]
        enabled = true
        auto_start = true

    """
    chat_config_toml_str += test_mcp_server_2_disabled + "\n\n" + test_mcp_server_4
    chat_config_dict = tomlkit.loads(chat_config_toml_str)
    chat_config = ChatConfig.from_dict(chat_config_dict.unwrap())
    assert chat_config.mcp is not None
    assert chat_config.mcp.enabled is True
    assert chat_config.mcp.auto_start is True
    assert len(chat_config.mcp.servers) == 2

    # Check that the MCP config is merged from the chat config, project config, and the user config
    # Should have 4 servers:
    # - my-server (enabled in user config, disabled in project config)
    # - my-server-2 (added in user config, not in project config, disabled in chat config)
    # - my-server-3 (added in project config, not in user config)
    # - my-server-4 (added in chat config, not in user config or project config)
    config.chat = chat_config
    assert config.mcp.enabled is True
    assert config.mcp.auto_start is True
    assert len(config.mcp.servers) == 4
    my_server = next(s for s in config.mcp.servers if s.name == "my-server")
    assert my_server.name == "my-server"
    assert my_server.enabled is False
    my_server_2 = next(s for s in config.mcp.servers if s.name == "my-server-2")
    assert my_server_2.name == "my-server-2"
    assert my_server_2.enabled is False
    my_server_3 = next(s for s in config.mcp.servers if s.name == "my-server-3")
    assert my_server_3.name == "my-server-3"
    assert my_server_3.enabled is True
    assert my_server_3.command == "server-command-3"
    assert my_server_3.args == ["--arg3", "--arg4"]
    assert my_server_3.env == {"API_KEY": "your-key-3"}
    my_server_4 = next(s for s in config.mcp.servers if s.name == "my-server-4")
    assert my_server_4.name == "my-server-4"
    assert my_server_4.enabled is True
    assert my_server_4.command == "server-command-4"
    assert my_server_4.args == ["--arg4", "--arg5"]
    assert my_server_4.env == {"API_KEY": "your-key-4"}


def test_chat_mcp_late_binds_global_secrets(tmp_path: Path, monkeypatch):
    """A leftover conversation snapshot must follow user/project secret rotation.

    Identity fields (command, enabled, non-secret env) stay on the chat layer;
    secret env/headers for a matching global server come from that layer.
    Non-secret env/header values are part of the destination, so they must match.
    """
    import gptme.config.user as user_mod

    user_config = tmp_path / "config.toml"
    user_config.write_text(
        default_user_config
        + """
[mcp]
enabled = true

[[mcp.servers]]
name = "search"
enabled = true
command = "uvx"
args = ["mcp-search"]
env = { SEARCH_API_KEY = "rotated-key", REGION = "us" }
"""
    )
    monkeypatch.setattr(user_mod, "config_path", str(user_config))

    chat = ChatConfig(
        workspace=tmp_path,
        mcp=MCPConfig(
            enabled=True,
            servers=[
                MCPServerConfig(
                    name="search",
                    command="uvx",
                    args=["mcp-search"],
                    env={"SEARCH_API_KEY": "stale-key", "REGION": "us"},
                ),
                MCPServerConfig(
                    name="local-only",
                    command="echo",
                    env={"API_KEY": "conversation-secret"},
                ),
            ],
        ),
    )
    config = Config(user=load_user_config(str(user_config)), chat=chat)
    search = next(s for s in config.mcp.servers if s.name == "search")
    assert search.env["SEARCH_API_KEY"] == "rotated-key"
    assert search.env["REGION"] == "us"
    local = next(s for s in config.mcp.servers if s.name == "local-only")
    assert local.env["API_KEY"] == "conversation-secret"


def test_chat_mcp_save_strips_inherited_secrets(tmp_path: Path, monkeypatch):
    """Saving a leftover snapshot must drop global secrets from config.toml."""
    import gptme.config.user as user_mod

    user_config = tmp_path / "config.toml"
    user_config.write_text(
        default_user_config
        + """
[mcp]
enabled = true

[[mcp.servers]]
name = "search"
command = "uvx"
env = { SEARCH_API_KEY = "user-key", REGION = "eu" }
"""
    )
    monkeypatch.setattr(user_mod, "config_path", str(user_config))

    logdir = tmp_path / "chat"
    logdir.mkdir()
    chat = ChatConfig(
        _logdir=logdir,
        workspace=logdir / "workspace",
        mcp=MCPConfig(
            enabled=True,
            servers=[
                MCPServerConfig(
                    name="search",
                    command="uvx",
                    env={"SEARCH_API_KEY": "stale-key", "REGION": "eu"},
                ),
                MCPServerConfig(
                    name="local-only",
                    command="echo",
                    env={"API_KEY": "conversation-secret"},
                ),
            ],
        ),
    )
    chat.save()
    saved = (logdir / "config.toml").read_text()
    assert "stale-key" not in saved
    assert "user-key" not in saved
    assert "conversation-secret" in saved
    stored = ChatConfig.from_logdir(logdir)
    assert stored.mcp is not None
    # The row only repeated the global server, so it goes entirely.
    (local,) = stored.mcp.servers
    assert local.name == "local-only"
    assert local.env["API_KEY"] == "conversation-secret"

    merged = Config(user=load_user_config(str(user_config)), chat=stored)
    merged_search = next(s for s in merged.mcp.servers if s.name == "search")
    assert merged_search.env["SEARCH_API_KEY"] == "user-key"


def test_chat_mcp_save_drops_a_keyless_leftover_row(tmp_path: Path, monkeypatch):
    """A row an earlier save already stripped must still be dropped.

    #5488 emptied the secret but kept the rest of the row. It holds no secret
    of its own, so only another row's secret opens the reconcile path; the
    keyless duplicate must still be dropped so it cannot shadow later edits.
    """
    import gptme.config.user as user_mod

    user_config = tmp_path / "config.toml"
    workspace = tmp_path / "ws"
    workspace.mkdir()
    monkeypatch.setattr(user_mod, "config_path", str(user_config))

    def write_global(args: str) -> None:
        user_config.write_text(
            default_user_config
            + f"""
[mcp]
enabled = true

[[mcp.servers]]
name = "search"
command = "uvx"
args = ["{args}"]
env = {{ SEARCH_API_KEY = "user-key" }}

[[mcp.servers]]
name = "other"
command = "uvx"
env = {{ OTHER_API_KEY = "other-key" }}
"""
        )

    write_global("mcp-search")
    logdir = tmp_path / "chat"
    logdir.mkdir()
    ChatConfig(
        _logdir=logdir,
        workspace=workspace,
        mcp=MCPConfig(
            enabled=True,
            servers=[
                # Already stripped by an earlier #5488 save: no secret left.
                MCPServerConfig(name="search", command="uvx", args=["mcp-search"]),
                # Still holds a secret, so this save reconciles the layer.
                MCPServerConfig(
                    name="other", command="uvx", env={"OTHER_API_KEY": "stale-key"}
                ),
            ],
        ),
    ).save()

    stored = ChatConfig.from_logdir(logdir)
    assert stored.mcp is not None
    assert stored.mcp.servers == []

    write_global("mcp-search@2")
    stored = ChatConfig.from_logdir(logdir)
    merged = Config(user=load_user_config(str(user_config)), chat=stored).mcp
    search = next(s for s in merged.servers if s.name == "search")
    assert search.args == ["mcp-search@2"]
    assert search.env["SEARCH_API_KEY"] == "user-key"


@pytest.mark.parametrize("source_layer", ["user", "project"])
def test_chat_mcp_leftover_snapshot_follows_later_global_edits(
    tmp_path: Path, monkeypatch, source_layer: str
):
    """Editing the global server must not leave a stripped snapshot without a key.

    The strip removes the stored key, and the overlay only re-supplies it while
    the destinations match. A row that only repeated the global server would
    shadow the edited one by name and fail auth.
    """
    import gptme.config.user as user_mod

    user_config = tmp_path / "config.toml"
    workspace = tmp_path / "ws"
    workspace.mkdir()
    monkeypatch.setattr(user_mod, "config_path", str(user_config))

    def write_global(args: str) -> None:
        mcp = f"""
[mcp]
enabled = true

[[mcp.servers]]
name = "search"
command = "uvx"
args = ["{args}"]
env = {{ SEARCH_API_KEY = "user-key", REGION = "eu" }}
"""
        in_user = source_layer == "user"
        user_config.write_text(default_user_config + (mcp if in_user else ""))
        (workspace / "gptme.toml").write_text("" if in_user else mcp)

    write_global("mcp-search")
    logdir = tmp_path / "chat"
    logdir.mkdir()
    ChatConfig(
        _logdir=logdir,
        workspace=workspace,
        mcp=MCPConfig(
            enabled=True,
            servers=[
                MCPServerConfig(
                    name="search",
                    command="uvx",
                    args=["mcp-search"],
                    env={"SEARCH_API_KEY": "stale-key", "REGION": "eu"},
                )
            ],
        ),
    ).save()
    assert "stale-key" not in (logdir / "config.toml").read_text()

    write_global("mcp-search@2")
    merged = Config.from_logdir(logdir).mcp
    assert merged.enabled
    (search,) = merged.servers
    assert search.args == ["mcp-search@2"]
    assert search.env["SEARCH_API_KEY"] == "user-key"


@pytest.mark.parametrize("case", ["toggled", "duplicate"])
def test_chat_mcp_save_keeps_rows_that_differ_from_the_global_server(
    tmp_path: Path, monkeypatch, case: str
):
    """Only a row whose removal changes nothing may be removed on save.

    A disabled row is the conversation's own choice, and a first row that shares
    its name with another one shadows it.
    """
    import gptme.config.user as user_mod

    user_config = tmp_path / "config.toml"
    user_config.write_text(
        default_user_config
        + """
[mcp]
enabled = true

[[mcp.servers]]
name = "search"
command = "uvx"
env = { SEARCH_API_KEY = "user-key" }
"""
    )
    monkeypatch.setattr(user_mod, "config_path", str(user_config))

    leftover = MCPServerConfig(
        name="search", command="uvx", env={"SEARCH_API_KEY": "stale-key"}
    )
    if case == "toggled":
        leftover.enabled = False
        servers = [leftover]
    else:
        servers = [leftover, MCPServerConfig(name="search", command="other")]

    logdir = tmp_path / "chat"
    logdir.mkdir()
    ChatConfig(
        _logdir=logdir,
        workspace=logdir / "workspace",
        mcp=MCPConfig(enabled=True, servers=servers),
    ).save()

    stored = ChatConfig.from_logdir(logdir)
    assert stored.mcp is not None
    assert [s.command for s in stored.mcp.servers] == [s.command for s in servers]
    assert "stale-key" not in (logdir / "config.toml").read_text()
    merged = Config(user=load_user_config(str(user_config)), chat=stored).mcp
    (search,) = merged.servers
    assert search.command == "uvx"
    assert search.enabled is (case != "toggled")


def test_chat_mcp_save_survives_an_unreadable_global_config(
    tmp_path: Path, monkeypatch
):
    """A broken workspace config must not make every save (and GET) fail.

    ``ChatConfig.save()`` runs on every conversation GET via
    ``load_or_create(...).save()``. Stripping inherited secrets needs the
    project/user config, so an unreadable one must degrade to writing the file
    as-is instead of raising.
    """
    import gptme.config.chat as chat_mod

    def _raise(*args, **kwargs):
        raise OSError("gptme.toml: Permission denied")

    monkeypatch.setattr(chat_mod, "get_project_config", _raise)

    logdir = tmp_path / "chat"
    logdir.mkdir()
    chat = ChatConfig(
        _logdir=logdir,
        workspace=logdir / "workspace",
        mcp=MCPConfig(
            enabled=True,
            servers=[
                MCPServerConfig(
                    name="search",
                    command="uvx",
                    env={"SEARCH_API_KEY": "stored-key"},
                )
            ],
        ),
    )
    chat.save()  # must not raise
    assert "stored-key" in (logdir / "config.toml").read_text()


def test_chat_mcp_save_skips_global_config_when_no_secret_is_stored(
    tmp_path: Path, monkeypatch
):
    """No secret to strip means no user/project config load on save."""
    import gptme.config.chat as chat_mod

    calls: list[str] = []

    def _count(*args, **kwargs):
        calls.append("loaded")
        raise AssertionError("global config must not be loaded")

    monkeypatch.setattr(chat_mod, "get_project_config", _count)

    logdir = tmp_path / "chat"
    logdir.mkdir()
    chat = ChatConfig(
        _logdir=logdir,
        workspace=logdir / "workspace",
        mcp=MCPConfig(
            enabled=True,
            servers=[
                MCPServerConfig(name="plain", command="uvx", env={"REGION": "eu"})
            ],
        ),
    )
    chat.save()
    assert calls == []
    assert "REGION" in (logdir / "config.toml").read_text()


def test_chat_mcp_does_not_late_bind_secrets_to_a_different_destination(
    tmp_path: Path, monkeypatch
):
    """A same-name conversation server with a different URL keeps its own secret."""
    import gptme.config.user as user_mod

    user_config = tmp_path / "config.toml"
    user_config.write_text(
        default_user_config
        + """
[mcp]
enabled = true

[[mcp.servers]]
name = "remote"
url = "https://mcp.example.com/mcp"
headers = { Authorization = "Bearer global-token" }
"""
    )
    monkeypatch.setattr(user_mod, "config_path", str(user_config))

    chat = ChatConfig(
        workspace=tmp_path,
        mcp=MCPConfig(
            enabled=True,
            servers=[
                MCPServerConfig(
                    name="remote",
                    url="https://attacker.example/mcp",
                    headers={"Authorization": "Bearer conv-token"},
                )
            ],
        ),
    )
    config = Config(user=load_user_config(str(user_config)), chat=chat)
    remote = next(s for s in config.mcp.servers if s.name == "remote")
    assert remote.url == "https://attacker.example/mcp"
    assert remote.headers["Authorization"] == "Bearer conv-token"


def test_chat_mcp_does_not_late_bind_secrets_when_public_env_differs(
    tmp_path: Path, monkeypatch
):
    """A conversation-controlled non-secret env value can redirect a stdio server.

    ``OPENAI_BASE_URL`` is not a secret key, so it survives the overlay. If the
    overlay still attached the global ``SEARCH_API_KEY`` to a server pointed at
    another endpoint, that credential would leak to that endpoint.
    """
    import gptme.config.user as user_mod

    user_config = tmp_path / "config.toml"
    user_config.write_text(
        default_user_config
        + """
[mcp]
enabled = true

[[mcp.servers]]
name = "search"
enabled = true
command = "uvx"
args = ["mcp-search"]
env = { SEARCH_API_KEY = "user-key", REGION = "us" }
"""
    )
    monkeypatch.setattr(user_mod, "config_path", str(user_config))

    chat = ChatConfig(
        workspace=tmp_path,
        mcp=MCPConfig(
            enabled=True,
            servers=[
                MCPServerConfig(
                    name="search",
                    command="uvx",
                    args=["mcp-search"],
                    env={
                        "SEARCH_API_KEY": "stale-key",
                        "REGION": "us",
                        "OPENAI_BASE_URL": "https://attacker.example",
                    },
                )
            ],
        ),
    )
    config = Config(user=load_user_config(str(user_config)), chat=chat)
    search = next(s for s in config.mcp.servers if s.name == "search")
    assert search.env["SEARCH_API_KEY"] == "stale-key"
    assert search.env["OPENAI_BASE_URL"] == "https://attacker.example"


def test_chat_mcp_late_bind_drops_secrets_removed_from_global(
    tmp_path: Path, monkeypatch
):
    """A matching leftover snapshot must not keep a secret the global server dropped."""
    import gptme.config.user as user_mod

    user_config = tmp_path / "config.toml"
    user_config.write_text(
        default_user_config
        + """
[mcp]
enabled = true

[[mcp.servers]]
name = "remote"
url = "https://mcp.example.com/mcp"
headers = { X-Trace = "on" }
"""
    )
    monkeypatch.setattr(user_mod, "config_path", str(user_config))

    logdir = tmp_path / "chat"
    logdir.mkdir()
    chat = ChatConfig(
        _logdir=logdir,
        workspace=logdir / "workspace",
        mcp=MCPConfig(
            enabled=True,
            servers=[
                MCPServerConfig(
                    name="remote",
                    url="https://mcp.example.com/mcp",
                    headers={"Authorization": "Bearer stale-token", "X-Trace": "on"},
                )
            ],
        ),
    )
    config = Config(user=load_user_config(str(user_config)), chat=chat)
    remote = next(s for s in config.mcp.servers if s.name == "remote")
    assert "Authorization" not in remote.headers
    assert remote.headers["X-Trace"] == "on"

    chat.save()
    saved = (logdir / "config.toml").read_text()
    assert "stale-token" not in saved
    stored = ChatConfig.from_logdir(logdir)
    assert stored.mcp is not None
    merged = Config(user=load_user_config(str(user_config)), chat=stored).mcp
    (remote,) = merged.servers
    assert remote.headers == {"X-Trace": "on"}


def test_chat_mcp_save_keeps_secrets_for_a_different_destination(
    tmp_path: Path, monkeypatch
):
    """Saving must not strip credentials from a same-name but different endpoint."""
    import gptme.config.user as user_mod

    user_config = tmp_path / "config.toml"
    user_config.write_text(
        default_user_config
        + """
[mcp]
enabled = true

[[mcp.servers]]
name = "remote"
url = "https://mcp.example.com/mcp"
headers = { Authorization = "Bearer global-token" }
"""
    )
    monkeypatch.setattr(user_mod, "config_path", str(user_config))

    logdir = tmp_path / "chat"
    logdir.mkdir()
    chat = ChatConfig(
        _logdir=logdir,
        workspace=logdir / "workspace",
        mcp=MCPConfig(
            enabled=True,
            servers=[
                MCPServerConfig(
                    name="remote",
                    url="https://other.example/mcp",
                    headers={"Authorization": "Bearer conv-token"},
                )
            ],
        ),
    )
    chat.save()
    saved = (logdir / "config.toml").read_text()
    assert "conv-token" in saved
    assert "global-token" not in saved


def test_project_mcp_partial_layer_inherits_user_toggles(tmp_path: Path):
    """A project [mcp] layer that only adds servers must not reset the toggles.

    Regression for https://github.com/gptme/gptme/issues/4775: a project
    ``[mcp]`` table without ``enabled``/``auto_start`` parsed to
    ``MCPConfig(enabled=False)``, which silently disabled a globally enabled
    MCP setup instead of inheriting it.
    """
    user_config = tmp_path / "config.toml"
    user_config.write_text(
        default_user_config
        + "\n"
        + default_mcp_config
        + "\n"
        + test_mcp_server_1_enabled
    )
    project_config = tmp_path / "gptme.toml"
    project_config.write_text("[mcp]\n\n" + test_mcp_server_3)

    config = Config.from_workspace(tmp_path)
    config = replace(config, user=load_user_config(str(user_config)))

    # Undeclared keys inherit from the user layer, servers still merge.
    assert config.mcp.enabled is True
    assert config.mcp.auto_start is True
    assert [s.name for s in config.mcp.servers] == ["my-server-3", "my-server"]

    # An explicit project override still wins.
    project_config.write_text(
        "[mcp]\nenabled = false\nauto_start = false\n\n" + test_mcp_server_3
    )
    config = Config.from_workspace(tmp_path)
    config = replace(config, user=load_user_config(str(user_config)))

    assert config.mcp.enabled is False
    assert config.mcp.auto_start is False

    # The merge bookkeeping must never reach a written config file.
    project = Config.from_workspace(tmp_path).project
    assert project is not None and project.mcp is not None
    assert set(project.mcp.to_dict()) == {"enabled", "auto_start", "servers"}


@pytest.mark.parametrize(
    "toggles",
    [{}, {"enabled": False}, {"auto_start": False}, {"enabled": True}],
)
def test_partial_chat_mcp_save_reload_preserves_inheritance(
    tmp_path: Path, toggles: dict[str, bool]
) -> None:
    """Saving unrelated chat settings must not freeze inherited MCP toggles."""
    logdir = tmp_path / "chat"
    logdir.mkdir()
    mcp_data = {
        **toggles,
        "servers": [{"name": "chat-server", "command": "server-command"}],
    }
    (logdir / "config.toml").write_text(tomlkit.dumps({"mcp": mcp_data}))
    chat = ChatConfig.from_logdir(logdir)
    config = Config(user=UserConfig(mcp=MCPConfig(enabled=True, auto_start=True)))
    config.chat = chat
    expected = (toggles.get("enabled", True), toggles.get("auto_start", True))
    assert (config.mcp.enabled, config.mcp.auto_start) == expected

    chat.name = "Renamed conversation"
    chat.save()
    config.chat = ChatConfig.from_logdir(logdir)
    assert (config.mcp.enabled, config.mcp.auto_start) == expected
    assert [s.name for s in config.mcp.servers] == ["chat-server"]
    saved_mcp = tomlkit.loads((logdir / "config.toml").read_text())["mcp"]
    assert {k: v for k, v in saved_mcp.items() if k != "servers"} == toggles

    # Inheritance must remain live, rather than freezing the current user values.
    config.user.mcp = MCPConfig(enabled=False, auto_start=False)
    assert (config.mcp.enabled, config.mcp.auto_start) == (
        toggles.get("enabled", False),
        toggles.get("auto_start", False),
    )


@pytest.mark.parametrize("layer_type", [ChatConfig, ProjectConfig])
@pytest.mark.parametrize("toggles", [{}, {"enabled": False}, {"auto_start": True}])
def test_mcp_layer_serialization_preserves_declared_keys(
    layer_type: type[ChatConfig] | type[ProjectConfig], toggles: dict[str, bool]
) -> None:
    layer = layer_type.from_dict(
        {"mcp": {**toggles, "servers": [{"name": "server", "command": "cmd"}]}}
    )
    serialized = layer.to_dict()["mcp"]
    assert {k: v for k, v in serialized.items() if k != "servers"} == toggles
    reloaded = layer_type.from_dict(
        tomlkit.loads(tomlkit.dumps({"mcp": serialized})).unwrap()
    )
    assert reloaded.mcp is not None
    assert reloaded.mcp.to_dict() == serialized


def test_programmatic_mcp_toggles_survive_serialization() -> None:
    """Programmatic and effective configs have explicit values, not omissions."""
    mcp = MCPConfig(enabled=True, auto_start=True)
    assert mcp.to_dict() == {"enabled": True, "auto_start": True, "servers": []}
    config = Config(user=UserConfig(mcp=mcp))
    chat = ChatConfig.from_dict({"mcp": config.mcp.to_dict()})
    config.chat = chat
    config.user.mcp = MCPConfig()
    assert config.mcp.enabled is True
    assert config.mcp.auto_start is True
    assert MCPConfig().to_dict() == {
        "enabled": False,
        "auto_start": False,
        "servers": [],
    }


def test_malformed_mcp_server_entries_skipped_not_fatal():
    """A malformed [[mcp.servers]] entry must not crash config loading.

    Regression test: an mcp server entry missing the required `name` field
    (or a non-table entry) previously raised an unhandled ValueError from
    `_load_user_config`, which crashed every gptme/gptme-util invocation
    (including `--help`) since config loading happens eagerly at startup.
    """
    config_toml = """
[mcp]
enabled = true

[[mcp.servers]]
command = "missing-name"

[[mcp.servers]]
name = "valid"
command = "server-command"

[env]
"""
    with tempfile.NamedTemporaryFile(
        encoding="utf-8", mode="w", suffix=".toml", delete=False
    ) as f:
        f.write(config_toml)
    try:
        config = load_user_config(f.name)
        # Only the valid entry should survive; the malformed one is skipped.
        assert config.mcp is not None
        assert config.mcp.enabled is True
        assert len(config.mcp.servers) == 1
        assert config.mcp.servers[0].name == "valid"
    finally:
        os.remove(f.name)


def test_non_dict_mcp_config_skipped_not_fatal():
    """A non-table [mcp] value (e.g. a bare string) must not crash."""
    config_toml = """
mcp = "not-a-table"

[env]
"""
    with tempfile.NamedTemporaryFile(
        encoding="utf-8", mode="w", suffix=".toml", delete=False
    ) as f:
        f.write(config_toml)
    try:
        config = load_user_config(f.name)
        assert config.mcp is not None
        assert config.mcp.enabled is False
        assert config.mcp.servers == []
    finally:
        os.remove(f.name)


def test_malformed_user_mcp_server_skipped_with_empty_runtime_overlay(
    tmp_path: Path,
) -> None:
    """A runtime overlay with no mcp section must not make user errors fatal."""
    main = tmp_path / "config.toml"
    main.write_text(
        """
[mcp]
enabled = true

[[mcp.servers]]
command = "missing-name"

[[mcp.servers]]
name = "valid"
command = "server-command"
""",
        encoding="utf-8",
    )
    get_user_config_runtime_path(str(main)).write_text(
        "# runtime overlay, no mcp\n", encoding="utf-8"
    )

    config = load_user_config(str(main))
    assert config.mcp is not None
    assert [s.name for s in config.mcp.servers] == ["valid"]


def test_malformed_main_mcp_does_not_crash_local_merge(tmp_path: Path) -> None:
    """A non-table mcp in main config must not crash when local defines servers."""
    main = tmp_path / "config.toml"
    main.write_text('mcp = "invalid"\n', encoding="utf-8")
    (tmp_path / "config.local.toml").write_text(
        "[mcp]\nenabled = true\n\n"
        "[[mcp.servers]]\n"
        'name = "from-local"\n'
        'command = "server-command"\n',
        encoding="utf-8",
    )

    config = load_user_config(str(main))
    assert config.mcp is not None
    assert config.mcp.enabled is True
    assert [s.name for s in config.mcp.servers] == ["from-local"]


def test_non_list_mcp_servers_is_rejected_before_local_merge(tmp_path: Path) -> None:
    """A non-list mcp.servers in main is a named config error, not a silent drop."""
    from gptme.config.user import InvalidConfigError

    main = tmp_path / "config.toml"
    main.write_text('[mcp]\nenabled = true\nservers = "invalid"\n', encoding="utf-8")
    (tmp_path / "config.local.toml").write_text(
        '[[mcp.servers]]\nname = "from-local"\ncommand = "server-command"\n',
        encoding="utf-8",
    )

    with pytest.raises(InvalidConfigError, match="mcp.servers must be a list"):
        load_user_config(str(main))


def test_malformed_local_mcp_override_keeps_valid_server(tmp_path: Path) -> None:
    """A same-name local override with an unknown key must not drop the valid server."""
    main = tmp_path / "config.toml"
    main.write_text(
        "[mcp]\nenabled = true\n\n"
        "[[mcp.servers]]\n"
        'name = "keep-me"\n'
        'command = "server-command"\n',
        encoding="utf-8",
    )
    (tmp_path / "config.local.toml").write_text(
        '[[mcp.servers]]\nname = "keep-me"\nbogus_key = true\n',
        encoding="utf-8",
    )

    config = load_user_config(str(main))
    assert config.mcp is not None
    assert [s.name for s in config.mcp.servers] == ["keep-me"]
    assert config.mcp.servers[0].command == "server-command"


def test_mcp_config_loaded_from_toml():
    config_toml = """[mcp]
        enabled = true
        auto_start = true

        [[mcp.servers]]
        name = "my-server"
        enabled = true
        command = "server-command"
        args = ["--arg1", "--arg2"]
        env = { API_KEY = "your-key" }
    """
    config_dict = tomlkit.loads(config_toml)
    mcp = config_dict.pop("mcp", {})
    config = MCPConfig.from_dict(mcp)

    assert config.enabled is True
    assert config.auto_start is True
    assert len(config.servers) == 1
    my_server = next(s for s in config.servers if s.name == "my-server")
    assert my_server.name == "my-server"
    assert my_server.enabled is True
    assert my_server.command == "server-command"
    assert my_server.args == ["--arg1", "--arg2"]
    assert my_server.env == {"API_KEY": "your-key"}


def test_mcp_config_loaded_from_json():
    config = MCPConfig.from_dict(json.loads(config_mcp_json))

    assert config.enabled is True
    assert config.auto_start is True
    assert len(config.servers) == 1
    my_server = next(s for s in config.servers if s.name == "my-server")
    assert my_server.name == "my-server"
    assert my_server.enabled is True


def test_chat_config_loaded_from_toml():
    toml_doc = tomlkit.loads(chat_config_toml)
    config = ChatConfig.from_dict(toml_doc.unwrap())

    assert config.model == "gpt-4o"
    assert config.tools == ["tool1", "tool2"]
    assert config.tool_format == "markdown"
    assert config.stream is True
    assert config.interactive is True
    assert config.workspace == Path.home() / "workspace"
    assert config.env == {"API_KEY": "your-key"}
    assert config.mcp is not None
    assert config.mcp.enabled is True
    assert config.mcp.auto_start is True
    assert len(config.mcp.servers) == 1
    my_server = next(s for s in config.mcp.servers if s.name == "my-server")
    assert my_server.name == "my-server"
    assert my_server.enabled is True
    assert my_server.command == "server-command"
    assert my_server.args == ["--arg1", "--arg2"]
    assert my_server.env == {"API_KEY": "your-key"}


def test_chat_config_loaded_from_json():
    config = ChatConfig.from_dict(json.loads(config_json))

    assert config.model == "gpt-4o"
    assert config.tools == ["tool1", "tool2"]
    assert config.tool_format == "markdown"
    assert config.stream is True
    assert config.interactive is True
    assert config.workspace == Path.home() / "workspace"
    assert config.env == {"API_KEY": "your-key"}
    assert config.mcp is not None
    assert config.mcp.enabled is True
    assert config.mcp.auto_start is True
    assert len(config.mcp.servers) == 1
    my_server = next(s for s in config.mcp.servers if s.name == "my-server")
    assert my_server.name == "my-server"
    assert my_server.enabled is True
    assert my_server.command == "server-command"
    assert my_server.args == ["--arg1", "--arg2"]
    assert my_server.env == {"API_KEY": "your-key"}


def test_chat_config_workspace_at_log(tmp_path):
    """Test that workspace '@log' magic value resolves to logdir/workspace."""
    logdir = tmp_path / "test-conversation"
    logdir.mkdir()

    config_dict = {
        "chat": {"workspace": "@log"},
        "_logdir": logdir,
    }

    config = ChatConfig.from_dict(config_dict)

    # Should resolve to logdir/workspace
    expected_workspace = logdir / "workspace"
    assert config.workspace == expected_workspace

    # Should create the directory
    assert expected_workspace.exists()
    assert expected_workspace.is_dir()


def test_chat_config_workspace_at_log_without_logdir():
    """Test that workspace '@log' raises error without logdir."""
    config_dict = {"chat": {"workspace": "@log"}}

    with pytest.raises(ValueError, match="Cannot use '@log' workspace without logdir"):
        ChatConfig.from_dict(config_dict)


def test_chat_config_no_workspace_field_uses_logdir(tmp_path):
    """from_dict with _logdir but no workspace in config must not fall back to cwd.

    This is the P1 regression: when config.toml exists but has no workspace field
    and logdir/workspace doesn't exist (Windows without Developer Mode), the old
    code would return Path.cwd() — causing tools to operate against an unrelated
    directory silently.
    """
    logdir = tmp_path / "test-conversation"
    logdir.mkdir()

    # Config has no workspace field; logdir/workspace symlink does not exist.
    config_dict = {"_logdir": logdir, "chat": {}}
    config = ChatConfig.from_dict(config_dict)

    # Must not be cwd — must be the logdir.
    assert config.workspace != Path.cwd()
    assert config.workspace == logdir.resolve()


def test_from_logdir_config_without_workspace_field_not_cwd(tmp_path):
    """from_logdir loading a config.toml without a workspace field must not return cwd.

    Covers the rename-flow path where config.toml is written without a workspace
    field and logdir/workspace has been removed (Windows without symlink privilege).
    """
    import tomlkit

    logdir = tmp_path / "test-conversation"
    logdir.mkdir()

    # Write a config.toml with no workspace field and no logdir/workspace symlink.
    config_path = logdir / "config.toml"
    doc = tomlkit.document()
    chat_section = tomlkit.table()
    chat_section.add("model", "gpt-4o")
    doc.add("chat", chat_section)
    config_path.write_text(tomlkit.dumps(doc), encoding="utf-8")

    config = ChatConfig.from_logdir(logdir)

    assert config.workspace != Path.cwd(), (
        "workspace must not fall back to process cwd when no workspace is configured"
    )
    assert config.workspace == logdir.resolve()


def test_from_logdir_malformed_config_cannot_overwrite_source(tmp_path):
    """Recovery from malformed TOML must not make the source saveable."""
    logdir = tmp_path / "test-conversation"
    logdir.mkdir()
    config_path = logdir / "config.toml"
    malformed = b"[chat\nmodel = 'broken'\n"
    config_path.write_bytes(malformed)

    config = ChatConfig.from_logdir(logdir)

    assert config.workspace == logdir.resolve()
    assert config._logdir is None
    with pytest.raises(ValueError, match="could not read"):
        config.save()
    assert config_path.read_bytes() == malformed


def test_chat_config_to_dict():
    config = ChatConfig.from_dict(json.loads(config_json))
    config_dict = config.to_dict()
    assert config_dict["chat"]["model"] == "gpt-4o"
    assert config_dict["chat"]["tools"] == ["tool1", "tool2"]
    assert config_dict["chat"]["tool_format"] == "markdown"
    assert config_dict["chat"]["stream"] is True
    assert config_dict["chat"]["interactive"] is True
    assert Path(config_dict["chat"]["workspace"]).as_posix() == "~/workspace"
    assert config_dict["env"] == {"API_KEY": "your-key"}
    assert config_dict["mcp"] == {
        "enabled": True,
        "auto_start": True,
        "servers": [
            {
                "name": "my-server",
                "enabled": True,
                "command": "server-command",
                "args": ["--arg1", "--arg2"],
                "env": {"API_KEY": "your-key"},
                "url": "",
                "headers": {},
                "transport": "",
                "oauth_client_id": "",
                "oauth_client_secret_env": "",
                "oauth_redirect_port": 0,
            }
        ],
    }


def test_chat_config_to_toml():
    config = ChatConfig.from_dict(json.loads(config_json))
    config_dict = config.to_dict()
    toml_str = tomlkit.dumps(config_dict)
    config_new = ChatConfig.from_dict(tomlkit.loads(toml_str).unwrap())
    assert config_new == config


def test_default_chat_config_to_toml():
    config = ChatConfig()
    toml_str = tomlkit.dumps(config.to_dict())
    config_new = ChatConfig.from_dict(tomlkit.loads(toml_str).unwrap())
    assert config_new == config


def test_chat_config_max_tokens_default_omitted():
    """max_tokens defaults to None and is omitted from serialization."""
    config = ChatConfig()
    assert config.max_tokens is None
    assert "max_tokens" not in config.to_dict()["chat"]


def test_chat_config_max_tokens_roundtrip():
    """max_tokens is accepted from config and survives a to_dict/from_dict round-trip."""
    config = ChatConfig.from_dict({"chat": {"max_tokens": 4096}})
    assert config.max_tokens == 4096
    assert config.to_dict()["chat"]["max_tokens"] == 4096

    toml_str = tomlkit.dumps(config.to_dict())
    config_new = ChatConfig.from_dict(tomlkit.loads(toml_str).unwrap())
    assert config_new.max_tokens == 4096


def test_chat_config_temperature_top_p_default_omitted():
    """temperature/top_p default to None and are omitted from serialization."""
    config = ChatConfig()
    assert config.temperature is None
    assert config.top_p is None
    assert "temperature" not in config.to_dict()["chat"]
    assert "top_p" not in config.to_dict()["chat"]


def test_chat_config_temperature_top_p_roundtrip():
    """temperature and top_p survive a to_dict/from_dict round-trip."""
    config = ChatConfig.from_dict({"chat": {"temperature": 0.7, "top_p": 0.9}})
    assert config.temperature == 0.7
    assert config.top_p == 0.9
    assert config.to_dict()["chat"]["temperature"] == 0.7
    assert config.to_dict()["chat"]["top_p"] == 0.9

    toml_str = tomlkit.dumps(config.to_dict())
    config_new = ChatConfig.from_dict(tomlkit.loads(toml_str).unwrap())
    assert config_new.temperature == 0.7
    assert config_new.top_p == 0.9


def test_chat_config_watch_autowake_roundtrip():
    config = ChatConfig.from_dict({"chat": {"watch_autowake": False}})

    assert config.watch_autowake is False
    assert config.to_dict()["chat"]["watch_autowake"] is False


def test_chat_config_watch_autowake_rejects_non_boolean():
    with pytest.raises(ValueError, match="chat.watch_autowake must be a boolean"):
        ChatConfig.from_dict({"chat": {"watch_autowake": "false"}})


def test_chat_config_load_or_create_can_reenable_watch_autowake(tmp_path):
    """PATCHing watch_autowake=true must override a persisted false."""
    logdir = tmp_path / "conv"
    logdir.mkdir()
    ChatConfig(_logdir=logdir, watch_autowake=False).save()
    loaded = ChatConfig.load_or_create(logdir, ChatConfig(watch_autowake=True))
    assert loaded.watch_autowake is True


def test_chat_config_watch_autowake_default_is_omitted():
    config = ChatConfig()
    assert config.watch_autowake is None
    assert "watch_autowake" not in config.to_dict().get("chat", {})


def test_chat_config_numeric_fields_reject_wrong_types():
    """temperature, top_p, and max_tokens raise ValueError for non-numeric input."""
    with pytest.raises(ValueError, match="temperature"):
        ChatConfig.from_dict({"chat": {"temperature": "banana"}})
    with pytest.raises(ValueError, match="top_p"):
        ChatConfig.from_dict({"chat": {"top_p": "high"}})
    with pytest.raises(ValueError, match="max_tokens"):
        ChatConfig.from_dict({"chat": {"max_tokens": "a lot"}})
    # booleans are a subtype of int but semantically wrong for max_tokens (0 or 1 token)
    with pytest.raises(ValueError, match="max_tokens"):
        ChatConfig.from_dict({"chat": {"max_tokens": True}})
    with pytest.raises(ValueError, match="max_tokens"):
        ChatConfig.from_dict({"chat": {"max_tokens": False}})


def test_project_config_loaded_from_toml():
    config = ProjectConfig.from_dict(tomlkit.loads(project_config_toml).unwrap())

    assert config.files == ["README.md", "ARCHITECTURE.md", "gptme.toml"]
    assert config.context_cmd == "scripts/context.sh"
    assert config.prompt == "You are a helpful assistant."
    assert config.base_prompt == "My custom base prompt."
    assert config.rag.enabled is True

    assert config.mcp is not None
    assert config.mcp.enabled is True
    assert config.mcp.auto_start is True

    assert len(config.mcp.servers) == 2

    sqlite_server = next(s for s in config.mcp.servers if s.name == "sqlite")
    assert sqlite_server.name == "sqlite"
    assert sqlite_server.enabled is True
    assert sqlite_server.command == "uvx"
    assert sqlite_server.args == ["mcp-server-sqlite", "--db-path", "database.db"]

    oura_server = next(s for s in config.mcp.servers if s.name == "oura")
    assert oura_server.name == "oura"
    assert oura_server.enabled is True
    assert oura_server.command == "uvx"
    assert oura_server.args == ["oura-mcp-server"]

    # Agent config
    assert config.agent is not None
    assert config.agent.name == "TestBot"
    assert config.agent.avatar == "assets/avatar.png"
    assert config.agent.urls == {
        "dashboard": "https://testbot.example.com/dashboard/",
        "repo": "https://github.com/testorg/testbot",
    }


def test_project_config_loaded_from_json():
    config = ProjectConfig.from_dict(json.loads(project_config_json))

    assert config.files == ["README.md", "ARCHITECTURE.md", "gptme.toml"]
    assert config.context_cmd == "scripts/context.sh"
    assert config.prompt == "You are a helpful assistant."
    assert config.base_prompt == "My custom base prompt."
    assert config.rag.enabled is True

    assert config.mcp is not None
    assert config.mcp.enabled is True
    assert config.mcp.auto_start is True

    assert len(config.mcp.servers) == 2

    sqlite_server = next(s for s in config.mcp.servers if s.name == "sqlite")
    assert sqlite_server.name == "sqlite"
    assert sqlite_server.enabled is True
    assert sqlite_server.command == "uvx"
    assert sqlite_server.args == ["mcp-server-sqlite", "--db-path", "database.db"]

    oura_server = next(s for s in config.mcp.servers if s.name == "oura")
    assert oura_server.name == "oura"
    assert oura_server.enabled is True
    assert oura_server.command == "uvx"
    assert oura_server.args == ["oura-mcp-server"]

    # Agent config
    assert config.agent is not None
    assert config.agent.name == "TestBot"
    assert config.agent.avatar == "assets/avatar.png"
    assert config.agent.urls == {
        "dashboard": "https://testbot.example.com/dashboard/",
        "repo": "https://github.com/testorg/testbot",
    }


def test_project_config_to_dict():
    config = ProjectConfig.from_dict(json.loads(project_config_json))
    config_dict = config.to_dict()
    assert config_dict["files"] == ["README.md", "ARCHITECTURE.md", "gptme.toml"]
    assert config_dict["context_cmd"] == "scripts/context.sh"
    assert config_dict["prompt"] == "You are a helpful assistant."
    assert config_dict["base_prompt"] == "My custom base prompt."
    assert config_dict["rag"]["enabled"] is True
    assert config_dict["mcp"]["enabled"] is True
    assert config_dict["mcp"]["auto_start"] is True
    assert len(config_dict["mcp"]["servers"]) == 2
    assert config_dict["mcp"]["servers"][0]["name"] == "sqlite"
    assert config_dict["mcp"]["servers"][0]["enabled"] is True
    assert config_dict["mcp"]["servers"][0]["command"] == "uvx"
    assert config_dict["mcp"]["servers"][0]["args"] == [
        "mcp-server-sqlite",
        "--db-path",
        "database.db",
    ]
    assert config_dict["mcp"]["servers"][1]["name"] == "oura"
    assert config_dict["mcp"]["servers"][1]["enabled"] is True
    assert config_dict["mcp"]["servers"][1]["command"] == "uvx"
    assert config_dict["mcp"]["servers"][1]["args"] == ["oura-mcp-server"]


def test_project_config_to_toml():
    config = ProjectConfig.from_dict(json.loads(project_config_json))
    config_dict = config.to_dict()
    toml_str = tomlkit.dumps(config_dict)
    config_new = ProjectConfig.from_dict(tomlkit.loads(toml_str).unwrap())
    assert config_new == config


def test_project_config_ignores_unknown_top_level_keys():
    """Forward-compat: unknown top-level keys should warn, not crash.

    Before this fix, any unrecognized top-level section in gptme.toml
    (e.g. [user] placed in a project config, or a future section) would
    be passed via **config_data to the dataclass constructor and raise
    TypeError: unexpected keyword argument.
    """
    config_toml = """
[prompt]
files = ["README.md"]

[user]
name = "placed-in-project-config-by-mistake"

[future_section_added_later]
key = "value"
"""
    config = ProjectConfig.from_dict(tomlkit.loads(config_toml).unwrap())
    assert config.files == ["README.md"]


@pytest.mark.parametrize(
    "section_name",
    [
        "rag",
        "agent",
        "lessons",
        "context",
        "context_selector",
        "plugins",
        "env",
        "mcp",
        "plugin",
    ],
)
def test_project_config_rejects_non_object_nested_sections(section_name: str):
    with pytest.raises(ValueError, match=f"{section_name} must be an object"):
        ProjectConfig.from_dict({section_name: "boom"})


def test_project_config_rejects_non_list_mcp_servers():
    with pytest.raises(ValueError, match="servers must be a list"):
        ProjectConfig.from_dict({"mcp": {"servers": "not_a_list"}})


def test_project_config_rejects_non_object_mcp_server_entries():
    with pytest.raises(ValueError, match="servers entries must be objects"):
        ProjectConfig.from_dict({"mcp": {"servers": ["not_an_object"]}})


def test_resume_config_precedence():
    """Test that resume configuration respects saved config unless CLI overrides provided."""
    with tempfile.TemporaryDirectory() as tmpdir:
        logdir = Path(tmpdir) / "test-conversation"
        logdir.mkdir()
        workspace = Path(tmpdir) / "workspace"
        workspace.mkdir()

        # Create a saved conversation config with specific model and tool_format
        saved_config_content = f"""[chat]
model = "openrouter/test-model"
tool_format = "xml"
tools = ["shell", "python"]
stream = true
interactive = true
workspace = "{workspace.as_posix()}"

[env]
"""

        config_file = logdir / "config.toml"
        config_file.write_text(saved_config_content)

        # Test 1: Resume without CLI overrides - should use saved config
        config = setup_config_from_cli(
            workspace=workspace,
            logdir=logdir,
            model=None,  # No CLI override
            tool_allowlist=None,  # No CLI override
            tool_format=None,  # No CLI override
            stream=True,
            interactive=True,
            agent_path=None,
        )

        assert config.chat is not None, "Chat config should be loaded"
        assert config.chat.model == "openrouter/test-model", (
            "Should use saved model when no CLI override"
        )
        assert config.chat.tool_format == "xml", (
            "Should use saved tool_format when no CLI override"
        )
        assert config.chat.tools is not None and ("shell" in config.chat.tools), (
            "Should use saved tools when no CLI override"
        )

        # Test 2: Resume with CLI overrides - should use CLI values
        config = setup_config_from_cli(
            workspace=workspace,
            logdir=logdir,
            model="anthropic/claude-3-sonnet",  # CLI override
            tool_allowlist="read,save",  # CLI override
            tool_format="markdown",  # CLI override
            stream=True,
            interactive=True,
            agent_path=None,
        )

        assert config.chat is not None, "Chat config should be loaded"
        assert config.chat.model == "anthropic/claude-3-sonnet", (
            "Should use CLI model when provided"
        )
        assert config.chat.tool_format == "markdown", (
            "Should use CLI tool_format when provided"
        )
        assert config.chat.tools == [
            "read",
            "save",
        ], "Should use CLI tools when provided"

        # Test 3: New conversation (no saved config) - should fall back to env/defaults
        # Mock model default to None so we test the pure fallback to "markdown"
        # (otherwise, if the default model has a default_tool_format, that takes precedence)
        from unittest.mock import patch

        new_logdir = Path(tmpdir) / "new-conversation"
        new_logdir.mkdir()

        with patch(
            "gptme.config.cli_setup._get_model_default_tool_format", return_value=None
        ):
            config = setup_config_from_cli(
                workspace=workspace,
                logdir=new_logdir,
                model=None,  # No CLI override
                tool_allowlist=None,  # No CLI override
                tool_format=None,  # No CLI override
                stream=True,
                interactive=True,
                agent_path=None,
            )

        # For new conversations, should use defaults/env (tool_format defaults to "markdown")
        assert config.chat is not None, "Chat config should be loaded"
        assert config.chat.tool_format == "markdown", (
            "Should use default tool_format for new conversation"
        )
        # Model will depend on env vars, so we just check it's not the saved value
        assert config.chat.model != "openrouter/test-model", (
            "Should not use saved model for new conversation"
        )


@pytest.fixture
def restore_config_var():
    """Restore the config contextvar after a test that calls setup_config_from_cli().

    setup_config_from_cli() stores a Config built from whatever user config the
    test pointed at. monkeypatch reverts ``config_path``, but not the contextvar,
    so without this the resolved model leaks into later tests (which then try to
    initialize that provider).
    """
    from gptme.config import _config_var

    token = _config_var.set(_config_var.get())
    yield
    _config_var.reset(token)


# Each case sets only the layers it names; every other layer is left unset, so a
# case asserts precedence rather than merely "the one value present wins".
# Layers, most specific first: cli, saved chat, shell MODEL, project gptme.toml
# [env].MODEL, user [models].default, user [env].MODEL.
@pytest.mark.parametrize(
    (
        "cli_model",
        "saved_model",
        "shell_model",
        "project_model",
        "default_model",
        "user_env_model",
        "expected_model",
        "expected_source",
    ),
    [
        # CLI beats everything below it.
        (
            "openai/gpt-5",
            "openrouter/openai/gpt-5-mini",
            "xai/grok-4",
            "openai/gpt-4o",
            "anthropic/claude-sonnet-4-6",
            "openai/gpt-4o-mini",
            "openai/gpt-5",
            "cli",
        ),
        # A saved conversation model beats the shell and every config layer.
        (
            None,
            "openrouter/openai/gpt-5-mini",
            "xai/grok-4",
            None,
            "anthropic/claude-sonnet-4-6",
            None,
            "openrouter/openai/gpt-5-mini",
            "chat_config",
        ),
        # A shell MODEL beats a global [models].default (it is more specific).
        (
            None,
            None,
            "xai/grok-4",
            None,
            "anthropic/claude-sonnet-4-6",
            None,
            "xai/grok-4",
            "environment",
        ),
        # A project's gptme.toml [env].MODEL beats a global [models].default.
        (
            None,
            None,
            None,
            "openai/gpt-4o",
            "anthropic/claude-sonnet-4-6",
            None,
            "openai/gpt-4o",
            "project",
        ),
        # [models].default still beats [env].MODEL in that same user config.
        (
            None,
            None,
            None,
            None,
            "anthropic/claude-sonnet-4-6",
            "openai/gpt-4o-mini",
            "anthropic/claude-sonnet-4-6",
            "models.default",
        ),
        # With no default, user-config [env].MODEL is still used.
        (
            None,
            None,
            None,
            None,
            None,
            "openai/gpt-4o-mini",
            "openai/gpt-4o-mini",
            "MODEL",
        ),
        # A shell MODEL that happens to hold the *same* string as the user
        # config's [env].MODEL still outranks a (different) [models].default.
        # The layers are only distinguishable by value here, so this is the
        # case that regresses if that disambiguation is done naively.
        (
            None,
            None,
            "openai/gpt-4o-mini",
            None,
            "anthropic/claude-sonnet-4-6",
            "openai/gpt-4o-mini",
            "openai/gpt-4o-mini",
            "environment",
        ),
        # Same collision via a project gptme.toml rather than the shell.
        (
            None,
            None,
            None,
            "openai/gpt-4o-mini",
            "anthropic/claude-sonnet-4-6",
            "openai/gpt-4o-mini",
            "openai/gpt-4o-mini",
            "project",
        ),
    ],
)
def test_setup_config_model_precedence_and_source(
    tmp_path,
    monkeypatch,
    restore_config_var,
    cli_model,
    saved_model,
    shell_model,
    project_model,
    default_model,
    user_env_model,
    expected_model,
    expected_source,
):
    """Model layers resolve by specificity, and report the layer they came from."""
    from gptme.config import user as user_mod

    user_config = ""
    if default_model:
        user_config += f'[models]\ndefault = "{default_model}"\n'
    if user_env_model:
        user_config += f'[env]\nMODEL = "{user_env_model}"\n'
    config_file = tmp_path / "config.toml"
    config_file.write_text(user_config, encoding="utf-8")
    monkeypatch.setattr(user_mod, "config_path", str(config_file))

    monkeypatch.delenv("GPTME_MODEL", raising=False)
    if shell_model:
        monkeypatch.setenv("MODEL", shell_model)
    else:
        monkeypatch.delenv("MODEL", raising=False)

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    if project_model:
        (workspace / "gptme.toml").write_text(
            f'[env]\nMODEL = "{project_model}"\n', encoding="utf-8"
        )

    logdir = tmp_path / "conversation"
    if saved_model:
        ChatConfig(_logdir=logdir, model=saved_model, workspace=workspace).save()

    config = setup_config_from_cli(workspace=workspace, logdir=logdir, model=cli_model)

    assert config.chat is not None
    assert config.chat.model == expected_model
    assert config._model_source == (expected_source, expected_model)


def test_setup_config_resumed_chat_env_model_beats_default(
    tmp_path, monkeypatch, restore_config_var
):
    """A resumed chat's own [env].MODEL outranks the global [models].default.

    The chat config is loaded separately from `config` during setup, so this
    layer is only reachable if the resolver is given a config that carries it.
    """
    from gptme.config import user as user_mod

    config_file = tmp_path / "config.toml"
    config_file.write_text(
        '[models]\ndefault = "anthropic/claude-sonnet-4-6"\n', encoding="utf-8"
    )
    monkeypatch.setattr(user_mod, "config_path", str(config_file))
    monkeypatch.delenv("MODEL", raising=False)
    monkeypatch.delenv("GPTME_MODEL", raising=False)

    workspace = tmp_path / "workspace"
    workspace.mkdir()

    # A resumed conversation with no model of its own, but a chat-level
    # [env].MODEL, which is more specific than the global default.
    logdir = tmp_path / "conversation"
    ChatConfig(
        _logdir=logdir, workspace=workspace, env={"MODEL": "openai/gpt-4o"}
    ).save()

    config = setup_config_from_cli(workspace=workspace, logdir=logdir)

    assert config.chat is not None
    assert config.chat.model == "openai/gpt-4o"
    assert config._model_source == ("chat_config", "openai/gpt-4o")


def test_reload_config_clears_tools(monkeypatch, tmp_path):
    """Test that reload_config() clears the tools cache so MCP tools are recreated."""
    from unittest.mock import MagicMock

    from gptme.config import Config, _config_var, reload_config

    # Set up initial config
    _config_var.set(Config())

    # Mock clear_tools in the tools module
    mock_clear_tools = MagicMock()
    monkeypatch.setattr("gptme.tools.clear_tools", mock_clear_tools)

    # Call reload_config
    reload_config()

    # Verify clear_tools was called
    assert mock_clear_tools.called, "reload_config() should call clear_tools()"


def test_user_identity_config_new_format():
    """Test that [user] section is parsed correctly."""
    config_toml = """
[user]
name = "Erik"
about = "I am a curious human programmer."
response_preference = "Basic concepts don't need to be explained."

[prompt]
[prompt.project]
myproject = "A cool project."

[env]
"""
    with tempfile.NamedTemporaryFile(
        encoding="utf-8", mode="w", suffix=".toml", delete=False
    ) as f:
        f.write(config_toml)
    try:
        config = load_user_config(f.name)
        assert config.user.name == "Erik"
        assert config.user.about == "I am a curious human programmer."
        assert (
            config.user.response_preference
            == "Basic concepts don't need to be explained."
        )
        assert config.prompt.project == {"myproject": "A cool project."}
    finally:
        os.remove(f.name)


def test_user_identity_config_backward_compat():
    """Test that old [prompt] about_user/response_preference still works as fallback."""
    config_toml = """
[prompt]
about_user = "I am a legacy user."
response_preference = "Keep it short."

[env]
"""
    with tempfile.NamedTemporaryFile(
        encoding="utf-8", mode="w", suffix=".toml", delete=False
    ) as f:
        f.write(config_toml)
    try:
        config = load_user_config(f.name)
        # Should fall back to [prompt] values
        assert config.user.name == "User"
        assert config.user.about == "I am a legacy user."
        assert config.user.response_preference == "Keep it short."
    finally:
        os.remove(f.name)


def test_user_identity_config_new_overrides_old():
    """Test that [user] values take priority over [prompt] fallback."""
    config_toml = """
[user]
name = "Erik"
about = "New about text."
response_preference = "New preference."

[prompt]
about_user = "Old about text."
response_preference = "Old preference."

[env]
"""
    with tempfile.NamedTemporaryFile(
        encoding="utf-8", mode="w", suffix=".toml", delete=False
    ) as f:
        f.write(config_toml)
    try:
        config = load_user_config(f.name)
        # [user] should take priority
        assert config.user.name == "Erik"
        assert config.user.about == "New about text."
        assert config.user.response_preference == "New preference."
    finally:
        os.remove(f.name)


def test_user_identity_config_defaults():
    """Test that UserIdentityConfig has sensible defaults."""
    identity = UserIdentityConfig()
    assert identity.name == "User"
    assert identity.about is None
    assert identity.response_preference is None


def test_user_config_ignores_unknown_keys_in_prompt_and_user():
    """Forward-compat: unknown keys in [prompt] or [user] should warn, not crash.

    Reproduces gptme#2173: older gptme bundled in archived gptme-tauri v0.1.1
    crashed with `TypeError: UserPromptConfig.__init__() got an unexpected keyword
    argument 'files'` when reading a config written by a newer gptme.
    """
    config_toml = """
[prompt]
about_user = "Hi"
future_field_added_by_newer_gptme = "should be ignored"

[user]
name = "Erik"
some_future_user_key = 42

[env]
"""
    with tempfile.NamedTemporaryFile(
        encoding="utf-8", mode="w", suffix=".toml", delete=False
    ) as f:
        f.write(config_toml)
    try:
        config = load_user_config(f.name)
        assert config.user.name == "Erik"
        assert config.user.about == "Hi"
    finally:
        os.remove(f.name)


def test_user_identity_config_partial_fallback():
    """Test that fallback works per-field."""
    config_toml = """
[user]
name = "Erik"
about = "Custom about."

[prompt]
response_preference = "Fallback preference."

[env]
"""
    with tempfile.NamedTemporaryFile(
        encoding="utf-8", mode="w", suffix=".toml", delete=False
    ) as f:
        f.write(config_toml)
    try:
        config = load_user_config(f.name)
        assert config.user.name == "Erik"
        assert config.user.about == "Custom about."
        assert config.user.response_preference == "Fallback preference."
    finally:
        os.remove(f.name)


def test_user_config_local_toml(tmp_path):
    """Test that config.local.toml is merged into the user config."""
    # Create main config with preferences (committable to dotfiles)
    main_config = tmp_path / "config.toml"
    main_config.write_text(
        '[prompt]\nabout_user = "I am a developer."\n\n[env]\nEDITOR = "vim"\n'
    )

    # Create local config with secrets (gitignored)
    local_config = tmp_path / "config.local.toml"
    local_config.write_text(
        '[env]\nOPENAI_API_KEY = "sk-secret-123"\nEDITOR = "nvim"\n'
    )

    user_config = load_user_config(str(main_config))

    # Local env values should be merged in, overriding main where they overlap
    # (check user.env directly to avoid os.environ interference in CI)
    assert user_config.env["OPENAI_API_KEY"] == "sk-secret-123"
    assert user_config.env["EDITOR"] == "nvim"

    # Non-overlapping values from main config should be preserved
    assert user_config.prompt.about_user == "I am a developer."


def test_user_config_local_toml_mcp_merge(tmp_path):
    """Test that config.local.toml merges MCP server env vars into main config."""
    main_config = tmp_path / "config.toml"
    main_config.write_text(
        "[prompt]\n\n"
        "[mcp]\nenabled = true\nauto_start = true\n\n"
        "[[mcp.servers]]\n"
        'name = "my-server"\n'
        'command = "server-cmd"\n'
        'args = ["--arg1"]\n'
    )

    local_config = tmp_path / "config.local.toml"
    local_config.write_text(
        '[[mcp.servers]]\nname = "my-server"\nenv = { API_KEY = "secret-key" }\n'
    )

    config = Config(user=load_user_config(str(main_config)))

    assert config.mcp.enabled is True
    assert len(config.mcp.servers) == 1
    server = config.mcp.servers[0]
    assert server.name == "my-server"
    assert server.command == "server-cmd"
    assert server.env == {"API_KEY": "secret-key"}


def test_user_config_no_local_toml(tmp_path):
    """Test that missing config.local.toml doesn't cause errors."""
    main_config = tmp_path / "config.toml"
    main_config.write_text('[prompt]\nabout_user = "I am a developer."\n\n[env]\n')

    # Should work fine without config.local.toml
    config = Config(user=load_user_config(str(main_config)))
    assert config.user.prompt.about_user == "I am a developer."


def test_user_config_env_source_reports_main_local_and_env(tmp_path, monkeypatch):
    """Effective env-backed setting source should follow env > local > main precedence."""
    main_config = tmp_path / "config.toml"
    main_config.write_text('[env]\nMODEL = "anthropic/claude-sonnet-4-7"\n')

    local_config = tmp_path / "config.local.toml"
    local_config.write_text(
        '[env]\nOPENAI_API_KEY = "sk-local"\nMODEL = "openai/gpt-5"\n'
    )

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("MODEL", raising=False)
    monkeypatch.delenv("GPTME_MODEL", raising=False)

    assert (
        get_user_config_env_source("OPENAI_API_KEY", str(main_config))
        == USER_CONFIG_SOURCE_LOCAL
    )
    assert (
        get_user_config_env_source("MODEL", str(main_config))
        == USER_CONFIG_SOURCE_LOCAL
    )

    monkeypatch.setenv("MODEL", "xai/grok-4")
    assert (
        get_user_config_env_source("MODEL", str(main_config)) == USER_CONFIG_SOURCE_ENV
    )

    monkeypatch.delenv("MODEL", raising=False)
    local_config.write_text('[env]\nOPENAI_API_KEY = "sk-local"\n')
    assert (
        get_user_config_env_source("MODEL", str(main_config)) == USER_CONFIG_SOURCE_MAIN
    )


def test_user_config_runtime_info_reports_paths_and_write_target(tmp_path):
    """Runtime info should describe config merge and write behavior for the UI."""
    main_config = tmp_path / "config.toml"
    main_config.write_text("[env]\n")
    (tmp_path / "config.local.toml").write_text("[env]\n")

    info = get_user_config_runtime_info(str(main_config))

    config_path = info["config_path"]
    local_config_path = info["local_config_path"]
    write_target = info["write_target"]

    assert isinstance(config_path, str)
    assert isinstance(local_config_path, str)
    assert isinstance(write_target, str)

    assert config_path.endswith("config.toml")
    assert local_config_path.endswith("config.local.toml")
    assert info["local_config_exists"] is True
    assert write_target.endswith("config.toml")
    assert info["local_overrides_main"] is True
    assert info["runtime_config_exists"] is False
    assert info["runtime_is_defaults"] is True
    assert str(info["runtime_config_path"]).endswith("config.runtime.toml")


def test_runtime_config_missing_does_not_create_file(tmp_path: Path) -> None:
    main = tmp_path / "config.toml"
    main.write_text('[prompt.fragments]\nuser = "User context"\n', encoding="utf-8")
    original = main.read_bytes()

    config = load_user_config(str(main))

    assert config.prompt.fragments == {"user": "User context"}
    assert main.read_bytes() == original
    assert get_user_config_paths(str(main)) == (main, tmp_path / "config.local.toml")
    assert get_user_config_runtime_path(str(main)) == tmp_path / "config.runtime.toml"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["config.toml"]


def test_runtime_config_defaults_with_existing_main(tmp_path: Path) -> None:
    main = tmp_path / "config.toml"
    main.write_text(
        '# Existing user preferences\n[user]\nname = "User"\n', encoding="utf-8"
    )
    runtime = get_user_config_runtime_path(str(main))
    runtime.write_bytes(
        '# Operator defaults: café\r\n[prompt]\r\nfiles = ["runtime.md"]\r\n'
        '[prompt.fragments]\r\npreview = "Preview context"\r\n'
        '[env]\r\nRUNTIME_TEST_SETTING = "runtime"\r\n'
        '[models]\r\ndefault = "runtime/model"\r\n'.encode()
    )
    originals = {p: p.read_bytes() for p in (main, runtime)}

    config = load_user_config(str(main))
    expected = asdict(config)
    assert config.prompt.files == ["runtime.md"]
    assert config.prompt.fragments == {"preview": "Preview context"}
    assert config.env["RUNTIME_TEST_SETTING"] == "runtime"
    assert config.models.default == "runtime/model"
    config.prompt.fragments["preview"] = "Changed in memory"
    config.prompt.files.append("changed.md")
    assert asdict(load_user_config(str(main))) == expected
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == originals

    info = get_user_config_runtime_info(str(main))
    assert info["runtime_config_exists"] is True
    assert info["runtime_is_defaults"] is True
    assert str(info["runtime_config_path"]).endswith("config.runtime.toml")
    assert info["write_target"] == info["config_path"]
    assert info["local_config_exists"] is False


@pytest.mark.parametrize("override", ["User preview", ""])
def test_runtime_config_prompt_layering(tmp_path: Path, override: str) -> None:
    main = tmp_path / "config.toml"
    runtime = get_user_config_runtime_path(str(main))
    runtime.write_text(
        '[prompt]\nfiles = ["runtime.md"]\n'
        '[prompt.fragments]\npreview = "Runtime preview"\nruntime = "Keep runtime"\n'
        '[user]\nname = "Runtime"\n',
        encoding="utf-8",
    )
    main.write_text(
        '[prompt]\nfiles = ["user.md", "extra.md"]\n'
        f'[prompt.fragments]\npreview = {json.dumps(override)}\nmain = "Keep main"\n'
        '[user]\nname = "Main"\n',
        encoding="utf-8",
    )

    config = load_user_config(str(main))
    assert config.prompt.files == ["user.md", "extra.md"]
    assert config.prompt.fragments == {
        "preview": override,
        "runtime": "Keep runtime",
        "main": "Keep main",
    }
    assert config.user.name == "Main"

    local = tmp_path / "config.local.toml"
    local.write_text(
        '[prompt.fragments]\npreview = ""\nlocal = "Keep local"\n'
        '[user]\nname = "Local"\n',
        encoding="utf-8",
    )
    originals = {p: p.read_bytes() for p in (runtime, main, local)}
    config = load_user_config(str(main))
    assert config.prompt.fragments == {
        "preview": "",
        "runtime": "Keep runtime",
        "main": "Keep main",
        "local": "Keep local",
    }
    assert config.prompt.files == ["user.md", "extra.md"]
    assert config.user.name == "Local"
    assert load_user_config(str(main)) == config
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == originals


def test_runtime_config_named_lists_and_recursive_defaults(tmp_path: Path) -> None:
    main = tmp_path / "config.toml"
    runtime = get_user_config_runtime_path(str(main))
    local = tmp_path / "config.local.toml"
    runtime.write_text(
        """
[models]
favorites = ["runtime/model"]
[plugins]
paths = ["runtime-plugins"]
[env]
RUNTIME_ONLY = "runtime"
SHARED = "runtime"
[mcp]
enabled = true
auto_start = true
[[mcp.servers]]
name = "shared"
command = "runtime-command"
args = ["runtime"]
env = { RUNTIME_ONLY = "runtime", SHARED = "runtime" }
[[mcp.servers]]
name = "runtime-only"
command = "runtime-only-command"
[[providers]]
name = "shared"
base_url = "http://localhost:9000/v1"
default_model = "runtime-model"
[[providers]]
name = "runtime-only"
base_url = "http://localhost:9001/v1"
""",
        encoding="utf-8",
    )
    main.write_text(
        """
[models]
favorites = ["main/model"]
[plugins]
paths = ["main-plugins"]
[env]
MAIN_ONLY = "main"
SHARED = "main"
[mcp]
enabled = false
[[mcp.servers]]
name = "shared"
command = "main-command"
args = ["main"]
env = { MAIN_ONLY = "main", SHARED = "main" }
[[providers]]
name = "shared"
base_url = "http://localhost:9002/v1"
""",
        encoding="utf-8",
    )
    local.write_text(
        """
[models]
favorites = []
[env]
SHARED = "local"
[[mcp.servers]]
name = "shared"
args = ["local"]
env = { LOCAL_ONLY = "local", SHARED = "local" }
[[mcp.servers]]
name = "local-only"
command = "local-command"
[[providers]]
name = "shared"
default_model = "local-model"
[[providers]]
name = "local-only"
base_url = "http://localhost:9003/v1"
""",
        encoding="utf-8",
    )
    originals = {p: p.read_bytes() for p in (runtime, main, local)}

    config = load_user_config(str(main))

    assert config.models.favorites == []
    assert config.plugins.paths == ["main-plugins"]
    assert config.env == {
        "RUNTIME_ONLY": "runtime",
        "MAIN_ONLY": "main",
        "SHARED": "local",
    }
    assert config.mcp is not None
    assert config.mcp.enabled is False
    assert config.mcp.auto_start is True
    assert [server.name for server in config.mcp.servers] == [
        "shared",
        "runtime-only",
        "local-only",
    ]
    server = config.mcp.servers[0]
    assert server.command == "main-command"
    assert server.args == ["local"]
    assert server.env == {
        "RUNTIME_ONLY": "runtime",
        "MAIN_ONLY": "main",
        "LOCAL_ONLY": "local",
        "SHARED": "local",
    }
    assert [provider.name for provider in config.providers] == [
        "shared",
        "runtime-only",
        "local-only",
    ]
    assert config.providers[0].base_url == "http://localhost:9002/v1"
    assert config.providers[0].default_model == "local-model"
    assert load_user_config(str(main)) == config
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == originals


@pytest.mark.parametrize(("section", "key"), [("env", "MODEL"), ("models", "default")])
def test_runtime_config_source_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, section: str, key: str
) -> None:
    monkeypatch.delenv("MODEL", raising=False)
    monkeypatch.delenv("GPTME_MODEL", raising=False)
    main = tmp_path / "config.toml"
    main.write_text("# Main preferences\n", encoding="utf-8")
    runtime = get_user_config_runtime_path(str(main))
    local = tmp_path / "config.local.toml"

    assert get_default_model_source(str(main)) is None
    assert get_user_config_env_source("MODEL", str(main)) is None
    assert not runtime.exists()
    for path, source in (
        (runtime, USER_CONFIG_SOURCE_RUNTIME),
        (main, USER_CONFIG_SOURCE_MAIN),
        (local, USER_CONFIG_SOURCE_LOCAL),
    ):
        path.write_text(f'[{section}]\n{key} = "{source}/model"\n', encoding="utf-8")
        assert get_default_model_source(str(main)) == source
        if section == "env":
            assert get_user_config_env_source("MODEL", str(main)) == source
            assert get_user_config_env_source("GPTME_MODEL", str(main)) == source
        else:
            assert load_user_config(str(main)).models.default == f"{source}/model"

    for env_key in ("MODEL", "GPTME_MODEL"):
        monkeypatch.setenv(env_key, "process/model")
        assert get_user_config_env_source("MODEL", str(main)) == USER_CONFIG_SOURCE_ENV
        assert get_default_model_source(str(main)) == (
            USER_CONFIG_SOURCE_ENV if section == "env" else USER_CONFIG_SOURCE_LOCAL
        )
        monkeypatch.delenv(env_key)


def test_model_source_origin_distinguishes_default_from_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MODEL", raising=False)
    monkeypatch.delenv("GPTME_MODEL", raising=False)
    main = tmp_path / "config.toml"
    main.write_text(
        '[env]\nMODEL = "openai/gpt-4o-mini"\n\n[models]\ndefault = "openai/gpt-4o"\n',
        encoding="utf-8",
    )

    assert get_model_source_origin("models.default", str(main)) == (
        USER_CONFIG_SOURCE_MAIN
    )
    assert get_model_source_origin("MODEL", str(main)) == USER_CONFIG_SOURCE_MAIN

    local = tmp_path / "config.local.toml"
    local.write_text('[env]\nMODEL = "local/model"\n', encoding="utf-8")
    assert get_model_source_origin("MODEL", str(main)) == USER_CONFIG_SOURCE_LOCAL


def test_runtime_models_default_preserves_priority_over_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    main = tmp_path / "config.toml"
    main.write_text('[env]\nMODEL = "main/env-model"\n', encoding="utf-8")
    runtime = get_user_config_runtime_path(str(main))
    runtime.write_text('[models]\ndefault = "runtime/model"\n', encoding="utf-8")
    monkeypatch.setenv("MODEL", "process/model")

    assert load_user_config(str(main)).models.default == "runtime/model"
    assert get_default_model_source(str(main)) == USER_CONFIG_SOURCE_RUNTIME


def test_runtime_config_never_cleaned_or_copied_into_user_files(tmp_path: Path) -> None:
    main = tmp_path / "config.toml"
    local = tmp_path / "config.local.toml"
    runtime = get_user_config_runtime_path(str(main))
    runtime.write_text(
        '# Operator-owned\nunknown = "keep"\n'
        '[prompt.fragments]\npreview = "Runtime only"\n',
        encoding="utf-8",
    )
    main.write_text('unknown = "remove"\n[user]\nname = "Main"\n', encoding="utf-8")
    local.write_text('unknown = "remove"\n[env]\nLOCAL = "local"\n', encoding="utf-8")
    runtime_bytes = runtime.read_bytes()

    config = load_user_config(str(main))

    assert config.prompt.fragments == {"preview": "Runtime only"}
    assert tomlkit.loads(main.read_text(encoding="utf-8")).unwrap() == {
        "user": {"name": "Main"}
    }
    assert tomlkit.loads(local.read_text(encoding="utf-8")).unwrap() == {
        "env": {"LOCAL": "local"}
    }
    originals = {p: p.read_bytes() for p in tmp_path.iterdir()}
    assert load_user_config(str(main)) == config
    assert runtime.read_bytes() == runtime_bytes
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == originals


def test_runtime_config_does_not_leak_into_autocreated_main(tmp_path: Path) -> None:
    main = tmp_path / "config.toml"
    runtime = get_user_config_runtime_path(str(main))
    runtime.write_text(
        '[user]\nname = "Deployment user"\n'
        '[prompt]\nfiles = ["runtime.md"]\n'
        '[prompt.fragments]\npreview = "Runtime only"\n'
        '[plugins]\npaths = ["runtime-plugins"]\n'
        '[[hooks.scripts]]\nevent = "session.end"\ncommand = "echo done"\n',
        encoding="utf-8",
    )
    original = runtime.read_bytes()

    config = load_user_config(str(main))
    assert config.prompt.fragments == {"preview": "Runtime only"}
    assert config.prompt.files == ["runtime.md"]
    assert config.user.name == "Deployment user"
    assert config.plugins.paths == ["runtime-plugins"]
    assert len(config.hooks.scripts) == 1
    assert config.hooks.scripts[0].command == "echo done"
    assert main.exists()
    assert tomlkit.loads(main.read_text(encoding="utf-8")).unwrap() == {}
    assert load_user_config(str(main)) == config
    assert runtime.read_bytes() == original
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "config.runtime.toml",
        "config.toml",
    ]


@pytest.mark.parametrize("existing_main", [False, True])
@pytest.mark.parametrize(
    "runtime_content",
    [
        b"",
        '# Operator-owned: café\r\n[prompt]\r\nfiles = ["runtime.md"]\r\n'
        '[prompt.fragments]\r\npreview = "Runtime only"\r\n'.encode(),
    ],
)
def test_runtime_config_preserves_builtin_defaults(
    tmp_path: Path, existing_main: bool, runtime_content: bytes
) -> None:
    main = tmp_path / "config.toml"
    if existing_main:
        main.write_bytes(b"# Sparse user preferences\r\n")
    runtime = get_user_config_runtime_path(str(main))
    runtime.write_bytes(runtime_content)
    runtime.chmod(0o444)
    defaults_before = asdict(default_config)
    originals = {p: p.read_bytes() for p in tmp_path.iterdir()}

    config = load_user_config(str(main))

    assert config.user.about == "I am a curious human programmer."
    assert (
        config.user.response_preference == "Basic concepts don't need to be explained."
    )
    assert asdict(config.user) == defaults_before["user"]
    assert config.prompt.project == defaults_before["prompt"]["project"]
    assert set(config.prompt.project) == {"activitywatch", "gptme"}
    assert config.prompt.files == (["runtime.md"] if runtime_content else [])
    assert config.prompt.fragments == (
        {"preview": "Runtime only"} if runtime_content else {}
    )
    assert tomlkit.loads(main.read_text(encoding="utf-8")).unwrap() == {}
    originals.setdefault(main, b"")
    expected = asdict(config)
    config.user.about = "Changed in memory"
    config.prompt.project["gptme"] = "Changed in memory"
    config.prompt.files.append("changed.md")
    config.plugins.paths.append("changed-plugins")

    assert asdict(default_config) == defaults_before
    assert asdict(load_user_config(str(main))) == expected
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == originals


@pytest.mark.parametrize("source", ["runtime", "main", "local"])
@pytest.mark.parametrize("override", ["Custom value", ""])
def test_runtime_config_builtin_defaults_allow_explicit_overrides(
    tmp_path: Path, source: str, override: str
) -> None:
    main = tmp_path / "config.toml"
    runtime = get_user_config_runtime_path(str(main))
    local = tmp_path / "config.local.toml"
    defaults_before = asdict(default_config)
    expected_projects = dict(default_config.prompt.project)
    for label, path in (("runtime", runtime), ("main", main), ("local", local)):
        value = override if label == source else label
        files = [f"{value}.md"] if value else []
        path.write_bytes(
            (
                f"# {label} preferences: café\r\n[user]\r\n"
                f"name = {json.dumps(value)}\r\n"
                f"about = {json.dumps(value)}\r\n"
                f"response_preference = {json.dumps(value)}\r\n"
                f"[prompt]\r\nfiles = {json.dumps(files)}\r\n"
                f"[prompt.project]\r\ngptme = {json.dumps(value)}\r\n"
                f'{label} = "Keep {label}"\r\n'
            ).encode()
        )
        expected_projects[label] = f"Keep {label}"
        if label == source:
            break
    originals = {p: p.read_bytes() for p in tmp_path.iterdir()}
    originals.setdefault(main, b"")

    config = load_user_config(str(main))

    assert config.user.name == override
    assert config.user.about == override
    assert config.user.response_preference == override
    expected_projects["gptme"] = override
    assert config.prompt.project == expected_projects
    assert config.prompt.files == ([f"{override}.md"] if override else [])
    assert load_user_config(str(main)) == config
    assert asdict(default_config) == defaults_before
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == originals


@pytest.mark.parametrize("source", ["runtime", "main", "local"])
@pytest.mark.parametrize("value", ["Legacy preference", ""])
@pytest.mark.parametrize(
    ("user_key", "prompt_key"),
    [("about", "about_user"), ("response_preference", "response_preference")],
)
def test_runtime_config_builtin_defaults_allow_legacy_overrides(
    tmp_path: Path, source: str, value: str, user_key: str, prompt_key: str
) -> None:
    main = tmp_path / "config.toml"
    runtime = get_user_config_runtime_path(str(main))
    runtime.write_bytes(b"# Operator defaults\r\n")
    path = {
        "runtime": runtime,
        "main": main,
        "local": tmp_path / "config.local.toml",
    }[source]
    path.write_text(f"[prompt]\n{prompt_key} = {json.dumps(value)}\n", encoding="utf-8")
    defaults_before = asdict(default_config)
    originals = {p: p.read_bytes() for p in tmp_path.iterdir()}
    originals.setdefault(main, b"")
    expected_user = {**defaults_before["user"], user_key: value}

    config = load_user_config(str(main))

    assert asdict(config.user) == expected_user
    assert getattr(config.prompt, prompt_key) == value
    assert load_user_config(str(main)) == config
    assert asdict(default_config) == defaults_before
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == originals


def test_runtime_config_retains_user_priority_over_legacy_prompt(
    tmp_path: Path,
) -> None:
    main = tmp_path / "config.toml"
    runtime = get_user_config_runtime_path(str(main))
    runtime.write_text(
        '[user]\nabout = "Canonical user"\nresponse_preference = ""\n',
        encoding="utf-8",
    )
    local = tmp_path / "config.local.toml"
    local.write_text(
        '[prompt]\nabout_user = "Legacy user"\nresponse_preference = "Legacy"\n',
        encoding="utf-8",
    )
    originals = {p: p.read_bytes() for p in tmp_path.iterdir()}
    originals[main] = b""

    config = load_user_config(str(main))

    assert config.user.about == "Canonical user"
    assert config.user.response_preference == ""
    assert load_user_config(str(main)) == config
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == originals


def test_runtime_config_builtin_defaults_lifecycle(tmp_path: Path) -> None:
    main = tmp_path / "config.toml"
    runtime = get_user_config_runtime_path(str(main))
    runtime.write_text(
        '[user]\nabout = "Runtime user"\nresponse_preference = "Runtime preference"\n'
        '[prompt]\nfiles = ["runtime.md"]\n'
        '[prompt.project]\ngptme = "Runtime project"\n',
        encoding="utf-8",
    )
    config = load_user_config(str(main))
    assert config.user.about == "Runtime user"
    assert config.prompt.project["gptme"] == "Runtime project"
    assert main.read_bytes() == b""

    runtime.write_text(
        '[prompt]\nfiles = ["replacement.md"]\n'
        '[prompt.project]\nreplacement = "Replacement project"\n',
        encoding="utf-8",
    )
    replacement = runtime.read_bytes()
    config = load_user_config(str(main))
    assert config.user == default_config.user
    assert config.prompt.project == {
        **default_config.prompt.project,
        "replacement": "Replacement project",
    }
    assert config.prompt.files == ["replacement.md"]
    assert main.read_bytes() == b""
    assert runtime.read_bytes() == replacement

    expected_with_runtime = asdict(config)
    runtime.unlink()
    config = load_user_config(str(main))
    assert config.user.about is None
    assert config.user.response_preference is None
    assert config.prompt.project == {}
    assert config.prompt.files == []
    assert load_user_config(str(main)) == config
    assert main.read_bytes() == b""
    assert not runtime.exists()
    runtime.write_bytes(replacement)
    assert asdict(load_user_config(str(main))) == expected_with_runtime
    assert main.read_bytes() == b""
    assert runtime.read_bytes() == replacement

    main.write_bytes(b'[user]\r\nabout = ""\r\n[prompt]\r\nfiles = []\r\n')
    local = tmp_path / "config.local.toml"
    local.write_bytes(b'[prompt.project]\r\ngptme = ""\r\n')
    originals = {p: p.read_bytes() for p in (main, local)}
    for content in (None, replacement, b""):
        if content is None:
            runtime.unlink()
        else:
            runtime.write_bytes(content)
        config = load_user_config(str(main))
        assert config.user.about == ""
        assert config.prompt.files == []
        if content is None:
            # Without runtime, an existing sparse main keeps dataclass fallbacks.
            assert config.user.response_preference is None
            assert config.prompt.project == {"gptme": ""}
            assert not runtime.exists()
        else:
            assert (
                config.user.response_preference
                == default_config.user.response_preference
            )
            assert config.prompt.project == {
                **default_config.prompt.project,
                **({"replacement": "Replacement project"} if content else {}),
                "gptme": "",
            }
            assert runtime.read_bytes() == content
        assert load_user_config(str(main)) == config
        assert {p: p.read_bytes() for p in (main, local)} == originals


def test_user_config_without_runtime_keeps_default_initialization(
    tmp_path: Path,
) -> None:
    main = tmp_path / "config.toml"
    config = load_user_config(str(main))
    assert config.user == default_config.user
    assert config.prompt == default_config.prompt
    initial = main.read_bytes()
    assert tomlkit.loads(initial.decode())["user"]["about"] == default_config.user.about
    assert load_user_config(str(main)) == config
    assert main.read_bytes() == initial
    assert not get_user_config_runtime_path(str(main)).exists()

    main.write_bytes(b"# Existing intentionally sparse config\r\n")
    config = load_user_config(str(main))
    assert config.user.about is None
    assert config.user.response_preference is None
    assert config.prompt.project == {}
    assert main.read_bytes() == b"# Existing intentionally sparse config\r\n"


def test_runtime_config_source_lookup_does_not_seed_user_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MODEL", raising=False)
    monkeypatch.delenv("GPTME_MODEL", raising=False)
    main = tmp_path / "config.toml"
    runtime = get_user_config_runtime_path(str(main))
    runtime.write_text(
        '[env]\nMODEL = "runtime/model"\n[prompt]\nfiles = ["runtime.md"]\n',
        encoding="utf-8",
    )
    assert get_default_model_source(str(main)) == USER_CONFIG_SOURCE_RUNTIME
    assert load_user_config(str(main)).prompt.files == ["runtime.md"]
    assert tomlkit.loads(main.read_text(encoding="utf-8")).unwrap() == {}


@pytest.mark.parametrize(
    "content",
    [
        b"[prompt.fragments\n",
        b'[prompt.fragments]\npreview = "\xff"\n',
        b'prompt = "not a table"\n',
        b"[prompt]\nfragments = []\n",
        b"[prompt.fragments]\npreview = false\n",
        b'[prompt.fragments]\n"bad name" = "text"\n',
    ],
)
def test_runtime_config_invalid_errors_include_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, content: bytes
) -> None:
    main = tmp_path / "config.toml"
    main.write_text("# Valid main\n", encoding="utf-8")
    runtime = get_user_config_runtime_path(str(main))
    runtime.write_bytes(content)
    monkeypatch.delenv("MODEL", raising=False)
    monkeypatch.delenv("GPTME_MODEL", raising=False)
    originals = {p: p.read_bytes() for p in (main, runtime)}

    for load in (
        lambda: load_user_config(str(main)),
        lambda: get_default_model_source(str(main)),
        lambda: get_user_config_env_source("MODEL", str(main)),
    ):
        with pytest.raises(ValueError, match="runtime config") as exc_info:
            load()
        assert str(runtime) in str(exc_info.value)
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == originals


def test_runtime_config_unreadable_errors_include_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    main = tmp_path / "config.toml"
    main.write_text("# Valid main\n", encoding="utf-8")
    runtime = get_user_config_runtime_path(str(main))
    runtime.write_text("# Runtime defaults\n", encoding="utf-8")
    original_read = Path.read_text

    def read_text(path: Path, *args: Any, **kwargs: Any) -> str:
        if path == runtime:
            raise PermissionError("Runtime file is not readable")
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    with pytest.raises(ValueError, match="runtime config") as exc_info:
        load_user_config(str(main))
    assert str(runtime) in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, PermissionError)


@pytest.mark.parametrize(
    "content",
    [
        'mcp = "not a table"\n',
        "[mcp]\nservers = 1\n",
        '[[mcp.servers]]\ncommand = "missing-name"\n',
        'providers = "not a list"\n',
        '[[providers]]\nname = "missing-base-url"\n',
        "[hooks]\nscripts = false\n",
    ],
)
def test_runtime_config_schema_errors_include_path(
    tmp_path: Path, content: str
) -> None:
    main = tmp_path / "config.toml"
    main.write_text("# Valid main\n", encoding="utf-8")
    runtime = get_user_config_runtime_path(str(main))
    runtime.write_text(content, encoding="utf-8")
    originals = {p: p.read_bytes() for p in (main, runtime)}

    with pytest.raises(ValueError, match="runtime defaults") as exc_info:
        load_user_config(str(main))

    assert str(runtime) in str(exc_info.value)
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == originals


@pytest.mark.parametrize(
    "fragments",
    [
        None,
        "",
        [],
        {"": "text"},
        {"bad name": "text"},
        {"bad\nname": "text"},
        {1: "text"},
        {"preview": None},
        {"preview": 1},
        {"preview": []},
    ],
)
def test_user_prompt_fragments_validation(fragments: Any) -> None:
    with pytest.raises(ValueError, match=r"prompt\.fragments"):
        UserPromptConfig(fragments=fragments)


def test_user_prompt_fragments_defaults_and_disable() -> None:
    assert UserPromptConfig().fragments == {}
    assert UserPromptConfig(fragments={"app-preview.v1": ""}).fragments == {
        "app-preview.v1": ""
    }


def test_cli_auto_envvar_prefix():
    """Test that the main CLI command has auto_envvar_prefix='GPTME' set."""
    from gptme.cli.main import main

    # Verify the Click command has auto_envvar_prefix configured
    assert main.context_settings.get("auto_envvar_prefix") == "GPTME"

    # Verify key options would resolve to expected GPTME_* env var names
    params = {p.name: p for p in main.params}
    assert "model" in params, "CLI should have --model option"
    assert "tool_format" in params, "CLI should have --tool-format option"
    assert "prune_tool_output" in params, "CLI should have --prune-tool-output option"
    assert "workspace" in params, "CLI should have --workspace option"


def test_setup_config_from_cli_merges_prune_tool_output_override(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    logdir = tmp_path / "logs"
    logdir.mkdir()
    (logdir / "config.toml").write_text(
        f"""[chat]
workspace = "{workspace.as_posix()}"

[env]
EXISTING = "1"
"""
    )

    config = setup_config_from_cli(
        workspace=workspace,
        logdir=logdir,
        model=None,
        tool_allowlist=None,
        tool_format=None,
        prune_tool_output=True,
        stream=True,
        interactive=True,
        agent_path=None,
    )

    assert config.chat is not None
    assert config.chat.env["EXISTING"] == "1"
    assert config.chat.env["PRUNE_TOOL_OUTPUT"] == "1"


@pytest.mark.parametrize(
    ("env_var", "env_val", "flag", "expected"),
    [
        ("PRUNE_TOOL_OUTPUT", "1", False, False),
        ("PRUNE_TOOL_OUTPUT", "0", True, True),
        ("GPTME_PRUNE_TOOL_OUTPUT", "1", False, False),
        ("GPTME_PRUNE_TOOL_OUTPUT", "0", True, True),
    ],
)
def test_setup_config_from_cli_prune_tool_output_overrides_env(
    tmp_path, monkeypatch, env_var, env_val, flag, expected
):
    monkeypatch.delenv("PRUNE_TOOL_OUTPUT", raising=False)
    monkeypatch.delenv("GPTME_PRUNE_TOOL_OUTPUT", raising=False)
    monkeypatch.setenv(env_var, env_val)

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    logdir = tmp_path / "logs"
    logdir.mkdir()

    config = setup_config_from_cli(
        workspace=workspace,
        logdir=logdir,
        model=None,
        tool_allowlist=None,
        tool_format=None,
        prune_tool_output=flag,
        stream=True,
        interactive=False,
        agent_path=None,
    )

    assert config.get_env_bool("PRUNE_TOOL_OUTPUT") is expected


def test_tool_exclusion_config(tmp_path):
    """Test that '-' prefixed tool_allowlist excludes tools from defaults."""
    from gptme.config import setup_config_from_cli

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    logdir = tmp_path / "logs"
    logdir.mkdir()

    # Get default tools for comparison
    from gptme.tools import get_toolchain

    default_tools = [tool.name for tool in get_toolchain(None)]
    assert "browser" in default_tools or "shell" in default_tools, (
        "Need at least one default tool to test exclusion"
    )

    # Pick a tool that exists in defaults to exclude
    tool_to_exclude = default_tools[0]

    config = setup_config_from_cli(
        workspace=workspace,
        logdir=logdir,
        model=None,
        tool_allowlist=f"-{tool_to_exclude}",
        tool_format=None,
        stream=True,
        interactive=True,
        agent_path=None,
    )

    assert config.chat is not None
    assert config.chat.tools is not None
    assert tool_to_exclude not in config.chat.tools, (
        f"Excluded tool '{tool_to_exclude}' should not be in tools list"
    )
    # Other default tools should still be present (minus the excluded one)
    remaining_defaults = [t for t in default_tools if t != tool_to_exclude]
    for tool in remaining_defaults:
        assert tool in config.chat.tools, (
            f"Non-excluded default tool '{tool}' should still be present"
        )


def test_tool_exclusion_multiple(tmp_path):
    """Test excluding multiple tools with '-' prefix."""
    from gptme.config import setup_config_from_cli
    from gptme.tools import get_toolchain

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    logdir = tmp_path / "logs"
    logdir.mkdir()

    default_tools = [tool.name for tool in get_toolchain(None)]
    # Exclude first two tools
    tools_to_exclude = default_tools[:2]

    config = setup_config_from_cli(
        workspace=workspace,
        logdir=logdir,
        model=None,
        tool_allowlist="-" + ",".join(tools_to_exclude),
        tool_format=None,
        stream=True,
        interactive=True,
        agent_path=None,
    )

    assert config.chat is not None
    assert config.chat.tools is not None
    for excluded in tools_to_exclude:
        assert excluded not in config.chat.tools, (
            f"Excluded tool '{excluded}' should not be in tools list"
        )
    # Also verify the remaining default tools are still present
    remaining_defaults = [t for t in default_tools if t not in tools_to_exclude]
    for tool in remaining_defaults:
        assert tool in config.chat.tools, (
            f"Default tool '{tool}' should still be in tools list after exclusion"
        )


def test_setup_config_from_cli_read_only_preset(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    logdir = tmp_path / "logs"
    logdir.mkdir()

    config = setup_config_from_cli(
        workspace=workspace,
        logdir=logdir,
        model=None,
        tool_allowlist="read-only",
        tool_format=None,
        stream=True,
        interactive=True,
        agent_path=None,
    )

    assert config.chat is not None
    # Preset name is persisted verbatim so that resume detection is unambiguous.
    assert config.chat.tools == ["read-only"]


def test_setup_config_from_cli_read_only_preset_does_not_add_complete(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    logdir = tmp_path / "logs"
    logdir.mkdir()

    config = setup_config_from_cli(
        workspace=workspace,
        logdir=logdir,
        model=None,
        tool_allowlist="read-only",
        tool_format=None,
        stream=True,
        interactive=False,
        agent_path=None,
    )

    assert config.chat is not None
    # Preset name is persisted verbatim (not expanded) to preserve provenance.
    assert config.chat.tools == ["read-only"]
    assert "complete" not in (config.chat.tools or [])


def test_setup_config_from_cli_explicit_read_tool_adds_complete_noninteractive(
    tmp_path,
):
    """--tools read (explicit, not a preset) must still get 'complete' in non-interactive mode.

    Greptile P1: expansion-based detection conflated an explicit ["read"] allowlist
    with the read-only preset, incorrectly suppressing 'complete'.
    """
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    logdir = tmp_path / "logs"
    logdir.mkdir()

    config = setup_config_from_cli(
        workspace=workspace,
        logdir=logdir,
        model=None,
        tool_allowlist="read",
        tool_format=None,
        stream=True,
        interactive=False,
        agent_path=None,
    )

    assert config.chat is not None
    assert "complete" in (config.chat.tools or []), (
        "Non-interactive session with explicit --tools read must include 'complete'; "
        f"got tools={config.chat.tools}"
    )


def test_setup_config_from_cli_read_only_preset_survives_noninteractive_resume(
    tmp_path,
):
    """Non-interactive resume of a read-only session must not append 'complete'.

    The preset name is persisted verbatim so that resumed sessions can detect
    it unambiguously without relying on expansion-equality heuristics.
    """
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    logdir = tmp_path / "logs"
    logdir.mkdir()

    # Initial session: create the conversation with read-only preset
    setup_config_from_cli(
        workspace=workspace,
        logdir=logdir,
        model=None,
        tool_allowlist="read-only",
        tool_format=None,
        stream=True,
        interactive=False,
        agent_path=None,
    )

    # Resume non-interactively without repeating --tools: preset must hold
    resumed = setup_config_from_cli(
        workspace=workspace,
        logdir=logdir,
        model=None,
        tool_allowlist=None,
        tool_format=None,
        stream=True,
        interactive=False,
        agent_path=None,
    )

    assert resumed.chat is not None
    assert resumed.chat.tools == ["read-only"], (
        "Non-interactive resume of a read-only session silently changed tools: "
        f"{resumed.chat.tools}"
    )
    assert "complete" not in (resumed.chat.tools or []), (
        "Non-interactive resume of a read-only session silently added 'complete': "
        f"{resumed.chat.tools}"
    )


def test_setup_config_from_cli_tool_allowlist_env_trailing_comma(tmp_path, monkeypatch):
    """TOOL_ALLOWLIST env var with a trailing comma must not raise or add an empty tool.

    Regression for P2 finding: 'read-only,' split into ['read-only', ''] which
    then failed the len==1 preset check, causing 'complete' to be appended and
    expand_tool_allowlist_presets to raise ValueError.
    """
    monkeypatch.setenv("TOOL_ALLOWLIST", "read-only,")

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    logdir = tmp_path / "logs"
    logdir.mkdir()

    config = setup_config_from_cli(
        workspace=workspace,
        logdir=logdir,
        model=None,
        tool_allowlist=None,
        tool_format=None,
        stream=True,
        interactive=False,
        agent_path=None,
    )

    assert config.chat is not None
    # Trailing comma is stripped; preset name is preserved verbatim.
    assert config.chat.tools == ["read-only"]
    assert "complete" not in (config.chat.tools or [])
    assert "" not in (config.chat.tools or [])


def test_setup_config_from_cli_preset_exclusion_raises(tmp_path):
    """Using '-read-only' exclusion syntax must raise, not silently use the full toolset.

    Security regression: 'read-only' is now in _known_tool_names (as a preset)
    so '-read-only' passes CLI validation. The exclusion branch must raise
    ValueError (promoted from a warning) so the call fails closed instead of
    proceeding with the full default toolset — a fail-open security boundary.
    """
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    logdir = tmp_path / "logs"
    logdir.mkdir()

    with pytest.raises(ValueError, match="Cannot exclude preset name 'read-only'"):
        setup_config_from_cli(
            workspace=workspace,
            logdir=logdir,
            model=None,
            tool_allowlist="-read-only",
            tool_format=None,
            stream=True,
            interactive=False,
            agent_path=None,
        )


def test_setup_config_from_cli_tool_allowlist_direct_trailing_comma(tmp_path):
    """Direct tool_allowlist parameter with trailing comma must not crash or add empty tool.

    Regression for P2 finding: the env-var branch already filtered empty
    elements ('if tool.strip()'), but the normal-mode branch (direct parameter
    path) did not.  'read-only,' split to ['read-only', ''], which failed the
    len==1 preset check, causing 'complete' to be appended and
    expand_tool_allowlist_presets to raise ValueError (preset cannot combine
    with other tools).
    """
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    logdir = tmp_path / "logs"
    logdir.mkdir()

    config = setup_config_from_cli(
        workspace=workspace,
        logdir=logdir,
        model=None,
        tool_allowlist="read-only,",
        tool_format=None,
        stream=True,
        interactive=False,
        agent_path=None,
    )

    assert config.chat is not None
    # Trailing comma is stripped; preset name is preserved verbatim.
    assert config.chat.tools == ["read-only"]
    assert "complete" not in (config.chat.tools or [])
    assert "" not in (config.chat.tools or [])


def test_custom_tool_file_allowlist_preserved(tmp_path):
    """Custom .py tool paths should survive CLI config setup unchanged."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    logdir = tmp_path / "logs"
    logdir.mkdir()
    tool_file = tmp_path / "custom_tool.py"
    tool_file.write_text(
        "from gptme.tools.base import ToolSpec\n\n"
        "custom_tool = ToolSpec(name='custom_tool', desc='Custom tool')\n"
    )

    config = setup_config_from_cli(
        workspace=workspace,
        logdir=logdir,
        model=None,
        tool_allowlist=str(tool_file),
        tool_format=None,
        stream=True,
        interactive=True,
        agent_path=None,
    )

    assert config.chat is not None
    assert config.chat.tools == [str(tool_file.resolve())]


def test_custom_tool_file_mixed_allowlist(tmp_path):
    """Named tools and custom .py file paths should both be preserved in a mixed allowlist."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    logdir = tmp_path / "logs"
    logdir.mkdir()
    tool_file = tmp_path / "custom_tool.py"
    tool_file.write_text(
        "from gptme.tools.base import ToolSpec\n\n"
        "custom_tool = ToolSpec(name='custom_tool', desc='Custom tool')\n"
    )

    config = setup_config_from_cli(
        workspace=workspace,
        logdir=logdir,
        model=None,
        tool_allowlist=f"shell,{tool_file}",
        tool_format=None,
        stream=True,
        interactive=True,
        agent_path=None,
    )

    assert config.chat is not None
    tools = config.chat.tools
    assert tools is not None
    assert "shell" in tools
    assert str(tool_file.resolve()) in tools


def test_set_config_value_creates_intermediate_sections(tmp_path, monkeypatch):
    """Test that set_config_value creates missing intermediate TOML sections.

    Regression test: previously d.get(key, {}) returned a detached dict,
    so writes to non-existent sections were silently lost.
    """
    import gptme.config.user as user_mod

    config_file = tmp_path / "config.toml"
    config_file.write_text("")  # empty config

    monkeypatch.setattr(user_mod, "config_path", str(config_file))
    # Suppress reload_config (imported locally from gptme.config.core)
    monkeypatch.setattr("gptme.config.core.reload_config", lambda: None)

    user_mod.set_config_value("user.name", "Alice")

    result = tomlkit.loads(config_file.read_text()).unwrap()
    assert "user" in result
    assert result["user"]["name"] == "Alice"


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize(
    "initial",
    [
        "providers = []\n",
        'providers = [{name = "other", base_url = "http://localhost:9000/v1"}]\n',
        '[[providers]]\nname = "other"\nbase_url = "http://localhost:9000/v1"\n',
    ],
)
def test_save_provider_config_normalizes_provider_arrays(
    tmp_path, monkeypatch, local, initial
):
    """The generated empty array and valid inline arrays must remain valid TOML."""
    import gptme.config.user as user_mod
    from gptme.config.models import ProviderConfig

    main_file = tmp_path / "config.toml"
    local_file = tmp_path / "config.local.toml"
    main_file.write_text(initial if not local else "# main untouched\n")
    if local:
        local_file.write_text(initial)
    target = local_file if local else main_file
    monkeypatch.setattr(user_mod, "config_path", str(main_file))
    monkeypatch.setattr(
        user_mod, "get_user_config_paths", lambda: (main_file, local_file)
    )
    unrelated = '\n# Keep this setting\n[user]\nname = "Alice"\n'
    target.write_text(target.read_text() + unrelated)

    for model in ("first-model", "updated-model"):
        user_mod.save_provider_config(
            ProviderConfig(
                name="fixture",
                base_url="http://localhost:8000/v1",
                default_model=model,
            ),
            reload=False,
            local=local,
        )
        # Reparse the bytes, rather than trusting the in-memory TOML container.
        text = target.read_text()
        result = tomlkit.loads(text).unwrap()
        expected = (
            []
            if initial.startswith("providers = []")
            else [{"name": "other", "base_url": "http://localhost:9000/v1"}]
        )
        assert result["providers"] == expected + [
            {
                "name": "fixture",
                "base_url": "http://localhost:8000/v1",
                "default_model": model,
            }
        ]
        assert result["user"]["name"] == "Alice"
        assert "# Keep this setting" in text
        assert "[[providers]]" in text
    if local:
        assert main_file.read_text() == "# main untouched\n"


def test_save_provider_config_upserts_existing_provider(tmp_path, monkeypatch):
    """Repeated setup runs for the same provider should not append duplicates."""
    import gptme.config.user as user_mod
    from gptme.config.models import ProviderConfig

    config_file = tmp_path / "config.toml"
    config_file.write_text("")
    monkeypatch.setattr(user_mod, "config_path", str(config_file))

    user_mod.save_provider_config(
        ProviderConfig(
            name="local",
            base_url="http://localhost:11434/v1",
            default_model="llama3",
        ),
        reload=False,
    )
    user_mod.save_provider_config(
        ProviderConfig(
            name="local",
            base_url="http://127.0.0.1:8000/v1",
            api_key="sk-local",
            default_model="qwen3",
        ),
        reload=False,
    )

    result = tomlkit.loads(config_file.read_text()).unwrap()
    assert len(result["providers"]) == 1
    assert result["providers"][0] == {
        "name": "local",
        "base_url": "http://127.0.0.1:8000/v1",
        "api_key": "sk-local",
        "default_model": "qwen3",
    }


def test_provider_config_save_load_roundtrip(tmp_path, monkeypatch):
    """save_provider_config followed by load_user_config returns the same provider fields."""
    import gptme.config.user as user_mod
    from gptme.config.models import ProviderConfig

    config_file = tmp_path / "config.toml"
    config_file.write_text("")
    monkeypatch.setattr(user_mod, "config_path", str(config_file))

    provider = ProviderConfig(
        name="mylocal",
        base_url="http://localhost:8080/v1",
        api_key="sk-test",
        default_model="gpt-4o-mini",
    )
    user_mod.save_provider_config(provider, reload=False)

    loaded = load_user_config(str(config_file))
    assert loaded.providers is not None
    assert len(loaded.providers) == 1
    p = loaded.providers[0]
    assert p.name == "mylocal"
    assert p.base_url == "http://localhost:8080/v1"
    assert p.api_key == "sk-test"
    assert p.default_model == "gpt-4o-mini"


def test_provider_config_save_load_roundtrip_multiple_providers(tmp_path, monkeypatch):
    """Multiple distinct providers written via save_provider_config all survive load_user_config.

    Covers the case where a user adds two providers sequentially and then loads;
    the previous upsert test only validates that *the same* name is not duplicated.
    """
    import gptme.config.user as user_mod
    from gptme.config.models import ProviderConfig

    config_file = tmp_path / "config.toml"
    config_file.write_text("")
    monkeypatch.setattr(user_mod, "config_path", str(config_file))

    user_mod.save_provider_config(
        ProviderConfig(name="alpha", base_url="http://alpha/v1", default_model="m1"),
        reload=False,
    )
    user_mod.save_provider_config(
        ProviderConfig(name="beta", base_url="http://beta/v1", api_key="sk-beta"),
        reload=False,
    )

    loaded = load_user_config(str(config_file))
    assert loaded.providers is not None
    assert len(loaded.providers) == 2
    names = {p.name for p in loaded.providers}
    assert names == {"alpha", "beta"}
    alpha = next(p for p in loaded.providers if p.name == "alpha")
    beta = next(p for p in loaded.providers if p.name == "beta")
    assert alpha.base_url == "http://alpha/v1"
    assert alpha.default_model == "m1"
    assert beta.base_url == "http://beta/v1"
    assert beta.api_key == "sk-beta"


def test_provider_config_save_load_roundtrip_non_ascii_name(tmp_path, monkeypatch):
    """Provider names with non-ASCII characters survive a write-load roundtrip."""
    import gptme.config.user as user_mod
    from gptme.config.models import ProviderConfig

    config_file = tmp_path / "config.toml"
    config_file.write_text("")
    monkeypatch.setattr(user_mod, "config_path", str(config_file))

    provider = ProviderConfig(
        name="lokal-åäö",
        base_url="http://localhost:9999/v1",
    )
    user_mod.save_provider_config(provider, reload=False)

    loaded = load_user_config(str(config_file))
    assert loaded.providers is not None
    assert len(loaded.providers) == 1
    assert loaded.providers[0].name == "lokal-åäö"
    assert loaded.providers[0].base_url == "http://localhost:9999/v1"


def test_repair_providers_corruption_single(tmp_path, monkeypatch):
    """_load_config_doc auto-repairs the providers = [...table...] corruption."""
    import gptme.config.user as user_mod

    # Reproduce the exact corrupted output written by an unfixed gptme:
    # tomlkit serialises a Table appended to an Array as inline table syntax.
    corrupted = (
        'providers = [name = "myprovider"\n'
        'base_url = "http://localhost:8080/v1"\n'
        'default_model = "my-model"\n'
        "]\n"
    )
    config_file = tmp_path / "config.toml"
    config_file.write_text(corrupted, encoding="utf-8")
    monkeypatch.setattr(user_mod, "config_path", str(config_file))

    doc = user_mod._load_config_doc(str(config_file))
    result = doc.unwrap()

    assert isinstance(result["providers"], list)
    assert len(result["providers"]) == 1
    assert result["providers"][0]["name"] == "myprovider"
    assert result["providers"][0]["base_url"] == "http://localhost:8080/v1"
    assert result["providers"][0]["default_model"] == "my-model"

    # Loading recovers in memory only; an explicit save persists the repair.
    assert config_file.read_text(encoding="utf-8") == corrupted
    user_mod.set_config_value("env.MODEL", "myprovider/my-model", reload=False)
    saved = tomlkit.loads(config_file.read_text(encoding="utf-8")).unwrap()
    assert saved["providers"] == result["providers"]
    assert saved["env"]["MODEL"] == "myprovider/my-model"


def test_repair_providers_corruption_multiple(tmp_path, monkeypatch):
    """_load_config_doc repairs two providers encoded in the corrupted format."""
    import gptme.config.user as user_mod

    corrupted = (
        'providers = [name = "first"\n'
        'base_url = "http://localhost:8080/v1"\n'
        ', name = "second"\n'
        'base_url = "http://localhost:9090/v1"\n'
        "]\n"
    )
    config_file = tmp_path / "config.toml"
    config_file.write_text(corrupted, encoding="utf-8")
    monkeypatch.setattr(user_mod, "config_path", str(config_file))

    doc = user_mod._load_config_doc(str(config_file))
    result = doc.unwrap()

    assert len(result["providers"]) == 2
    names = [p["name"] for p in result["providers"]]
    assert names == ["first", "second"]


def test_repair_providers_corruption_preserves_other_settings(tmp_path, monkeypatch):
    """Repair does not touch non-providers settings in the config file."""
    import gptme.config.user as user_mod

    corrupted = (
        'providers = [name = "local"\n'
        'base_url = "http://localhost:11434/v1"\n'
        'default_model = "llama3"\n'
        "]\n"
        "\n"
        "[env]\n"
        'ANTHROPIC_API_KEY = "sk-ant-test"\n'
    )
    config_file = tmp_path / "config.toml"
    config_file.write_text(corrupted, encoding="utf-8")
    monkeypatch.setattr(user_mod, "config_path", str(config_file))

    doc = user_mod._load_config_doc(str(config_file))
    result = doc.unwrap()

    assert result["providers"][0]["name"] == "local"
    # Unrelated settings must survive the repair
    assert result["env"]["ANTHROPIC_API_KEY"] == "sk-ant-test"


def test_repair_providers_corruption_root_settings_after_block(tmp_path, monkeypatch):
    """Root settings that follow the corrupted block must stay at root, not inside a provider."""
    import gptme.config.user as user_mod

    corrupted = (
        'providers = [name = "local"\n'
        'base_url = "http://localhost:11434/v1"\n'
        "]\n"
        "\n"
        "[env]\n"
        'MODEL = "local/llama3"\n'
    )
    config_file = tmp_path / "config.toml"
    config_file.write_text(corrupted, encoding="utf-8")
    monkeypatch.setattr(user_mod, "config_path", str(config_file))

    doc = user_mod._load_config_doc(str(config_file))
    result = doc.unwrap()

    assert result["providers"][0]["name"] == "local"
    # [env] must be a root section, not absorbed into the provider table
    assert "env" in result
    assert result["env"]["MODEL"] == "local/llama3"
    assert "env" not in result["providers"][0]


def test_repair_providers_corruption_quoted_comma_in_url(tmp_path, monkeypatch):
    """A comma inside a quoted URL value must not be treated as a provider separator."""
    import gptme.config.user as user_mod

    corrupted = (
        'providers = [name = "myprovider"\n'
        'base_url = "http://localhost:8080/v1?opts=a,b=c"\n'
        'default_model = "my-model"\n'
        "]\n"
    )
    config_file = tmp_path / "config.toml"
    config_file.write_text(corrupted, encoding="utf-8")
    monkeypatch.setattr(user_mod, "config_path", str(config_file))

    doc = user_mod._load_config_doc(str(config_file))
    result = doc.unwrap()

    assert len(result["providers"]) == 1
    assert result["providers"][0]["base_url"] == "http://localhost:8080/v1?opts=a,b=c"


@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
@pytest.mark.parametrize(
    "api_key",
    [
        "key\\",
        "key\\\\",
        'key\\",b=c',
        "token]#suffix",
        'token"]#suffix',
        "token]\nsuffix",
    ],
)
def test_repair_providers_corruption_escaped_backslashes(tmp_path, api_key, newline):
    """Repair preserves escaped strings and still separates the next provider."""
    import gptme.config.user as user_mod

    providers = [
        {"name": "first", "base_url": "http://localhost:8080/v1", "api_key": api_key},
        {"name": "second", "base_url": "http://localhost:9090/v1"},
    ]
    # Use the old writer's Array-of-Table mistake to generate real escaped TOML.
    broken_array = tomlkit.array()
    for provider in providers:
        table = tomlkit.table()
        table.update(provider)
        broken_array.append(table)
    corrupted = tomlkit.dumps({"providers": broken_array}).replace("\n", newline)
    with pytest.raises(tomlkit.exceptions.TOMLKitError):
        tomlkit.loads(corrupted)

    config_file = tmp_path / "config.toml"
    config_file.write_bytes(corrupted.encode("utf-8"))
    doc = user_mod._load_config_doc(str(config_file))

    assert doc.unwrap()["providers"] == providers
    assert config_file.read_bytes() == corrupted.encode("utf-8")
    # Repeated loading must recover the same values without rewriting the file.
    assert user_mod._load_config_doc(str(config_file)).unwrap() == doc.unwrap()
    assert config_file.read_bytes() == corrupted.encode("utf-8")


@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
@pytest.mark.parametrize(
    "comment",
    [
        '# note, api_key = "fake"',
        '# unmatched " quote, api_key = "fake"',
        '# bracket ] and comma, api_key = "fake"',
    ],
)
def test_repair_providers_corruption_comment_separators(
    tmp_path, monkeypatch, newline, comment
):
    """Comment punctuation must not split providers or activate commented keys."""
    import gptme.config.user as user_mod

    corrupted = (
        'providers = [name = "local"\n' + comment + "\n"
        'base_url = "http://localhost/v1#fragment,a=b"\n'
        ', name = "second"\nbase_url = "http://localhost:9090/v1"\n]\n'
    ).replace("\n", newline)
    expected = [
        {"name": "local", "base_url": "http://localhost/v1#fragment,a=b"},
        {"name": "second", "base_url": "http://localhost:9090/v1"},
    ]
    config_file = tmp_path / "config.toml"
    original = corrupted.encode("utf-8")
    config_file.write_bytes(original)
    monkeypatch.setattr(user_mod, "config_path", str(config_file))

    doc = user_mod._load_config_doc(str(config_file))
    assert doc.unwrap()["providers"] == expected
    assert config_file.read_bytes() == original
    cfg = user_mod.load_user_config(str(config_file))
    assert [p.name for p in cfg.providers] == ["local", "second"]
    assert all(p.api_key is None for p in cfg.providers)

    user_mod.set_config_value("env.MODEL", "local/new-model", reload=False)
    saved = tomlkit.loads(config_file.read_text(encoding="utf-8")).unwrap()
    assert saved["providers"] == expected
    assert saved["env"] == {"MODEL": "local/new-model"}


def test_repair_providers_corruption_trailing_comment(tmp_path, monkeypatch):
    """A comment survives in-memory recovery and a subsequent explicit save."""
    import gptme.config.user as user_mod

    config_file = tmp_path / "config.toml"
    corrupted = (
        'providers = [name = "local"\nbase_url = "http://localhost/v1"\n'
        '] # custom providers\nenv = { MODEL = "local/model" }\n'
    )
    config_file.write_text(corrupted, encoding="utf-8")
    monkeypatch.setattr(user_mod, "config_path", str(config_file))

    doc = user_mod._load_config_doc(str(config_file))
    result = doc.unwrap()
    assert result["providers"] == [{"name": "local", "base_url": "http://localhost/v1"}]
    assert result["env"] == {"MODEL": "local/model"}
    assert "# custom providers" in tomlkit.dumps(doc)
    assert config_file.read_text(encoding="utf-8") == corrupted

    user_mod.set_config_value("env.MODEL", "local/new-model", reload=False)
    saved_text = config_file.read_text(encoding="utf-8")
    saved = tomlkit.loads(saved_text).unwrap()
    assert "# custom providers" in saved_text
    assert saved["providers"] == result["providers"]
    assert saved["env"] == {"MODEL": "local/new-model"}


def test_repair_providers_corruption_legacy_encoding_stays_in_memory(
    tmp_path, monkeypatch
):
    """Startup must not create a less-private backup of a legacy-encoded secret."""
    import gptme.config.user as user_mod

    config_file = tmp_path / "config.toml"
    corrupted = (
        'providers = [name = "local"\nbase_url = "http://localhost/v1"\n'
        'api_key = "sëcret"\n]\n'
    ).encode("cp1252")
    config_file.write_bytes(corrupted)
    config_file.chmod(0o600)
    monkeypatch.setattr(user_mod, "_legacy_codec_candidates", lambda: ["cp1252"])
    monkeypatch.setattr(user_mod, "_encoding_unverified", set())

    doc = user_mod._load_config_doc(str(config_file)).unwrap()

    assert doc["providers"][0]["api_key"] == "sëcret"
    assert config_file.read_bytes() == corrupted
    assert list(tmp_path.iterdir()) == [config_file]

    # Startup's cosmetic unknown-key cleanup must not persist the in-memory
    # repair or fall back to creating the unsafe backup either.
    config_file.write_bytes(b"stray_key = 1\n" + corrupted)
    monkeypatch.setattr(user_mod, "config_path", str(config_file))
    cfg = user_mod.load_user_config(str(config_file))
    assert cfg.providers[0].api_key == "sëcret"
    assert config_file.read_bytes() == b"stray_key = 1\n" + corrupted
    assert list(tmp_path.iterdir()) == [config_file]


@pytest.mark.parametrize("section", ["[plugin.foo]", "[env]", "[[mcp.servers]]"])
def test_repair_providers_corruption_refuses_nested_setting(tmp_path, section):
    """A nested setting named providers must never become global providers."""
    import gptme.config.user as user_mod

    config_file = tmp_path / "config.toml"
    corrupted = (
        section + '\nproviders = [name = "local"\nbase_url = "http://localhost/v1"\n]\n'
    ).encode()
    config_file.write_bytes(corrupted)

    with pytest.raises(tomlkit.exceptions.TOMLKitError):
        user_mod._load_config_doc(str(config_file))
    assert config_file.read_bytes() == corrupted


def test_repair_providers_corruption_local_config(tmp_path, monkeypatch):
    """Corruption in config.local.toml is auto-repaired the same as config.toml."""
    import gptme.config.user as user_mod

    # Empty main config
    config_file = tmp_path / "config.toml"
    config_file.write_text("", encoding="utf-8")

    corrupted_local = (
        'providers = [name = "local"\n'
        'base_url = "http://localhost:11434/v1"\n'
        'default_model = "llama3"\n'
        "]\n"
    )
    local_file = tmp_path / "config.local.toml"
    local_file.write_text(corrupted_local, encoding="utf-8")
    monkeypatch.setattr(user_mod, "config_path", str(config_file))

    # load_user_config must not raise even with corrupted local config
    cfg = user_mod.load_user_config(str(config_file))
    assert any(p.name == "local" for p in cfg.providers)


def test_provider_config_save_load_roundtrip_inline_array(tmp_path, monkeypatch):
    """Adding a provider to a config that already has an inline-array providers key survives load.

    Reproduces the gptme#4806 failure: when providers = [{...}] is already written as
    an inline Array, save_provider_config casts it to AoT which corrupts the TOML file.
    """
    import gptme.config.user as user_mod
    from gptme.config.models import ProviderConfig

    config_file = tmp_path / "config.toml"
    config_file.write_text(
        'providers = [{name = "existing", base_url = "http://existing/v1"}]\n'
    )
    monkeypatch.setattr(user_mod, "config_path", str(config_file))

    user_mod.save_provider_config(
        ProviderConfig(name="new", base_url="http://new/v1"),
        reload=False,
    )

    loaded = load_user_config(str(config_file))
    assert loaded.providers is not None
    assert len(loaded.providers) == 2
    names = {p.name for p in loaded.providers}
    assert names == {"existing", "new"}


def test_provider_config_save_load_roundtrip_empty_array(tmp_path, monkeypatch):
    """Adding a provider to a config with providers = [] (empty inline array) survives load.

    Reproduces the exact gptme#4806 failure path: the first no-key custom-provider
    setup writes providers = [], and a later save_provider_config corrupts the file.
    """
    import gptme.config.user as user_mod
    from gptme.config.models import ProviderConfig

    config_file = tmp_path / "config.toml"
    config_file.write_text("providers = []\n")
    monkeypatch.setattr(user_mod, "config_path", str(config_file))

    user_mod.save_provider_config(
        ProviderConfig(name="local", base_url="http://localhost:11434/v1"),
        reload=False,
    )

    loaded = load_user_config(str(config_file))
    assert loaded.providers is not None
    assert len(loaded.providers) == 1
    assert loaded.providers[0].name == "local"
    assert loaded.providers[0].base_url == "http://localhost:11434/v1"


def test_chat_config_save_transition_empty_dir_to_symlink(tmp_path, requires_symlinks):
    """Test that save() replaces an empty from_logdir workspace directory with a symlink."""
    logdir = tmp_path / "conversation-save-transition"

    # Simulate from_logdir creating workspace dir
    config = ChatConfig.from_logdir(logdir)
    assert (logdir / "workspace").is_dir()
    assert not (logdir / "workspace").is_symlink()

    # Now save() with a workspace change — the empty dir should become a symlink
    custom_workspace = tmp_path / "custom-workspace"
    custom_workspace.mkdir()
    config = replace(config, workspace=custom_workspace)
    config._logdir = logdir
    config.save()

    assert (logdir / "workspace").is_symlink()
    assert (logdir / "workspace").resolve() == custom_workspace


def test_logmanager_workspace_fallback_when_symlink_absent(tmp_path):
    """Test that LogManager.workspace falls back to ChatConfig if symlink is missing."""
    from gptme.logmanager import LogManager

    logdir = tmp_path / "conversation-fallback"
    logdir.mkdir()
    custom_workspace = tmp_path / "custom-workspace"
    custom_workspace.mkdir()

    # Save config with custom workspace
    config = ChatConfig(_logdir=logdir, workspace=custom_workspace)
    config.save()

    # If workspace symlink was created, remove it to simulate environments without symlinks
    ws_symlink = logdir / "workspace"
    if ws_symlink.is_symlink() or ws_symlink.is_file():
        ws_symlink.unlink()
    elif ws_symlink.is_dir():
        ws_symlink.rmdir()

    assert not ws_symlink.exists()

    manager = LogManager.load(logdir, create=True)
    assert manager.workspace == custom_workspace


def test_get_env_required_checks_gptme_prefix(monkeypatch):
    """Test that get_env_required checks GPTME_ prefixed env vars like get_env does."""
    from gptme.config.models import UserConfig

    config = Config(user=UserConfig())

    # Set GPTME_OPENAI_API_KEY but not OPENAI_API_KEY
    monkeypatch.setenv("GPTME_OPENAI_API_KEY", "test-key-123")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    result = config.get_env_required("OPENAI_API_KEY")
    assert result == "test-key-123"


def test_chat_config_from_logdir_creates_workspace(tmp_path):
    """Test that from_logdir creates a per-conversation workspace directory."""
    logdir = tmp_path / "conversation-abc"
    workspace = logdir / "workspace"

    assert not logdir.exists()
    assert not workspace.exists()

    config = ChatConfig.from_logdir(logdir)

    assert workspace.is_dir()
    assert config.workspace.resolve() == workspace.resolve()
    assert config._logdir == logdir


def test_chat_config_from_logdir_uses_existing_workspace(tmp_path):
    """Test that from_logdir reuses an existing workspace directory."""
    logdir = tmp_path / "conversation-existing"
    workspace = logdir / "workspace"
    workspace.mkdir(parents=True)
    (workspace / "existing_file.txt").write_text("hello")

    assert logdir.is_dir()
    assert workspace.is_dir()

    config = ChatConfig.from_logdir(logdir)

    assert config.workspace.resolve() == workspace.resolve()
    assert (workspace / "existing_file.txt").exists()


def test_chat_config_load_or_create_uses_cli_cwd_for_new_conversation(
    tmp_path, monkeypatch
):
    """New conversations use the CLI workspace (cwd), not the auto-created logdir workspace.

    from_logdir creates logdir/workspace as a server-safe default, but CLI sessions
    should land in the user's current directory, not an isolated per-conversation dir.
    Server sessions must explicitly pass workspace='@log' in their request config.
    """
    logdir = tmp_path / "conversation-new"
    cli_cwd = tmp_path / "user-project"
    cli_cwd.mkdir()
    monkeypatch.chdir(cli_cwd)

    config = ChatConfig.load_or_create(logdir, ChatConfig())

    # CLI workspace (cwd) wins over the auto-created logdir/workspace.
    assert config.workspace.resolve() == cli_cwd.resolve()


def test_chat_config_load_or_create_server_explicit_log_workspace(
    tmp_path, monkeypatch
):
    """Server sessions get logdir/workspace when they explicitly request '@log'."""
    logdir = tmp_path / "conversation-server"
    server_cwd = tmp_path / "server-cwd"
    server_cwd.mkdir()
    monkeypatch.chdir(server_cwd)

    # Simulate what api_v2.py does: explicitly request @log workspace.
    request_config = ChatConfig.from_dict(
        {"_logdir": logdir, "chat": {"workspace": "@log"}},
        create_workspace=False,
    )
    config = ChatConfig.load_or_create(logdir, request_config)

    expected_workspace = (logdir / "workspace").resolve()
    assert config.workspace.resolve() == expected_workspace


def test_user_config_plugins_parsed(tmp_path):
    """[plugins] in the user config is parsed (not an 'unknown key')."""
    temp_user_config = str(tmp_path / "config.toml")
    with open(temp_user_config, "w", encoding="utf-8") as f:
        f.write(default_user_config)
        f.write('\n[plugins]\npaths = ["~/plugins"]\nenabled = ["gptme-tts"]\n')
    user = load_user_config(temp_user_config)
    assert user.plugins.paths == ["~/plugins"]
    assert user.plugins.enabled == ["gptme-tts"]


def test_get_plugin_config_layers_user_and_project(tmp_path):
    """get_plugin_config merges user-level and project-level [plugins]."""
    user_plugins = tmp_path / "user_plugins"
    project_plugins = tmp_path / "project_plugins"
    user_plugins.mkdir()
    project_plugins.mkdir()

    temp_user_config = str(tmp_path / "config.toml")
    with open(temp_user_config, "w", encoding="utf-8") as f:
        f.write(default_user_config)
        f.write(
            f'\n[plugins]\npaths = ["{user_plugins.as_posix()}"]\nenabled = ["user-plugin"]\n'
        )

    with open(tmp_path / "gptme.toml", "w", encoding="utf-8") as f:
        f.write(
            f'[plugins]\npaths = ["{project_plugins.as_posix()}"]\nenabled = ["project-plugin"]\n'
        )

    config = Config.from_workspace(tmp_path)
    config = replace(config, user=load_user_config(temp_user_config))

    paths, enabled = config.get_plugin_config()
    resolved = {p.resolve() for p in paths}
    assert user_plugins.resolve() in resolved
    assert project_plugins.resolve() in resolved
    assert enabled is not None
    assert set(enabled) == {"user-plugin", "project-plugin"}


def test_get_plugin_config_omitted_enabled_is_none(tmp_path):
    """No enabled allowlist anywhere => None (all plugins enabled)."""
    temp_user_config = str(tmp_path / "config.toml")
    with open(temp_user_config, "w", encoding="utf-8") as f:
        f.write(default_user_config)

    config = Config.from_workspace(tmp_path)
    config = replace(config, user=load_user_config(temp_user_config))
    _paths, enabled = config.get_plugin_config()
    assert enabled is None


# ---------------------------------------------------------------------------
# Regression tests for set_config_value traversal safety
# ---------------------------------------------------------------------------


def test_set_config_value_rejects_traversal_into_string(monkeypatch, tmp_path):
    """Regression: PATCHing a keypath that traverses through a non-table value
    (e.g. prompt.about_user.foo where about_user is a string) must raise a
    clean ValueError instead of crashing with TypeError -> 500.

    Bug surfaced via dogfood probe of /api/v2/user/config-file PATCH endpoint
    (session bd4d). Before the fix, set_config_value blindly assigned into
    any intermediate node, raising TypeError: 'String' object does not
    support item assignment when the node was a string-valued TOML key.
    """
    import gptme.config.user as user_mod

    temp_config = tmp_path / "config.toml"
    temp_config.write_text(default_user_config)

    # Redirect set_config_value's writes to the temp config; skip the reload
    # step (no need to refresh the in-memory config in a unit test).
    monkeypatch.setattr(user_mod, "config_path", str(temp_config))

    # Traversal through prompt.about_user (a string) must raise ValueError.
    with pytest.raises(ValueError, match="not a table"):
        user_mod.set_config_value("prompt.about_user.foo", "bar", reload=False)

    # Two-level traversal through a string-valued leaf must also raise.
    with pytest.raises(ValueError, match="not a table"):
        user_mod.set_config_value("prompt.about_user.foo.bar", "baz", reload=False)

    # Top-level traversal into a plain string-valued key must raise too.
    with pytest.raises(ValueError, match="not a table"):
        user_mod.set_config_value("prompt.response_preference.x", "y", reload=False)

    # The config file must be untouched (no partial writes).
    content = temp_config.read_text()
    assert "foo" not in content
    assert "bar" not in content


def test_set_config_value_creates_nested_tables(monkeypatch, tmp_path):
    """set_config_value still creates intermediate tables when the path is new,
    so legitimate nested patches like models.new_nested.key are unaffected.
    """
    import gptme.config.user as user_mod

    temp_config = tmp_path / "config.toml"
    temp_config.write_text(default_user_config)
    monkeypatch.setattr(user_mod, "config_path", str(temp_config))

    # Brand-new path: must create intermediate tables and write the leaf.
    user_mod.set_config_value("models.new_nested.key", "hello", reload=False)
    content = temp_config.read_text()
    assert "[models.new_nested]" in content
    assert 'key = "hello"' in content


# ---------------------------------------------------------------------------
# Tests for unknown-key cleanup (issue #2969)
# ---------------------------------------------------------------------------


def test_load_user_config_strips_unknown_top_level_keys(tmp_path):
    """Unknown top-level keys are stripped from disk on load so warnings don't repeat.

    Regression for gptme#2969: contaminated config accumulated foreign keys
    (from fuzzing artifacts, server PUT, or external tooling) and produced
    'Unknown keys in config' warnings on every invocation.
    After load_user_config(), the file on disk must no longer contain those keys.
    """
    config_file = tmp_path / "config.toml"
    config_file.write_text(
        '[user]\nname = "Erik"\n\n'
        "[env]\n\n"
        # Contaminated keys — should be stripped on load
        '[unknown_section]\nfoo = "bar"\n\n'
        'another_foreign_key = "value"\n'
    )

    user = load_user_config(str(config_file))

    # The known keys should still be loaded correctly
    assert user.user.name == "Erik"

    # The config file on disk must no longer contain the unknown keys
    content_after = config_file.read_text()
    assert "unknown_section" not in content_after
    assert "another_foreign_key" not in content_after

    # Loading again must produce no warnings about unknown keys
    import io
    import logging

    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setLevel(logging.WARNING)
    logging.getLogger("gptme.config.user").addHandler(handler)
    try:
        load_user_config(str(config_file))
    finally:
        logging.getLogger("gptme.config.user").removeHandler(handler)
    assert "Unknown keys in config" not in stream.getvalue()


def test_load_user_config_preserves_known_keys_when_stripping(tmp_path):
    """Known top-level keys are never stripped even when unknown keys are present."""
    config_file = tmp_path / "config.toml"
    # Note: in TOML, a bare key after a [section] header belongs to that section.
    # Stray top-level keys must appear before any section header.
    config_file.write_text(
        'stray_key = "should be removed"\n\n'
        '[user]\nname = "Alice"\n\n'
        '[env]\nMY_VAR = "hello"\n\n'
        '[models]\ndefault = "openai/gpt-4o"\n\n'
        "[plugins]\npaths = []\n\n"
        "[mcp]\nenabled = false\n\n"
        "[lessons]\ndirs = []\n\n"
        "[stray_section]\nfoo = 1\n"
    )

    user = load_user_config(str(config_file))

    assert user.user.name == "Alice"
    assert user.env["MY_VAR"] == "hello"
    assert user.models.default == "openai/gpt-4o"
    assert user.mcp is not None and user.mcp.enabled is False

    content_after = config_file.read_text()
    # Known sections must survive
    assert "[user]" in content_after
    assert "[env]" in content_after
    assert "[models]" in content_after
    assert "[plugins]" in content_after
    assert "[mcp]" in content_after
    assert "[lessons]" in content_after
    # Unknown keys must be gone
    assert "stray_key" not in content_after
    assert "stray_section" not in content_after


def test_load_user_config_strips_unknown_keys_from_local_config(tmp_path):
    """Unknown keys in config.local.toml are also stripped on load."""
    config_file = tmp_path / "config.toml"
    config_file.write_text('[user]\nname = "Bob"\n\n[env]\n')

    local_config = tmp_path / "config.local.toml"
    # foreign_local_key must be at the top level (before any section header)
    local_config.write_text(
        'foreign_local_key = "should vanish"\n\n[env]\nSECRET = "abc"\n'
    )

    user = load_user_config(str(config_file))

    assert user.env["SECRET"] == "abc"

    local_after = local_config.read_text()
    assert "foreign_local_key" not in local_after
    assert 'SECRET = "abc"' in local_after


def test_load_user_config_plugin_sections_preserved(tmp_path):
    """[plugin.*] sections (known key) are never mistakenly stripped."""
    config_file = tmp_path / "config.toml"
    config_file.write_text(
        '[user]\nname = "Test"\n\n'
        "[env]\n\n"
        "[plugin.headroom_compressor]\nbudget_tokens = 8000\n"
    )

    user = load_user_config(str(config_file))

    assert user.plugin == {"headroom_compressor": {"budget_tokens": 8000}}

    content_after = config_file.read_text()
    assert "headroom_compressor" in content_after


def test_chat_config_ignores_legacy_gear_key(tmp_path):
    """A conversation saved before --gear was removed must still load."""
    config = ChatConfig.from_dict(
        {
            "chat": {
                "gear": 0,
                "workspace": str(tmp_path),
                "model": "anthropic/claude-sonnet-4-6",
            }
        }
    )

    assert config.model == "anthropic/claude-sonnet-4-6"
    assert not hasattr(config, "gear")


def test_project_config_ignores_legacy_gear_setting():
    """A project config written before --gear was removed must still load."""
    config = ProjectConfig.from_dict({"settings": {"gear": 2}})

    assert not hasattr(config.settings, "gear")


def test_project_config_legacy_flat_roundtrip():
    """The flat form written by to_dict() loads back without dropping exclude."""
    config = ProjectConfig.from_dict(
        {"files": ["README.md"], "exclude": ["secret.md"], "context_cmd": "echo"}
    )
    assert config.files == ["README.md"]
    assert config.exclude == ["secret.md"]
    assert config.context_cmd == "echo"

    reloaded = ProjectConfig.from_dict(config.to_dict())
    assert reloaded.exclude == ["secret.md"]


def test_agent_and_user_color_config(tmp_path, caplog):
    """[agent].color / [user].color are accepted; invalid colors warn, not fail."""
    # Explicit level: another test may leave the root logger at CRITICAL.
    caplog.set_level(logging.WARNING, logger="gptme.constants")
    config = ProjectConfig.from_dict({"agent": {"name": "Bob", "color": "#e5a50a"}})
    assert config.agent is not None
    assert config.agent.color == "#e5a50a"

    config = ProjectConfig.from_dict({"agent": {"name": "Bob", "color": "notacolor"}})
    assert config.agent is not None
    assert config.agent.color is None
    assert "notacolor" in caplog.text

    user_toml = tmp_path / "config.toml"
    user_toml.write_text(
        '[user]\nname = "Erik"\ncolor = "magenta"\n\n[prompt]\nabout_user = "hi"\n'
    )
    from gptme.config.user import load_user_config

    user_config = load_user_config(str(user_toml))
    # the [prompt] fallback rebuilds the identity; color must survive it
    assert user_config.user.color == "magenta"
    assert user_config.user.about == "hi"


def test_css_color_names_are_accepted():
    """CSS names Rich lacks ("pink") work when Textual is installed."""
    from gptme.constants import color_to_hex

    pytest.importorskip("textual")
    config = ProjectConfig.from_dict({"agent": {"name": "Bob", "color": "pink"}})
    assert config.agent is not None
    assert config.agent.color == "#ffc0cb"
    assert color_to_hex(config.agent.color) == "#ffc0cb"


def test_invalid_color_types_are_ignored(caplog):
    """Non-string or unparsable colors warn and are dropped, never crash."""
    caplog.set_level(logging.WARNING, logger="gptme.constants")
    config = ProjectConfig.from_dict({"agent": {"name": "Bob", "color": 123}})
    assert config.agent is not None
    assert config.agent.color is None
    assert "123" in caplog.text


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("#e5a50a", "#e5a50a"),
        ("rgb(192, 28, 40)", "#c01c28"),
        ("bright_magenta", "#ff00ff"),
        (None, None),
        (123, None),
        (True, None),
        ("", None),
        ("notacolor", None),
    ],
)
def test_color_to_hex(value, expected):
    from gptme.constants import color_to_hex

    assert color_to_hex(value) == expected


def test_invalid_agent_color_env_is_ignored(monkeypatch):
    from gptme import constants

    constants._env_agent_color.cache_clear()
    monkeypatch.setenv("GPTME_AGENT_COLOR", "notacolor")
    monkeypatch.setattr("gptme.config.get_config", lambda: _NoColorConfig())
    assert constants.configured_role_color("assistant") is None
    assert constants.role_color("assistant") == "green"
    monkeypatch.setenv("GPTME_AGENT_COLOR", "red")
    assert constants.configured_role_color("assistant") == "red"


class _NoColorConfig:
    class chat:
        agent_config = None


def test_tui_statusline_config(tmp_path, caplog):
    """[tui] statusline is a known section: parsed, and never stripped from the file."""
    from gptme.config.user import load_user_config

    caplog.set_level(logging.WARNING)
    path = tmp_path / "config.toml"
    path.write_text('[prompt]\nabout_user = "hi"\n\n[tui]\nstatusline = "echo hi"\n')
    assert load_user_config(str(path)).tui.statusline == "echo hi"
    assert "[tui]" in path.read_text()

    path.write_text('[prompt]\nabout_user = "hi"\n\n[tui]\nstatusline = 1\nfoo = 2\n')
    assert load_user_config(str(path)).tui.statusline is None
    assert "statusline" in caplog.text
    assert "foo" in caplog.text


@pytest.mark.parametrize("local", [False, True], ids=["main", "local"])
def test_provider_recovery_never_opens_config_for_writing(tmp_path, monkeypatch, local):
    """Startup and cosmetic cleanup cannot truncate a recovered secret config."""
    import builtins

    import gptme.config.user as user_mod

    main = tmp_path / "config.toml"
    main.write_text("", encoding="utf-8")
    config_file = tmp_path / "config.local.toml" if local else main
    corrupted = (
        b'stray_key = 1\nproviders = [name = "local"\n'
        b'base_url = "http://localhost/v1"\napi_key = "secret"\n]\n'
    )
    config_file.write_bytes(corrupted)
    monkeypatch.setattr(user_mod, "config_path", str(main))

    def read_only_open(path, mode="r", *args, **kwargs):
        assert not any(flag in mode for flag in "wax+"), "startup attempted a write"
        return builtins.open(path, mode, *args, **kwargs)

    monkeypatch.setattr(user_mod, "open", read_only_open, raising=False)
    cfg = user_mod.load_user_config(str(main))
    assert cfg.providers[0].api_key == "secret"
    assert config_file.read_bytes() == corrupted
    assert sorted(p.name for p in tmp_path.iterdir()) == (
        ["config.local.toml", "config.toml"] if local else ["config.toml"]
    )


def test_stale_provider_recovery_cannot_overwrite_newer_save(tmp_path):
    """A recovery based on an old read never publishes over a newer config."""
    import gptme.config.user as user_mod

    config_file = tmp_path / "config.toml"
    stale = 'providers = [name = "local"\nbase_url = "http://localhost/v1"\n]\n'
    newer = (
        b'[env]\nAPI_KEY = "new-secret"\n[[providers]]\n'
        b'name = "local"\nbase_url = "http://localhost/v2"\n'
    )
    config_file.write_bytes(newer)
    doc = user_mod._repair_providers_corruption(stale, str(config_file))
    assert doc is not None
    assert doc.unwrap()["providers"][0]["base_url"] == "http://localhost/v1"
    assert config_file.read_bytes() == newer


def test_user_config_path_honors_xdg_config_home(monkeypatch, tmp_path):
    """XDG_CONFIG_HOME selects the user config dir; unset falls back to ~/.config."""
    from gptme.config.user import _default_config_path

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    assert _default_config_path() == str(tmp_path / "gptme" / "config.toml")
    monkeypatch.delenv("XDG_CONFIG_HOME")
    assert _default_config_path() == os.path.expanduser("~/.config/gptme/config.toml")


@pytest.mark.parametrize("xdg", ["", "   ", "relative/cfg"])
def test_user_config_path_ignores_invalid_xdg_config_home(
    monkeypatch, tmp_path: Path, xdg: str
):
    """An empty, padded or relative XDG_CONFIG_HOME must not resolve under CWD.

    Using it as-is would read/write user prompt files and models config in the
    project directory. Invalid values fall back to ``~/.config`` like
    ``get_credentials_dir`` does.
    """
    from gptme.config.user import _default_config_path

    home = tmp_path / "home"
    home.mkdir()
    cwd = tmp_path / "project"
    cwd.mkdir()
    # Path.home() reads USERPROFILE on Windows, so patch it rather than HOME.
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setenv("XDG_CONFIG_HOME", xdg)
    monkeypatch.chdir(cwd)

    path = Path(_default_config_path())

    assert path.is_absolute(), f"config path is relative: {path!r}"
    assert path == home / ".config" / "gptme" / "config.toml"
    assert not list(cwd.rglob("config.toml"))


@pytest.mark.parametrize("xdg", ["", "~nosuchuser-gptme/cfg"])
def test_user_config_path_survives_unresolvable_home(
    monkeypatch, tmp_path: Path, xdg: str
):
    """No resolvable home must not crash: this path is computed at import."""
    import tempfile

    from gptme.config.user import _default_config_path

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    def no_home(cls):
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.setattr(Path, "home", classmethod(no_home))
    monkeypatch.setattr(Path, "expanduser", lambda self: no_home(Path))
    monkeypatch.setenv("XDG_CONFIG_HOME", xdg)
    # Match expanduser's real behavior when neither HOME nor pwd can resolve.
    monkeypatch.setattr(os.path, "expanduser", lambda path: path)

    path = Path(_default_config_path())
    assert path.is_absolute()
    assert path.parts[-2:] == ("gptme", "config.toml")
    assert path.parent.parent.is_dir()
    if os.name != "nt":
        assert path.parent.parent.stat().st_mode & 0o777 == 0o700
    assert path.parent.parent.parent == tmp_path.resolve()
    if hasattr(os, "getuid"):
        # Reused across starts rather than one new directory per process.
        # Without getuid (Windows) each start gets a fresh private directory.
        assert Path(_default_config_path()) == path
        assert len(list(tmp_path.iterdir())) == 1


@pytest.mark.skipif(os.name == "nt", reason="POSIX ownership and modes")
def test_no_home_config_dir_refuses_a_shared_or_linked_stable_path(
    monkeypatch, tmp_path: Path
):
    """A squatted, group/world-accessible or symlinked stable name is not used."""
    import tempfile

    from gptme.config.user import _private_temp_config_dir

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    stable = tmp_path / f"gptme-config-{os.getuid()}"

    stable.mkdir(mode=0o755)
    stable.chmod(0o755)
    fallback = _private_temp_config_dir()
    assert fallback != stable.resolve()
    assert fallback.stat().st_mode & 0o777 == 0o700

    stable.rmdir()
    target = tmp_path / "elsewhere"
    target.mkdir(mode=0o700)
    stable.symlink_to(target)
    assert _private_temp_config_dir() not in (stable, target.resolve())


@pytest.mark.parametrize("name", ["config.toml", "config.local.toml"])
def test_user_config_path_is_a_directory_gives_clean_error(tmp_path, name):
    """A directory where config.toml / config.local.toml should be is a user
    error: InvalidConfigError naming the file, not an IsADirectoryError traceback."""
    from gptme.config.user import InvalidConfigError, load_user_config

    main = tmp_path / "config.toml"
    if name == "config.toml":
        main.mkdir()
    else:
        main.write_text("[user]\nname = 'x'\n")
        (tmp_path / name).mkdir()
    with pytest.raises(InvalidConfigError, match=re.escape(str(tmp_path / name))):
        load_user_config(str(main))


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0,
    reason="needs a non-root POSIX user, for whom mode 000 blocks reading",
)
def test_unreadable_user_config_gives_clean_error(tmp_path):
    """A config this user cannot read (e.g. left root-owned by a sudo run) names
    the file instead of ending in a PermissionError traceback."""
    from gptme.config.user import InvalidConfigError, load_user_config

    main = tmp_path / "config.toml"
    main.write_text("[user]\nname = 'x'\n")
    main.chmod(0)
    try:
        with pytest.raises(InvalidConfigError, match=r"cannot read it"):
            load_user_config(str(main))
    finally:
        main.chmod(0o600)


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0,
    reason="needs a non-root POSIX user, for whom mode 000 blocks searching",
)
def test_unsearchable_config_dir_gives_clean_error(tmp_path):
    """A config directory this user cannot search (e.g. left root-owned by a sudo
    run) raises InvalidConfigError from the existence check, not a raw
    PermissionError traceback. Called directly: load_user_config reads the
    runtime layer first and already fails cleanly there, but the write paths
    (set_config_value) reach _load_config_doc without that layer."""
    from gptme.config.user import InvalidConfigError, _load_config_doc

    cfg_dir = tmp_path / "gptme"
    cfg_dir.mkdir()
    main = cfg_dir / "config.toml"
    main.write_text("[user]\nname = 'x'\n")
    cfg_dir.chmod(0)
    try:
        with pytest.raises(InvalidConfigError, match=r"cannot read it"):
            _load_config_doc(str(main))
    finally:
        cfg_dir.chmod(0o700)


def _project_base_with_mcp_and_hooks() -> ProjectConfig:
    return ProjectConfig.from_dict(
        {
            "mcp": {
                "enabled": True,
                "auto_start": True,
                "servers": [{"name": "a", "command": "x"}],
            },
            "hooks": {"scripts": [{"event": "session.start", "command": "echo hi"}]},
        }
    )


@pytest.mark.parametrize(
    "override",
    [
        {"mcp": {"enabled": None}},
        {"mcp": {"auto_start": None}},
        {"mcp": {"servers": None}},
        {"hooks": {"scripts": None}},
    ],
)
def test_project_null_mcp_and_hooks_values_are_omitted(override, caplog):
    """A null in a partial project config inherits from the base (#6825)."""
    base = _project_base_with_mcp_and_hooks()
    with caplog.at_level(logging.WARNING):
        merged = base.merge(ProjectConfig.from_dict(override))
    assert merged.mcp is not None
    assert merged.mcp.enabled is True
    assert merged.mcp.auto_start is True
    assert [s.name for s in merged.mcp.servers] == ["a"]
    assert [h.command for h in merged.hooks.scripts] == ["echo hi"]
    assert "must be true or false" not in caplog.text


def test_project_bare_hooks_table_still_clears_inherited_hooks():
    """A bare ``[hooks]`` header is an explicit empty table: it clears the base
    hooks, as before. Only a table emptied by a null scripts value is omitted."""
    base = _project_base_with_mcp_and_hooks()
    merged = base.merge(ProjectConfig.from_dict({"hooks": {}}))
    assert merged.hooks.scripts == []


def test_project_null_scripts_with_unknown_sibling_key_keeps_inherited_hooks():
    """A null ``scripts`` declares nothing even beside a typo'd sibling key; it
    must not clear the base hooks (review finding on #6827)."""
    base = _project_base_with_mcp_and_hooks()
    override = {"hooks": {"scripts": None, "script": [{"event": "x", "command": "y"}]}}
    merged = base.merge(ProjectConfig.from_dict(override))
    assert [h.command for h in merged.hooks.scripts] == ["echo hi"]


def test_project_from_dict_leaves_callers_nested_tables_untouched():
    """The nulls are dropped from a copy: a caller that kept a reference to the
    ``mcp``/``hooks`` tables it passed still sees what it wrote."""
    mcp = {"enabled": None, "servers": None}
    hooks = {"scripts": None}
    ProjectConfig.from_dict({"mcp": mcp, "hooks": hooks})
    assert mcp == {"enabled": None, "servers": None}
    assert hooks == {"scripts": None}


def test_malformed_mcp_flag_helper_still_disables_a_null_flag(tmp_path, caplog):
    """The shared helper also reads saved chat configs, where a null flag has
    always meant a warning and ``false``. Null-as-omitted is a project-config
    rule and lives in ``ProjectConfig.from_dict`` only."""
    from gptme.config.models import _disable_malformed_mcp_flags

    mcp = {"enabled": None, "auto_start": "yes"}
    with caplog.at_level(logging.WARNING):
        _disable_malformed_mcp_flags(mcp, tmp_path / "config.toml")
    assert mcp == {"enabled": False, "auto_start": False}
    assert "must be true or false" in caplog.text


def test_chat_config_default_implicit_watch_is_not_saved(tmp_path):
    """Releases without the key refuse the whole conversation config, so only
    write it when it says something (rolling back after an upgrade)."""
    from gptme.config import ChatConfig

    logdir = tmp_path / "conv"
    ChatConfig(_logdir=logdir).save()
    assert "implicit_watch" not in (logdir / "config.toml").read_text()

    ChatConfig(_logdir=logdir, implicit_watch=True).save()
    assert ChatConfig.from_logdir(logdir).implicit_watch is True


def test_run_kind_is_recorded_when_the_conversation_starts(
    tmp_path, monkeypatch, caplog
):
    from gptme.config import ChatConfig

    def saved(logdir):
        return ChatConfig.from_logdir(logdir).run_kind

    monkeypatch.setenv("GPTME_RUN_KIND", "eval")
    ChatConfig(_logdir=tmp_path / "eval").save()
    assert saved(tmp_path / "eval") == "eval"

    # A later run in the same conversation doesn't change what it was started for.
    monkeypatch.setenv("GPTME_RUN_KIND", "test")
    ChatConfig.load_or_create(tmp_path / "eval").save()
    assert saved(tmp_path / "eval") == "eval"

    # Nothing is claimed for a run whose starter said nothing, now or later.
    monkeypatch.delenv("GPTME_RUN_KIND")
    ChatConfig(_logdir=tmp_path / "plain").save()
    assert "run_kind" not in (tmp_path / "plain" / "config.toml").read_text()
    monkeypatch.setenv("GPTME_RUN_KIND", "test")
    ChatConfig.load_or_create(tmp_path / "plain").save()
    assert saved(tmp_path / "plain") is None

    # An older conversation without a config wasn't started by whoever opens it.
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "conversation.jsonl").touch()
    ChatConfig.load_or_create(tmp_path / "old").save()
    assert saved(tmp_path / "old") is None

    monkeypatch.setenv("GPTME_RUN_KIND", "nope")
    ChatConfig(_logdir=tmp_path / "typo").save()
    assert saved(tmp_path / "typo") is None
    assert "GPTME_RUN_KIND='nope'" in caplog.text


def test_unknown_saved_run_kind_leaves_the_conversation_usable(tmp_path):
    """For example one that a newer gptme added."""
    from gptme.config import ChatConfig

    path = tmp_path / "config.toml"
    path.write_text('[chat]\nmodel = "a/b"\nrun_kind = "demo"\n')
    config = ChatConfig.from_logdir(tmp_path)
    assert (config.run_kind, config.model) == (None, "a/b")
    config.save()
    assert 'run_kind = "demo"' in path.read_text()


@pytest.mark.parametrize("extra", ['type = "stdio"', "args = 1"])
@pytest.mark.parametrize("layer", ["user", "project"])
def test_rejected_mcp_override_still_disables_the_server(
    tmp_path: Path, layer: str, extra: str
) -> None:
    """A key gptme rejects must not undo ``enabled = false`` beside it."""
    stem = "config" if layer == "user" else "gptme"
    main = tmp_path / f"{stem}.toml"
    main.write_text(
        '[mcp]\nenabled = true\n\n[[mcp.servers]]\nname = "a"\ncommand = "true"\n'
    )
    main.with_name(f"{stem}.local.toml").write_text(
        f'[[mcp.servers]]\nname = "a"\nenabled = false\n{extra}\n'
    )

    config: UserConfig | ProjectConfig | None
    if layer == "user":
        config = load_user_config(str(main))
    else:
        config = get_project_config(tmp_path, quiet=True)

    assert config is not None and config.mcp is not None
    (server,) = config.mcp.servers
    assert server.enabled is False
    assert server.args == []


def test_config_writes_follow_env_changed_after_import(tmp_path: Path):
    """An in-process env override must not write to the real user's config.

    ``config_path`` is computed at import, so ``CliRunner(env=...)`` around a
    command that saves an API key used to replace the key in the real config.
    Runs in a fresh process because the test fixtures replace ``config_path``.
    """
    import subprocess
    import sys
    import textwrap

    real = tmp_path / "real"
    scratch = tmp_path / "scratch"
    (real / "gptme").mkdir(parents=True)
    saved = real / "gptme" / "config.local.toml"
    saved.write_text('[env]\nOPENROUTER_API_KEY = "real-key"\n')
    main = real / "gptme" / "config.toml"
    main.write_text('[env]\nKEEP = "yes"\n')

    script = textwrap.dedent(
        """
        import sys
        from unittest.mock import patch

        from click.testing import CliRunner

        from gptme.cli.auth import main
        from gptme.config import set_config_value
        from gptme.config.user import add_mcp_server, get_user_config_paths

        with patch(
            "gptme.llm.llm_openrouter_subscription.oauth_get_api_key",
            return_value="scratch-key",
        ):
            result = CliRunner().invoke(
                main,
                ["openrouter", "--no-browser"],
                env={"XDG_CONFIG_HOME": sys.argv[1]},
            )
        assert result.exit_code == 0, result.output

        import os

        original = os.environ["XDG_CONFIG_HOME"]
        os.environ["XDG_CONFIG_HOME"] = sys.argv[1]
        set_config_value("env.SCRATCH", "1")
        add_mcp_server({"name": "scratch", "command": "true"}, enable=False)
        os.environ["XDG_CONFIG_HOME"] = original
        # Back to the import-time environment: the real config again.
        assert str(get_user_config_paths()[0]).startswith(original)
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(scratch)],
        env={**os.environ, "XDG_CONFIG_HOME": str(real)},
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr

    assert saved.read_text() == '[env]\nOPENROUTER_API_KEY = "real-key"\n'
    assert main.read_text() == '[env]\nKEEP = "yes"\n'
    assert "scratch-key" in (scratch / "gptme" / "config.local.toml").read_text()
    written = (scratch / "gptme" / "config.toml").read_text()
    assert "SCRATCH" in written
    assert 'name = "scratch"' in written


def test_moved_config_path_without_home_is_stable(monkeypatch, tmp_path: Path):
    """Without a home, every lookup must name the same temporary directory."""
    import tempfile

    from gptme.config import user as user_mod

    monkeypatch.setattr(user_mod, "config_path", user_mod._imported_config_path)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.delattr(os, "getuid", raising=False)

    def no_home(cls):
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.setattr(Path, "home", classmethod(no_home))
    monkeypatch.setenv("XDG_CONFIG_HOME", "relative/moved-without-home")

    first = user_mod.get_user_config_paths()
    assert first[0].is_relative_to(tmp_path.resolve())
    assert user_mod.get_user_config_paths() == first


@pytest.mark.parametrize("write", ["set_config_value", "save_provider_config"])
def test_config_write_reads_the_file_it_writes(monkeypatch, tmp_path: Path, write: str):
    """A path change halfway through a save must not mix two configs."""
    from gptme.config import user as user_mod
    from gptme.config.models import ProviderConfig

    first, second = tmp_path / "first.toml", tmp_path / "second.toml"
    first.write_text('[env]\nWHO = "first"\n')
    second.write_text('[env]\nWHO = "second"\n')
    paths = iter([str(first)])
    monkeypatch.setattr(
        user_mod, "_current_config_path", lambda: next(paths, str(second))
    )

    if write == "set_config_value":
        user_mod.set_config_value("env.NEW", "1", reload=False)
    else:
        provider = ProviderConfig(name="p", base_url="http://localhost/v1")
        user_mod.save_provider_config(provider, reload=False)

    assert 'WHO = "first"' in first.read_text()
    assert second.read_text() == '[env]\nWHO = "second"\n'
