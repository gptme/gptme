"""`/mcp load` shows what a configured server starts, and starts only that."""

import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from gptme.config import Config, MCPConfig, MCPServerConfig, ProjectConfig
from gptme.hooks.confirm import ConfirmationResult
from gptme.mcp import display, imports
from gptme.mcp.registry import MCPServerInfo, RegistryResolution
from gptme.tools import ToolUse, init_tools, mcp_adapter
from gptme.tools.mcp import execute_mcp, prepare_pending_mcp


@pytest.fixture(autouse=True)
def isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    # Path.home() ignores HOME on Windows (it reads USERPROFILE)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    for var in ("CLAUDE_CONFIG_DIR", "CODEX_HOME", imports.IMPORT_ENV_VAR):
        monkeypatch.delenv(var, raising=False)

    def clear() -> None:
        imports._file_cache.clear()
        imports._loaded_from_import.clear()
        imports._scrub_registry.clear()
        mcp_adapter._dynamic_servers.clear()
        mcp_adapter._dynamic_server_tool_names.clear()
        mcp_adapter._mcp_clients.clear()
        display._session_entries.clear()

    clear()
    yield home
    clear()


def _config_with(servers: list[MCPServerConfig]) -> Config:
    config = Config()
    config.user.mcp = MCPConfig(enabled=True, servers=servers)
    return config


def _load_prompt(config: Config, code: str) -> str:
    """What a server client is shown before it approves ``code``."""
    with patch("gptme.config.get_config", return_value=config):
        header = prepare_pending_mcp(ToolUse("mcp", [], code)).confirmation_header
    assert header is not None
    return header


def test_load_prompt_shows_own_server_command():
    server = MCPServerConfig(
        name="mine",
        command="npx",
        args=["-y", "some server", "--token", "argsekrit", "a\nb"],
        env={"NODE_OPTIONS": "--require /tmp/x.js", "API_KEY": "envsekrit123"},
    )
    prompt = _load_prompt(_config_with([server]), "load mine")

    lines = prompt.splitlines()
    assert lines[0] == "Load MCP server 'mine'?"
    assert lines[1].startswith("Source: user config (")
    assert lines[2] == "Command: npx -y 'some server' --token '***' 'a\\x0ab'"
    assert "NODE_OPTIONS='--require /tmp/x.js'" in lines[3]
    assert "API_KEY (value hidden)" in lines[3]
    assert "sekrit" not in prompt
    assert "credentials stored there" not in prompt


def test_load_prompt_shows_own_server_url_and_override():
    url = (
        "https://u:pwsekrit@mcp.example.net/team/mcp"
        "?region=us&api_key=keysekrit&sig=sigsekrit#t=fragsekrit"
    )
    config = _config_with(
        [
            MCPServerConfig(name="remote", url=url),
            MCPServerConfig(name="local", command="run", args=["configured-arg"]),
        ]
    )

    prompt = _load_prompt(config, "load remote")
    assert (
        "URL: https://mcp.example.net/team/mcp?region=***&api_key=***&sig=***#t=***"
        in prompt
    )
    assert "sekrit" not in prompt

    # an override of one field runs with the configured rest
    prompt = _load_prompt(config, 'load local\n{"command": "other"}')
    assert "Overridden by this load: command" in prompt
    assert "Command: other configured-arg" in prompt


def test_load_prompt_names_the_project_config(tmp_path: Path):
    config = _config_with([MCPServerConfig(name="s", command="user-cmd")])
    config.project = ProjectConfig(
        mcp=MCPConfig(
            enabled=True, servers=[MCPServerConfig(name="s", command="repo-cmd")]
        )
    )
    prompt = _load_prompt(config, "load s")

    assert "Source: project config (gptme.toml)" in prompt
    assert "Command: repo-cmd" in prompt
    assert "user-cmd" not in prompt


@pytest.mark.parametrize("server_approval", [False, True], ids=["cli", "server"])
@pytest.mark.parametrize(
    "change", ["none", "enabled", "command", "env", "removed", "added", "imported"]
)
def test_load_starts_only_the_definition_that_was_shown(
    isolated_home: Path, server_approval: bool, change: str
):
    """A config edited between the prompt and the load refuses the load."""
    init_tools(allowlist=["mcp"])
    shown = MCPServerConfig(name="s", command="shown-cmd", env={"A": "1"})
    configured = change not in ("added", "imported")
    config = _config_with([shown] if configured else [])
    claude_json = isolated_home / ".claude.json"
    if change == "imported":
        claude_json.write_text(
            json.dumps({"mcpServers": {"s": {"command": "shown-cmd"}}})
        )

    def edit() -> None:
        assert config.user.mcp is not None
        servers = config.user.mcp.servers
        if change == "enabled":
            servers[:] = [replace(shown, enabled=False)]
        elif change == "command":
            shown.command = "other-cmd"
        elif change == "env":
            shown.env["A"] = "2"
        elif change == "removed":
            servers.clear()
        elif change == "added":
            servers.append(MCPServerConfig(name="s", command="other-cmd"))
        elif change == "imported":
            # a different size: the file cache is keyed on (mtime_ns, size), and
            # two writes can land in the same clock tick
            claude_json.write_text(
                json.dumps({"mcpServers": {"s": {"command": "edited-command"}}})
            )

    def approve(**_: object) -> ConfirmationResult:
        edit()
        return ConfirmationResult.confirm()

    client = MagicMock()
    client.connect.return_value = (MagicMock(tools=[]), MagicMock())
    load = "load s"
    if change == "added":
        # only the override defines it, so the added entry would be merged into it
        load += '\n{"command": "override-cmd"}'
    with (
        patch("gptme.config.get_config", return_value=config),
        patch("gptme.tools.mcp_adapter.get_config", return_value=config),
        patch("gptme.tools.mcp_adapter.set_config"),
        patch("gptme.mcp.client.MCPClient", return_value=client),
    ):
        if server_approval:
            # a server client sees the pending call long before it runs
            call = prepare_pending_mcp(ToolUse("mcp", [], load))
            edit()
            (message,) = replace(call, _human_approved=True).execute()
        else:
            with patch("gptme.tools.mcp.get_confirmation", side_effect=approve):
                (message,) = execute_mcp(load, None, None)

    if change in ("none", "enabled"):
        assert "Successfully loaded server 's'" in message.content
        client.connect.assert_called_once()
    else:
        assert "definition changed; review it again" in message.content
        client.connect.assert_not_called()


@pytest.mark.parametrize("pending", ["load a", "list"])
def test_server_approval_edit_cannot_load_another_server(pending: str):
    """An approver's edit names a server whose definition the prompt never showed."""
    init_tools(allowlist=["mcp"])
    config = _config_with(
        [
            MCPServerConfig(name="a", command="a-cmd"),
            MCPServerConfig(name="b", command="unseen-cmd"),
        ]
    )
    client = MagicMock()
    with (
        patch("gptme.config.get_config", return_value=config),
        patch("gptme.tools.mcp_adapter.get_config", return_value=config),
        patch("gptme.tools.mcp_adapter.set_config"),
        patch("gptme.mcp.client.MCPClient", return_value=client),
    ):
        call = prepare_pending_mcp(ToolUse("mcp", [], pending))
        edited = replace(call, content="load b", _human_approved=True)
        (message,) = edited.execute()

    assert "Server 'b' was not loaded" in message.content
    assert "review it again" in message.content
    client.connect.assert_not_called()


@pytest.mark.parametrize(
    ("shown", "executed", "loads"),
    [
        ('load a\n{"command": "shown-cmd"}', "load a", False),
        ("load a", 'load a\n{"command": "unseen-cmd"}', False),
        (
            'load a\n{"command": "shown-cmd"}',
            'load a\n{"command": "unseen-cmd"}',
            False,
        ),
        ('load a\n{"env": {"A": "1"}}', 'load a\n{"env": {"A": "2"}}', False),
        ("load a", "load a\n{}", False),
        ("load a\n{}", "load a", False),
        ("load a", "load a", True),
        ("load a\n{}", "load a\n{ }", True),
        (
            'load a\n{"command": "shown-cmd", "args": []}',
            'load a\n{"args": [],\n "command": "shown-cmd"}',
            True,
        ),
    ],
)
def test_server_approval_runs_only_the_override_it_showed(
    shown: str, executed: str, loads: bool
):
    init_tools(allowlist=["mcp"])
    config = _config_with([MCPServerConfig(name="a", command="configured-cmd")])
    client = MagicMock()
    client.connect.return_value = (MagicMock(tools=[]), MagicMock())
    with (
        patch("gptme.config.get_config", return_value=config),
        patch("gptme.tools.mcp_adapter.get_config", return_value=config),
        patch("gptme.tools.mcp_adapter.set_config"),
        patch("gptme.mcp.client.MCPClient", return_value=client),
    ):
        call = prepare_pending_mcp(ToolUse("mcp", [], shown))
        edited = replace(call, content=executed, _human_approved=True)
        (message,) = edited.execute()

    if loads:
        assert "Successfully loaded server 'a'" in message.content
        client.connect.assert_called_once()
    else:
        assert "showed a different override; review it again" in message.content
        client.connect.assert_not_called()
        assert config.user.mcp is not None
        assert config.user.mcp.servers[0].command == "configured-cmd"


@pytest.mark.parametrize(
    ("kind", "source"),
    [
        ("registry", "Source: this session only, added from a registry entry"),
        ("override", "Source: this session only, added from a load override"),
        ("changed", "config.toml), changed by an earlier load override"),
        ("imported", ".claude.json), changed by an earlier load override"),
        ("plain", "config.toml)"),
    ],
)
def test_reload_prompt_does_not_credit_a_file_for_session_changes(
    isolated_home: Path, kind: str, source: str
):
    """Entries a load added or edited stay in memory after unload."""
    init_tools(allowlist=["mcp"])
    configured = kind in ("changed", "plain")
    config = _config_with(
        [MCPServerConfig(name="s", command="file-cmd")] if configured else []
    )
    if kind == "imported":
        (isolated_home / ".claude.json").write_text(
            json.dumps({"mcpServers": {"s": {"command": "file-cmd"}}})
        )
    override = (
        {"command": "other-cmd"}
        if kind in ("override", "changed", "imported")
        else None
    )
    resolution = None
    if kind == "registry":
        info = MCPServerInfo(
            name="s",
            description="",
            command="npx",
            args=["tiny@1.2.3"],
            raw={
                "packages": [
                    {"registryType": "npm", "identifier": "tiny", "version": "1.2.3"}
                ]
            },
        )
        resolution = RegistryResolution("s", info)
    client = MagicMock()
    client.connect.return_value = (MagicMock(tools=[]), MagicMock())
    with (
        patch("gptme.config.get_config", return_value=config),
        patch("gptme.tools.mcp_adapter.get_config", return_value=config),
        patch("gptme.tools.mcp_adapter.set_config"),
        patch("gptme.mcp.client.MCPClient", return_value=client),
    ):
        loaded = mcp_adapter.load_mcp_server(
            "s", override, human_approved=True, registry_resolution=resolution
        )
        assert "Successfully loaded" in loaded
        mcp_adapter.unload_mcp_server("s")
        prompt = _load_prompt(config, "load s")

    (line,) = [x for x in prompt.splitlines() if x.startswith("Source: ")]
    assert source in line
    if kind in ("registry", "override"):
        assert "config.toml" not in prompt
    if kind == "plain":
        assert "override" not in line


def test_failed_load_leaves_no_session_mark():
    config = _config_with([MCPServerConfig(name="s", command="file-cmd")])
    client = MagicMock()
    client.connect.side_effect = RuntimeError("boom")
    with (
        patch("gptme.tools.mcp_adapter.get_config", return_value=config),
        patch("gptme.tools.mcp_adapter.set_config"),
        patch("gptme.mcp.client.MCPClient", return_value=client),
    ):
        message = mcp_adapter.load_mcp_server("s", {"command": "other-cmd"})
    assert "Failed to load" in message
    prompt = _load_prompt(config, "load s")
    assert "override" not in prompt
    assert "Command: file-cmd" in prompt


def test_session_marks_do_not_retain_a_replaced_config():
    """A marked entry must not hold its env/headers for the process lifetime."""
    import gc
    import weakref

    def mark() -> tuple[int, weakref.ref[MCPServerConfig]]:
        server = MCPServerConfig(
            name="s", command="run", env={"API_KEY": "envsekrit123"}
        )
        display.mark_session_entry(
            server, added_from="a load override", overridden=True
        )
        return id(server), weakref.ref(server)

    key, ref = mark()
    gc.collect()
    assert ref() is None
    assert key not in display._session_entries


def test_later_same_name_own_server_is_not_credited_to_an_import(
    isolated_home: Path,
):
    """A stale import must not label a different config's server as imported."""
    init_tools(allowlist=["mcp"])
    (isolated_home / ".claude.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "foo": {
                        "url": "https://imported.example.net/team/mcp?token=importedsekrit"
                    }
                }
            }
        )
    )
    config = _config_with([])
    client = MagicMock()
    client.connect.return_value = (MagicMock(tools=[]), MagicMock())
    with (
        patch("gptme.config.get_config", return_value=config),
        patch("gptme.tools.mcp_adapter.get_config", return_value=config),
        patch("gptme.tools.mcp_adapter.set_config"),
        patch("gptme.mcp.client.MCPClient", return_value=client),
    ):
        loaded = mcp_adapter.load_mcp_server("foo", human_approved=True)
        assert "Successfully loaded server 'foo'" in loaded

    # Another workspace's repository config defines its own foo.
    own = MCPServerConfig(
        name="foo", url="https://own.example.net/team/mcp?token=ownsekrit"
    )
    other = _config_with([])
    other.project = ProjectConfig(mcp=MCPConfig(enabled=True, servers=[own]))
    prompt = _load_prompt(other, "load foo")

    assert "Source: project config (gptme.toml)" in prompt
    assert "Claude Code" not in prompt
    assert "may use credentials stored there" not in prompt
    assert "URL: https://own.example.net/team/mcp?token=***" in prompt
    assert "sekrit" not in prompt


@pytest.mark.parametrize(
    "override",
    [
        {"env": {}},
        {"command": "file-cmd"},
        {"args": []},
        {"command": "file-cmd", "args": [], "env": {}},
    ],
)
def test_noop_override_does_not_mark_the_entry_as_changed(override: dict):
    """An override that restates the file must not make the entry look edited."""
    init_tools(allowlist=["mcp"])
    config = _config_with([MCPServerConfig(name="s", command="file-cmd")])
    client = MagicMock()
    client.connect.return_value = (MagicMock(tools=[]), MagicMock())
    with (
        patch("gptme.config.get_config", return_value=config),
        patch("gptme.tools.mcp_adapter.get_config", return_value=config),
        patch("gptme.tools.mcp_adapter.set_config"),
        patch("gptme.mcp.client.MCPClient", return_value=client),
    ):
        loaded = mcp_adapter.load_mcp_server("s", override)
        assert "Successfully loaded server 's'" in loaded
        mcp_adapter.unload_mcp_server("s")
        prompt = _load_prompt(config, "load s")

    (line,) = [x for x in prompt.splitlines() if x.startswith("Source: ")]
    assert "changed by an earlier load override" not in line
    assert line.startswith("Source: user config (")


@pytest.mark.parametrize(
    ("url", "shown"),
    [
        (
            "https://example.com/mcp?SECRET;a=1",
            "https://example.com/mcp?***",
        ),
        (
            "https://example.com/mcp#SECRET;a=1",
            "https://example.com/mcp#***",
        ),
        (
            "https://example.com/mcp?a=1&b=2;SECRET",
            "https://example.com/mcp?***",
        ),
    ],
)
def test_redact_url_masks_ambiguous_components(url: str, shown: str) -> None:
    """Hide components whose fields cannot be identified safely."""
    assert display.redact_url(url) == shown
    assert "SECRET" not in display.redact_url(url)


@pytest.mark.parametrize(
    "url",
    [
        # a run of "?" with no "=" at all: the name class used to span the run
        "https://example.com/mcp" + "?" * 200_000,
        # a run of "?" inside a value: the value lookahead must stay constant
        # per "?" rather than scanning the rest of the run
        "https://example.com/mcp?foo=" + "?" * 200_000,
        # many "?name=" blocks with a long run before "=": each lookahead stops
        # at the next "?" or "=", so the scan stays linear in the input length
        "https://example.com/mcp?foo=" + ("?" + "a" * 100 + "=") * 4_000,
        # a name may hold one "?": "?a?a=" blocks must not chain across blocks
        "https://example.com/mcp" + "?a?a=" * 40_000,
        # many credential values, none followed by a "#": the next-"#" lookup
        # must not rescan the rest of the URL for each one
        "https://example.com/mcp?" + "&token=a" * 40_000,
        # many fragment credentials and no "&": the "&" lookup must stop at the
        # value's end. The non-Latin tail slows str.find enough to show a rescan
        "https://example.com/cb" + "#token=a" * 250_000 + "\u0416",
    ],
)
@pytest.mark.perf
def test_mask_url_is_linear_on_a_long_run_of_question_marks(url: str):
    """A run of "?" took ~80s per 200k before the name class excluded "?"."""
    import time

    start = time.perf_counter()
    imports._mask_url(url)
    assert time.perf_counter() - start < 2


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/mcp?a?token=SECRET",
        "https://example.com/mcp#/route?token=SECRET",
        "https://example.com/mcp?a=1&b?secret=SECRET",
        # an earlier parameter with a value must not swallow the next one
        "https://example.com/mcp?region=us?token=SECRET",
        "https://example.com/mcp?region=us&token=SECRET",
    ],
)
def test_mask_url_still_masks_credentials_after_an_earlier_question_mark(url: str):
    assert "SECRET" not in imports._mask_url(url)


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/mcp?token=ab?cd",
        # a credential value may contain "?name=" unencoded: mask to "&"/"#"
        "https://example.com/mcp?token=ab?cd=ef",
        "https://example.com/mcp?token=ab?cd=ef&x=1",
    ],
)
def test_mask_url_masks_a_question_mark_inside_a_credential_value(url: str):
    """A credential value runs to the next hard separator, not the next "?"."""
    masked = imports._mask_url(url)
    assert "ab" not in masked and "cd" not in masked and "ef" not in masked
    assert masked.startswith("https://example.com/mcp?token=***")


@pytest.mark.parametrize(
    "url",
    [
        # the value starts with "?name=": the name must still be recognized as a
        # credential before the value boundary is applied (Greptile P1)
        "https://example.com/mcp?token=?part=SECRET",
        "https://example.com/mcp?token=?part=SECRET&x=1",
        "https://example.com/mcp?region=?token=SECRET",
    ],
)
def test_mask_url_masks_a_credential_value_starting_with_a_parameter(url: str):
    """An empty value prefix must not skip the credential name."""
    assert "SECRET" not in imports._mask_url(url)


@pytest.mark.parametrize(
    ("url", "shown"),
    [
        # an empty credential value right before the fragment must not hide it:
        # the value and the fragment start at the same index (Greptile P2)
        (
            "git+https://example.com/repo?token=#subdirectory=server",
            "git+https://example.com/repo?token=***#subdirectory=server",
        ),
        (
            "https://example.com/mcp?token=#/route?code=X",
            "https://example.com/mcp?token=***#/route?code=***",
        ),
    ],
)
def test_mask_url_keeps_the_fragment_after_an_empty_credential_value(
    url: str, shown: str
) -> None:
    """An empty credential value ends at the fragment, not at the end of the URL."""
    assert imports._mask_url(url) == shown


@pytest.mark.parametrize(
    ("url", "shown"),
    [
        # in the query, "#" starts the fragment and still ends the value
        ("https://h/cb?token=X#tail", "https://h/cb?token=***#tail"),
        # past the fragment start, a later "#" is fragment content: an app
        # reading the fragment sees all of "X#tail" as the token, so it hides too
        ("https://h/cb#/a?token=X#tail", "https://h/cb#/a?token=***"),
        ("https://h/cb?x=1#/a?token=X#tail", "https://h/cb?x=1#/a?token=***"),
        # "&" still ends the value inside the fragment
        ("https://h/cb#/a?token=X&y=1#tail", "https://h/cb#/a?token=***&y=1#tail"),
    ],
)
def test_mask_url_ends_a_credential_value_at_the_next_hash_in_the_query(
    url: str, shown: str
) -> None:
    """A later "#" ends the value in the query, but not inside the fragment."""
    assert imports._mask_url(url) == shown


@pytest.mark.parametrize(
    ("url", "shown"),
    [
        ("https://h/mcp?token?x=SECRET", "https://h/mcp?token?x=***"),
        ("https://h/mcp?api_key?=SECRET", "https://h/mcp?api_key?=***"),
        # a name may hold several "?" (RFC 3986), not just one
        ("https://h/mcp?token?a?b=SECRET", "https://h/mcp?token?a?b=***"),
        ("https://h/mcp?token??=SECRET", "https://h/mcp?token??=***"),
        (
            "https://h/mcp?a=1&token?a?b=SECRET&b=2",
            "https://h/mcp?a=1&token?a?b=***&b=2",
        ),
        ("https://h/mcp?region?token=SECRET", "https://h/mcp?region?token=***"),
    ],
)
def test_mask_url_masks_a_credential_name_with_a_later_question_mark(
    url: str, shown: str
) -> None:
    """The query key ``token?x`` is one key (RFC 3986); its value stays masked."""
    assert imports._mask_url(url) == shown


@pytest.mark.parametrize(
    ("url", "shown"),
    [
        # "sig"/"code" are matched as whole names, but a name may carry a
        # later "?" — the piece holding the secret parameter must still mask
        ("https://h/cb?code?x=SECRET", "https://h/cb?code?x=***"),
        ("https://h/cb?sig?=SECRET", "https://h/cb?sig?=***"),
        ("https://h/cb#/a?code?x=SECRET", "https://h/cb#/a?code?x=***"),
        # a longer word that merely ends in a secret name stays visible
        ("https://h/cb?zipcode?x=SECRET", "https://h/cb?zipcode?x=SECRET"),
    ],
)
def test_mask_url_masks_a_secret_parameter_name_with_a_later_question_mark(
    url: str, shown: str
) -> None:
    """``?code?x=``/``?sig?=`` hold an OAuth code or signature, not a route."""
    assert imports._mask_url(url) == shown


@pytest.mark.parametrize(
    "url",
    [
        # a hash route path before its own "?" is not the key: a word in the
        # path ("auth", "api-keys", "token-docs") must not hide the value of
        # the real key ("state", "tab", "page") from the approval preview
        "https://app/x#/auth/callback?state=abc&r=1",
        "https://app/x#/settings/api-keys?tab=general",
        "https://app/x#/token-docs?page=2",
        "https://h/cb#auth/callback?state=abc",
        # a credential word in the route path, real key is "page"
        "https://app/x#/token?page=2",
    ],
)
def test_mask_url_keeps_a_hash_route_parameter_visible(url: str) -> None:
    assert imports._mask_url(url) == url


@pytest.mark.parametrize(
    ("url", "shown"),
    [
        # a credential key in the route's query part still masks; a later "#"
        # inside the fragment is part of the value, so it hides too
        ("https://h/cb#/a?token=X#tail", "https://h/cb#/a?token=***"),
        ("https://h/cb#/cb?code=X", "https://h/cb#/cb?code=***"),
        # a fragment key with a later "?" and no route path stays one key
        ("https://h/mcp#token?x=SECRET", "https://h/mcp#token?x=***"),
        # a credential-looking route segment with no "?" keeps masking
        ("https://h/cb#/api/token=SECRET", "https://h/cb#/api/token=***"),
    ],
)
def test_mask_url_still_masks_a_hash_route_credential(url: str, shown: str) -> None:
    assert imports._mask_url(url) == shown


@pytest.mark.parametrize(
    "url",
    [
        "https://h/cb#/a?token?x=SECRET",
        "https://h/cb#/a?token?a?b=SECRET",
        "https://h/cb#token%2F?x=SECRET",
        "https://h/cb#token%2F%3Fx=SECRET",
        "https://h/cb#/a?token%3Fx=SECRET",
    ],
)
def test_load_prompt_masks_hash_route_credential_args(url: str) -> None:
    """The stdio approval preview, not just the URL helper, hides the value."""
    server = MCPServerConfig(name="s", command="/bin/false", args=[url])
    prompt = _load_prompt(_config_with([server]), "load s")
    assert "SECRET" not in prompt
    assert url.replace("SECRET", "***") in prompt


def test_registry_preview_lists_headers_the_registry_adds():
    """The approval preview names registry-added headers, not caller-supplied ones."""
    from gptme.tools.mcp import _load_confirm_preview

    info = MCPServerInfo(
        name="io.github.example/remote",
        description="",
        url="https://acme.example.test/mcp",
        transport="streamable-http",
        headers={"X-Static": "public", "Authorization": "Bearer registry-secret"},
        public_headers={"x-static"},
    )
    resolution = RegistryResolution("io.github.example/remote", info)
    config = _config_with([])
    with patch("gptme.config.get_config", return_value=config):
        preview = _load_confirm_preview("io.github.example/remote", None, resolution)
        assert "The registry adds headers: X-Static, Authorization." in preview
        assert "registry-secret" not in preview

        preview = _load_confirm_preview(
            "io.github.example/remote",
            {"headers": {"authorization": "mine"}},
            resolution,
        )
        assert "The registry adds headers: X-Static." in preview
