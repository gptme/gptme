"""Tests for registering gptme's MCP server in other MCP clients."""

import json
import os
import stat
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
import tomllib
from click.testing import CliRunner, Result

from gptme.cli.cmd_mcp import mcp
from gptme.mcp import imports, install
from gptme.mcp.imports import discover_servers

SERVER = "/opt/gptme/bin/gptme-mcp-server"
AGENT_ENTRY = {"command": SERVER, "args": ["--profile", "agent"]}

# Behaves like `claude mcp add-json` / `remove` for user and local scope.
FAKE_CLAUDE = """\
import json, os, sys
from pathlib import Path

home = Path(os.environ["HOME"])
with (home / "claude-calls").open("a") as f:
    f.write(json.dumps(sys.argv[1:]) + "\\n")
verb, flag, scope, name = sys.argv[2:6]
assert sys.argv[1] == "mcp" and flag == "-s"
path = home / ".claude.json"
data = json.loads(path.read_text()) if path.exists() else {}
owner = data
if scope == "local":
    owner = data.setdefault("projects", {}).setdefault(os.getcwd(), {})
servers = owner.setdefault("mcpServers", {})
if verb == "add-json":
    if name in servers:
        sys.exit(f"MCP server {name} already exists in {scope} config")
    if os.environ.get("FAKE_CLAUDE_REJECT", "\\0") in sys.argv[6]:
        sys.exit("rejected")
    servers[name] = json.loads(sys.argv[6])
else:
    if name not in servers:
        sys.exit("No MCP server named that")
    del servers[name]
path.write_text(json.dumps(data))
"""


@pytest.fixture(autouse=True)
def isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setenv("APPDATA", str(home / "AppData"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    for var in ("CLAUDE_CONFIG_DIR", "CODEX_HOME"):
        monkeypatch.delenv(var, raising=False)
    # never the real claude; tests that need one use fake_claude
    monkeypatch.setenv("PATH", str(home / "bin"))
    monkeypatch.setattr(install, "server_command", lambda: [SERVER])
    imports._file_cache.clear()
    yield home
    imports._file_cache.clear()


def _executable(path: Path, text: str = "#!/bin/sh\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)
    return path


@pytest.fixture
def fake_claude(isolated_home: Path) -> Callable[[], list[list[str]]]:
    if os.name == "nt":
        pytest.skip("uses a shebang script")
    _executable(isolated_home / "bin" / "claude", f"#!{sys.executable}\n{FAKE_CLAUDE}")

    def calls() -> list[list[str]]:
        log = isolated_home / "claude-calls"
        if not log.exists():
            return []
        return [json.loads(line) for line in log.read_text().splitlines()]

    return calls


def _run(*args: str) -> Result:
    return CliRunner().invoke(mcp, list(args))


def _install(client: str, *args: str) -> Result:
    result = _run("install", "--client", client, *args)
    assert result.exit_code == 0, result.output
    return result


def _path(home: Path, client: str) -> Path:
    if client == "cursor":
        return home / ".cursor" / "mcp.json"
    if client == "claude-desktop":
        return imports._claude_desktop_config_path()
    assert client == "codex"
    return home / ".codex" / "config.toml"


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize("client", list(install.CLIENT_PROFILES))
@pytest.mark.parametrize("wrapper", [False, True])
@pytest.mark.parametrize("tools", [[], ["--tools", "read"]])
def test_install_refuses_to_drop_custom_arguments(
    isolated_home: Path,
    fake_claude: Callable[[], list[list[str]]],
    client: str,
    wrapper: bool,
    tools: list[str],
) -> None:
    entry = {
        "command": "uvx" if wrapper else SERVER,
        "args": [
            *(["--from", "gptme", "gptme-mcp-server"] if wrapper else []),
            "--profile",
            "agent",
            "--workspace",
            "/my/project",
        ],
    }
    if client == "claude-code":
        path = _write(
            isolated_home / ".claude.json", json.dumps({"mcpServers": {"gptme": entry}})
        )
    elif client == "codex":
        path = _write(
            _path(isolated_home, client),
            install.tomlkit.dumps({"mcp_servers": {"gptme": entry}}),
        )
    else:
        path = _write(
            _path(isolated_home, client), json.dumps({"mcpServers": {"gptme": entry}})
        )
    before = path.read_bytes()
    result = _run("install", "--client", client, *tools)
    assert result.exit_code == 1, result.output
    assert "custom arguments" in result.output
    assert path.read_bytes() == before
    assert fake_claude() == []


@pytest.mark.parametrize("client", list(install.CLIENT_PROFILES))
@pytest.mark.parametrize(
    ("command", "prefix"),
    [("uvx", []), ("uv", ["tool", "run"]), ("uv", ["run"]), ("pipx", ["run"])],
)
@pytest.mark.parametrize("tools", [[], ["--tools", "read"]])
@pytest.mark.parametrize(
    "launcher_args",
    [
        ["--with", "gptme-plugin-x", "--python", "3.11", "--from", "gptme"],
        ["--python=3.11", "--from=gptme"],
        ["--from", "gptme==0.38.0"],
        ["--spec=gptme==0.38.0"],
    ],
)
def test_install_preserves_custom_launcher(
    isolated_home: Path,
    fake_claude: Callable[[], list[list[str]]],
    client: str,
    command: str,
    prefix: list[str],
    tools: list[str],
    launcher_args: list[str],
) -> None:
    entry = {
        "command": command,
        "args": [*prefix, *launcher_args, "gptme-mcp-server", "--profile", "agent"],
    }
    path = (
        isolated_home / ".claude.json"
        if client == "claude-code"
        else _path(isolated_home, client)
    )
    key = "mcp_servers" if client == "codex" else "mcpServers"
    data = {key: {"gptme": entry}}
    _write(path, install.tomlkit.dumps(data) if client == "codex" else json.dumps(data))
    before = path.read_bytes()
    result = _run("install", "--client", client, *tools)
    assert result.exit_code == 1, result.output
    assert "custom arguments" in result.output
    assert path.read_bytes() == before
    assert fake_claude() == []


@pytest.mark.parametrize("client", list(install.CLIENT_PROFILES))
@pytest.mark.parametrize("flag", ["--refresh", "--isolated", "--offline", "-q"])
@pytest.mark.parametrize("prefix", [[], ["tool", "run"], ["run"]])
def test_boolean_launcher_flags_allow_removal_not_replacement(
    isolated_home: Path,
    fake_claude: Callable[[], list[list[str]]],
    client: str,
    flag: str,
    prefix: list[str],
) -> None:
    entry = {
        "command": "uv" if prefix else "uvx",
        "args": [*prefix, flag, "--from", "gptme", "gptme-mcp-server"],
    }
    path = (
        isolated_home / ".claude.json"
        if client == "claude-code"
        else _path(isolated_home, client)
    )
    key = "mcp_servers" if client == "codex" else "mcpServers"
    data = {key: {"gptme": entry}}
    _write(path, install.tomlkit.dumps(data) if client == "codex" else json.dumps(data))
    before = path.read_bytes()
    result = _run("install", "--client", client)
    assert result.exit_code == 1, result.output
    assert "custom arguments" in result.output
    assert path.read_bytes() == before
    assert fake_claude() == []

    result = _run("uninstall", "--client", client)
    assert result.exit_code == 0, result.output
    assert "Removed" in result.output
    remaining = (
        tomllib.loads(path.read_text())
        if client == "codex"
        else json.loads(path.read_text())
    )
    assert "gptme" not in remaining.get(key, {})


@pytest.mark.parametrize("client", list(install.CLIENT_PROFILES))
@pytest.mark.parametrize(
    "selection", [["--tools", "ask_model"], ["--profile=default"], []]
)
@pytest.mark.parametrize(
    "launcher", ["/bin/uvx", "/bin/uvx.exe", "/bin/uvx.EXE", "/bin/uvx.CmD"]
)
def test_reinstall_keeps_selection_unless_tools_explicit(
    isolated_home: Path,
    fake_claude: Callable[[], list[list[str]]],
    monkeypatch: pytest.MonkeyPatch,
    client: str,
    selection: list[str],
    launcher: str,
) -> None:
    entry = {"command": "gptme-util", "args": ["mcp", "serve", *selection]}
    path = (
        isolated_home / ".claude.json"
        if client == "claude-code"
        else _path(isolated_home, client)
    )
    key = "mcp_servers" if client == "codex" else "mcpServers"
    data = {key: {"gptme": entry}}
    _write(path, install.tomlkit.dumps(data) if client == "codex" else json.dumps(data))

    def registered() -> dict:
        text = path.read_text()
        return (tomllib.loads(text) if client == "codex" else json.loads(text))[key][
            "gptme"
        ]

    assert "Updated" in _install(client).output
    assert registered()["command"] == SERVER
    assert registered()["args"] == selection
    assert "Already registered" in _install(client).output
    monkeypatch.setattr(
        install,
        "server_command",
        lambda: [launcher, "--from", "gptme", "gptme-mcp-server"],
    )
    assert "Updated" in _install(client).output
    assert registered()["args"] == ["--from", "gptme", "gptme-mcp-server", *selection]
    _install(client, "--tools", "read")
    assert registered()["args"] == [
        "--from",
        "gptme",
        "gptme-mcp-server",
        "--tools",
        "read",
    ]


@pytest.mark.parametrize(
    "program", ["gptme-mcp-server@0.38.0", "gptme-mcp-server==0.38.0"]
)
def test_install_refuses_pinned_program(isolated_home: Path, program: str) -> None:
    path = _write(
        _path(isolated_home, "cursor"),
        json.dumps({"mcpServers": {"gptme": {"command": "uvx", "args": [program]}}}),
    )
    before = path.read_bytes()
    result = _run("install", "--client", "cursor")
    assert result.exit_code == 1, result.output
    assert "custom arguments" in result.output
    assert path.read_bytes() == before


def test_every_importable_client_can_be_installed():
    assert list(install.CLIENT_PROFILES) == list(imports.CLIENTS)


@pytest.mark.parametrize(
    ("client", "args"),
    [("cursor", ["--profile", "agent"]), ("claude-desktop", [])],
)
def test_json_client_install_update_uninstall(
    isolated_home: Path, client: str, args: list[str]
):
    other = {"command": "other", "env": {"TOKEN": "t"}}
    path = _write(
        _path(isolated_home, client),
        json.dumps({"theme": "å", "mcpServers": {"other": other}}),
    )

    assert "Registered" in _install(client).output
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data == {
        "theme": "å",
        "mcpServers": {"other": other, "gptme": {"command": SERVER, "args": args}},
    }

    before = path.stat().st_mtime_ns
    assert "Already registered" in _install(client).output
    assert path.stat().st_mtime_ns == before

    # an update keeps what the user added to the entry
    data["mcpServers"]["gptme"]["env"] = {"A": "b"}
    path.write_text(json.dumps(data), encoding="utf-8")
    assert "Updated" in _install(client, "--tools", "shell, read").output
    assert json.loads(path.read_text(encoding="utf-8"))["mcpServers"]["gptme"] == {
        "command": SERVER,
        "args": ["--tools", "shell,read"],
        "env": {"A": "b"},
    }

    assert _run("uninstall", "--client", client).exit_code == 0
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "theme": "å",
        "mcpServers": {"other": other},
    }
    result = _run("uninstall", "--client", client)
    assert result.exit_code == 0
    assert "Not registered" in result.output


@pytest.mark.parametrize("client", ["cursor", "claude-desktop", "codex"])
def test_install_creates_missing_config(isolated_home: Path, client: str):
    _install(client)
    path = _path(isolated_home, client)
    assert "gptme-mcp-server" in path.read_text()
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600


@pytest.mark.parametrize("client", ["cursor", "claude-desktop", "codex"])
def test_uninstall_does_not_create_config(isolated_home: Path, client: str):
    assert _run("uninstall", "--client", client).exit_code == 0
    assert not _path(isolated_home, client).exists()


@pytest.mark.parametrize(
    "text",
    [
        "{ // comment\n}",
        "[]",
        '{"mcpServers": []}',
        '{"mcpServers": {"gptme": {"command": "someone-elses-server"}}}',
        '{"mcpServers": {"gptme": {"url": "https://example.com/mcp"}}}',
    ],
)
@pytest.mark.parametrize("verb", ["install", "uninstall"])
def test_json_config_left_alone_when_unsafe(isolated_home: Path, text: str, verb: str):
    path = _write(_path(isolated_home, "cursor"), text)
    result = _run(verb, "--client", "cursor")
    assert result.exit_code == 1
    assert path.read_text() == text


def test_json_config_symlink_and_bom(isolated_home: Path):
    target = isolated_home / "dotfiles" / "mcp.json"
    target.parent.mkdir()
    target.write_text('{"mcpServers": {}}', encoding="utf-8-sig")
    link = _path(isolated_home, "cursor")
    link.parent.mkdir()
    link.symlink_to(target)
    _install("cursor")
    assert link.is_symlink()
    assert json.loads(target.read_text())["mcpServers"]["gptme"] == AGENT_ENTRY


@pytest.mark.skipif(os.name == "nt", reason="hard links need NTFS privileges")
def test_install_refuses_hard_linked_config(isolated_home: Path):
    path = _write(_path(isolated_home, "cursor"), '{"mcpServers": {}}')
    path.parent.chmod(0o755)  # umask 002 would allow a rewrite in place
    alias = path.with_name("alias.json")
    os.link(path, alias)
    result = _run("install", "--client", "cursor")
    assert result.exit_code != 0
    assert "hard-linked" in result.output
    assert path.read_text() == '{"mcpServers": {}}'
    assert os.path.samefile(path, alias)


@pytest.mark.parametrize(
    "initial_hit", ["claude.EXE", os.path.join("bin", "claude.EXE")]
)
def test_which_ignores_binaries_in_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, initial_hit: str
):
    """Neither a cwd hit nor a relative subdirectory hit may bypass the guard."""
    cwd = tmp_path / "repo"
    trusted = tmp_path / "trusted"
    _executable(cwd / "claude.EXE")
    _executable(cwd / "bin" / "claude.EXE")
    _executable(trusted / "claude")  # Unix shell script from the same package
    _executable(trusted / "claude.CMD")
    monkeypatch.chdir(cwd)
    monkeypatch.setattr(install, "_WINDOWS", True)
    monkeypatch.setenv("PATHEXT", ".EXE;.CMD;.BAT")

    def windows_which(cmd: str, path: str | None = None) -> str | None:
        return initial_hit

    monkeypatch.setattr(install.shutil, "which", windows_which)
    assert install._which("claude", path=str(trusted)) == str(trusted / "claude.CMD")
    assert install._which("claude.CMD", path=str(trusted)) == str(
        trusted / "claude.CMD"
    )
    # Relative entries resolve against the working directory: still refused.
    assert install._which("claude", path=".") is None
    assert install._which("claude", path=os.pathsep.join(["", "bin"])) is None
    # An absolute entry the caller asked for is honoured even when it is the cwd,
    # e.g. `gptme-util mcp install` run from inside `.venv\Scripts`.
    assert install._which("claude", path=str(cwd)) == str(cwd / "claude.EXE")
    # Cover the environment PATH as well as an explicit search path.
    monkeypatch.setenv("PATH", os.pathsep.join(["bin", str(trusted)]))
    assert install._which("claude") == str(trusted / "claude.CMD")


@pytest.mark.skipif(os.name != "nt", reason="exercises real Windows shutil.which")
def test_which_rejects_relative_subdirectory_with_real_windows_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cwd = tmp_path / "repo"
    trusted = tmp_path / "trusted"
    _executable(cwd / "bin" / "claude.EXE")
    _executable(trusted / "claude.EXE")
    monkeypatch.chdir(cwd)
    monkeypatch.setenv("PATHEXT", ".EXE;.CMD;.BAT")
    # No binary directly in cwd: the real initial hit comes from relative bin.
    assert install.shutil.which("claude", path="bin") == os.path.join(
        "bin", "claude.EXE"
    )
    assert install._which("claude", path="bin") is None
    assert install._which("claude", path=os.pathsep.join(["bin", str(trusted)])) == str(
        trusted / "claude.EXE"
    )


@pytest.mark.parametrize("verb", ["install", "uninstall"])
def test_config_edit_preserves_security_metadata_inode(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch, verb: str
):
    """The Windows/macOS writer must keep the inode that holds explicit ACLs."""
    from gptme.util import file_write

    # macOS takes the same in-place branch as Windows, without changing os.name
    # (which would break pathlib on the Linux test runner).
    monkeypatch.setattr(file_write.sys, "platform", "darwin")
    path = _write(
        _path(isolated_home, "cursor"),
        json.dumps({"mcpServers": {"gptme": {**AGENT_ENTRY, "args": []}}}),
    )
    before = path.stat()
    options = ["--tools", "shell"] if verb == "install" else []
    result = _run(verb, "--client", "cursor", *options)
    assert result.exit_code == 0, result.output
    after = path.stat()
    assert (after.st_dev, after.st_ino) == (before.st_dev, before.st_ino)
    servers = json.loads(path.read_text())["mcpServers"]
    assert servers == (
        {"gptme": {**AGENT_ENTRY, "args": ["--tools", "shell"]}}
        if verb == "install"
        else {}
    )


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux xattrs")
@pytest.mark.parametrize("verb", ["install", "uninstall"])
def test_config_edit_keeps_extended_metadata(isolated_home: Path, verb: str):
    path = _write(
        _path(isolated_home, "cursor"),
        json.dumps({"mcpServers": {"gptme": {**AGENT_ENTRY, "args": []}}}),
    )
    try:
        os.setxattr(path, "user.gptme-test", b"retain")
    except OSError:
        pytest.skip("filesystem does not support user xattrs")
    before = path.stat()
    options = ["--tools", "shell"] if verb == "install" else []
    result = _run(verb, "--client", "cursor", *options)
    assert result.exit_code == 0, result.output
    servers = json.loads(path.read_text())["mcpServers"]
    assert set(servers) == ({"gptme"} if verb == "install" else set())
    assert path.stat().st_ino == before.st_ino
    assert os.getxattr(path, "user.gptme-test") == b"retain"


@pytest.mark.parametrize("verb", ["install", "uninstall"])
def test_config_edit_handles_bind_mount(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch, verb: str
):
    import errno

    from gptme.util import file_write

    path = _write(
        _path(isolated_home, "cursor"),
        json.dumps({"mcpServers": {"gptme": {**AGENT_ENTRY, "args": []}}}),
    )
    before = path.stat()

    def busy_replace(src, dst):
        raise OSError(errno.EBUSY, "Device or resource busy")

    monkeypatch.setattr(file_write.os, "replace", busy_replace)
    options = ["--tools", "shell"] if verb == "install" else []
    result = _run(verb, "--client", "cursor", *options)
    assert result.exit_code == 0, result.output
    assert path.stat().st_ino == before.st_ino
    servers = json.loads(path.read_text())["mcpServers"]
    assert servers == (
        {"gptme": {**AGENT_ENTRY, "args": ["--tools", "shell"]}}
        if verb == "install"
        else {}
    )


@pytest.mark.skipif(
    os.name == "nt" or os.geteuid() == 0,
    reason="POSIX directory permissions; root bypasses them",
)
@pytest.mark.parametrize("symlink", [False, True])
@pytest.mark.parametrize("verb", ["install", "uninstall"])
def test_config_edit_in_read_only_directory(
    isolated_home: Path, verb: str, symlink: bool
):
    """A writable config in a directory we cannot write is updated in place."""
    config_dir = isolated_home / ("dotfiles" if symlink else ".cursor")
    target = _write(
        config_dir / "mcp.json",
        json.dumps({"mcpServers": {"gptme": {**AGENT_ENTRY, "args": []}}}),
    )
    target.chmod(0o640)
    path = _path(isolated_home, "cursor")
    if symlink:
        path.parent.mkdir()
        path.symlink_to(target)
    before = target.stat()
    config_dir.chmod(0o555)
    try:
        options = ["--tools", "shell"] if verb == "install" else []
        result = _run(verb, "--client", "cursor", *options)
        assert result.exit_code == 0, result.output
        after = target.stat()
        assert (after.st_ino, after.st_mode) == (before.st_ino, before.st_mode)
        assert path.is_symlink() == symlink
        servers = json.loads(target.read_text())["mcpServers"]
        assert servers == (
            {"gptme": {**AGENT_ENTRY, "args": ["--tools", "shell"]}}
            if verb == "install"
            else {}
        )
        assert sorted(p.name for p in config_dir.iterdir()) == ["mcp.json"]
    finally:
        config_dir.chmod(0o755)


@pytest.mark.skipif(
    os.name == "nt" or os.geteuid() == 0,
    reason="POSIX file permissions; root bypasses them",
)
@pytest.mark.parametrize("dir_mode", [0o755, 0o555])
def test_config_edit_refuses_read_only_file(isolated_home: Path, dir_mode: int):
    """The in-place fallback must not make a read-only config writable."""
    path = _write(_path(isolated_home, "cursor"), '{"mcpServers": {}}')
    path.chmod(0o444)
    path.parent.chmod(dir_mode)
    try:
        result = _run("install", "--client", "cursor")
        assert result.exit_code == 1
        assert "Could not write" in result.output
        assert stat.S_IMODE(path.stat().st_mode) == 0o444
        assert path.read_text() == '{"mcpServers": {}}'
    finally:
        path.parent.chmod(0o755)


CODEX_CONFIG = """\
# my settings
model = "x"  # keep

[mcp_servers.other]
command = "foo"  # why

[features]
a = true
"""


def test_codex_install_update_uninstall(isolated_home: Path):
    path = _write(_path(isolated_home, "codex"), CODEX_CONFIG)

    assert "Registered" in _install("codex").output
    data = tomllib.loads(path.read_text())
    assert data.pop("mcp_servers")["gptme"] == AGENT_ENTRY
    assert "# why" in path.read_text()

    before = path.read_text()
    assert "Already registered" in _install("codex").output
    assert path.read_text() == before

    _write(
        path,
        before.replace(
            "[mcp_servers.gptme]\n", "[mcp_servers.gptme]\nenabled = false # off\n"
        ),
    )
    assert "Updated" in _install("codex", "--tools", "read").output
    assert tomllib.loads(path.read_text())["mcp_servers"]["gptme"] == {
        "enabled": False,
        "command": SERVER,
        "args": ["--tools", "read"],
    }
    assert "# off" in path.read_text()

    assert _run("uninstall", "--client", "codex").exit_code == 0
    assert tomllib.loads(path.read_text()) == tomllib.loads(CODEX_CONFIG)
    for comment in ("# my settings", "# keep", "# why"):
        assert comment in path.read_text()


@pytest.mark.parametrize(
    "text",
    [
        "",
        'model = "x"\n',
        'mcp_servers = {other = {command = "foo"}}\n',
        'mcp_servers.other.command = "foo"\n',
        '[mcp_servers]\n[mcp_servers.other]\ncommand = "foo"\n',
        # out-of-order tables
        '[mcp_servers.a]\ncommand="a"\n[x]\ny=1\n[mcp_servers.b]\ncommand="b"\n',
        '[mcp_servers.a]\ncommand="a"\n[mcp_servers.a.env]\nK="v"\n[[z]]\nq=1\n',
    ],
)
def test_codex_layouts_round_trip(isolated_home: Path, text: str):
    path = _write(_path(isolated_home, "codex"), text)
    _install("codex")
    expected = tomllib.loads(text)
    expected.setdefault("mcp_servers", {})["gptme"] = AGENT_ENTRY
    assert tomllib.loads(path.read_text()) == expected

    assert _run("uninstall", "--client", "codex").exit_code == 0
    assert tomllib.loads(path.read_text()) == tomllib.loads(text)


@pytest.mark.parametrize(
    "text",
    [
        "[mcp_servers]\n# my servers\n",
        "model = 'x'\n[mcp_servers] # keep header\n# my servers\n",
        "mcp_servers = {} # my servers\n",
    ],
)
def test_codex_preserves_empty_server_table(isolated_home: Path, text: str) -> None:
    path = _write(_path(isolated_home, "codex"), text)
    _install("codex")
    result = _run("uninstall", "--client", "codex")
    assert result.exit_code == 0, result.output
    assert tomllib.loads(path.read_text()) == tomllib.loads(text)
    assert "# my servers" in path.read_text()
    if "# keep header" in text:
        assert "# keep header" in path.read_text()


def test_codex_removes_subtables(isolated_home: Path):
    path = _write(_path(isolated_home, "codex"), CODEX_CONFIG)
    _install("codex")
    with path.open("a") as f:
        f.write('\n[mcp_servers.gptme.env]\nA = "b"\n')
    assert _run("uninstall", "--client", "codex").exit_code == 0
    assert tomllib.loads(path.read_text()) == tomllib.loads(CODEX_CONFIG)


@pytest.mark.parametrize(
    "text",
    [
        "not toml =",
        "mcp_servers = 1\n",
        '[mcp_servers.gptme]\ncommand = "someone-elses-server"\n',
    ],
)
@pytest.mark.parametrize("verb", ["install", "uninstall"])
def test_codex_config_left_alone_when_unsafe(isolated_home: Path, text: str, verb: str):
    path = _write(_path(isolated_home, "codex"), text)
    result = _run(verb, "--client", "codex")
    assert result.exit_code == 1
    assert path.read_text() == text


def test_codex_refuses_edit_that_changes_other_settings(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch
):
    path = _write(_path(isolated_home, "codex"), CODEX_CONFIG)
    monkeypatch.setattr(install.tomlkit, "dumps", lambda doc: 'model = "y"\n')
    result = _run("install", "--client", "codex")
    assert result.exit_code == 1
    assert "by hand" in result.output
    assert path.read_text() == CODEX_CONFIG


CODEX_NAN_CONFIG = """\
# my settings
model = "x"  # keep
custom_value = nan
plus_nan = +nan
minus_nan = -nan
inf_value = inf
neg_inf = -inf
finite = 1.5

[nested]
inner_nan = nan
arr = [nan, +nan, -nan, inf, -inf, 1]

[mcp_servers.other]
command = "foo"  # why

[features]
a = true
"""


def test_codex_install_uninstall_preserves_nan_values(isolated_home: Path):
    path = _write(_path(isolated_home, "codex"), CODEX_NAN_CONFIG)

    assert "Registered" in _install("codex").output
    data = tomllib.loads(path.read_text())
    assert data["mcp_servers"]["gptme"] == AGENT_ENTRY
    for comment in ("# my settings", "# keep", "# why"):
        assert comment in path.read_text()

    assert _run("uninstall", "--client", "codex").exit_code == 0
    assert path.read_text() == CODEX_NAN_CONFIG


@pytest.mark.parametrize(
    ("original", "replacement"),
    [
        ('model = "x"', 'model = "y"'),
        ("custom_value = nan", "custom_value = 1.5"),
        ("finite = 1.5", "finite = nan"),
        ("inf_value = inf", "inf_value = -inf"),
        ("inner_nan = nan", "inner_nan = 1.5"),
        (
            "arr = [nan, +nan, -nan, inf, -inf, 1]",
            "arr = [nan, +nan, -nan, inf, -inf, 2]",
        ),
        ("arr = [nan, +nan, -nan, inf, -inf, 1]", "arr = [nan]"),
        ("a = true", "b = true"),
    ],
)
def test_codex_still_refuses_unrelated_change_when_nan_present(
    isolated_home: Path,
    monkeypatch: pytest.MonkeyPatch,
    original: str,
    replacement: str,
) -> None:
    path = _write(_path(isolated_home, "codex"), CODEX_NAN_CONFIG)
    real_dumps = install.tomlkit.dumps
    monkeypatch.setattr(
        install.tomlkit,
        "dumps",
        lambda doc: real_dumps(doc).replace(original, replacement, 1),
    )
    result = _run("install", "--client", "codex")
    assert result.exit_code == 1
    assert "by hand" in result.output
    assert path.read_text() == CODEX_NAN_CONFIG


def test_codex_home(isolated_home: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CODEX_HOME", str(isolated_home / "elsewhere"))
    _install("codex")
    assert (isolated_home / "elsewhere" / "config.toml").exists()


def _claude_servers(home: Path) -> dict:
    return json.loads((home / ".claude.json").read_text()).get("mcpServers", {})


def test_claude_code_install_update_uninstall(
    isolated_home: Path, fake_claude: Callable[[], list[list[str]]]
):
    (isolated_home / ".claude.json").write_text('{"mcpServers": {"other": {}}}')

    assert "Registered" in _install("claude-code").output
    assert _claude_servers(isolated_home) == {
        "other": {},
        "gptme": {"type": "stdio", **AGENT_ENTRY},
    }
    assert [c[1] for c in fake_claude()] == ["add-json"]

    assert "Already registered" in _install("claude-code").output
    assert len(fake_claude()) == 1

    # an update keeps other keys of the entry
    data = json.loads((isolated_home / ".claude.json").read_text())
    data["mcpServers"]["gptme"]["timeout"] = 5
    (isolated_home / ".claude.json").write_text(json.dumps(data))
    assert "Updated" in _install("claude-code", "--tools", "read").output
    assert _claude_servers(isolated_home)["gptme"] == {
        "type": "stdio",
        "command": SERVER,
        "args": ["--tools", "read"],
        "timeout": 5,
    }

    assert _run("uninstall", "--client", "claude-code").exit_code == 0
    assert _claude_servers(isolated_home) == {"other": {}}
    count = len(fake_claude())
    result = _run("uninstall", "--client", "claude-code")
    assert result.exit_code == 0
    assert "Not registered" in result.output
    assert len(fake_claude()) == count


def test_claude_code_local_scope_from_subdirectory(
    isolated_home: Path,
    fake_claude: Callable[[], list[list[str]]],
    monkeypatch: pytest.MonkeyPatch,
):
    project = isolated_home / "project"
    (project / ".git").mkdir(parents=True)
    (project / "sub").mkdir()
    monkeypatch.chdir(project)
    _install("claude-code", "--scope", "local")
    data = json.loads((isolated_home / ".claude.json").read_text())
    assert "gptme" in data["projects"][str(project)]["mcpServers"]
    assert "mcpServers" not in data

    # Claude Code stores it under the repository root
    monkeypatch.chdir(project / "sub")
    result = _install("claude-code", "--scope", "local")
    assert "Already registered" in result.output

    # a different scope is a different entry
    assert "Not registered" in _run("uninstall", "--client", "claude-code").output


def test_claude_code_local_scope_in_linked_worktree(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch
):
    main = isolated_home / "main"
    linked = isolated_home / "linked"
    git_dir = main / ".git" / "worktrees" / "linked"
    git_dir.mkdir(parents=True)
    (git_dir / "commondir").write_text("../..\n")
    (git_dir / "gitdir").write_text(f"{linked / '.git'}\n")
    linked.mkdir()
    (linked / ".git").write_text(f"gitdir: {git_dir}\n")
    (isolated_home / ".claude.json").write_text(
        json.dumps(
            {
                "projects": {
                    str(main): {
                        "mcpServers": {"gptme": {"type": "stdio", **AGENT_ENTRY}}
                    },
                    str(linked): {"hasTrustDialogAccepted": True},
                }
            }
        )
    )
    # Claude Code 2.1.333 stores a linked worktree's entry under the main checkout
    monkeypatch.chdir(linked)
    result = _install("claude-code", "--scope", "local")
    assert "Already registered" in result.output


def test_claude_code_project_without_git_and_in_submodule(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch
):
    plain = isolated_home / "plain"
    plain.mkdir()
    monkeypatch.chdir(plain)
    assert install._claude_code_project() == plain

    sub = isolated_home / "super" / "sub"
    sub.mkdir(parents=True)
    (sub / ".git").write_text("gitdir: ../.git/modules/sub\n")
    monkeypatch.chdir(sub)
    assert install._claude_code_project() == sub


def test_claude_code_failed_update_restores_entry(
    isolated_home: Path,
    fake_claude: Callable[[], list[list[str]]],
    monkeypatch: pytest.MonkeyPatch,
):
    _install("claude-code")
    before = _claude_servers(isolated_home)
    monkeypatch.setenv("FAKE_CLAUDE_REJECT", "--tools")
    result = _run("install", "--client", "claude-code", "--tools", "read")
    assert result.exit_code == 1
    assert "rejected" in result.output
    assert _claude_servers(isolated_home) == before


@pytest.mark.parametrize("removed", [True, False])
@pytest.mark.parametrize("reject_add", [True, False])
def test_claude_code_remove_error_checks_actual_state(
    isolated_home: Path,
    fake_claude: Callable[[], list[list[str]]],
    monkeypatch: pytest.MonkeyPatch,
    removed: bool,
    reject_add: bool,
) -> None:
    _install("claude-code")
    before = _claude_servers(isolated_home)
    run_claude = install._claude

    def remove_then_timeout(*args: str) -> None:
        if args[0] == "remove":
            if removed:
                run_claude(*args)
            raise install.InstallError("claude mcp remove: timed out")
        run_claude(*args)

    monkeypatch.setattr(install, "_claude", remove_then_timeout)
    if reject_add:
        monkeypatch.setenv("FAKE_CLAUDE_REJECT", "--tools")
    result = _run("install", "--client", "claude-code", "--tools", "read")
    if removed and not reject_add:
        assert result.exit_code == 0, result.output
        assert _claude_servers(isolated_home)["gptme"]["args"] == ["--tools", "read"]
    else:
        assert result.exit_code == 1, result.output
        assert _claude_servers(isolated_home) == before
    if not removed:
        assert [c[1] for c in fake_claude()] == ["add-json"]


def test_claude_code_refuses_changed_entry_before_remove(
    isolated_home: Path,
    fake_claude: Callable[[], list[list[str]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install("claude-code")
    read_entry = install._claude_code_entry
    changed = {"type": "stdio", **AGENT_ENTRY, "env": {"TOKEN": "new"}}
    calls = 0

    def read_then_change(scope: str) -> dict:
        nonlocal calls
        entry = read_entry(scope)
        assert isinstance(entry, dict)
        calls += 1
        if calls == 1:
            (isolated_home / ".claude.json").write_text(
                json.dumps({"mcpServers": {"gptme": changed}})
            )
        return entry

    monkeypatch.setattr(install, "_claude_code_entry", read_then_change)
    result = _run("install", "--client", "claude-code", "--tools", "read")
    assert result.exit_code == 1
    assert "changed meanwhile" in result.output
    assert _claude_servers(isolated_home)["gptme"] == changed
    assert [c[1] for c in fake_claude()] == ["add-json"]


def test_claude_code_reports_restoration_after_rollback_timeout(
    isolated_home: Path,
    fake_claude: Callable[[], list[list[str]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install("claude-code")
    before = _claude_servers(isolated_home)
    monkeypatch.setenv("FAKE_CLAUDE_REJECT", "--tools")
    run_claude = install._claude

    def write_then_timeout(*args: str) -> None:
        run_claude(*args)
        if args[0] == "add-json":
            raise install.InstallError("claude mcp add-json: timed out")

    monkeypatch.setattr(install, "_claude", write_then_timeout)
    result = _run("install", "--client", "claude-code", "--tools", "read")
    assert result.exit_code == 1
    assert "previous entry was restored" in result.output
    assert "could not be restored" not in result.output
    assert _claude_servers(isolated_home) == before


@pytest.mark.parametrize("installed", ["updated", "previous", "foreign"])
def test_claude_code_failed_add_checks_actual_entry_before_restore(
    isolated_home: Path,
    fake_claude: Callable[[], list[list[str]]],
    monkeypatch: pytest.MonkeyPatch,
    installed: str,
):
    _install("claude-code")
    before = _claude_servers(isolated_home)["gptme"]
    run_claude = install._claude

    def write_then_timeout(*args: str) -> None:
        run_claude(*args)
        if args[0] == "add-json":
            if installed != "updated":
                replacement = (
                    before if installed == "previous" else {"command": "other"}
                )
                (isolated_home / ".claude.json").write_text(
                    json.dumps({"mcpServers": {"gptme": replacement}})
                )
            raise install.InstallError("claude mcp add-json: timed out")

    monkeypatch.setattr(install, "_claude", write_then_timeout)
    result = _run("install", "--client", "claude-code", "--tools", "read")
    assert "could not be restored" not in result.output
    assert [c[1] for c in fake_claude()] == ["add-json", "remove", "add-json"]
    if installed == "updated":
        assert result.exit_code == 0, result.output
        assert _claude_servers(isolated_home)["gptme"]["args"] == ["--tools", "read"]
    else:
        assert result.exit_code == 1
        expected = before if installed == "previous" else {"command": "other"}
        assert _claude_servers(isolated_home)["gptme"] == expected


def test_claude_code_failed_restore_prints_entry(
    isolated_home: Path,
    fake_claude: Callable[[], list[list[str]]],
    monkeypatch: pytest.MonkeyPatch,
):
    _install("claude-code")
    monkeypatch.setenv("FAKE_CLAUDE_REJECT", "stdio")
    result = _run("install", "--client", "claude-code", "--tools", "read")
    assert result.exit_code == 1
    assert "could not be restored" in result.output
    assert SERVER in result.output


def test_claude_code_env_never_reaches_the_command_line(
    isolated_home: Path, fake_claude: Callable[[], list[list[str]]]
):
    entry = {"type": "stdio", "command": SERVER, "args": [], "env": {"K": "s3cret"}}
    (isolated_home / ".claude.json").write_text(
        json.dumps({"mcpServers": {"gptme": entry}})
    )
    result = _run("install", "--client", "claude-code", "--tools", "read")
    assert result.exit_code == 1
    assert "s3cret" not in result.output
    assert fake_claude() == []
    assert _claude_servers(isolated_home)["gptme"] == entry


@pytest.mark.parametrize("verb", ["install", "uninstall"])
def test_claude_code_leaves_foreign_server_alone(
    isolated_home: Path, fake_claude: Callable[[], list[list[str]]], verb: str
):
    (isolated_home / ".claude.json").write_text(
        '{"mcpServers": {"gptme": {"command": "someone-elses-server"}}}'
    )
    result = _run(verb, "--client", "claude-code")
    assert result.exit_code == 1
    assert "not gptme's" in result.output
    assert fake_claude() == []


def test_missing_claude_does_not_stop_other_clients(isolated_home: Path):
    result = _run("install", "--client", "claude-code", "--client", "cursor")
    assert result.exit_code == 1
    assert "claude command was not found" in result.output
    assert _path(isolated_home, "cursor").exists()


@pytest.mark.parametrize("verb", ["install", "uninstall"])
def test_desktop_noop_does_not_request_restart(isolated_home: Path, verb: str) -> None:
    if verb == "install":
        assert "Restart Claude Desktop" in _install("claude-desktop").output
    result = _run(verb, "--client", "claude-desktop")
    assert result.exit_code == 0, result.output
    assert "Restart Claude Desktop" not in result.output


def test_desktop_removal_requests_restart(isolated_home: Path) -> None:
    _install("claude-desktop")
    result = _run("uninstall", "--client", "claude-desktop")
    assert result.exit_code == 0, result.output
    assert "Restart Claude Desktop" in result.output


def test_desktop_restart_hint_survives_another_client_failure(isolated_home: Path):
    result = _run("install", "--client", "claude-desktop", "--client", "claude-code")
    assert result.exit_code == 1
    assert _path(isolated_home, "claude-desktop").exists()
    assert "Restart Claude Desktop" in result.output


@pytest.mark.parametrize("client", ["cursor", "codex", "claude-desktop"])
@pytest.mark.parametrize("verb", ["install", "uninstall"])
def test_local_scope_refuses_user_wide_clients(
    isolated_home: Path, client: str, verb: str
):
    _install(client)
    path = _path(isolated_home, client)
    before = path.read_bytes()
    result = _run(verb, "--client", client, "--scope", "local")
    assert result.exit_code == 1
    assert "local scope is only supported for Claude Code" in result.output
    assert path.read_bytes() == before


def test_client_is_required_and_tools_not_empty(isolated_home: Path):
    assert _run("install").exit_code == 2
    result = _run("install", "--client", "cursor", "--tools", " , ")
    assert result.exit_code == 1
    assert not _path(isolated_home, "cursor").exists()


@pytest.mark.parametrize(
    "command",
    [
        [SERVER],
        [SERVER + ".EXE"],
        [SERVER + ".CmD"],
        ["/usr/bin/uvx", "--from", "gptme", "gptme-mcp-server"],
        ["/usr/bin/uvx.EXE", "--from", "gptme", "gptme-mcp-server.EXE"],
    ],
)
def test_installed_server_is_not_imported_back(
    isolated_home: Path,
    fake_claude: Callable[[], list[list[str]]],
    monkeypatch: pytest.MonkeyPatch,
    command: list[str],
):
    monkeypatch.setattr(install, "server_command", lambda: list(command))
    for client in imports.CLIENTS:
        _install(client)
    assert discover_servers() == []
    for client in imports.CLIENTS:
        assert "Already registered" in _install(client).output
    for client in imports.CLIENTS:
        result = _run("uninstall", "--client", client)
        assert "Removed" in result.output


@pytest.mark.parametrize(
    ("command", "args", "own"),
    [
        (SERVER, [], True),
        ("gptme-mcp-server.exe", ["--profile", "agent"], True),
        ("gptme-mcp-server.EXE", ["--profile", "agent"], True),
        ("gptme-util.CmD", ["mcp", "serve"], True),
        ("uvx.EXE", ["--from", "gptme", "gptme-util.EXE", "mcp", "serve"], True),
        ("uvx.EXE", ["other.EXE", "gptme-mcp-server.EXE"], False),
        ("cat", ["gptme-mcp-server.EXE"], False),
        ("gptme-util", ["mcp", "serve", "--tools", "read"], True),
        ("uvx", ["--from", "gptme", "gptme-mcp-server"], True),
        ("/bin/uvx", ["--from=gptme", "gptme-mcp-server@1.2"], True),
        ("uv", ["tool", "run", "--from", "gptme", "gptme-mcp-server"], True),
        ("pipx", ["run", "--spec", "gptme", "gptme-util", "mcp", "serve"], True),
        ("npx", ["@mcp/server-filesystem", "/srv/gptme-mcp-server"], False),
        ("cat", ["gptme-mcp-server"], False),
        ("gptme-util", ["mcp", "list"], False),
        ("uvx", ["other", "gptme-mcp-server"], False),
        ("uvx", ["--from", "gptme-mcp-server", "other"], False),
        ("uvx", ["--unknown", "gptme-mcp-server"], False),
        ("uvx", ["--refresh=gptme-mcp-server", "other"], False),
        ("uvx", ["--refresh", "other", "gptme-mcp-server"], False),
        ("uvx", ["--refresh", "--from", "gptme-mcp-server", "other"], False),
        ("uvx", ["--refresh", "--unknown", "gptme-mcp-server"], False),
        ("uvx", [], False),
        ("", ["gptme-mcp-server"], False),
    ],
)
def test_only_entries_that_run_gptme_are_ours(command: str, args: list[str], own: bool):
    assert install._runs_gptme({"command": command, "args": args}) is own


@pytest.mark.parametrize("client", ["cursor", "codex"])
@pytest.mark.parametrize("verb", ["install", "uninstall"])
def test_concurrent_change_is_not_overwritten(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch, client: str, verb: str
):
    if verb == "uninstall":
        _install(client)
    path = _path(isolated_home, client)
    changed = '{"theirs": 1}' if client == "cursor" else "theirs = 1\n"
    read = install._read_text

    def read_then_change(p: Path) -> str:
        text = read(p)
        _write(p, changed)
        return text

    monkeypatch.setattr(install, "_read_text", read_then_change)
    result = _run(verb, "--client", client)
    assert result.exit_code == 1
    assert "changed meanwhile" in result.output
    assert path.read_text() == changed


# --- server_command -----------------------------------------------------------

_real_server_command = install.server_command


@pytest.fixture
def env_bin(isolated_home: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    if os.name == "nt":
        pytest.skip("executables need an extension on Windows")
    env = isolated_home / "env"
    monkeypatch.setattr(sys, "executable", str(env / "bin" / "python"))
    monkeypatch.setattr(sys, "prefix", str(env))
    return env / "bin"


def test_server_command_prefers_own_environment(env_bin: Path, isolated_home: Path):
    own = _executable(env_bin / "gptme-mcp-server")
    _executable(isolated_home / "bin" / "gptme-mcp-server")  # another install
    assert _real_server_command() == [str(own)]


def test_server_command_uses_stable_link(env_bin: Path, isolated_home: Path):
    own = _executable(env_bin / "gptme-mcp-server")
    link = isolated_home / "bin" / "gptme-mcp-server"
    link.parent.mkdir()
    link.symlink_to(own)
    assert _real_server_command() == [str(link)]


def test_server_command_from_uvx(
    env_bin: Path, isolated_home: Path, monkeypatch: pytest.MonkeyPatch
):
    prefix = isolated_home / "uv" / "archive-v0" / "abc"
    monkeypatch.setattr(sys, "executable", str(prefix / "bin" / "python"))
    monkeypatch.setattr(sys, "prefix", str(prefix))
    _executable(prefix / "bin" / "gptme-mcp-server")
    uvx = _executable(isolated_home / "bin" / "uvx")
    # uvx puts its own environment on PATH
    monkeypatch.setenv(
        "PATH", os.pathsep.join([str(prefix / "bin"), str(isolated_home / "bin")])
    )
    assert _real_server_command() == [str(uvx), "--from", "gptme", "gptme-mcp-server"]


def test_server_command_not_found(env_bin: Path):
    with pytest.raises(install.InstallError, match="neither"):
        _real_server_command()
