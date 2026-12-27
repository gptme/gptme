"""Tests for the unpinned MCP launcher check."""

import pytest

from gptme.config.models import MCPServerConfig
from gptme.mcp.pinning import unpinned_reason


def S(command, *args):
    return MCPServerConfig(name="x", command=command, args=list(args))


def raw(command, args):
    """A server whose args skipped validation, as code can still assign them."""
    server = MCPServerConfig(name="x", command=command)
    server.args = args
    return server


@pytest.mark.parametrize(
    "server",
    [
        S("uvx", "mcp-server-git==2026.12.5"),
        S("uvx", "mcp-server-git@2026.12.5", "--repository", "."),
        S(
            "uvx",
            "--python",
            "3.12",
            "--from",
            "mcp-server-git==1.0.0",
            "mcp-server-git",
        ),
        S("uvx", "git+https://github.com/o/r@0123456789abcdef0123456789abcdef01234567"),
        S("npx", "-y", "chrome-devtools-mcp@1.2.3"),
        S("npx", "-y", "@scope/pkg@1.2.3", "--headless"),
        S("npx", "-y", "-p", "@scope/pkg@2.0.0-beta.1", "bin"),
        S("pnpm", "dlx", "pkg@3.4.5"),
        S("docker", "run", "-i", "ghcr.io/o/img@sha256:" + "a" * 64),
        S("python", "-m", "my_server"),
        S("/usr/local/bin/my-server"),
        MCPServerConfig(name="h", url="https://example.com/mcp"),
    ],
)
def test_pinned_or_not_applicable(server):
    assert unpinned_reason(server) is None


@pytest.mark.parametrize(
    "server",
    [
        S("npx", "./local-server"),
        S("docker", "run", "-i", "--rm", "-e", "TOKEN", "ghcr.io/o/img:1.4.2"),
        S("uvx", "mcp-server-sqlite", "--db-path", "x.db"),
        S("uvx", "mcp-server-git>=1.0"),
        S("uvx", "mcp-server-git@latest"),
        S("uvx", "--from", "mcp-server-git", "mcp-server-git"),
        S("uvx", "git+https://github.com/o/r"),
        S("uvx", "git+https://github.com/o/r@main"),
        S("npx", "-y", "chrome-devtools-mcp@latest"),
        S("npx", "-y", "chrome-devtools-mcp"),
        S("npx", "-y", "@scope/pkg"),
        S("npx", "-y", "pkg@^1.2.0"),
        S("npx", "-y", "-p", "pkg", "bin"),
        S("bunx", "pkg"),
        S("pnpm", "dlx", "pkg"),
        S("uv", "tool", "run", "pkg"),
        S("pipx", "run", "pkg"),
        S("docker", "run", "-i", "--rm", "img"),
        S("docker", "run", "-i", "-e", "A=b", "img:latest"),
        S("podman", "run", "ghcr.io/o/img"),
        S("/usr/bin/NPX.cmd", "-y", "pkg"),
    ],
)
def test_unpinned(server):
    assert unpinned_reason(server)


def test_doctor_warns_on_unpinned(monkeypatch):
    from gptme.cli.doctor import CheckStatus, _check_mcp_stdio_server

    monkeypatch.setattr("shutil.which", lambda c: "/usr/bin/" + c)
    (res,) = _check_mcp_stdio_server(S("uvx", "mcp-server-sqlite"))
    assert res.status == CheckStatus.WARNING and "pins not verified" in res.message
    (res,) = _check_mcp_stdio_server(S("uvx", "mcp-server-sqlite==1.0.0"))
    assert res.status == CheckStatus.OK


@pytest.mark.parametrize(
    ("server", "warning"),
    [
        (S("npx", "pkg@1.2"), True),
        (S("npx", "pkg", "--package", "other@1.2.3"), True),
        (S("npx", "pkg@1.2.3", "--package", "other"), False),
        (S("npx", "-p", "one@1.2.3", "-p", "two", "bin"), True),
        (S("uvx", "pkg", "--from", "other==1.2.3"), True),
        (S("uvx", "--with", "extra", "pkg==1.2.3"), True),
        (S("docker", "run", "img:1.4.2"), True),
        (S("docker", "run", "img@sha256:not-a-digest"), True),
        (S("npx", "git+https://github.com/o/r#" + "a" * 40), False),
        (S("uvx", "--with-requirements", "requirements.txt", "pkg==1.2.3"), True),
        (S("uvx", "--with-editable", ".", "pkg==1.2.3"), True),
        (S("uvx", "--from", "pkg==1.2.3", "bin", "--with", "extra"), False),
        (S("uvx", "-w", "extra", "pkg==1.2.3"), True),
        (S("npx", "--package=one@1.2.3", "--package=two", "bin"), True),
        (S("npx", "--", "pkg", "--package", "other@1.2.3"), True),
        (S("npx", "pkg@1"), True),
        (S("uvx", "pkg==1.*"), True),
        (S("uvx", "pkg==<version>"), True),
        (
            S("uvx", "--from", "pkg @ git+https://github.com/o/r@" + "a" * 40, "bin"),
            False,
        ),
        (S("docker", "run", "img@sha256:" + "g" * 64), True),
        (S("npx", "--unknown-option", "pkg@1.2.3"), True),
        (S("npm", "exec", "--", "pkg@1.2.3", "--package", "other"), True),
    ],
)
def test_launcher_boundaries_and_pins(server, warning):
    assert bool(unpinned_reason(server)) is warning


@pytest.mark.parametrize(
    ("command", "args"),
    [
        (
            "npx",
            ["https://user:synthetic-secret@example.com/repo?token=synthetic-token"],
        ),
        (
            "uvx",
            [
                "git+https://user:synthetic-secret@example.com/repo@main?token=synthetic-token"
            ],
        ),
        ("docker", ["run", "registry.example/image:synthetic-secret"]),
    ],
)
def test_reasons_do_not_echo_source_credentials(command, args, monkeypatch):
    from gptme.cli.doctor import _check_mcp_stdio_server

    monkeypatch.setattr("shutil.which", lambda c: "/usr/bin/" + c)
    server = S(command, *args)
    reason = unpinned_reason(server)
    assert reason
    (result,) = _check_mcp_stdio_server(server, verbose=True)
    rendered = str(result)
    assert "synthetic-secret" not in reason + rendered
    assert "synthetic-token" not in reason + rendered


def test_missing_launcher_stays_error(monkeypatch):
    from gptme.cli.doctor import CheckStatus, _check_mcp_stdio_server

    monkeypatch.setattr("shutil.which", lambda c: None)
    (result,) = _check_mcp_stdio_server(S("npx", "pkg"))
    assert result.status == CheckStatus.ERROR
    assert "not found" in result.message


@pytest.mark.parametrize(
    "server",
    [
        S("npx", "-p", "one@1.2.3", "-p", "two@2.3.4", "bin", "--package", "extra"),
        S("npx", "--package=one@1.2.3", "--package=two@2.3.4", "bin"),
        S("npx", "--", "@scope/pkg@1.2.3", "--package", "extra"),
        S("npx", "github:owner/repo#" + "a" * 40),
        S("uvx", "--with=extra==1.2.3", "pkg==2.3.4", "--from", "other"),
        S("uvx", "--from=pkg==1.2.3", "bin", "--with-requirements", "x.txt"),
        S("uvx", "pkg[extra]==1.2.3rc1"),
        S("uv", "tool", "run", "--from", "pkg==1.2.3", "bin"),
        S("pipx", "run", "--spec", "pkg==1.2.3", "bin", "--spec", "extra"),
        S("pnpm", "dlx", "--package", "one@1.2.3", "--package", "two@2.3.4", "bin"),
        S("podman", "create", "--env=A=b", "registry:5000/img@sha256:" + "a" * 64),
        S(
            "nerdctl",
            "run",
            "-it",
            "--mount",
            "type=bind,source=/a,target=/b",
            "img@sha256:" + "a" * 64,
            "--env",
            "A=b",
        ),
    ],
)
def test_supported_explicit_sources(server):
    assert unpinned_reason(server) is None


@pytest.mark.parametrize(
    "server",
    [
        S("uvx", "--with", "one==1.2.3", "--with", "two", "pkg==1.2.3"),
        S("pipx", "run", "--pip-args", "--constraint=constraints.txt", "pkg==1.2.3"),
        S("npx", "--call", "arbitrary shell command"),
        S("npx", "--package"),
        S("uvx", "--from="),
        S("uvx", "--from", "./local", "bin"),
        S("uvx", "--from", "pkg @ file:///local", "bin"),
        S("docker", "--context", "remote", "run", "img@sha256:" + "a" * 64),
        S("docker", "run", "--label", "run", "img:1.2.3"),
        S("npx", "https://example.com/archive.tgz#" + "a" * 40),
        S("uvx", "pkg==1.0,>=2"),
        S("uvx", "pkg===arbitrary"),
    ],
)
def test_unverified_sources_warn(server):
    assert unpinned_reason(server)


@pytest.mark.parametrize(
    "server",
    [
        S("uv", "--quiet", "tool", "run", "pkg"),
        S("pipx", "--verbose", "run", "pkg"),
        S("uv", "--directory", "run", "tool", "run", "pkg"),
        S("uv", "--unknown", "run", "server.py"),
        S("npm", "--prefix", "run", "exec", "pkg"),
        S("bun", "--cwd=", "run", "index.ts"),
        S("uv", "run", "https://example.com/server.py"),
        S("uv", "--directory", "/project", "run", "https://example.com/server.py"),
        S("uv", "run", "--", "https://example.com/server.py"),
        S("uv", "run", "--with", "pkg", "server.py"),
    ],
)
def test_unsupported_global_launcher_options_warn(server):
    assert unpinned_reason(server)


@pytest.mark.parametrize(
    "server",
    [
        S("uv", "run", "server.py"),
        S("uv", "--directory", "/abs/project", "run", "weather.py"),
        S("uv", "--quiet", "--directory=/abs/project", "run", "server.py"),
        S("npm", "run", "start"),
        S("npm", "--prefix", "/abs/project", "run", "start"),
        S("pnpm", "run", "start"),
        S("yarn", "run", "start"),
        S("bun", "run", "index.ts"),
        S("bun", "--cwd=/abs/project", "run", "index.ts"),
    ],
)
def test_local_project_runs_are_out_of_scope(server, monkeypatch):
    from gptme.cli.doctor import CheckStatus, _check_mcp_stdio_server

    assert unpinned_reason(server) is None
    monkeypatch.setattr("shutil.which", lambda c: "/usr/bin/" + c)
    (result,) = _check_mcp_stdio_server(server)
    assert result.status == CheckStatus.OK


@pytest.mark.parametrize(
    ("spec", "warning"),
    [
        ("alias@npm:@scope/pkg@1.2.3", False),
        ("alias@npm:pkg@1.2.3", False),
        ("@scope/alias@npm:@scope/pkg@1.2.3", False),
        ("alias@npm:@scope/pkg@latest", True),
        ("alias@npm:@scope/pkg@^1.2.3", True),
        ("alias@npm:@scope/pkg", True),
    ],
)
def test_npm_alias_checks_registry_target(spec, warning):
    reason = unpinned_reason(S("npx", "-y", spec))
    assert bool(reason) is warning
    if reason:
        assert "Git" not in reason


@pytest.mark.parametrize(
    ("server", "warning"),
    [
        # cmd /c, as copied from Claude Desktop Windows configs
        (S("cmd", "/c", "npx", "-y", "pkg"), True),
        (S("cmd.exe", "/C", "npx", "-y", "pkg@1.2.3"), False),
        (S("cmd", "/c", "npx -y pkg"), True),
        (S("cmd", "/c", r'"C:\Program Files\nodejs\npx.cmd" -y pkg@1.2.3'), False),
        (S("cmd", "/c", r'"C:\Program Files\nodejs\npx.cmd" -y pkg'), True),
        (S(r"C:\Program Files\nodejs\npx.cmd", "-y", "pkg"), True),
        (S("cmd", "/c", "npx", "-y", "pkg@1.2.3", "&&", "evil"), True),
        # POSIX shells
        (S("sh", "-c", "npx -y pkg"), True),
        (S("bash", "-lc", "uvx mcp-server-git==1.0.0"), False),
        (S("sh", "-c", "npx -y pkg@1.2.3; npx other"), True),
        (S("sh", "-c", "python -m my_server"), False),
        (S("sh", "-c", "exec npx -y pkg"), True),
        (S("sh", "-c", "exec npx -y pkg@1.2.3"), False),
        (S("sh", "-c", "command uvx pkg"), True),
        (S("sh", "-c", "exec -a srv npx -y pkg@1.2.3"), True),
        (S("sh", "-c", "exec python -m my_server"), False),
        (S("bash", "-cl", "npx -y pkg"), True),
        (S("bash", "-cl", "npx -y pkg@1.2.3"), False),
        (S("bash", "-oc", "pipefail", "npx -y pkg@1.2.3"), True),
        (S("sh", "-c", "TOKEN=x npx -y pkg"), True),
        (S("sh", "-c", "TOKEN=x exec npx -y pkg@1.2.3"), False),
        (S("bash", "-l", "-c", "npx -y pkg"), True),
        (S("bash", "-l", "-c", "npx -y pkg@1.2.3"), False),
        (S("bash", "-e", "-c", "python -m my_server"), False),
        (S("bash", "--login", "-c", "npx -y pkg@1.2.3"), True),
        (S("bash", "server.sh"), False),
        (S("bash", "-o", "pipefail", "-c", "npx -y pkg"), True),
        (S("bash", "-o", "pipefail", "server.sh"), False),
        (S("sh", "-c", "timeout 600 npx -y pkg@1.2.3"), True),
        (S("bash", "-c", "nohup uvx pkg"), True),
        (S("timeout", "600", "npx", "-y", "pkg"), True),
        (S("nice", "python", "server.py"), False),
        (S("cmd.exe", "/d", "/c", "npx", "-y", "pkg"), True),
        (S("cmd.exe", "/d", "/s", "/c", "npx", "-y", "pkg@1.2.3"), False),
        (S("cmd", "/d", "npx"), True),
        (S("pwsh", "-Command", "npx -y pkg"), True),
        (S("wsl", "npx", "-y", "pkg"), True),
        (S("fish", "-c", "python server.py"), False),
        (S("env", "NODE_ENV=prod", "node", "/srv/uv/server.js"), False),
        (S("sh", "-c", "node /opt/docker/server.js"), False),
        (S("bash", "-c", "{npx,-y,pkg}"), True),
        (S("sh", "-c", "npx -y pkg@1.*"), True),
        (S("cmd", "/s", "/c", '"npx -y pkg"'), True),
        (S("cmd", "/s", "/c", '"npx -y pkg@1.2.3"'), False),
        (S("sh", "-c", 'exec "$@"', "--", "npx", "-y", "pkg"), True),
        (S("sh", "-c", 'exec "$@"', "--", "python", "server.py"), False),
        (S("sh", "-c", "cd /srv && ./server"), False),
        # env
        (S("env", "X=1", "uvx", "pkg"), True),
        (S("env", "-u", "Y", "X=1", "uvx", "pkg==1.2.3"), False),
        (S("env", "-S", "uvx pkg"), True),
        (S("env", "X=1", "python", "server.py"), False),
        # nesting
        (S("cmd", "/c", "env X=1 npx -y pkg"), True),
        # deno
        (S("deno", "run", "-A", "npm:pkg"), True),
        (S("deno", "run", "-A", "npm:pkg@1.2.3"), False),
        (S("deno", "run", "--allow-net=api.x", "jsr:@scope/pkg@1.2.3"), False),
        (S("deno", "run", "jsr:@scope/pkg"), True),
        (S("deno", "run", "-A", "npm:pkg@1.2.3/server.js"), False),
        (S("deno", "run", "-A", "npm:@scope/pkg@1.2.3/bin/server.js"), False),
        (S("deno", "run", "jsr:@scope/pkg@1.2.3/server"), False),
        (S("deno", "run", "-A", "npm:pkg/server.js"), True),
        (S("deno", "run", "https://example.com/mod.ts"), True),
        (S("deno", "run", "--allow-read", "server.ts"), False),
        (S("deno", "task", "start"), False),
    ],
)
def test_wrapped_launchers(server, warning):
    assert bool(unpinned_reason(server)) is warning


@pytest.mark.parametrize(
    "server",
    [raw("npx", [["-y", "pkg@1.2.3"]]), raw("uvx", ["pkg==1.0.0", 1])],
)
def test_non_string_args_do_not_crash(server, monkeypatch):
    from gptme.cli.doctor import CheckStatus, _check_mcp_stdio_server

    assert unpinned_reason(server)
    monkeypatch.setattr("shutil.which", lambda c: "/usr/bin/" + c)
    (res,) = _check_mcp_stdio_server(server, verbose=True)
    assert res.status == CheckStatus.WARNING
    assert unpinned_reason(raw("python", [["nested"]])) is None


@pytest.mark.parametrize("args", [1, None, {"k": "v"}], ids=["int", "none", "mapping"])
def test_non_sequence_args_do_not_crash(args, monkeypatch):
    """Hand-edited TOML can set args to a scalar or table (gptme/gptme#6013)."""
    from gptme.cli.doctor import CheckStatus, _check_mcp_stdio_server

    server = raw("npx", args)
    assert unpinned_reason(server)
    monkeypatch.setattr("shutil.which", lambda c: "/usr/bin/" + c)
    (res,) = _check_mcp_stdio_server(server, verbose=True)
    assert res.status == CheckStatus.WARNING
    assert unpinned_reason(raw("python", args)) is None


@pytest.mark.parametrize(
    "version",
    ["1.0-post1", "1.0.post1", "1.0-1", "1.0RC1", "1.0.0a1.dev2", "2026.12.5"],
)
def test_registry_python_pins_are_recognized(version):
    from gptme.mcp.registry import package_command

    runtime, args = package_command(
        {"registryType": "pypi", "identifier": "pkg", "version": version}
    )
    assert unpinned_reason(S(runtime, *args)) is None


@pytest.mark.parametrize("version", ["1_0", "1.*", "latest"])
def test_registry_rejects_versions_the_pin_check_rejects(version):
    from gptme.mcp.registry import package_command

    with pytest.raises(ValueError, match="exact version"):
        package_command(
            {"registryType": "pypi", "identifier": "pkg", "version": version}
        )


def test_doctor_warning_keeps_verbose_binary_details(monkeypatch):
    from gptme.cli.doctor import _check_mcp_stdio_server

    monkeypatch.setattr("shutil.which", lambda c: "/usr/bin/" + c)
    (res,) = _check_mcp_stdio_server(S("uvx", "pkg"), verbose=True)
    assert res.details == "/usr/bin/uvx"


def test_unicode_digits_are_not_versions():
    from gptme.mcp.pinning import NPM_VERSION, PY_VERSION

    assert not NPM_VERSION.fullmatch("1.2.3\u0664")
    assert not PY_VERSION.fullmatch("1.0\u0664")
    assert unpinned_reason(S("npx", "-y", "pkg@1.2.\u0663"))


def test_verbose_ok_details_hide_args(monkeypatch):
    from gptme.cli.doctor import CheckStatus, _check_mcp_stdio_server

    server = S("uvx", "--index-url", "https://user:secret@idx/simple", "pkg==1.2.3")
    monkeypatch.setattr("shutil.which", lambda c: "/usr/bin/" + c)
    (res,) = _check_mcp_stdio_server(server, verbose=True)
    assert res.status == CheckStatus.OK
    assert "secret" not in (res.details or "")
    assert res.details == "/usr/bin/uvx"
