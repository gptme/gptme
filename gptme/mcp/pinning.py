"""Best-effort, offline diagnostics for MCP package/image launchers.

This inspects explicit sources, not locks, installed tools, caches, transitive
requirements or trust. None means no warning in the supported syntax (or a
non-launcher); it is not a security certification. Never echo source arguments:
URLs, index options and even package/image names can contain credentials.
"""

from __future__ import annotations

import re
import shlex
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Collection

    from ..config.models import MCPServerConfig

# Deliberately conservative: npm partial versions are ranges. Python accepts
# non-SemVer releases, but wildcards, compound constraints and placeholders aren't pins.
# Shared with mcp.registry so registry-installed pins never warn here.
NPM_VERSION = re.compile(
    r"v?(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
    r"(?:-[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
)
# PEP 440 public versions incl. accepted non-normalized spellings
# (1.0-post1, 1.0.post.1, 1.0-1, 1.0RC1); no wildcards or ranges.
PY_VERSION = re.compile(
    r"v?(?:\d+!)?\d+(?:\.\d+)*"
    r"(?:[-_.]?(?:a|b|c|rc|alpha|beta|pre|preview)[-_.]?\d*)?"
    r"(?:-\d+|[-_.]?(?:post|rev|r)[-_.]?\d*)?"
    r"(?:[-_.]?dev[-_.]?\d*)?"
    r"(?:\+[a-z0-9]+(?:[-_.][a-z0-9]+)*)?",
    re.IGNORECASE | re.ASCII,
)
_SHA = re.compile(r"[0-9a-fA-F]{40}")
_UNSUPPORTED = (
    "launcher syntax is not supported; explicit source pins cannot be verified"
)
_LOCAL = "local or file-based package sources are not verified by this check"
_WRAPPED = "wrapped launcher cannot be verified; configure the launcher directly"

_LAUNCHERS = {
    "npx",
    "pnpm",
    "pnpx",
    "npm",
    "yarn",
    "bun",
    "bunx",
    "uv",
    "uvx",
    "pipx",
    "docker",
    "podman",
    "nerdctl",
    "deno",
}
_SHELLS = {"sh", "bash", "zsh", "dash", "ash", "ksh"}
# Commands that run their arguments as another command (timeout 600 npx ...).
_PREFIX_WRAPPERS = {
    "timeout",
    "nohup",
    "nice",
    "ionice",
    "stdbuf",
    "time",
    "setsid",
    "sudo",
    "doas",
    "xargs",
    # Interpreters that take a command line: pwsh -Command, fish -c, wsl npx.
    "pwsh",
    "powershell",
    "fish",
    "wsl",
}
# Shell syntax beyond a plain command line (chaining, expansion, globs, redirection).
_SHELL_META = re.compile(r"[;&|$`<>()\n%!^*?\[\]{}~]")
_DENO_VALUES = {"-c", "--config", "--import-map", "--lock", "--cert", "--location"}

_NPX_VALUES = {"--registry", "--cache", "--userconfig", "--prefix", "-w", "--workspace"}
_NPX_SWITCHES = {
    "-y",
    "--yes",
    "--no",
    "--offline",
    "--prefer-offline",
    "--ignore-scripts",
}
_UVX_VALUES = {
    "-p",
    "--python",
    "--index",
    "--index-url",
    "--extra-index-url",
    "-i",
    "--default-index",
    "--env-file",
    "--directory",
    "--project",
    "--config-file",
    "--cache-dir",
    "--prerelease",
    "--resolution",
    "--exclude-newer",
    "--refresh-package",
    "--reinstall-package",
    "--index-strategy",
    "--keyring-provider",
}
_UVX_SWITCHES = {
    "--isolated",
    "--offline",
    "--no-cache",
    "--refresh",
    "--reinstall",
    "--no-env-file",
    "--no-progress",
    "--quiet",
    "-q",
    "--verbose",
    "-v",
}
# These can introduce additional requirements whose contents aren't inspected.
_UVX_FILES = {
    "--with-editable",
    "--with-requirements",
    "--constraints",
    "-c",
    "--overrides",
    "--build-constraints",
    "-b",
}
_DOCKER_VALUES = {
    "-e",
    "--env",
    "--env-file",
    "-v",
    "--volume",
    "-p",
    "--publish",
    "--name",
    "--network",
    "--net",
    "-w",
    "--workdir",
    "-u",
    "--user",
    "--mount",
    "--entrypoint",
    "--platform",
    "-l",
    "--label",
    "--add-host",
    "--cap-add",
    "--cap-drop",
    "--memory",
    "-m",
    "--cpus",
    "--pull",
    "--restart",
    "--hostname",
    "-h",
    "--tmpfs",
    "--security-opt",
    "--device",
}
_DOCKER_SWITCHES = {
    "-i",
    "--interactive",
    "-t",
    "--tty",
    "-it",
    "-ti",
    "--rm",
    "-d",
    "--detach",
    "--init",
    "--read-only",
    "--privileged",
}


def _local(spec: str) -> bool:
    return spec.startswith((".", "/", "~", "file:", "\\")) or bool(
        re.match(r"^[A-Za-z]:[\\/]", spec)
    )


def _npm_reason(spec: str) -> str | None:
    # Aliases select a registry target, not a GitHub shorthand containing '/'.
    alias = re.fullmatch(
        r"(?:@[\w.-]+/)?[\w.-]+@npm:((?:@[\w.-]+/)?[\w.-]+(?:@[^@/]+)?)", spec
    )
    if "@npm:" in spec:
        if not alias:
            return _UNSUPPORTED
        spec = alias[1]
    if _local(spec):
        return _LOCAL
    if spec.startswith(("git+", "git:", "github:", "git@")) or (
        "/" in spec and not spec.startswith("@") and "://" not in spec
    ):
        return (
            None
            if _SHA.fullmatch(spec.rpartition("#")[2])
            else "npm Git source needs a full commit fragment (#<commit>)"
        )
    # Tarball URLs are not Git commits, even when their fragments look like one.
    if "://" in spec:
        return "package URL immutability is not verified"
    name, sep, version = spec.rpartition("@")
    if not sep or not name or not NPM_VERSION.fullmatch(version):
        return (
            "npm package needs an exact major.minor.patch version (not a tag or range)"
        )
    return None


def _py_reason(spec: str) -> str | None:
    spec = spec.strip()
    if _local(spec):
        return _LOCAL
    # PEP 508 named direct references, e.g. pkg @ git+https://host/repo@SHA.
    direct = re.match(r"^[\w.-]+(?:\[[\w.,-]+\])?\s*@\s*(.+)$", spec)
    source = direct[1] if direct else spec
    if source.startswith("git+"):
        ref = source.split("#", 1)[0].rpartition("@")[2]
        return (
            None
            if _SHA.fullmatch(ref)
            else "Python Git source needs a full commit ref (@<commit>)"
        )
    if _local(source):
        return _LOCAL
    if "://" in source:
        return "package URL immutability is not verified"
    # uvx supports pkg@version shorthand; pipx also accepts normal == requirements.
    match = re.fullmatch(r"[A-Za-z0-9_.-]+(?:\[[\w.,-]+\])?\s*(?:==|@)\s*(\S+)", spec)
    if match and PY_VERSION.fullmatch(match[1]):
        return None
    return "Python package needs an exact version (not a range or wildcard)"


def _package_reason(
    args: Sequence[str],
    check: Callable[[str], str | None],
    value_flags: set[str],
    switches: set[str],
    source_flags: set[str],
    extra_flags: Collection[str] = (),
    file_flags: Collection[str] = (),
) -> str | None:
    """Consume only known launcher options before the first command token.

    Source flags replace the inferred package (npx -p / uvx --from / pipx
    --spec); extra flags add requirements (uvx --with). Unknown syntax warns
    rather than skipping an option value and misidentifying the source.
    """
    sources: list[str] = []
    extras: list[str] = []
    i = 0
    command = None
    while i < len(args):
        token = args[i]
        if token == "--":
            command = args[i + 1] if i + 1 < len(args) else None
            break
        if not token.startswith("-"):
            command = token
            break
        flag, equal, value = token.partition("=")
        if flag in file_flags:
            return _LOCAL
        if flag in source_flags or flag in extra_flags or flag in value_flags:
            if not equal:
                i += 1
                if i >= len(args):
                    return _UNSUPPORTED
                value = args[i]
            if not value:
                return _UNSUPPORTED
            if flag in source_flags:
                sources.append(value)
            elif flag in extra_flags:
                extras.append(value)
        elif flag not in switches or equal:
            return _UNSUPPORTED
        i += 1
    if not sources:
        if command is None:
            return _UNSUPPORTED
        sources.append(command)
    for spec in sources + extras:
        if reason := check(spec):
            return reason
    return None


def _docker_reason(args: Sequence[str]) -> str | None:
    if not args or args[0] not in {"run", "create"}:
        return _UNSUPPORTED

    def image_reason(image: str) -> str | None:
        if re.fullmatch(r"[^@\s]+@sha256:[0-9a-fA-F]{64}", image):
            return None
        return "container image needs a full sha256 digest; all image tags are mutable"

    return _package_reason(
        args[1:], image_reason, _DOCKER_VALUES, _DOCKER_SWITCHES, set()
    )


def _local_project_run(cmd: str, args: Sequence[str]) -> bool:
    """Recognize project-run subcommands without searching server arguments.

    Skip only known global options. Unknown syntax remains unverified, and a
    value named 'run' must never be mistaken for the actual subcommand.
    """
    value_flags = {
        "uv": {"--directory", "--project", "--config-file", "--cache-dir"},
        "npm": {"--prefix", "--userconfig", "--cache", "--registry"},
        "pnpm": {"--dir", "-C"},
        "yarn": {"--cwd"},
        "bun": {"--cwd"},
    }
    if cmd not in value_flags:
        return False
    switches = {"--quiet", "-q", "--verbose", "-v", "--offline"}
    i = 0
    while i < len(args):
        flag, equal, value = args[i].partition("=")
        if flag in value_flags[cmd]:
            if not equal:
                i += 1
                if i >= len(args):
                    return False
                value = args[i]
            if not value:
                return False
        elif flag not in switches or equal:
            if args[i] != "run":
                return False
            if cmd == "uv":
                # uv run can download scripts or add requirements. Only exempt
                # a direct local command; do not guess through run options.
                operand = args[i + 1] if i + 1 < len(args) else ""
                return (
                    bool(operand)
                    and not operand.startswith("-")
                    and "://" not in operand
                )
            return True
        i += 1
    return False


def _mentions_launcher(text: str) -> bool:
    # Command-like words only (each token's basename), so /srv/uv/x.js and
    # --cache=docker never count, while C:\\...\\npx.cmd and {npx,...} do.
    words = re.split(r"[\s{},;&|()`\"']+", text.lower())
    names = (re.split(r"[\\/]", w)[-1] for w in words if "=" not in w)
    return any(re.sub(r"\.(exe|cmd|bat)$", "", n) in _LAUNCHERS for n in names)


def _script_reason(
    script: str, depth: int, tokens: Sequence[str] | None = None
) -> str | None:
    """Unwrap a plain one-command script (sh -c / cmd /c); never guess past syntax."""
    if tokens is None:
        try:
            tokens = shlex.split(script)
        except ValueError:
            tokens = []
    if not tokens or _SHELL_META.search(script):
        return _WRAPPED if _mentions_launcher(script) else None
    # `exec npx ...`, `command npx ...` and `X=1 npx ...` run the next word.
    while tokens and (
        tokens[0] in {"exec", "command"}
        or re.match(r"[A-Za-z_][A-Za-z0-9_]*=", tokens[0])
    ):
        tokens = tokens[1:]
    if not tokens or tokens[0].startswith("-"):
        # exec -a NAME, command -p, ...: don't guess the command.
        return _WRAPPED if _mentions_launcher(script) else None
    return _reason(tokens[0], tokens[1:], depth + 1)


def _env_reason(args: Sequence[str], depth: int) -> str | None:
    i = 0
    while i < len(args):
        token = args[i]
        if token in {"-i", "-", "--ignore-environment"}:
            i += 1
        elif token in {"-u", "--unset"}:
            i += 2
        elif token.startswith("--unset="):
            i += 1
        elif re.match(r"[A-Za-z_][A-Za-z0-9_]*=", token):
            i += 1
        elif token.startswith("-"):
            # -S/--split-string, -C/--chdir etc.: don't guess the command.
            return _WRAPPED if _mentions_launcher(" ".join(args)) else None
        else:
            return _reason(token, args[i + 1 :], depth + 1)
    return None


def _deno_reason(args: Sequence[str]) -> str | None:
    if args[:1] == ["task"]:
        return None  # project-local task, like npm run
    if args[:1] != ["run"]:
        return _UNSUPPORTED
    i = 1
    while i < len(args):
        token = args[i]
        if not token.startswith("-"):
            break
        flag, equal, _ = token.partition("=")
        if flag in _DENO_VALUES and not equal:
            i += 1
        elif not (
            equal
            or flag in _DENO_VALUES
            or flag.startswith(("--allow-", "--deny-", "--unstable", "--no-"))
            or flag in {"-A", "-q", "--quiet", "-r", "--reload", "--cached-only"}
        ):
            return _UNSUPPORTED
        i += 1
    if i >= len(args):
        return _UNSUPPORTED
    spec = args[i]
    if spec.startswith(("npm:", "jsr:")):
        # Drop a module subpath: npm:pkg@1.2.3/server.js pins pkg@1.2.3.
        package = re.match(r"(?:@[^/@]+/)?[^/@]+(?:@[^/]+)?", spec[4:].lstrip("/"))
        return _npm_reason(package[0]) if package else _UNSUPPORTED
    if "://" in spec:
        return "package URL immutability is not verified"
    return None  # local script


def _reason(command: str, args: Sequence[str], depth: int = 0) -> str | None:
    # Split on both separators: Windows configs are checked on POSIX hosts too.
    base = re.split(r"[\\/]", command)[-1]
    cmd = re.sub(r"\.(exe|cmd|bat)$", "", base.lower())
    if depth > 3:
        return _WRAPPED
    if isinstance(args, str) or not isinstance(args, Sequence):
        # Hand-edited TOML can set args to a scalar/table, not a string array.
        return _UNSUPPORTED if cmd in _LAUNCHERS else None
    if any(not isinstance(arg, str) for arg in args):
        # Hand-edited TOML can nest lists; never crash the whole MCP category.
        return _UNSUPPORTED if cmd in _LAUNCHERS else None
    if cmd == "cmd":
        i = 0
        # Skip switches such as /d /q /s /e:on before /c or /k.
        while (
            i < len(args)
            and args[i].startswith("/")
            and args[i].lower() not in {"/c", "/k"}
        ):
            i += 1
        if i >= len(args) or args[i].lower() not in {"/c", "/k"}:
            return _WRAPPED if _mentions_launcher(" ".join(args)) else None
        rest = args[i + 1 :]
        # A single quoted string, or tokens already split by the config.
        # cmd doesn't treat backslashes as escapes, so don't POSIX-split paths.
        try:
            tokens = (
                [t.strip('"') for t in shlex.split(rest[0], posix=False)]
                if len(rest) == 1
                else rest
            )
            if len(tokens) == 1 and " " in tokens[0]:
                # cmd /s /c "npx -y pkg" drops the outer quotes and runs the inside.
                tokens = [t.strip('"') for t in shlex.split(tokens[0], posix=False)]
        except ValueError:
            tokens = []
        return _script_reason(" ".join(rest), depth, tokens)
    if cmd in _SHELLS:
        i = 0
        while i < len(args) and args[i].startswith(("-", "+")) and args[i] != "-":
            i += 1
        opts = args[:i]
        if any(not re.fullmatch(r"-[a-np-z]+", o) for o in opts):
            # -o/+O/--rcfile consume a value, so the option scan cannot tell
            # where a later -c or the script is: don't guess.
            return _WRAPPED if _mentions_launcher(" ".join(args)) else None
        if any("c" in o for o in opts):
            if i >= len(args):
                return None
            reason = _script_reason(args[i], depth)
            if reason is None and _mentions_launcher(" ".join(args[i + 1 :])):
                # Positional args reach the script as "$@" and can name the launcher.
                return _WRAPPED
            return reason
    if cmd == "env":
        return _env_reason(args, depth)
    if cmd == "deno":
        return _deno_reason(args)
    if _local_project_run(cmd, args):
        return None
    if cmd == "npx":
        return _package_reason(
            args, _npm_reason, _NPX_VALUES, _NPX_SWITCHES, {"-p", "--package"}
        )
    if cmd == "pnpm" and args[:1] == ["dlx"]:
        return _package_reason(
            args[1:], _npm_reason, set(), {"--silent"}, {"--package"}
        )
    if cmd == "uvx" or (cmd == "uv" and args[:2] == ["tool", "run"]):
        return _package_reason(
            args[2:] if cmd == "uv" else args,
            _py_reason,
            _UVX_VALUES,
            _UVX_SWITCHES,
            {"--from"},
            {"--with", "-w"},
            _UVX_FILES,
        )
    if cmd == "pipx" and args[:1] == ["run"]:
        return _package_reason(
            args[1:],
            _py_reason,
            {"--python", "--index-url"},
            {"--no-cache", "--verbose", "--quiet"},
            {"--spec"},
        )
    if cmd in {"docker", "podman", "nerdctl"}:
        return _docker_reason(args)
    if cmd in _LAUNCHERS:
        return _UNSUPPORTED
    if (depth > 0 or cmd in _PREFIX_WRAPPERS) and _mentions_launcher(" ".join(args)):
        # An unrecognized wrapper (timeout, nohup, ...) around a launcher.
        return _WRAPPED
    return None


def unpinned_reason(server: MCPServerConfig) -> str | None:
    """Return a credential-safe warning, or None for supported pins/non-launchers.

    No subprocesses, filesystem reads, network requests or MCP starts occur.
    Unsupported syntax for recognized launchers is explicitly unverified.
    Common wrappers (cmd /c, sh -c, env) are unwrapped when they hold one plain
    command; anything more complex that mentions a launcher is unverified.
    """
    if server.is_http or not server.command:
        return None
    return _reason(server.command, server.args)
