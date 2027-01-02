"""Pure policy helpers for completion-time test verification."""

from __future__ import annotations

import configparser
import contextlib
import hashlib
import json
import logging
import os
import re
import shlex
import shutil
import stat
import sys
import tempfile
from collections import ChainMap
from dataclasses import dataclass, field, replace
from itertools import islice, product
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from ..tools.base import ToolUse

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

logger = logging.getLogger(__name__)

_DOCUMENTATION_SUFFIXES = frozenset({".md", ".mdx", ".rst"})
_FIRST_CLASS_WRITERS = frozenset(
    {"save", "append", "patch", "patch_many", "morph", "hashline_edit"}
)
_PATH_KEYS = ("path", "file", "paths", "files")
_SHELL_FAMILY = frozenset({"shell", "tmux", "ipython"})

# A command that only validates/builds the workspace is not evidence that the
# assistant authored source. Match only at command boundaries so an opaque script
# such as ``python generate.py`` stays conservative and arms verification.
_NON_AUTHORING_COMMAND = re.compile(
    r"^\s*(?:"
    r"(?:uv\s+run\s+)?pytest\b|tox\b|npm\s+(?:test|run\s+(?:test|build|lint|typecheck))\b|"
    r"cargo\s+(?:test|build|check|clippy)\b|make\s+(?:test|build|check|lint|typecheck)\b|"
    r"ruff\b|mypy\b|pyright\b|pre-commit\b|prek\b"
    r")(?:\s|$)"
)
_READ_ONLY_COMMAND = re.compile(
    r"^\s*(?:ls\b|pwd\b|head\b|tail\b|rg\b|grep\b|find\b|"
    r"cat\b(?![^\n;&|]*(?:>>?|1>|2>|&>))|"
    r"git\s+(?:status|log|diff|show|grep|rev-parse|branch)\b)"
)
_SHELL_WRITE_SIGNAL = re.compile(
    r"(?:^|\s)(?:>>?|1>|2>|&>)\s*\S|"
    r"\b(?:tee|touch|mkdir|rmdir|rm|mv|cp|ln|chmod|chown)\b|"
    r"\b(?:sed\s+[^|]*-i|perl\s+[^|]*-p?i)\b|"
    r"\bgit\s+(?:apply|restore|checkout|clean|reset|pull|merge|rebase|stash\s+pop)\b|"
    r"\b(?:write_text|write_bytes|open\s*\([^)]*['\"](?:w|a|x))\b|"
    r"\b(?:python|python3|bash|sh|node|deno)\s+\S+"
)
_MAKE_TEST_TARGET = re.compile(r"(?m)^test\s*(?::|::)")
_NPM_ENV_KEY = re.compile(r"[^A-Za-z0-9]+")
# The placeholder `npm init` writes; running it verifies nothing and always fails.
_NPM_INIT_TEST_STUB = re.compile(
    r"""^\s*echo\s+(["']?)Error: no test specified\1\s*&&\s*exit\s+1\s*$"""
)
# Only the top-level make ("make: ..."), not a recursive one ("make[1]: ..."):
# a sub-make's up-to-date target says nothing about the outer test recipe.
_MAKE_NOTHING_DONE = re.compile(
    r"(?m)^\S*make: (?:Nothing to be done for [`'\"]?test\b"
    r"|[`'\"]test['\"]? is up to date)"
)


@dataclass(frozen=True)
class VerificationCommand:
    """A repository-controlled command inferred from conventional manifests."""

    argv: tuple[str, ...]
    display: str
    reason: str
    source_fingerprints: tuple[tuple[Path, str], ...]
    trust: Literal["repository_controlled"] = "repository_controlled"
    preview: str | None = None
    source_blobs: tuple[tuple[Path, bytes], ...] = ()


@dataclass
class ApprovedBind:
    """In-memory side effects of binding a run to approved manifest bytes.

    Cleanup must use this object, never files the child process can rewrite.
    """

    extra_cleanup: list[Path] = field(default_factory=list)
    swapped_live: Path | None = None
    swapped_backup: bytes | None = None
    swapped_missing: bool = False
    swapped_approved: bytes | None = None


def _payload(tool_use: ToolUse) -> str:
    if tool_use.content:
        return tool_use.content
    kwargs = tool_use.kwargs or {}
    key = "code" if tool_use.tool == "ipython" else "command"
    value = kwargs.get(key)
    return value if isinstance(value, str) else ""


def _target_paths(tool_use: ToolUse) -> tuple[Path, ...]:
    if tool_use.tool == "patch_many":
        # Several files, in any of three input shapes: let the tool parse them.
        from ..tools.patch_many import get_patch_many_targets  # fmt: skip

        return tuple(path for path, _ in get_patch_many_targets(tool_use) or [])
    values: list[str] = []
    if tool_use.kwargs:
        for key in _PATH_KEYS:
            value = tool_use.kwargs.get(key)
            if isinstance(value, str):
                values.extend(value.replace(",", "\n").splitlines())
    if not values and tool_use.args:
        values.append(tool_use.args[0])
    return tuple(Path(value.strip()) for value in values if value.strip())


def _patch_paths(tool_use: ToolUse) -> tuple[Path, ...]:
    payload = _payload(tool_use)
    markers = re.findall(r"^=== PATH:\s*(.+?)\s*===\s*$", payload, re.MULTILINE)
    return tuple(Path(marker) for marker in markers)


def classify_authoring_tool_use(tool_use: ToolUse) -> bool:
    """Return whether a tool call conservatively indicates authored workspace state."""
    if tool_use.tool in _FIRST_CLASS_WRITERS:
        paths = _target_paths(tool_use)
        if not paths and tool_use.tool == "patch":
            paths = _patch_paths(tool_use)
        return not paths or any(
            path.suffix.lower() not in _DOCUMENTATION_SUFFIXES for path in paths
        )
    if tool_use.tool not in _SHELL_FAMILY:
        return False

    payload = _payload(tool_use).strip()
    if not payload:
        return False
    if tool_use.tool == "tmux" and "send-keys" in payload:
        quoted = re.search(r"send-keys\s+(['\"])(.*?)\1", payload)
        payload = quoted.group(2) if quoted else payload
    return _payload_has_authoring_statement(payload)


def _split_shell_statements(payload: str) -> list[str]:
    """Split a payload on unquoted separators, keeping heredoc bodies intact."""
    statements: list[str] = []
    buf: list[str] = []
    i = 0
    n = len(payload)
    quote: str | None = None
    heredoc_delim: str | None = None
    heredoc_pending: str | None = None

    def flush() -> None:
        statements.append("".join(buf))
        buf.clear()

    while i < n:
        ch = payload[i]
        if heredoc_delim is not None:
            line_end = payload.find("\n", i)
            line = payload[i:] if line_end == -1 else payload[i:line_end]
            buf.append(payload[i:] if line_end == -1 else payload[i : line_end + 1])
            if line.strip() == heredoc_delim:
                heredoc_delim = None
            if line_end == -1:
                break
            i = line_end + 1
            continue
        if quote is not None:
            buf.append(ch)
            if ch == "\\" and quote != "'" and i + 1 < n:
                buf.append(payload[i + 1])
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in "'\"":
            quote = ch
            buf.append(ch)
            i += 1
            continue
        if ch == "#" and (not buf or buf[-1] in " \t\n;&|"):
            while i < n and payload[i] != "\n":
                i += 1
            continue
        if payload.startswith("<<", i) and not payload.startswith("<<<", i):
            buf.append("<<")
            i += 2
            if i < n and payload[i] == "-":
                buf.append("-")
                i += 1
            while i < n and payload[i] in " \t":
                buf.append(payload[i])
                i += 1
            delim: list[str] = []
            if i < n and payload[i] in "'\"":
                q = payload[i]
                buf.append(q)
                i += 1
                while i < n and payload[i] != q:
                    delim.append(payload[i])
                    buf.append(payload[i])
                    i += 1
                if i < n:
                    buf.append(payload[i])
                    i += 1
            else:
                while i < n and payload[i] not in " \t\n;&|<>":
                    delim.append(payload[i])
                    buf.append(payload[i])
                    i += 1
            heredoc_pending = "".join(delim) or None
            continue
        if ch == "\n" and heredoc_pending is not None:
            buf.append(ch)
            heredoc_delim = heredoc_pending
            heredoc_pending = None
            i += 1
            continue
        if payload.startswith("&&", i) or payload.startswith("||", i):
            flush()
            i += 2
            continue
        if ch in ";\n" or (ch == "|" and (i + 1 >= n or payload[i + 1] != "|")):
            flush()
            i += 1
            continue
        buf.append(ch)
        i += 1
    flush()
    return statements


def _mask_inert_shell_text(statement: str) -> str:
    """Blank quoted strings and heredoc bodies so write-signal matches stay real."""
    chars = list(statement)
    i = 0
    n = len(statement)
    quote: str | None = None
    while i < n:
        ch = statement[i]
        if quote is not None:
            chars[i] = " "
            if ch == "\\" and quote != "'" and i + 1 < n:
                chars[i + 1] = " "
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in "'\"":
            chars[i] = " "
            quote = ch
            i += 1
            continue
        if statement.startswith("<<", i) and not statement.startswith("<<<", i):
            i += 2
            if i < n and statement[i] == "-":
                i += 1
            while i < n and statement[i] in " \t":
                i += 1
            delim: list[str] = []
            if i < n and statement[i] in "'\"":
                q = statement[i]
                i += 1
                while i < n and statement[i] != q:
                    delim.append(statement[i])
                    i += 1
                if i < n:
                    i += 1
            else:
                while i < n and statement[i] not in " \t\n;&|<>":
                    delim.append(statement[i])
                    i += 1
            newline = statement.find("\n", i)
            if newline == -1 or not delim:
                break
            i = newline + 1
            token = "".join(delim)
            while i < n:
                line_end = statement.find("\n", i)
                line = statement[i:] if line_end == -1 else statement[i:line_end]
                end = n if line_end == -1 else line_end
                if line.strip() == token:
                    i = n if line_end == -1 else line_end + 1
                    break
                for j in range(i, end):
                    chars[j] = " "
                if line_end == -1:
                    break
                i = line_end + 1
            continue
        i += 1
    return "".join(chars)


def _payload_has_authoring_statement(payload: str) -> bool:
    """Return whether any compound-command statement mutates workspace state."""
    for statement in _split_shell_statements(payload):
        statement = statement.strip()
        if not statement:
            continue
        active = _mask_inert_shell_text(statement)
        if _NON_AUTHORING_COMMAND.match(statement) or _READ_ONLY_COMMAND.match(
            statement
        ):
            continue
        if _SHELL_WRITE_SIGNAL.search(active):
            return True
    return False


def episode_has_authoring_mutation(messages: Sequence[object]) -> bool:
    """Scan the current user episode for a code-authoring tool call."""
    last_real_user = 0
    for index, message in enumerate(messages):
        role = getattr(message, "role", None)
        content = getattr(message, "content", "") or ""
        if role == "user" and "No tool call detected in last message" not in content:
            last_real_user = index
    for message in messages[last_real_user + 1 :]:
        if getattr(message, "role", None) != "assistant":
            continue
        content = getattr(message, "content", "") or ""
        if any(
            classify_authoring_tool_use(use)
            for use in ToolUse.iter_from_content(content)
        ):
            return True
    return False


def _read_regular(path: Path) -> bytes:
    """Read ``path`` only if it is a regular file, without blocking on open.

    A manifest or include swapped for a FIFO after discovery would otherwise
    make ``read_bytes`` wait forever, before the verifier's timeout applies.
    """
    nonblock = getattr(os, "O_NONBLOCK", 0)
    # O_BINARY keeps the descriptor in binary mode on Windows; without it the
    # CRT translates CRLF, so the bytes read here differ from read_bytes() and
    # the fingerprint no longer matches what make/verification reads.
    binary = getattr(os, "O_BINARY", 0)
    fd = os.open(path, os.O_RDONLY | nonblock | binary)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(f"not a regular file: {path}")
        if nonblock:
            os.set_blocking(fd, True)
        with os.fdopen(fd, "rb", closefd=False) as fh:
            return fh.read()
    finally:
        os.close(fd)


class UnsafeManifestError(RuntimeError):
    """The live manifest cannot safely take, or hand back, the approved bytes."""


def _is_missing_or_regular(path: Path) -> bool:
    """Return False if ``path`` is absent, True if it is a plain regular file.

    ``lstat`` so that a symlink is judged as itself: writing through one would
    put the approved bytes into its target, which may be outside the workspace.
    """
    try:
        mode = os.lstat(path).st_mode
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(mode):
        raise OSError(f"not a regular file: {path}")
    return True


def _write_regular(path: Path, data: bytes, *, create: bool) -> None:
    """Write a regular file without following a symlink or blocking on a FIFO.

    ``create`` demands that nothing exists at ``path``. The checks apply to the
    opened descriptor too, so a replacement made after ``lstat`` is refused.
    """
    flags = os.O_WRONLY
    for optional in ("O_NOFOLLOW", "O_NONBLOCK", "O_BINARY"):
        flags |= getattr(os, optional, 0)
    if create:
        flags |= os.O_CREAT | os.O_EXCL
    fd = os.open(path, flags, 0o666)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(f"not a regular file: {path}")
        os.ftruncate(fd, 0)
        with os.fdopen(fd, "wb", closefd=False) as fh:
            fh.write(data)
    finally:
        os.close(fd)


def fingerprints_match(command: VerificationCommand) -> bool:
    """Return whether manifests still match the command approved by the operator."""
    for path, expected in command.source_fingerprints:
        try:
            actual = hashlib.sha256(_read_regular(path)).hexdigest()
        except OSError:
            return False
        if actual != expected:
            return False
    return True


def _command(
    argv: tuple[str, ...],
    reason: str,
    source: Path,
    preview: str | None = None,
    extra_blobs: tuple[tuple[Path, bytes], ...] = (),
    data: bytes | None = None,
) -> VerificationCommand | None:
    """Build a command bound to ``source`` bytes.

    ``data`` is the ``source`` content already parsed by discovery, if any.
    ``extra_blobs`` are files the runner reads live (e.g. make includes), as
    the bytes discovery parsed: they are fingerprinted, not snapshotted, so an
    edit after approval is caught by ``unsnapshotted_sources_match``.
    """
    try:
        if data is None:
            data = _read_regular(source)
    except OSError:
        return None
    fingerprints = [
        (path, hashlib.sha256(blob).hexdigest())
        for path, blob in ((source, data), *extra_blobs)
    ]
    return VerificationCommand(
        argv=argv,
        display=shlex.join(argv),
        reason=reason,
        source_fingerprints=tuple(fingerprints),
        preview=preview,
        source_blobs=((source, data),),
    )


def _toml_value(text: str, *path: str) -> object | None:
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return None
    current: object = data
    for key in path:
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    return current


def _ini_sections(text: str) -> set[str]:
    parser = configparser.RawConfigParser(interpolation=None)
    try:
        parser.read_string(text)
    except configparser.Error:
        return set()
    return set(parser.sections())


def _ini_has_section(text: str, *names: str) -> bool:
    sections = {section.lower() for section in _ini_sections(text)}
    wanted = {name.lower() for name in names}
    return bool(sections & wanted)


def _pytest_config(workspace: Path) -> Path | None:
    for name in ("pytest.ini", "pyproject.toml", "setup.cfg", "tox.ini"):
        path = workspace / name
        if not path.is_file():
            continue
        try:
            text = path.read_text(errors="replace", encoding="utf-8")
        except OSError:
            continue
        if name == "pytest.ini":
            return path
        if name == "pyproject.toml" and _toml_value(text, "tool", "pytest") is not None:
            return path
        if name == "setup.cfg" and _ini_has_section(text, "pytest", "tool:pytest"):
            return path
        if name == "tox.ini" and _ini_has_section(text, "pytest"):
            return path
    return None


_TOX_SECTION_REF = re.compile(r"\{\[([^\[\]{}\n]+)\]([\w.-]+)(?::([^{}\n]*))?\}")
_TOX_COMMAND_KEYS = ("commands", "commands_pre", "commands_post")


def _resolve_tox_envlist(
    parser: configparser.RawConfigParser, envlist: str
) -> str | None:
    """Expand static tox section references without consulting the environment."""
    # Bound both cyclic references and amplification by repeated references.
    for _ in range(128):
        match = _TOX_SECTION_REF.search(envlist)
        if match is None:
            return envlist
        section, option, fallback = match.groups()
        value = parser.get(section, option, fallback=fallback)
        if value is None or len(envlist) - len(match[0]) + len(value) > 65_536:
            return None
        envlist = envlist[: match.start()] + value + envlist[match.end() :]
    return None


def _tox_env_names(envlist: str) -> Iterator[str]:
    """Read literal env names and simple brace matrices from an INI env list."""
    for entry in re.finditer(r"(?:[^,{}\n]+|\{[^{}\n]+\})+", envlist):
        parts = re.split(r"\{([^{}]+)\}", entry[0].strip())
        choices = [part.split(",") for part in parts]
        for variant in product(*choices):
            yield "".join(part.strip() for part in variant)


def _tox_ini_has_commands(text: str, core_section: str = "tox") -> bool:
    parser = configparser.RawConfigParser(inline_comment_prefixes=("#",))
    try:
        parser.read_string(text)
    except configparser.Error:
        return False
    if core_section == "tox:tox" and not parser.has_section(core_section):
        return False

    envlist = _resolve_tox_envlist(
        parser,
        parser.get(
            core_section,
            "env_list",
            fallback=parser.get(core_section, "envlist", fallback=""),
        ),
    )
    if envlist is None:
        return False
    # Bare tox runs the default env list (or py), not additional named envs.
    # Bound expansion so discovery remains cheap even for large brace matrices.
    envs = islice(_tox_env_names(envlist if envlist.strip(", \n\t") else "py"), 1024)
    # Inspect static INI values; tox resolves environment substitutions and factors at runtime.
    for env in envs:
        if not re.fullmatch(r"[\w.-]+", env):
            continue
        section = f"testenv:{env}"
        bases = parser.get(section, "base", fallback="testenv")
        sections = [section]
        for name in bases.split("\n" if "\n" in bases else ","):
            if name := name.strip():
                sections.extend((name, f"testenv:{name}"))
        settings = ChainMap(
            *(parser[s] for s in sections if parser.has_section(s)),
            parser[parser.default_section],
        )
        if any(settings.get(key, "").strip() for key in _TOX_COMMAND_KEYS):
            return True
    return False


def _tox_toml_has_commands(text: str) -> bool:
    config = _toml_value(text, "tool", "tox")
    if not isinstance(config, dict):
        return False
    # Since tox 4.41, native configuration takes precedence over legacy_tox_ini.
    if config.keys() == {"legacy_tox_ini"}:
        legacy = config["legacy_tox_ini"]
        return isinstance(legacy, str) and _tox_ini_has_commands(legacy)

    env_list = config.get("env_list", config.get("envlist", []))
    envs = config.get("env", {})
    if not isinstance(env_list, list) or not isinstance(envs, dict):
        return False
    for name in env_list or ["py"]:
        if not isinstance(name, str) or not name:
            continue
        env = envs.get(name, {})
        if not isinstance(env, dict):
            continue
        bases = env.get("base", ["env_run_base"])
        if not isinstance(bases, list) or not all(isinstance(b, str) for b in bases):
            continue
        sections = [env]
        for base in bases:
            candidates = (config.get(base.removeprefix("tool.tox.")), envs.get(base))
            sections.extend(
                section for section in candidates if isinstance(section, dict)
            )
        settings = ChainMap(*sections)
        for key in _TOX_COMMAND_KEYS:
            commands = settings.get(key)
            if isinstance(commands, list) and any(
                isinstance(argv, list)
                and argv
                and isinstance(argv[0], str)
                and argv[0].strip()
                for argv in commands
            ):
                return True
    return False


def _has_tox_config(name: str, text: str) -> bool:
    if name == "pyproject.toml":
        return _tox_toml_has_commands(text)
    return _tox_ini_has_commands(text, "tox:tox" if name == "setup.cfg" else "tox")


def unsnapshotted_sources_match(command: VerificationCommand) -> bool:
    """Return whether approved files outside the snapshot are unchanged.

    A snapshot binds only ``source_blobs``; anything else the runner reads
    from the workspace must still match its approved fingerprint.
    """
    # Drop exactly one fingerprint per snapshotted path: the source bytes are
    # run from the snapshot, so the workspace copy may change. A path that is
    # *also* read live (a makefile including itself) keeps its second binding.
    remaining = list(command.source_fingerprints)
    for path, _ in command.source_blobs:
        for index, (candidate, _fp) in enumerate(remaining):
            if candidate == path:
                del remaining[index]
                break
    return fingerprints_match(replace(command, source_fingerprints=tuple(remaining)))


def uses_approved_snapshot(command: VerificationCommand) -> bool:
    """Return whether execution can bind to approved manifest bytes."""
    return bool(command.source_blobs)


def _sh_single_quote(value: str) -> str:
    return "'" + value.replace("'", "'\\''") + "'"


def _cmd_set(name: str, value: str) -> str:
    escaped = value.replace("%", "%%").replace('"', '""')
    return f'set "{name}={escaped}"'


def _flatten_npm_package_env(data: dict) -> dict[str, str]:
    env: dict[str, str] = {}

    def walk(prefix: str, value: object) -> None:
        if value is None:
            return
        if isinstance(value, dict):
            for key, inner in value.items():
                safe = _NPM_ENV_KEY.sub("_", str(key)).strip("_")
                if not safe:
                    continue
                walk(f"{prefix}_{safe}", inner)
        elif isinstance(value, list):
            for index, inner in enumerate(value):
                walk(f"{prefix}_{index}", inner)
        elif isinstance(value, bool):
            env[prefix] = "true" if value else "false"
        else:
            env[prefix] = str(value)

    walk("npm_package", data)
    return env


def _npm_lifecycle_events(blob: bytes) -> tuple[dict, list[tuple[str, str]]] | None:
    try:
        data = json.loads(blob)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    scripts = data.get("scripts")
    if not isinstance(scripts, dict) or not isinstance(scripts.get("test"), str):
        return None
    events = [
        (name, scripts[name])
        for name in ("pretest", "test", "posttest")
        if isinstance(scripts.get(name), str)
    ]
    return data, events


def npm_lifecycle_script(blob: bytes) -> str | None:
    """Rebuild npm's pretest/test/posttest sequence from approved package.json bytes.

    Each lifecycle event runs in its own ``sh -c`` process with npm's
    ``INIT_CWD``, ``npm_lifecycle_event``, ``npm_lifecycle_script``, and
    flattened ``npm_package_*`` environment, matching ``npm test`` isolation.
    """
    parsed = _npm_lifecycle_events(blob)
    if parsed is None:
        return None
    data, events = parsed
    lines = [
        "set -e",
        'export PATH="$PWD/node_modules/.bin:$PATH"',
        'export INIT_CWD="${INIT_CWD:-$PWD}"',
    ]
    for key, value in _flatten_npm_package_env(data).items():
        lines.append(f"export {key}={_sh_single_quote(value)}")
    for event, script in events:
        lines.append(f"export npm_lifecycle_event={_sh_single_quote(event)}")
        lines.append(f"export npm_lifecycle_script={_sh_single_quote(script)}")
        lines.append(f"sh -c {_sh_single_quote(script)}")
    return "\n".join(lines) + "\n"


def _workspace_side_file(
    snapshot_dir: Path, workspace: Path | None, blob: bytes, suffix: str
) -> Path:
    """Write approved bytes under the workspace so toxinidir stays the project root."""
    archived = snapshot_dir / f"manifest{suffix}"
    archived.write_bytes(blob)
    root = workspace if workspace is not None else snapshot_dir
    fd, path = tempfile.mkstemp(prefix=".gptme-verify-", suffix=suffix, dir=root)
    os.close(fd)
    bound = Path(path)
    bound.write_bytes(blob)
    return bound


def _swap_workspace_manifest(
    workspace: Path | None, source: Path, blob: bytes
) -> tuple[Path, bytes | None, bool]:
    """Point a live-path runner at approved bytes for the duration of the run.

    Cargo requires the filename ``Cargo.toml`` and uses that file's parent as
    the package root, and tox only reads ``[tool.tox]`` from a file named
    ``pyproject.toml``, so a side-file snapshot cannot be used for either.
    """
    live = (workspace / source.name) if workspace is not None else source
    try:
        exists = _is_missing_or_regular(live)
        backup = _read_regular(live) if exists else None
        _write_regular(live, blob, create=not exists)
    except OSError as exc:
        raise UnsafeManifestError(
            f"cannot apply the approved manifest to {live}: {exc}"
        ) from exc
    return live, backup, not exists


def restore_approved_snapshots(bind: ApprovedBind) -> None:
    """Undo workspace side-effects using in-memory bind metadata only."""
    live = bind.swapped_live
    if live is not None:
        try:
            current = _read_regular(live) if _is_missing_or_regular(live) else None
        except OSError as exc:
            logger.warning("Not restoring %s after verification: %s", live, exc)
            current = None
        if current is not None and current == bind.swapped_approved:
            if bind.swapped_missing:
                with contextlib.suppress(OSError):
                    live.unlink()
            elif bind.swapped_backup is not None:
                try:
                    _write_regular(live, bind.swapped_backup, create=False)
                except OSError as exc:
                    logger.warning("Could not restore %s: %s", live, exc)
    for extra in bind.extra_cleanup:
        with contextlib.suppress(OSError):
            extra.unlink()


def _ini_section(name: str, opts: dict) -> bytes:
    lines = [f"[{name}]"]
    for key, value in opts.items():
        if isinstance(value, dict):
            continue
        if isinstance(value, list):
            rendered = "\n    ".join(str(item) for item in value)
            lines.append(f"{key} =\n    {rendered}")
        elif isinstance(value, bool):
            lines.append(f"{key} = {'true' if value else 'false'}")
        else:
            lines.append(f"{key} = {value}")
    return ("\n".join(lines) + "\n").encode()


def _pytest_ini_from_blob(name: str, blob: bytes) -> bytes:
    if name == "pytest.ini":
        return blob
    text = blob.decode("utf-8", errors="replace")
    if name == "pyproject.toml":
        try:
            data = tomllib.loads(text)
        except tomllib.TOMLDecodeError:
            return b"[pytest]\n"
        tool = data.get("tool") if isinstance(data, dict) else None
        pytest_tbl = tool.get("pytest") if isinstance(tool, dict) else None
        if not isinstance(pytest_tbl, dict):
            return b"[pytest]\n"
        opts = pytest_tbl.get("ini_options", pytest_tbl)
        if not isinstance(opts, dict):
            return b"[pytest]\n"
        return _ini_section("pytest", opts)
    parser = configparser.RawConfigParser(interpolation=None)
    try:
        parser.read_string(text)
    except configparser.Error:
        return b"[pytest]\n"
    for section in ("pytest", "tool:pytest"):
        if parser.has_section(section):
            return _ini_section("pytest", dict(parser.items(section)))
    return b"[pytest]\n"


def _npm_snapshot_argv(snapshot_dir: Path, blob: bytes) -> tuple[str, ...] | None:
    parsed = _npm_lifecycle_events(blob)
    if parsed is None:
        return None
    data, events = parsed
    if os.name == "nt":
        wrapper = snapshot_dir / "npm-test.cmd"
        lines = [
            "@echo off",
            "setlocal EnableExtensions",
            'set "PATH=%CD%\\node_modules\\.bin;%PATH%"',
            'if not defined INIT_CWD set "INIT_CWD=%CD%"',
        ]
        for key, value in _flatten_npm_package_env(data).items():
            lines.append(_cmd_set(key, value))
        for event, script in events:
            fragment = snapshot_dir / f"npm-{event}.cmd"
            fragment.write_text(script + "\r\n", encoding="utf-8")
            lines.append(_cmd_set("npm_lifecycle_event", event))
            lines.append(_cmd_set("npm_lifecycle_script", script))
            lines.append(f'cmd /d /s /c "{fragment}"')
            lines.append("if errorlevel 1 exit /b 1")
        wrapper.write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")
        comspec = os.environ.get("COMSPEC", "cmd.exe")
        return (comspec, "/d", "/s", "/c", str(wrapper))
    wrapper = snapshot_dir / "npm-test.sh"
    body = npm_lifecycle_script(blob)
    if body is None:
        return None
    wrapper.write_text(body, encoding="utf-8")
    wrapper.chmod(0o700)
    sh = shutil.which("sh") or "/bin/sh"
    return (sh, str(wrapper))


def approved_execution_argv(
    command: VerificationCommand, snapshot_dir: Path, workspace: Path | None
) -> tuple[tuple[str, ...], ApprovedBind]:
    """Return argv plus in-memory bind metadata for the approved snapshot."""
    bind = ApprovedBind()
    if not command.source_blobs:
        return command.argv, bind
    source, blob = command.source_blobs[0]
    name = source.name
    snap = snapshot_dir / name
    snap.write_bytes(blob)
    root = str(workspace) if workspace is not None else "."
    if name in {"Makefile", "makefile", "GNUmakefile"}:
        return ("make", "-f", str(snap), "test"), bind
    if name == "package.json":
        argv = _npm_snapshot_argv(snapshot_dir, blob)
        return (command.argv if argv is None else argv), bind
    if "pytest" in command.argv:
        ini_path = snapshot_dir / "pytest.ini"
        ini_path.write_bytes(_pytest_ini_from_blob(name, blob))
        parts = list(command.argv)
        try:
            idx = parts.index("pytest")
        except ValueError:
            return command.argv, bind
        return (
            tuple(
                parts[: idx + 1]
                + ["-c", str(ini_path), "--rootdir", root]
                + parts[idx + 1 :]
            ),
            bind,
        )
    is_tox = command.argv[:1] == ("tox",)
    if is_tox and name == "tox.ini":
        # tox.ini's section names are filename-independent, so a renamed copy
        # is safe: tox reads [tox]/[testenv] from any -c target.
        suffix = Path(name).suffix or ".ini"
        bound = _workspace_side_file(snapshot_dir, workspace, blob, suffix)
        bind.extra_cleanup.append(bound)
        return ("tox", "-c", str(bound)), bind
    if is_tox or name == "Cargo.toml":
        # setup.cfg is filename-sensitive too: tox reads [tox:tox] only from a
        # file named setup.cfg, so it must be swapped in place like pyproject.
        live, backup, missing = _swap_workspace_manifest(workspace, source, blob)
        bind.swapped_live = live
        bind.swapped_backup = backup
        bind.swapped_missing = missing
        bind.swapped_approved = blob
        # -c keeps tox from preferring a tox.ini or setup.cfg beside it.
        return (("tox", "-c", str(live)) if is_tox else command.argv), bind
    return command.argv, bind


# Any blanks may precede the directive. A tab-led line is a recipe (and never
# an include) only while a rule is in effect; _make_include_tokens tracks that.
_MAKE_INCLUDE = re.compile(r"[ \t]*(?:-include|sinclude|include)[ \t]+(.+?)\s*")
# Conditionals do not end a rule: make keeps reading its recipe across them.
_MAKE_CONDITIONAL = re.compile(r"[ \t]*(?:ifeq|ifneq|ifdef|ifndef|else|endif)\b")
_MAKE_ENDIF = re.compile(r"[ \t]*endif\b")
# make joins backslash-newline before it strips comments, but only after an
# odd run of backslashes: an even run is literal and ends the line.
_MAKE_CONTINUATION = re.compile(r"(?<!\\)((?:\\\\)*)\\\r?\n[ \t]*")
_MAKE_UNESCAPED_COMMENT = re.compile(r"(?<!\\)#.*")
_MAKE_MAX_FILES = 16


def _is_make_rule(line: str) -> bool:
    """Whether ``line`` starts a rule, after which tab-led lines are recipes.

    A ``:`` without ``=`` before any inline ``;`` recipe. Assignments
    (``:=``, ``=``, ...) end a rule instead, and so does a target-specific
    assignment (``t: V=1``): GNU make 4.3 reads a tab-led ``include`` after
    one as a directive.
    """
    head = line.split(";", 1)[0]
    return ":" in head and "=" not in head


def _make_include_tokens(text: str) -> list[str]:
    """Return the filenames named by ``include`` lines in ``text``.

    Mirrors make's rule context: a tab-led line is a recipe while a rule is in
    effect, and is otherwise parsed as an ordinary line with the tab skipped,
    so a tab-led ``include x.mk`` at the top of a file or after an assignment *is* an
    include. Blank lines, comments and conditionals keep the rule in effect;
    any other line ends it, and a rule line starts one.
    """
    tokens: list[str] = []
    in_rule = False
    for line in _MAKE_CONTINUATION.sub(r"\1 ", text).split("\n"):
        if line.startswith("\t") and in_rule:
            continue  # recipe line
        line = _MAKE_UNESCAPED_COMMENT.sub("", line)
        if not line.strip() or _MAKE_CONDITIONAL.match(line):
            continue
        match = _MAKE_INCLUDE.fullmatch(line)
        if match:
            tokens += match.group(1).replace("\\#", "#").split()
        in_rule = not match and _is_make_rule(line)
    return tokens


def _make_unconditional_text(lines: list[str]) -> str:
    """Drop conditional blocks: without evaluating them, make may skip each."""
    depth = 0
    kept: list[str] = []
    for line in lines:
        if _MAKE_ENDIF.match(line):
            depth -= 1
        elif _MAKE_CONDITIONAL.match(line):
            depth += not line.lstrip().startswith("else")
        elif not depth:
            kept.append(line)
    return "\n".join(kept)


def _scan_makefile(
    workspace: Path, makefile: Path
) -> tuple[Path | None, list[tuple[Path, bytes]]] | None:
    """Read ``makefile`` and every file it includes, as ``make`` would.

    Returns the first file defining ``test`` (or None) and every file read,
    with the exact bytes parsed, so all of them can be fingerprinted. An
    included file defines ``test`` only outside conditional blocks. Include
    paths resolve against the workspace, as they do for ``make`` run there.
    Returns None when an include cannot be accounted for (variable, glob or
    ``~`` path, missing or unreadable file, too many files): make would read
    something discovery could not bind to the approval.
    """
    reads: list[tuple[Path, bytes]] = []
    seen: dict[Path, bytes] = {}
    target: Path | None = None

    def visit(path: Path, unconditional: bool) -> bool:
        nonlocal target
        try:
            # RuntimeError: symlink loop on Python < 3.13.
            key = path.resolve()
        except (OSError, RuntimeError):
            return False
        if key in seen:
            # make reads it again by this path; bind that path too, so a
            # symlink alias retargeted after approval is caught.
            try:
                blob = _read_regular(path)
            except OSError:
                return False
            if blob != seen[key]:
                # Retargeted between resolve() and open(): make would read a
                # file whose includes were never scanned.
                return False
            # The entry point is executed from the approved snapshot, but an
            # include of that same path is read live and needs its own binding.
            if path == makefile or all(path != read for read, _ in reads):
                reads.append((path, blob))
            return True
        if len(seen) >= _MAKE_MAX_FILES:
            return False
        try:
            blob = _read_regular(path)
        except OSError:
            return False
        seen[key] = blob
        reads.append((path, blob))
        text = blob.decode(errors="replace")
        # This scanner assumes tab-prefixed recipes. A different prefix can
        # turn skipped recipe lines into live includes, even in a parent file.
        # Decline conservatively rather than partly interpreting make state.
        if ".RECIPEPREFIX" in text:
            return False
        # Inactive conditional branches can change which rule a later tab-led
        # line belongs to. Without evaluating make expressions, its role is
        # ambiguous; do not silently omit a possible live include.
        lines = _MAKE_CONTINUATION.sub(r"\1 ", text).split("\n")
        # Expansion can erase a colon-bearing line entirely (e.g. $(info x:)),
        # so its raw colon cannot establish recipe context for later includes.
        if any(
            not line.startswith("\t")
            and "$" in line.split(";", 1)[0]
            and _is_make_rule(line)
            for line in lines
        ):
            return False
        if any(_MAKE_CONDITIONAL.match(line) for line in lines) and any(
            line.startswith("\t") and _MAKE_INCLUDE.fullmatch(line) for line in lines
        ):
            return False
        certain = _make_unconditional_text(lines)
        # The entry point keeps the plain text search; an include has to be
        # sure to define the target.
        searched = text if path == makefile else certain if unconditional else ""
        if target is None and _MAKE_TEST_TARGET.search(searched):
            target = path
        certain_tokens = _make_include_tokens(certain)
        for token in _make_include_tokens(text):
            if any(ch in token for ch in "$*?[~"):
                return False
            if not visit(workspace / token, unconditional and token in certain_tokens):
                return False
        return True

    if not visit(makefile, True):
        return None
    return target, reads


def ran_nothing(
    command: VerificationCommand, returncode: int, output: str
) -> str | None:
    """Return why a discovered runner verified nothing, or None if it did.

    Such a run is neither a pass nor a failure: pytest exits 5 when it collects
    no tests, and ``make test`` exits 0 when the target has nothing to do.
    """
    runner = command.argv[2] if command.argv[:2] == ("uv", "run") else command.argv[0]
    if runner == "pytest" and returncode == 5:
        return "pytest collected no tests"
    if runner == "make" and returncode == 0 and _MAKE_NOTHING_DONE.search(output):
        return "make had nothing to do for the test target"
    return None


def discover_verification_command(workspace: Path) -> VerificationCommand | None:
    """Discover one deterministic project-level test command."""
    pytest_config = _pytest_config(workspace)
    if pytest_config is not None:
        argv = (
            ("uv", "run", "pytest", "-x", "-q")
            if shutil.which("uv")
            else ("pytest", "-x", "-q")
        )
        command = _command(
            argv,
            f"{pytest_config.name} contains explicit pytest configuration",
            pytest_config,
        )
        if command is not None:
            return command

    for name in ("tox.ini", "pyproject.toml", "setup.cfg"):
        path = workspace / name
        if not path.is_file():
            continue
        try:
            text = path.read_text(errors="replace", encoding="utf-8")
        except OSError:
            continue
        if _has_tox_config(name, text):
            command = _command(("tox",), f"{name} contains tox configuration", path)
            if command is not None:
                return command

    package = workspace / "package.json"
    if package.is_file():
        try:
            data = json.loads(package.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = None
        scripts = data.get("scripts") if isinstance(data, dict) else None
        if (
            isinstance(scripts, dict)
            and isinstance(scripts.get("test"), str)
            and not _NPM_INIT_TEST_STUB.match(scripts["test"])
        ):
            lifecycle = [
                f"{name}: {scripts[name]}"
                for name in ("pretest", "test", "posttest")
                if isinstance(scripts.get(name), str)
            ]
            command = _command(
                ("npm", "test"),
                "package.json defines an exact test script",
                package,
                preview="npm lifecycle scripts:\n" + "\n".join(lifecycle),
            )
            if command is not None:
                return command

    cargo = workspace / "Cargo.toml"
    if cargo.is_file():
        command = _command(
            ("cargo", "test"), "Cargo.toml defines a Cargo project", cargo
        )
        if command is not None:
            return command

    # GNU make reads only the first existing default makefile; a test target in
    # a shadowed one would advertise a `make test` that fails.
    for name in ("GNUmakefile", "makefile", "Makefile"):
        makefile = workspace / name
        if not makefile.is_file():
            continue
        scan = _scan_makefile(workspace, makefile)
        if scan is None:
            # Discovery could not fully account for this makefile: variables in
            # targets or prerequisites, an include it cannot bind, a custom
            # recipe prefix, or an ambiguous conditional. Failing closed here
            # turns completion verification off for ordinary projects, which is
            # worse than the imperfect binding. Fall back to the plain master
            # behaviour: offer `make test` when the makefile itself declares a
            # test target, and return None only when there is none.
            try:
                raw = _read_regular(makefile)
            except OSError:
                return None
            if _MAKE_TEST_TARGET.search(raw.decode(errors="replace")):
                return _command(
                    ("make", "test"),
                    f"{name} defines a test target",
                    makefile,
                    data=raw,
                )
            return None
        found, reads = scan
        if found is None:
            return None
        reason = f"{name} defines a test target"
        if found != makefile:
            reason = f"{name} includes {found.name}, which defines a test target"
        # make reads includes from the workspace, not the approved snapshot.
        return _command(
            ("make", "test"),
            reason,
            makefile,
            data=reads[0][1],
            extra_blobs=tuple(reads[1:]),
        )
    return None
