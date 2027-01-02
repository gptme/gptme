"""Chat session configuration.

ChatConfig manages per-conversation settings including model selection,
tool configuration, workspace paths, and agent settings.
"""

import copy
import errno
import importlib
import logging
import math
import os
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, get_args

import tomlkit
from tomlkit.exceptions import TOMLKitError
from typing_extensions import Self

if sys.version_info >= (3, 11):
    import tomllib

    _CHAT_CONFIG_LOAD_ERRORS = (
        OSError,
        UnicodeDecodeError,
        tomllib.TOMLDecodeError,
        RecursionError,
    )
else:
    tomllib = None

    _CHAT_CONFIG_LOAD_ERRORS = (
        OSError,
        UnicodeDecodeError,
        TOMLKitError,
        RecursionError,
    )

# from_dict is strict (API boundary); on the read path these mean "this saved value
# is unusable", not "the conversation is unusable".
_CHAT_CONFIG_VALUE_ERRORS = (ValueError, TypeError, RuntimeError, OSError)

from ..context.config import parse_context_budget
from ..util import path_with_tilde
from .models import (
    AgentConfig,
    MCPConfig,
    _disable_malformed_mcp_flags,
    _drop_malformed_env_entries,
    _stringify_env,
    mcp_dict_has_secret_values,
    mcp_servers_by_name,
    strip_inherited_mcp_secrets_dict,
)
from .project import get_agent_config, get_project_config
from .title import ChatTitle, TitleOrigin, read_title, write_title
from .user import (
    _back_up_before_reencoding,
    _filter_known_fields,
    _read_config_text,
    load_user_config,
)

if TYPE_CHECKING:
    from ..tools.base import ToolFormat

logger = logging.getLogger(__name__)


def _resolve_workspace(path: Path) -> Path:
    """Resolve *path*, keeping the components from a symlink loop onward as given.

    ``Path.resolve()`` does this from Python 3.13; before, it raises RuntimeError.
    The loop may be in any component, so resolve the nearest ancestor that can be.
    """
    try:
        return path.resolve()
    except RuntimeError:
        tail = [path.name]
        parent = path.parent
        while True:
            try:
                base = parent.resolve()
            except RuntimeError:
                tail.append(parent.name)
                parent = parent.parent
                continue
            return base.joinpath(*reversed(tail))


try:
    fcntl: Any = importlib.import_module("fcntl")
except ImportError:  # pragma: no cover - Windows
    fcntl = None

try:
    msvcrt: Any = importlib.import_module("msvcrt")
except ImportError:  # pragma: no cover - POSIX
    msvcrt = None


def _lock_exclusive(lock: IO[bytes], timeout: float | None) -> None:
    """Lock ``lock``, waiting at most ``timeout`` seconds (None: no limit).

    Raises ``TimeoutError`` on every platform when the wait ends without it.
    """
    if fcntl is not None and timeout is None:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return
    if fcntl is None and msvcrt is None:
        return
    deadline = None if timeout is None else time.monotonic() + timeout
    while True:
        try:
            if fcntl is not None:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            else:
                # LK_LOCK gives up after about ten seconds, so poll instead.
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            return
        except OSError as e:
            if e.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(
                    errno.ETIMEDOUT,
                    "Another gptme process is still changing this conversation's "
                    "settings",
                    str(lock.name),
                ) from e
        time.sleep(0.05)


_held_chat_locks = threading.local()


@contextmanager
def chat_config_lock(logdir: Path, timeout: float | None = None):
    """Serialize config.toml read-modify-write operations for one chat.

    Waits for another holder without limit, or raises ``TimeoutError`` after
    ``timeout`` seconds. A thread that already holds the lock may take it again.
    """
    held: set[str] = _held_chat_locks.__dict__.setdefault("paths", set())
    key = os.path.realpath(logdir)
    if key in held:
        yield
        return
    with _chat_config_file_lock(logdir, timeout):
        held.add(key)
        try:
            yield
        finally:
            held.discard(key)


@contextmanager
def _chat_config_file_lock(logdir: Path, timeout: float | None):
    lock_path = logdir / ".config.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as lock:
        if fcntl is None and msvcrt is not None:
            if lock.seek(0, os.SEEK_END) == 0:
                lock.write(b"\0")
                lock.flush()
            lock.seek(0)
        _lock_exclusive(lock, timeout)
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(lock, fcntl.LOCK_UN)
            elif msvcrt is not None:  # pragma: no cover - Windows
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def _coerce_config_path(value: object, field_name: str) -> Path:
    """Convert a JSON-provided path value to a resolved Path."""
    if not isinstance(value, str | os.PathLike):
        raise ValueError(f"chat.{field_name} must be a string path")
    return _resolve_workspace(Path(value).expanduser())


def _valid_allow_hosts(value: object) -> bool:
    """None (unrestricted) or a list of host-pattern strings."""
    return value is None or (
        isinstance(value, list) and all(isinstance(h, str) for h in value)
    )


def ensure_workspace_dir(workspace: Path) -> None:
    """Create the workspace directory unless it already exists in some form.

    mkdir(parents=True, exist_ok=True) only tolerates a pre-existing
    *directory*; it still raises FileExistsError when the path is a symlink or
    file (e.g. a manually-linked workspace). Skip creation when the path
    already exists in any form. is_symlink() also catches broken symlinks,
    which exists() reports as absent.
    """
    if not (workspace.is_symlink() or workspace.exists()):
        workspace.mkdir(parents=True, exist_ok=True)


def require_workspace_exists(workspace: Path) -> None:
    """Raise an actionable error if a configured workspace is missing.

    Workspaces may be symlinks to external directories that later get moved or
    deleted. We surface a clear message instead of a bare FileNotFoundError
    (CLI) or a silently-dying step thread (server) when about to chdir into it.
    """
    if not workspace.exists():
        raise FileNotFoundError(
            f"Configured workspace does not exist: {workspace}\n"
            "It may have been moved or deleted. Restore the directory, or update "
            "the conversation's workspace (chat.workspace in its config.toml)."
        )
    if not workspace.is_dir():
        raise NotADirectoryError(
            f"Configured workspace is not a directory: {workspace}\n"
            "Restore the directory, or update "
            "the conversation's workspace (chat.workspace in its config.toml)."
        )


# Stand-in marking a saved value from_logdir removed (see ChatConfig._preserved).
_DROPPED = object()
# Highest accepted value of the sampling settings; the lowest is 0.
_SAMPLING_MAX = {"temperature": 2.0, "top_p": 1.0}
# Top-level config.toml sections ChatConfig serializes (and may delete).
_OWNED_SECTIONS = frozenset({"chat", "env", "mcp"})


def _title_from_text(text: str) -> ChatTitle | None:
    """The title in config.toml text, or None if the text cannot be parsed.

    Same parser as from_logdir: tomlkit may refuse text that tomllib reads.
    """
    try:
        if tomllib is not None:
            return read_title(tomllib.loads(text))
        return read_title(tomlkit.loads(text))
    except _CHAT_CONFIG_LOAD_ERRORS:
        return None


def _restore_unowned(
    doc: "tomlkit.TOMLDocument",
    text: str,
    keep_raw: dict[str, set[str]],
    config: "ChatConfig",
) -> None:
    """Copy kept raw values and unowned keys from already-read config text into ``doc``.

    Used when tomlkit cannot apply an in-place update. Parse the same text
    ``save()`` already read — do not re-read the file, so an unreadable
    config cannot be replaced with owned-only data.
    """
    try:
        if tomllib is not None:
            raw = tomllib.loads(text)
        else:
            raw = tomlkit.loads(text).unwrap()
    except _CHAT_CONFIG_LOAD_ERRORS:
        return
    owned_chat = {
        f.name
        for f in fields(config)
        if not f.name.startswith("_") and f.name not in {"env", "mcp"}
    }
    for key, value in raw.items():
        if key not in _OWNED_SECTIONS:
            if key not in doc:
                doc[key] = value
            continue
        if not isinstance(value, dict):
            continue
        kept = keep_raw.get(key, set())
        for k, v in value.items():
            unowned = key == "chat" and k not in owned_chat
            if k in kept or unowned:
                if key not in doc:
                    doc[key] = tomlkit.table()
                table = doc[key]
                assert isinstance(table, dict)
                table[k] = v


RUN_KINDS = ("eval", "test", "work")


def declared_run_kind() -> str | None:
    """The kind of run its starter declared in GPTME_RUN_KIND."""
    kind = os.environ.get("GPTME_RUN_KIND") or None
    if kind is not None and kind not in RUN_KINDS:
        logger.warning(
            "Ignoring GPTME_RUN_KIND=%r; use one of %s", kind, ", ".join(RUN_KINDS)
        )
        return None
    return kind


@dataclass
class ChatConfig:
    """Configuration for a chat session."""

    _logdir: Path | None = None

    # these are under a [chat] namespace in the toml
    name: str | None = None
    model: str | None = None
    # Empty string explicitly restores inheritance; None means no PATCH override.
    reasoning_effort: str | None = None
    tools: list[str] | None = None
    # True only when the CLI added watch as an interactive default on a
    # concrete saved list. Relative ``+x``/``-x`` selectors persist False and
    # re-derive watch each run. Never infer intent from a list's shape.
    implicit_watch: bool = False
    tool_format: "ToolFormat | None" = None
    stream: bool = True
    interactive: bool = True
    no_confirm: bool | None = None
    # Whether child/watch terminal events may resume an idle CLI, TUI, or
    # server conversation. None means omitted/default-on so PATCH can
    # re-enable a stored false. False is notification-only at idle.
    watch_autowake: bool | None = None
    # Display-only mirror of the server's saved tool approval policy ("ask" or
    # "session"). The grant itself lives in a server-owned record outside the
    # logdir (gptme/server/approval_policy.py), because a tool in the default
    # @log workspace can write this file. A value found here is never honoured;
    # the key stays accepted so a stray write cannot make the chat unreadable.
    approval_policy: str | None = None
    # Max tokens for the model's response. None = provider/model default.
    max_tokens: int | None = None
    # One-chat compaction budget override from ``--context-budget``.
    context_budget: float | int | None = None
    # Sampling temperature override. None = use TEMPERATURE constant (env default 0).
    temperature: float | None = None
    # Top-p nucleus sampling override. None = use TOP_P constant (env default 0.1).
    top_p: float | None = None
    # CLI sessions default to the current directory. Server sessions load
    # through from_logdir/load_or_create to get per-conversation workspaces.
    workspace: Path = field(default_factory=Path.cwd)
    agent: Path | None = None
    system_prompt: str | None = None
    # Explicit base-prompt selection (distinct from appended system_prompt).
    # None inherits the workspace's [prompt] system setting.
    prompt: str | None = None
    # Agent profile the conversation was launched with (--agent-profile).
    # Persisted so a resume or interface switch re-applies the profile's
    # system prompt even when the flag is not passed again.
    agent_profile: str | None = None
    # Set when ``tools`` came from that profile: "" for the profile's own list,
    # or the ``+x``/``-x`` that --tools applied to it. None when the user chose
    # the list itself (or it predates this key). Leaving the profile drops only
    # what the profile gave; an explicit list stays.
    profile_tool_spec: str | None = None
    # The conversation's own ``tools`` from before the profile replaced them, for
    # when it is left again. None when it used the defaults.
    tools_before_profile: list[str] | None = None

    # What the conversation was started for: "eval", "test" or "work". Set from
    # GPTME_RUN_KIND by the first save; None when the starter didn't say.
    run_kind: str | None = None

    # A lenient read may serve metadata, but must never persist its defaults.
    _degraded: bool = False
    # Why config.toml could not be read (path and parse error); named by save().
    _load_failure: str | None = None
    env: dict = field(default_factory=dict)
    mcp: MCPConfig | None = None
    # Hostname allowlist for web tool access. None = unrestricted (default).
    # Wildcard subdomains: "*.github.com" matches "api.github.com".
    # Set via --allow-hosts or GPTME_ALLOW_HOSTS env var.
    allow_hosts: list[str] | None = None

    # Saved values from_logdir dropped or normalised on read, keyed by
    # (section, key) -> the in-memory value that stands in for them (_DROPPED when
    # removed). save() leaves those raw values on disk unless the caller changed
    # the stand-in, so a read-then-save never deletes what it could not parse.
    _preserved: dict = field(default_factory=dict, repr=False, compare=False)
    # Live tools are expanded; this persist hint is the stored ``+x``/``-x``
    # spec so a later save() does not freeze the expansion. Underscore-prefixed,
    # so to_dict() omits it. Disk ``chat.tools`` is the one store.
    _relative_tool_spec: str | None = field(default=None, repr=False, compare=False)
    # What that spec expanded to. Once ``tools`` differs, a caller replaced it
    # and save() writes the replacement instead of the spec.
    _relative_tools: tuple[str, ...] = field(default=(), repr=False, compare=False)
    # The live selection before CLI setup adds run-mode tools such as complete.
    # Paired with _relative_tools so an intentional replacement wins. None
    # means this object did not pass through CLI setup. Never persisted.
    _tools_before_mode_adjustment: tuple[str, ...] | None = field(
        default=None, repr=False, compare=False
    )
    # A resumed conversation whose tools this run's environment limited keeps
    # its own saved value here, so a later save() writes that back instead of
    # this run's expansion. The baseline records the live tools it was captured
    # from, so a deliberate ``/tools load`` still wins.
    _saved_tools_to_persist: tuple[list[str] | None, bool] | None = field(
        default=None, repr=False, compare=False
    )
    _saved_tools_baseline: tuple[str, ...] = field(
        default=(), repr=False, compare=False
    )
    # True for a resumed conversation whose tools this run's environment limited.
    # Runtime tool changes (``/tools load``) then apply to this run only: the
    # saved selection is not rewritten from this run's expansion.
    _tools_for_this_run: bool = field(default=False, repr=False, compare=False)

    # The ``tools`` list as read from disk. An entry from it that cannot run on
    # this machine is skipped at tool init; a newly requested one is an error.
    _saved_tools: tuple[str, ...] = field(default=(), repr=False, compare=False)
    # The [chat] values this object's last save() wrote.
    _written: dict = field(default_factory=dict, repr=False, compare=False)

    # The title as read from disk; None when this config was not read from there.
    # save() compares with it to tell a rename from an unrelated settings save.
    _title: ChatTitle | None = field(default=None, repr=False, compare=False)
    # (origin, pinned) of a set_title() that is not saved yet.
    _title_change: tuple[TitleOrigin, bool] | None = field(
        default=None, repr=False, compare=False
    )

    def set_title(self, name: str | None, *, origin: TitleOrigin, pinned: bool) -> None:
        """Choose the display name; the next save() records who chose it.

        Assigning ``name`` directly also works, but is saved as of unknown origin,
        which automatic naming never replaces. If the title on disk changed since
        this config was read, save() keeps that newer one; hold chat_config_lock
        around reading and saving where that must not happen.
        """
        self.name = name
        self._title_change = (origin, pinned)

    @property
    def title(self) -> ChatTitle:
        """The title as last read or saved."""
        return self._title or ChatTitle()

    @property
    def agent_config(self) -> AgentConfig | None:
        """Get the agent configuration if available."""
        return get_agent_config(self.agent) if self.agent else None

    @classmethod
    def from_dict(
        cls,
        config_data: dict,
        *,
        create_workspace: bool = True,
        tolerate_malformed_env: bool = False,
    ) -> Self:
        """Create a ChatConfig instance from a dictionary. Warns about unknown keys."""
        _logdir = config_data.pop("_logdir", None)

        # Extract chat settings
        chat_data = config_data.pop("chat", {})
        if not isinstance(chat_data, dict):
            raise ValueError("chat must be an object")

        # Convert workspace to Path if present and resolve to absolute path
        if "workspace" in chat_data:
            workspace_value = chat_data["workspace"]
            # Handle magic "@log" value like CLI does
            if workspace_value == "@log":
                if not _logdir:
                    raise ValueError("Cannot use '@log' workspace without logdir")
                chat_data["workspace"] = _resolve_workspace(_logdir / "workspace")
                if create_workspace:
                    # Same tolerance as the no-config branch below: a workspace
                    # dir we cannot create (permissions, ENOSPC) is an
                    # environmental problem, not an invalid saved value, and
                    # must not make a valid config.toml read as degraded.
                    try:
                        ensure_workspace_dir(chat_data["workspace"])
                    except OSError as e:
                        logger.warning(
                            "Could not create workspace dir %s: %s",
                            chat_data["workspace"],
                            e,
                        )
            else:
                chat_data["workspace"] = _coerce_config_path(
                    workspace_value, "workspace"
                )
        # For old-style config, check if workspace is in the logdir
        elif _logdir and (_logdir / "workspace").exists():
            chat_data["workspace"] = (_logdir / "workspace").resolve()
        elif _logdir:
            # No workspace field in config and no logdir/workspace symlink
            # (e.g. Windows without Developer Mode). Use the logdir itself as a
            # safe fallback so tool operations don't silently target the process
            # cwd, which is unrelated to the conversation.
            chat_data["workspace"] = _logdir.resolve()

        # Extract agent
        _missing = object()
        agent_path = chat_data.pop("agent", _missing)
        if agent_path is _missing or agent_path is None or agent_path == "":
            agent = None
        else:
            agent = _coerce_config_path(agent_path, "agent")

        system_prompt = chat_data.get("system_prompt")
        if system_prompt is not None and not isinstance(system_prompt, str):
            raise ValueError("chat.system_prompt must be a string")

        agent_profile = chat_data.get("agent_profile")
        if agent_profile is not None and not isinstance(agent_profile, str):
            raise ValueError("chat.agent_profile must be a string")
        profile_tool_spec = chat_data.get("profile_tool_spec")
        if profile_tool_spec is not None and not isinstance(profile_tool_spec, str):
            raise ValueError("chat.profile_tool_spec must be a string")
        tools_before = chat_data.get("tools_before_profile")
        if tools_before is not None and not (
            isinstance(tools_before, list)
            and all(isinstance(tool, str) for tool in tools_before)
        ):
            raise ValueError("chat.tools_before_profile must be a list of strings")

        name = chat_data.get("name")
        if name is not None and not isinstance(name, str):
            if tolerate_malformed_env:
                # Saved configs are user-editable; a non-string name must not
                # make the conversation unloadable. Degrade to the default (None)
                # so the chat can still be opened and repaired via the API.
                logger.warning(
                    "chat.name in %s is not a string (%s); ignoring and using default",
                    path_with_tilde(_logdir / "config.toml")
                    if _logdir
                    else "chat config",
                    type(name).__name__,
                )
                chat_data["name"] = None
            else:
                raise ValueError("chat.name must be a string")

        env = config_data.pop("env", {})
        if not isinstance(env, dict):
            raise ValueError("env must be an object")
        # A conversation's saved config is user-editable state: a stray compound
        # value must not make the conversation impossible to resume or list.
        # API dictionaries still reject malformed values instead of dropping them.
        if tolerate_malformed_env:
            env_source = (
                path_with_tilde(_logdir / "config.toml") if _logdir else "chat config"
            )
            env = _drop_malformed_env_entries(env, env_source)
        env = _stringify_env(env)
        mcp_data = config_data.pop("mcp", None)
        if mcp_data is not None and not isinstance(mcp_data, dict):
            raise ValueError("mcp must be an object")
        mcp = MCPConfig.from_dict(mcp_data) if mcp_data is not None else None

        # Type-validate numeric fields so wrong-type values raise ValueError here
        # (at the API boundary) instead of silently storing bad types that crash later.
        for field_name in _SAMPLING_MAX:
            val = chat_data.get(field_name)
            # bool is an int subclass, and NaN/inf pass isinstance: both used to
            # save with 200 and only fail later in the provider call.
            if val is not None and (
                not isinstance(val, int | float) or isinstance(val, bool)
            ):
                raise ValueError(
                    f"chat.{field_name} must be a number, got {type(val).__name__}"
                )
            if val is not None:
                try:
                    finite = math.isfinite(val)
                except OverflowError:  # int too large for a float
                    finite = False
                if not finite:
                    raise ValueError(f"chat.{field_name} must be finite")
                upper = _SAMPLING_MAX[field_name]
                if val < 0.0 or val > upper:
                    raise ValueError(
                        f"chat.{field_name} must be in [0.0, {upper}], got {val}"
                    )
        # Same for non-numeric scalars: a hand-edited `tools = "shell"` or
        # `model = 5` used to load as-is and then crash later (iterating the
        # string as tool names "s", "h", ...; AttributeError on an int model).
        tools_val = chat_data.get("tools")
        if tools_val is not None and (
            not isinstance(tools_val, list)
            or not all(isinstance(t, str) for t in tools_val)
        ):
            raise ValueError("chat.tools must be a list of strings")
        if chat_data.get("run_kind") not in (None, *RUN_KINDS):
            raise ValueError(f"chat.run_kind must be one of {', '.join(RUN_KINDS)}")
        for field_name in ("name", "model", "prompt"):
            val = chat_data.get(field_name)
            if val is not None and not isinstance(val, str):
                raise ValueError(
                    f"chat.{field_name} must be a string, got {type(val).__name__}"
                )
        for field_name in ("stream", "interactive", "no_confirm"):
            val = chat_data.get(field_name)
            if val is not None and not isinstance(val, bool):
                raise ValueError(
                    f"chat.{field_name} must be a boolean, got {type(val).__name__}"
                )
        effort = chat_data.get("reasoning_effort")
        if effort is not None and (
            not isinstance(effort, str)
            or effort
            not in ("", "none", "minimal", "low", "medium", "high", "xhigh", "max")
        ):
            raise ValueError(
                "chat.reasoning_effort must be a supported effort level or empty to inherit"
            )
        tool_format = chat_data.get("tool_format")
        if tool_format is not None:
            # Runtime import avoids a circular import through gptme.config.
            from ..tools.base import ToolFormat

            if not isinstance(tool_format, str) or tool_format not in get_args(
                ToolFormat
            ):
                raise ValueError(
                    "chat.tool_format must be one of 'markdown', 'xml', 'tool', or null"
                )
        context_budget = chat_data.get("context_budget")
        if context_budget is not None:
            chat_data["context_budget"] = parse_context_budget(
                context_budget, "chat.context_budget"
            )
        if "implicit_watch" in chat_data and not isinstance(
            chat_data["implicit_watch"], bool
        ):
            raise ValueError("chat.implicit_watch must be a boolean")
        watch_autowake_val = chat_data.get("watch_autowake")
        if watch_autowake_val is not None and not isinstance(watch_autowake_val, bool):
            raise ValueError(
                "chat.watch_autowake must be a boolean, "
                f"got {type(watch_autowake_val).__name__}"
            )

        approval_policy_val = chat_data.get("approval_policy")
        if approval_policy_val is not None and approval_policy_val not in (
            "ask",
            "session",
        ):
            raise ValueError("chat.approval_policy must be 'ask' or 'session'")

        max_tokens_val = chat_data.get("max_tokens")
        if max_tokens_val is not None and (
            not isinstance(max_tokens_val, int) or isinstance(max_tokens_val, bool)
        ):
            raise ValueError(
                f"chat.max_tokens must be an integer, got {type(max_tokens_val).__name__}"
            )
        # The LLM layer rejects max_tokens <= 0 only at generation time, which
        # surfaced a saved bad value as a 500 from /step.
        if max_tokens_val is not None and max_tokens_val <= 0:
            raise ValueError(
                f"chat.max_tokens must be a positive integer, got {max_tokens_val}"
            )

        # A string would be iterated as single-character host patterns.
        if not _valid_allow_hosts(chat_data.get("allow_hosts")):
            raise ValueError("chat.allow_hosts must be a list of strings or null")

        # Check for unknown keys
        # Describes chat.name; from_logdir and the server read it themselves.
        config_data.pop("title", None)
        if config_data:
            logger.warning(f"Unknown keys in chat config: {config_data.keys()}")

        # Reject unknown keys remaining in chat_data at this (API) boundary with a
        # ValueError instead of letting **chat_data raise TypeError in the
        # constructor. Untrusted callers (e.g. the v2 conversation endpoints) only
        # catch ValueError, so an unknown key like {"chat": {"foobar": 1}} would
        # otherwise surface as a 500 instead of a clean 400.
        # `gear` was removed; discard it from older saved configs instead of
        # refusing to load the conversation.
        chat_data.pop("gear", None)
        chat_data.pop("_relative_tool_spec", None)
        _known_chat_fields = {f.name for f in fields(cls)} - {
            "_logdir",
            "_preserved",
            "_degraded",
            "_relative_tool_spec",
            "_relative_tools",
            "_tools_before_mode_adjustment",
            "_saved_tools_to_persist",
            "_saved_tools_baseline",
            "_tools_for_this_run",
            "_saved_tools",
            "_written",
            "_load_failure",
            "_title",
            "_title_change",
            "agent",
            "env",
            "mcp",
        }
        unknown_chat_keys = set(chat_data) - _known_chat_fields
        if unknown_chat_keys:
            raise ValueError(
                f"Unknown keys in chat config: {sorted(unknown_chat_keys)}"
            )

        return cls(
            _logdir=_logdir,
            **chat_data,
            agent=agent,
            env=env,
            mcp=mcp,
        )

    @classmethod
    def _drop_invalid_saved_values(cls, config_data: dict, path: Path) -> dict:
        """Return ``config_data`` minus the saved values ``from_dict`` rejects.

        Each ``[chat]`` key and the ``env``/``mcp`` sections are validated on
        their own, so one bad value does not discard the valid ones.
        """
        source = path_with_tilde(path / "config.toml")

        def usable(piece: dict) -> bool:
            try:
                cls.from_dict(
                    copy.deepcopy({"_logdir": path, **piece}),
                    create_workspace=False,
                    tolerate_malformed_env=True,
                )
                return True
            except _CHAT_CONFIG_VALUE_ERRORS:
                return False

        cleaned = dict(config_data)
        chat = cleaned.get("chat")
        if chat is not None and not isinstance(chat, dict):
            logger.warning("Ignoring invalid saved [chat] in %s", source)
            cleaned.pop("chat")
        elif isinstance(chat, dict):
            kept = {}
            for key, value in chat.items():
                if usable({"chat": {key: value}}):
                    kept[key] = value
                else:
                    logger.warning("Ignoring invalid saved chat.%s in %s", key, source)
            cleaned["chat"] = kept
        for section in ("env", "mcp"):
            if section in cleaned and not usable({section: cleaned[section]}):
                logger.warning("Ignoring invalid saved [%s] in %s", section, source)
                cleaned.pop(section)
        return cleaned

    @classmethod
    def from_logdir(cls, path: Path, *, create_workspace: bool = True) -> Self:
        """Load ChatConfig, optionally resolving workspaces without creating them.

        Metadata discovery must pass ``create_workspace=False``; explicit
        conversation startup keeps the default isolated-workspace initialization.
        """
        chat_config_path = path / "config.toml"
        if not chat_config_path.exists():
            # For new conversations without a saved config, use a
            # per-conversation workspace directory under the logdir.
            # This ensures server sessions get isolated workspaces
            # instead of sharing the server process's cwd.
            workspace = path / "workspace"
            if create_workspace:
                try:
                    ensure_workspace_dir(workspace)
                except PermissionError:
                    logger.warning(
                        f"Could not create workspace dir {workspace} (permission denied); "
                        "log dir may be owned by another user"
                    )
            return cls(
                _logdir=path,
                workspace=_resolve_workspace(workspace),
                _title=ChatTitle(),
            )
        try:
            # `_read_config_text` decodes as UTF-8 per the TOML spec, with a
            # fallback for configs an older gptme wrote in the platform encoding.
            text = _read_config_text(chat_config_path)
            if tomllib is not None:
                config_data = tomllib.loads(text)
            else:
                config_data = tomlkit.loads(text).unwrap()
            title = read_title(config_data)
            config_data["_logdir"] = path
            # Non-scalar [env] entries (dropped by tolerate_malformed_env) are
            # deliberately not preserved: no gptme can use a table or list as an
            # environment variable, and a preserved entry is invisible to the
            # API/UI, so it could never be removed (and may hold a secret).
            # The next save scrubs it.
            preserved: dict[tuple[str, str], object] = {}
            # Saved consent with an unknown value must fail closed without
            # making the conversation unreadable. Keep from_dict strict for
            # API inputs, but normalize unrecognized on-disk policy values.
            chat = config_data.get("chat")
            if isinstance(chat, dict):
                # Saved configs are user-editable state and may come from a newer
                # gptme. Drop unknown [chat] keys with a warning instead of
                # failing to resume/list the conversation; from_dict stays strict
                # for API inputs.
                config_data["chat"] = _filter_known_fields(cls, chat, "chat")
                chat = config_data["chat"]
                if chat.get("approval_policy") not in (None, "ask", "session"):
                    logger.warning("Unknown saved approval policy in %s; asking", path)
                    chat["approval_policy"] = "ask"
                    preserved[("chat", "approval_policy")] = "ask"
                # Dropping an unreadable allowlist (the generic recovery below)
                # would leave None, which means "unrestricted". Block every host
                # instead, like approval_policy -> ask; the saved line survives a
                # later save unless the user replaces it.
                if not _valid_allow_hosts(chat.get("allow_hosts")):
                    logger.warning(
                        "Invalid saved allow_hosts in %s; blocking all hosts", path
                    )
                    chat["allow_hosts"] = []
                    preserved[("chat", "allow_hosts")] = []
                # Dropping an invalid watch_autowake would leave None, which
                # means default-on. Fail closed to notification-only (False);
                # the saved line survives a later save unless replaced.
                if (
                    "watch_autowake" in chat
                    and chat["watch_autowake"] is not None
                    and not isinstance(chat["watch_autowake"], bool)
                ):
                    logger.warning(
                        "Invalid saved watch_autowake in %s; disabling autowake", path
                    )
                    chat["watch_autowake"] = False
                    preserved[("chat", "watch_autowake")] = False
                from ..tools.base import ToolFormat

                if chat.get("tool_format") not in (None, *get_args(ToolFormat)):
                    logger.warning(
                        "Unknown saved tool format in %s; inheriting default", path
                    )
                    chat.pop("tool_format", None)
                    preserved[("chat", "tool_format")] = _DROPPED
                # A label must not make the conversation read-only.
                if chat.get("run_kind") not in (None, *RUN_KINDS):
                    logger.warning("Ignoring unknown saved run_kind in %s", path)
                    del chat["run_kind"]
                    preserved[("chat", "run_kind")] = _DROPPED
                # The settings used to save any number here. Use the default, so
                # that the conversation still runs and its settings can be saved.
                for key, upper in _SAMPLING_MAX.items():
                    val = chat.get(key)
                    if type(val) in (int, float) and not 0 <= val <= upper:
                        logger.warning(
                            "Saved %s in %s is out of range; using the default",
                            key,
                            path,
                        )
                        del chat[key]
                        preserved[("chat", key)] = _DROPPED
            # Not preserved: a later save writes the boolean in effect. Keeping
            # the bad string would also keep it after an explicit ``false``.
            _disable_malformed_mcp_flags(
                config_data.get("mcp"), path_with_tilde(chat_config_path)
            )
            try:
                config = cls.from_dict(
                    copy.deepcopy(config_data),
                    create_workspace=create_workspace,
                    tolerate_malformed_env=True,
                )
            except _CHAT_CONFIG_VALUE_ERRORS as e:
                # A legacy/hand-edited value that from_dict now rejects (wrong type,
                # out of range, ...) must not make the conversation unreadable
                # (GET /conversations/<id> 500, `chats read` traceback). Drop only
                # the offending saved values, keep the rest, and warn.
                logger.warning("Invalid saved chat config in %s: %s", path, e)
                cleaned = cls._drop_invalid_saved_values(config_data, path)
                # from_dict pops "_logdir" from the dict it is given, so compare
                # before the call.
                dropped_values = cleaned != config_data
                config = cls.from_dict(
                    cleaned,
                    create_workspace=False,
                    tolerate_malformed_env=True,
                )
                # _CHAT_CONFIG_VALUE_ERRORS also covers environmental failures
                # (e.g. PermissionError creating a `@log` workspace dir) that are
                # not about the saved values at all. When nothing was dropped the
                # config is still safe to save; marking it degraded would make
                # PATCH /config return 400 and resume fail on a valid config.toml.
                if dropped_values:
                    config._degraded = True
            config._preserved = preserved
            config._saved_tools = tuple(config.tools or ())
            config._title = title
            return config
        except (*_CHAT_CONFIG_LOAD_ERRORS, *_CHAT_CONFIG_VALUE_ERRORS) as e:
            logger.warning(f"Failed to load chat config from {chat_config_path}: {e}")
            # Keep _logdir unset so save() cannot overwrite an unreadable config
            # with defaults. The workspace is still safe for read-only recovery.
            config = cls(workspace=path.resolve())
            config._load_failure = f"{path_with_tilde(chat_config_path)}: {e}"
            return config

    @contextmanager
    def _workspace_transition(self) -> Iterator[None]:
        """Stage a namespace change, restoring it if config publication fails.

        The caller serializes saves. This handles ordinary exceptions, not process
        crashes or concurrent filesystem writers; two paths cannot be committed
        atomically. Keep displaced entries until the config rename succeeds.
        """
        assert self._logdir is not None
        workspace_path = self._logdir / "workspace"
        is_link = workspace_path.is_symlink()
        exists = is_link or workspace_path.exists()
        # Canonicalize the parent, not the entry: resolving workspace_path would
        # follow an external workspace symlink and confuse it with a local dir.
        local = (
            _resolve_workspace(self.workspace) == self._logdir.resolve() / "workspace"
        )
        if local and exists:
            ensure_workspace_dir(workspace_path)
            yield
            return
        if is_link:
            try:
                linked_workspace = workspace_path.resolve()
            except RuntimeError:
                # Python 3.11/3.12 raise for symlink loops even in non-strict
                # mode. A broken old link must not prevent selecting a new one.
                linked_workspace = None
            if linked_workspace == _resolve_workspace(self.workspace):
                yield
                return
        if exists and not is_link and workspace_path.is_dir():
            if any(workspace_path.iterdir()):
                raise ValueError(
                    f"Workspace directory '{workspace_path}' already exists and contains data. "
                    "Cannot change workspace when directory is in use. "
                    "Please move or rename the existing directory first."
                )

        tmp = Path(tempfile.mkdtemp(dir=self._logdir, prefix=".workspace-"))
        backup = tmp / "previous"
        try:
            displaced = False
            created = False
            try:
                if exists:
                    workspace_path.replace(backup)
                    displaced = True
                if local:
                    ensure_workspace_dir(workspace_path)
                    created = True
                else:
                    try:
                        workspace_path.symlink_to(
                            self.workspace, target_is_directory=True
                        )
                        created = True
                    except OSError as err:
                        # Windows without Developer Mode can persist the canonical
                        # config path without a namespace link (LogManager fallback).
                        if getattr(err, "winerror", None) == 1314 or (
                            sys.platform == "win32" and isinstance(err, PermissionError)
                        ):
                            logger.warning(
                                f"Could not create workspace symlink '{workspace_path}' -> '{self.workspace}': {err}"
                            )
                        else:
                            raise
                yield
            except BaseException as error:
                try:
                    if created:
                        if workspace_path.is_symlink():
                            workspace_path.unlink()
                        else:
                            workspace_path.rmdir()
                    if displaced:
                        backup.replace(workspace_path)
                except OSError as rollback_error:
                    raise RuntimeError(
                        f"Workspace rollback failed after {error!r}: {rollback_error}. "
                        f"Recovery entry retained at {backup}"
                    ) from rollback_error
                raise
            if displaced:
                try:
                    if backup.is_symlink() or not backup.is_dir():
                        backup.unlink()
                    else:
                        backup.rmdir()
                except OSError as error:
                    # Publication already succeeded. Cleanup must not report a
                    # failed save whose new config is actually visible.
                    logger.warning(
                        "Saved config; retained workspace entry %s: %s", backup, error
                    )
        finally:
            # An occupied staging directory is recovery evidence, not garbage.
            try:
                if not (backup.exists() or backup.is_symlink()):
                    tmp.rmdir()
            except OSError as error:
                logger.warning(
                    "Could not clean workspace staging dir %s: %s", tmp, error
                )

    def _declare_run_kind(self) -> None:
        """Take GPTME_RUN_KIND for a conversation that is only now starting.

        One without a config can still be old: whoever opens it didn't start it.
        """
        if (
            self.run_kind is None
            and self._logdir is not None
            and not (self._logdir / "config.toml").exists()
            and not (self._logdir / "conversation.jsonl").exists()
        ):
            self.run_kind = declared_run_kind()

    def save(self) -> Self:
        """Save the chat config to the log directory.

        Workspace validation/publication precedes the atomic config replacement;
        ordinary failure restores the previous workspace entry. Takes
        ``chat_config_lock``; a caller that read the config to change it should
        hold that lock around both. This is not a two-path crash-atomic
        transaction or protection against concurrent external filesystem writers.

        A name the caller did not change is not written: a rename saved since this
        config was read stays.

        Raises:
            RuntimeError: Workspace rollback failed; the error names the retained
                recovery entry when one was displaced.
            OSError: If this config was decoded by a guessed codec and its
                original bytes could not be backed up. The save is abandoned so
                the unrecoverable bytes stay on disk; only a config that already
                went through the legacy fallback can reach this.
        """
        if self._degraded:
            raise ValueError(
                "Cannot save degraded chat config; repair config.toml before resuming "
                "or changing settings"
            )
        if not self._logdir:
            if self._load_failure:
                raise ValueError(
                    f"Cannot save chat config; could not read {self._load_failure}. "
                    "Repair config.toml before resuming or changing settings"
                )
            raise ValueError("ChatConfig has no logdir set")
        with chat_config_lock(self._logdir):
            return self._save_locked(self._logdir)

    def _apply_title(self, doc: "tomlkit.TOMLDocument", saved: ChatTitle) -> ChatTitle:
        """Put the title to save into ``doc``; ``saved`` is the one on disk."""
        name = self.name or None
        overtaken = self._title is not None and self._title != saved
        if self._title_change is not None and not overtaken:
            return write_title(doc, saved, name, *self._title_change)
        if (
            overtaken
            or self._title_change is not None
            or (self._title is not None and name == self._title.name)
        ):
            # Not renamed here, or too late. Keep what is on disk.
            if saved.name is not None:
                doc["chat"]["name"] = saved.name
            elif name is not None:
                doc["chat"].pop("name", None)
            return saved
        if name == saved.name:
            return saved
        if saved == ChatTitle():
            # A first name needs no record: without one it reads as unknown.
            return read_title(doc)
        return write_title(doc, saved, name, "unknown", name is not None)

    def _save_locked(self, logdir: Path) -> Self:
        chat_config_path = logdir / "config.toml"
        self._declare_run_kind()

        config_dict = self.to_dict()
        if (
            self._relative_tool_spec is not None
            and tuple(self.tools or ()) == self._relative_tools
        ):
            chat = config_dict.setdefault("chat", {})
            chat["tools"] = [self._relative_tool_spec]
            chat.pop("implicit_watch", None)
        elif (
            self._saved_tools_to_persist is not None
            and tuple(self.tools or ()) == self._saved_tools_baseline
        ):
            # No relative selector to write back (plain defaults or a concrete
            # list): keep the conversation's own value rather than this run's
            # environment-limited expansion.
            saved_tools, saved_implicit_watch = self._saved_tools_to_persist
            chat = config_dict.setdefault("chat", {})
            if saved_tools is None:
                chat.pop("tools", None)
            else:
                chat["tools"] = list(saved_tools)
            if saved_implicit_watch:
                chat["implicit_watch"] = True
            else:
                chat.pop("implicit_watch", None)
        mcp_dict = config_dict.get("mcp")
        if isinstance(mcp_dict, dict) and mcp_dict_has_secret_values(mcp_dict):
            try:
                project = get_project_config(self.workspace)
                global_by_name = mcp_servers_by_name(
                    project.mcp if project else None,
                    load_user_config().mcp,
                )
            except (OSError, ValueError) as error:
                # Cannot tell an inherited secret from a conversation-only one.
                # Keep the file as written: save() runs on every conversation
                # GET, so failing here would 500 reads of every conversation in
                # a workspace whose config is unreadable.
                logger.warning(
                    "Could not load global MCP config to strip inherited "
                    "secrets from %s: %s",
                    chat_config_path,
                    error,
                )
            else:
                config_dict["mcp"] = strip_inherited_mcp_secrets_dict(
                    mcp_dict, global_by_name
                )

        # Values the read dropped (or replaced by a stand-in) stay as saved on
        # disk unless the caller changed them since the read.
        keep_raw: dict[str, set[str]] = {}
        for (section, k), stand_in in self._preserved.items():
            section_value = config_dict.get(section)
            current = (
                section_value.get(k, _DROPPED)
                if isinstance(section_value, dict)
                else _DROPPED
            )
            if current == stand_in:
                keep_raw.setdefault(section, set()).add(k)
                if isinstance(section_value, dict):
                    section_value.pop(k, None)

        # Load existing config as TOMLDocument to preserve formatting/comments.
        # Read first so an unreadable file raises before any replacement; the
        # tomlkit fallback must not overwrite content it could not see.
        if chat_config_path.exists():
            existing_text = _read_config_text(chat_config_path)
            try:
                doc = tomlkit.loads(existing_text)
                # Update document in-place, preserving formatting
                for key, value in config_dict.items():
                    if isinstance(value, dict) and key in doc:
                        # Update nested tables in-place
                        table = doc[key]
                        assert isinstance(table, dict)
                        for k, v in value.items():
                            table[k] = v
                        # Only delete [chat] keys this version knows how to
                        # serialize. A newer client may still need the others.
                        owned_keys = (
                            {
                                f.name
                                for f in fields(self)
                                if not f.name.startswith("_")
                                and f.name not in {"env", "mcp"}
                            }
                            if key == "chat"
                            else table.keys()
                        )
                        kept = keep_raw.get(key, set())
                        for k in list(table):
                            if k not in value and k in owned_keys and k not in kept:
                                del table[k]
                    elif isinstance(value, dict):
                        # New section not yet in doc: use tomlkit.table() so it
                        # serializes as a proper [section] header, not an inline table
                        t = tomlkit.table()
                        t.update(value)
                        doc[key] = t
                # Remove owned top-level sections no longer present. Leave
                # sections this version does not know (e.g. from a newer gptme),
                # like unknown [chat] keys above.
                for key in list(doc):
                    if key in _OWNED_SECTIONS and key not in config_dict:
                        del doc[key]
            except (TOMLKitError, AssertionError):
                # If tomlkit cannot load or update, fall back to a fresh
                # document, but keep what the in-place path would have kept:
                # values the read dropped and sections/keys this version does
                # not own. OSError from the read above is not caught: abort
                # rather than replace a file we could not see.
                doc = tomlkit.parse(tomlkit.dumps(config_dict))
                _restore_unowned(doc, existing_text, keep_raw, self)
            title = self._apply_title(
                doc, _title_from_text(existing_text) or self.title
            )
        else:
            doc = tomlkit.parse(tomlkit.dumps(config_dict))
            if self._title_change is not None:
                title = write_title(
                    doc, ChatTitle(), self.name or None, *self._title_change
                )
            elif (
                self._title is not None
                and self._title != ChatTitle()
                and self._title.name == (self.name or None)
            ):
                # A copy into a new logdir keeps who chose the name and the pin.
                title = write_title(
                    doc,
                    ChatTitle(),
                    self.name or None,
                    self._title.origin,
                    self._title.pinned,
                )
            else:
                title = read_title(doc)

        # If this config was read through a codec that accepts any bytes, its text
        # is a guess; keep the original bytes before the rename discards them.
        _back_up_before_reencoding(chat_config_path)

        # Use atomic write: write to temp file, then rename
        # This prevents corruption if process is interrupted during write
        # (e.g., daemon thread killed on exit while saving)
        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="",
                dir=logdir,
                suffix=".toml.tmp",
                delete=False,
            ) as f:
                temp_path = Path(f.name)
                tomlkit.dump(doc, f)
                # Ensure data is flushed to disk before rename
                f.flush()
                os.fsync(f.fileno())

            # Reconcile the workspace first; a rejected transition must not publish
            # config. A failed atomic rename restores the displaced namespace.
            with self._workspace_transition():
                temp_path.replace(chat_config_path)
        finally:
            if temp_path is not None:
                try:
                    temp_path.unlink(missing_ok=True)
                except OSError as error:
                    logger.warning(
                        "Could not remove config staging file %s: %s", temp_path, error
                    )

        if title.name is not None or self.name:
            self.name = title.name
        self._title = title
        self._title_change = None

        # A key just written with a changed value no longer holds a read-time
        # stand-in, so a later revert to the stand-in value must be written too.
        self._written = copy.deepcopy(config_dict["chat"])
        self._preserved = {
            (section, k): stand_in
            for (section, k), stand_in in self._preserved.items()
            if k in keep_raw.get(section, set())
        }
        return self

    def to_dict(self) -> dict:
        """Convert ChatConfig to a dictionary. Returns a dict with non-'mcp' and non-'env' keys nested under a 'chat' key, and 'env' and 'mcp' as top-level keys."""

        # Custom function to handle Path objects during serialization
        def _dict_factory(items):
            result = {}
            for key, value in items:
                if isinstance(value, Path):
                    result[key] = str(path_with_tilde(value))
                else:
                    result[key] = value
            return result

        # Convert to dict and remove None values, using custom dict factory to handle Path objects
        config_dict = {
            k: v
            for k, v in asdict(self, dict_factory=_dict_factory).items()
            if v is not None and not k.startswith("_")
        }
        if self.mcp is not None:
            config_dict["mcp"] = self.mcp.to_dict()
        # Releases without this key refuse the whole config, which would strand
        # conversations after a rollback. Missing already means False.
        if not self.implicit_watch:
            config_dict.pop("implicit_watch", None)

        # Save chat-specific settings into [chat] table
        for k in list(config_dict):
            if k not in ["mcp", "env"]:
                if "chat" not in config_dict:
                    config_dict["chat"] = {}
                config_dict["chat"][k] = config_dict.pop(k)

        mcp = config_dict.pop("mcp", None)

        # sort in chat -> env -> mcp order
        config_dict = {
            "chat": config_dict.pop("chat", {}),
            "env": config_dict.pop("env", {}),
        }

        if mcp:
            config_dict["mcp"] = mcp

        return config_dict

    @classmethod
    def load_or_create(
        cls,
        logdir: Path,
        cli_config: Self | None = None,
        workspace_explicit: bool = False,
    ) -> Self:
        """Load or create a chat config, applying CLI overrides.

        Omit ``cli_config`` when there is nothing to override. Passing a bare
        ``ChatConfig()`` is not equivalent: its workspace is the process cwd,
        which a conversation without a ``config.toml`` would then adopt.

        ``workspace_explicit`` marks ``cli_config.workspace`` as user-supplied
        (e.g. ``-w .``). Without it, a workspace equal to the cwd is
        indistinguishable from the default and a resume keeps the saved one.
        """
        # Check before from_logdir: it may create dirs but never writes config.toml.
        is_new_conversation = not (logdir / "config.toml").exists()

        # Load existing config if it exists
        config = cls.from_logdir(logdir)
        default_workspace = config.workspace
        if not is_new_conversation:
            # A cwd match preserves the saved workspace on resume. If the cwd
            # is gone, the caller's workspace can override the saved value.
            with suppress(FileNotFoundError):
                default_workspace = Path.cwd()
        defaults = cls(workspace=default_workspace)

        # Apply CLI overrides for explicitly provided values
        overrides = cli_config.__dataclass_fields__ if cli_config is not None else ()
        for field_name in overrides:
            if field_name.startswith("_"):
                continue
            cli_value = getattr(cli_config, field_name)
            default_value = getattr(defaults, field_name)

            if field_name == "workspace" and is_new_conversation:
                # For new conversations from_logdir creates logdir/workspace as a
                # server-safe default, but CLI callers want their own cwd.  Always
                # use the cli_config workspace for new conversations so the caller
                # controls where work lands.  Server sessions must pass an explicit
                # workspace (e.g. "@log" → logdir/workspace) in the request config.
                logger.debug(f"New conversation: using CLI workspace: {cli_value}")
                config = replace(config, workspace=cli_value)
            elif field_name == "workspace" and workspace_explicit:
                logger.debug(
                    f"Overriding workspace with explicit CLI value: {cli_value}"
                )
                config = replace(config, workspace=cli_value)
            # For optional fields that default to None, check if explicitly provided
            elif (
                field_name
                in [
                    "model",
                    "tool_format",
                    "tools",
                    "agent",
                    "watch_autowake",
                    "context_budget",
                    "agent_profile",
                ]
                and cli_value is not None
            ):
                logger.debug(f"Overriding {field_name} with CLI value: {cli_value}")
                config = replace(config, **{field_name: cli_value})
            # For other fields, use the original logic (differs from defaults)
            elif (
                field_name
                not in [
                    "model",
                    "tool_format",
                    "tools",
                    "agent",
                    "watch_autowake",
                    "context_budget",
                    "agent_profile",
                ]
                and cli_value != default_value
            ):
                logger.debug(f"Overriding {field_name} with CLI value: {cli_value}")
                config = replace(config, **{field_name: cli_value})

        # A replacement tool list is a new explicit boundary unless its caller
        # also supplied provenance for an interactive default or a profile.
        if cli_config is not None and cli_config.tools is not None:
            config = replace(
                config,
                implicit_watch=cli_config.implicit_watch,
                profile_tool_spec=cli_config.profile_tool_spec,
                # Still a profile's list: what it replaced stays known.
                tools_before_profile=(
                    config.tools_before_profile
                    if cli_config.tools_before_profile is None
                    and cli_config.profile_tool_spec is not None
                    else cli_config.tools_before_profile
                ),
            )

        # Auto-detect agent if not explicitly set
        if config.agent is None:
            project_config = get_project_config(config.workspace)
            if project_config and project_config.agent:
                config = replace(config, agent=config.workspace)
                logger.debug(f"Auto-detected agent workspace: {config.workspace}")

        # API clients use empty-string as an explicit clear signal for optional
        # text fields that would otherwise be indistinguishable from "omitted".
        if config.system_prompt == "":
            config = replace(config, system_prompt=None)

        config._declare_run_kind()  # here too: some callers write the log before save()
        return config
