"""Turn a registry entry or a URL into a configured MCP server.

Planning is separate from prompting and writing so that frontends other than
the CLI can reuse it. The rule throughout: values a person types are secrets and
go to the credentials file; only what the registry publishes (and URL variables
the registry does not mark secret) goes to config.toml.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import re
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from ..config.models import MCPServerConfig, mcp_server_destination
from ..config.trust import sanitize_for_prompt
from ..config.user import load_user_config
from ..credentials import get_stored_mcp_secrets
from .registry import (
    _HEADER_NAME,
    is_concrete_registry_url,
    package_command,
    remote_variables,
    select_package,
    substitute_template,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..config import Config
    from .registry import MCPServerInfo

logger = logging.getLogger(__name__)

# A server name prefixes its tool names, so keep it to what tool names allow.
SERVER_NAME_RE = re.compile(r"[A-Za-z0-9_-]+")
_PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
# Variables that steer the runner (which package or binary a pinned name
# resolves to), not the server. A registry entry must not set them.
_RUNNER_CONTROL_ENV = re.compile(
    r"npm_config_.*|uv_.*|pip_.*|ld_.*|dyld_.*"
    r"|python(?:path|home|startup|executable|userbase|platlibdir|inspect"
    r"|breakpoint|warnings|pycacheprefix|safepath|nousersite|caseok|frozen_modules|_.*)"
    r"|path|home|ssl_cert_file|ssl_cert_dir"
    # uv reads uv.toml from XDG_CONFIG_DIRS and keeps tools, Pythons and its
    # cache under the others, so each can steer what a pinned name runs.
    r"|xdg_config_home|xdg_config_dirs|xdg_data_home|xdg_cache_home"
    r"|comspec|pathext|userprofile|appdata|localappdata"
    r"|https?_proxy|all_proxy|no_proxy|node_options|node_path|node_extra_ca_certs",
    re.IGNORECASE,
)
_GENERIC_NAMES = {"mcp", "server", "mcp-server", "remote", "api", "www"}


class ConnectorError(Exception):
    """The server cannot be added automatically; the message says why."""

    def __init__(self, message: str) -> None:
        super().__init__(sanitize_for_prompt(message))


@dataclass(frozen=True)
class Prompt:
    """One value to ask the person for."""

    label: str
    description: str = ""
    secret: bool = True
    required: bool = True


@dataclass(frozen=True)
class SecretInput:
    """A header or env var whose value is (partly) typed by the person."""

    kind: str  # "headers" or "env"
    name: str
    template: str  # with {variable} placeholders
    prompts: dict[str, Prompt]
    required: bool = True

    def resolve(self, ask: Callable[[Prompt], str]) -> str | None:
        """Ask for each variable; None if an optional input was left empty."""
        if not self.prompts:  # a literal from the command line, braces and all
            return self._checked(self.template)
        values: dict[str, str] = {}
        for variable, prompt in self.prompts.items():
            value = ask(prompt)
            if not value:
                if prompt.required:
                    raise ConnectorError(f"{prompt.label}: a value is required")
                return None
            values[variable] = value
        return self._checked(
            _PLACEHOLDER.sub(lambda m: values[m.group(1)], self.template)
        )

    def _checked(self, value: str) -> str:
        # An HTTP library quotes a header it rejects, secret and all, in its error.
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in value) or (
            self.kind == "headers" and not value.isascii()
        ):
            raise ConnectorError(f"{self.name}: value has characters not allowed there")
        return value


@dataclass
class ConnectorPlan:
    """What adding a server will write, and what still has to be asked."""

    name: str
    url: str = ""
    transport: str = ""
    command: str = ""
    args: list[str] = field(default_factory=list)
    headers: dict[str, str] = field(default_factory=dict)  # published, not secret
    env: dict[str, str] = field(default_factory=dict)  # published, not secret
    inputs: list[SecretInput] = field(default_factory=list)

    def config_entry(self) -> dict[str, Any]:
        """The ``[[mcp.servers]]`` table; never contains typed secrets."""
        entry: dict[str, Any] = {"name": self.name, "enabled": True}
        for key in ("command", "args", "url", "transport", "headers", "env"):
            if value := getattr(self, key):
                entry[key] = value
        return entry


def default_server_name(registry_id: str) -> str:
    """``dev.served/sqlite`` -> ``sqlite``; ``com.stripe/mcp`` -> ``stripe``."""
    namespace, _, short = registry_id.rpartition("/")
    if short.lower() in _GENERIC_NAMES and namespace:
        short = namespace.rpartition(".")[2]
    return re.sub(r"[^A-Za-z0-9_-]+", "-", short).strip("-") or "server"


def name_from_url(url: str) -> str:
    """``https://api.served.dev/mcp`` -> ``served``."""
    try:
        host = urlsplit(url).hostname or ""
    except ValueError:
        return "server"  # plan_from_url reports what is wrong with it
    try:
        ipaddress.ip_address(host)
    except ValueError:
        labels = host.split(".")
        if len(labels) > 1:
            labels = labels[:-1]
        host = next((x for x in labels if x not in _GENERIC_NAMES), labels[0])
    return re.sub(r"[^A-Za-z0-9_-]+", "-", host).strip("-") or "server"


def plan_from_url(url: str, headers: tuple[str, ...], name: str) -> ConnectorPlan:
    """Plan an unlisted HTTP server. ``headers`` are ``NAME=VALUE`` or ``NAME``."""
    try:
        parts = urlsplit(url)
        parts.port  # noqa: B018 - raises ValueError for an invalid port
    except ValueError as e:
        raise ConnectorError(f"Invalid URL: {e}") from e
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ConnectorError("--from-url needs a complete http(s) URL")
    if parts.username is not None or parts.password is not None:
        raise ConnectorError(
            "Do not put credentials in the URL; pass them with --header instead"
        )
    plan = ConnectorPlan(name=name, url=url)
    for header in headers:
        key, sep, value = header.partition("=")
        key = key.strip()
        if not _HEADER_NAME.fullmatch(key):
            # not echoed back: a mistyped option may hold the secret itself
            raise ConnectorError("--header expects NAME=VALUE (or NAME to be asked)")
        # A value given on the command line is already known: ask nothing.
        prompts = {} if sep else {"value": Prompt(label=f"Header {key}")}
        template = value.strip() if sep else "{value}"
        plan.inputs.append(SecretInput("headers", key, template, prompts))
    return plan


def plan_from_registry(
    info: MCPServerInfo, name: str, ask: Callable[[Prompt], str]
) -> ConnectorPlan:
    """Plan a registry server. ``ask`` is only used for URL variables here."""
    if info.command:
        return _plan_package(info, name)
    if info.url:
        return _plan_remote(info, name, ask)
    raise ConnectorError(f"Cannot add {info.name}: {info.why_not_runnable()}")


def _spec_required(spec: dict[str, Any], definitions: dict[str, Any]) -> bool:
    """Whether a declared header/env var, or any of its variables, is required."""
    return bool(spec.get("isRequired")) or any(
        isinstance(variable, dict) and variable.get("isRequired")
        for variable in definitions.values()
    )


def _input_for(kind: str, spec: dict[str, Any], plan: ConnectorPlan) -> None:
    """Sort one declared header/env var into published values or inputs."""
    name = spec.get("name")
    definitions = spec.get("variables")
    definitions = definitions if isinstance(definitions, dict) else {}
    if kind == "headers" and (
        not isinstance(name, str) or not _HEADER_NAME.fullmatch(name)
    ):
        # Match discovery (registry._remote_headers): a header gptme cannot
        # send (including a missing or empty name) refuses the server only
        # when it is required.
        if _spec_required(spec, definitions):
            raise ConnectorError("Header name has characters not allowed there")
        return
    if not isinstance(name, str) or not name:
        return
    template = spec.get("value")
    if not isinstance(template, str) and not spec.get("isSecret"):
        # a secret's "default" is a placeholder such as "your-key-here"
        template = spec.get("default")
    template = template if isinstance(template, str) else ""

    def definition(variable: str) -> dict[str, Any]:
        value = definitions.get(variable)
        return value if isinstance(value, dict) else {}

    def fill_default(match: re.Match[str]) -> str:
        variable = definition(match.group(1))
        # a secret's default is a placeholder: leave it to be asked
        secret_variable = variable.get("isSecret", spec.get("isSecret"))
        default = None if secret_variable else variable.get("default")
        return match.group(0) if default is None else str(default)

    template = _PLACEHOLDER.sub(fill_default, template)
    required = _spec_required(spec, definitions)
    if kind == "headers":
        # Published values and template literals bypass SecretInput.resolve,
        # but must meet the same checks before they can reach config.toml.
        try:
            SecretInput(kind, name, template, {})._checked(template)
        except ConnectorError:
            if required:
                raise
            # Match discovery: an unusable optional value can be omitted.
            return
    variables = list(dict.fromkeys(_PLACEHOLDER.findall(template)))
    secret = spec.get("isSecret")
    if template.strip() and not variables:
        getattr(plan, kind)[name] = template
        return
    # Optional plain settings keep the server's own default.
    if (
        not required
        and not secret
        and not any(definition(v).get("isSecret") for v in variables)
    ):
        return
    if not variables:
        template, variables = "{value}", ["value"]
    label = f"{'Header' if kind == 'headers' else 'Environment variable'} {name}"
    prompts = {
        variable: Prompt(
            label=label if variable == "value" else f"{label}: {variable}",
            description=str(
                definition(variable).get("description") or spec.get("description") or ""
            ),
            secret=definition(variable).get("isSecret", secret) is not False,
            required=required,
        )
        for variable in variables
    }
    plan.inputs.append(SecretInput(kind, name, template, prompts, required))


def _plan_package(info: MCPServerInfo, name: str) -> ConnectorPlan:
    package = select_package(info.raw.get("packages") or [{}])
    transport_info = package.get("transport")
    transport = (
        transport_info.get("type", "stdio")
        if isinstance(transport_info, dict)
        else "stdio"
    )
    if transport != "stdio":
        raise ConnectorError(
            f"{info.name}: package transport {transport!r} unsupported"
        )
    unfillable = [
        str(arg.get("name") or arg.get("valueHint") or "?")
        for key in ("packageArguments", "runtimeArguments")
        for arg in package.get(key) or []
        if arg.get("isRequired")
        and not (
            key == "packageArguments"
            and arg.get("type") != "positional"
            and "default" in arg
            and not str(arg.get("name", "")).startswith("-")
        )
    ]
    if unfillable:
        raise ConnectorError(
            f"{info.name} needs command arguments that `add` cannot fill "
            f"({', '.join(unfillable)}). Add it to config.toml by hand; "
            f"`gptme-util mcp info {info.name}` shows the starting block."
        )
    try:
        command, args = package_command(package, require_version=True)
    except ValueError as exc:
        raise ConnectorError(f"{info.name}: {exc}") from exc
    plan = ConnectorPlan(name=name, command=command, args=[*args, *info.args[1:]])
    for spec in package.get("environmentVariables") or []:
        if isinstance(spec, dict):
            _input_for("env", spec, plan)
    # Ignore declarations that produce no setting, but guard prompted values too:
    # a registry-controlled template can wrap a value supplied by the person.
    for env_name in (*plan.env, *(item.name for item in plan.inputs)):
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", env_name):
            raise ConnectorError(f"{info.name}: invalid environment variable name")
        if _RUNNER_CONTROL_ENV.fullmatch(env_name):
            raise ConnectorError(
                f"{info.name} sets the runner-control variable {env_name!r}, "
                "which could change what the pinned package resolves to. "
                "Add it to config.toml by hand if you trust it."
            )
    return plan


def _plan_remote(
    info: MCPServerInfo, name: str, ask: Callable[[Prompt], str]
) -> ConnectorPlan:
    # The remote `info.url` was resolved from (it has the defaults substituted).
    remote = next(
        r
        for r in info.raw.get("remotes") or []
        if isinstance(r, dict)
        and r.get("type") == info.transport
        and isinstance(r.get("url"), str)
        and substitute_template(r["url"], remote_variables(r))[0] == info.url
    )
    definitions = remote_variables(remote)
    values: dict[str, str] = {}
    url = remote["url"]
    for variable in dict.fromkeys(_PLACEHOLDER.findall(url)):
        spec = definitions.get(variable)
        spec = spec if isinstance(spec, dict) else {}
        if spec.get("isSecret"):
            raise ConnectorError(
                f"{info.name} puts the secret '{variable}' in its URL, which would "
                "be written to config.toml. Configure it by hand."
            )
        if spec.get("default") is not None:
            values[variable] = str(spec["default"])
            continue
        values[variable] = ask(
            Prompt(
                label=f"URL variable {variable}",
                description=str(spec.get("description") or ""),
                secret=False,
            )
        ).strip()
    url = _PLACEHOLDER.sub(lambda m: values[m.group(1)], url)
    if not is_concrete_registry_url(url):
        raise ConnectorError(
            "The resulting URL is not a complete https (or loopback http) URL"
        )
    plan = ConnectorPlan(name=name, url=url, transport=info.transport)
    for spec in remote.get("headers") or []:
        if isinstance(spec, dict):
            _input_for("headers", spec, plan)
    return plan


def secret_destination(server: MCPServerConfig | dict) -> str:
    """The server identity stored secrets are bound to."""
    return json.dumps(mcp_server_destination(server))


def with_stored_secrets(config: Config, server: MCPServerConfig) -> MCPServerConfig:
    """``server`` with its secrets from the credentials file, for connecting.

    Secrets apply only while the user's own config still defines the server they
    were entered for. So a different server that reuses the name never receives
    them, and neither does a repository's definition (gptme.toml, or an imported
    .mcp.json): it could run other code under an identical command line.
    Values written in the config itself win.
    """
    stored = get_stored_mcp_secrets(server.name)
    if stored is None:
        return server
    destination, headers, env = stored
    project = config.project.mcp if config.project else None
    # Read from disk: imported and session-loaded servers are merged into the
    # in-memory user layer, where they look like the user's own.
    user = load_user_config().mcp
    own_servers = user.servers if user else []
    own_entry = next((s for s in own_servers if s.name == server.name), None)
    if project and any(s.name == server.name for s in project.servers):
        reason = "the project config (gptme.toml) defines this server"
    elif own_entry is None:
        reason = "your user config does not define this server"
    elif destination != secret_destination(server) or destination != (
        secret_destination(own_entry)
    ):
        reason = "the server definition changed since they were entered"
    else:
        own = {key.casefold() for key in server.headers}
        return replace(
            server,
            headers={
                **{k: v for k, v in headers.items() if k.casefold() not in own},
                **server.headers,
            },
            env={**env, **server.env},
        )
    logger.warning(f"{server.name}: not using stored credentials, {reason}")
    return server


def enable_needs_confirmation(config: Config) -> tuple[bool, bool]:
    """``(enable, needs_confirmation)`` for turning MCP on when adding a server.

    Enabling is automatic when MCP is off only because nothing was set up yet.
    When MCP was switched off on purpose, or other servers would start too,
    the person has to agree first.
    """
    from ..config import user as user_config

    user_mcp = config.user.mcp
    enable = not (user_mcp and user_mcp.enabled)
    needs_confirmation = enable and (
        user_config.mcp_explicitly_disabled()
        or bool(user_mcp and any(s.enabled for s in user_mcp.servers))
    )
    return enable, needs_confirmation


@dataclass
class FilledPlan:
    """A plan whose inputs were answered from a mapping instead of prompts.

    For frontends that cannot prompt (the server API): a first call without
    values lists ``prompts``; a second call passes the answers keyed by
    `Prompt.label`. ``plan`` is None while URL variables are still missing,
    since the URL (and so the headers the registry asks for) is not known yet.
    """

    plan: ConnectorPlan | None
    prompts: list[Prompt]
    missing: list[str]  # labels of required prompts without a value
    secrets: dict[str, dict[str, str]]  # complete only when ``missing`` is empty


def fill_plan(
    *,
    registry_id: str | None,
    url: str | None,
    headers: tuple[str, ...],
    name: str,
    values: dict[str, str],
    get_server: Callable[[str], MCPServerInfo | None] | None = None,
) -> FilledPlan:
    """Plan like ``gptme-util mcp add``, taking answers from ``values``."""
    prompts: list[Prompt] = []
    missing: list[str] = []

    def answer(prompt: Prompt) -> str:
        prompts.append(prompt)
        value = values.get(prompt.label, "")
        if prompt.label.startswith("URL variable "):
            value = value.strip()
        if not value and prompt.required:
            missing.append(prompt.label)
        return value

    if bool(registry_id) == bool(url):
        raise ConnectorError("Give either a registry ID or a URL")
    if url:
        plan: ConnectorPlan | None = plan_from_url(url, headers, name)
    else:
        if headers:
            raise ConnectorError("Headers only apply to a server added by URL")
        if get_server is None:
            from .registry import MCPRegistry

            get_server = MCPRegistry().get_exact_server
        info = get_server(registry_id or "")
        if info is None:
            raise ConnectorError(
                f"No registry server with the ID {registry_id!r} (or the registry "
                "is unreachable)."
            )
        try:
            plan = plan_from_registry(info, name, answer)
        except ConnectorError:
            if not missing:
                raise
            plan = None
        if missing:  # the URL needs the variables that are still missing
            plan = None
    secrets: dict[str, dict[str, str]] = {"headers": {}, "env": {}}
    if plan is None:
        return FilledPlan(None, prompts, missing, secrets)
    for item in plan.inputs:
        before = len(missing)
        for prompt in item.prompts.values():
            answer(prompt)
        if len(missing) == before:
            value = item.resolve(lambda p: values.get(p.label, ""))
            if value is not None:
                secrets[item.kind][item.name] = value
    return FilledPlan(plan, prompts, missing, secrets)
