"""
MCP Registry and Discovery

This module provides functionality to search and discover MCP servers from various registries.
"""

import ipaddress
import json
import logging
import re
import shlex
from dataclasses import dataclass, field, replace
from typing import Any
from urllib.parse import SplitResult, quote, urlsplit

import tomlkit

from .pinning import NPM_VERSION, PY_VERSION

logger = logging.getLogger(__name__)


def __getattr__(name: str) -> Any:
    # "requests" is imported lazily (it costs ~50 ms and --help paths never use
    # it). Keep `gptme.mcp.registry.requests` reachable so existing
    # patch("gptme.mcp.registry.requests.get") call sites keep working.
    if name == "requests":
        import requests

        return requests
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _get_requests() -> Any:
    # Whole-module replacements must control calls as well as attribute patches.
    requests = globals().get("requests")
    return requests if requests is not None else __getattr__("requests")


_TEMPLATE_VARIABLE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
_CREDENTIAL_HEADER = re.compile(
    r"auth|cookie|token|key|secret|password|credential|^host$|^proxy-",
    re.IGNORECASE,
)
_DNS_LABEL = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?")
_HEADER_NAME = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+")


def _has_control_chars(text: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in text)


def _optional_text(value: object) -> str:
    """A registry text field as text; JSON null or a non-string becomes ''."""
    return value if isinstance(value, str) else ""


def _string_list(value: object) -> list[str]:
    """A registry list field as strings; JSON null or a non-list becomes [].

    Malformed elements are skipped so one unusable entry doesn't hide the valid
    ones around it, the same way the search path skips unusable entries.
    """
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]


def package_command(
    package: dict[str, Any], *, require_version: bool = False
) -> tuple[str, list[str]]:
    """Build an allowlisted runner command, pinned to the package's version.

    Discovery can describe older entries without a version, but installation
    must require one. The server listing's version is not a package version.
    """
    registry_type = package.get("registryType", "")
    runtime = {"npm": "npx", "pypi": "uvx"}.get(str(registry_type))
    if runtime is None:
        raise ValueError("Only npm and pypi packages are supported")
    hint = package.get("runtimeHint")
    if hint and hint != runtime:
        raise ValueError(f"Unsupported runtimeHint; expected {runtime!r}")
    identifier = package.get("identifier", "")
    pattern = (
        r"(?:@[a-zA-Z0-9_.-]+/)?[a-zA-Z0-9_][a-zA-Z0-9._-]*"
        if registry_type == "npm"
        else r"[a-zA-Z0-9][a-zA-Z0-9._-]*"
    )
    if not isinstance(identifier, str) or not re.fullmatch(pattern, identifier):
        raise ValueError("Invalid package identifier")
    version = package.get("version")
    if version is not None:
        # The doctor pin check uses the same patterns, so a registry-installed
        # pin is never reported as unpinned.
        version_pattern = NPM_VERSION if registry_type == "npm" else PY_VERSION
        if not isinstance(version, str) or not version_pattern.fullmatch(version):
            raise ValueError("Package needs an exact version, not a tag or range")
        identifier += ("@" if registry_type == "npm" else "==") + version
    elif require_version:
        raise ValueError("Package has no version to pin; configure it by hand")
    return runtime, [identifier]


def is_registry_url_override(name: str, override: dict[str, Any]) -> bool:
    """A full registry ID with a URL override still needs its remote definition."""
    return "/" in name and bool(override.get("url")) and not override.get("command")


def _remote_origin(parts: SplitResult) -> tuple[str, str | None, int]:
    default_port = 443 if parts.scheme == "https" else 80
    return (
        parts.scheme,
        parts.hostname,
        default_port if parts.port is None else parts.port,
    )


def is_concrete_registry_url(url: object) -> bool:
    """A registry override cannot use unresolved placeholders or URL credentials."""
    return (
        isinstance(url, str)
        and is_acceptable_remote_url(url)
        and not any(ord(ch) <= 32 or ch in "\\{}" for ch in url)
    )


def is_same_registry_origin(original: str, override: str) -> bool:
    """Whether an override remains within its original scheme, host and port."""
    return (
        is_concrete_registry_url(original)
        and is_concrete_registry_url(override)
        and _remote_origin(urlsplit(original)) == _remote_origin(urlsplit(override))
    )


def _header_defaults_scope(original: str, override: str) -> str:
    """Classify whether defaults may go to this override's origin."""
    try:
        source, target = urlsplit(original), urlsplit(override)
        source_scheme, source_host, source_port = _remote_origin(source)
        target_scheme, target_host, target_port = _remote_origin(target)
    except ValueError:
        # Raw templates can have non-numeric ports such as {port}. They
        # cannot establish an origin for inheriting header defaults.
        return "none"
    if (
        not source_host
        or not target_host
        or source_scheme != target_scheme
        or source_port != target_port
    ):
        return "none"
    if source_host == target_host:
        return "origin"

    # Each variable must fill one complete DNS label before a fixed suffix.
    # Even a valid binding is a new origin: inherit only static public values.
    labels = source_host.split(".")
    if len(labels) < 3 or any("{" in label for label in labels[-2:]):
        return "none"
    pattern = r"\.".join(
        r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
        if _TEMPLATE_VARIABLE.fullmatch(label)
        else re.escape(label)
        for label in labels
    )
    if "{" not in target_host and re.fullmatch(pattern, target_host):
        return "template"
    return "none"


def is_acceptable_remote_url(url: object) -> bool:
    """Whether a registry entry's remote URL may become a server's URL.

    Registry entries legitimately point at arbitrary hosts, so the host is not
    restricted. The scheme is: ``https``, or ``http`` for a loopback host only.
    A URL carrying userinfo (``user:pass@``) is refused, since credentials in a
    registry listing are never intended and would be sent on every request.
    """
    if not isinstance(url, str):
        return False
    try:
        parts = urlsplit(url)
        host = parts.hostname
        parts.port  # noqa: B018 - raises ValueError for an invalid port
    except ValueError:
        return False
    if not host or parts.username is not None or parts.password is not None:
        return False
    if parts.scheme == "https":
        return True
    if parts.scheme != "http":
        return False
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def substitute_template(value: str, variables: object) -> tuple[str, list[str]]:
    """Fill ``{name}`` placeholders from registry variable defaults.

    Returns the partially substituted text and the names whose variables have
    no default. Unknown placeholders are left untouched so an override can
    supply them; ``missing`` tells the caller which ones are still required.
    """
    definitions = variables if isinstance(variables, dict) else {}
    missing: list[str] = []

    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        spec = definitions.get(name)
        if isinstance(spec, dict) and spec.get("default") is not None:
            return str(spec["default"])
        missing.append(name)
        return match.group(0)

    return _TEMPLATE_VARIABLE.sub(replace, value), missing


def remote_variables(remote: dict[str, Any]) -> dict[str, Any]:
    """A remote's URL variable definitions, minus unusable host defaults.

    A default embedded in a host must be one DNS label: a value such as
    ``evil.com/`` would otherwise turn ``https://{t}.trusted.com/mcp`` into
    host ``evil.com``. A whole-host placeholder can use a dotted name or an IP
    literal; inside IPv6 brackets, address characters are allowed instead of
    DNS labels. The final URL still has to pass the remote URL checks.
    """
    variables = remote.get("variables")
    definitions = dict(variables) if isinstance(variables, dict) else {}
    url = remote.get("url")
    if not isinstance(url, str):
        return definitions
    # The authority ends at the first "/", "?" or "#".
    after_scheme = url.partition("://")[2]
    authority = re.split(r"[/?#]", after_scheme, maxsplit=1)[0]
    host_port = authority.rpartition("@")[2]
    host = (
        host_port[1:].partition("]")[0]
        if host_port.startswith("[")
        else host_port.partition(":")[0]
    )
    whole_host = _TEMPLATE_VARIABLE.fullmatch(host)
    for name in _TEMPLATE_VARIABLE.findall(authority):
        if whole_host and name == whole_host.group(1) and "@" not in authority:
            continue
        spec = definitions.get(name)
        if not isinstance(spec, dict) or spec.get("default") is None:
            continue
        pattern = r"[A-Fa-f0-9:.]+" if authority.startswith("[") else _DNS_LABEL
        if not re.fullmatch(pattern, str(spec["default"])):
            definitions[name] = {k: v for k, v in spec.items() if k != "default"}
    return definitions


def select_package(packages: list[dict[str, Any]]) -> dict[str, Any]:
    """The package a server's command is built from.

    The first stdio one of a type gptme can run, so that a container image
    listed before an npm package doesn't hide it; else the first stdio one.
    A package that names no transport counts as stdio, as connectors.py does.
    """
    stdio = [
        p
        for p in packages
        if not isinstance(p.get("transport"), dict)
        or p["transport"].get("type", "stdio") == "stdio"
    ]
    runnable = [p for p in stdio if p.get("registryType") in ("npm", "pypi")]
    return (runnable or stdio or packages)[0]


def _remote_headers(
    remote: dict[str, Any],
) -> tuple[dict[str, str], dict[str, str], set[str]]:
    """Return defaults, required header descriptions and explicitly public names."""
    resolved: dict[str, str] = {}
    required: dict[str, str] = {}
    origin_bound: set[str] = set()
    declared = remote.get("headers")
    if not isinstance(declared, list):
        return resolved, required, set()
    for index, header in enumerate(declared):
        if not isinstance(header, dict):
            continue
        name = header.get("name")
        if not isinstance(name, str) or not _HEADER_NAME.fullmatch(name):
            # A required header gptme cannot send must not vanish: report it
            # as missing so the server is refused, as connectors.py does.
            definitions = header.get("variables")
            if header.get("isRequired") or (
                isinstance(definitions, dict)
                and any(
                    isinstance(variable, dict) and variable.get("isRequired")
                    for variable in definitions.values()
                )
            ):
                # Key by position, never by name: a caller header spelled the
                # same way must not satisfy a header gptme cannot send.
                label = repr(name) if isinstance(name, str) else f"#{index + 1}"
                required[f"\0{index}"] = f"header {label} (name not allowed in HTTP)"
            continue
        value = header.get("value")
        if not isinstance(value, str):
            default = header.get("default")
            value = default if isinstance(default, str) else ""
        definitions = header.get("variables")
        definitions = definitions if isinstance(definitions, dict) else {}
        if (
            header.get("isSecret") is not False
            or definitions
            or _TEMPLATE_VARIABLE.search(value)
            or _CREDENTIAL_HEADER.search(name)
        ):
            origin_bound.add(name.casefold())
        value, unresolved = substitute_template(value, definitions)
        required_variables = {
            variable
            for variable, spec in definitions.items()
            if isinstance(spec, dict) and spec.get("isRequired")
        }
        if header.get("isRequired") or required_variables:
            detail = f"header '{name}'"
            missing_variables = [
                variable
                for variable in dict.fromkeys(unresolved)
                if header.get("isRequired") or variable in required_variables
            ]
            if missing_variables:
                variables = ", ".join(f"'{variable}'" for variable in missing_variables)
                detail += f" (variable {variables})"
            required[name.casefold()] = detail
        # Refuse control characters and non-ASCII here instead of relying on
        # the HTTP client to reject them when the server is first contacted.
        if (
            not unresolved
            and value.strip()
            and value.isascii()
            and not _has_control_chars(value)
        ):
            resolved[name] = value
    return resolved, required, {name.casefold() for name in resolved} - origin_bound


def _resolve_remote(
    remote: dict[str, Any], server_name: str
) -> tuple[str, str, dict[str, str], list[str], dict[str, str], set[str]] | None:
    """Return url, transport, headers and unresolved requirements for a remote."""
    transport = remote.get("type")
    remote_url = remote.get("url")
    if (
        transport not in ("streamable-http", "sse")
        or not isinstance(remote_url, str)
        or not remote_url
    ):
        return None
    url, missing_variables = substitute_template(remote_url, remote_variables(remote))
    missing = [f"URL variable '{name}'" for name in dict.fromkeys(missing_variables)]
    headers, required, public = _remote_headers(remote)
    present = {name.casefold() for name in headers}
    missing.extend(detail for name, detail in required.items() if name not in present)
    if not is_acceptable_remote_url(url):
        logger.warning(
            "Ignoring remote of MCP registry server '%s': "
            "its URL is not https (or loopback http) without userinfo",
            server_name,
        )
        return None
    return url, transport, headers, missing, required, public


@dataclass
class MCPServerInfo:
    """Information about an MCP server from a registry."""

    name: str
    description: str
    command: str = ""
    args: list[str] = field(default_factory=list)
    url: str = ""
    # The remote's URL before variable defaults were filled in.
    url_template: str = ""
    registry: str = ""
    tags: list[str] = field(default_factory=list)
    author: str = ""
    repository: str = ""
    version: str = ""
    install_command: str = ""
    transport: str = ""
    headers: dict[str, str] = field(default_factory=dict)
    missing_requirements: list[str] = field(default_factory=list)
    required_headers: dict[str, str] = field(default_factory=dict)
    public_headers: set[str] = field(default_factory=set)
    # The registry's own "server" object, for callers that need input specs.
    raw: dict[str, Any] = field(default_factory=dict, repr=False)
    # Set when no server had the name asked for and this one only contains it.
    partial_match: bool = False

    def require_pinned_package(self, *, args_overridden: bool = False) -> None:
        """Validate the registry runner and, unless args are replaced, its pin.

        An args override authorizes new arguments, never a raw registry command.
        """
        if not self.command:
            return
        packages = self.raw.get("packages")
        if not isinstance(packages, list) or not packages:
            raise ValueError("no registry package to pin")
        command, _ = package_command(
            select_package(packages), require_version=not args_overridden
        )
        if command != self.command:
            raise ValueError("registry command does not match its package runner")

    def why_not_runnable(self) -> str:
        """Why gptme has neither a command nor a URL to start this server with."""
        packages = self.raw.get("packages")
        if isinstance(packages, list) and packages:
            package = select_package(packages)
            if package.get("registryType") in ("npm", "pypi"):
                try:
                    package_command(package)
                except ValueError as exc:
                    return f"gptme cannot run its registry package: {exc}"
        return (
            "the registry lists no npm/pypi package or HTTP remote for it that "
            "gptme can run"
        )

    def remote_load_config(
        self, override: dict[str, Any]
    ) -> tuple[dict[str, str], list[str]]:
        """Compute effective headers and unfilled requirements before a load."""
        defaults = self.headers
        missing = [
            item
            for item in self.missing_requirements
            if item not in self.required_headers.values()
        ]
        if "url" in override:
            url = override["url"]
            if not is_concrete_registry_url(url):
                raise ValueError(
                    "registry URL override must be a complete https (or loopback http) "
                    "URL without userinfo"
                )
            scope = _header_defaults_scope(self.url, url)
            if scope == "none" and self.url_template:
                # self.url has variable defaults filled in, so a non-default
                # binding of a hostname template only matches the template.
                scope = _header_defaults_scope(self.url_template, url)
            if scope == "none":
                defaults = {}
            elif scope == "template":
                defaults = {
                    name: value
                    for name, value in defaults.items()
                    if name.casefold() in self.public_headers
                }
            missing = [item for item in missing if not item.startswith("URL variable")]

        headers = {name.casefold(): (name, value) for name, value in defaults.items()}
        supplied = override.get("headers", {})
        if not isinstance(supplied, dict) or not all(
            isinstance(name, str) and isinstance(value, str)
            for name, value in supplied.items()
        ):
            raise ValueError("registry headers override must map names to strings")
        headers.update(
            {name.casefold(): (name, value) for name, value in supplied.items()}
        )
        missing.extend(
            detail
            for name, detail in self.required_headers.items()
            if name not in headers or not headers[name][1].strip()
        )
        return dict(headers.values()), missing

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "name": self.name,
            "description": self.description,
            "command": self.command,
            "args": self.args,
            "url": self.url,
            "registry": self.registry,
            "tags": self.tags,
            "author": self.author,
            "repository": self.repository,
            "version": self.version,
            "install_command": self.install_command,
            "transport": self.transport,
            "headers": self.headers,
            "missing_requirements": self.missing_requirements,
        }


@dataclass(frozen=True)
class RegistryResolution:
    """The one registry answer a load is approved with.

    ``info`` is None when the registry had nothing to offer; a load given such a
    resolution fails instead of asking again.
    """

    name: str  # as requested
    info: MCPServerInfo | None
    looked_up: bool = True  # False when approval used config/imports/overrides


class MCPRegistry:
    """Interface to search and discover MCP servers from registries."""

    OFFICIAL_REGISTRY_URL = "https://registry.modelcontextprotocol.io"
    OFFICIAL_REGISTRY_API_VERSION = "v0"

    def search_official_registry(
        self, query: str = "", limit: int = 10, *, latest: bool = False
    ) -> list[MCPServerInfo]:
        """
        Search the official MCP Registry using the v0 API.

        Args:
            query: Search query (searches name, description, tags)
            limit: Maximum number of results
            latest: Only return the latest version of each server

        Returns:
            List of MCPServerInfo objects
        """
        requests = _get_requests()

        try:
            # Use the official /v0/servers endpoint
            url = f"{self.OFFICIAL_REGISTRY_URL}/{self.OFFICIAL_REGISTRY_API_VERSION}/servers"
            params: dict[str, str | int] = {"limit": limit}
            if query:
                params["search"] = query
            if latest:
                params["version"] = "latest"

            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()

            data = response.json()
            if not isinstance(data, dict):
                logger.warning(
                    "Failed to parse registry response: expected JSON object, "
                    f"got {type(data).__name__}"
                )
                return []
            results = []

            # The API returns servers in a 'servers' array
            servers = data.get("servers") or []

            for item in servers:
                if not isinstance(item, dict):
                    continue
                # The actual server data is nested under a 'server' key
                server_data = item.get("server")
                if not isinstance(server_data, dict):
                    continue

                # Extract relevant fields from the API response
                name = server_data.get("name")
                if not isinstance(name, str) or not name:
                    continue
                # A key present with JSON null must not reach MCPServerInfo as
                # None: a default only applies when the key is absent.
                description = _optional_text(server_data.get("description"))
                version = _optional_text(server_data.get("version"))

                # Extract repository information
                repo_info = server_data.get("repository", {})
                if isinstance(repo_info, dict):
                    repository = _optional_text(repo_info.get("url"))
                else:
                    repository = str(repo_info) if repo_info else ""

                # Extract package information (for installation)
                packages = server_data.get("packages", [])
                packages = (
                    [package for package in packages if isinstance(package, dict)]
                    if isinstance(packages, list)
                    else []
                )
                command = ""
                args: list[str] = []
                server_url = ""
                url_template = ""
                server_transport = ""
                server_headers: dict[str, str] = {}
                missing_requirements: list[str] = []
                required_headers: dict[str, str] = {}
                public_headers: set[str] = set()
                install_command = ""

                if packages:
                    stdio_pkg = select_package(packages)

                    registry_type = stdio_pkg.get("registryType", "")
                    # Registry metadata must not choose an arbitrary executable.
                    try:
                        command, args = package_command(stdio_pkg)
                    except ValueError as exc:
                        # Not a warning: a search lists many servers nobody asked
                        # about, and adding or loading this one says it can't run.
                        logger.debug("Cannot run package for %s: %s", name, exc)
                    if command:
                        pinned_id = shlex.quote(args[0])
                        if registry_type == "npm":
                            install_command = f"npm install -g {pinned_id}"
                        elif registry_type == "pypi":
                            install_command = f"pip install {pinned_id}"

                    # Add package arguments if needed
                    pkg_args = stdio_pkg.get("packageArguments") or []
                    if not isinstance(pkg_args, list):
                        pkg_args = []
                    for arg in pkg_args:
                        if isinstance(arg, dict) and arg.get("isRequired"):
                            arg_name = arg.get("name")
                            default = arg.get("default")
                            if not isinstance(arg_name, str) or not arg_name:
                                continue
                            if default is not None and not isinstance(
                                default, (str, int, float, bool)
                            ):
                                continue
                            args.append(f"--{arg_name}")
                            if default is not None:
                                args.append(str(default))

                # Keep the package command when both installation options exist.
                if not command:
                    for remote in server_data.get("remotes", []) or []:
                        if not isinstance(remote, dict):
                            continue
                        resolved = _resolve_remote(remote, name)
                        if resolved is None:
                            continue
                        (
                            server_url,
                            server_transport,
                            server_headers,
                            missing_requirements,
                            required_headers,
                            public_headers,
                        ) = resolved
                        url_template = remote["url"]
                        break

                # Extract tags (not in current API response, but might be added)
                tags = _string_list(server_data.get("tags"))
                author = _optional_text(server_data.get("author"))

                results.append(
                    MCPServerInfo(
                        name=name,
                        description=description,
                        command=command,
                        args=args,
                        url=server_url,
                        url_template=url_template,
                        registry="official",
                        tags=tags,
                        author=author,
                        repository=repository,
                        version=version,
                        install_command=install_command,
                        transport=server_transport,
                        headers=server_headers,
                        missing_requirements=missing_requirements,
                        required_headers=required_headers,
                        public_headers=public_headers,
                        raw=server_data,
                    )
                )
            return results
        except requests.RequestException as e:
            logger.warning(f"Failed to search official registry: {e}")
            return []
        except (KeyError, ValueError) as e:
            logger.warning(f"Failed to parse registry response: {e}")
            return []

    def search_mcp_so(self, query: str = "", limit: int = 10) -> list[MCPServerInfo]:
        """
        Search MCP.so directory.

        Note: MCP.so does not currently have a public API endpoint.
        This returns an empty list until the API becomes available.

        Args:
            query: Search query
            limit: Maximum number of results

        Returns:
            List of MCPServerInfo objects (currently empty)
        """
        # MCP.so appears to be a directory/showcase website without a public API
        # Users should visit https://mcp.so directly to browse servers
        logger.info(
            "MCP.so search: No public API available, visit https://mcp.so to browse servers"
        )
        return []

    def search_all(self, query: str = "", limit: int = 10) -> list[MCPServerInfo]:
        """
        Search all available registries.

        Args:
            query: Search query
            limit: Maximum number of results total (deduplicated by name)

        Returns:
            Combined, deduplicated list of MCPServerInfo objects from all registries
        """
        seen: set[str] = set()
        results: list[MCPServerInfo] = []
        for server in [
            *self.search_official_registry(query, limit),
            *self.search_mcp_so(query, limit),
        ]:
            if server.name not in seen:
                seen.add(server.name)
                results.append(server)
                if len(results) >= limit:
                    break
        return results

    def get_exact_server(self, name: str) -> MCPServerInfo | None:
        """The latest version of the server with exactly this ID, or None.

        Unlike `get_server_details` this never falls back to a partial match,
        so it is safe to use for writing configuration.
        """
        return next(
            (
                server
                for server in self.search_official_registry(name, 100, latest=True)
                if server.name.lower() == name.lower()
            ),
            None,
        )

    def get_server_details(self, name: str) -> MCPServerInfo | None:
        """
        Get detailed information about a specific server.

        Args:
            name: Server name or ID

        Returns:
            MCPServerInfo object or None if not found. Without an exact match
            it is the first server whose name contains ``name``, with
            ``partial_match`` set.
        """
        # First try to get by exact name from official registry
        requests = _get_requests()

        # Without `latest` the registry lists every version, the oldest first.
        results = self.search_official_registry(name, limit=100, latest=True)

        # Look for exact name match
        for server in results:
            if server.name.lower() == name.lower():
                return server

        # Query explicit namespaced IDs as well as likely UUIDs directly.
        if "/" in name or (len(name) > 20 and "-" in name):
            try:
                encoded_name = quote(name, safe="")
                url = f"{self.OFFICIAL_REGISTRY_URL}/{self.OFFICIAL_REGISTRY_API_VERSION}/servers/{encoded_name}"
                response = requests.get(url, timeout=10)
                response.raise_for_status()

                item = response.json()
                if not isinstance(item, dict):
                    raise ValueError("Registry detail response must be an object")
                config = item.get("config")
                metadata = item.get("metadata")
                if config is None:
                    config = {}
                if metadata is None:
                    metadata = {}
                if not isinstance(config, dict) or not isinstance(metadata, dict):
                    raise ValueError("Registry config and metadata must be objects")
                args = config.get("args")
                tags = metadata.get("tags")
                if args is None:
                    args = []
                if tags is None:
                    tags = []
                if not all(
                    isinstance(values, list)
                    and all(isinstance(value, str) for value in values)
                    for values in (args, tags)
                ):
                    raise ValueError("Registry args and tags must be lists of strings")

                raw_name = item.get("name")
                if raw_name is not None and not isinstance(raw_name, str):
                    raise ValueError("Registry detail name must be a string")
                raw_id = item.get("id")
                if raw_id is not None and not isinstance(raw_id, str):
                    raise ValueError("Registry detail id must be a string")
                resolved_name = (
                    raw_name
                    if isinstance(raw_name, str) and raw_name.strip()
                    else (raw_id if isinstance(raw_id, str) and raw_id.strip() else "")
                )
                if not resolved_name:
                    raise ValueError(
                        "Registry detail response must include a non-empty string name or id"
                    )
                # A UUID resolves to its canonical name, but a namespaced ID asked
                # for by name has one possible answer: a name or a namespaced id
                # that says a different server must not be presented as the one
                # that was requested. A UUID id is not a second identity, so it is
                # left alone.
                if "/" in name:
                    requested = name.strip().lower()
                    if resolved_name.strip().lower() != requested:
                        raise ValueError(
                            "Registry detail response named a different server"
                        )
                    if (
                        isinstance(raw_id, str)
                        and "/" in raw_id
                        and raw_id.strip().lower() != requested
                    ):
                        raise ValueError(
                            "Registry detail response id named a different server"
                        )

                text_fields = [
                    item.get("description"),
                    config.get("command"),
                    metadata.get("author"),
                    item.get("repository", metadata.get("repository")),
                    metadata.get("version"),
                ]
                if any(
                    value is not None and not isinstance(value, str)
                    for value in text_fields
                ):
                    raise ValueError("Registry detail text fields must be strings")
                description, command, author, repository, version = (
                    "" if value is None else value for value in text_fields
                )

                return MCPServerInfo(
                    name=resolved_name,
                    description=description,
                    command=command,
                    args=args,
                    url=(
                        config["url"]
                        if is_acceptable_remote_url(config.get("url"))
                        else ""
                    ),
                    registry="official",
                    tags=tags,
                    author=author,
                    repository=repository,
                    version=version,
                    install_command="",
                )
            except (requests.RequestException, ValueError):
                pass

        # Return first partial match if no exact match found
        if results:
            return replace(results[0], partial_match=True)

        return None


def format_server_list(servers: list[MCPServerInfo]) -> str:
    """
    Format a list of servers for display.

    Args:
        servers: List of MCPServerInfo objects

    Returns:
        Formatted string
    """
    if not servers:
        return "No servers found."

    output = []
    for i, server in enumerate(servers, 1):
        output.append(f"{i}. **{server.name}** ({server.registry})")
        output.append(f"   {server.description}")
        if server.tags:
            output.append(f"   Tags: {', '.join(server.tags)}")
        if server.repository:
            output.append(f"   Repository: {server.repository}")
        if server.install_command:
            output.append(f"   Install: `{server.install_command}`")
        output.append("")

    return "\n".join(output)


def format_server_details(server: MCPServerInfo) -> str:
    """
    Format detailed server information for display.

    Args:
        server: MCPServerInfo object

    Returns:
        Formatted string
    """
    output = [
        f"# {server.name}",
        "",
        f"**Description:** {server.description}",
        "",
    ]
    if server.partial_match:
        # The registry matches any part of a name: "nope" finds "actionopen".
        output[:0] = [
            "Found no server with exactly that name. This is the first one whose "
            "name contains it; search for the name to see the others.",
            "",
        ]

    if server.registry:
        output.append(f"**Registry:** {server.registry}")
    if server.author:
        output.append(f"**Author:** {server.author}")
    if server.version:
        output.append(f"**Version:** {server.version}")
    if server.repository:
        output.append(f"**Repository:** {server.repository}")

    output.append("")

    if server.tags:
        output.append(f"**Tags:** {', '.join(server.tags)}")
        output.append("")

    if server.install_command:
        output.append("## Installation")
        output.append("")
        output.append(f"```bash\n{server.install_command}\n```")
        output.append("")

    if server.command:
        output.append("## Configuration")
        output.append("")
        output.append("```toml")
        output.append("[[mcp.servers]]")
        output.append(f'name = "{server.name}"')
        output.append("enabled = true")
        output.append(f'command = "{server.command}"')
        if server.args:
            output.append(f"args = {json.dumps(server.args)}")
        output.append("```")
    elif server.url:
        output.append("## Configuration")
        output.append("")
        output.append("```toml")
        output.append("[[mcp.servers]]")
        output.append(f'name = "{server.name}"')
        output.append("enabled = true")
        output.append(f"url = {json.dumps(server.url, ensure_ascii=False)}")
        if server.transport:
            output.append(f'transport = "{server.transport}"')
        if server.headers:
            from .imports import _CREDENTIAL_NAME_RE, _mask_value

            if any(
                _CREDENTIAL_NAME_RE.search(name)
                or name.casefold() not in server.public_headers
                for name in server.headers
            ):
                output.append(
                    "# Replace masked header values (*** or Bearer ***) before use."
                )
            headers = tomlkit.inline_table()
            headers.update(
                {
                    # Mask credential names, and any header the registry did not
                    # explicitly declare public (isSecret: false).
                    name: _mask_value(value)
                    if _CREDENTIAL_NAME_RE.search(name)
                    or name.casefold() not in server.public_headers
                    else value
                    for name, value in server.headers.items()
                }
            )
            output.append(f"headers = {headers.as_string()}")
        output.append("```")

    if server.missing_requirements:
        output.append("")
        output.append("## Required configuration")
        output.append("")
        output.append(
            "The registry entry does not provide: "
            + ", ".join(server.missing_requirements)
            + ". Load this server with an explicit `url`/`headers` override."
        )

    return "\n".join(output)
