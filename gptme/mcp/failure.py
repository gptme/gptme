"""Say why an MCP server could not be used."""

from __future__ import annotations

import re
import shlex
import ssl
from builtins import BaseExceptionGroup
from typing import TYPE_CHECKING

import httpx

from .imports import needs_scrub, scrub_error

if TYPE_CHECKING:
    from logging import Logger

    from ..config import Config, MCPServerConfig


def log_server_failure(
    logger: Logger,
    server: MCPServerConfig,
    error: BaseException,
    connected: bool,
    from_config_files: bool,
    config: Config,
) -> None:
    """Log one error line for a server that failed, scrubbed if it was imported.

    ``from_config_files`` is False when the caller passed the servers itself.
    ``mcp test`` reads the config files, so it does not know a server that a
    protocol host or only this conversation supplied. It can also only explain
    a failed connection, not what came after it. Where it can't help, the error
    keeps its traceback.
    """
    name = server.name
    chat_mcp = config.chat.mcp if config.chat else None
    hint = (
        from_config_files
        and not connected
        and not (chat_mcp and any(s.name == name for s in chat_mcp.servers))
    )
    logger.error(
        "Failed to %s MCP server %s: %s%s",
        "load the tools of" if connected else "connect to",
        name,
        scrub_error(error, name) or type(error).__name__,
        f". To see why, run: gptme-util mcp test {shlex.quote(name)}" if hint else "",
        exc_info=not hint and not needs_scrub(name),
    )
    if hint:  # otherwise the error above has the traceback
        logger.debug("MCP connection failure", exc_info=not needs_scrub(name))


def leaf_errors(error: BaseException) -> list[BaseException]:
    """The single errors inside an exception group, or the error itself."""
    if isinstance(error, BaseExceptionGroup):
        return [leaf for sub in error.exceptions for leaf in leaf_errors(sub)]
    return [error]


def _is_tls_verification_error(error: BaseException) -> bool:
    """True if this exception (or a nested cause) is a TLS cert verify failure."""
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, ssl.SSLCertVerificationError):
            return True
        text = str(current).upper()
        if "CERTIFICATE_VERIFY_FAILED" in text or "CERTIFICATE VERIFY FAILED" in text:
            return True
        current = current.__cause__ or current.__context__
    return False


_TLS_VERIFICATION_MESSAGE = (
    "MCP HTTPS TLS verification failed: {reason}. Check the certificate's "
    "validity and that its hostname matches the URL. If the certificate is "
    "self-signed or issued by a private CA, set SSL_CERT_FILE to a CA bundle "
    "that includes the issuing CA."
)


def _www_authenticate_field(header: str, field_name: str) -> str | None:
    """Return a WWW-Authenticate parameter value, quoted or unquoted."""
    # Consume whole quoted strings even for unrelated parameters, so a field
    # name inside a realm/error description cannot masquerade as a parameter.
    quoted = r'"(?:\\.|[^"\\])*"'
    for match in re.finditer(
        rf"(?:^|[\s,]){re.escape(field_name)}\s*=\s*"
        rf'(?:({quoted})|([^\s,"]+))|{quoted}',
        header,
        re.IGNORECASE,
    ):
        if match.group(1) is not None:
            return re.sub(r"\\(.)", r"\1", match.group(1)[1:-1])
        if match.group(2) is not None:
            return match.group(2)
    return None


_HTTP_AUTH_FAILURE_MESSAGE = (
    "MCP HTTP authentication failed ({status}): the server rejected the request "
    "before MCP initialization. {detail}"
)
_HTTP_AUTH_NO_OAUTH_DETAIL = (
    "gptme sent only the configured [mcp.servers.headers] values (for example "
    'Authorization = "Bearer <token>") and did not run the MCP OAuth '
    "authorization-code flow."
)
_HTTP_AUTH_OAUTH_FAILED_DETAIL = (
    "gptme ran the MCP OAuth authorization-code flow for this server and the "
    "request was still rejected; the cached token may be expired, revoked, or "
    "issued for a different resource."
)
_HTTP_AUTH_FORBIDDEN_DETAIL = (
    "The server refused access without asking for a sign-in. Check that your "
    "account is allowed to use it, and whether it needs an API key in "
    "[mcp.servers.headers]."
)
_HTTP_OAUTH_METADATA_NOTE = (
    " The server advertised OAuth protected-resource metadata in WWW-Authenticate."
)


def _http_auth_failure_message(
    status: int, www_auth: str | None, oauth_attempted: bool
) -> str | None:
    if status not in (401, 403):
        return None
    if not oauth_attempted:
        detail = _HTTP_AUTH_NO_OAUTH_DETAIL
    elif status == 403 and (
        _www_authenticate_field(www_auth or "", "error") != "insufficient_scope"
    ):
        # The SDK starts a sign-in only for a 401 or a missing scope.
        detail = _HTTP_AUTH_FORBIDDEN_DETAIL
    else:
        detail = _HTTP_AUTH_OAUTH_FAILED_DETAIL
    message = _HTTP_AUTH_FAILURE_MESSAGE.format(status=status, detail=detail)
    if www_auth and _www_authenticate_field(www_auth, "resource_metadata"):
        message += _HTTP_OAUTH_METADATA_NOTE
    return message


def _describe_http_error(error: BaseException, oauth_attempted: bool) -> str:
    """Describe the failure using trusted text, never request or server content."""
    if isinstance(error, httpx.HTTPStatusError):
        response = error.response
        if response.has_redirect_location:
            return (
                f"the server answered {response.status_code} with a redirect to "
                "another origin or method, which gptme does not follow"
            )
        return (
            _http_auth_failure_message(
                response.status_code,
                response.headers.get("www-authenticate"),
                oauth_attempted,
            )
            or (
                f"the server answered {response.status_code} "
                f"{httpx.codes.get_reason_phrase(response.status_code)}"
            ).rstrip()
        )
    # HTTPX/h11 exceptions can quote configured header values, and even a
    # response's reason phrase is server-controlled. URL redaction alone cannot
    # make that text safe. Keep the exception type and use fixed explanations.
    if isinstance(
        error, (httpx.ConnectError, ssl.SSLError)
    ) and _is_tls_verification_error(error):
        return _TLS_VERIFICATION_MESSAGE.format(
            reason="the server certificate could not be verified"
        )
    detail = ""
    if isinstance(error, httpx.LocalProtocolError):
        detail = "invalid HTTP request; check configured headers"
    elif isinstance(error, httpx.ConnectError):
        detail = "could not connect to the server"
    elif isinstance(error, httpx.TimeoutException):
        detail = "the request timed out"
    elif isinstance(error, httpx.RemoteProtocolError):
        detail = "the server sent an invalid HTTP response"
    return f"{type(error).__name__}: {detail}" if detail else type(error).__name__
