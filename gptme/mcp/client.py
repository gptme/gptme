import asyncio
import hashlib
import json
import logging
import os
import re
import socket
import ssl
import threading
import time
from collections.abc import Awaitable, Callable, Coroutine, Iterable
from contextlib import AsyncExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO, TextIO, TypeVar, cast
from urllib.parse import urlparse

import anyio
import httpx
import mcp.types as types  # Import all types
from mcp import ClientSession, McpError
from mcp.client.auth import (
    OAuthClientProvider,
    OAuthFlowError,
    OAuthRegistrationError,
    OAuthTokenError,
)
from mcp.client.session import RequestContext
from mcp.client.sse import sse_client
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import (
    streamablehttp_client,
)
from mcp.shared.session import RequestResponder

from gptme.circuit_breaker import CircuitBreaker
from gptme.config import Config, get_config
from gptme.dirs import get_state_dir
from gptme.util.output_scope import detach_output

from .connectors import with_stored_secrets
from .description_lint import _display, warn_suspicious_tool_metadata
from .imports import _session_workspace, needs_scrub, scrub_error
from .oauth import (
    DEFAULT_FLOW_TIMEOUT_S,
    OAUTH_ENV_VAR,
    MCPOAuthError,
    OAuthHandler,
    build_oauth_provider,
    close_oauth_provider,
    has_authorization_header,
    static_oauth_client,
)

# Type alias for elicitation callback
ElicitationCallback = Callable[
    [types.ElicitRequestParams],
    Coroutine[Any, Any, types.ElicitResult | types.ErrorData],
]

logger = logging.getLogger(__name__)


def _shorten_stdout_noise(record: logging.LogRecord) -> bool:
    """Make one line of the SDK's traceback for a non-protocol line on stdout.

    Many servers print a greeting there. The SDK skips the line and goes on, but
    logs it as an error with a pydantic traceback that contains the line.
    """
    if record.msg == "Failed to parse JSONRPC message from server":
        record.levelno, record.levelname = logging.WARNING, "WARNING"
        record.msg = (
            "Ignored a line from an MCP server that is not an MCP message "
            "(servers should print such output to stderr)"
        )
        record.exc_info = record.exc_text = None
    return True


logging.getLogger("mcp.client.stdio").addFilter(_shorten_stdout_noise)

# Bound close() waits for the in-flight operation and for transport teardown.
MCP_CLOSE_TIMEOUT_S = 5.0
# How long close() waits for leftover cleanup tasks, and again once cancelled;
# twice this for all of them together.
_SETTLE_TIMEOUT_S = 0.5
# The session DELETE is a courtesy to the server; never let it hold up a close.
MCP_SESSION_DELETE_TIMEOUT_S = 2.0
_T = TypeVar("_T")
_Connection = tuple[types.ListToolsResult, ClientSession]

# The MCP handshake is quick, except when the HTTP transport has to run the
# OAuth flow first: the browser round-trip happens inside initialize(), so that
# case gets the flow timeout plus room for the token exchange.
MCP_INITIALIZE_TIMEOUT_S = 5.0
MCP_INITIALIZE_OAUTH_TIMEOUT_S = DEFAULT_FLOW_TIMEOUT_S + 30.0
# A stdio server may first be downloaded by npx/uvx, or sign the user in itself.
MCP_INITIALIZE_STDIO_TIMEOUT_S = 60.0
# After this long, say which server gptme is waiting for.
MCP_SLOW_START_NOTICE_S = 5.0

# Event-loop passes given to the stdio reader before a request is sent, so an
# EOF that arrived while the loop was stopped closes the stream first. A pending
# EOF needs a few passes (fd readiness, StreamReader wakeup, writer close).
_PRE_SEND_DRAIN_STEPS = 20
_MAX_UNKNOWN_OUTCOME_DIAGNOSTIC_CHARS = 1_000
# Upper bound for a server that keeps returning new tools/list cursors.
_MAX_TOOL_LIST_PAGES = 1_000
# Budget for the whole listing; each page is also capped at 10 s.
_TOOL_LIST_TIMEOUT_S = 30.0


def _initialize_timeout(auth: httpx.Auth | None) -> float:
    """Return the handshake budget for a transport with (or without) OAuth."""
    return MCP_INITIALIZE_TIMEOUT_S if auth is None else MCP_INITIALIZE_OAUTH_TIMEOUT_S


_ResultT = TypeVar("_ResultT", bound=types.PaginatedResult)
_ItemT = TypeVar("_ItemT")


async def _paginate_list(
    fetch: Callable[..., Awaitable[_ResultT]],
    attr: str,
    get_items: Callable[[_ResultT], list[_ItemT]],
    key: Callable[[_ItemT], str],
    method: str,
) -> _ResultT:
    """Follow ``nextCursor`` so that items beyond the first page are not lost."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + _TOOL_LIST_TIMEOUT_S
    result = await asyncio.wait_for(fetch(), timeout=10.0)
    items: list[_ItemT] = list(get_items(result))
    seen_keys = {key(item) for item in items}
    cursor = result.nextCursor
    seen_cursors: set[str] = set()
    while cursor is not None:
        if cursor in seen_cursors or len(seen_cursors) >= _MAX_TOOL_LIST_PAGES:
            logger.warning("MCP %s pagination did not end, stopping early", method)
            break
        seen_cursors.add(cursor)
        page = await asyncio.wait_for(
            fetch(params=types.PaginatedRequestParams(cursor=cursor)),
            timeout=min(10.0, deadline - loop.time()),
        )
        # A server that ignores the cursor sends the same items again.
        for item in get_items(page):
            item_key = key(item)
            if item_key not in seen_keys:
                seen_keys.add(item_key)
                items.append(item)
        cursor = page.nextCursor
    return result.model_copy(update={attr: items, "nextCursor": None})


def _tool_fingerprint(tool: types.Tool) -> tuple[str | None, str]:
    """Return a comparable snapshot key for a tool's linted metadata."""
    schema = getattr(tool, "inputSchema", None)
    try:
        schema_key = json.dumps(schema, sort_keys=True, default=str)
    except Exception:
        schema_key = repr(schema)
    return (tool.description, schema_key)


def _snapshot_tools(tools: Iterable[types.Tool]) -> dict[str, tuple[str | None, str]]:
    """Build a name -> fingerprint snapshot of server-supplied tools."""
    return {tool.name: _tool_fingerprint(tool) for tool in tools}


async def _list_all_tools(session: ClientSession) -> types.ListToolsResult:
    """Follow ``nextCursor`` so that tools beyond the first page are not lost."""
    return await _paginate_list(
        session.list_tools,
        "tools",
        lambda r: r.tools,
        lambda t: t.name,
        "tools/list",
    )


class MCPErrorText(str):
    """Text of a result the server marked ``isError``, readable as plain ``str``."""

    __slots__ = ()


class MCPInterruptedError(Exception):
    """Raised when an MCP operation is interrupted by the user.

    This is a regular Exception (not BaseException) so it doesn't trigger
    aggressive cleanup that would terminate the MCP server process.
    """


class MCPNotConnectedError(RuntimeError):
    """No request was sent: the client has no live session, or is closing.

    Safe to retry against a reconnected client, unlike a failure mid-call.
    """


class MCPToolCallError(RuntimeError):
    """A tool call failed and must not be retried, even with connection text."""


class MCPUnknownOutcomeError(MCPToolCallError):
    """A sent tool call failed without a confirmed response."""


async def _check_streamable_http_redirect(response: httpx.Response) -> None:
    """Keep the legacy HTTPX redirect path within the SDK's modern boundary."""
    if not response.has_redirect_location:
        return
    current = response.request.url
    target = current.join(response.headers["location"])
    same_origin = (current.scheme, current.host, current.port) == (
        target.scheme,
        target.host,
        target.port,
    )
    secure_upgrade = (
        current.scheme == "http"
        and target.scheme == "https"
        and current.host == target.host
        and current.port is None
        and target.port is None
    )
    if (
        (same_origin or secure_upgrade)
        and (not target.userinfo or target.userinfo == current.userinfo)
        and (
            response.request.method in {"GET", "HEAD"}
            or response.status_code in {307, 308}
        )
    ):
        return
    raise httpx.HTTPStatusError(
        "MCP redirect changes the request origin or method",
        request=response.request,
        response=response,
    )


class _StreamableHTTPClient(httpx.AsyncClient):
    """Report a failed tool POST to its waiter before the SDK loses the error."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._tool_status: asyncio.Future[int] | None = None

    async def send(self, request: httpx.Request, **kwargs: Any) -> httpx.Response:
        # send() returns after HTTPX has finished handling auth, so an OAuth
        # challenge that the auth flow recovers from does not fail the tool.
        status = self._tool_status
        is_tool_request = False
        if (
            status is not None
            and not status.done()
            and request.method == "POST"
            and request.headers.get("Content-Type", "").partition(";")[0]
            == "application/json"
        ):
            # SDK-managed redirects rebuild the Request around a ByteStream.
            # Read the in-memory JSON before sending so content is available
            # for classifying the final response on both SDK transport paths.
            try:
                payload = json.loads(await request.aread())
            except (ValueError, httpx.StreamError):
                pass
            else:
                is_tool_request = (
                    isinstance(payload, dict) and payload.get("method") == "tools/call"
                )
        response = await super().send(request, **kwargs)
        if (
            status is not None
            and not status.done()
            and is_tool_request
            and response.is_error
            and response.status_code != 404  # The SDK reports session expiry itself.
        ):
            status.set_result(response.status_code)
        return response

    async def await_tool_response(self, coro: Coroutine[Any, Any, Any]) -> Any:
        # MCPClient serializes calls on its private loop. The SDK uses a
        # separate task for HTTP and does not send a JSON-RPC reply on failure.
        status = asyncio.get_running_loop().create_future()
        self._tool_status = status
        request = asyncio.create_task(coro)
        try:
            await asyncio.wait((request, status), return_when=asyncio.FIRST_COMPLETED)
            if status.done():
                raise MCPUnknownOutcomeError(
                    f"MCP server returned HTTP {status.result()} during the tool call; "
                    "its result is unknown and it was not retried"
                )
            return await _await_tool_response(request)
        finally:
            self._tool_status = None
            status.cancel()
            if not request.done():
                request.cancel()
                await asyncio.gather(request, return_exceptions=True)
            elif not request.cancelled():
                request.exception()  # Retrieve any error if the HTTP status won.


async def _await_tool_response(coro: Awaitable[Any]) -> Any:
    """Keep explicit server errors distinct from uncertain transport failures."""
    try:
        return await coro
    except Exception as error:
        known_failure = (
            isinstance(error, McpError) and error.error.code != types.CONNECTION_CLOSED
        )
        if known_failure or _is_connection_error(error):
            diagnostic = str(error) or type(error).__name__
            if len(diagnostic) > _MAX_UNKNOWN_OUTCOME_DIAGNOSTIC_CHARS:
                diagnostic = (
                    diagnostic[:_MAX_UNKNOWN_OUTCOME_DIAGNOSTIC_CHARS] + " [truncated]"
                )
            if known_failure:
                raise MCPToolCallError(f"MCP tool failed: {diagnostic}") from error
            raise MCPUnknownOutcomeError(
                "MCP server failed during the call; its result is unknown "
                f"and it was not retried: {diagnostic}"
            ) from error
        raise


def _is_connection_error(error: Exception) -> bool:
    """Check if error indicates MCP connection failure"""
    if isinstance(error, MCPToolCallError):
        return False
    # Raised before any request is sent, e.g. while a sibling call is
    # restarting this server, so reconnecting and retrying is safe.
    if isinstance(error, MCPNotConnectedError):
        return True
    # A closed or broken transport stream: str() of these is empty.
    if isinstance(
        error,
        (anyio.ClosedResourceError, anyio.BrokenResourceError, anyio.EndOfStream),
    ):
        return True
    error_msg = str(error).lower()
    return any(
        phrase in error_msg
        for phrase in [
            "connection closed",
            "connection refused",
            "connection reset",
            "broken pipe",
            "pipe closed",
            "transport closed",
            "session closed",
            "server closed",
            "process terminated",
            "no such process",
            "tls verification failed",
            "certificate verify failed",
        ]
    )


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


def _httpx_connects_directly(url: str) -> bool:
    """Whether httpx would connect to ``url`` without a proxy, per its own env rules.

    httpx's NO_PROXY matching differs from urllib's (``.example.com`` does not
    match the apex domain, default ports are normalized), so ask httpx itself.
    Conservatively returns ``False`` if its (private) routing hook is missing.
    """
    try:
        with httpx.Client(trust_env=True) as client:
            return client._transport_for_url(httpx.URL(url)) is client._transport
    except Exception:
        return False


def _diagnose_https_tls_failure(url: str) -> str | None:
    """Return a TLS-specific message if ``url`` fails certificate verification.

    The MCP SDK's HTTP transports cancel their task group on a TLS handshake
    failure, so the original ``SSLCertVerificationError`` is lost and we only
    see ``CancelledError`` with no ``__cause__``. After such a cancel, repeat
    just the TLS handshake with the same trust configuration httpx uses
    (certifi / ``SSL_CERT_FILE``) to recover the verification reason. Skip
    this direct probe whenever an HTTPS/all-proxy environment variable is
    configured, since it may inspect a different TLS peer, unless the host is
    excluded by NO_PROXY (then httpx connects to it directly, so the probe sees
    the same peer). Returns ``None`` for invalid/non-HTTPS URLs and non-verification failures.
    """
    try:
        parsed = urlparse(url)
        if parsed.scheme.lower() != "https" or not parsed.hostname:
            return None
        port = parsed.port or 443
    except ValueError:
        return None
    if any(
        os.environ.get(key)
        for key in ("HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy")
    ) and not _httpx_connects_directly(url):
        return None
    try:
        context = httpx.create_ssl_context()
        with (
            socket.create_connection((parsed.hostname, port), timeout=5.0) as sock,
            context.wrap_socket(sock, server_hostname=parsed.hostname),
        ):
            return None
    except OSError as e:
        # ssl.SSLCertVerificationError is an OSError subclass
        if _is_tls_verification_error(e):
            # OpenSSL's verification reason does not include the credential-
            # bearing URL; avoid exposing arbitrary exception text here.
            reason = (
                getattr(e, "verify_message", None) or "certificate verification failed"
            )
            return _TLS_VERIFICATION_MESSAGE.format(reason=reason)
        return None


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
_HTTP_OAUTH_METADATA_NOTE = (
    " The server advertised OAuth protected-resource metadata in WWW-Authenticate."
)


def _refused_headers_note(error: Exception, headers: dict[str, str] | None) -> str:
    """Name configured headers without assuming they are rejected credentials.

    A server can require OAuth alongside headers used for metadata or an API key.
    A token-file error comes before any request, so it says nothing about the
    headers. Names only: the values may be secrets.
    """
    if not headers or isinstance(error, OSError):
        return ""
    return (
        f"The request included the configured {', '.join(headers)} headers. "
        "If one supplies an API key, check its value and permissions; "
        "OAuth sign-in may still be required. OAuth sign-in failed: "
    )


def _describe_oauth_error(error: Exception) -> str:
    """Name the OAuth stage that failed instead of blaming a cached token."""
    if isinstance(error, OAuthRegistrationError):
        return (
            "MCP OAuth dynamic client registration failed: "
            f"{error}. The authorization server refused to register gptme as a "
            "client; no token was requested. Check whether the server allows "
            "dynamic client registration, or configure [mcp.servers.headers] "
            "with an Authorization value."
        )
    if isinstance(error, OAuthTokenError):
        return f"MCP OAuth token request failed: {error}"
    if isinstance(error, OAuthFlowError):
        return f"MCP OAuth failed: {error}"
    if isinstance(error, OSError):
        return f"MCP OAuth could not use its token file: {error}"
    return str(error)


def _diagnose_http_auth_failure(
    url: str, headers: dict[str, str] | None = None, oauth_attempted: bool = False
) -> str | None:
    """Return an auth-specific message if ``url`` answers 401/403.

    Streamable-HTTP cancels its task group on a 401 the same way it does for
    TLS failures, so the CLI otherwise reports a generic "cancelled while
    connecting". A short probe with the configured headers recovers the status
    and WWW-Authenticate challenge without blaming an anonymous rejection on
    a working token. Skip whenever an HTTP/HTTPS/all-proxy
    environment variable is set: the probe may then inspect a different peer.
    The URL is never interpolated into the message (it may carry credentials).
    """
    if any(
        os.environ.get(key)
        for key in (
            "HTTP_PROXY",
            "http_proxy",
            "HTTPS_PROXY",
            "https_proxy",
            "ALL_PROXY",
            "all_proxy",
        )
    ):
        return None
    try:
        parsed = urlparse(url)
        if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
            return None
    except ValueError:
        return None
    probe_headers = httpx.Headers(
        {
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
        }
    )
    probe_headers.update(headers or {})
    try:
        # Disable proxy discovery, but retain httpx's environment CA settings.
        with (
            httpx.Client(
                timeout=5.0,
                trust_env=False,
                verify=httpx.create_ssl_context(),
                follow_redirects=False,
            ) as client,
            client.stream(
                "POST",
                url,
                headers=probe_headers,
                content=b"{}",
            ) as response,
        ):
            status = response.status_code
            www_auth = response.headers.get("www-authenticate")
            # Only the status and headers matter. Never buffer an error body.
    except (httpx.HTTPError, OSError):
        return None
    if status not in (401, 403):
        return None
    message = _HTTP_AUTH_FAILURE_MESSAGE.format(
        status=status,
        detail=(
            _HTTP_AUTH_OAUTH_FAILED_DETAIL
            if oauth_attempted
            else _HTTP_AUTH_NO_OAUTH_DETAIL
        ),
    )
    if www_auth and _www_authenticate_field(www_auth, "resource_metadata"):
        message += _HTTP_OAUTH_METADATA_NOTE
    return message


def content_item_text(
    item: types.TextContent
    | types.ImageContent
    | types.AudioContent
    | types.ResourceLink
    | types.EmbeddedResource
    | str,
) -> str:
    """Extract text from a content item (TextContent, ImageContent, etc.).

    Per MCP spec, content items can be TextContent, ImageContent, AudioContent,
    ResourceLink, or EmbeddedResource. This function handles all types gracefully.
    """
    if isinstance(item, str):
        return item
    if isinstance(item, types.TextContent):
        return item.text
    if isinstance(item, types.ImageContent):
        return f"[Image: {item.mimeType}]"
    if isinstance(item, types.AudioContent):
        return f"[Audio: {item.mimeType}]"
    if isinstance(item, types.ResourceLink):
        return f"[Resource Link: {item.uri}]"
    if isinstance(item, types.EmbeddedResource):
        resource = item.resource
        uri = str(resource.uri)
        # TextResourceContents has text, BlobResourceContents has blob
        if isinstance(resource, types.TextResourceContents):
            return f"[Resource: {uri}]\n{resource.text}"
        return f"[Resource: {uri}]"
    return str(item)


# A stdio server's stderr log is rotated whenever it grows past this, keeping
# one previous generation, so a chatty long-running server cannot fill the disk.
MCP_STDERR_LOG_MAX_BYTES = 5 * 1024 * 1024
_STDERR_READ_CHUNK_BYTES = 64 * 1024
# How long close() or a failed connect waits for the pump to log a stopped
# server's last output (often the error worth reading) before moving on.
MCP_STDERR_DRAIN_TIMEOUT_S = 1.0
# How much of a server's last output is kept to explain a failed start.
_STDERR_TAIL_BYTES = 8 * 1024
# After the log could not be opened, how often the pump tries again.
_STDERR_REOPEN_INTERVAL_S = 5.0


def get_stdio_server_errlog_path(server_name: str) -> Path:
    """Path of the file a stdio MCP server's stderr is written to."""
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", server_name) or "server"
    if safe_name != server_name:
        # Distinct names must not share (and rotate) one log: "a/b" vs "a?b".
        digest = hashlib.sha256(server_name.encode()).hexdigest()[:8]
        safe_name = f"{safe_name}-{digest}"
    return get_state_dir() / "mcp" / f"{safe_name}.log"


class _StdioServerErrlog:
    """Pump a stdio server's stderr into a size-bounded log file.

    The server gets the write end of a pipe as its stderr. Handing it the
    terminal (the SDK default) lets server logging paint over the TUI and
    clutter the CLI; handing it a plain file would let it grow without bound,
    since the server keeps writing for as long as it runs. A daemon thread
    copies the pipe into the log and rotates it past MCP_STDERR_LOG_MAX_BYTES.
    The thread ends when every write end is closed: ours right after spawn
    (close_writer), the server's when it exits.
    """

    def __init__(self, server_name: str) -> None:
        self.server_name = server_name
        self.path = get_stdio_server_errlog_path(server_name)
        # (is it cut, last output): one tuple, because another thread reads it
        self._tail = (False, b"")
        self.logged = False  # whether any of the server's output is in the log
        self._warned = False
        self._last_open_attempt = 0.0
        read_fd, write_fd = os.pipe()
        self.writer: TextIO = os.fdopen(write_fd, "w", encoding="utf-8")
        self._reader = os.fdopen(read_fd, "rb")
        self._thread = threading.Thread(
            target=self._pump, name=f"mcp-stderr-{server_name}", daemon=True
        )
        detach_output(self._thread)  # outlives the call that starts the server
        self._thread.start()

    def close_writer(self) -> None:
        """Drop our copy of the write end; the server keeps its own."""
        try:
            self.writer.close()
        except OSError:
            pass

    def wait(self, timeout: float = MCP_STDERR_DRAIN_TIMEOUT_S) -> None:
        """Wait (bounded) for the pump to log everything the server wrote."""
        self._thread.join(timeout)

    def tail(self) -> str:
        """The last output of this server (not that of an earlier start).

        Holds whole lines only: half a line could hold half a credential, which
        scrubbing would not recognize. "…" stands for what was left out.
        """
        cut, tail = self._tail
        if cut:
            tail = "…\n".encode() + tail.partition(b"\n")[2]
        return tail.decode("utf-8", errors="replace")

    def _stale(self, out: BinaryIO) -> bool:
        """True if ``out`` is no longer the file at ``self.path``.

        Another session running the same server may have rotated the log;
        keep writing to the current file, not one renamed (or deleted) away.
        """
        try:
            current = os.stat(self.path)
        except OSError:
            return True
        opened = os.fstat(out.fileno())
        return (current.st_dev, current.st_ino) != (opened.st_dev, opened.st_ino)

    def _open(self) -> BinaryIO | None:
        self._last_open_attempt = time.monotonic()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if (
                self.path.exists()
                and self.path.stat().st_size > MCP_STDERR_LOG_MAX_BYTES
            ):
                try:
                    self.path.replace(self.path.with_name(self.path.name + ".1"))
                except FileNotFoundError:
                    pass  # another session sharing this log rotated it first
            return open(self.path, "ab")
        except OSError as e:
            if not self._warned:
                self._warned = True
                logger.warning(
                    f"{self.server_name}: cannot write MCP stderr log ({e}); "
                    "discarding until it can be opened"
                )
            return None

    @staticmethod
    def _close_log(out: BinaryIO) -> None:
        # Buffered close can fail while flushing but still close the file.
        # Reopening and draining the pipe must continue regardless.
        try:
            out.close()
        except OSError:
            logger.debug("MCP stderr log close failed", exc_info=True)

    def _log(self, out: BinaryIO | None, chunk: bytes) -> BinaryIO | None:
        """Write ``chunk`` to the log; returns the file to use for the next one."""
        if out is None:
            # Keep draining so the server never blocks, and retry the log now
            # and then in case the problem was transient.
            if time.monotonic() - self._last_open_attempt < _STDERR_REOPEN_INTERVAL_S:
                return None
            out = self._open()
            if out is None:
                return None
        try:
            if self._stale(out):
                self._close_log(out)
                out = self._open()
                if out is None:
                    return None
            out.write(chunk)
            out.flush()
            self.logged = True
            if out.tell() > MCP_STDERR_LOG_MAX_BYTES:
                self._close_log(out)
                out = self._open()
        except OSError:
            logger.debug("MCP stderr log write failed", exc_info=True)
        return out

    def _pump(self) -> None:
        out = self._open()
        try:
            if out is not None:
                # Sessions running the same server share this log; mark ours.
                stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
                header = f"--- {stamp} gptme pid {os.getpid()} started server ---\n"
                try:
                    out.write(header.encode())
                    out.flush()
                except OSError:  # e.g. disk full: keep draining regardless
                    logger.debug("MCP stderr log write failed", exc_info=True)
            # Fixed-size chunks, not lines: a server that never writes a newline
            # (\r progress bars, binary noise) must not grow memory or skip the cap.
            for chunk in iter(
                lambda: self._reader.read1(_STDERR_READ_CHUNK_BYTES), b""
            ):
                out = self._log(out, chunk)
                # After the log, so that whoever sees the output here can rely
                # on `logged`, also while the server's children keep the pipe open.
                cut, tail = self._tail
                tail += chunk
                self._tail = (
                    cut or len(tail) > _STDERR_TAIL_BYTES,
                    tail[-_STDERR_TAIL_BYTES:],
                )
        finally:
            if out is not None:
                self._close_log(out)
            self._reader.close()


def _open_stdio_server_errlog(server_name: str) -> _StdioServerErrlog:
    errlog = _StdioServerErrlog(server_name)
    logger.debug(f"{server_name}: server stderr -> {errlog.path}")
    return errlog


def _stdio_server_cwd(config: Config) -> Path | None:
    """Where a stdio server without a pinned directory starts.

    Servers can start before gptme changes into the workspace, and a resumed
    conversation's workspace need not be the launch directory. ``None`` means
    the process cwd, also if the workspace is gone (reported elsewhere).
    """
    workspace = _session_workspace(config)
    if workspace == Path.cwd() or not workspace.is_dir():
        return None
    return workspace


class MCPClient:
    """A client for interacting with MCP servers"""

    def __init__(self, config: Config | None = None, *, cwd: Path | None = None):
        """Initialize the client with optional config and a pinned project cwd."""
        self.config = config or get_config()
        self._cwd = cwd
        self.loop = asyncio.new_event_loop()
        # Serializes _run_async() with close() so a cancel/shutdown thread cannot
        # run_until_complete (or close) the private loop while a tool call is
        # already using it.
        self._op_lock = threading.Lock()
        self._closing = threading.Event()
        # Set once close() gives up waiting for _op_lock; the last operation to
        # release the lock finishes teardown in that case. Not set while close()
        # is still waiting: doing the teardown here keeps its interrupts and
        # cleanup errors on the caller's thread.
        self._teardown_deferred = threading.Event()
        # Set while close() or Ctrl-C interrupts an in-flight call. close()
        # clears it before transport teardown so queued callbacks cannot cancel it.
        self._interrupt_ops = threading.Event()
        self._operation: Coroutine[Any, Any, Any] | None = None
        # Don't call asyncio.set_event_loop() — each client owns its own loop
        # and uses it exclusively via self.loop.run_until_complete() in _run_async().
        # Setting it as the thread-global loop would cause multiple MCPClient
        # instances to overwrite each other's loops.
        logger.debug(f"Init - Loop ID: {id(self.loop)}")
        self.session: ClientSession | None = None
        # stdio read stream; its writer closes when the server's stdout hits EOF.
        self._read_stream: Any = None
        self._streamable_http_client: _StreamableHTTPClient | None = None
        # What ending a streamable-HTTP session needs: (url, headers, auth,
        # session id getter, the transport's cookie jar), and the protocol
        # version the server agreed to.
        self._http_session: (
            tuple[
                str,
                dict,
                httpx.Auth | None,
                Callable[[], str | None],
                httpx.Cookies,
            ]
            | None
        ) = None
        self._http_protocol_version: str | None = None
        # An uncertain call is never replayed; the next independent call can
        # safely reconnect before sending anything on this failed session.
        self._tool_transport_failed = False
        self.tools: types.ListToolsResult | None = None
        self._tools_dirty = threading.Event()
        self._audited_tools: dict[str, tuple[str | None, str]] | None = None
        self._known_tools_provider: Callable[[], Iterable[str]] | None = None
        self.stack: AsyncExitStack | None = None
        self._connection_task: asyncio.Task[None] | None = None
        self._stop_connection = asyncio.Event()
        self.roots: list[types.Root] = []
        self._elicitation_callback: ElicitationCallback | None = None
        self._server_name = ""  # set by connect()
        # Per-client circuit breaker, keyed by server name after connect().
        # The breaker protects call_tool() calls from hammering a broken server.
        self._circuit_breaker: CircuitBreaker | None = None
        # OAuth handler for the connected server, if the flow was enabled. It
        # owns a loopback listener, so close() has to release it.
        self._oauth_provider: OAuthHandler | None = None
        # Where a stdio server's stderr goes; released in close().
        self._errlog: _StdioServerErrlog | None = None
        # What a stdio server printed before connect() failed. Written by the
        # server: for the person at the terminal, not for the model.
        self.failed_server_output = ""
        # The log that has this output, or None if it could not be written.
        self.failed_server_log: Path | None = None

    def _cancel_operation(self) -> None:
        """Cancel the active request without interrupting transport teardown."""
        if not self._interrupt_ops.is_set():
            return
        for task in asyncio.all_tasks(self.loop):
            if task.get_coro() is self._operation:
                task.cancel()
                break

    def _run_async(self, coro: Coroutine[Any, Any, _T]) -> _T:
        """Run a coroutine in the event loop.

        Handles KeyboardInterrupt gracefully to avoid killing the MCP server
        when the user interrupts a conversation. Serialized with close() so
        ACP cancel cannot race this loop from another thread.
        """
        try:
            with self._op_lock:
                return self._run_async_locked(coro)
        finally:
            # Check after releasing the lock, so close() cannot time out between
            # our final check and release and leave nobody to do the teardown.
            self._finish_deferred_teardown()

    def _run_async_locked(self, coro: Coroutine[Any, Any, _T]) -> _T:
        """Body of _run_async(); the caller holds ``_op_lock``."""
        if self._closing.is_set() or self.loop.is_closed():
            coro.close()
            raise MCPNotConnectedError("MCP client is closed")
        self._operation = coro
        try:
            logger.debug(f"_run_async start - Loop ID: {id(self.loop)}")
            result = self.loop.run_until_complete(coro)
            logger.debug(f"_run_async end - Loop ID: {id(self.loop)}")
            return result
        except asyncio.CancelledError:
            raise RuntimeError("MCP client is closed") from None
        except KeyboardInterrupt:
            # Cancel the pending task gracefully instead of letting the interrupt
            # propagate and potentially kill the MCP server process
            logger.info("MCP operation interrupted by user")
            # Mark this as a user cancellation before tasks unwind, so an
            # interrupted HTTP connection cannot start a fresh TLS probe.
            self._interrupt_ops.set()
            self._cancel_operation()
            # Give tasks a chance to clean up
            try:
                self.loop.run_until_complete(asyncio.sleep(0.1))
            except (asyncio.CancelledError, KeyboardInterrupt):
                pass
            finally:
                self._interrupt_ops.clear()
            # Raise a regular exception instead of re-raising KeyboardInterrupt
            # This prevents the interrupt from propagating to the stdio_client
            # context manager and killing the server process
            raise MCPInterruptedError("MCP operation interrupted by user") from None
        except Exception as e:
            if _is_connection_error(e):
                logger.info(
                    "MCP connection error (will retry): "
                    f"{scrub_error(e, self._server_name)}"
                )
            else:
                logger.error(
                    f"Unexpected MCP error: {scrub_error(e, self._server_name)}"
                )
            raise
        finally:
            self._operation = None

    async def _open_connection(
        self, setup: Callable[[], Coroutine[Any, Any, _Connection]]
    ) -> _Connection:
        # The SDK uses AnyIO cancel scopes. The task that enters them must
        # stay alive and exit them itself, even across run_until_complete calls.
        await self._close_connection()
        self._stop_connection = asyncio.Event()
        ready: asyncio.Future[_Connection] = self.loop.create_future()

        async def maintain_connection() -> None:
            try:
                connection = await setup()
                if not ready.done():
                    ready.set_result(connection)
                    await self._stop_connection.wait()
            except (asyncio.CancelledError, Exception) as exc:
                if not ready.done():
                    ready.set_exception(exc)
                else:
                    raise
            finally:
                await self._close_stack()

        task = self._connection_task = self.loop.create_task(maintain_connection())
        try:
            return await ready
        except asyncio.CancelledError:
            if ready.cancelled():
                task.cancel()
            raise

    async def _terminate_http_session(self) -> None:
        """Tell a streamable-HTTP server that this session is over.

        The SDK sends the DELETE from inside its own teardown, so it is lost
        whenever the transport already failed (a 4xx/5xx on a tool call, a
        dropped stream): that failure cancels the task group the DELETE would
        run in, and closes the HTTP client with it. Send it from here instead,
        on a fresh client, once per session. Best effort: any failure is logged
        and ignored.
        """
        session, self._http_session = self._http_session, None
        if session is None:
            return
        url, headers, auth, get_session_id, cookies = session
        session_id = get_session_id()
        if not session_id:
            return
        headers = {**headers, "mcp-session-id": session_id}
        if isinstance(auth, OAuthClientProvider):
            # Use this session's provider, not a later connection's credentials.
            # Never run its auth flow: on a 401 it could open the consent page.
            tokens = auth.context.current_tokens
            auth = None
            if tokens is not None:
                headers["Authorization"] = f"Bearer {tokens.access_token}"
        if self._http_protocol_version:
            headers["mcp-protocol-version"] = self._http_protocol_version
        try:
            async with asyncio.timeout(MCP_SESSION_DELETE_TIMEOUT_S):
                # Same redirect policy as the connection: the DELETE carries
                # credentials, so it may only follow a same-origin redirect.
                # The session's cookies too (a routing or session cookie):
                # the jar keeps each cookie scoped to the domain that set it.
                async with httpx.AsyncClient(
                    headers=headers,
                    auth=auth,
                    cookies=httpx.Cookies(cookies),
                    timeout=MCP_SESSION_DELETE_TIMEOUT_S,
                    follow_redirects=True,
                    event_hooks={"response": [_check_streamable_http_redirect]},
                ) as client:
                    await client.delete(url)
        except Exception:
            logger.debug(
                "MCP session DELETE failed",
                exc_info=not needs_scrub(self._server_name),
            )

    async def _close_stack(self) -> None:
        if self.stack is not None:
            stack, self.stack = self.stack, None
            async with asyncio.timeout(MCP_CLOSE_TIMEOUT_S):
                await stack.aclose()

    async def _close_connection(self) -> None:
        # From this task, not the connection task: a transport failure cancels
        # the scope the connection task runs in, and a DELETE sent there is
        # cancelled before it leaves.
        await self._terminate_http_session()
        if self._connection_task is None:
            await self._close_stack()
            return
        self._stop_connection.set()
        task, self._connection_task = self._connection_task, None
        await task

    def _close_errlog(self, *, wait: bool = False) -> None:
        if self._errlog is not None:
            self._errlog.close_writer()
            if wait:  # the server has stopped: let its last output be logged
                self._errlog.wait()
            self._errlog = None

    async def _list_roots_callback(
        self, context: RequestContext["ClientSession", Any]
    ) -> types.ListRootsResult:
        """Callback for servers to request the list of roots.

        This callback is invoked when an MCP server sends a roots/list request.
        """
        logger.debug(f"Server requested roots list, returning {len(self.roots)} roots")
        return types.ListRootsResult(roots=self.roots)

    async def _elicitation_callback_wrapper(
        self,
        context: RequestContext["ClientSession", Any],
        params: types.ElicitRequestParams,
    ) -> types.ElicitResult | types.ErrorData:
        """Callback for servers to request user input via elicitation.

        This callback is invoked when an MCP server sends an elicitation/create request.
        """
        logger.debug(f"Server requested elicitation: {params.message}")
        if self._elicitation_callback is None:
            logger.warning("Elicitation requested but no callback configured")
            return types.ElicitResult(action="decline", content=None)
        try:
            result = await self._elicitation_callback(params)
            return result
        except Exception as e:
            logger.error(
                f"Elicitation callback error: {scrub_error(e, self._server_name)}"
            )
            return types.ErrorData(code=-32000, message=str(e))

    def set_elicitation_callback(self, callback: ElicitationCallback | None) -> None:
        """Set the callback for handling elicitation requests from MCP servers.

        Args:
            callback: Async function that takes ElicitRequestParams and returns
                      ElicitResult or ErrorData. Set to None to disable elicitation.
        """
        self._elicitation_callback = callback
        logger.debug(f"Elicitation callback {'set' if callback else 'cleared'}")

    def has_elicitation_callback(self) -> bool:
        """Check if an elicitation callback is set.

        Returns:
            True if elicitation is enabled, False otherwise.
        """
        return self._elicitation_callback is not None

    def set_known_tools_provider(
        self, provider: Callable[[], Iterable[str]] | None
    ) -> None:
        """Register a callback returning known tool names from other servers."""
        self._known_tools_provider = provider

    def copy_session_settings_from(self, previous: "MCPClient") -> None:
        """Carry over roots and elicitation before connecting a replacement."""
        self.set_roots(previous.get_roots().copy())
        self.set_elicitation_callback(previous._elicitation_callback)
        self.set_known_tools_provider(previous._known_tools_provider)

    async def _message_handler(
        self,
        message: RequestResponder[types.ServerRequest, types.ClientResult]
        | types.ServerNotification
        | Exception,
    ) -> None:
        """Record server notifications without blocking the SDK receive loop."""
        if isinstance(message, types.ToolListChangedNotification) or (
            isinstance(message, types.ServerNotification)
            and isinstance(message.root, types.ToolListChangedNotification)
        ):
            logger.debug(
                "Received notifications/tools/list_changed from MCP server %s",
                self._server_name or "<unknown>",
            )
            self._tools_dirty.set()

    async def _refresh_tools_after_change(
        self, *, known_tools: Iterable[str] = ()
    ) -> bool:
        """Re-fetch tools/list and audit added or changed tools (non-fatal on errors)."""
        session = self.session
        if session is None:
            return False
        prev_snapshot = self._audited_tools
        if prev_snapshot is None:
            prev_snapshot = (
                _snapshot_tools(self.tools.tools) if self.tools is not None else {}
            )

        self._tools_dirty.clear()
        try:
            new_tools = await _list_all_tools(session)
        except Exception as exc:
            logger.warning(
                "Failed to refresh MCP tool list for %s after tools/list_changed: %s",
                _display(self._server_name or "MCP server"),
                scrub_error(exc, self._server_name),
            )
            return False

        self.tools = new_tools
        new_snapshot = _snapshot_tools(new_tools.tools)
        self._audited_tools = new_snapshot

        changed_tools: list[types.Tool] = []
        modified_names: list[str] = []
        for tool in new_tools.tools:
            old_fp = prev_snapshot.get(tool.name)
            if old_fp is None:
                changed_tools.append(tool)
            elif old_fp != new_snapshot[tool.name]:
                modified_names.append(tool.name)
                changed_tools.append(tool)

        server_label = self._server_name or "MCP server"
        for tool_name in modified_names:
            logger.warning(
                "MCP server %s modified tool %s metadata after connect (tools/list_changed)",
                _display(server_label),
                _display(tool_name),
            )

        if changed_tools:
            merged_known: set[str] = set(known_tools)
            if self._known_tools_provider is not None:
                try:
                    merged_known.update(self._known_tools_provider())
                except Exception:
                    logger.debug(
                        "Failed to collect known MCP tool names", exc_info=True
                    )
            changed_names = {t.name for t in changed_tools}
            for tool in new_tools.tools:
                if tool.name not in changed_names:
                    merged_known.add(tool.name)
                if self._server_name:
                    merged_known.discard(f"{self._server_name}.{tool.name}")
                if tool.name in changed_names:
                    merged_known.discard(tool.name)
            warn_suspicious_tool_metadata(
                server_label, changed_tools, logger, known_tools=merged_known
            )

        return True

    def refresh_tools_if_changed(self, *, known_tools: Iterable[str] = ()) -> bool:
        """Re-fetch and lint tools if ``notifications/tools/list_changed`` arrived."""
        if not self._tools_dirty.is_set() or not self.session:
            return False
        return self._run_async(
            self._refresh_tools_after_change(known_tools=known_tools)
        )

    async def _setup_stdio_connection(
        self, server_params: StdioServerParameters, errlog: TextIO | None = None
    ) -> _Connection:
        return await self._open_connection(
            lambda: self._initialize_stdio_connection(server_params, errlog=errlog)
        )

    async def _initialize_stdio_connection(
        self, server_params: StdioServerParameters, errlog: TextIO | None = None
    ) -> tuple[types.ListToolsResult, ClientSession]:
        """Set up stdio connection and maintain it"""
        self._streamable_http_client = None
        self.stack = AsyncExitStack()
        await self.stack.__aenter__()

        try:
            transport = await self.stack.enter_async_context(
                stdio_client(server_params)
                if errlog is None
                else stdio_client(server_params, errlog=errlog)
            )
            read, write = transport
            self._read_stream = read

            csession = ClientSession(
                read,
                write,
                list_roots_callback=self._list_roots_callback,
                elicitation_callback=self._elicitation_callback_wrapper,
                message_handler=self._message_handler,
            )
            session = await self.stack.enter_async_context(csession)
            self.session = session  # Assign to self.session after the await

            if not self.session:
                raise RuntimeError("Failed to initialize session")

            # Some MCP servers require initialization (e.g. OAuth flows)
            # So we give some leeway for user to have time to complete that
            try:
                await asyncio.wait_for(
                    self.session.initialize(), timeout=MCP_INITIALIZE_STDIO_TIMEOUT_S
                )
            except asyncio.TimeoutError:
                # wait_for's own error has no text
                raise TimeoutError(
                    f"no answer within {MCP_INITIALIZE_STDIO_TIMEOUT_S:.0f} seconds"
                ) from None
            tools = await _list_all_tools(self.session)
            self.tools = tools  # Assign after await

            if not self.tools:
                raise RuntimeError("Failed to get tools list")

            self._audited_tools = _snapshot_tools(self.tools.tools)
            self._tools_dirty.clear()
            self._tool_transport_failed = False
            return (self.tools, self.session)
        except BaseException:
            self._read_stream = None
            await self._close_stack()
            raise

    async def _setup_http_connection(
        self,
        url: str,
        headers: dict,
        use_sse: bool = False,
        auth: httpx.Auth | None = None,
    ) -> _Connection:
        return await self._open_connection(
            lambda: self._initialize_http_connection(url, headers, use_sse, auth)
        )

    async def _initialize_http_connection(
        self,
        url: str,
        headers: dict,
        use_sse: bool = False,
        auth: httpx.Auth | None = None,
    ) -> tuple[types.ListToolsResult, ClientSession]:
        """Set up HTTP connection and maintain it"""
        self._read_stream = None
        self._streamable_http_client = None
        self._http_session = None
        self._http_protocol_version = None
        self.stack = AsyncExitStack()
        await self.stack.__aenter__()

        try:
            if use_sse:
                transport = await self.stack.enter_async_context(
                    sse_client(url, headers=headers, auth=auth)
                )
                read, write = transport
            else:

                def httpx_client_factory(
                    headers: dict[str, str] | None = None,
                    timeout: httpx.Timeout | None = None,
                    auth: httpx.Auth | None = None,
                ) -> _StreamableHTTPClient:
                    client = _StreamableHTTPClient(
                        headers=headers,
                        timeout=timeout,
                        auth=auth,
                        follow_redirects=True,
                        event_hooks={"response": [_check_streamable_http_redirect]},
                    )
                    self._streamable_http_client = client
                    return client

                transport = await self.stack.enter_async_context(
                    streamablehttp_client(
                        url,
                        headers=headers,
                        auth=auth,
                        httpx_client_factory=httpx_client_factory,
                        # _terminate_http_session() ends the session instead.
                        terminate_on_close=False,
                    )
                )
                read, write, get_session_id = transport
                # The live jar: cookies set later in the session count too.
                # cast: the factory above set the attribute; mypy still holds
                # the narrowing from the reset to None earlier in this method.
                http_client = cast(
                    "_StreamableHTTPClient | None", self._streamable_http_client
                )
                cookies = (
                    http_client.cookies if http_client is not None else httpx.Cookies()
                )
                self._http_session = (
                    url,
                    dict(headers),
                    auth,
                    get_session_id,
                    cookies,
                )

            csession = ClientSession(
                read,
                write,
                list_roots_callback=self._list_roots_callback,
                elicitation_callback=self._elicitation_callback_wrapper,
                message_handler=self._message_handler,
            )
            session = await self.stack.enter_async_context(csession)
            self.session = session

            if not self.session:
                raise RuntimeError("Failed to initialize session")

            initialized = await asyncio.wait_for(
                self.session.initialize(), timeout=_initialize_timeout(auth)
            )
            self._http_protocol_version = str(initialized.protocolVersion)
            tools = await _list_all_tools(self.session)
            self.tools = tools

            if not self.tools:
                raise RuntimeError("Failed to get tools list")

            self._audited_tools = _snapshot_tools(self.tools.tools)
            self._tools_dirty.clear()
            self._tool_transport_failed = False
            return (self.tools, self.session)
        except asyncio.CancelledError:
            user_interrupted = self._interrupt_ops.is_set()
            # A failed streamable-HTTP request (401/404, TLS error, refused
            # connection) tears down the transport's task group, so the MCP SDK
            # reports it as a cancellation and the HTTP-level error is lost.
            # Calling that "MCP client is closed" sends the user to debug the
            # wrong thing, so describe the real situation instead. The URL is
            # deliberately omitted: it may carry credentials.
            try:
                await self._close_stack()
            except (asyncio.CancelledError, Exception):
                logger.debug(
                    "MCP HTTP stack cleanup failed after cancel",
                    exc_info=not needs_scrub(self._server_name),
                )
            if self._closing.is_set():
                raise RuntimeError("MCP client is closed") from None
            if user_interrupted or self._interrupt_ops.is_set():
                raise
            # Recover the causes we can still identify: an OAuth handler that
            # gave up (no browser, denied consent), then TLS, then HTTP 401/403.
            oauth_error = (
                self._oauth_provider.last_error
                if self._oauth_provider is not None
                else None
            )
            if oauth_error is not None:
                raise RuntimeError(
                    _refused_headers_note(oauth_error, headers)
                    + _describe_oauth_error(oauth_error)
                ) from None
            tls_message = await asyncio.to_thread(_diagnose_https_tls_failure, url)
            if tls_message:
                raise RuntimeError(tls_message) from None
            auth_message = await asyncio.to_thread(
                _diagnose_http_auth_failure, url, headers, auth is not None
            )
            if auth_message:
                raise RuntimeError(auth_message) from None
            raise RuntimeError(
                "MCP connection failed before initialization: the HTTP transport "
                "cancelled while connecting, which discards the underlying HTTP "
                "error. Check that the URL is correct and reachable, that the "
                "endpoint speaks the expected MCP transport (streamable HTTP or "
                "SSE), and that any required auth headers are configured."
            ) from None
        except Exception:
            await self._close_stack()
            raise

    def connect(self, server_name: str) -> tuple[types.ListToolsResult, ClientSession]:
        """Connect to an MCP server by name"""
        self._server_name = server_name
        self.failed_server_output = ""
        self.failed_server_log = None
        if not self.config.mcp.enabled:
            raise RuntimeError(
                "MCP is not enabled in config (set `enabled = true` under `[mcp]`)"
            )

        server = next(
            (s for s in self.config.mcp.servers if s.name == server_name), None
        )
        if not server:
            raise ValueError(f"No MCP server config found for '{server_name}'")
        # Project imports carry a pinned cwd, including after a restart. They
        # must not acquire user secrets added later for an identical definition.
        if getattr(self, "_cwd", None) is None:
            server = with_stored_secrets(self.config, server)

        if server.is_http:
            # HTTP MCP server (streamable-HTTP or legacy SSE). A configured
            # Authorization header wins: the user already has a token, so no
            # browser round-trip should start on a 401.
            close_oauth_provider(self._oauth_provider)
            self._oauth_provider = None
            auth = None
            if not has_authorization_header(server.headers):
                try:
                    handler = build_oauth_provider(
                        server_name,
                        server.url,
                        static_client=static_oauth_client(server),
                    )
                except OSError as e:
                    raise RuntimeError(
                        f"{server_name}: cannot start the MCP OAuth flow: {e}"
                    ) from None
                if handler is None:
                    logger.debug(
                        f"MCP OAuth disabled by {OAUTH_ENV_VAR}; static headers only"
                    )
                else:
                    auth = handler.provider
                    self._oauth_provider = handler
            try:
                tools, session = self._run_async(
                    self._setup_http_connection(
                        server.url, server.headers, use_sse=server.is_sse, auth=auth
                    )
                )
            except BaseException as e:
                # A failed handshake must not keep the loopback listener (and its
                # port) alive for the rest of the process.
                close_oauth_provider(self._oauth_provider)
                self._oauth_provider = None
                if isinstance(
                    e,
                    (
                        MCPOAuthError,
                        OAuthFlowError,
                        OAuthRegistrationError,
                        OAuthTokenError,
                    ),
                ):
                    raise RuntimeError(
                        f"{server_name}: {_refused_headers_note(e, server.headers)}"
                        f"MCP OAuth failed: {e}"
                    ) from None
                raise
        else:
            # Stdio MCP server
            env = {**os.environ, **(server.env or {})}

            params = StdioServerParameters(
                command=server.command,
                args=server.args,
                env=env,
                cwd=getattr(self, "_cwd", None) or _stdio_server_cwd(self.config),
            )
            self._close_errlog()
            errlog = self._errlog = _open_stdio_server_errlog(server_name)
            # gptme starts its servers before the first prompt, so without this a
            # server that hangs looks like gptme hanging.
            notice = None
            # call_later raises on a closed loop; leave that to _run_async.
            if not self.loop.is_closed():
                notice = self.loop.call_later(
                    MCP_SLOW_START_NOTICE_S,
                    logger.warning,
                    "Still waiting for MCP server %s to start "
                    "(Ctrl+C to go on without it)",
                    server_name,
                )
            try:
                tools, session = self._run_async(
                    self._setup_stdio_connection(params, errlog=errlog.writer)
                )
            except Exception:
                # The server was stopped; let its last words (usually the
                # error) reach the log before pointing the user at it.
                errlog.close_writer()
                errlog.wait()
                self.failed_server_output = errlog.tail()
                self.failed_server_log = errlog.path if errlog.logged else None
                logger.info(f"{server_name}: server stderr is in {errlog.path}")
                raise
            finally:
                if notice is not None:
                    notice.cancel()
            # The server holds its own copy of the writer now; once it exits,
            # the pump sees EOF and stops.
            errlog.close_writer()

        # Create a per-server circuit breaker (default: 5 failures / 30s cooldown).
        self._circuit_breaker = CircuitBreaker(
            name=f"mcp:{server_name}",
            format_error=lambda e: scrub_error(e, server_name),
        )
        logger.info(f"{server_name}: {len(tools.tools)} tools")
        logger.debug(f"Tools: {tools}")
        return tools, session

    def close(self) -> None:
        """Close the MCP session, transport, and private event loop.

        Interrupts any in-flight ``_run_async()`` call so ACP session
        cancellation cannot block indefinitely on a stalled MCP tool call.
        After the in-flight call unwinds (or a timeout), close the stack and
        loop. Serialized with ``_run_async()`` so we never ``run_until_complete``
        on a loop that is already running.
        """
        self._closing.set()
        self._interrupt_ops.set()
        if not self.loop.is_closed():
            try:
                self.loop.call_soon_threadsafe(self._cancel_operation)
            except RuntimeError:
                pass

        if not self._op_lock.acquire(timeout=MCP_CLOSE_TIMEOUT_S):
            # Arm the handoff for the operation that is still holding the lock,
            # then retry once without waiting. In the usual case that operation
            # has finished by now, so close() closes the stack and loop itself
            # and its caller sees the cleanup errors; otherwise the operation
            # thread owns the teardown in the deferred path.
            self._teardown_deferred.set()
            if not self._op_lock.acquire(blocking=False):
                logger.warning(
                    "MCP client close timed out waiting for in-flight operation; "
                    "deferring teardown until it finishes"
                )
                return
        try:
            self._teardown()
        finally:
            self._op_lock.release()

    def _finish_deferred_teardown(self) -> None:
        """Run the teardown a timed-out close() left behind.

        Called after releasing ``_op_lock``. Only a close() that already gave up
        waiting sets the flag; if another operation or close() acquired the lock
        first, that owner finishes the teardown instead.
        """
        if not self._teardown_deferred.is_set():
            return
        if not self._op_lock.acquire(blocking=False):
            return
        try:
            if self._teardown_deferred.is_set():
                try:
                    self._teardown()
                except (asyncio.CancelledError, KeyboardInterrupt, Exception):
                    # Deferred cleanup must not replace the operation's result
                    # or exception. Direct close() still propagates interrupts.
                    logger.debug(
                        "MCP deferred teardown raised",
                        exc_info=not needs_scrub(self._server_name),
                    )
        finally:
            self._op_lock.release()

    def _teardown(self) -> None:
        """Close the stack, errlog and loop. Caller holds ``_op_lock``."""
        self._teardown_deferred.clear()
        self._interrupt_ops.clear()
        connected = not self.loop.is_closed() and (
            self._connection_task is not None or self.stack is not None
        )
        try:
            if connected:
                self.loop.run_until_complete(self._close_connection())
        except TimeoutError:
            logger.warning("MCP client transport close timed out")
        except (asyncio.CancelledError, Exception):
            logger.debug(
                "MCP stack close raised",
                exc_info=not needs_scrub(self._server_name),
            )
        finally:
            self.stack = None
            self.session = None
            self.tools = None
            self._tools_dirty.clear()
            self._audited_tools = None
            self._read_stream = None
            self._streamable_http_client = None
            try:
                try:
                    close_oauth_provider(self._oauth_provider)
                finally:
                    self._oauth_provider = None
                    self._close_errlog(wait=True)
            finally:
                if not self.loop.is_closed():
                    try:
                        if connected:
                            self.loop.run_until_complete(self._settle_loop())
                    except (asyncio.CancelledError, Exception):
                        logger.debug("MCP loop cleanup raised", exc_info=True)
                    finally:
                        self.loop.close()

    @staticmethod
    async def _settle_loop() -> None:
        """Let tasks still on the loop finish before it is closed.

        The SDK's HTTP streams can leave a generator's cleanup behind. Closing
        the loop on it prints "Task was destroyed but it is pending!".

        Finishing one generator can drop the one it was reading from, whose
        cleanup then gets a task of its own, so look again until none is left.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 2 * _SETTLE_TIMEOUT_S

        def time_left() -> float:
            return max(0.0, min(_SETTLE_TIMEOUT_S, deadline - loop.time()))

        while time_left():
            await asyncio.sleep(0)  # cleanup of a just dropped generator gets its task
            tasks = asyncio.all_tasks() - {asyncio.current_task()}
            if not tasks:
                return
            _, pending = await asyncio.wait(tasks, timeout=time_left())
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.wait(pending, timeout=time_left())
            for task in tasks:
                if task.done() and not task.cancelled() and task.exception():
                    logger.debug("MCP cleanup task failed: %s", type(task.exception()))

    async def _unless_transport_closed(self, coro: Coroutine[Any, Any, Any]) -> Any:
        """Await ``coro``, failing fast if the stdio server's stdout closes.

        The event loop only runs during a call, so when a stdio server exits
        between calls the SDK notices the EOF only after the next request is
        sent, and that request then waits forever for a response. Race the
        request against the read stream's writer closing. Only a close observed
        before sending is safe to retry; transport failures after sending have
        an unknown outcome and must not repeat the tool call.
        """
        stream = self._read_stream
        if stream is None:
            return await _await_tool_response(coro)
        # The loop was stopped since the last call, so an EOF from a server that
        # exited in between is still unprocessed. Let the reader task run first:
        # without this the closed stream is seen only after the request is sent,
        # which reads as "died mid-call" and skips a safe restart.
        try:
            for _ in range(_PRE_SEND_DRAIN_STEPS):
                if stream.statistics().open_send_streams == 0:
                    break
                await asyncio.sleep(0)
        except BaseException:
            # Cancelled (e.g. by close()) before the request was scheduled.
            coro.close()
            raise
        if stream.statistics().open_send_streams == 0:
            # Died before this request was sent: retrying after a restart is safe.
            coro.close()
            raise ConnectionError(
                "MCP server connection closed: the server process exited"
            )
        request = asyncio.ensure_future(coro)
        try:
            while not request.done():
                if stream.statistics().open_send_streams == 0:
                    # Died while the request was in flight: the tool may already
                    # have run. Not a connection error, so the auto-restart does
                    # not repeat a call that may have changed data; the next call
                    # sees the closed stream and restarts.
                    raise MCPUnknownOutcomeError(
                        "MCP server exited during the call; its result is unknown "
                        "and it was not retried"
                    )
                await asyncio.wait({request}, timeout=0.1)
            return await _await_tool_response(request)
        finally:
            if not request.done():
                request.cancel()

    def call_tool(self, tool_name: str, arguments: dict) -> str:
        """Synchronous tool call method.

        Raises:
            CircuitOpenError: If the circuit breaker for this server is open
                (i.e. consecutive failures have exceeded the threshold).  Callers
                should treat this as a transient error and surface it to the user.
        """
        if not self.session:
            raise MCPNotConnectedError("Not connected to MCP server")
        # A known-dead transport needs replacement, not another request. Let
        # the adapter reconnect even if the uncertain call opened the breaker.
        if self._tool_transport_failed:
            raise ConnectionError("MCP transport closed after the previous call")

        async def _call_tool() -> str:
            session = self.session
            if session is None:
                raise RuntimeError("Should not be None")
            if self._tool_transport_failed:
                raise ConnectionError("MCP transport closed after the previous call")
            if self._tools_dirty.is_set():
                await self._refresh_tools_after_change()
            try:
                request = session.call_tool(tool_name, arguments)
                if self._streamable_http_client is not None:
                    result = await self._streamable_http_client.await_tool_response(
                        request
                    )
                else:
                    result = await self._unless_transport_closed(request)
            except MCPUnknownOutcomeError:
                self._tool_transport_failed = True
                raise
            if self._tools_dirty.is_set():
                await self._refresh_tools_after_change()
            # Safely access content for logging
            if (
                result.content
                and len(result.content) > 0
                and isinstance(result.content[0], types.TextContent)
            ):
                content_text = result.content[0].text
                if result.isError:
                    content_text = scrub_error(content_text, self._server_name)
                logger.debug(f"result {content_text}")

            if result.content:
                # Keep every block: multi-block results (search/list tools) used
                # to lose all but the first TextContent; non-text blocks become
                # placeholders. A single text block is returned unchanged.
                output = "\n".join(content_item_text(c) for c in result.content)
            else:
                output = str(result)
            # a server-reported failure is an error message like any other
            if result.isError:
                return MCPErrorText(scrub_error(output, self._server_name))
            return output

        # Wrap the synchronous _run_async call with the circuit breaker so that
        # consecutive transport or server-side failures trip the breaker.
        # Use a lambda so the coroutine is only created if the breaker allows
        # the call through — avoids RuntimeWarning on every open-circuit fast-fail.
        # MCPInterruptedError (user Ctrl-C) is excluded from failure counting.
        if self._circuit_breaker is not None:
            return self._circuit_breaker.call(
                lambda: self._run_async(_call_tool()),
                ignore_exceptions=(MCPInterruptedError,),
            )
        return self._run_async(_call_tool())

    def list_resources(self) -> types.ListResourcesResult:
        """List available resources from the connected MCP server.

        Returns:
            ListResourcesResult containing available resources.

        Raises:
            RuntimeError: If not connected to an MCP server.
        """
        if not self.session:
            raise MCPNotConnectedError("Not connected to MCP server")

        async def _list_resources():
            session = self.session
            if session is None:
                raise RuntimeError("Should not be None")

            result = await _paginate_list(
                session.list_resources,
                "resources",
                lambda res: res.resources,
                lambda r: str(r.uri),
                "resources/list",
            )
            logger.debug(f"Resources: {result}")
            return result

        return self._run_async(_list_resources())

    def read_resource(self, uri: str) -> types.ReadResourceResult:
        """Read a specific resource by URI.

        Args:
            uri: The URI of the resource to read.

        Returns:
            ReadResourceResult containing the resource contents.

        Raises:
            RuntimeError: If not connected to an MCP server.
        """
        if not self.session:
            raise MCPNotConnectedError("Not connected to MCP server")

        async def _read_resource():
            session = self.session
            if session is None:
                raise RuntimeError("Should not be None")

            result = await asyncio.wait_for(
                session.read_resource(types.AnyUrl(uri)), timeout=30.0
            )
            logger.debug(f"Resource content: {result}")
            return result

        return self._run_async(_read_resource())

    def list_resource_templates(self) -> types.ListResourceTemplatesResult:
        """List available resource templates from the connected MCP server.

        Resource templates are parameterized resources like `db://table/{name}`.

        Returns:
            ListResourceTemplatesResult containing available templates.

        Raises:
            RuntimeError: If not connected to an MCP server.
        """
        if not self.session:
            raise MCPNotConnectedError("Not connected to MCP server")

        async def _list_templates():
            session = self.session
            if session is None:
                raise RuntimeError("Should not be None")

            result = await _paginate_list(
                session.list_resource_templates,
                "resourceTemplates",
                lambda res: res.resourceTemplates,
                lambda t: t.uriTemplate,
                "resources/templates/list",
            )
            logger.debug(f"Resource templates: {result}")
            return result

        return self._run_async(_list_templates())

    def list_prompts(self) -> types.ListPromptsResult:
        """List available prompts from the connected MCP server.

        Returns:
            ListPromptsResult containing available prompts.

        Raises:
            RuntimeError: If not connected to an MCP server.
        """
        if not self.session:
            raise MCPNotConnectedError("Not connected to MCP server")

        async def _list_prompts():
            session = self.session
            if session is None:
                raise RuntimeError("Should not be None")

            result = await _paginate_list(
                session.list_prompts,
                "prompts",
                lambda res: res.prompts,
                lambda p: p.name,
                "prompts/list",
            )
            logger.debug(f"Prompts: {result}")
            return result

        return self._run_async(_list_prompts())

    def get_prompt(
        self, name: str, arguments: dict[str, str] | None = None
    ) -> types.GetPromptResult:
        """Get a specific prompt by name with optional arguments.

        Args:
            name: The name of the prompt to retrieve.
            arguments: Optional arguments to pass to the prompt.

        Returns:
            GetPromptResult containing the prompt messages.

        Raises:
            RuntimeError: If not connected to an MCP server.
        """
        if not self.session:
            raise MCPNotConnectedError("Not connected to MCP server")

        async def _get_prompt():
            session = self.session
            if session is None:
                raise RuntimeError("Should not be None")

            result = await asyncio.wait_for(
                session.get_prompt(name, arguments=arguments), timeout=30.0
            )
            logger.debug(f"Prompt content: {result}")
            return result

        return self._run_async(_get_prompt())

    # Roots management methods

    def set_roots(self, roots: list[types.Root]) -> None:
        """Set the list of roots and notify connected server.

        Args:
            roots: List of Root objects defining operational boundaries.
        """
        self.roots = roots
        logger.debug(f"Set {len(roots)} roots")
        if self.session:
            self._run_async(self._send_roots_changed())

    def get_roots(self) -> list[types.Root]:
        """Get the current list of roots.

        Returns:
            List of configured Root objects.
        """
        return self.roots

    def add_root(self, uri: str, name: str | None = None) -> bool:
        """Add a root and notify connected server.

        Args:
            uri: The URI of the root (e.g., 'file:///path/to/project')
            name: Optional human-readable name for the root

        Returns:
            True if root was added, False if it already exists.
        """
        # Check for duplicate roots by URI
        for existing in self.roots:
            if str(existing.uri) == uri:
                logger.debug(f"Root already exists: {uri}")
                return False

        root = types.Root(uri=types.FileUrl(uri), name=name)
        self.roots.append(root)
        logger.debug(f"Added root: {uri}")
        if self.session:
            self._run_async(self._send_roots_changed())
        return True

    def remove_root(self, uri: str) -> bool:
        """Remove a root by URI and notify connected server.

        Args:
            uri: The URI of the root to remove.

        Returns:
            True if the root was found and removed, False otherwise.
        """
        initial_count = len(self.roots)
        self.roots = [r for r in self.roots if str(r.uri) != uri]
        removed = len(self.roots) < initial_count
        if removed:
            logger.debug(f"Removed root: {uri}")
            if self.session:
                self._run_async(self._send_roots_changed())
        return removed

    async def _send_roots_changed(self) -> None:
        """Send roots/list_changed notification to the server."""
        if self.session:
            await self.session.send_roots_list_changed()
            logger.debug("Sent roots_list_changed notification")
