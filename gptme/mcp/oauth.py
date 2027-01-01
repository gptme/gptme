"""OAuth authorization-code (PKCE) support for MCP HTTP servers.

The ``mcp`` SDK drives the protocol side of the flow: RFC 9728 protected-resource
metadata, RFC 8414 authorization-server metadata, dynamic client registration,
PKCE, and refresh. This module supplies the two pieces the SDK leaves to the
application:

- where tokens live (:class:`FileTokenStorage`, one 0600 JSON file per server), and
- how the browser round-trip happens (:class:`LoopbackReceiver` plus the two
  handlers the provider awaits), including what to do when there is no browser
  to open.

Keeping this out of :mod:`gptme.mcp.client` leaves the transport code readable
and lets the flow be unit-tested without an MCP server or an authorization
server.
"""

from __future__ import annotations

import asyncio
import errno
import hashlib
import importlib
import json
import logging
import os
import re
import sys
import tempfile
import threading
import time
import webbrowser
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from socketserver import ThreadingMixIn
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlparse

import httpx
from mcp.client.auth import (
    OAuthClientProvider,
    OAuthFlowError,
    OAuthTokenError,
    TokenStorage,
)
from mcp.client.auth.utils import extract_field_from_www_auth
from mcp.shared.auth import OAuthClientInformationFull, OAuthClientMetadata, OAuthToken
from pydantic import AnyUrl, ValidationError

from ..dirs import get_config_dir
from ..util.file_write import fsync_directory
from ..util.loopback_server import LoopbackHTTPServer

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Iterator

    from ..config import MCPServerConfig

logger = logging.getLogger(__name__)

TOKEN_DIRNAME = "mcp-oauth"
DEFAULT_FLOW_TIMEOUT_S = 300.0
# Opt-out for callers that never want a browser to open (CI, scripted runs).
OAUTH_ENV_VAR = "GPTME_MCP_OAUTH"
_DISABLED_VALUES = frozenset({"0", "false", "no", "off"})
_CALLBACK_PATH = "/callback"
_LOOPBACK_REDIRECT = re.compile(
    rf"http://127\.0\.0\.1:(?P<port>[0-9]{{1,5}}){re.escape(_CALLBACK_PATH)}"
)
# A browser may open the socket before it sends the request (preconnect), and a
# stale connection must not hold a worker forever.
_REQUEST_TIMEOUT_S = 30
# How long to wait for the tokens of a session that renewed the sign-in first.
_RENEWED_ELSEWHERE_WAIT_S = 1.0
# How long a session waits for another one's sign-in or refresh. A refresh takes
# seconds; a browser consent can take the whole flow timeout, and a session
# waiting behind an unanswered consent page should say so instead.
SIGN_IN_LOCK_WAIT_S = 60.0
# A token file that fails to read (EIO, a network mount dropping out) is tried
# this many times in all, this far apart, before it counts as unreadable.
_READ_ATTEMPTS = 3
_READ_RETRY_S = 0.05


class MCPOAuthError(RuntimeError):
    """Base class for MCP OAuth failures that deserve a clear message."""


class OAuthLoginUnavailable(MCPOAuthError):
    """Raised when the flow needs a browser the current session cannot provide."""


class OAuthSignInBusy(MCPOAuthError):
    """Raised when another session kept the sign-in lock for too long."""


def oauth_enabled(environ: dict[str, str] | None = None) -> bool:
    """Return whether the OAuth flow may run (``GPTME_MCP_OAUTH`` opts out)."""
    env = os.environ if environ is None else environ
    return env.get(OAUTH_ENV_VAR, "").strip().lower() not in _DISABLED_VALUES


def has_authorization_header(headers: dict[str, str] | None) -> bool:
    """Return whether static config already carries a bearer token."""
    return any(name.lower() == "authorization" for name in (headers or {}))


def _slug(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "-", text or "").strip("-.")
    return cleaned[:48] or "server"


def token_storage_path(
    server_name: str, url: str, *, config_dir: Path | None = None
) -> Path:
    """Return the token file for one server.

    The URL is part of the name: pointing a server at a different resource must
    start a fresh authorization instead of reusing a token minted for the old
    one.
    """
    digest = hashlib.sha256((url or "").encode("utf-8")).hexdigest()[:8]
    base = get_config_dir() if config_dir is None else config_dir
    return base / TOKEN_DIRNAME / f"{_slug(server_name)}-{digest}.json"


try:
    _fcntl: Any = importlib.import_module("fcntl")
except ImportError:  # pragma: no cover - Windows
    _fcntl = None

try:
    _msvcrt: Any = importlib.import_module("msvcrt")
except ImportError:  # pragma: no cover - POSIX
    _msvcrt = None


@contextmanager
def _token_write_lock(path: Path) -> Iterator[None]:
    # Lock a stable sidecar: os.replace changes the token file's inode.
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.with_name(f".{path.name}.lock").open("a+b") as lock:
        if _fcntl is not None:
            _fcntl.flock(lock, _fcntl.LOCK_EX)
        elif _msvcrt is not None:  # pragma: no cover - Windows
            if lock.seek(0, os.SEEK_END) == 0:
                lock.write(b"\0")
                lock.flush()
            lock.seek(0)
            _msvcrt.locking(lock.fileno(), _msvcrt.LK_LOCK, 1)
        try:
            yield
        finally:
            if _fcntl is not None:
                _fcntl.flock(lock, _fcntl.LOCK_UN)
            elif _msvcrt is not None:  # pragma: no cover - Windows
                lock.seek(0)
                _msvcrt.locking(lock.fileno(), _msvcrt.LK_UNLCK, 1)


def _consent_note_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.sign-in.json")


def _note_consent(path: Path, timeout: float) -> None:
    """Tell waiting sessions that this one is waiting for browser consent.

    Only the holder of the sign-in lock writes or removes the note.
    """
    now = time.time()
    note = {"pid": os.getpid(), "since": now, "until": now + timeout}
    try:
        _consent_note_path(path).write_text(json.dumps(note), encoding="utf-8")
    except OSError:
        logger.debug("MCP OAuth: could not write the consent note", exc_info=True)


def _read_consent_note(path: Path) -> dict[str, Any] | None:
    """The consent note of the session holding the lock, if it is still current.

    A killed session leaves its note behind when the next holder is an older
    gptme that does not remove it, so an ended consent window or (on POSIX) a
    process that is gone means no note.
    """
    try:
        note = json.loads(_consent_note_path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(note, dict) or not isinstance(note.get("pid"), int):
        return None
    until = note.get("until")
    if not isinstance(until, (int, float)) or until < time.time():
        return None
    if _fcntl is not None:  # os.kill would end the process on Windows
        try:
            os.kill(note["pid"], 0)
        except ProcessLookupError:
            return None
        except OSError:
            pass  # exists, owned by someone else
    return note


def _remove_consent_note(path: Path) -> None:
    try:
        _consent_note_path(path).unlink(missing_ok=True)
    except OSError:
        logger.debug("MCP OAuth: could not remove the consent note", exc_info=True)


def _sign_in_busy_message(
    note: dict[str, Any] | None, waited: float, *, same_process: bool = False
) -> str:
    """Why a request gave up waiting for the sign-in lock.

    ``same_process`` means the holder is another request in this process; it
    may itself be waiting for another session's lock, which the note names.
    """
    if note is None:
        who = (
            "another request in this gptme process"
            if same_process
            else "another gptme session"
        )
        return (
            f"{who} is signing in to this MCP server or renewing its sign-in, "
            f"and this request stopped waiting after {waited:g} s. Try again "
            "when it is done, or close it."
        )
    until = time.strftime("%H:%M:%S", time.localtime(note["until"]))
    who = (
        f"a sign-in in this gptme process (pid {note['pid']})"
        if note["pid"] == os.getpid()
        else f"another gptme session (pid {note['pid']})"
    )
    return (
        f"{who} is waiting for you to approve it in the browser (it gives up "
        f"at {until}). Approve or cancel that sign-in, or stop that session, "
        "then try again; once it has signed in, this request uses its sign-in."
    )


# A cache this process may read but never write: a read-only mount, or a folder
# without write permission for this user.
_READ_ONLY_ERRNOS = frozenset({errno.EACCES, errno.EPERM, errno.EROFS})


@asynccontextmanager
async def _sign_in_lock(
    path: Path,
    wait: float = SIGN_IN_LOCK_WAIT_S,
    *,
    budget: float | None = None,
) -> AsyncGenerator[OSError | None, None]:
    """Serialize complete sign-in/refresh flows without blocking the event loop.

    Gives up with :class:`OAuthSignInBusy` after ``wait`` seconds, naming the
    session that is waiting for browser consent if there is one. ``budget`` is
    the request's whole wait, for the message, if part of it is already spent.

    Yields ``None`` while holding the lock. If the folder is read-only, yields
    why instead: the caller may still send the stored access token, but must
    not renew it, since the new tokens could not be saved. That holds without
    the lock too, when the lock file cannot be created or opened.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        lock_file = path.with_name(f".{path.name}.sign-in.lock").open("a+b")
    except OSError as e:
        if e.errno not in _READ_ONLY_ERRNOS:
            raise
        yield e
        return
    read_only: OSError | None = None
    if not os.access(path.parent, os.W_OK):
        # A lock file left by a session that could still write here opens
        # fine, but saving needs a new file in the folder.
        # os.access cannot distinguish a read-only mount from permissions;
        # don't pretend this diagnostic came from a failed write syscall.
        read_only = PermissionError(
            errno.EACCES,
            "folder is not writable (permissions or read-only filesystem)",
            str(path.parent),
        )
    with lock_file as lock:
        if _msvcrt is not None and _fcntl is None:  # pragma: no cover - Windows
            if lock.seek(0, os.SEEK_END) == 0:
                lock.write(b"\0")
                lock.flush()
        started = time.monotonic()
        announced = False
        while True:
            try:
                if _fcntl is not None:
                    _fcntl.flock(lock, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
                elif _msvcrt is not None:  # pragma: no cover - Windows
                    lock.seek(0)
                    _msvcrt.locking(lock.fileno(), _msvcrt.LK_NBLCK, 1)
                break
            except OSError as e:
                if e.errno not in (errno.EACCES, errno.EAGAIN):
                    raise
            note = _read_consent_note(path)
            if time.monotonic() - started >= wait:
                raise OAuthSignInBusy(
                    _sign_in_busy_message(note, wait if budget is None else budget)
                )
            if note is not None and not announced:
                announced = True
                logger.warning(
                    "MCP OAuth: a sign-in (pid %s) is waiting for approval in the "
                    "browser; waiting up to %.0f s for it",
                    note["pid"],
                    wait,
                )
            await asyncio.sleep(0.05)
        try:
            # Left behind by a session that ended without releasing the lock.
            _remove_consent_note(path)
            yield read_only
        finally:
            _remove_consent_note(path)
            if _fcntl is not None:
                _fcntl.flock(lock, _fcntl.LOCK_UN)
            elif _msvcrt is not None:  # pragma: no cover - Windows
                lock.seek(0)
                _msvcrt.locking(lock.fileno(), _msvcrt.LK_UNLCK, 1)


def _normalized_url(url: object) -> str:
    """One spelling per URL, so an endpoint compares equal however it was read."""
    return str(httpx.URL(str(url)))


def _usable_endpoint(url: object) -> str | None:
    """``url`` normalized, or None unless it is an absolute HTTP(S) address.

    For an endpoint read from the token cache: httpx refuses some spellings
    outright, and a relative or non-HTTP one cannot take a refresh token.
    """
    try:
        parsed = httpx.URL(str(url))
    except httpx.InvalidURL:
        return None
    if parsed.scheme not in ("http", "https") or not parsed.host:
        return None
    return str(parsed)


class _SavedStateUnreadable(OSError):
    """The saved sign-in exists but cannot be read now; it is not absent.

    A subclass so that an errno such as ENOENT keeps this meaning: ``OSError``
    itself would turn it into ``FileNotFoundError``.
    """


class FileTokenStorage(TokenStorage):
    """Persist client registration and tokens as one private JSON file.

    A corrupt or undecodable file is treated as "no credentials yet" rather
    than a hard failure: a truncated file should cost one extra authorization,
    not a broken config. A read error such as EIO is read again a few times;
    if it persists, sign-in readers raise and writes fail, so a flaky disk
    cannot wipe or silently drop a valid token. An unreadable file
    (EACCES) is persistent, so a write replaces it; but "missing" or "denied"
    right after such an error, or a file this session used whose filesystem
    went away, is the flaky disk again and is treated the same way.

    An unreadable file also hides which registration it holds, so the write
    that replaces it cannot check for a newer one. It publishes this session's
    registration together with the tokens issued under it, a pair the provider
    has just accepted. If another session had registered a newer client in the
    meantime, that pair overwrites it, and the other session's later token
    writes are refused as a registration change: it keeps its tokens in memory,
    and the next start uses the published pair. Refusing the write instead
    would leave the file unreadable and drop a refresh token the provider may
    already have rotated.
    Writes are fsynced to a private temporary file, then published with
    ``os.replace`` so a crash cannot leave half a token file behind. The
    directory is synced best effort after the replace for power-loss durability
    on filesystems where directory fsync is supported and succeeds.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        # The client this session's tokens belong to.
        self._client_id: str | None = None
        # The registration this session's tokens belong to, kept so a file that
        # becomes unreadable can be rebuilt with it instead of orphaning tokens.
        self._client_info: dict | None = None
        # The endpoint that issued the tokens about to be saved. The provider
        # sets it while the SDK stores a token response.
        self.issuing_endpoint: str | None = None
        # The unusable saved endpoint already reported, so it is logged once.
        self._reported_endpoint: object = None
        # The device of the folder holding the file when it was last read or
        # saved, to tell a deleted file from a filesystem that went away.
        self._storage_device: int | None = None

    def _read_text(self) -> str:
        """The file's text, read again after an error that is often brief.

        "Missing" and "denied" are final answers on their own: a first sign-in,
        a deleted file, a file this user may not read. They are not after an
        error that says the storage itself is failing (EIO): a disk or network
        mount that errors and then seems empty or forbidden is still failing,
        so the read goes on, and if it ends that way it is unreadable, never
        absent. A file that was seen before and now is missing also counts as
        unreadable while the filesystem that held it is gone (see
        ``_storage_gone``); a deletion in a folder that is still there is not.
        """
        failing: OSError | None = None  # evidence the storage is unavailable
        for attempt in range(1, _READ_ATTEMPTS + 1):
            try:
                text = self.path.read_text(encoding="utf-8")
            except FileNotFoundError as e:
                if failing is None:
                    if not self._storage_gone():
                        raise  # first use, or deleted on purpose
                    failing = _SavedStateUnreadable(
                        e.errno,
                        "the filesystem holding it is not available",
                        str(self.path),
                    )
            except PermissionError:
                if failing is None:
                    raise  # lasting: another read would say the same
            except OSError as e:
                failing = e
            else:
                self._note_storage()
                return text
            if attempt == _READ_ATTEMPTS:
                assert failing is not None
                raise failing
            time.sleep(_READ_RETRY_S)
        raise AssertionError("unreachable")

    def _note_storage(self) -> None:
        """Remember which filesystem holds the file, after reading or saving it."""
        try:
            self._storage_device = os.stat(self.path.parent).st_dev
        except OSError:
            pass

    def _storage_gone(self) -> bool:
        """Whether the filesystem that held the file is no longer there.

        Only known for a file this session read or saved. An unmounted disk or
        network share uncovers the empty folder it was mounted on, or leaves no
        folder at all: the nearest folder that still exists is on another
        device. A file or folder deleted on purpose leaves its parent on the
        same device. Directories are compared, not the file, because some
        filesystems (overlayfs) report a file's device from a lower layer.
        """
        if self._storage_device is None:
            return False
        folder = self.path.parent
        while True:
            try:
                return os.stat(folder).st_dev != self._storage_device
            except FileNotFoundError:
                if folder.parent == folder:
                    return True
                folder = folder.parent
            except OSError:
                return True  # the way to it fails as well

    def _read(self, *, strict: bool = False) -> dict:
        try:
            raw = self._read_text()
        except FileNotFoundError:
            return {}
        except OSError as e:
            if strict:
                # Writers merge into the stored data, so "unreadable" must not
                # become "empty": that would drop tokens the file still holds.
                # A PermissionError propagates unchanged: _write treats it as
                # persistent and replaces the file. So does a file whose
                # filesystem went away, which already names it. Anything else
                # names the file, since the caller may only ever see this
                # message.
                if isinstance(e, (PermissionError, _SavedStateUnreadable)):
                    raise
                raise OSError(e.errno, f"{e.strerror} reading {self.path}") from e
            logger.warning(f"MCP OAuth: cannot read {self.path}: {e}")
            return {}
        except UnicodeDecodeError:
            # Truncated or partially overwritten bytes are not recoverable, but
            # they must not stop a fresh authorization either.
            logger.warning(f"MCP OAuth: ignoring undecodable token file {self.path}")
            return {}
        try:
            data = json.loads(raw)
        except ValueError:
            logger.warning(f"MCP OAuth: ignoring unreadable token file {self.path}")
            return {}
        return data if isinstance(data, dict) else {}

    def _read_sign_in(self) -> dict:
        """The saved sign-in, for deciding whether a new one is needed.

        Empty if there is none to use: the file is gone or damaged, or this
        user may not read it. A file that fails to read even after a few tries
        (EIO) raises instead, because "not readable now" is not "no sign-in":
        it must not drop the tokens, register a client or open a browser.
        """
        try:
            return self._read(strict=True)
        except PermissionError as e:
            logger.warning(f"MCP OAuth: cannot read {self.path}: {e}")
            return {}
        except OSError as e:
            if isinstance(e, _SavedStateUnreadable):
                reason = e.strerror
            else:
                reason = os.strerror(e.errno) if e.errno else str(e)
            raise _SavedStateUnreadable(
                e.errno,
                f"the saved MCP sign-in could not be read ({reason}); the cache "
                "was left unchanged and no new sign-in was started: "
                "try again, and check the file if it keeps failing",
                str(self.path),
            ) from e

    def _write(self, key: str, value: dict, token_endpoint: str | None = None) -> None:
        with _token_write_lock(self.path):
            unreadable = False
            try:
                data = self._read(strict=True)
            except PermissionError as e:
                # Persistent: nothing stored can be lost, so replace the file.
                logger.warning(f"MCP OAuth: cannot read {self.path}: {e}")
                data, unreadable = {}, True
                if self._client_info:
                    data["client_info"] = self._client_info
            stored = data.get("client_info")
            stored_id = stored.get("client_id") if isinstance(stored, dict) else None
            # An unreadable file says nothing about the registration, so it must
            # not discard a token this session's client was just issued.
            if (
                key == "tokens"
                and self._client_id
                and not unreadable
                and stored_id != self._client_id
            ):
                # Validate and save under the same cross-process lock.
                logger.debug(
                    "MCP OAuth: registration changed, not caching these tokens"
                )
                return
            if key == "client_info" and stored_id != value.get("client_id"):
                # Registration can succeed before browser consent fails. Never
                # leave the previous client's tokens paired with the new client.
                data.pop("tokens", None)
                data.pop("token_endpoint", None)
            data[key] = value
            if key == "tokens":
                # Saved with the tokens, so a refresh token is only ever sent
                # to the endpoint that issued it. Unknown means never sent.
                if token_endpoint:
                    data["token_endpoint"] = token_endpoint
                else:
                    data.pop("token_endpoint", None)
            self._save(data)

    def _save(self, data: dict) -> None:
        fd, tmp_name = tempfile.mkstemp(dir=self.path.parent, prefix=".tmp-")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=2)
                # The provider may already have spent the old refresh token, so
                # the new one must be on disk before it replaces the old file.
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, self.path)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise
        fsync_directory(self.path.parent)
        self._note_storage()
        # mkstemp already creates 0600; chmod keeps it after replacement on
        # platforms where the mode survives the rename differently.
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass

    async def get_tokens(self) -> OAuthToken | None:
        raw = self._read_sign_in().get("tokens")
        if not isinstance(raw, dict):
            return None
        try:
            return OAuthToken.model_validate(raw)
        except ValidationError:
            logger.warning(f"MCP OAuth: ignoring malformed tokens in {self.path}")
            return None

    async def set_tokens(self, tokens: OAuthToken) -> None:
        self._write(
            "tokens",
            tokens.model_dump(mode="json", exclude_none=True),
            token_endpoint=self.issuing_endpoint,
        )

    def saved_token_endpoint(self) -> str | None:
        """The token endpoint that issued the saved tokens, if it was recorded.

        None means the refresh token may go nowhere: the file records no usable
        endpoint (it may be damaged or edited by hand), is gone or damaged, or
        this user may not read it. The sign-in that follows records it again.
        """
        endpoint = self._read_sign_in().get("token_endpoint")
        if endpoint is None:
            return None
        usable = _usable_endpoint(endpoint) if isinstance(endpoint, str) else None
        if usable is None and endpoint != self._reported_endpoint:
            self._reported_endpoint = endpoint
            logger.warning(
                f"MCP OAuth: ignoring malformed token endpoint {endpoint!r:.80} in "
                f"{self.path}; the saved refresh token will not be used"
            )
        return usable

    async def get_client_info(self) -> OAuthClientInformationFull | None:
        raw = self._read_sign_in().get("client_info")
        if not isinstance(raw, dict):
            return None
        try:
            info = OAuthClientInformationFull.model_validate(raw)
            self._client_id = info.client_id
            self._client_info = raw
            return info
        except ValidationError:
            logger.warning(f"MCP OAuth: ignoring malformed client info in {self.path}")
            return None

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        self._client_id = client_info.client_id
        dumped = client_info.model_dump(mode="json", exclude_none=True)
        self._client_info = dumped
        self._write("client_info", dumped)

    def registered_port(self) -> int | None:
        """Port of the loopback redirect URI in the stored registration, if any."""
        raw = self._read().get("client_info")
        uris = raw.get("redirect_uris") if isinstance(raw, dict) else None
        for uri in uris if isinstance(uris, list) else []:
            match = _LOOPBACK_REDIRECT.fullmatch(uri) if isinstance(uri, str) else None
            if match and 1024 <= int(match["port"]) <= 65535:
                return int(match["port"])
        return None


@dataclass(frozen=True)
class StaticOAuthClient:
    """An OAuth client registered by the user with the server's provider.

    Used for servers that do not support dynamic client registration. The
    registration names a fixed loopback redirect URI, so the port is fixed too.
    """

    client_id: str
    redirect_port: int
    client_secret: str | None = None

    def redirect_uri(self) -> str:
        return f"http://127.0.0.1:{self.redirect_port}{_CALLBACK_PATH}"

    def client_info(self) -> OAuthClientInformationFull:
        return OAuthClientInformationFull(
            client_id=self.client_id,
            client_secret=self.client_secret,
            redirect_uris=[AnyUrl(self.redirect_uri())],
            grant_types=["authorization_code", "refresh_token"],
            response_types=["code"],
            token_endpoint_auth_method=(
                "client_secret_post" if self.client_secret else "none"
            ),
        )


class StaticClientTokenStorage(FileTokenStorage):
    """Token storage whose client is the configured one, never a registration.

    The SDK registers a client whenever storage has none, so returning the
    configured client here is what keeps it from registering. The client is
    recorded in the file (without its secret) so tokens issued to another
    client, such as one from an earlier config, are discarded rather than sent.
    """

    def __init__(self, path: Path, client: StaticOAuthClient) -> None:
        super().__init__(path)
        self._static = client
        # The provider disables client-record writes when it cannot take the
        # sign-in lock, even if the directory itself would permit a write.
        self._record_client = True

    async def get_tokens(self) -> OAuthToken | None:
        # The SDK reads tokens before client info. Check both from one snapshot
        # so a changed configured client cannot receive the old client's tokens.
        data = self._read_sign_in()
        info = data.get("client_info")
        if (
            not isinstance(info, dict)
            or info.get("client_id") != self._static.client_id
        ):
            return None
        raw = data.get("tokens")
        if not isinstance(raw, dict):
            return None
        try:
            return OAuthToken.model_validate(raw)
        except ValidationError:
            logger.warning(f"MCP OAuth: ignoring malformed tokens in {self.path}")
            return None

    async def get_client_info(self) -> OAuthClientInformationFull | None:
        info = self._static.client_info()
        dumped = info.model_dump(
            mode="json", exclude_none=True, exclude={"client_secret"}
        )
        stored = self._read_sign_in().get("client_info")
        self._client_id = info.client_id
        self._client_info = dumped
        if self._record_client and (not isinstance(stored, dict) or stored != dumped):
            try:
                self._write("client_info", dumped)
            except OSError as e:
                if e.errno not in _READ_ONLY_ERRNOS or os.access(
                    self.path.parent, os.W_OK
                ):
                    raise
                # Read-only cache: get_tokens already ignores another client's
                # tokens, and a session that can write records this client.
                logger.debug(f"MCP OAuth: cannot record the client in {self.path}: {e}")
        return info

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        # Never replace the configured client with a registration.
        return None

    def registered_port(self) -> int | None:
        return self._static.redirect_port


class _CallbackServer(ThreadingMixIn, LoopbackHTTPServer):
    daemon_threads = True
    # Two processes must never listen on one port, or a redirect could reach the
    # wrong one. SO_REUSEPORT allows that, and so does SO_REUSEADDR on Windows.
    # Elsewhere SO_REUSEADDR only skips TIME_WAIT.
    allow_reuse_port = False
    allow_reuse_address = sys.platform != "win32"


class LoopbackReceiver:
    """One-shot HTTP listener for the authorization redirect (RFC 8252 §7.3).

    The port is fixed before the client metadata is built, because the redirect
    URI is part of the registration and must not change between registration and
    callback. ``port`` asks for the one a stored registration names; if it is
    taken, the OS chooses another.
    """

    def __init__(self, host: str = "127.0.0.1", port: int | None = None) -> None:
        self._result: tuple[str, str | None] | None = None
        self._error: str | None = None
        self._done = threading.Event()
        outer = self

        class _Handler(BaseHTTPRequestHandler):
            # Drop connections that connect but never send a request, instead
            # of keeping a worker blocked on them.
            timeout = _REQUEST_TIMEOUT_S

            def do_GET(self) -> None:
                parsed = urlparse(self.path)
                if parsed.path != _CALLBACK_PATH:
                    self._respond(404, "Not found")
                    return
                params = parse_qs(parsed.query)
                error = params.get("error", [None])[0]
                code = params.get("code", [None])[0]
                if error:
                    outer._error = params.get("error_description", [error])[0] or error
                elif not code:
                    outer._error = "the authorization server returned no code"
                else:
                    outer._result = (code, params.get("state", [None])[0])
                self._respond(
                    200 if outer._result else 400,
                    "gptme: authorization received, you can close this tab."
                    if outer._result
                    else "gptme: authorization failed, check the terminal.",
                )
                outer._done.set()

            def _respond(self, status: int, message: str) -> None:
                body = message.encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                return

        # One thread per connection: a browser that opens the socket early would
        # otherwise block the actual callback in a single-threaded server.
        try:
            self._httpd = _CallbackServer((host, port or 0), _Handler)
        except OSError:
            if not port:
                raise
            logger.debug(f"MCP OAuth: registered port {port} is taken, using another")
            self._httpd = _CallbackServer((host, 0), _Handler)
        self._closed = False
        self._thread = threading.Thread(
            target=self._httpd.serve_forever, name="gptme-mcp-oauth", daemon=True
        )
        self._thread.start()

    @property
    def redirect_uri(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host!s}:{port}{_CALLBACK_PATH}"

    def reset(self) -> None:
        """Arm the receiver for one flow, before the URL is shown to the user."""
        self._result = None
        self._error = None
        self._done.clear()

    async def wait(self, timeout: float) -> tuple[str, str | None]:
        """Block until the redirect arrives, then return ``(code, state)``.

        The receiver is not torn down afterwards: the redirect URI is part of
        the client registration, so a flow restarted after a failed refresh has
        to land on the same port. ``reset()`` arms it for the next attempt.
        """
        if self._closed:
            raise OAuthLoginUnavailable("the OAuth listener is already closed")
        loop = asyncio.get_running_loop()
        try:
            delivered = await loop.run_in_executor(None, self._done.wait, timeout)
        except asyncio.CancelledError:
            # Cancelling the sign-in must not leave a worker thread blocked for
            # the rest of the OAuth timeout: interpreter shutdown joins it.
            self._done.set()
            raise
        if not delivered:
            raise OAuthLoginUnavailable(
                f"timed out after {int(timeout)}s waiting for the OAuth redirect "
                "on the loopback address"
            )
        if self._error:
            raise OAuthLoginUnavailable(f"authorization was not granted: {self._error}")
        if self._result is None:
            raise OAuthLoginUnavailable("no authorization code was received")
        return self._result

    def close(self) -> None:
        """Stop the listener and release anyone waiting for the redirect."""
        if self._closed:
            return
        self._closed = True
        if self._result is None and self._error is None:
            self._error = "the OAuth listener was closed before the redirect arrived"
        # Wakes a `wait()` blocked in a worker thread, so closing cannot hang
        # for the remainder of the OAuth timeout.
        self._done.set()
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=2)


def _can_prompt_for_browser() -> bool:
    """Whether this session can hand the user a login URL and wait for it."""
    if os.environ.get("CI"):
        return False
    try:
        return sys.stdin.isatty()
    except (AttributeError, ValueError):
        return False


class _KeepRefreshToken(TokenStorage):
    """Storage that puts the sent refresh token into a renewal that left it out.

    The SDK saves a refresh response as soon as it has parsed it. Filling the
    old refresh token in afterwards would take a second save, and a process
    ending between the two would lose a refresh token that is still valid.
    """

    def __init__(self, storage: TokenStorage, refresh_token: str | None) -> None:
        self._storage = storage
        self._refresh_token = refresh_token

    async def get_tokens(self) -> OAuthToken | None:
        return await self._storage.get_tokens()

    async def set_tokens(self, tokens: OAuthToken) -> None:
        if not tokens.refresh_token and self._refresh_token:
            # A server may leave it out when the old one stays valid. The SDK
            # passes the object it keeps in memory, so both stay the same.
            tokens.refresh_token = self._refresh_token
        await self._storage.set_tokens(tokens)

    async def get_client_info(self) -> OAuthClientInformationFull | None:
        return await self._storage.get_client_info()

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        await self._storage.set_client_info(client_info)


class _RecordingOAuthClientProvider(OAuthClientProvider):
    """``OAuthClientProvider`` that records SDK OAuth failures before re-raising.

    A registration or token-exchange failure raised inside the auth flow is
    swallowed by the streamable-HTTP transport, which only reports a
    cancellation. Without this record the caller would blame a cached token
    that may not even exist (#5152).

    With ``can_reauthorize``, it also drops a registration that does not cover
    this session's redirect URI before a full authorization, so the SDK registers
    again instead of sending a URI the server rejects. Without a person to
    authorize, the stored registration stays: another process may be using it.

    A 401 first spends the stored refresh token. The SDK refreshes only a token
    whose expiry it saw itself, so a later session would otherwise ask for a new
    sign-in as soon as the stored access token runs out. The refresh takes the
    place of the authorization step, after the SDK has discovered the token
    endpoint. If it doesn't help, the request runs once more with a full sign-in.
    """

    def __init__(
        self,
        *args,
        errors: list[Exception],
        can_reauthorize: bool,
        sign_in_wait: float = SIGN_IN_LOCK_WAIT_S,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._errors = errors
        self._can_reauthorize = can_reauthorize
        self._sign_in_wait = sign_in_wait
        # Keep the same-provider lock ahead of the cross-process lock, including
        # when the latter is released for a resource request and reacquired.
        self._flow_lock = asyncio.Lock()
        # Why the cross-process lock could not be taken: the cache is read-only.
        # Set under ``_flow_lock`` each time the flow takes that lock.
        self._read_only: OSError | None = None
        # Only touched while the SDK holds its lock around the whole flow.
        self._refresh_on_401 = False
        self._refreshing = False
        self._sent_refresh_token: str | None = None
        self._sent_access_token: str | None = None
        # Whether the holder of _flow_lock waits for a resource response.
        self._resource_in_flight = False
        self._refused_refresh_token: str | None = None

    async def _load_stored_sign_in(self) -> None:
        """Take over the stored tokens: another session may have renewed them.

        Reusing a refresh token that session already spent fails, and some
        servers then revoke the whole sign-in.
        """
        stored = await self.context.storage.get_tokens()
        info = await self.context.storage.get_client_info()
        if info:
            current = self.context.current_tokens
            if (
                stored is None
                or current is None
                or current.access_token != stored.access_token
            ):
                # The in-memory expiry belongs to the old access token.
                self.context.token_expiry_time = None
            self.context.current_tokens = stored
            self.context.client_info = info
        current = self.context.current_tokens
        # A file that can't be read right now raises here, before the refresh
        # token is dropped: that would ask for a browser sign-in needlessly.
        if current and current.refresh_token and self._refresh_endpoint() is None:
            # Also when the file is gone: sign in again instead of failing.
            self.context.current_tokens = current.model_copy(
                update={"refresh_token": None}
            )

    def _refresh_endpoint(self) -> str | None:
        """Where the stored refresh token may be sent, or None if nowhere.

        Only the endpoint that issued it. A sign-in without a recorded endpoint
        (saved by an older gptme, or by an SDK that records no issuer) is not
        trusted: the person signs in again, which records it. Metadata that
        names a different endpoint now means another server, and none found
        this time (a brief outage) falls back to the recorded one. A saved
        sign-in that cannot be read now raises ``OSError``: it is unknown, not
        unbound, so the refresh token is neither sent nor dropped.
        """
        storage = self.context.storage
        saved = (
            storage.saved_token_endpoint()
            if isinstance(storage, FileTokenStorage)
            else None
        )
        metadata = self.context.oauth_metadata
        if saved and metadata and metadata.token_endpoint:
            return saved if _normalized_url(metadata.token_endpoint) == saved else None
        return saved

    def _can_refresh(self) -> bool:
        tokens = self.context.current_tokens
        return (
            self.context.can_refresh_token()
            and tokens is not None
            and tokens.refresh_token != self._refused_refresh_token
            and self._refresh_endpoint() is not None
        )

    async def _refresh_token(self) -> httpx.Request:
        await self._load_stored_sign_in()
        endpoint = self._refresh_endpoint()
        if endpoint is None:
            raise OAuthTokenError("The refresh token is not for this sign-in server")
        request = await super()._refresh_token()
        if _normalized_url(request.url) != endpoint:
            # No metadata this time: the SDK guessed the MCP server's own /token.
            headers = {
                k: v
                for k, v in request.headers.items()
                if k.lower() not in ("host", "content-length")
            }
            request = httpx.Request(
                request.method, endpoint, headers=headers, content=request.content
            )
        tokens = self.context.current_tokens
        self._sent_refresh_token = tokens.refresh_token if tokens else None
        self._sent_access_token = tokens.access_token if tokens else None
        return request

    async def _handle_refresh_response(self, response: httpx.Response) -> bool:
        with self._issuing(response):
            return await self._handle_refresh_response_inner(response)

    async def _handle_refresh_response_inner(self, response: httpx.Response) -> bool:
        storage = self.context.storage
        self.context.storage = _KeepRefreshToken(storage, self._sent_refresh_token)
        try:
            refreshed = await super()._handle_refresh_response(response)
        finally:
            self.context.storage = storage
        if 400 <= response.status_code < 500 and response.status_code != 429:
            self._refused_refresh_token = self._sent_refresh_token
            return await self._take_over_renewed_sign_in()
        return refreshed

    async def _take_over_renewed_sign_in(self) -> bool:
        """Use the tokens of a session that spent the refresh token first.

        It has its answer by now, but may still be saving it.
        """
        deadline = time.monotonic() + _RENEWED_ELSEWHERE_WAIT_S
        while True:
            # Unknown saved credentials must not become a fresh sign-in, even
            # after this session's refresh was refused. Retry on the next call.
            stored = await self.context.storage.get_tokens()
            if stored is None:
                return False
            if (
                stored.refresh_token != self._sent_refresh_token
                or stored.access_token != self._sent_access_token
            ):
                await self._load_stored_sign_in()
                self._refused_refresh_token = None
                return True
            if time.monotonic() >= deadline:
                return False
            await asyncio.sleep(0.05)

    async def _perform_authorization(self) -> httpx.Request:
        # Checked again: the SDK drops tokens of a changed sign-in server.
        if self._refresh_on_401 and self._can_refresh():
            self._refreshing = True
            return await self._refresh_token()
        return await super()._perform_authorization()

    @contextmanager
    def _issuing(self, response: httpx.Response) -> Iterator[None]:
        """Record which endpoint issued the tokens the SDK saves meanwhile."""
        storage = self.context.storage
        if not isinstance(storage, FileTokenStorage):
            yield
            return
        try:
            storage.issuing_endpoint = _normalized_url(response.request.url)
        except RuntimeError:  # a response that knows no request
            storage.issuing_endpoint = None
        try:
            yield
        finally:
            storage.issuing_endpoint = None

    async def _handle_token_response(self, response: httpx.Response) -> None:
        if self._refreshing:
            # A refusal is not an error here: a full sign-in follows.
            await self._handle_refresh_response(response)
        else:
            with self._issuing(response):
                await super()._handle_token_response(response)

    def _drop_unusable_registration(self) -> None:
        info = self.context.client_info
        ours = self.context.client_metadata.redirect_uris
        if not (self._can_reauthorize and info and info.redirect_uris and ours):
            return
        if str(ours[0]) not in {str(uri) for uri in info.redirect_uris}:
            logger.debug("MCP OAuth: registered redirect URI is stale, re-registering")
            self.context.client_info = None

    @asynccontextmanager
    async def _provider_flow_lock(self) -> AsyncGenerator[float, None]:
        # Calls sharing one provider wait here before reaching the file lock.
        # Both waits spend the same budget. The holder keeps this lock (and the
        # SDK its own) while its resource request waits for response headers, so
        # only time the holder spends on credentials is charged: a slow tool
        # call queues the next request as it always did, a consent page does not.
        acquiring = asyncio.ensure_future(self._flow_lock.acquire())
        charged = 0.0
        try:
            while not acquiring.done():
                started = time.monotonic()
                await asyncio.wait({acquiring}, timeout=0.05)
                if not self._resource_in_flight:
                    charged += time.monotonic() - started
                if not acquiring.done() and charged >= self._sign_in_wait:
                    raise OAuthSignInBusy(self._busy_message())
        except BaseException:
            acquiring.cancel()
            if acquiring.done() and not acquiring.cancelled():
                if acquiring.exception() is None:
                    self._flow_lock.release()
            raise
        try:
            yield max(0.0, self._sign_in_wait - charged)
        finally:
            self._flow_lock.release()

    def _busy_message(self) -> str:
        storage = self.context.storage
        note = (
            _read_consent_note(storage.path)
            if isinstance(storage, FileTokenStorage)
            else None
        )
        return _sign_in_busy_message(note, self._sign_in_wait, same_process=True)

    async def async_auth_flow(
        self, request: httpx.Request
    ) -> AsyncGenerator[httpx.Request, httpx.Response]:
        storage = self.context.storage
        try:
            async with self._provider_flow_lock() as wait, AsyncExitStack() as locks:
                self._read_only = None  # may have changed since the last flow
                if isinstance(storage, StaticClientTokenStorage):
                    storage._record_client = False  # not without the lock

                async def acquire_credentials() -> None:
                    nonlocal wait
                    if isinstance(storage, FileTokenStorage):
                        started = time.monotonic()
                        self._read_only = await locks.enter_async_context(
                            _sign_in_lock(storage.path, wait, budget=self._sign_in_wait)
                        )
                        if isinstance(storage, StaticClientTokenStorage):
                            storage._record_client = self._read_only is None
                        wait = max(0.0, wait - (time.monotonic() - started))

                if not self._initialized:
                    await self._initialize()
                # A working access token needs neither a cache reload nor the
                # cross-process lock: another session may be waiting for consent
                # with a replacement registration that has no tokens yet.
                if not self.context.is_token_valid():
                    await acquire_credentials()
                    # Reload before the SDK decides to refresh preemptively: a
                    # newer sign-in may have no refresh token at all.
                    await self._load_stored_sign_in()
                flow = self._locked_auth_flow(request)
                try:
                    next_request = await flow.__anext__()
                    while True:
                        if next_request is request:
                            # Token writes are complete. Never hold the credential
                            # lock while a tool call waits for response headers.
                            await locks.aclose()
                        self._resource_in_flight = next_request is request
                        try:
                            response = yield next_request
                        finally:
                            self._resource_in_flight = False
                        if next_request is request and (
                            response.status_code == 401
                            or (
                                response.status_code == 403
                                and extract_field_from_www_auth(response, "error")
                                == "insufficient_scope"
                            )
                        ):
                            await acquire_credentials()
                        next_request = await flow.asend(response)
                except StopAsyncIteration:
                    return
                finally:
                    await flow.aclose()
        except (OAuthFlowError, OAuthSignInBusy, OSError) as e:
            # The MCP transport hides these failures behind cancellation, even
            # when initialization or acquiring the sign-in lock fails first.
            self._errors.append(e)
            raise

    def _renewal_refused(self, read_only: OSError) -> OSError:
        """The error for a sign-in that must be renewed or created read-only.

        Renewing it anyway would spend the refresh token on tokens that cannot
        be saved, losing the sign-in for every session sharing the cache, and
        without the lock it could race another process for that token.
        """
        storage = self.context.storage
        assert isinstance(storage, FileTokenStorage)
        need = "renewed" if self.context.current_tokens else "created"
        error = OSError(
            read_only.errno,
            f"the MCP sign-in must be {need}, but its cache is not writable or "
            f"cannot be locked ({read_only.strerror}), so it could not be saved; "
            f"check {storage.path.parent} and its lock-file permissions, "
            "sign in once where gptme can save the sign-in, or configure "
            "[mcp.servers.headers] with an Authorization value",
            read_only.filename,
        )
        error.__cause__ = read_only
        return error

    async def _locked_auth_flow(
        self, request: httpx.Request
    ) -> AsyncGenerator[httpx.Request, httpx.Response]:
        if (
            (read_only := self._read_only)
            and not self.context.is_token_valid()
            and self.context.can_refresh_token()
        ):
            # The SDK would refresh before sending the request.
            raise self._renewal_refused(read_only)
        scope_challenge: str | None = None
        for may_refresh in (True, False):
            holds_lock = refreshed = refused = False
            flow = super().async_auth_flow(request)
            try:
                next_request = await flow.__anext__()
                holds_lock = True
                while True:
                    response = yield next_request
                    if (
                        scope_challenge
                        and next_request is request
                        and response.status_code == 401
                    ):
                        # Keep the scope from the preceding 403 through the
                        # unauthenticated discovery/registration restart.
                        response.headers["WWW-Authenticate"] = ", ".join(
                            filter(
                                None,
                                [
                                    scope_challenge,
                                    response.headers.get("WWW-Authenticate"),
                                ],
                            )
                        )
                    if (
                        response.status_code == 401
                        and may_refresh
                        and not self._refreshing
                    ):
                        sent_token = next_request.headers.get("Authorization")
                        await self._load_stored_sign_in()
                        tokens = self.context.current_tokens
                        if (
                            next_request is request
                            and tokens
                            and f"Bearer {tokens.access_token}" != sent_token
                        ):
                            # Try another session's access token before rotating
                            # its refresh token unnecessarily.
                            self._add_auth_header(next_request)
                            response = yield next_request
                        self._refresh_on_401 = (
                            response.status_code == 401 and self._can_refresh()
                        )
                    missing_scope = (
                        response.status_code == 403
                        and extract_field_from_www_auth(response, "error")
                        == "insufficient_scope"
                    )
                    refused = response.status_code == 401 or missing_scope
                    if refused and (read_only := self._read_only):
                        # Registration, refresh and sign-in all save something.
                        raise self._renewal_refused(read_only)
                    if missing_scope:
                        # Refresh cannot add scopes, even after a 401 refresh.
                        self._refresh_on_401 = self._refreshing = False
                    if self._refresh_on_401:
                        pass  # the refresh token belongs to this registration
                    elif refused:
                        self._drop_unusable_registration()
                    if missing_scope and may_refresh:
                        # Older SDKs cannot register a new redirect URI during
                        # step-up. Restart without a token to take the full
                        # authorization path, keeping the challenged scope.
                        scope_challenge = response.headers.get("WWW-Authenticate")
                        self.context.current_tokens = None
                        request.headers.pop("Authorization", None)
                        break
                    next_request = await flow.asend(response)
                    refreshed = refreshed or self._refreshing
            except StopAsyncIteration:
                if not (refreshed and refused):
                    return
            finally:
                if holds_lock:  # not when cancelled while another request has it
                    self._refresh_on_401 = self._refreshing = False
                await flow.aclose()


@dataclass
class OAuthHandler:
    """An ``httpx`` auth handler plus the loopback listener it owns.

    The provider needs a stable redirect URI for the whole session (a refresh
    failure can restart the flow), so the listener cannot be torn down as soon
    as the first token arrives. Bundling them keeps that lifetime explicit.
    """

    provider: OAuthClientProvider
    receiver: LoopbackReceiver
    # The MCP transport reports a failed handshake as a cancellation, which
    # discards the exception that caused it. Keeping the last handler failure
    # here is what lets the caller report "no browser available" instead of a
    # generic 401.
    errors: list[Exception] = field(default_factory=list)

    @property
    def last_error(self) -> Exception | None:
        return self.errors[-1] if self.errors else None

    def close(self) -> None:
        self.receiver.close()


def build_oauth_provider(
    server_name: str,
    url: str,
    *,
    timeout: float = DEFAULT_FLOW_TIMEOUT_S,
    config_dir: Path | None = None,
    can_prompt: bool | None = None,
    static_client: StaticOAuthClient | None = None,
    sign_in_wait: float = SIGN_IN_LOCK_WAIT_S,
) -> OAuthHandler | None:
    """Build the ``httpx`` auth handler for one MCP HTTP server.

    Returns ``None`` when the flow is disabled (``GPTME_MCP_OAUTH=0``), so the
    caller can fall back to static headers unchanged. ``sign_in_wait`` bounds
    how long a request waits for another session's sign-in or refresh.
    """
    if not oauth_enabled():
        return None

    path = token_storage_path(server_name, url, config_dir=config_dir)
    if static_client:
        # Never mistake a configured client (whose secret is intentionally not
        # persisted) for a reusable DCR registration after removing the config.
        path = path.with_name(f"{path.stem}-static{path.suffix}")
    storage = (
        StaticClientTokenStorage(path, static_client)
        if static_client
        else FileTokenStorage(path)
    )
    # Servers may match the redirect URI exactly, port included.
    receiver = LoopbackReceiver(port=storage.registered_port())
    # Cached access/refresh tokens need no listener at the registered port.
    # Keep the configured URI in metadata, even if another session holds it.
    redirect_uri = (
        static_client.redirect_uri() if static_client else receiver.redirect_uri
    )
    metadata = OAuthClientMetadata(
        redirect_uris=[AnyUrl(redirect_uri)],
        client_name="gptme",
        grant_types=["authorization_code", "refresh_token"],
        response_types=["code"],
        token_endpoint_auth_method="none",
    )
    interactive = _can_prompt_for_browser() if can_prompt is None else can_prompt
    errors: list[Exception] = []

    async def redirect_handler(authorization_url: str) -> None:
        nonlocal receiver
        if static_client and receiver.redirect_uri != static_client.redirect_uri():
            # The other session may have exited since we loaded cached tokens.
            receiver.close()
            receiver = LoopbackReceiver(port=static_client.redirect_port)
            handler.receiver = receiver
        if static_client and receiver.redirect_uri != static_client.redirect_uri():
            receiver.close()
            error = OAuthLoginUnavailable(
                f"MCP server '{server_name}': port {static_client.redirect_port} "
                "(oauth_redirect_port) is in use; close the other authorizing "
                "session before signing in again"
            )
            errors.append(error)
            raise error
        if not interactive:
            receiver.close()
            error = OAuthLoginUnavailable(
                "this MCP server requires OAuth, but the current session cannot "
                "open a browser. Run gptme interactively once to authorize it "
                f"(the token is cached in {token_storage_path(server_name, url, config_dir=config_dir).parent}), "
                "or configure [mcp.servers.headers] with an Authorization value."
            )
            errors.append(error)
            raise error
        logger.info(f"MCP OAuth: authorize {server_name} in your browser")
        # This flow holds the sign-in lock until the consent ends.
        _note_consent(path, timeout)
        receiver.reset()
        print(
            f"\nAuthorize gptme for MCP server '{server_name}':\n{authorization_url}\n",
            file=sys.stderr,
        )
        if not webbrowser.open(authorization_url):
            logger.warning("MCP OAuth: could not open a browser; use the URL above")

    async def callback_handler() -> tuple[str, str | None]:
        try:
            code, state = await receiver.wait(timeout)
        except OAuthLoginUnavailable as e:
            errors.append(e)
            raise
        # The provider compares `state` with the value it generated; keeping the
        # nonce opaque here avoids a second, subtly different check.
        return code, state

    provider = _RecordingOAuthClientProvider(
        server_url=url,
        client_metadata=metadata,
        storage=storage,
        redirect_handler=redirect_handler,
        callback_handler=callback_handler,
        timeout=timeout,
        errors=errors,
        can_reauthorize=interactive,
        sign_in_wait=sign_in_wait,
    )
    handler = OAuthHandler(provider=provider, receiver=receiver, errors=errors)
    return handler


def static_oauth_client(server: MCPServerConfig) -> StaticOAuthClient | None:
    """The pre-registered client; secret references require a matching user entry."""
    if not oauth_enabled() or not server.oauth_client_id:
        return None
    port = server.oauth_redirect_port
    if not isinstance(port, int) or not 1024 <= port <= 65535:
        raise MCPOAuthError(
            f"MCP server '{server.name}': oauth_client_id needs oauth_redirect_port "
            "(1024-65535), the port of the redirect URI registered for the client"
        )
    secret = None
    if server.oauth_client_secret_env:
        from ..config.models import mcp_server_destination
        from ..config.user import load_user_config

        # Read the durable user layer, not the merged/in-memory user config:
        # project and imported definitions must not select arbitrary process secrets.
        user_mcp = load_user_config().mcp
        approved = (
            next((s for s in user_mcp.servers if s.name == server.name), None)
            if user_mcp
            else None
        )
        if (
            approved is None
            or mcp_server_destination(approved) != mcp_server_destination(server)
            or approved.oauth_client_id != server.oauth_client_id
            or approved.oauth_redirect_port != server.oauth_redirect_port
            or approved.oauth_client_secret_env != server.oauth_client_secret_env
        ):
            raise MCPOAuthError(
                f"MCP server '{server.name}': oauth_client_secret_env requires a "
                "matching server and OAuth client in your user config"
            )
        secret = os.environ.get(server.oauth_client_secret_env)
        if not secret:
            raise MCPOAuthError(
                f"MCP server '{server.name}': environment variable "
                f"{server.oauth_client_secret_env} (oauth_client_secret_env) is not set"
            )
    return StaticOAuthClient(
        client_id=server.oauth_client_id, redirect_port=port, client_secret=secret
    )


def close_oauth_provider(handler: OAuthHandler | None) -> None:
    """Release the loopback listener owned by ``handler``, if any."""
    if handler is not None:
        handler.close()
