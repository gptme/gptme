"""
Authentication command for gptme providers.

Usage:
    gptme-auth login               # Login to gptme cloud (RFC 8628 Device Flow)
    gptme-auth login --url URL     # Login to a custom gptme instance
    gptme-auth logout              # End the sign-in and remove it from this computer
    gptme-auth status              # Show current login status
    gptme-auth openai-subscription # Authenticate for OpenAI subscription
    gptme-auth grok-subscription   # Authenticate for SuperGrok subscription
"""

import json
import logging
import os
import select
import sys
import time
import webbrowser
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn, TypeVar

import click
from rich.console import Console
from rich.markup import escape

from ..constants import DEFAULT_SERVICE_URL, is_supabase_service_url
from ..util.stdio import allow_unencodable_stdout

if TYPE_CHECKING:
    from ..llm.llm_openai_subscription import DeviceCodeGrant, SubscriptionAuth

logger = logging.getLogger(__name__)
console = Console()

_NO_BROWSER_HELP = (
    "Print the sign-in URL instead of opening a browser. "
    "Implied over SSH and on Linux without a display."
)


# ChatGPT sign-in has a device code for these hosts, and --no-browser turns it off.
_NO_BROWSER_HELP_OPENAI = (
    "Print the sign-in URL instead of opening a browser. Over SSH and on Linux "
    "without a display, a device code is used unless you pass this."
)


def _is_headless() -> bool:
    """True when a browser launched here wouldn't reach the user.

    Over SSH without a display, Python's ``webbrowser`` falls through to a
    terminal browser such as lynx, which takes over the session. Same rules as
    the server's subscription sign-in (see ``gptme.util.headless``): an explicit
    ``BROWSER`` wins, and SSH with a forwarded display is not headless.
    """
    from ..util.headless import is_headless

    return is_headless()


def _should_open_browser(no_browser: bool) -> bool:
    return not no_browser and not _is_headless()


def _print_callback_hint(port: int, callback_url: str | None = None) -> None:
    """Explain how a browser on another machine can reach the local callback."""
    address = callback_url or f"http://localhost:{port}"
    console.print(
        f"  Sign-in finishes by redirecting to {address}, which must reach"
        " this machine.\n"
        "  From another computer, forward the port before opening the URL:\n"
        f"    [cyan]ssh -L {port}:localhost:{port} <this host>[/cyan]\n"
    )


T = TypeVar("T")


def _print_device_code_prompt(
    verification_uri: str,
    user_code: str,
    expires_in: int,
    verification_uri_complete: str | None = None,
) -> None:
    """Show the device-flow instructions (shared by all device-code logins)."""
    if verification_uri_complete:
        console.print("  Open this URL in your browser:")
        console.print(
            f"\n  [bold cyan]{escape(str(verification_uri_complete))}[/bold cyan]\n"
        )
        console.print(
            f"  Or go to [cyan]{escape(str(verification_uri))}[/cyan] and enter code:"
        )
    else:
        console.print("  Open this URL in a browser on any device:")
        console.print(f"\n  [bold cyan]{escape(str(verification_uri))}[/bold cyan]\n")
        console.print("  and enter code:")
    console.print(f"\n  [bold yellow]{escape(str(user_code))}[/bold yellow]\n")
    console.print(f"  Code expires in {expires_in // 60} minutes.\n")


def _maybe_open_browser(url: str, no_browser: bool) -> None:
    """Best-effort browser launch, skipped with --no-browser or on headless hosts."""
    if not _should_open_browser(no_browser):
        return
    try:
        webbrowser.open(url)
        console.print("  [dim](Opened browser automatically)[/dim]\n")
    except Exception:
        pass  # Browser open is best-effort


@dataclass
class _SlowDown:
    """Poll result asking to back off to a new polling interval."""

    interval: float


class _DeviceAuthError(Exception):
    """Terminal device-flow failure; the message is shown to the user."""


def _fail(message: str) -> NoReturn:
    console.print("\n")
    console.print(f"[red]✗ {escape(message)}[/red]")
    sys.exit(1)


def _poll_device_authorization(
    poll: Callable[[], "T | _SlowDown | None"],
    *,
    interval: float,
    expires_in: float,
) -> T:
    """Poll a device-flow token endpoint until approval, denial or expiry.

    ``poll`` returns ``None`` while authorization is pending, ``_SlowDown`` to
    back off, or the final result. It raises ``_DeviceAuthError`` for terminal
    failures. Network and server errors (5xx) are retried until the deadline: the
    device code stays valid, so a blip during browser approval shouldn't abort
    the login.
    """
    import requests  # lazy: ~40 ms, only needed once a flow actually starts

    console.print("  Waiting for authorization", end="")
    deadline = time.monotonic() + expires_in
    current_interval = interval
    last_network_error: Exception | None = None

    while time.monotonic() < deadline:
        # A server that sends 0 must not make us poll in a tight loop.
        time.sleep(max(current_interval, 1))
        console.print(".", end="")  # progress dots while polling

        try:
            outcome = poll()
        except (
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
            requests.exceptions.HTTPError,
        ) as e:
            last_network_error = e
            console.print("[dim]![/dim]", end="")
            continue
        except _DeviceAuthError as e:
            _fail(str(e))
        last_network_error = None

        if outcome is None:
            continue  # authorization pending
        if isinstance(outcome, _SlowDown):
            current_interval = outcome.interval
            continue
        console.print("\n")
        return outcome

    console.print("\n")
    console.print("[red]✗ Timed out waiting for authorization.[/red]")
    console.print("  The code has expired. Start the sign-in again to get a new one.")
    if last_network_error is not None:
        console.print(
            f"  The token endpoint was unavailable at the end: {escape(str(last_network_error))}"
        )
    sys.exit(1)


@click.group()
def main():
    """Authenticate with various gptme providers."""
    allow_unencodable_stdout()


@main.command("login")
@click.option(
    "--url",
    default=DEFAULT_SERVICE_URL,
    show_default=True,
    help="gptme service URL (used for LLM API and token storage).",
)
@click.option(
    "--auth-url",
    default=None,
    show_default=False,
    help=(
        "Override the device-auth endpoint base URL. "
        "Defaults to the Supabase edge function used by gptme.ai."
    ),
)
@click.option(
    "--no-browser",
    is_flag=True,
    default=False,
    help="Don't open the browser automatically.",
)
def auth_login(url: str, auth_url: str | None, no_browser: bool):
    """Login to gptme cloud using RFC 8628 Device Flow.

    Initiates an OAuth Device Authorization Grant flow:

    \b
    1. Requests a device code from the gptme service
    2. Prompts you to visit a URL and enter a code in your browser
    3. Polls until you approve (or the code expires)
    4. Saves the token for future use

    Works great for SSH sessions and headless environments.
    """
    import requests  # lazy: ~40 ms, only needed once a flow actually starts

    from ..llm.llm_gptme import (
        DEFAULT_DEVICE_AUTH_URL,
    )

    base_url = url.rstrip("/")
    auth_base = (auth_url or DEFAULT_DEVICE_AUTH_URL).rstrip("/")
    authorize_url = f"{auth_base}/authorize"
    token_url = f"{auth_base}/token"

    console.print(f"\n[bold]Logging in to {escape(base_url)}[/bold]\n")

    # Step 1: Request device authorization
    try:
        for wait in (1, 3, None):
            resp = requests.post(
                authorize_url, json={"client_id": "gptme-cli"}, timeout=15
            )
            if resp.status_code < 500 or wait is None:
                break
            time.sleep(wait)  # a server restarting behind its proxy
        resp.raise_for_status()
    except requests.exceptions.Timeout:
        console.print(f"[red]✗ Timed out connecting to {escape(auth_base)}[/red]")
        sys.exit(1)
    except requests.exceptions.ConnectionError:
        console.print(f"[red]✗ Could not connect to {escape(auth_base)}[/red]")
        console.print("  Check your --auth-url argument.")
        sys.exit(1)
    except requests.exceptions.HTTPError as e:
        status = e.response.status_code if e.response is not None else "unknown"
        console.print(f"[red]✗ Authorization request failed: {status}[/red]")
        sys.exit(1)
    except requests.exceptions.RequestException as e:
        # MissingSchema, InvalidURL, and other bad-argument faults the
        # specific catches above don't cover: a clean exit, not a traceback (#7731)
        console.print(
            f"[red]✗ Could not reach {escape(auth_base)}: {escape(str(e))}[/red]"
        )
        console.print("  Check your --auth-url argument.")
        sys.exit(1)

    try:
        data = resp.json()
        device_code = data["device_code"]
        user_code = data["user_code"]
        verification_uri = data["verification_uri"]
    except (json.JSONDecodeError, KeyError) as e:
        console.print(f"[red]✗ Unexpected response from server: {escape(str(e))}[/red]")
        sys.exit(1)

    verification_uri_complete = data.get(
        "verification_uri_complete", f"{verification_uri}?code={user_code}"
    )
    expires_in = data.get("expires_in", 900)
    interval = data.get("interval", 5)

    # Step 2: Show the user what to do
    _print_device_code_prompt(
        verification_uri, user_code, expires_in, verification_uri_complete
    )
    _maybe_open_browser(verification_uri_complete, no_browser)

    # Step 3: Poll for token
    def poll() -> dict | _SlowDown | None:
        nonlocal interval
        poll_resp = requests.post(
            token_url,
            json={
                "client_id": "gptme-cli",
                "device_code": device_code,
                "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
            },
            timeout=15,
        )
        if poll_resp.status_code == 200:
            try:
                token_data = poll_resp.json()
                token_data["access_token"]
            except (json.JSONDecodeError, KeyError) as e:
                raise _DeviceAuthError(f"Unexpected token response: {e}") from e
            return token_data

        if poll_resp.status_code >= 500:
            raise requests.exceptions.HTTPError(
                f"HTTP {poll_resp.status_code}", response=poll_resp
            )

        # A 429 can carry an answer about the sign-in (RFC 8628). Anything else in
        # it, such as a proxy's page, only means: ask less often.
        rate_limited = poll_resp.status_code == 429
        try:
            error_data = poll_resp.json()
        except json.JSONDecodeError:
            error_data = None
        if not isinstance(error_data, dict):
            if not rate_limited:
                raise _DeviceAuthError(
                    f"Unexpected server response (HTTP {poll_resp.status_code})"
                )
            error_data = {}
        error = error_data.get("error", "unknown_error")

        if error == "authorization_pending":
            return None  # normal, keep polling
        if error == "slow_down":
            interval = error_data.get("interval", interval + 5)
            return _SlowDown(interval)
        if error == "access_denied":
            raise _DeviceAuthError("Authorization was denied.")
        if error == "expired_token":
            raise _DeviceAuthError("Device code expired. Please try again.")
        if rate_limited:
            interval += 5
            return _SlowDown(interval)
        raise _DeviceAuthError(f"Unexpected error: {error}")

    token_data = _poll_device_authorization(
        poll, interval=interval, expires_in=expires_in
    )
    access_token = token_data["access_token"]
    sub = token_data.get("sub")

    from ..llm.llm_gptme import _save_token

    token_entry: dict = {
        "access_token": access_token,
        "expires_at": time.time() + token_data.get("expires_in", 86400),
        "server_url": base_url,
        "auth_url": auth_base,  # where `logout` ends it
        "sub": sub,
    }
    # Only store base_url for the default Supabase service.
    # Custom server tokens rely on the server_url+/v1 fallback in get_base_url().
    if is_supabase_service_url(base_url):
        token_entry["base_url"] = f"{base_url}/functions/v1/messages"
    _save_token(token_entry, base_url)

    console.print("[green bold]✓ Authorization successful![/green bold]")
    if sub:
        console.print(f"  Logged in as: {escape(str(sub))}")
    console.print(f"  Token saved for {escape(base_url)}")
    console.print("\n  You can now use: [cyan]gptme -m gptme[/cyan]")


def _revoke_stored_token(token_path: Path, service_url: str) -> str | None:
    """End a stored sign-in on the server that issued it.

    Returns None when a copy of the token is of no use any more, else a sentence
    for the user that says why it may still be.
    """
    import requests  # lazy, like in login

    from ..llm.llm_gptme import (
        _LEGACY_SERVICE_URLS,
        DEFAULT_DEVICE_AUTH_URL,
    )

    try:
        data = json.loads(token_path.read_bytes())
        token = data["access_token"]
    except (OSError, ValueError, RecursionError, KeyError, TypeError):
        return None  # not a sign-in gptme could have used
    if not isinstance(token, str) or not token:
        return None

    until = ""
    expires_at = data.get("expires_at")
    if isinstance(expires_at, int | float) and expires_at:
        try:
            expiry = datetime.fromtimestamp(expires_at, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            pass
        else:
            if expiry <= datetime.now(tz=timezone.utc):
                return None
            until = f" until {expiry:%Y-%m-%d %H:%M} UTC"

    managed = is_supabase_service_url(service_url) or (
        service_url in _LEGACY_SERVICE_URLS
    )
    auth_url = data.get("auth_url")
    if not isinstance(auth_url, str) or not auth_url:
        # Saved before `login` noted it. Only gptme.ai's own is known: another
        # service's token must not be sent there.
        auth_url = DEFAULT_DEVICE_AUTH_URL if managed else None

    if auth_url is None:
        reason = "gptme doesn't know where to end it on the server"
    else:
        try:
            resp = requests.post(
                f"{auth_url.rstrip('/')}/revoke",
                headers={"Authorization": f"Bearer {token}"},
                timeout=10,
                allow_redirects=False,
            )
        except (requests.exceptions.RequestException, UnicodeError) as e:
            logger.debug("Could not revoke the token: %s", type(e).__name__)
            reason = "The server could not be reached"
        else:
            try:
                body = resp.json()
            except ValueError:
                body = None
            if (
                resp.status_code == 200
                and isinstance(body, dict)
                and body.get("revoked") is True
            ):
                return None
            reason = f"The server did not end it (HTTP {resp.status_code})"

    warning = f"{reason}, so a copy of it may still work{until}."
    if managed:
        warning += " You can revoke it at https://gptme.ai/account/settings"
    return warning


def _sign_out(token_path: Path, service_url: str) -> None:
    """End the sign-in on the server and remove it from this computer."""
    try:
        warning = _revoke_stored_token(token_path, service_url)
    finally:
        # Also after Ctrl+C while the server is slow.
        token_path.unlink(missing_ok=True)
    if warning is None:
        console.print(f"[green]✓ Logged out from {escape(service_url)}[/green]")
        return
    console.print(
        f"[green]✓ Removed the sign-in to {escape(service_url)} from this computer[/green]"
    )
    console.print(f"[yellow]  {escape(warning)}[/yellow]")


@main.command("logout")
@click.option(
    "--url",
    default=DEFAULT_SERVICE_URL,
    show_default=True,
    help="gptme service URL to log out from.",
)
def auth_logout(url: str):
    """Log out of gptme cloud.

    Ends the sign-in on the server and removes it from this computer. If the
    server can't be reached, it is still removed here, and you are told so.
    """
    from ..llm.llm_gptme import (
        _LEGACY_SERVICE_URLS,
        DEFAULT_SERVICE_URL,
        _get_token_path,
    )

    base_url = url.rstrip("/")
    token_path = _get_token_path(base_url)
    if token_path.exists():
        _sign_out(token_path, base_url)
    elif base_url == DEFAULT_SERVICE_URL:
        # Migration fallback: check legacy service URL paths so users authenticated
        # before the Supabase migration can actually log out.
        for legacy_url in _LEGACY_SERVICE_URLS:
            legacy_path = _get_token_path(legacy_url)
            if legacy_path.exists():
                _sign_out(legacy_path, legacy_url)
                return
        console.print(f"[yellow]No credentials stored for {escape(base_url)}[/yellow]")
    else:
        console.print(f"[yellow]No credentials stored for {escape(base_url)}[/yellow]")


@main.command("status")
@click.option(
    "--url",
    default=DEFAULT_SERVICE_URL,
    show_default=True,
    help="gptme service URL to check.",
)
def auth_status(url: str):
    """Show current login status for gptme cloud."""
    from ..llm.llm_gptme import DEFAULT_SERVICE_URL, _load_token, sign_in_expired

    base_url = url.rstrip("/")
    # Without a URL the lookup also finds tokens saved under a legacy service URL.
    service_url = None if base_url == DEFAULT_SERVICE_URL else base_url
    # `login` stores the token under its own --url (default: DEFAULT_SERVICE_URL),
    # so a custom status URL needs the same --url to fix the right sign-in.
    login_cmd = "gptme-auth login"
    if base_url != DEFAULT_SERVICE_URL:
        login_cmd += f" --url {base_url}"
    if sign_in_expired(service_url):
        console.print(
            f"[yellow]Your sign-in to {escape(base_url)} has expired[/yellow]"
        )
        console.print(f"  Run: [cyan]{escape(login_cmd)}[/cyan]")
        return

    token_data = _load_token(service_url)

    if not token_data:
        console.print(f"[yellow]Not logged in to {escape(base_url)}[/yellow]")
        console.print(f"  Run: [cyan]{escape(login_cmd)}[/cyan]")
        return

    sub = token_data.get("sub", "unknown")
    expires_at = token_data.get("expires_at")
    if expires_at:
        dt = datetime.fromtimestamp(expires_at, tz=timezone.utc)
        expiry = f" (expires {dt.strftime('%Y-%m-%d %H:%M UTC')})"
    else:
        expiry = ""

    console.print(f"[green]✓ Logged in to {escape(base_url)}[/green]")
    console.print(f"  User: {escape(str(sub))}{expiry}")


@main.command("openai-subscription")
@click.option("--no-browser", is_flag=True, default=False, help=_NO_BROWSER_HELP_OPENAI)
def auth_openai_subscription(no_browser: bool):
    """Authenticate with OpenAI using your ChatGPT Plus/Pro subscription.

    By default this opens a browser for you to log in with your OpenAI
    account. On SSH/headless hosts (no DISPLAY), it uses device code login
    instead: open the printed URL on any device and enter the code
    (set GPTME_HEADLESS=1 to use it on a desktop too). If device code login
    is not enabled for the account, it falls back to the browser login.
    After successful login, tokens are stored locally for future use.

    With --no-browser (browser login), if the browser can't reach this
    host's localhost:1455 callback, paste the final URL into the terminal.
    """
    console.print("\n[bold]OpenAI Subscription Authentication[/bold]\n")
    if not no_browser and _is_headless():
        console.print(
            "  [dim](Pass --no-browser to use the localhost-callback login instead.)[/dim]\n"
        )

    try:
        auth = openai_subscription_login(no_browser)
    except Exception as e:
        console.print("\n[red bold]✗ Authentication failed[/red bold]")
        console.print(f"  Error: {escape(str(e))}")
        logger.debug("Full error:", exc_info=True)
        sys.exit(1)

    console.print("\n[green bold]✓ Authentication successful![/green bold]")
    console.print(f"  Account ID: {escape(str(auth.account_id[:20]))}...")
    from ..llm.models import get_recommended_model  # slow to import

    model = f"openai-subscription/{get_recommended_model('openai-subscription')}"
    console.print(f"\nYou can now use models like: [cyan]{model}[/cyan]")


def openai_subscription_login(no_browser: bool = False) -> "SubscriptionAuth":
    """Sign in to a ChatGPT subscription the way that works on this host.

    Headless/SSH hosts use device code login, falling back to the browser
    login when the server gives out no code. Shared by
    ``gptme-auth openai-subscription`` and first-run setup.
    """
    from ..llm.llm_openai_subscription import DeviceCodeUnavailable

    if not no_browser and _is_headless():
        console.print(
            "No display detected (SSH/headless session); using device code login.\n"
        )
        try:
            return _openai_subscription_device_login(no_browser)
        except DeviceCodeUnavailable as e:
            console.print(
                f"Device code login is not available ({escape(str(e))}); "
                "using the browser login instead.\n"
            )
    return _openai_subscription_browser_login(no_browser)


def _fd_line_reader(fd: int, poll_interval: float = 0.5) -> Callable[[], str]:
    """Line reader for the paste fallback that never blocks for long.

    Returns ``""`` when nothing arrives within ``poll_interval`` and raises
    ``EOFError`` at end of input. Unlike ``input()`` (C-level readline / the
    stdin buffer lock), a daemon thread waiting in ``select`` cannot hang or
    abort interpreter shutdown once the login finishes another way.
    """
    buf = b""

    def read_line() -> str:
        nonlocal buf
        while b"\n" not in buf:
            ready, _, _ = select.select([fd], [], [], poll_interval)
            if not ready:
                return ""
            chunk = os.read(fd, 4096)
            if not chunk:
                raise EOFError
            buf += chunk
        line, buf = buf.split(b"\n", 1)
        return line.decode(errors="replace")

    return read_line


def _openai_subscription_browser_login(no_browser: bool) -> "SubscriptionAuth":
    from ..llm.llm_openai_subscription import OAUTH_CALLBACK_PORT, oauth_authenticate

    open_browser = _should_open_browser(no_browser)
    if open_browser:
        console.print("This will open your browser to log in with your OpenAI account.")
    else:
        _print_callback_hint(OAUTH_CALLBACK_PORT)
    console.print("Your ChatGPT Plus/Pro subscription will be used for API access.\n")

    read_callback_url = None
    if not open_browser and os.name == "posix" and sys.stdin.isatty():
        read_callback_url = _fd_line_reader(sys.stdin.fileno())

    return oauth_authenticate(
        on_url_ready=lambda _url: open_browser,
        read_callback_url=read_callback_url,
    )


def _openai_subscription_device_login(no_browser: bool) -> "SubscriptionAuth":
    from ..llm.llm_openai_subscription import (
        DEVICE_AUTH_EXPIRES_IN,
        complete_device_code_login,
        poll_device_code,
        request_device_code,
    )

    console.print("Sign in with your ChatGPT Plus/Pro account using a one-time code.\n")
    device_code = request_device_code()

    _print_device_code_prompt(
        device_code.verification_url, device_code.user_code, DEVICE_AUTH_EXPIRES_IN
    )
    console.print(
        "  [dim]Continue only if you started this login in gptme.\n"
        "  If a website or another person gave you this code, cancel.[/dim]\n"
    )
    _maybe_open_browser(device_code.verification_url, no_browser)

    def poll() -> "DeviceCodeGrant | None":
        try:
            return poll_device_code(device_code)
        except ValueError as e:
            raise _DeviceAuthError(str(e)) from e

    grant = _poll_device_authorization(
        poll,
        interval=device_code.interval,
        expires_in=DEVICE_AUTH_EXPIRES_IN,
    )
    console.print("  Exchanging authorization code for tokens...")
    return complete_device_code_login(grant)


@main.command("grok-subscription")
@click.option("--no-browser", is_flag=True, default=False, help=_NO_BROWSER_HELP)
def auth_grok_subscription(no_browser: bool):
    """Authenticate with xAI using your SuperGrok subscription.

    If you have the grok CLI installed and have run ``grok login``, gptme
    will automatically reuse those tokens — no extra steps needed.

    If you don't have the grok CLI, this command guides you through the same
    OAuth flow to obtain tokens stored at ~/.config/gptme/oauth/grok_subscription.json.
    """
    from ..llm.llm_grok_subscription import (
        OAUTH_AUTH_URL,
        OAUTH_CALLBACK_PORT,
        OAUTH_CLIENT_ID,
        OAUTH_SCOPES,
        OAUTH_TOKEN_URL,
        _get_grok_cli_auth_path,
        _load_grok_cli_tokens,
        _save_tokens,
        callback_handler,
        oauth_callback_url,
    )

    # If grok CLI tokens already exist and are valid, skip the OAuth flow
    cli_auth = _load_grok_cli_tokens()
    if cli_auth is not None:
        import time

        if time.time() < cli_auth.expires_at - 300:
            console.print("\n[bold]Grok Subscription Authentication[/bold]\n")
            console.print(
                f"[green]✓ Found valid grok CLI tokens at {escape(str(_get_grok_cli_auth_path()))}[/green]"
            )
            console.print(
                "\nYou can now use models like: [cyan]grok-subscription/grok-4.7[/cyan]"
            )
            return

    # Full OAuth PKCE flow (for users without grok CLI)
    import base64
    import hashlib
    import secrets
    import threading
    import time
    import webbrowser
    from urllib.parse import urlencode

    import requests  # lazy: only needed for the PKCE flow

    from ..util.loopback_server import LoopbackHTTPServer

    console.print("\n[bold]Grok Subscription Authentication[/bold]\n")
    if _should_open_browser(no_browser):
        console.print("This will open your browser to log in with your xAI account.")
    console.print("Your SuperGrok subscription will be used for API access.\n")

    # PKCE
    code_verifier = secrets.token_urlsafe(32)
    digest = hashlib.sha256(code_verifier.encode()).digest()
    code_challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
    state = secrets.token_urlsafe(16)

    callback_url = oauth_callback_url()

    auth_params = {
        "client_id": OAUTH_CLIENT_ID,
        "redirect_uri": callback_url,
        "response_type": "code",
        "scope": OAUTH_SCOPES,
        "state": state,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
    }
    auth_url = f"{OAUTH_AUTH_URL}?{urlencode(auth_params)}"

    # Local callback server
    result: dict = {}

    _Handler = callback_handler(state, result)

    try:
        server = LoopbackHTTPServer(("127.0.0.1", OAUTH_CALLBACK_PORT), _Handler)
        server.timeout = 120
    except OSError as e:
        console.print(
            f"[red]✗ Could not start callback server on port {OAUTH_CALLBACK_PORT}: {escape(str(e))}[/red]"
        )
        sys.exit(1)

    if _should_open_browser(no_browser):
        console.print("   Opening browser for xAI authentication...")
        console.print(
            f"   If browser doesn't open, visit:\n   {auth_url}",
            markup=False,
            highlight=False,
            soft_wrap=True,
        )

        def _open():
            time.sleep(0.5)
            webbrowser.open(auth_url)

        threading.Thread(target=_open, daemon=True).start()
    else:
        _print_callback_hint(OAUTH_CALLBACK_PORT, callback_url)
        console.print("   Open this URL to authenticate:")
        console.print(f"   {auth_url}", markup=False, highlight=False, soft_wrap=True)
    console.print(f"   Waiting for callback on port {OAUTH_CALLBACK_PORT}...")

    _auth_deadline = time.time() + 300  # 5-minute overall timeout
    try:
        while "code" not in result and "error" not in result:
            if time.time() > _auth_deadline:
                console.print(
                    "\n[red bold]✗ Authentication timed out after 5 minutes.[/red bold]"
                )
                sys.exit(1)
            server.handle_request()
    finally:
        server.server_close()

    if "error" in result:
        console.print(
            f"\n[red bold]✗ Authentication failed: {escape(str(result['error']))}[/red bold]"
        )
        sys.exit(1)

    console.print("   Exchanging authorization code for tokens...")
    try:
        token_resp = requests.post(
            OAUTH_TOKEN_URL,
            data={
                "client_id": OAUTH_CLIENT_ID,
                "grant_type": "authorization_code",
                "code": result["code"],
                "redirect_uri": callback_url,
                "code_verifier": code_verifier,
            },
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=30,
        )
        if token_resp.status_code != 200:
            raise ValueError(
                f"Token exchange failed: {token_resp.status_code} {token_resp.text[:200]}"
            )
        tokens = token_resp.json()
        access_token = tokens.get("access_token")
        refresh_token = tokens.get("refresh_token")
        if not access_token:
            raise ValueError("No access token in response")
        expires_in = tokens.get("expires_in", 21600)

        from ..llm.llm_grok_subscription import SubscriptionAuth

        auth = SubscriptionAuth(
            access_token=access_token,
            refresh_token=refresh_token,
            expires_at=time.time() + expires_in,
        )
        _save_tokens(auth)
    except Exception as e:
        console.print(
            f"\n[red bold]✗ Token exchange failed: {escape(str(e))}[/red bold]"
        )
        sys.exit(1)

    console.print("\n[green bold]✓ Authentication successful![/green bold]")
    console.print(
        "\nYou can now use models like: [cyan]grok-subscription/grok-4.7[/cyan]"
    )


@main.command("openrouter")
@click.option(
    "--no-browser",
    is_flag=True,
    help="Print the sign-in URL without opening a browser (use one on this machine).",
)
def auth_openrouter(no_browser: bool):
    """Authenticate with OpenRouter via PKCE OAuth and store a permanent API key.

    Opens a browser so you can sign in to openrouter.ai.  After successful
    sign-in, a permanent API key (``sk-or-v1-…``) is exchanged and saved to
    the gptme config as ``env.OPENROUTER_API_KEY``.

    You can then use any model on OpenRouter::

        gptme --model openrouter/anthropic/claude-sonnet-4-6 "Hello"
    """
    try:
        from ..llm.llm_openrouter_subscription import oauth_get_api_key
    except ImportError as exc:
        console.print(
            f"[red]✗ Could not import OpenRouter OAuth module: {escape(str(exc))}[/red]"
        )
        sys.exit(1)

    console.print("\n[bold]OpenRouter Authentication[/bold]\n")
    if _should_open_browser(no_browser):
        console.print("This will open your browser to sign in to openrouter.ai.")
    console.print(
        "After sign-in, a permanent API key will be created and saved to your"
        " gptme config.\n"
    )

    from ..llm.llm_openrouter_subscription import OAUTH_CALLBACK_PORT

    def on_url_ready(url: str) -> bool:
        open_browser = _should_open_browser(no_browser)
        if open_browser:
            console.print("Open this URL in a browser on this machine to sign in:")
        else:
            _print_callback_hint(OAUTH_CALLBACK_PORT)
            console.print("Open this URL to sign in:")
        console.print(url, markup=False, highlight=False, soft_wrap=True)
        return open_browser

    try:
        api_key = oauth_get_api_key(on_url_ready=on_url_ready)
    except RuntimeError as exc:
        console.print(
            f"\n[red bold]✗ Authentication failed: {escape(str(exc))}[/red bold]"
        )
        sys.exit(1)

    # Persist to config
    from ..config import set_config_value

    try:
        set_config_value("env.OPENROUTER_API_KEY", api_key, local=True, reload=False)
    except Exception as exc:
        # The OAuth exchange already minted a permanent key on the user's
        # OpenRouter account; the only copy is in memory. Show it only to a
        # person at a terminal: when an agent runs this in a shell tool, or the
        # output goes to a file or pipe, the key would land in the conversation
        # (and at the model provider) or in a log.
        console.print(
            f"\n[red bold]✗ Could not save the API key to your gptme config:"
            f" {escape(str(exc))}[/red bold]"
        )
        if sys.stdout.isatty():
            console.print(
                "\nYour new OpenRouter API key was created but not saved. Keep it"
                " safe, then either fix the config file and add it manually as"
                " [cyan]env.OPENROUTER_API_KEY[/cyan] (e.g. in"
                " [cyan]config.local.toml[/cyan]), or export it:"
            )
            # soft_wrap: a real key is longer than 80 columns with the prefix,
            # and a hard wrap would split it across lines (and past redaction).
            console.print(
                f"\n  OPENROUTER_API_KEY={api_key}\n",
                markup=False,
                highlight=False,
                soft_wrap=True,
            )
        else:
            console.print(
                "\nYour new OpenRouter API key was created but not saved. It is not"
                " printed because stdout is not a terminal; run `gptme-auth"
                " openrouter` again from a terminal after fixing the config file."
            )
        console.print(
            "You can revoke the key at https://openrouter.ai/settings/keys"
            " if you do not need it."
        )
        sys.exit(1)

    console.print("\n[green bold]✓ Authentication successful![/green bold]")
    console.print(f"  API key saved to config (key: {escape(str(api_key[:16]))}…)")
    console.print(
        "\nYou can now use any OpenRouter model, for example:\n"
        "  [cyan]gptme --model openrouter/anthropic/claude-sonnet-4-6 'Hello'[/cyan]"
    )


if __name__ == "__main__":
    main()
