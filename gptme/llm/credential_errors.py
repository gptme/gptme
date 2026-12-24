"""Say which credential a provider rejected, where it came from and how to fix it.

A mistyped or expired key is a common first-run failure. The SDKs report it as
a bare 401 with a serialized body, which names neither the key nor its source.
"""

import os
from typing import TYPE_CHECKING

from .recovery import _reason_in_body, describe_connection_failure

if TYPE_CHECKING:
    from ..config import Config

# Set by ``reply()``, which knows the provider. The SDK class does not tell:
# most providers are reached through the OpenAI SDK.
PROVIDER_ATTR = "_gptme_llm_provider"

# Providers whose key ``LLM_PROXY_API_KEY`` replaces (see ``llm_openai.init``
# and ``llm_anthropic.init``).
_PROXY_KEY_PROVIDERS = frozenset({"openai", "anthropic", "openrouter", "requesty"})

_SIGN_IN_COMMANDS = {
    "openai-subscription": "gptme-auth openai-subscription",
    "grok-subscription": "gptme-auth grok-subscription",
    "gptme": "gptme-auth login",
}

_FIX_THERE = "Set a working key there and restart gptme."


def _env_key_source(config: "Config", env_var: str) -> str | None:
    """Where ``config.get_env(env_var)`` found the key, or None if it is not set."""
    value = config.get_env(env_var)
    if not value:
        return None
    # Mirror ``Config.get_env``: ``GPTME_<KEY>`` and ``<KEY>`` are both env names,
    # and the config file is always read under the bare key.
    bare = env_var.removeprefix("GPTME_")
    for name in (f"GPTME_{bare}", bare):
        if os.environ.get(name) == value:
            return f"the {name} environment variable"
    return f"{bare} in your gptme config"


def _uses_proxy_key(provider: str, error: BaseException) -> bool:
    """Whether ``LLM_PROXY_API_KEY``, if set, was the key sent."""
    if provider != "gptme":
        return provider in _PROXY_KEY_PROVIDERS
    # Claude models on gptme.ai go through the Anthropic SDK, which ignores the
    # proxy settings (``llm_anthropic._get_gptme_client``).
    from ..config import get_config

    via_anthropic = type(error).__module__.split(".", 1)[0] == "anthropic"
    return not via_anthropic and bool(get_config().get_env("LLM_PROXY_URL"))


def _is_sign_in(provider: str, error: BaseException) -> bool:
    """Whether the request used a sign-in rather than a key."""
    if provider != "gptme":
        return provider in _SIGN_IN_COMMANDS
    # gptme.ai takes either, and a proxy key goes before both.
    from ..config import get_config
    from .llm_gptme import _load_token

    if _uses_proxy_key(provider, error) and get_config().get_env("LLM_PROXY_API_KEY"):
        return False
    if (_load_token() or {}).get("access_token"):
        return True
    # A session can outlive its sign-in, and ``_load_token`` then reports the
    # expired token as missing. Without a key it is the only credential there was.
    return not get_config().get_env("GPTME_CLOUD_API_KEY") and bool(
        (_load_token(allow_expired=True) or {}).get("access_token")
    )


def _key_advice(provider: str, reason: str, error: BaseException) -> str | None:
    """Name the source of ``provider``'s API key and how to replace it."""
    from ..config import get_config
    from ..credentials import STORED_CREDENTIALS_SOURCE, get_stored_api_key
    from . import PROVIDER_API_KEYS
    from .llm_gptme import _load_token
    from .validate import PROVIDER_DOCS

    config = get_config()
    if _uses_proxy_key(provider, error) and (
        source := _env_key_source(config, "LLM_PROXY_API_KEY")
    ):
        # The proxy issued this key, so the provider's key page does not help.
        return f"The key comes from {source}. {_FIX_THERE}"

    env_var = (
        "GPTME_CLOUD_API_KEY"
        if provider == "gptme"
        else PROVIDER_API_KEYS.get(provider)
    )
    if env_var is None:
        return None
    if source := _env_key_source(config, env_var):
        advice = f"The key comes from {source}. {_FIX_THERE}"
    elif get_stored_api_key(provider):
        advice = (
            f"The key comes from {STORED_CREDENTIALS_SOURCE}. "
            f"Replace it there, or set {env_var}, and restart gptme."
        )
    else:
        return None
    if provider == "gptme" and _load_token(allow_expired=True):
        # Token and key together: the token goes first, so it may be what expired.
        advice += f" If you signed in instead, run: {_SIGN_IN_COMMANDS[provider]}"
    docs = PROVIDER_DOCS.get(provider)
    if docs and docs not in reason:  # OpenAI's own text already links it
        advice += f" Get one at {docs}"
    return advice


def _status_code(error: BaseException) -> int | None:
    status = getattr(error, "status_code", None)
    if status is None:
        status = getattr(getattr(error, "response", None), "status_code", None)
    return status


def _describe_serialized_body(error: BaseException) -> str | None:
    """The provider's sentence instead of a dict dump, or None if there is none.

    The Anthropic SDK puts the whole body in its message, which buries what the
    user needs ("Your credit balance is too low ...").
    """
    body = getattr(error, "body", None)
    status = _status_code(error)
    if (
        status is None
        or not isinstance(body, dict | list)
        or str(body) not in str(error)
    ):
        return None
    reason = _reason_in_body(body)
    return f"Error code: {status} - {reason}" if reason else None


def describe_rejected_credentials(error: BaseException) -> str | None:
    """Explain a provider 401 raised by ``reply()``, or None for other errors.

    The key itself is never printed.
    """
    provider = getattr(error, PROVIDER_ATTR, None)
    if not provider or _status_code(error) != 401:
        return None

    reason = _reason_in_body(getattr(error, "body", None)) or str(error)
    sign_in = _SIGN_IN_COMMANDS[provider] if _is_sign_in(provider, error) else None
    credential = "sign-in" if sign_in else "API key"
    text = f"{provider} rejected the {credential} (401: {reason.rstrip('.')})."
    advice = (
        f"Sign in again with: {sign_in}"
        if sign_in
        else _key_advice(provider, reason, error)
    )
    return f"{text}\n{advice}" if advice else text


def describe_provider_failure(error: BaseException) -> str:
    """The text to show a user for a failed LLM request."""
    return (
        describe_connection_failure(error)
        or describe_rejected_credentials(error)
        or _describe_serialized_body(error)
        or str(error)
    )
