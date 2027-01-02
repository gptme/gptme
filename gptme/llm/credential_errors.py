"""Say which credential or model a provider rejected and how to fix it.

A mistyped or expired key is a common first-run failure. The SDKs report it as
a bare 401 with a serialized body, which names neither the key nor its source.
"""

import json
import os
import re
import traceback
from builtins import BaseExceptionGroup
from collections.abc import Iterable
from typing import TYPE_CHECKING, cast

from .recovery import (
    _openrouter_upstream_reason,
    _reason_in_body,
    describe_connection_failure,
    is_out_of_memory_error,
)
from .sent_keys import sent_keys

if TYPE_CHECKING:
    from ..config import Config
    from .models import Provider

# Set by ``tag_provider()`` where the model is known. The SDK class does not tell:
# most providers are reached through the OpenAI SDK.
PROVIDER_ATTR = "_gptme_llm_provider"
MODEL_ATTR = "_gptme_llm_model"

# Providers whose key ``LLM_PROXY_API_KEY`` replaces (see ``llm_openai.init``
# and ``llm_anthropic.init``).
_PROXY_KEY_PROVIDERS = frozenset({"openai", "anthropic", "openrouter", "requesty"})

_SIGN_IN_COMMANDS = {
    "openai-subscription": "gptme-auth openai-subscription",
    "grok-subscription": "gptme-auth grok-subscription",
    "gptme": "gptme-auth login",
}

# What these answer to a wrong key, instead of a 401. The words are needed too:
# Google and xAI send 400 for any bad request, Requesty 403 for a missing permission.
_REFUSED_KEY_WITHOUT_401 = {
    # The second is for keys that start with "AQ."
    "gemini": (400, ("valid API key", "Invalid Auth key")),
    "xai": (400, ("Incorrect API key",)),
    "requesty": (403, ("Invalid authorization token",)),
}

_FIX_THERE = "Set a working key there and restart gptme."


def _env_key_source(config: "Config", env_var: str) -> str | None:
    """Where ``config.get_env(env_var)`` found the key, or None if it is not set.

    Same layers in the same order: ``GPTME_<KEY>`` and ``<KEY>`` are both env
    names. The config files can use either too, and are reported by the bare one.
    """
    from ..config.env_table import env_table_get

    bare = env_var.removeprefix("GPTME_")
    layers = (
        (config.env_overrides.get(bare), f"{bare} in this session's settings"),
        (
            os.environ.get(f"GPTME_{bare}"),
            f"the GPTME_{bare} environment variable",
        ),
        (os.environ.get(bare), f"the {bare} environment variable"),
        (
            config.chat and env_table_get(config.chat.env, bare),
            f"{bare} in this conversation's config",
        ),
        (
            config.project and env_table_get(config.project.env, bare),
            f"{bare} in this project's gptme.toml",
        ),
        (env_table_get(config.user.env, bare), f"{bare} in your gptme config"),
    )
    return next((source for value, source in layers if value), None)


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


def _own_server_key_advice(provider: str, config: "Config") -> str | None:
    """The same for a local, custom or plugin provider, or None for the others."""
    from .provider_plugins import get_provider_plugin

    custom = next((p for p in config.user.providers if p.name == provider), None)
    if provider == "local":
        if not (config.get_env("OPENAI_API_BASE") or config.get_env("OPENAI_BASE_URL")):
            # Without an address the key isn't sent either: see init in llm_openai.
            from .constants import OLLAMA_DEFAULT_BASE_URL

            return (
                f"No server address is set, so gptme sent the placeholder key "
                f"'ollama' to {OLLAMA_DEFAULT_BASE_URL}. Set OPENAI_BASE_URL to "
                "your server's address, and OPENAI_API_KEY if it needs a key, "
                "then restart gptme."
            )
        env_var = "OPENAI_API_KEY"
    elif custom:
        if custom.api_key:
            return (
                f"The key is the api_key of provider {provider} in your gptme "
                f"config. {_FIX_THERE}"
            )
        env_var = custom.api_key_env or custom.default_api_key_env
    elif (plugin := get_provider_plugin(provider)) and plugin.api_key_env:
        env_var = plugin.api_key_env
    else:
        return None
    if source := _env_key_source(config, env_var):
        return f"The key comes from {source}. {_FIX_THERE}"
    return f"No key is set. Put the server's key in {env_var} and restart gptme."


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
        return _own_server_key_advice(provider, config)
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


def tag_provider(error: BaseException, model: str) -> None:
    """Remember which provider and model a failed request went to.

    Hooks and callbacks run during a request too; their errors stay untagged.
    """
    from . import is_provider_error

    # A key that can't go into a header fails before the SDK can wrap it
    unsendable = isinstance(error, UnicodeEncodeError) and getattr(
        error, "_gptme_from_llm_reply", False
    )
    if unsendable or is_provider_error(error):
        setattr(error, PROVIDER_ATTR, model.split("/", 1)[0])
        setattr(error, MODEL_ATTR, model)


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
    if upstream := _openrouter_upstream_reason(body):
        # Redact each part before joining: a key cut at 400 characters is only
        # found when the text ends with the cut mark, which the bracket would hide.
        provider = getattr(error, PROVIDER_ATTR, "openrouter")
        upstream = without_sent_key(upstream, provider, error)
        if reason:
            reason = f"{without_sent_key(reason, provider, error)} ({upstream})"
        else:
            reason = upstream
    return f"Error code: {status} - {reason}" if reason else None


# The local OpenAI-compatible client uses this when no key is set (llm_openai.py).
_PUBLIC_PLACEHOLDERS = frozenset({"ollama"})


def _spellings(key: str) -> set[str]:
    """The ways a server or an SDK can write *key* back into a message.

    ``_reason_in_body`` collapses whitespace, and an SDK that puts the whole body
    into its message writes the key as Python or JSON does: a key with a tab, a
    line break or repeated spaces then no longer matches as it was sent.
    """
    python_repr = repr(key)
    escaped = {key, python_repr[1:-1], json.dumps(key)[1:-1]}
    if python_repr.startswith('"'):
        # repr(message) can use single quotes even when repr(key) uses double
        # quotes: surrounding text containing a double quote changes the choice.
        escaped.add(python_repr[1:-1].replace("'", "\\'"))
    # The collapse can follow the escaping: the text then has one space and a
    # literal backslash-t where the key has two spaces and a tab.
    spellings = escaped | {" ".join(spelling.split()) for spelling in escaped}
    return {spelling for spelling in spellings if spelling}


def redact_keys(text: str, keys: Iterable[object]) -> str:
    """*text* with every spelling of *keys* taken out; non-keys are ignored."""
    secrets = {
        key
        for key in keys
        if isinstance(key, str) and key and key not in _PUBLIC_PLACEHOLDERS
    }
    # Redact longer keys first so an overlapping shorter key cannot expose a suffix.
    spellings = {spelling for key in secrets for spelling in _spellings(key)}
    for key in sorted(spellings, key=len, reverse=True):
        text = text.replace(key, "[REDACTED]")
        if "…" not in text:
            continue
        # ``_reason_in_body`` cuts a long text, which can leave the start of the key.
        # In a traceback the cut text ends a line, not the whole text. There, one to
        # three letters are more likely the end of a cut word ("task…").
        for length in range(len(key) - 1, 0, -1):
            cut = f"{key[:length]}…"
            if cut in text:
                end = "$" if length > 3 else r"\Z"
                text = re.sub(f"(?m){re.escape(cut)}{end}", "[REDACTED]…", text)
    return text


def redact_keys_in_prose(text: str, keys: Iterable[object]) -> str:
    """Like ``redact_keys``, for text that is mostly not the provider's.

    A key of up to three letters, made up for a local server, protects nothing and is
    a part of many words. It is only taken out where it stands on its own.
    """
    found = {k for k in keys if isinstance(k, str) and k}
    short = {k for k in found if len(k) <= 3}
    text = redact_keys(text, found - short)
    for key in short:
        text = re.sub(rf"(?<!\w){re.escape(key)}(?!\w)", "[REDACTED]", text)
    return text


def _client_key(client: object) -> object:
    """The key of *client*, without building one that nothing has used yet.

    Building it takes about a second and can fail, and this runs for any error.
    """
    from .llm_openai import _LazyClient

    if isinstance(client, _LazyClient) and client._client is None:
        return client._kwargs.get("api_key")
    return getattr(client, "api_key", None)


def keys_for(provider: str, error: BaseException) -> list[str]:
    """The keys that *error* can contain.

    The key is the one the request carried (``sent_keys``), because the cached
    client may hold another one by now. The client is read too, for an error that
    did not pass through ``recover_generation``. Not from ``error.request``:
    the SDK leaves the key out of it.

    An error that names neither its provider nor its key can come from any of them,
    so it gets the keys of all clients. It may also have nothing to do with them, so
    a key under 8 characters, such as "local" or "test", is left out.
    """
    from . import llm_anthropic, llm_openai

    sent = sent_keys(error)
    unknown = not provider and not sent
    clients = (
        *(
            # A copy: another thread can add a provider meanwhile.
            list(llm_openai.clients.values())
            if unknown
            else [llm_openai.clients.get(cast("Provider", provider))]
        ),
        llm_anthropic._anthropic if unknown else None,
        llm_anthropic.get_client() if provider == "anthropic" else None,
        llm_anthropic._anthropic_gptme if unknown or provider == "gptme" else None,
    )
    keys = [*sent, *(_client_key(c) for c in clients)]
    shortest = 8 if unknown else 1
    return [k for k in keys if isinstance(k, str) and len(k) >= shortest]


def without_sent_key(text: str, provider: str, error: BaseException) -> str:
    """*text* with the key of ``provider``'s request taken out (see ``keys_for``)."""
    return redact_keys(text, keys_for(provider, error))


def error_text(error: BaseException) -> str:
    """``str(error)`` without the API key, for errors that may be a provider's."""
    return without_sent_key(str(error), getattr(error, PROVIDER_ATTR, ""), error)


def _provider_text(error: BaseException) -> str:
    """What the provider said, without the key: some servers repeat it."""
    return without_sent_key(
        _describe_serialized_body(error) or str(error),
        getattr(error, PROVIDER_ATTR, ""),
        error,
    )


def is_rejected_credentials(error: BaseException) -> bool:
    """Whether a provider refused the key or sign-in (see ``tag_provider``)."""
    provider = getattr(error, PROVIDER_ATTR, None)
    if not provider:
        return False
    status = _status_code(error)
    if status == 401:
        return True
    refused_status, words = _REFUSED_KEY_WITHOUT_401.get(provider, (None, ()))
    if status is None or status != refused_status:
        return False
    reason = _reason_in_body(getattr(error, "body", None)) or str(error)
    return any(text in reason for text in words)


def describe_rejected_credentials(error: BaseException) -> str | None:
    """Explain a refused key or sign-in, or None for other errors.

    The key itself is never printed.
    """
    if not is_rejected_credentials(error):
        return None
    provider = getattr(error, PROVIDER_ATTR)

    # Some servers repeat the key they refused
    reason = without_sent_key(
        _reason_in_body(getattr(error, "body", None)) or str(error), provider, error
    )
    sign_in = _SIGN_IN_COMMANDS[provider] if _is_sign_in(provider, error) else None
    credential = "sign-in" if sign_in else "API key"
    # The web UI recognizes this wording: getApiErrorPresentation in utils/api.ts.
    text = f"{provider} rejected the {credential} ({_status_code(error)}: {reason.rstrip('.')})."
    advice = (
        f"Sign in again with: {sign_in}"
        if sign_in
        else _key_advice(provider, reason, error)
    )
    return f"{text}\n{advice}" if advice else text


def _unsendable_request(error: BaseException) -> tuple[str, bool] | None:
    """Why the settings could not be made into a request, and whether it is the key.

    The SDKs report these as "Connection error." or a codec error. The causes
    quote the header, key included, so their text is never repeated.
    """
    seen: set[int] = set()
    err: BaseException | None = error
    while err is not None and id(err) not in seen:
        seen.add(id(err))
        name = type(err).__name__
        if name == "UnsupportedProtocol":
            return "the server address must start with http:// or https://", False
        if name == "LocalProtocolError" and "illegal header value" in str(err).lower():
            return "the API key has a line break or a space at its end", True
        if isinstance(err, UnicodeEncodeError) and any(
            frame.name.endswith("normalize_header_value")
            for frame in traceback.extract_tb(err.__traceback__)
        ):
            return (
                "the API key has a character that can't be sent, "
                "such as a curly quote pasted from a document"
            ), True
        err = err.__cause__ or err.__context__
    return None


def _address_setting(provider: str, error: BaseException) -> str:
    """The setting that the request's server address came from."""
    from ..config import get_config

    # init() sends gptme.ai through a proxy of the user's only with that proxy's key
    if (
        _uses_proxy_key(provider, error)
        and get_config().get_env("LLM_PROXY_URL")
        and (provider != "gptme" or get_config().get_env("LLM_PROXY_API_KEY"))
    ):
        return "LLM_PROXY_URL"
    if provider == "local":
        return "OPENAI_BASE_URL (or OPENAI_API_BASE)"
    if any(p.name == provider for p in get_config().user.providers):
        return f"the base_url of provider {provider} in your gptme config"
    return "the server address you set"


def describe_unsendable_request(error: BaseException) -> str | None:
    """Explain a request that never left, or None for other errors.

    Only for a tagged error: a tool or hook can fail on a bad address of its own.
    """
    provider = getattr(error, PROVIDER_ATTR, None)
    if not provider or not (found := _unsendable_request(error)):
        return None
    reason, is_key = found
    text = f"{provider}: not sent, {reason}."
    if not is_key:
        return f"{text}\nFix {_address_setting(provider, error)} and restart gptme."
    advice = _key_advice(provider, reason, error)
    return f"{text}\n{advice or 'Fix the key where it is set and restart gptme.'}"


def describe_missing_model(error: BaseException) -> str | None:
    """Name a model that works when the provider doesn't have this one.

    Providers retire models, and one that ``/account setup`` saved months ago
    is not a choice the user remembers making.
    """
    from ..config import config_path, get_config, get_default_model_source
    from .models import PROVIDERS, RECOMMENDED_MODELS

    model = getattr(error, MODEL_ATTR, None)
    if not model or "/" not in model:
        return None
    text = str(error)
    # ChatGPT's backend answers 400 for a model that the login can't use.
    if _status_code(error) != 404 and "not supported when using Codex" not in text:
        return None
    provider, name = model.split("/", 1)
    if provider == "local" or provider not in PROVIDERS:
        # The user's own server: its text says more ("try pulling it first").
        return None
    # The provider gets the name without a pinned host (``model@host``) or a
    # reasoning level (``model:high``), gptme.ai's backends without their prefix.
    name = name.split("@", 1)[0]
    if provider == "openai-subscription":
        name = name.split(":", 1)[0]
    sent = name.rsplit("/", 1)[-1] if provider == "gptme" else name
    # An error that doesn't name the model is about something else, like the URL
    # or a longer name (gpt-4o-mini, not gpt-4o). A full stop may end a sentence.
    if not re.search(rf"(?<![\w.-]){re.escape(sent)}(?![\w-]|[.:]\w)", text):
        return None

    recommended = RECOMMENDED_MODELS.get(provider)
    if provider == "openai-subscription" and recommended == name:
        # OpenAI names this one for the plans without the larger models.
        recommended = "gpt-6-luna"
    example = (
        f"such as {provider}/{recommended}"
        if recommended and recommended != name
        else "written as <provider>/<model>"
    )
    # The model first: the web UI shows only the first line at the prompt.
    advice = (
        f"{provider} may have retired {name}, or your account can't use it. "
        f"Choose another model, {example} (/model in a chat, -m at the start).\n"
        f"{_provider_text(error)}"
    )
    config = get_config()
    saved = config.user.models.default or config.get_env("MODEL")
    if saved == model:
        try:
            source = get_default_model_source()
        except (ValueError, OSError):
            # Reads the files again, and they may have been broken since the
            # start. That must not replace the error being reported here.
            source = None
        if source == "config.toml":
            advice += f"\nIt is saved as your default model in {config_path}"
    return advice


def describe_out_of_memory(error: BaseException) -> str | None:
    """Say what helps when a local model doesn't fit into memory."""
    if not is_out_of_memory_error(error):
        return None
    # The advice first: the web UI shows only the first line at the prompt.
    return (
        "Most likely there is not enough memory for this model. Use a smaller one or "
        "close other programs. A smaller context window saves memory too, but gptme's "
        "own instructions need about 11000 tokens of it.\n"
        f"{_provider_text(error)}"
    )


def describe_provider_failure(error: BaseException) -> str:
    """The text to show a user for a failed LLM request."""
    return (
        describe_connection_failure(error)
        or describe_unsendable_request(error)
        or describe_rejected_credentials(error)
        or describe_missing_model(error)
        or describe_out_of_memory(error)
        or _provider_text(error)
    )


# What Python itself writes in a traceback, also inside an exception group: an entry
# for a line of code, or a whole heading.
_PYTHON_TEXT = re.compile(
    r'[ |]*  File "|[\s|+-]*(?:'
    r"(?:Exception Group )?Traceback \(most recent call last\):"
    r"|During handling of the above exception, another exception occurred:"
    r"|The above exception was the direct cause of the following exception:"
    r"|-+ (?:\d+|\.\.\.) -+"
    r")[\s|]*\Z"
)


def traceback_without_sent_keys(error: BaseException) -> str | None:
    """The traceback of *error* with the keys taken out, or None if it has none.

    It also prints the errors that led to *error*, and each can carry its own key.
    Python's own lines stay as they are: a made-up key such as "x" is in most of them.
    """
    errors: list[BaseException] = [error]
    for e in errors:  # grows while it runs
        linked = [e.__cause__, e.__context__]
        if isinstance(e, BaseExceptionGroup):
            linked += e.exceptions
        errors += [x for x in linked if x and not any(x is seen for seen in errors)]

    # The name of an error's type opens the line that carries its message, and
    # belongs to Python too ("requests.exceptions.HTTPError: ...").
    names = {
        name
        for e in errors
        for name in (
            type(e).__qualname__,
            f"{type(e).__module__}.{type(e).__qualname__}",
        )
    }
    # How an exception group ends its message: the count of its own errors, and
    # nothing else, or an error's text could pass for it.
    endings = {
        f" ({len(e.exceptions)} sub-exception{'' if len(e.exceptions) == 1 else 's'})"
        for e in errors
        if isinstance(e, BaseExceptionGroup)
    }
    type_name = re.compile(
        rf"(?m)(^[ |+-]*(?:{'|'.join(map(re.escape, sorted(names, key=len, reverse=True)))})(?=:|$)"
        + "".join(f"|{re.escape(ending)}$" for ending in sorted(endings))
        + ")"
    )

    keys = {key for e in errors for key in keys_for(getattr(e, PROVIDER_ATTR, ""), e)}

    long_keys = {k for k in keys if len(k) > 3}
    original = traceback.format_exception(error)
    parts = list(original)
    for i, part in enumerate(parts):
        if not _PYTHON_TEXT.match(part):
            # Odd indices are the type names the split keeps; the rest is message.
            pieces = type_name.split(part)
            kept = "".join(
                p if n % 2 else redact_keys_in_prose(p, keys)
                for n, p in enumerate(pieces)
            )
            # A key can run across a piece Python wrote, and no piece has all of it.
            parts[i] = (
                kept
                if redact_keys(kept, long_keys) == kept
                else redact_keys_in_prose(part, keys)
            )
    return "".join(parts) if parts != original else None
