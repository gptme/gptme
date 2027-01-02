import logging
import re
import threading
from contextvars import ContextVar
from dataclasses import replace
from typing import TYPE_CHECKING, cast

from .data import MODELS, OPENAI_COMPAT_PROVIDERS
from .recommended import get_recommended_model, get_summary_model
from .types import (
    _DATE_SUFFIX_PATTERN,
    _MODEL_FAMILY_PATTERN,
    MODEL_ALIASES,
    PROVIDER_ALIASES,
    PROVIDERS,
    ModelMeta,
    Provider,
    _ModelDictMeta,
    infer_supports_mid_system,
)

if TYPE_CHECKING:
    from ...tools.base import ToolFormat

logger = logging.getLogger(__name__)

# Dotted numeric tokens in a model id ("5", "6.2", "4.5"). Dates are stripped first.
_VERSION_TOKEN = re.compile(r"\d+(?:\.\d+)*")
# Refresh tags that are not versions. YYYYMMDD and YYYY-MM-DD are already
# removed by _DATE_SUFFIX_PATTERN. -0731 / -0813 and a bare -MM-DD are not.
_REFRESH_SUFFIX_PATTERN = re.compile(r"-(?:\d{4}|\d{2}-\d{2})$")


def _strip_rank_dates(name: str) -> str:
    """Drop a trailing release date so it is not ranked as a version."""
    base = _DATE_SUFFIX_PATTERN.sub("", name)
    return _REFRESH_SUFFIX_PATTERN.sub("", base)


def _version_components(name: str) -> tuple[int, ...]:
    """Integers from each dotted numeric token, after a trailing date is removed."""
    parts: list[int] = []
    for token in _VERSION_TOKEN.findall(_strip_rank_dates(name)):
        parts.extend(int(piece) for piece in token.split("."))
    return tuple(parts)


def _version_distance(wanted: str, known: str) -> tuple[int, ...]:
    """Component-wise absolute distance. The shorter version is padded with zeros.

    The first component dominates, so 5.0 is nearer 5.5 than 4.5. A single float
    would call those equal, and a cutoff tie would keep the older dated sibling.
    """
    left = _version_components(wanted)
    right = _version_components(known)
    width = max(len(left), len(right))
    left = left + (0,) * (width - len(left))
    right = right + (0,) * (width - len(right))
    return tuple(abs(a - b) for a, b in zip(left, right, strict=True))


# Fixed width so (4, 6) sorts ahead of (4,) when both are negated.
_VERSION_PAD = 8

# Price and capability class, matched as a whole token. "preview" and "latest"
# are not tiers: they do not select a different rate card.
_TIER_WORDS = (
    "hydrogen",
    "sonnet",
    "haiku",
    "flash",
    "fast",
    "astra",
    "terra",
    "fable",
    "opus",
    "luna",
    "neon",
    "nano",
    "mini",
    "lite",
    "sol",
    "pro",
)
# The tier words that name a cheaper or dearer variant of a model.
_VARIANT_WORDS = frozenset({"pro", "mini", "nano", "lite", "fast"})
_TIER_TOKEN = re.compile(r"(?:^|[^a-z])(" + "|".join(_TIER_WORDS) + r")(?=[^a-z]|$)")


def _is_unpinned(name: str) -> bool:
    """True when the name does not pin a numeric version.

    A trailing ``-latest`` is not a version. ``claude-haiku-4-latest`` still
    pins major 4; ``claude-haiku-latest`` does not.
    """
    base = _strip_rank_dates(name).removesuffix("-latest")
    return not _version_components(base)


def _tier_tokens(name: str) -> frozenset[str]:
    base = _DATE_SUFFIX_PATTERN.sub("", name).lower()
    return frozenset(_TIER_TOKEN.findall(base))


def _negated_version(version: tuple[int, ...]) -> tuple[int, ...]:
    padded = version + (0,) * (_VERSION_PAD - len(version))
    return tuple(-part for part in padded[:_VERSION_PAD])


def _borrow_rank(wanted: str, known: str) -> tuple:
    """Lower is a better metadata source.

    An unpinned name takes the highest version. Padding a missing version with
    zeros would make the oldest id look nearest.

    Across a major gap the minor term is ignored, so the newest release of the
    nearest major wins (grok-5 borrows grok-4.7, not grok-4). The same major
    still uses component distance, so gpt-6 stays on gpt-6-sol.
    """
    if _is_unpinned(wanted):
        known_version = _version_components(known)
        if not known_version:
            return (1, (0,) * _VERSION_PAD, len(known), known)
        return (0, _negated_version(known_version), len(known), known)

    wanted_version = _version_components(wanted)
    known_version = _version_components(known)
    if not wanted_version or not known_version:
        return (10**6, (0,) * _VERSION_PAD, len(known), known)
    if wanted_version[0] != known_version[0]:
        return (
            abs(wanted_version[0] - known_version[0]),
            _negated_version(known_version),
            len(known),
            known,
        )
    return (0, _version_distance(wanted, known), len(known), known)


def _family_candidates(
    provider_models: dict[str, "_ModelDictMeta"], model_name: str
) -> list[tuple[str, "_ModelDictMeta"]]:
    """Non-deprecated ids that share the family prefix.

    ``gemini-pro-latest`` prefixes as ``gemini-pro``, and nothing is registered
    under that string. For an unpinned name, or one that names a tier, retry
    the vendor token so ``gemini-3.1-pro-preview`` is visible. A versioned name
    with no family still falls through to the recommended model.
    """
    family_match = _MODEL_FAMILY_PATTERN.match(model_name)
    if not family_match:
        return []

    def collect(prefix: str) -> list[tuple[str, "_ModelDictMeta"]]:
        return [
            (name, props)
            for name, props in provider_models.items()
            if name.startswith(prefix) and not props.get("deprecated", False)
        ]

    prefix = family_match.group(1)
    found = collect(prefix)
    if found or not (_is_unpinned(model_name) or _tier_tokens(model_name)):
        return found
    vendor = re.match(r"[a-z]+", model_name)
    if not vendor:
        return []
    broader = vendor.group(0) + "-"
    if broader == prefix or prefix == vendor.group(0):
        return []
    return collect(broader)


def _find_subscription_properties(model_name: str) -> "_ModelDictMeta | None":
    """Properties of an ``openai/`` model that only our ChatGPT list names.

    Listing it for ``openai``, too, would move the bare name (``-m gpt-5.4``)
    from the flat-rate login to the API, which bills per token.
    """
    subscription: Provider = "openai-subscription"
    props = MODELS[subscription].get(model_name) or _find_base_model_properties(
        subscription, model_name
    )
    # Without a price (Codex Spark) it is for the login only, and would count as free.
    if not props or not props.get("price_input"):
        return None
    return {
        **props,
        # Retired for the ChatGPT login doesn't mean retired for the API.
        "deprecated": False,
        "pricing_type": "per_token",
        "supports_responses_api": True,
        "supports_parallel_tool_calls": True,
        "supports_strict_tools": True,
    }


def _with_matching_tier(
    model_name: str, candidates: list[tuple[str, "_ModelDictMeta"]]
) -> list[tuple[str, "_ModelDictMeta"]]:
    """Keep the candidates that share the most tier words, when any do.

    Version distance ignores ``astra`` / ``sol`` / ``haiku``, and the shorter
    name then lands on the flagship rate card.

    Variants the name doesn't ask for go too, unless nothing else is left:
    flash-lite is not flash, and gpt-5.4-pro costs twelve times as much as
    gpt-5.4. A name whose tier word no candidate has, or that has none, says
    nothing about variants, except at OpenAI, where the plain name is the
    standard model; Kimi's and DeepSeek's ``-pro`` are their main models.
    """
    wanted = _tier_tokens(model_name)
    openai = model_name.startswith("gpt-")
    if not candidates or not (wanted or openai):
        return candidates
    scored = [
        (len(wanted & _tier_tokens(name)), name, props) for name, props in candidates
    ]
    best = max(score for score, _, _ in scored)
    if not best and not openai:
        return candidates
    matching = [(name, props) for score, name, props in scored if score == best]
    unwanted = _VARIANT_WORDS - wanted
    plain = [(name, p) for name, p in matching if not _tier_tokens(name) & unwanted]
    return plain or matching


# default model - using ContextVar for thread safety
_default_model_var: ContextVar[ModelMeta | None] = ContextVar(
    "default_model", default=None
)


def get_default_model() -> ModelMeta | None:
    return _default_model_var.get()


def get_default_model_summary() -> ModelMeta | None:
    """Get the summary model for the default provider.

    Returns the cheaper summary model if available for the provider,
    otherwise returns the default model itself (for local providers, etc.).
    """
    default_model = get_default_model()
    if not default_model:
        return None
    summary = get_summary_model_for(default_model.full)
    if summary == default_model.full:
        return default_model
    return get_model(summary)


def _is_free_openrouter_model(meta: ModelMeta) -> bool:
    """Whether this is OpenRouter's free router or a ``:free`` model."""
    if meta.provider != "openrouter":
        return False
    name = meta.model.split("@", 1)[0]  # drop the subprovider suffix
    return name == "openrouter/free" or name.endswith(":free")


def get_summary_model_for(model: str) -> str:
    """Resolve the explicit summary override, provider recommendation, or main model.

    A free main model is its own summary model: the provider's recommendation
    costs money, which the user chose to avoid.
    """
    from ...config import get_config

    if override := get_config().user.models.summary:
        return override
    current = get_model(model)
    if current.provider == "unknown" or _is_free_openrouter_model(current):
        return model
    summary = get_summary_model(current.provider)
    return f"{current.provider}/{summary}" if summary else model


def set_default_model(model: str | ModelMeta) -> None:
    modelmeta = model if isinstance(model, ModelMeta) else get_model(model)
    assert modelmeta
    _default_model_var.set(modelmeta)


_logged_warnings: set[str] = set()
_logged_warnings_lock = threading.Lock()


def log_warn_once(msg: str):
    with _logged_warnings_lock:
        if msg in _logged_warnings:
            return
        _logged_warnings.add(msg)
    logger.warning(msg)


def log_debug_once(msg: str, *args: object):
    """Like `log_warn_once`, but at debug level; dedups on the formatted message."""
    key = "debug:" + (msg % args if args else msg)
    with _logged_warnings_lock:
        if key in _logged_warnings:
            return
        _logged_warnings.add(key)
    logger.debug(msg, *args)


def _get_custom_provider_config(provider_name: str):
    """Get custom provider config by name, returns None if not found."""
    from ...config import get_config  # fmt: skip

    config = get_config()
    for provider in config.user.providers:
        if provider.name == provider_name:
            return provider
    return None


def _find_base_model_properties(
    provider: "Provider", model_name: str
) -> "_ModelDictMeta | None":
    """Find properties from a base model when model_name might be a variant.

    Handles model aliases (e.g., claude-opus-4-1 -> claude-opus-4-1-20250805)
    and date suffixes (e.g., claude-sonnet-4-5-20250929 -> claude-sonnet-4-5).

    Note: This function is called after verifying the exact model name doesn't exist
    in MODELS[provider], so we only need to check for variants and aliases.

    Returns:
        Model properties dict if base model found, None otherwise.
    """
    if provider not in MODELS:
        return None

    provider_models = MODELS[provider]

    # Try alias resolution (e.g., claude-opus-4-1 -> claude-opus-4-1-20250805)
    if provider in MODEL_ALIASES and model_name in MODEL_ALIASES[provider]:
        canonical = MODEL_ALIASES[provider][model_name]
        if canonical in provider_models:
            logger.debug(f"Resolved alias {model_name} -> {canonical}")
            return provider_models[canonical]

    # Try stripping date suffix (e.g., -20250929) to find base model
    base_name = _DATE_SUFFIX_PATTERN.sub("", model_name)
    if base_name != model_name and base_name in provider_models:
        logger.debug(f"Using base model properties from {base_name} for {model_name}")
        return provider_models[base_name]

    return None


def _find_closest_model(
    provider: "Provider", model_name: str
) -> "tuple[str, _ModelDictMeta] | None":
    """Return ``(borrowed id, properties)`` for the closest known model.

    Used as a last resort when exact match, alias, and date-suffix lookups all
    fail. Same-family ids come first (tier word, then version rank). Falls back
    to the provider's recommended model.
    """
    if provider not in MODELS or not MODELS[provider]:
        return None

    provider_models = MODELS[provider]
    candidates = _with_matching_tier(
        model_name, _family_candidates(provider_models, model_name)
    )
    if candidates:
        # Tier first, then version rank, then the shorter name.
        # A missing cutoff used to sort as datetime.min, so a newer name
        # without one (Haiku 5.5, GPT-6 Sol) lost to an older dated sibling.
        best = min(candidates, key=lambda c: _borrow_rank(model_name, c[0]))
        logger.debug(f"Using closest match {best[0]} for unknown model {model_name}")
        # The context_budget opt-out was validated only for the exact listed
        # model identity; unlisted models must not inherit it.
        family_props = cast("_ModelDictMeta", dict(best[1]))
        family_props.pop("context_budget", None)
        return best[0], family_props

    # Requesty serves many vendors: its recommended model says nothing about another's
    if provider == "requesty":
        return None

    # Fall back to the recommended model's properties for this provider
    try:
        rec_name = get_recommended_model(provider)
        # Strip provider-routing suffix (e.g. "deepseek/deepseek-v4-flash-0731@deepseek"
        # → "deepseek/deepseek-v4-flash-0731") before looking up in the registry dict,
        # whose keys never include an @ suffix.
        rec_name_bare = rec_name.split("@")[0]
        if rec_name_bare in provider_models:
            logger.debug(
                f"Using recommended model {rec_name} as fallback for {model_name}"
            )
            recommended_props = cast(
                "_ModelDictMeta", dict(provider_models[rec_name_bare])
            )
            recommended_props.pop("context_budget", None)
            return rec_name_bare, recommended_props
    except ValueError:
        pass

    return None


def _find_closest_model_properties(
    provider: "Provider", model_name: str
) -> "_ModelDictMeta | None":
    """Properties from :func:`_find_closest_model`, without the borrowed id."""
    found = _find_closest_model(provider, model_name)
    if found is None:
        return None
    return found[1]


def _find_vendor_properties(model_name: str) -> "_ModelDictMeta | None":
    """Properties of ``vendor/model`` from the vendor's own list.

    For gateways that keep the vendors' names. Our short list for the gateway
    would lend a neighbour's context and price instead (Sonnet 4.5 as Haiku 5.5).
    A name the vendor's list lacks takes that list's closest model, as it does
    with the vendor's own key.
    """
    vendor, _, name = model_name.split("@")[0].partition("/")
    if vendor == "google" and name.startswith("gemini-"):  # not Gemma
        vendor = "gemini"
    provider = cast("Provider", vendor)
    models = MODELS.get(provider)
    if not name or not models:
        return None
    found = models.get(name) or _find_base_model_properties(provider, name)
    if not found and provider == "openai":
        found = _find_subscription_properties(name)
    if not found:
        closest = _find_closest_model(provider, name)
        if not closest:
            return None
        borrowed, found = closest
        log_warn_once(
            f"Unknown model requesty/{model_name}: "
            f"using metadata from {vendor}/{borrowed}"
        )
    props = cast("_ModelDictMeta", dict(found))
    props.pop("context_budget", None)  # validated for the vendor's API only
    props["default_tool_format"] = "tool"
    return props


# Providers that resell or proxy other vendors' models. A bare model name
# resolves to these only when no vendor API lists it.
_RESELLER_PROVIDERS = frozenset(
    {
        "openai-subscription",
        "grok-subscription",
        "opencode-go",
        "openrouter",
        "requesty",
        "gptme",
        "azure",
    }
)


def get_model(model: str) -> ModelMeta:
    meta = _resolve_model(model)
    if meta.supports_mid_system and not infer_supports_mid_system(meta.model, model):
        return replace(meta, supports_mid_system=False)
    return meta


def _resolve_model(model: str) -> ModelMeta:
    # Apply provider aliases (e.g. "gptme.ai" -> "gptme")
    if "/" in model:
        prefix, rest = model.split("/", 1)
        if prefix in PROVIDER_ALIASES:
            model = f"{PROVIDER_ALIASES[prefix]}/{rest}"
    elif model in PROVIDER_ALIASES:
        model = PROVIDER_ALIASES[model]

    # if only provider is given, get recommended model
    if model in PROVIDERS:
        provider = cast(Provider, model)
        model = get_recommended_model(provider)
        return get_model(f"{provider}/{model}")

    # Check if model is a custom provider name (without model)
    custom_provider = _get_custom_provider_config(model)
    if custom_provider:
        if custom_provider.default_model:
            return get_model(f"{model}/{custom_provider.default_model}")
        raise ValueError(
            f"Custom provider '{model}' has no default_model configured. "
            f"Name a model, e.g. gptme -m {model}/your-model-name"
        )

    # Check if model starts with a custom provider prefix
    if "/" in model:
        provider_prefix = model.split("/")[0]
        custom_provider = _get_custom_provider_config(provider_prefix)
        if custom_provider:
            # Custom provider - store full model path, use "unknown" as provider type
            # The routing logic in __init__.py handles custom providers via is_custom_provider()
            # Preserve the existing default (markdown) for providers without an
            # explicit override: arbitrary OpenAI-compatible servers may reject
            # a tools array. Set tool_format on the provider to opt in.
            return ModelMeta(
                provider="unknown",
                model=model,
                context=128_000,
                default_tool_format=cast(
                    "ToolFormat | None", custom_provider.tool_format
                ),
            )

        # Check if model starts with a plugin provider prefix
        from ..provider_plugins import get_provider_plugin  # fmt: skip

        plugin = get_provider_plugin(provider_prefix)
        if plugin:
            # Look up exact model in plugin's model list
            for m in plugin.models:
                if m.model == model or (
                    m.model.startswith(f"{provider_prefix}/")
                    and m.model.split("/", 1)[-1] == model.split("/", 1)[-1]
                ):
                    return m
            # Model not found in plugin list - return generic metadata so it still works
            log_warn_once(
                f"Model {model!r} not found in plugin {provider_prefix!r} model list; "
                "using generic 128k context fallback"
            )
            return ModelMeta(provider="unknown", model=model, context=128_000)

    # Check if model has provider/model format with built-in provider
    if any(model.startswith(f"{provider}/") for provider in PROVIDERS):
        provider_str, model_name = model.split("/", 1)

        # Check if provider is known
        if provider_str in PROVIDERS:
            provider = cast(Provider, provider_str)

            # For OpenRouter, strip subprovider suffix (e.g., @moonshotai) for static lookup
            # The full model name with suffix is used for API calls, but MODELS dict uses base name
            lookup_model_name = model_name
            if provider == "openrouter" and "@" in model_name:
                lookup_model_name = model_name.split("@")[0]

            # For openai-subscription, strip reasoning level suffix (e.g., :high, :medium)
            # The full model name with suffix is used for API calls, but MODELS dict uses base name
            if provider == "openai-subscription" and ":" in model_name:
                lookup_model_name = model_name.rsplit(":", 1)[0]

            # Resolve model aliases for metadata lookup (e.g., gpt-5.6 -> gpt-5.6-sol).
            # Metadata lookup ONLY — model_name is never rewritten. Providers accept
            # the alias form on the wire (OpenAI serves gpt-5.6 as gpt-5.6-sol,
            # verified live 2026-07-10; Anthropic accepts undated names like
            # claude-haiku-4-5). Rewriting would also break openai-subscription,
            # whose backend expects family IDs (gpt-5.6), not tier IDs.
            if (
                provider in MODEL_ALIASES
                and lookup_model_name in MODEL_ALIASES[provider]
            ):
                canonical_name = MODEL_ALIASES[provider][lookup_model_name]
                logger.debug(
                    f"Resolved alias {lookup_model_name!r} -> {canonical_name!r} for provider {provider!r}"
                )
                lookup_model_name = canonical_name

            # First try static MODELS dict for performance
            if provider in MODELS and lookup_model_name in MODELS[provider]:
                return ModelMeta(
                    provider, model_name, **MODELS[provider][lookup_model_name]
                )

            # For providers that support dynamic fetching, use _get_models_for_provider
            if provider in ("openrouter", "gptme"):
                try:
                    from .listing import _get_models_for_provider  # fmt: skip

                    models = _get_models_for_provider(provider, dynamic_fetch=True)
                    for model_meta in models:
                        # Check both full name (with suffix) and base name (without suffix)
                        if (
                            model_meta.model == model_name
                            or model_meta.model == lookup_model_name
                        ):
                            # Preserve the original model_name (with suffix) in the returned
                            # ModelMeta, carrying all other fields intact. Set
                            # default_tool_format if the API didn't supply one.
                            return replace(
                                model_meta,
                                model=model_name,
                                default_tool_format=model_meta.default_tool_format
                                or "tool",
                            )

                    # gptme cloud models carry their real backend as a prefix in
                    # `.model` (e.g. "anthropic/claude-sonnet-4-6"). A 2-segment
                    # request like "gptme/claude-sonnet-4-6" has no backend, so the
                    # exact match above fails. Match on the bare (last) segment and
                    # return the backend-prefixed model so downstream routing knows
                    # which provider/SDK to use. Deterministic tie-break: fewest
                    # path segments (prefer a direct backend over an openrouter
                    # re-export), then anthropic-first, then name.
                    if provider == "gptme" and "/" not in model_name:
                        suffix_matches = [
                            m
                            for m in models
                            if m.model.rsplit("/", 1)[-1] == model_name
                        ]
                        if suffix_matches:
                            suffix_matches.sort(
                                key=lambda m: (
                                    m.model.count("/"),
                                    not m.model.startswith("anthropic/"),
                                    m.model,
                                )
                            )
                            best = suffix_matches[0]
                            return replace(
                                best,
                                default_tool_format=best.default_tool_format or "tool",
                            )
                except Exception as e:
                    # Fall back to unknown model metadata
                    logger.debug(
                        "Failed to fetch dynamic %s models for %s: %s",
                        provider,
                        model_name,
                        e,
                    )

            if provider == "requesty" and (
                vendor_props := _find_vendor_properties(lookup_model_name)
            ):
                return ModelMeta(provider, model_name, **vendor_props)

            # Unknown model, try to find base model properties (for variants with date suffixes)
            base_props = _find_base_model_properties(provider, lookup_model_name)
            if base_props:
                return ModelMeta(provider, model_name, **base_props)

            if provider == "openai" and (
                subscription_props := _find_subscription_properties(lookup_model_name)
            ):
                return ModelMeta(provider, model_name, **subscription_props)

            # Try closest-match heuristic: find the most similar known model.
            # Name the borrowed id. openrouter, gptme and local used to stay
            # silent, so a wrong rate card was easy to miss.
            closest = _find_closest_model(provider, lookup_model_name)
            if closest:
                borrowed, closest_props = closest
                log_warn_once(
                    f"Unknown model {provider}/{model_name}: "
                    f"using metadata from {borrowed}"
                )
                return ModelMeta(provider, model_name, **closest_props)

            # No models at all for this provider (e.g. azure, local with no entries).
            # Local models are never in the registry and cost nothing, so for them
            # the fallback is the normal case and not worth a warning at every start.
            # The assumed context is the one part a user may need to correct: a local
            # server serving fewer tokens than we assume truncates without gptme ever
            # compacting, so name it at debug level instead of warning every start.
            if provider == "local":
                log_debug_once(
                    "Unknown local model %s: assuming %d token context; "
                    'set [models."%s/%s"] context_budget to override',
                    model_name,
                    128_000,
                    provider,
                    model_name,
                )
            else:
                log_warn_once(
                    f"Unknown model: using generic fallback for {provider}/{model_name}"
                )
            # Apply tool format for OpenAI-compat providers even on dynamic fallbacks.
            # _set_tool_format() stamped static MODELS entries but can't help empty
            # registries (azure, local, nvidia); set it here so the resolution path
            # gives the same default as the registry-based path.
            if provider in OPENAI_COMPAT_PROVIDERS:
                return ModelMeta(
                    provider, model_name, context=128_000, default_tool_format="tool"
                )
            return ModelMeta(provider, model_name, context=128_000)
        # Unknown provider
        log_warn_once(f"Unknown model {model}, using fallback metadata")
        return ModelMeta(provider="unknown", model=model, context=128_000)
    # try to find model in all providers, starting with static models.
    # Vendor APIs win over subscription/gateway providers that list the same
    # name (grok-4.6 -> xai, not grok-subscription), independent of dict order.
    for provider in sorted(
        cast(list[Provider], MODELS.keys()),
        key=lambda p: p in _RESELLER_PROVIDERS,
    ):
        if model in MODELS[provider]:
            return ModelMeta(provider, model, **MODELS[provider][model])
        # Also resolve bare model aliases (e.g., gpt-5.6 -> openai/gpt-5.6-sol).
        # Metadata only: keep the requested name (APIs accept the alias form).
        if model in MODEL_ALIASES.get(provider, {}):
            canonical = MODEL_ALIASES[provider][model]
            if canonical in MODELS[provider]:
                logger.debug(
                    f"Resolved bare alias {model!r} -> {provider}/{canonical!r}"
                )
                return ModelMeta(provider, model, **MODELS[provider][canonical])

    # For model name without provider, also try dynamic fetching for openrouter.
    # Skip if the model name has no "/" — OpenRouter models are always
    # provider/model format, so a bare name cannot match. The API timeout
    # makes this a ~10s hang for every nonexistent bare model name (bad UX).
    if "/" in model:
        try:
            from .listing import _get_models_for_provider  # fmt: skip

            openrouter_models = _get_models_for_provider(
                "openrouter", dynamic_fetch=True
            )
            # Strip @ suffix for comparison (e.g., "z-ai/glm-5@z-ai" -> "z-ai/glm-5")
            base_model = model.split("@")[0] if "@" in model else model
            for model_meta in openrouter_models:
                if model_meta.model == model or model_meta.model == base_model:
                    return replace(
                        model_meta,
                        model=model,  # Preserve original name with suffix
                        default_tool_format=model_meta.default_tool_format or "tool",
                    )
        except Exception as e:
            logger.debug("Failed to fetch OpenRouter models for %s: %s", model, e)

    log_warn_once(f"Unknown model {model}, using fallback metadata")
    return ModelMeta(provider="unknown", model=model, context=128_000)
