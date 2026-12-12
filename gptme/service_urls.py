"""Managed gptme.ai service URLs (dependency-free).

Kept out of `gptme.llm.llm_gptme` so CLI entry points that only need the URLs
(for example `gptme-auth --help`) do not import the whole `gptme.llm` package.
`gptme.llm.llm_gptme` re-exports these names.
"""

# auth.gptme.ai is the Supabase custom domain in front of the managed project
# (kpkxgnfpyntahyhckhgm.supabase.co). Clients talk to the domain we control so a
# later move to self-hosted Supabase is a DNS change, not a client release.
SUPABASE_URL = "https://auth.gptme.ai"

# Service URL used for token storage keying (not for API calls).
DEFAULT_SERVICE_URL = SUPABASE_URL

# Raw Supabase project URL that auth.gptme.ai fronts. Still served by Supabase;
# tokens created before the custom domain are keyed by it and carry it as base_url.
LEGACY_SUPABASE_URL = "https://kpkxgnfpyntahyhckhgm.supabase.co"
SUPABASE_SERVICE_URLS = (DEFAULT_SERVICE_URL, LEGACY_SUPABASE_URL)


def is_supabase_service_url(url: str) -> bool:
    """True if ``url`` is (or is under) the managed gptme.ai Supabase service.

    Matches both the custom domain and the raw project URL so tokens and env
    overrides that still use the old hostname keep the Supabase-specific paths.
    """
    stripped = url.rstrip("/")
    return any(
        stripped == u or stripped.startswith(u + "/") for u in SUPABASE_SERVICE_URLS
    )
