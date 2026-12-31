import {
  findOrCreateServerByUrl,
  findServerByUrl,
  connectServer,
  getActiveServer,
  setActiveServer,
  updateServer,
  sameOriginServer$,
  serverRegistry$,
  getBundledServerUrl,
} from '@/stores/servers';
import { clearCloudSignInStarted, takeCloudSignInStarted } from '@/utils/cloudSignIn';
import { isViteDev } from '@/utils/viteEnv';
import { isTauriEnvironment } from '@/utils/tauri';

const DEFAULT_API_URL = 'http://127.0.0.1:5700';
const DEFAULT_CLOUD_APP_BASE_URL = 'https://gptme.ai';
const DEFAULT_CLOUD_EXCHANGE_BASE_URL = 'https://fleet.gptme.ai';

declare global {
  interface Window {
    __GPTME_WEBUI_ENV__?: Record<string, string | undefined>;
  }
}

function trimTrailingSlash(url: string): string {
  return url.replace(/\/+$/, '');
}

function isUnsetViteHtmlPlaceholder(value: string): boolean {
  return /^%VITE_[A-Z0-9_]+%$/.test(value);
}

let demoModeLatch: boolean | null = null;

/**
 * Whether the app should run in offline demo mode (fixture-backed, no live
 * backend, no auth). Activated by a `?demo=1` URL flag so a demo can be shared
 * as a plain link. Safe to call outside a browser (returns false).
 *
 * The result is latched on the first browser call: demo mode can only change
 * with a full page reload, but SPA navigation may rewrite the URL and drop the
 * `?demo=1` param. Without the latch, guards that consult this function go
 * false mid-session while the demo ApiClient (selected once at module init in
 * `serverClients.ts`) stays active with `baseUrl=demo://offline`, so live
 * fetches fire against the unfetchable `demo://` scheme
 * ("Failed to fetch models" console errors on chat.gptme.org after navigating
 * inside the demo).
 */
export function isDemoMode(): boolean {
  if (typeof window === 'undefined' || !window.location) {
    return false;
  }
  if (demoModeLatch === null) {
    demoModeLatch = new URLSearchParams(window.location.search).get('demo') === '1';
  }
  return demoModeLatch;
}

/** Test-only: clear the {@link isDemoMode} latch between test cases. */
export function resetDemoModeForTests(): void {
  demoModeLatch = null;
}

/** True on the local Vite dev server; false in production builds and Jest. */
function isDevServer(): boolean {
  return isViteDev;
}

/**
 * Whether demo fixture content (the conversations in `democonversations.ts`)
 * should be surfaced in the UI.
 *
 * Demo content must appear ONLY when demo mode is EXPLICITLY active — never for
 * a normal signed-in user who is merely connecting or momentarily disconnected
 * (that caused demo conversations to flash in the sidebar until the real
 * instance connected). "Explicit" means one of:
 *   - the `?demo=1` URL flag (see {@link isDemoMode}), which powers the
 *     no-signup demo on gptme.ai, or
 *   - the local Vite dev server (`import.meta.env.DEV`), where the fixtures are
 *     a convenient offline sandbox during development.
 */
export function shouldShowDemoContent(): boolean {
  return isDemoMode() || isDevServer();
}

// Browser builds can inject runtime env from index.html before this module
// loads. Keep process.env fallback for Jest/Node tests; the Function() path is
// retained only for compatibility with any bundler that supports it.
function getEnvVar(name: string): string | undefined {
  if (typeof window !== 'undefined') {
    const value = window.__GPTME_WEBUI_ENV__?.[name];
    if (value && !isUnsetViteHtmlPlaceholder(value)) {
      return value;
    }
  }

  try {
    const value = Function(`return import.meta.env.${name}`)() as string | undefined;
    if (value && !isUnsetViteHtmlPlaceholder(value)) {
      return value;
    }
  } catch {
    // Jest / Node runtime (import.meta not available)
    if (typeof process !== 'undefined' && process.env) {
      const value = process.env[name];
      if (value && !isUnsetViteHtmlPlaceholder(value)) {
        return value;
      }
    }
  }
  return undefined;
}

// The browser auth UI lives on gptme.ai, but the auth-code exchange POST is
// handled by the fleet operator. For custom single-origin deployments, keep the
// previous "same origin" behavior unless an explicit fleet base URL is set.
export function getCloudAppBaseUrl(): string {
  return trimTrailingSlash(getEnvVar('VITE_GPTME_CLOUD_BASE_URL') || DEFAULT_CLOUD_APP_BASE_URL);
}

export function resolveCloudExchangeBaseUrl(
  cloudAppBaseUrl: string,
  fleetBaseUrl?: string
): string {
  if (fleetBaseUrl) {
    return trimTrailingSlash(fleetBaseUrl);
  }
  if (trimTrailingSlash(cloudAppBaseUrl) === DEFAULT_CLOUD_APP_BASE_URL) {
    return DEFAULT_CLOUD_EXCHANGE_BASE_URL;
  }
  return trimTrailingSlash(cloudAppBaseUrl);
}

function getCloudExchangeBaseUrl(): string {
  return resolveCloudExchangeBaseUrl(getCloudAppBaseUrl(), getEnvVar('VITE_GPTME_FLEET_BASE_URL'));
}

/**
 * True when the URL points at the managed gptme cloud — either the auth app
 * origin (gptme.ai) or a host under the fleet operator that serves the
 * instances (fleet.gptme.ai by default, or whatever VITE_GPTME_* configures).
 *
 * The setup wizard uses this to recognise a connection that already *is* the
 * cloud server, so re-entering the cloud step does not demand a fresh sign-in
 * while a pre-existing LAN/remote connection still does not count as cloud.
 *
 * Cloud instances live on subdomains of the fleet host
 * (`https://<instance>.fleet.gptme.ai`), so an exact-host comparison would miss
 * the connection a signed-in user actually has. Match the host itself or any
 * subdomain of it; a lookalike host such as `fleet.gptme.ai.evil.example` is
 * not a subdomain and stays rejected.
 */
export function isCloudApiBaseUrl(
  baseUrl: string,
  cloudAppBaseUrl: string = getCloudAppBaseUrl(),
  fleetBaseUrl: string = getCloudExchangeBaseUrl()
): boolean {
  let host: string;
  try {
    host = new URL(baseUrl).hostname;
  } catch {
    return false;
  }
  return [cloudAppBaseUrl, fleetBaseUrl].some((base) => {
    try {
      const baseHost = new URL(base).hostname;
      return host === baseHost || host.endsWith(`.${baseHost}`);
    } catch {
      return false;
    }
  });
}

export interface ConnectionConfig {
  baseUrl: string;
  authToken: string | null;
  useAuthToken: boolean;
  /** Instance-scoped SSE token (gptme-cloud#1076); null when the server has none. */
  sseToken?: string | null;
}

export interface AuthCodeExchangeResult {
  userToken: string;
  instanceUrl: string;
  instanceId: string;
  /** The account the token belongs to. Absent on servers that don't say. */
  userId?: string;
  /** Short-lived instance-scoped SSE token (gptme-cloud#1076). Present when INSTANCE_TOKEN_SECRET is configured server-side. */
  sseToken?: string;
}

/**
 * Exchange an auth code for a user token via the fleet-operator.
 * This implements the secure auth code flow where tokens are never exposed in URLs.
 */
export async function exchangeAuthCode(
  code: string,
  exchangeUrl: string
): Promise<AuthCodeExchangeResult> {
  const response = await fetch(exchangeUrl, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ code }),
  });

  if (!response.ok) {
    // Default to HTTP status — shown when JSON parsing fails (e.g. nginx HTML error page)
    let errorMessage = `Auth code exchange failed: HTTP ${response.status}`;
    try {
      const body = await response.text();
      try {
        const parsed = JSON.parse(body);
        if (parsed.hint) {
          errorMessage = parsed.hint;
        } else if (parsed.error) {
          errorMessage = parsed.error;
        }
      } catch {
        // Non-JSON body (nginx HTML error page, etc.) — log for diagnostics
        console.error('[ConnectionConfig] Non-JSON error response body:', body.slice(0, 300));
      }
    } catch {
      // Body unreadable — keep status-based message
    }
    throw new Error(errorMessage);
  }

  return response.json();
}

/**
 * Check if URL hash contains auth code flow parameters.
 * Returns the code if present. Exchange URL is derived from configuration.
 */
function getAuthCodeParams(hash?: string): { code: string } | null {
  const params = new URLSearchParams(hash || '');
  const code = params.get('code');

  if (code) {
    return { code };
  }
  return null;
}

/**
 * Get the exchange URL for auth code flow.
 * Derives from VITE_GPTME_FLEET_BASE_URL when present, otherwise falls back to
 * the managed-service default or the custom cloud app origin.
 */
function getExchangeUrl(): string {
  return `${getCloudExchangeBaseUrl()}/api/v1/operator/auth/exchange`;
}

const PAIR_TIMEOUT_MS = 15_000;

/**
 * Trade a pairing code (`#pair=CODE`, from `gptme-server pair` or a QR code) for
 * a key that belongs to this device alone. The key outlives server restarts; the
 * code is single-use and worthless afterwards, so a link left in history is safe.
 */
async function pairWithCode(code: string, hash?: string): Promise<ConnectionConfig> {
  const params = new URLSearchParams(hash || '');
  const explicitBaseUrl = params.get('baseUrl');
  let baseUrl =
    sameOriginServer$.peek() ??
    (!isTauriEnvironment() ? getBundledServerUrl() : null) ??
    getActiveServer()?.baseUrl ??
    getEnvVar('VITE_GPTME_API_URL') ??
    DEFAULT_API_URL;
  if (explicitBaseUrl && explicitBaseUrl !== baseUrl) {
    // Same rule as a link that names a server: ask unless it is already added.
    const approved = findServerByUrl(explicitBaseUrl)
      ? explicitBaseUrl
      : confirmUnregisteredBaseUrl(explicitBaseUrl);
    if (!approved) {
      return keepCurrentServer();
    }
    baseUrl = approved;
  }
  baseUrl = trimTrailingSlash(baseUrl);

  // A server that accepts the connection and never answers must not hold the sign-in screen.
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), PAIR_TIMEOUT_MS);
  let key: string;
  try {
    let response: Response;
    try {
      response = await fetch(`${baseUrl}/api/v2/auth/pair`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ code, name: 'This browser' }),
        signal: controller.signal,
      });
    } catch {
      throw new Error(
        controller.signal.aborted
          ? `${baseUrl} did not answer the pairing request. Check the address and try again.`
          : `Cannot reach ${baseUrl} to pair. Check that the server is running.`
      );
    } finally {
      // Used or not, the code does not stay in the address bar.
      window.history.replaceState(null, '', window.location.pathname + window.location.search);
    }
    if (!response.ok) {
      const body = (await response.json().catch(() => ({}))) as { error?: string };
      throw new Error(body.error || `Pairing failed (${response.status}).`);
    }
    try {
      ({ key } = (await response.json()) as { key: string });
    } catch {
      throw new Error(`${baseUrl} sent no key. Check the address and try again.`);
    }
  } finally {
    clearTimeout(timer);
  }
  const server = findOrCreateServerByUrl(baseUrl, { authToken: key, useAuthToken: true });
  connectServer(server.id);
  setActiveServer(server.id);
  return { baseUrl: server.baseUrl, authToken: key, useAuthToken: true };
}

/**
 * Ask the user to trust a server named by a link. The raw decoded value may
 * hold newlines that forge extra lines under the real host, and a non-http(s)
 * scheme could never be a gptme server, so only a parsed http(s) URL is shown
 * (normalized, with control characters percent-encoded or stripped).
 */
function confirmUnregisteredBaseUrl(baseUrl: string): string | null {
  let parsed: URL;
  try {
    parsed = new URL(baseUrl);
  } catch {
    return null;
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    return null;
  }
  return window.confirm(
    `This link wants to connect gptme to a server you have not added:\n\n${parsed.href}\n\nOnly continue if you trust it.`
  )
    ? parsed.href
    : null;
}

/** Drop the fragment of a declined link and stay on the current server. */
function keepCurrentServer(): ConnectionConfig {
  window.history.replaceState(null, '', window.location.pathname + window.location.search);
  const active = getActiveServer();
  if (active) {
    return {
      baseUrl: active.baseUrl,
      authToken: active.authToken,
      useAuthToken: active.useAuthToken,
      sseToken: active.sseToken,
    };
  }
  return {
    baseUrl: getEnvVar('VITE_GPTME_API_URL') || DEFAULT_API_URL,
    authToken: null,
    useAuthToken: false,
  };
}

/**
 * Whether an exchanged auth code would move an existing user to a server they
 * have not added. The code only proves that somebody signed in, so ask unless
 * this app started the sign-in. A first visit to the hosted app has no other
 * server to be moved from and continues without a prompt.
 */
function authCodeNeedsConfirmation(instanceUrl: string, startedHere: boolean): boolean {
  if (startedHere || typeof window === 'undefined' || findServerByUrl(instanceUrl)) {
    return false;
  }
  return (
    isTauriEnvironment() ||
    Boolean(sameOriginServer$.peek() ?? getBundledServerUrl()) ||
    serverRegistry$.peek().servers.some((server) => !server.isPreset)
  );
}

export function getConnectionConfigFromSources(hash?: string): ConnectionConfig {
  const params = new URLSearchParams(hash || '');

  // Get values from fragment (legacy direct token flow)
  const fragmentUserToken = params.get('userToken');
  // Only a discovered API (or the existing bundled-loopback contract) makes
  // token-only links origin-bound. Failed discovery cannot distinguish a LAN
  // server from a custom static frontend; retain selected-server routing there.
  const pageServer = !isTauriEnvironment() ? getBundledServerUrl() : null;
  let fragmentBaseUrl =
    params.get('baseUrl') || (fragmentUserToken ? (sameOriginServer$.peek() ?? pageServer) : null);

  // A link naming a server the user has never added could point the UI (and any
  // prompts typed into it) at someone else's server. Ask first; the page's own
  // server and already-registered servers keep switching silently (#5223).
  const explicitBaseUrl = params.get('baseUrl');
  const needsConfirmation =
    explicitBaseUrl &&
    !findServerByUrl(explicitBaseUrl) &&
    explicitBaseUrl !== sameOriginServer$.peek() &&
    explicitBaseUrl !== pageServer &&
    typeof window !== 'undefined';
  const approvedBaseUrl = needsConfirmation ? confirmUnregisteredBaseUrl(explicitBaseUrl) : null;
  if (approvedBaseUrl) {
    // Persist exactly the parsed URL the user approved, not its raw link spelling.
    fragmentBaseUrl = approvedBaseUrl;
  }
  if (needsConfirmation && !approvedBaseUrl) {
    return keepCurrentServer();
  }

  // Register fragment values as a server in the registry
  if (fragmentBaseUrl) {
    // A link without a userToken means "no change": passing null would clear the
    // stored token of a server that is already registered (#5223).
    const server = findOrCreateServerByUrl(fragmentBaseUrl, {
      authToken: fragmentUserToken || undefined,
      useAuthToken: fragmentUserToken ? true : undefined,
    });
    connectServer(server.id);
    setActiveServer(server.id);

    // Clean fragment from URL
    if (typeof window !== 'undefined') {
      window.history.replaceState(null, '', window.location.pathname + window.location.search);
    }

    return {
      baseUrl: server.baseUrl,
      authToken: server.authToken,
      useAuthToken: server.useAuthToken,
    };
  }

  // Clean fragment if only userToken was provided (update active server)
  if (fragmentUserToken) {
    const active = getActiveServer();
    if (active) {
      updateServer(active.id, { authToken: fragmentUserToken, useAuthToken: true });
    }

    if (typeof window !== 'undefined') {
      window.history.replaceState(null, '', window.location.pathname + window.location.search);
    }
  }

  // Read from active server in registry
  const activeServer = getActiveServer();
  if (activeServer) {
    return {
      baseUrl: activeServer.baseUrl,
      authToken: activeServer.authToken,
      useAuthToken: activeServer.useAuthToken,
    };
  }

  // Fallback (should not happen since registry always has at least one server)
  return {
    baseUrl: getEnvVar('VITE_GPTME_API_URL') || DEFAULT_API_URL,
    authToken: null,
    useAuthToken: false,
  };
}

/**
 * Render an unknown thrown value as a readable message.
 *
 * WebView consoles — notably Android logcat — serialize an `Error` object as
 * `{}`, dropping the cause entirely. Callers must surface `message` explicitly
 * or the failure is undiagnosable.
 */
export function describeError(error: unknown): string {
  if (error instanceof Error) {
    return error.message || error.name;
  }
  if (typeof error === 'string') {
    return error;
  }
  try {
    return JSON.stringify(error) ?? String(error);
  } catch {
    return String(error);
  }
}

/**
 * Process URL hash for connection configuration.
 * Handles both legacy direct token flow and new auth code exchange flow.
 *
 * @returns ConnectionConfig after processing (may involve async exchange)
 */
export async function processConnectionFromHash(hash?: string): Promise<ConnectionConfig> {
  const pairCode = new URLSearchParams(hash || '').get('pair');
  if (pairCode) {
    return pairWithCode(pairCode, hash);
  }

  const authCodeParams = getAuthCodeParams(hash);

  if (authCodeParams) {
    // Auth code flow: exchange code for token
    console.log('[ConnectionConfig] Auth code flow detected, exchanging code...');

    try {
      const exchangeUrl = getExchangeUrl();
      const result = await exchangeAuthCode(authCodeParams.code, exchangeUrl);

      // Read after the exchange, so backing out while it runs still counts.
      const startedHere = takeCloudSignInStarted();
      if (
        authCodeNeedsConfirmation(result.instanceUrl, startedHere) &&
        !confirmUnregisteredBaseUrl(result.instanceUrl)
      ) {
        return keepCurrentServer();
      }

      // Register the exchanged server in the registry.
      // sseToken (if present) is stored separately so the webui can use it for
      // EventSource ?token= instead of the Supabase JWT (gptme-cloud#1076).
      const server = findOrCreateServerByUrl(result.instanceUrl, {
        authToken: result.userToken,
        useAuthToken: true,
        sseToken: result.sseToken ?? null,
        ...(result.userId && { passAccount: { token: result.userToken, id: result.userId } }),
      });
      connectServer(server.id);
      setActiveServer(server.id);

      // Clean fragment from URL
      if (typeof window !== 'undefined') {
        window.history.replaceState(null, '', window.location.pathname + window.location.search);
      }

      console.log('[ConnectionConfig] Auth code exchanged successfully');

      return {
        baseUrl: result.instanceUrl,
        authToken: result.userToken,
        useAuthToken: true,
        // Thread the fresh sseToken through the returned config so connect() can
        // apply it even if the registry update has not propagated to the render
        // snapshot it reads from (same reason baseUrl/authToken are returned).
        sseToken: result.sseToken ?? null,
      };
    } catch (error) {
      // A code that failed counts as used, or the next one would not be asked about.
      clearCloudSignInStarted();
      console.error(`[ConnectionConfig] Auth code exchange failed: ${describeError(error)}`, error);
      throw error;
    }
  }

  // Legacy flow: direct token in hash or from storage
  return getConnectionConfigFromSources(hash);
}

/**
 * Get the current API base URL from the active server
 */
export function getApiBaseUrl(): string {
  const server = getActiveServer();
  return server?.baseUrl || getEnvVar('VITE_GPTME_API_URL') || DEFAULT_API_URL;
}

/**
 * Get the current auth header from the active server
 */
export function getAuthHeader(): string | null {
  const server = getActiveServer();
  if (!server) return null;
  return server.useAuthToken && server.authToken ? `Bearer ${server.authToken}` : null;
}
