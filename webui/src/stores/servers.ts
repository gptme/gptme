import { observable } from '@legendapp/state';
import {
  DEFAULT_SERVER_CONFIG,
  generateServerId,
  serverIdForUrl,
  type ServerConfig,
  type ServerRegistry,
} from '@/types/servers';
import { isImplicitLocalServer } from '@/utils/localServer';
import { mountPath } from '@/utils/basePath';

const STORAGE_KEY = 'gptme_servers';

// Legacy localStorage keys (pre-multi-backend)
const LEGACY_BASE_URL_KEY = 'gptme_baseUrl';
const LEGACY_USER_TOKEN_KEY = 'gptme_userToken';

// Vite/Playwright dev servers are not gptme-server; never treat them as the API origin.
const DEV_SERVER_PORTS = new Set(['5173', '4173', '5701']);

/**
 * Origin of the bundled web UI when it is served by gptme-server on loopback.
 *
 * After gptme#3430, a standalone `gptme-server` requires a bearer token and may
 * bind a non-5700 port. The bundled UI must talk to `window.location.origin`
 * in that case — the hardcoded 5700 preset otherwise CORS-retries the wrong
 * process and never recovers from the same-origin 401.
 *
 * Returns null for hosted pages (chat.gptme.org), Vite/Playwright dev servers,
 * non-loopback origins, and non-HTTP origins. The Tauri webview serves its
 * assets from `tauri://localhost` (Linux/macOS): that is not a gptme-server,
 * so treating it as one points the Local preset at an origin that answers
 * `/api/v2` with `index.html`.
 */
export function getBundledLoopbackOrigin(
  pageOrigin: string = typeof window !== 'undefined' ? window.location.origin : ''
): string | null {
  if (!pageOrigin) return null;
  try {
    const parsed = new URL(pageOrigin);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return null;
    const isLoopback = ['localhost', '127.0.0.1', '[::1]'].includes(parsed.hostname);
    if (!isLoopback) return null;
    if (DEV_SERVER_PORTS.has(parsed.port)) return null;
    // Mount point is applied by same-origin discovery, which clears credentials
    // that belonged to a different server; do not retarget saved entries here.
    return parsed.origin;
  } catch {
    return null;
  }
}

/** URL of the bundled server on loopback, including the mount point when served
 * under a sub-path. Use this where the server itself is meant (a fresh install's
 * Local preset, token-only links): it must hold even if discovery failed. */
export function getBundledServerUrl(pageOrigin?: string, base?: string): string | null {
  const origin = getBundledLoopbackOrigin(pageOrigin);
  return origin && `${origin}${mountPath(base)}`;
}

/** Point the stock Local 5700 preset at the bundled UI origin when they differ.
 *
 * We match by isPreset + loopback host rather than exact default URL so that
 * a preset that was previously retargeted and persisted (e.g. to :5799) can
 * still be found and updated when the server restarts on a new port. */
export function retargetPresetLocalToBundledOrigin(
  registry: ServerRegistry,
  pageOrigin?: string,
  base?: string
): void {
  // Under a sub-path the saved entry may already be the mounted server; same-origin
  // discovery owns that case and clears credentials that belonged to another server.
  if (mountPath(base)) return;
  const origin = getBundledLoopbackOrigin(pageOrigin);
  if (!origin) return;
  const preset = registry.servers.find((s) => {
    if (!s.isPreset || isOtherDeployment(s, origin)) return false;
    try {
      const hostname = new URL(s.baseUrl).hostname;
      return ['localhost', '127.0.0.1', '[::1]'].includes(hostname);
    } catch {
      return false;
    }
  });
  if (!preset) return;
  if (normalizeUrl(preset.baseUrl) === normalizeUrl(origin)) return;
  moveServerTo(registry, preset, origin);
}

/** Discover the serving API, not a hostname heuristic. Never follow redirects
 * or attach a token belonging to one of the configured servers. */
export async function probeSameOriginServer(
  pageOrigin: string = window.location.origin,
  fetcher: typeof fetch = fetch,
  base?: string
): Promise<string | null> {
  let origin: string;
  try {
    const parsed = new URL(pageOrigin);
    if (!['http:', 'https:'].includes(parsed.protocol)) return null;
    // Served under a sub-path (`/chat/`): the API lives under the same prefix.
    origin = `${parsed.origin}${mountPath(base)}`;
  } catch {
    return null;
  }
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 3000);
  try {
    const response = await fetcher(`${origin}/api/v2`, {
      signal: controller.signal,
      credentials: 'same-origin',
      redirect: 'error',
      cache: 'no-store',
    });
    if (!response.ok) return null;
    const data: unknown = await response.json();
    return data !== null &&
      typeof data === 'object' &&
      'api_version' in data &&
      data.api_version === 2 &&
      'message' in data &&
      data.message === 'gptme v2 API'
      ? origin
      : null;
  } catch {
    // Static hosts may serve index.html here; offline hosts and non-APIs keep
    // the existing registry and setup flow.
    return null;
  } finally {
    clearTimeout(timeout);
  }
}

/** Replace the stock preset, preserving explicit selections and origin-bound auth. */
export function adoptSameOriginServer(
  registry: ServerRegistry,
  origin: string,
  hash: string = typeof window !== 'undefined' ? window.location.hash.slice(1) : ''
): void {
  const explicitDestination = new URLSearchParams(hash).get('baseUrl');
  const preset = registry.servers.find((s) => {
    if (!s.isPreset || isOtherDeployment(s, origin)) return false;
    // An explicit link still owns its saved entry and origin-bound credentials.
    // Create a separate serving entry rather than retargeting/removing that one.
    if (explicitDestination && normalizeUrl(s.baseUrl) === normalizeUrl(explicitDestination)) {
      return false;
    }
    try {
      return (
        ['localhost', '127.0.0.1', '[::1]'].includes(new URL(s.baseUrl).hostname) ||
        normalizeUrl(s.baseUrl) === normalizeUrl(origin)
      );
    } catch {
      return false;
    }
  });
  const existing = registry.servers.find((s) => normalizeUrl(s.baseUrl) === normalizeUrl(origin));
  // Deployments at `/` and under sub-paths of one origin share this registry. A
  // selected entry for one of them follows whichever one serves the page. Keep the
  // other entries and their tokens: those servers may still be running.
  const siblingSelected = registry.servers.some(
    (s) => s.id === registry.activeServerId && isDeploymentEntry(s, origin)
  );
  const target = existing ??
    preset ?? {
      id: newServerId(registry, origin),
      name: new URL(origin).host,
      baseUrl: origin,
      authToken: null,
      useAuthToken: false,
      createdAt: Date.now(),
      lastUsedAt: Date.now(),
    };
  if (!existing && !preset) registry.servers.push(target);
  const wasDefault = siblingSelected || registry.activeServerId === preset?.id;
  if (normalizeUrl(target.baseUrl) !== normalizeUrl(origin)) {
    target.authToken = null;
    target.useAuthToken = false;
    target.sseToken = null;
  }
  moveServerTo(registry, target, origin);
  target.isPageServer = true;
  if (!existing || target.isPreset) target.name = new URL(origin).host;
  if (!existing) target.isPreset = true;
  if (preset && preset.id !== target.id) {
    registry.servers = registry.servers.filter((s) => s.id !== preset.id);
    registry.connectedServerIds = registry.connectedServerIds.filter((id) => id !== preset.id);
  }
  if (wasDefault) registry.activeServerId = target.id;
  if (registry.activeServerId === target.id && !registry.connectedServerIds.includes(target.id)) {
    registry.connectedServerIds.push(target.id);
  }
}

export const sameOriginServer$ = observable<string | null>(null);
let sameOriginDiscovery: Promise<void> | undefined;

/** Startup barrier: resolve the default before any clients or wizard mount. */
export function initializeSameOriginServer(): Promise<void> {
  return (sameOriginDiscovery ??= (async () => {
    const origin = await probeSameOriginServer();
    if (!origin) return;
    const registry = structuredClone(serverRegistry$.peek());
    adoptSameOriginServer(registry, origin);
    serverRegistry$.set(registry);
    sameOriginServer$.set(origin);
  })());
}

/** Apply post-parse schema normalization to a registry read from storage.
 *  Mutates and returns the object. The caller should fall back to
 *  migrateFromLegacy() if the returned registry has no servers. */
function normalizeRegistry(parsed: ServerRegistry): ServerRegistry {
  // Ensure connectedServerIds exists (migration from phase 1 format)
  if (!parsed.connectedServerIds) {
    parsed.connectedServerIds = parsed.activeServerId ? [parsed.activeServerId] : [];
  }
  // Migrate: remove stale Cloud preset (it pointed at a broken URL)
  migrateCloudPreset(parsed);
  // Migrate: repair a preset an affected release persisted as the Tauri asset origin
  migrateTauriOriginPreset(parsed);
  // Validate activeServerId points to an existing server
  if (parsed.servers.length > 0 && !parsed.servers.some((s) => s.id === parsed.activeServerId)) {
    parsed.activeServerId = parsed.servers[0].id;
  }
  // Prune connectedServerIds to only existing servers
  const serverIds = new Set(parsed.servers.map((s) => s.id));
  parsed.connectedServerIds = parsed.connectedServerIds.filter((id) => serverIds.has(id));
  // Ensure activeServerId is in connectedServerIds
  if (parsed.activeServerId && !parsed.connectedServerIds.includes(parsed.activeServerId)) {
    parsed.connectedServerIds.push(parsed.activeServerId);
  }
  retargetPresetLocalToBundledOrigin(parsed);
  return parsed;
}

function loadRegistry(): ServerRegistry {
  try {
    const stored = localStorage.getItem(STORAGE_KEY);
    if (stored) {
      const parsed = JSON.parse(stored) as ServerRegistry;
      if (parsed.servers?.length > 0) {
        const normalized = normalizeRegistry(parsed);
        // If migration removed all servers, fall through to fresh migration
        if (normalized.servers.length === 0) return migrateFromLegacy();
        return normalized;
      }
    }
  } catch {
    // Corrupted or unavailable storage
  }

  // Migrate from legacy keys
  return migrateFromLegacy();
}

/** Migration: remove stale Cloud preset entries.
 *  The generic Cloud preset (https://api.gptme.ai) was broken — managed cloud auth returns
 *  an instance-specific URL, so the hardcoded preset was always stale and causes CSP errors.
 *  Note: the previous migration only deleted the isPreset flag, so we filter by URL alone
 *  to also clean up entries that went through the old migration. */
export function migrateCloudPreset(registry: ServerRegistry): void {
  const STALE_CLOUD_URL = 'https://api.gptme.ai';
  const normalized = (url: string) => url.toLowerCase().replace(/\/+$/, '');
  registry.servers = registry.servers.filter(
    (s) => normalized(s.baseUrl) !== normalized(STALE_CLOUD_URL)
  );
}

/** Migration: repair a preset persisted as the Tauri webview origin.
 *  Releases v0.33.1.dev20260827 through v0.34.0 rewrote the Local preset to
 *  `tauri://localhost` (see getBundledLoopbackOrigin) and saved it. Nothing at
 *  that origin serves the API, so without this the guard above only helps fresh
 *  installs and upgrading users stay stuck on the stored bad URL. */
export function migrateTauriOriginPreset(registry: ServerRegistry): void {
  for (const server of registry.servers) {
    if (!server.isPreset) continue;
    try {
      if (new URL(server.baseUrl).protocol === 'tauri:') {
        server.baseUrl = DEFAULT_SERVER_CONFIG.baseUrl;
      }
    } catch {
      // Malformed URL: leave it for the user to correct in Settings.
    }
  }
}

function migrateFromLegacy(): ServerRegistry {
  let baseUrl = getBundledServerUrl() || DEFAULT_SERVER_CONFIG.baseUrl;
  let authToken: string | null = null;
  let useAuthToken = false;

  try {
    const legacyUrl = localStorage.getItem(LEGACY_BASE_URL_KEY);
    const legacyToken = localStorage.getItem(LEGACY_USER_TOKEN_KEY);

    if (legacyUrl) baseUrl = legacyUrl;
    if (legacyToken) {
      authToken = legacyToken;
      useAuthToken = true;
    }
  } catch {
    // localStorage unavailable
  }

  const localServer: ServerConfig = {
    // The same in every new browser, so a link copied to another one resolves.
    id: serverIdForUrl(normalizeUrl(baseUrl)),
    name: 'Local',
    baseUrl,
    authToken,
    useAuthToken,
    isPreset: true,
    createdAt: Date.now(),
    lastUsedAt: Date.now(),
  };

  const registry: ServerRegistry = {
    servers: [localServer],
    activeServerId: localServer.id,
    connectedServerIds: [localServer.id],
  };

  // Clean up legacy keys after migration
  try {
    localStorage.removeItem(LEGACY_BASE_URL_KEY);
    localStorage.removeItem(LEGACY_USER_TOKEN_KEY);
  } catch {
    // localStorage unavailable
  }

  persistRegistry(registry);
  return registry;
}

function persistRegistry(registry: ServerRegistry) {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(registry));
  } catch {
    console.warn('[ServerStore] localStorage unavailable, config will not persist');
  }
}

function urlOrigin(url: string): string | null {
  try {
    return new URL(url).origin;
  } catch {
    return null;
  }
}

/** Whether an entry stands for a gptme deployment on the page's origin, as
 *  opposed to a server elsewhere or one the user added and never served from. */
function isDeploymentEntry(server: ServerConfig, pageUrl: string): boolean {
  return (
    Boolean(server.isPreset || server.isPageServer) &&
    urlOrigin(server.baseUrl) === urlOrigin(pageUrl)
  );
}

/** An entry that served the page from another path on this origin. That server
 *  may still be running, so it is never retargeted or dropped. */
function isOtherDeployment(server: ServerConfig, pageUrl: string): boolean {
  return (
    Boolean(server.isPageServer) &&
    urlOrigin(server.baseUrl) === urlOrigin(pageUrl) &&
    normalizeUrl(server.baseUrl) !== normalizeUrl(pageUrl)
  );
}

/** Another tab's startup makes its own deployment the shared default. A tab
 *  served by a different deployment on this origin keeps its own selected. */
function keepPageServerSelected(incoming: ServerRegistry): void {
  const pageServer = sameOriginServer$.peek();
  if (!pageServer) return;
  const servesThisPage = (s: ServerConfig) => normalizeUrl(s.baseUrl) === normalizeUrl(pageServer);
  const { activeServerId, connectedServerIds } = serverRegistry$.peek();
  const next = incoming.servers.find((s) => s.id === incoming.activeServerId);
  if (!next || servesThisPage(next) || !isDeploymentEntry(next, pageServer)) return;
  if (!incoming.servers.some((s) => s.id === activeServerId && servesThisPage(s))) return;
  incoming.activeServerId = activeServerId;
  // Nor should this tab start connecting to that deployment as a secondary server.
  if (!connectedServerIds.includes(next.id)) {
    incoming.connectedServerIds = incoming.connectedServerIds?.filter((id) => id !== next.id);
  }
}

/** Normalize URL for duplicate detection: lowercase, strip trailing slash */
export function normalizeUrl(url: string): string {
  return url.toLowerCase().replace(/\/+$/, '');
}

/** The id for a new entry. Another entry can hold the one made from this URL if
 *  its own URL was edited after it was added. */
function newServerId(registry: ServerRegistry, baseUrl: string): string {
  const id = serverIdForUrl(normalizeUrl(baseUrl));
  return registry.servers.some((s) => s.id === id) ? generateServerId() : id;
}

/** Point an entry at another server. An id made from the old URL is made again,
 *  or it would name a different server here than in another browser. An id from
 *  before ids were made from URLs stays, so links that carry it keep working. */
function moveServerTo(registry: ServerRegistry, server: ServerConfig, baseUrl: string): void {
  const oldId = server.id;
  const moved = normalizeUrl(server.baseUrl) !== normalizeUrl(baseUrl);
  if (moved && oldId === serverIdForUrl(normalizeUrl(server.baseUrl))) {
    server.id = newServerId(registry, baseUrl);
    if (registry.activeServerId === oldId) registry.activeServerId = server.id;
    registry.connectedServerIds = registry.connectedServerIds.map((id) =>
      id === oldId ? server.id : id
    );
  }
  server.baseUrl = baseUrl;
}

// Initialize the observable
export const serverRegistry$ = observable<ServerRegistry>(loadRegistry());

// Guard: suppress onChange write-back when we are applying a cross-tab storage event
// so that the incoming value is not echoed back to localStorage (which would fire
// another storage event in other tabs and cascade across N tabs).
let _syncingFromStorage = false;

// Persist on every change (skip during cross-tab sync to prevent cascade)
serverRegistry$.onChange(({ value }) => {
  if (!_syncingFromStorage) {
    persistRegistry(value);
  }
});

// Cross-tab sync: re-hydrate when another tab writes gptme_servers to localStorage.
// This makes the SetupWizard auto-connect promise work for web browser users: when
// the auth callback lands in tab B and registers a new server, tab A's wizard wakes up.
if (typeof window !== 'undefined') {
  window.addEventListener('storage', (event: StorageEvent) => {
    if (event.key === STORAGE_KEY && event.newValue) {
      try {
        const parsed = JSON.parse(event.newValue) as ServerRegistry;
        if (parsed.servers?.length > 0) {
          keepPageServerSelected(parsed);
          _syncingFromStorage = true;
          serverRegistry$.set(normalizeRegistry(parsed));
          _syncingFromStorage = false;
        }
      } catch {
        // Ignore corrupted storage
      }
    }
  });
}

export function getActiveServer(): ServerConfig | undefined {
  const registry = serverRegistry$.get();
  return registry.servers.find((s) => s.id === registry.activeServerId);
}

export function setActiveServer(id: string): void {
  const registry = serverRegistry$.get();
  const server = registry.servers.find((s) => s.id === id);
  if (!server) return;

  serverRegistry$.activeServerId.set(id);
  // Update lastUsedAt
  const idx = registry.servers.indexOf(server);
  serverRegistry$.servers[idx].lastUsedAt.set(Date.now());
}

export function getConnectedServers(): ServerConfig[] {
  const registry = serverRegistry$.get();
  return registry.servers.filter(
    (s) => registry.connectedServerIds.includes(s.id) && !isImplicitLocalServer(s)
  );
}

export function isServerConnected(id: string): boolean {
  return serverRegistry$.connectedServerIds.get().includes(id);
}

/** Who takes over when the primary goes away: a server the user can see, if any. */
function pickFallbackServerId(ids: string[]): string | undefined {
  const { servers } = serverRegistry$.get();
  const visible = ids.find((id) => {
    const server = servers.find((s) => s.id === id);
    return server !== undefined && !isImplicitLocalServer(server);
  });
  return visible ?? ids[0];
}

export function connectServer(id: string): void {
  const registry = serverRegistry$.get();
  if (!registry.connectedServerIds.includes(id)) {
    serverRegistry$.connectedServerIds.push(id);
  }
}

export function disconnectServer(id: string): void {
  const registry = serverRegistry$.get();
  const idx = registry.connectedServerIds.indexOf(id);
  if (idx !== -1) {
    serverRegistry$.connectedServerIds.splice(idx, 1);
  }
  // If we disconnected the active server, switch to first remaining connected
  if (registry.activeServerId === id) {
    const next = pickFallbackServerId(serverRegistry$.connectedServerIds.get());
    if (next) {
      serverRegistry$.activeServerId.set(next);
    }
  }
}

export function addServer(
  config: Omit<ServerConfig, 'id' | 'createdAt' | 'lastUsedAt'>
): ServerConfig {
  const registry = serverRegistry$.get();

  // Check for duplicate URL
  const normalized = normalizeUrl(config.baseUrl);
  const duplicate = registry.servers.find((s) => normalizeUrl(s.baseUrl) === normalized);
  if (duplicate && isImplicitLocalServer(duplicate)) {
    // The user cannot see this entry, so adding its URL claims it as their own.
    const claimed: ServerConfig = {
      ...duplicate,
      ...config,
      isPreset: false,
      lastUsedAt: Date.now(),
    };
    serverRegistry$.servers[registry.servers.indexOf(duplicate)].set(claimed);
    return claimed;
  }
  if (duplicate) {
    throw new Error(`A server with URL "${config.baseUrl}" already exists: "${duplicate.name}"`);
  }

  const server: ServerConfig = {
    ...config,
    id: newServerId(registry, config.baseUrl),
    createdAt: Date.now(),
    lastUsedAt: Date.now(),
  };

  serverRegistry$.servers.push(server);
  return server;
}

export function updateServer(
  id: string,
  updates: Partial<Omit<ServerConfig, 'id' | 'createdAt'>>
): void {
  const registry = serverRegistry$.get();
  const idx = registry.servers.findIndex((s) => s.id === id);
  if (idx === -1) return;

  const current = registry.servers[idx];
  // Check for duplicate URL if URL is being changed. The desktop app's own server
  // (`sidecarManaged`) moves to whichever port it got this launch, which may be
  // one the user saved a server on; that entry and the user's both stay.
  const urlChanged =
    updates.baseUrl !== undefined &&
    normalizeUrl(updates.baseUrl) !== normalizeUrl(current.baseUrl);
  if (updates.baseUrl && urlChanged) {
    const normalized = normalizeUrl(updates.baseUrl);
    const duplicate = registry.servers.find(
      (s) =>
        s.id !== id &&
        normalizeUrl(s.baseUrl) === normalized &&
        !s.sidecarManaged &&
        !updates.sidecarManaged
    );
    if (duplicate) {
      throw new Error(`A server with URL "${updates.baseUrl}" already exists: "${duplicate.name}"`);
    }
  }

  const next = { ...current, ...updates };
  // A URL or token set by hand is no longer the app's own server. The app marks
  // its own writes (`sidecarManaged: true`), so a rotated sidecar token keeps the mark.
  const tokenChanged = updates.authToken !== undefined && updates.authToken !== current.authToken;
  if (next.sidecarManaged && updates.sidecarManaged === undefined && (urlChanged || tokenChanged)) {
    next.sidecarManaged = false;
  }
  // A listed Local that an edit would turn implicit (e.g. clearing its token) was
  // chosen by the user, so keep it listed instead of hiding it again.
  if (!isImplicitLocalServer(current) && isImplicitLocalServer(next)) {
    next.isPreset = false;
  }
  // The marker belongs to the URL that was discovered, not to the entry.
  if (next.isPageServer && normalizeUrl(next.baseUrl) !== normalizeUrl(current.baseUrl)) {
    next.isPageServer = false;
  }
  serverRegistry$.servers[idx].set(next);
}

/**
 * Keep the user's entry, including its id for conversation links, and return a
 * new entry's id for the desktop app to take over. `addServer` would refuse it:
 * until the app's entry moves, both have the same URL.
 */
export function keepServerCopy(id: string): string | undefined {
  const registry = structuredClone(serverRegistry$.peek());
  const server = registry.servers.find((s) => s.id === id);
  if (!server) return;
  // Don't derive from server.baseUrl: the app entry is about to move to its own
  // sidecar port, so it must not claim the URL-derived id for the user's server.
  const appId = generateServerId();
  registry.servers.push({ ...server, id: appId });
  server.name = `${server.name} (previous)`;
  server.isPreset = false;
  server.isPageServer = false;
  server.sidecarManaged = false;
  if (registry.activeServerId === id) {
    registry.activeServerId = appId;
    if (!registry.connectedServerIds.includes(appId)) registry.connectedServerIds.push(appId);
  }
  serverRegistry$.set(registry);
  return appId;
}

export function removeServer(id: string): void {
  const registry = serverRegistry$.get();
  const server = registry.servers.find((s) => s.id === id);

  if (server?.isPreset) {
    throw new Error('Cannot remove a pre-configured server');
  }

  // The implicit Local preset is not a usable fallback in a hosted embed.
  if (registry.servers.filter((s) => !isImplicitLocalServer(s)).length <= 1) {
    throw new Error('Cannot remove the last server');
  }

  const idx = registry.servers.findIndex((s) => s.id === id);
  if (idx === -1) return;

  serverRegistry$.servers.splice(idx, 1);

  // Remove from connected list
  const connIdx = registry.connectedServerIds.indexOf(id);
  if (connIdx !== -1) {
    serverRegistry$.connectedServerIds.splice(connIdx, 1);
  }

  // If we removed the active server, switch to the first remaining one
  if (registry.activeServerId === id) {
    const next = pickFallbackServerId(serverRegistry$.servers.get().map((s) => s.id));
    if (next) {
      serverRegistry$.activeServerId.set(next);
    }
  }
}

/**
 * Find or create a server by URL. Used when registering servers from URL fragments
 * or auth code exchange. Returns the server (existing or newly created).
 */
export function findServerByUrl(baseUrl: string): ServerConfig | undefined {
  const normalized = normalizeUrl(baseUrl);
  return serverRegistry$.get().servers.find((s) => normalizeUrl(s.baseUrl) === normalized);
}

export function findOrCreateServerByUrl(
  baseUrl: string,
  defaults?: Partial<Omit<ServerConfig, 'id' | 'createdAt' | 'lastUsedAt' | 'baseUrl'>>
): ServerConfig {
  const registry = serverRegistry$.get();
  const normalized = normalizeUrl(baseUrl);
  const existing = registry.servers.find((s) => normalizeUrl(s.baseUrl) === normalized);

  if (existing) {
    // A URL fragment is an explicit choice too, even without an auth token.
    if (isImplicitLocalServer({ ...existing, authToken: defaults?.authToken ?? null })) {
      updateServer(existing.id, { isPreset: false });
    }
    // Update auth if provided
    if (defaults?.authToken !== undefined || defaults?.sseToken !== undefined) {
      updateServer(existing.id, {
        ...(defaults?.authToken !== undefined && {
          authToken: defaults.authToken,
          useAuthToken: defaults.useAuthToken ?? Boolean(defaults.authToken),
        }),
        // Allow null to explicitly clear a previously stored sseToken (e.g. when the
        // server removes INSTANCE_TOKEN_SECRET and re-auth returns no sseToken).
        // Only undefined (field absent) is treated as "no change".
        ...(defaults.sseToken !== undefined && { sseToken: defaults.sseToken }),
        // A different token drops the account the old one was made for, unless the sign-in names one.
        ...(defaults?.authToken !== undefined &&
          (defaults.authToken !== existing.authToken || defaults.passAccount !== undefined) && {
            passAccount: defaults.passAccount ?? null,
          }),
      });
    }
    return serverRegistry$.get().servers.find((s) => s.id === existing.id)!;
  }

  // Derive a name from the URL
  const name = defaults?.name || deriveServerName(baseUrl);
  return addServer({
    name,
    baseUrl,
    authToken: defaults?.authToken ?? null,
    useAuthToken: defaults?.useAuthToken ?? false,
    ...(defaults?.sseToken != null && { sseToken: defaults.sseToken }),
    ...(defaults?.passAccount && { passAccount: defaults.passAccount }),
  });
}

export function deriveServerName(url: string): string {
  try {
    const parsed = new URL(url);
    const isDefaultPort =
      !parsed.port ||
      (parsed.protocol === 'http:' && parsed.port === '80') ||
      (parsed.protocol === 'https:' && parsed.port === '443');
    const isLocal = parsed.hostname === '127.0.0.1' || parsed.hostname === 'localhost';
    const base = isLocal ? 'Local' : parsed.hostname;
    return isDefaultPort ? base : `${base}:${parsed.port}`;
  } catch {
    return 'Server';
  }
}
