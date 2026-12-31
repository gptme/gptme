import type { ConnectionProbeResult, IApiClient } from '@/utils/api';
import {
  getConnectionConfigFromSources,
  processConnectionFromHash,
  type ConnectionConfig,
} from '@/utils/connectionConfig';
import { CLOUD_SIGN_IN_ENDED } from '@/utils/cloudSession';
import {
  getActiveServer,
  keepServerCopy,
  updateServer,
  serverRegistry$,
  setActiveServer,
  connectServer,
} from '@/stores/servers';
import {
  getClientForServer,
  getClientForServerConfig,
  getPrimaryClient,
} from '@/stores/serverClients';
import type { ServerConfig } from '@/types/servers';
import { useTauriServerStatus } from '@/hooks/useTauriServerStatus';
import { isTauriEnvironment } from '@/utils/tauri';
import { type Observable, observable } from '@legendapp/state';
import { use$ } from '@legendapp/state/react';
import type { QueryClient } from '@tanstack/react-query';
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
  type ReactNode,
} from 'react';
import { toast } from 'sonner';

interface ApiContextType {
  /** The primary server's client (shorthand for getClient(activeServerId)) */
  api: IApiClient;
  /** Get a client for any connected server. Defaults to primary. */
  getClient: (serverId?: string) => IApiClient;
  isConnecting$: Observable<boolean>;
  isConnected$: Observable<boolean>;
  isAutoConnecting$: Observable<boolean>;
  isExchangingAuthCode: boolean;
  /**
   * True when the initial auto-connect is intentionally skipped for the active
   * server (hosted page → default loopback server, remote-only mobile), so no
   * probe is coming and a disconnected state is final rather than pending.
   */
  autoConnectSkipped: boolean;
  connectionConfig: ConnectionConfig;
  updateConfig: (config: Partial<ConnectionConfig>) => void;
  connect: (
    config?: Partial<ConnectionConfig>,
    serverId?: string,
    options?: { suppressErrorToast?: boolean }
  ) => Promise<void>;
  switchServer: (serverId: string) => Promise<void>;
  stopAutoConnect: () => void;
  /**
   * Manual "Retry connection": probe the server now. While the auto-connect
   * loop is still retrying, this waits for the probe in flight, or runs the next
   * attempt early, and keeps the remaining retries, so a server that is still
   * starting up gets picked up by a later attempt. Otherwise it is a plain
   * `connect()`.
   */
  retryConnection: () => Promise<void>;
  /**
   * Call after the server was (re)started: probe it now and restart the
   * auto-connect loop with a full retry budget. A probe already in flight may
   * predate the server, so its result is discarded.
   */
  restartAutoConnect: () => Promise<void>;
}

const ApiContext = createContext<ApiContextType | null>(null);

// Check if hash contains auth code (sync check)
function hasAuthCodeInHash(hash: string): boolean {
  const params = new URLSearchParams(hash);
  return Boolean(params.get('code') || params.get('pair'));
}

// Process initial hash (legacy direct token flow — registers into server registry)
const initialHash = window.location.hash.substring(1);
const needsAuthCodeExchange = hasAuthCodeInHash(initialHash);

if (!needsAuthCodeExchange && initialHash) {
  getConnectionConfigFromSources(initialHash);
}

const isConnecting$ = observable(false);
const isAutoConnecting$ = observable(false);

// Auto-connect state management
let autoConnectTimer: ReturnType<typeof setTimeout> | null = null;
let autoConnectAttempts = 0;
// Bumped on every new attempt and whenever the loop is stopped, so a probe that
// resolves after it was superseded (e.g. a credential change swapped in a new
// client mid-probe) can detect it is stale and avoid touching shared state —
// in particular clearing the retry timer a later attempt scheduled.
let autoConnectGeneration = 0;
// The auto-connect probe currently waiting on the server, if any. A manual retry
// that arrives meanwhile joins it: a second probe would discard this one's
// result and charge the attempt budget twice.
//
// The probe carries the generation of the loop iteration that owns it, and is
// cleared synchronously on every exit path of that iteration (see
// `clearPendingProbe` below). Those two facts are what make joining safe: a
// manual retry can only ever see a probe that is still unresolved *and* still
// belongs to the live loop, so `isManualRetry` is never written to an object a
// superseded or already-classified iteration is reading.
let pendingAutoProbe: {
  settled: Promise<unknown>;
  isManualRetry: boolean;
  generation: number;
} | null = null;
const MAX_AUTO_CONNECT_ATTEMPTS = 10;
const INITIAL_RETRY_DELAY = 1000;
const DEFAULT_LOCAL_SERVER_URL = 'http://127.0.0.1:5700';

function isDefaultLoopbackTarget(baseUrl: string): boolean {
  return ['http://127.0.0.1:5700', 'http://localhost:5700'].includes(baseUrl.replace(/\/+$/, ''));
}

// The Tauri sidecar target: the default loopback URL (first launch), the
// sidecar URL a previous launch already synced into the registry, or an entry
// the app pointed at its sidecar (`sidecarManaged`) on another loopback port.
// When 5700 was taken the sidecar runs on a free port that changes between
// launches, and the marked entry follows it. The token rotates every launch, so
// each of these must receive the fresh sidecar token.
function isTauriSidecarTarget(
  baseUrl: string,
  port: number,
  sidecarManaged = false,
  ownCredential = false
): boolean {
  const trimmed = baseUrl.replace(/\/+$/, '');
  return (
    // A default-loopback entry with a token of the user's own is their server.
    (isDefaultLoopbackTarget(baseUrl) && !ownCredential) ||
    trimmed === `http://127.0.0.1:${port}` ||
    (sidecarManaged && /^http:\/\/127\.0\.0\.1:\d+$/.test(trimmed))
  );
}

// A token on an entry the app does not manage, found while the app's server had
// to leave 5700, means something else holds 5700 and the user configured that
// server themselves: leave it alone rather than overwrite their token. Whatever
// the token looks like, since users also make theirs with `openssl rand -hex 32`.
// When the sidecar runs on 5700 itself, the entry is the app's own, as before.
function hasOwnCredential(server: ServerConfig | undefined, sidecarPort?: number): boolean {
  return (
    Boolean(server?.authToken) &&
    !server?.sidecarManaged &&
    sidecarPort !== undefined &&
    sidecarPort !== 5700
  );
}

export function shouldSkipHostedLoopbackAutoConnect(
  baseUrl: string,
  pageOrigin: string,
  isTauri: boolean
): boolean {
  if (isTauri || !isDefaultLoopbackTarget(baseUrl)) {
    return false;
  }

  try {
    const parsedOrigin = new URL(pageOrigin);
    return !['localhost', '127.0.0.1', '[::1]'].includes(parsedOrigin.hostname);
  } catch {
    return false;
  }
}

/**
 * The server answered (or the browser refused), so the same probe fails again.
 * Not a reply that isn't from gptme: a Wi-Fi sign-in page or a proxy goes away.
 */
const isPermanentFailure = (probe: ConnectionProbeResult | null): boolean =>
  !!probe && !probe.ok && (probe.reason === 'cors' || probe.status === 401 || probe.status === 403);

const probeFailureMessage = (probe: ConnectionProbeResult | null): string => {
  const message = 'Could not connect to gptme instance.';
  if (!probe || probe.ok) return message;
  if (probe.message === CLOUD_SIGN_IN_ENDED) return probe.message;
  if (probe.reason === 'http_error' && probe.status === 403) {
    return `${message} Tried ${probe.url}. Server returned 403 Forbidden — check auth token / permissions.`;
  }
  const hint = probe.reason === 'parse_error' ? ' — is this URL really a gptme server?' : '';
  return `${message} Tried ${probe.url}. ${probe.message}${hint}`;
};

const stopAutoConnect = () => {
  // Invalidate any in-flight probe: if it resolves later it must not set state
  // or clear a retry timer that a newer attempt scheduled.
  autoConnectGeneration++;
  pendingAutoProbe = null;
  if (autoConnectTimer) {
    clearTimeout(autoConnectTimer);
    autoConnectTimer = null;
  }
  isAutoConnecting$.set(false);
  autoConnectAttempts = 0;
};

/**
 * Reset the module-scoped auto-connect state (retry timer, attempt budget,
 * in-flight probe). The loop is deliberately one-per-app, so a test that renders
 * several providers would otherwise inherit the previous render's budget or an
 * unsettled probe and become order-dependent. Not used by the app.
 */
export function resetAutoConnectStateForTests(): void {
  stopAutoConnect();
}

/**
 * Update the active server's connection config.
 * Used by gptme-cloud's Chat.tsx to inject Supabase session tokens.
 */
const updateConfig = (newConfig: Partial<ConnectionConfig>) => {
  const activeServer = getActiveServer();
  if (activeServer) {
    updateServer(activeServer.id, {
      ...(newConfig.baseUrl !== undefined && { baseUrl: newConfig.baseUrl }),
      ...(newConfig.authToken !== undefined && { authToken: newConfig.authToken }),
      ...(newConfig.useAuthToken !== undefined && { useAuthToken: newConfig.useAuthToken }),
      // Thread sseToken like the other connection fields so a caller rotating the
      // SSE token (e.g. after re-auth) invalidates the pooled client instead of
      // silently keeping the stale one.
      ...(newConfig.sseToken !== undefined && { sseToken: newConfig.sseToken }),
    });
  }
};

export function ApiProvider({
  children,
  queryClient,
}: {
  children: ReactNode;
  queryClient: QueryClient;
}) {
  const [isExchangingAuthCode, setIsExchangingAuthCode] = useState(needsAuthCodeExchange);
  const activeServerRef = useRef<ServerConfig | undefined>(getActiveServer());
  const isTauri = isTauriEnvironment();
  const {
    isLoading: isLoadingTauriStatus,
    managesLocalServer,
    serverStatus: tauriServerStatus,
  } = useTauriServerStatus();

  // Get client for any server from the shared pool
  const getClient = useCallback((serverId?: string): IApiClient => {
    if (serverId) {
      const client = getClientForServer(serverId);
      if (client) return client;
    }
    return getPrimaryClient();
  }, []);

  // Connect to API — tests connectivity of the active server
  const connect = useCallback(
    async (
      config?: Partial<ConnectionConfig>,
      serverId?: string,
      options?: { suppressErrorToast?: boolean; onTransientFailure?: () => void }
    ) => {
      stopAutoConnect();

      // Use the render snapshot that backs this provider by default. Callers that
      // mutate the active server and connect in the same tick pass its ID so we do
      // not target the previous render's server.
      const activeServer = serverId
        ? serverRegistry$.get().servers.find((server) => server.id === serverId)
        : activeServerRef.current;
      let client: IApiClient;
      if (activeServer) {
        const sidecarManaged = Boolean(activeServer.sidecarManaged);
        const ownCredential = hasOwnCredential(activeServer, tauriServerStatus?.port);
        // `switchServer` passes the entry's stored URL and token back in. For the
        // app's own server both may date from an earlier launch (another port, an
        // old token), so they are not the caller's choice and must not win over
        // the running sidecar. That holds for a marked entry and for an unmarked
        // default-port one without a credential of the user's own (the preset, or
        // an earlier build's entry), which the registry sync only reaches while
        // it is selected.
        const passedStoredSidecarValues =
          (sidecarManaged || (isDefaultLoopbackTarget(activeServer.baseUrl) && !ownCredential)) &&
          config?.baseUrl === activeServer.baseUrl &&
          (config?.authToken ?? null) === (activeServer.authToken ?? null);
        const callerBaseUrl = passedStoredSidecarValues ? undefined : config?.baseUrl;
        const callerAuthToken = passedStoredSidecarValues ? undefined : config?.authToken;

        // A caller URL on 5700 is not the app's server once the app had to leave
        // 5700: what holds it is someone else's, and must not get the app's token.
        const callerIsSidecar =
          callerBaseUrl !== undefined &&
          tauriServerStatus &&
          isTauriSidecarTarget(
            callerBaseUrl,
            tauriServerStatus.port,
            false,
            tauriServerStatus.port !== 5700
          );

        const updates: Partial<ServerConfig> = {
          ...(config?.baseUrl !== undefined && { baseUrl: config.baseUrl }),
          ...(config?.authToken !== undefined && { authToken: config.authToken }),
          ...(config?.useAuthToken !== undefined && { useAuthToken: config.useAuthToken }),
          // Thread sseToken the same way as the other connection fields: the auth-code
          // exchange returns it, and applying it here means the freshly built/cached
          // client gets the rotated token even when activeServer's render snapshot is stale.
          ...(config?.sseToken !== undefined && { sseToken: config.sseToken }),
        };

        // A manual click can race the effect that copies the Tauri-managed
        // sidecar's dynamic URL and token into the registry. Fold those values
        // into this atomic update so the fresh client below never probes the
        // sidecar unauthenticated or on the default port.
        if (
          managesLocalServer &&
          tauriServerStatus &&
          !tauriServerStatus.existing_server_detected &&
          isTauriSidecarTarget(
            activeServer.baseUrl,
            tauriServerStatus.port,
            sidecarManaged,
            ownCredential
          ) &&
          (callerBaseUrl === undefined || callerIsSidecar)
        ) {
          const sidecarUrl = `http://127.0.0.1:${tauriServerStatus.port}`;
          if (callerBaseUrl === undefined) {
            updates.baseUrl = sidecarUrl;
          }
          if (callerAuthToken === undefined && tauriServerStatus.auth_token) {
            updates.authToken = tauriServerStatus.auth_token;
            updates.useAuthToken = true;
          }
          // The entry now points at the app's own server: mark it, so the next
          // launch moves it along when the sidecar gets another port. Not when
          // the caller passed a token of their own.
          if (
            (updates.baseUrl ?? activeServer.baseUrl).replace(/\/+$/, '') === sidecarUrl &&
            (callerAuthToken === undefined || callerAuthToken === tauriServerStatus.auth_token)
          ) {
            updates.sidecarManaged = true;
          }
        }

        // Moving a sidecar-bound server to a different host without an explicit
        // credential: drop the stored token, otherwise the client falls back to
        // activeServer.authToken and sends the sidecar secret to that host.
        if (
          managesLocalServer &&
          tauriServerStatus &&
          !tauriServerStatus.existing_server_detected &&
          isTauriSidecarTarget(activeServer.baseUrl, tauriServerStatus.port, sidecarManaged) &&
          callerBaseUrl !== undefined &&
          !callerIsSidecar &&
          callerAuthToken === undefined &&
          activeServer.authToken
        ) {
          updates.authToken = null;
          updates.useAuthToken = false;
        }

        if (Object.keys(updates).length > 0) {
          updateServer(activeServer.id, updates);
        }

        // Legend State propagates the registry update to React asynchronously.
        // Build/cache the client from the same effective config now, rather than
        // re-reading a potentially stale registry snapshot and dropping the
        // managed sidecar token on this first request.
        client = getClientForServerConfig(activeServer.id, {
          baseUrl: updates.baseUrl !== undefined ? updates.baseUrl : activeServer.baseUrl,
          authToken: updates.authToken !== undefined ? updates.authToken : activeServer.authToken,
          useAuthToken:
            updates.useAuthToken !== undefined ? updates.useAuthToken : activeServer.useAuthToken,
          sseToken: updates.sseToken !== undefined ? updates.sseToken : activeServer.sseToken,
        });
      } else {
        client = getPrimaryClient();
      }

      if (client.isConnected$.get()) {
        console.log('[ApiContext] Already connected, skipping connection');
        return;
      }

      if (isConnecting$.get()) {
        console.log('[ApiContext] Already connecting, skipping connection');
        return;
      }

      console.log('[ApiContext] Connecting to API');
      isConnecting$.set(true);
      try {
        const connected = await client.checkConnection();
        console.log('[ApiContext] Connected:', connected);
        if (!connected) {
          // Build an informative error from the structured probe result
          const probe = client.lastConnectionResult$.get();
          if (probe && !probe.ok) {
            throw new Error(probe.message);
          }
          throw new Error('Failed to connect to API');
        }

        client.setConnected(true);

        await queryClient.invalidateQueries();

        toast.success('Connected to gptme server');
      } catch (error) {
        console.error('Failed to connect to API:', error);
        client.setConnected(false);

        const probe = client.lastConnectionResult$.get();
        let errorMessage = 'Could not connect to gptme instance.';
        if (probe && !probe.ok) {
          // Show the URL we tried, distinguish 401 from "server not running",
          // and explain CORS issues so users know what to fix.
          errorMessage += ` Tried ${probe.url}.`;
          if (probe.message === CLOUD_SIGN_IN_ENDED) {
            errorMessage = probe.message;
          } else if (probe.reason === 'http_error' && probe.status === 401) {
            errorMessage +=
              ' Server is running but rejected the request (401). Check the API key / auth token in settings.';
          } else if (probe.reason === 'http_error' && probe.status === 403) {
            errorMessage += ' Server returned 403 Forbidden — check auth token / permissions.';
          } else if (probe.reason === 'parse_error') {
            errorMessage += ` ${probe.message} — is this URL really a gptme server?`;
          } else {
            // Some reasons are whole sentences already.
            errorMessage += ` ${probe.message.replace(/\.$/, '')}.`;
          }
        } else if (error instanceof Error) {
          if (error.message.includes('NetworkError') || error.message.includes('CORS')) {
            errorMessage +=
              ' CORS issue detected - ensure the server has CORS enabled and is accepting requests from ' +
              window.location.origin;
          } else {
            errorMessage += ' Error: ' + error.message;
          }
        }
        if (options?.onTransientFailure && !isPermanentFailure(probe)) {
          options.onTransientFailure();
        } else if (!options?.suppressErrorToast) {
          toast.error(errorMessage);
        }
        throw error;
      } finally {
        isConnecting$.set(false);
      }
    },
    [managesLocalServer, queryClient, tauriServerStatus]
  );

  // Atomic server switch: changes the primary server with rollback on failure
  const switchServer = useCallback(
    async (serverId: string) => {
      const registry = serverRegistry$.get();
      const server = registry.servers.find((s: ServerConfig) => s.id === serverId);
      if (!server) throw new Error(`Server not found: ${serverId}`);

      if (serverId === registry.activeServerId) return;

      const previousActiveId = registry.activeServerId;

      // Ensure server is in connected list
      if (!registry.connectedServerIds.includes(serverId)) {
        connectServer(serverId);
      }

      setActiveServer(serverId);

      try {
        // Connect tests the new primary (pool creates/returns client for this server)
        await connect(
          {
            baseUrl: server.baseUrl,
            authToken: server.authToken,
            useAuthToken: server.useAuthToken,
          },
          serverId
        );
      } catch (error) {
        // Rollback: restore previous active server
        setActiveServer(previousActiveId);
        throw error;
      }
    },
    [connect]
  );

  // Auto-connect with retry logic
  const autoConnect = useCallback(
    async (isInitialAttempt: boolean = false, isManualRetry: boolean = false) => {
      const client = getPrimaryClient();
      const generation = ++autoConnectGeneration;

      if (client.isConnected$.get()) {
        console.log('[ApiContext] Already connected, stopping auto-connect');
        stopAutoConnect();
        return;
      }

      if (autoConnectAttempts >= MAX_AUTO_CONNECT_ATTEMPTS) {
        console.log('[ApiContext] Max auto-connect attempts reached, stopping');
        stopAutoConnect();
        if (!isInitialAttempt) {
          toast.error('Unable to connect to gptme server after multiple attempts');
        }
        return;
      }

      autoConnectAttempts++;
      isAutoConnecting$.set(true);

      console.log(
        `[ApiContext] Auto-connect attempt ${autoConnectAttempts}/${MAX_AUTO_CONNECT_ATTEMPTS}`
      );

      const check = client.checkConnection();
      const probe = { settled: check.catch(() => false), isManualRetry, generation };
      pendingAutoProbe = probe;
      // Clear our entry on every exit path, but only while it is still ours: a
      // newer attempt installs its own probe after bumping the generation, and
      // a stale return must never discard that one. This keeps the invariant
      // "pendingAutoProbe is null or an unresolved probe" explicit, so a manual
      // retry can never join a settled probe and silently do nothing.
      const clearPendingProbe = () => {
        if (pendingAutoProbe === probe) pendingAutoProbe = null;
      };

      try {
        const connected = await check;
        // A newer attempt may have started while this probe was in flight — a
        // credential change swaps in a fresh client and re-runs the effect. Bail
        // before touching shared state, or this stale attempt would clear the
        // newer attempt's retry timer and leave the active client disconnected.
        if (generation !== autoConnectGeneration) {
          clearPendingProbe();
          return;
        }
        clearPendingProbe();
        if (connected) {
          console.log('[ApiContext] Auto-connect successful');
          client.setConnected(true);
          stopAutoConnect();

          await queryClient.invalidateQueries();

          if (!isInitialAttempt || probe.isManualRetry) {
            toast.success('Connected to gptme server');
          }
          return;
        }
      } catch (error) {
        if (generation !== autoConnectGeneration) {
          clearPendingProbe();
          return;
        }
        clearPendingProbe();
        console.log(`[ApiContext] Auto-connect attempt ${autoConnectAttempts} failed:`, error);
      }

      // Same staleness check for the post-probe classification and retry below.
      if (generation !== autoConnectGeneration) {
        clearPendingProbe();
        return;
      }

      // CORS / Private Network Access failures don't recover by retrying within
      // the session. The user has a manual "Retry connection" button; spamming
      // 10 attempts just clutters the console with the same error.
      const lastResult = client.lastConnectionResult$.get();
      // Only a user-triggered retry needs immediate failure feedback. Keep the
      // scheduled retries silent, and report before classifying permanent errors
      // so every manual failure produces exactly one toast.
      if (probe.isManualRetry) {
        toast.error(probeFailureMessage(lastResult));
      }
      if (lastResult && !lastResult.ok && lastResult.reason === 'cors') {
        console.log('[ApiContext] CORS/PNA failure — stopping auto-connect (use manual reconnect)');
        stopAutoConnect();
        // A CORS failure ends the retries on every path, including the first
        // probe after page load or a server restart — silence here would leave
        // the UI dead with no explanation. Transient failures keep the
        // no-flash behaviour from #4028; this branch never runs for them.
        if (!probe.isManualRetry) {
          // This toast must carry the two facts the user needs: which URL was
          // refused and which origin the server has to allow.
          toast.error(
            // No server setting lifts a mixed-content block, so say what does; an
            // answer refused by CORS may come from a proxy, not gptme-server.
            lastResult.blocker
              ? lastResult.message
              : `Server blocked the connection (CORS) — check server config. Tried ${lastResult.url}. Allow requests from ${window.location.origin}.`
          );
        }
        return;
      }
      // A 401 means the server is up and asking for a token. Retrying the same
      // unauthenticated probe will never recover; the user has to paste it. A 403
      // won't recover by itself either.
      if (lastResult && !lastResult.ok && isPermanentFailure(lastResult)) {
        console.log('[ApiContext] Permanent failure — stopping auto-connect:', lastResult.message);
        stopAutoConnect();
        // The page asks for the token after a 401 on load; anything else needs a word.
        const promptsForToken = isInitialAttempt && lastResult.status === 401;
        if (!promptsForToken && !probe.isManualRetry) {
          toast.error(
            lastResult.status === 401
              ? lastResult.message ||
                  'Server is running but requires a bearer token. Paste it in settings.'
              : probeFailureMessage(lastResult)
          );
        }
        return;
      }

      // The last failed probe ends the loop immediately. A manual retry has
      // already reported its error; do not schedule a timer just to report it again.
      if (autoConnectAttempts >= MAX_AUTO_CONNECT_ATTEMPTS) {
        stopAutoConnect();
        if (!isInitialAttempt && !probe.isManualRetry) {
          toast.error('Unable to connect to gptme server after multiple attempts');
        }
        return;
      }

      const delay = INITIAL_RETRY_DELAY * Math.pow(2, autoConnectAttempts - 1);
      const maxDelay = 30000;
      const nextDelay = Math.min(delay, maxDelay);

      console.log(`[ApiContext] Scheduling next auto-connect attempt in ${nextDelay}ms`);

      autoConnectTimer = setTimeout(() => {
        autoConnect(false);
      }, nextDelay);
    },
    [queryClient]
  );

  const retryConnection = useCallback(async () => {
    // A probe from the live loop iteration is already on its way: join it and
    // ask it to report its outcome to the user. A probe left over from a
    // superseded iteration (generation mismatch) is never joined — awaiting it
    // would return with no probe and no feedback.
    const probe = pendingAutoProbe;
    if (probe && probe.generation === autoConnectGeneration) {
      probe.isManualRetry = true;
      await probe.settled;
      return;
    }
    // Once the automatic budget is spent or the loop is idle, check the
    // server directly instead.
    if (!isAutoConnecting$.get() || autoConnectAttempts >= MAX_AUTO_CONNECT_ATTEMPTS) {
      await connect();
      return;
    }
    // The loop is in its back-off: run the next attempt now instead of
    // cancelling the loop.
    if (autoConnectTimer) {
      clearTimeout(autoConnectTimer);
      autoConnectTimer = null;
    }
    await autoConnect(false, true);
  }, [autoConnect, connect]);

  const restartAutoConnect = useCallback(async () => {
    stopAutoConnect();
    // Not a manual retry: the server was just launched and may not accept
    // requests for several seconds. A failed first probe is an expected boot
    // state, so it must stay silent and let the loop keep retrying — the
    // exhausted budget reports the real failure.
    await autoConnect(false, false);
  }, [autoConnect]);

  // Handle auth code exchange on mount
  useEffect(() => {
    const handleAuthCodeExchange = async () => {
      const currentHash = window.location.hash.substring(1);
      if (!hasAuthCodeInHash(currentHash)) return;

      console.log('[ApiContext] Auth code detected, starting exchange...');
      setIsExchangingAuthCode(true);

      let config: ConnectionConfig;
      try {
        config = await processConnectionFromHash(currentHash);
      } catch (error) {
        console.error('[ApiContext] Auth code exchange failed:', error);
        const message =
          error instanceof Error
            ? error.message
            : 'Failed to authenticate. The link may have expired.';
        toast.error(message);
        // A stale or used link must not leave a connection that worked disconnected:
        // the connect effect skipped its run because of the hash.
        void restartAutoConnect();
        return;
      } finally {
        // The exchange is the only step the UI must block on: once the token is
        // registered, the chat shell can render while the connection probe runs
        // in the background (isConnecting$/isConnected$ drive the indicators).
        // Keeping the bootstrap gate up through connect() holds a blank
        // "signing in" screen for the full probe round-trips — or many seconds
        // against a waking instance.
        setIsExchangingAuthCode(false);
      }

      console.log('[ApiContext] Auth code exchange successful, connecting');
      try {
        // A cloud instance that just woke can take longer than the probe timeout,
        // and connect() cancelled the auto-connect loop, so nothing would retry.
        // The exchange made its server the active one in the same tick, but this
        // render still holds the previous one: name the server connect() must use.
        await connect(config, getActiveServer()?.id, {
          onTransientFailure: () => void restartAutoConnect(),
        });
      } catch {
        // connect() has reported it, or the loop above is retrying.
      }
    };

    void handleAuthCodeExchange();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      stopAutoConnect();
    };
  }, []);

  // Derive connectionConfig from the active server (single source of truth)
  const registry = use$(serverRegistry$);
  const activeServer = registry.servers.find((s) => s.id === registry.activeServerId);
  activeServerRef.current = activeServer;
  const connectionConfig: ConnectionConfig = activeServer
    ? {
        baseUrl: activeServer.baseUrl,
        authToken: activeServer.authToken,
        useAuthToken: activeServer.useAuthToken,
        sseToken: activeServer.sseToken,
      }
    : { baseUrl: DEFAULT_LOCAL_SERVER_URL, authToken: null, useAuthToken: false };

  const tauriServerBaseUrl = tauriServerStatus
    ? `http://127.0.0.1:${tauriServerStatus.port}`
    : null;
  const activeSidecarManaged = Boolean(activeServer?.sidecarManaged);
  const activeOwnCredential = hasOwnCredential(activeServer, tauriServerStatus?.port);
  const isActiveSidecarTarget = Boolean(
    tauriServerStatus &&
    isTauriSidecarTarget(
      connectionConfig.baseUrl,
      tauriServerStatus.port,
      activeSidecarManaged,
      activeOwnCredential
    )
  );
  const needsTauriServerUrlSync = Boolean(
    isTauri &&
    tauriServerBaseUrl &&
    activeServer &&
    isActiveSidecarTarget &&
    connectionConfig.baseUrl.replace(/\/+$/, '') !== tauriServerBaseUrl
  );

  useEffect(() => {
    if (!activeServer || !tauriServerStatus || !tauriServerBaseUrl) return;
    if (!isActiveSidecarTarget) return;
    if (!needsTauriServerUrlSync && !tauriServerStatus?.auth_token) return;

    const updates: Partial<ServerConfig> = {};
    if (needsTauriServerUrlSync) {
      // Marked, so another saved entry on this port does not block the move
      // (servers.ts) and the next launch moves it along again.
      updates.baseUrl = tauriServerBaseUrl;
      updates.sidecarManaged = true;
    }
    if (tauriServerStatus?.auth_token) {
      // Only inject the sidecar token when Tauri manages the server.  If an
      // independently-running server was detected on the same port, its own
      // credential is already configured and must not be overwritten.
      const tokenAlreadySet =
        activeServer.authToken === tauriServerStatus.auth_token && activeServer.useAuthToken;
      if (!tokenAlreadySet && !tauriServerStatus.existing_server_detected) {
        updates.authToken = tauriServerStatus.auth_token;
        updates.useAuthToken = true;
      }
      // The entry holds the app's token now: without the mark, a later launch
      // that finds the port taken would leave it behind on the old port. Always
      // sent with the token, because `updateServer` drops the mark when the
      // token changes without it (a token pasted in by hand).
      if (
        (!activeServer.sidecarManaged || updates.authToken !== undefined) &&
        !tauriServerStatus.existing_server_detected
      ) {
        updates.sidecarManaged = true;
      }
    }
    if (Object.keys(updates).length === 0) return;
    updateServer(activeServer.id, updates);
  }, [
    isActiveSidecarTarget,
    activeServer,
    connectionConfig.baseUrl,
    needsTauriServerUrlSync,
    tauriServerBaseUrl,
    tauriServerStatus,
    tauriServerStatus?.auth_token,
    tauriServerStatus?.existing_server_detected,
  ]);

  // The entries the app points at its own server follow it even while another
  // server is selected. Otherwise Local keeps last launch's port and token, the
  // selector's probe of them fails, and the click never reaches `switchServer`.
  useEffect(() => {
    if (!tauriServerStatus || !tauriServerBaseUrl || !tauriServerStatus.auth_token) return;
    if (tauriServerStatus.existing_server_detected) return;
    for (const server of registry.servers) {
      if (!server.sidecarManaged || server.id === registry.activeServerId) continue;
      if (!/^http:\/\/127\.0\.0\.1:\d+$/.test(server.baseUrl.replace(/\/+$/, ''))) continue;
      if (
        server.baseUrl.replace(/\/+$/, '') === tauriServerBaseUrl &&
        server.authToken === tauriServerStatus.auth_token &&
        server.useAuthToken
      ) {
        continue;
      }
      updateServer(server.id, {
        baseUrl: tauriServerBaseUrl,
        authToken: tauriServerStatus.auth_token,
        useAuthToken: true,
        sidecarManaged: true,
      });
    }
  }, [
    registry.servers,
    registry.activeServerId,
    tauriServerBaseUrl,
    tauriServerStatus,
    tauriServerStatus?.auth_token,
    tauriServerStatus?.existing_server_detected,
  ]);

  // An entry on 5700 with a token and no mark is either the user's own server or
  // the app's token from a build that did not mark it, and the two look alike.
  // The app's token rotates every launch, so what holds 5700 now refuses it; the
  // user's own token is accepted by their server. Ask it once, and mark the
  // entry unless the token is accepted, so the app's server is followed.
  //
  // Only the selected entry is asked, at the URL the user saved: that is where
  // the app is about to send its token anyway, so the probe discloses nothing
  // new. An unselected entry is asked once the user selects it. A user's own
  // token that what holds 5700 refuses or cannot be asked cannot be told from
  // the app's old token; the entry is unusable with it for now, so it follows
  // the app's server. Without an answer the URL and token are kept in a copy.
  // Once the app has an entry, any other one is the user's and is not asked.
  const probedUnmarkedRef = useRef(new Set<string>());
  useEffect(() => {
    if (!tauriServerStatus || tauriServerStatus.existing_server_detected) return;
    if (!tauriServerStatus.auth_token || tauriServerStatus.port === 5700) return;
    const server = activeServer;
    if (!server?.authToken || server.sidecarManaged || !isDefaultLoopbackTarget(server.baseUrl)) {
      return;
    }
    if (registry.servers.some((s) => s.sidecarManaged)) return;
    const probedUrl = server.baseUrl.replace(/\/+$/, '');
    const key = `${server.id}:${server.authToken}:${probedUrl}:${tauriServerStatus.port}`;
    if (probedUnmarkedRef.current.has(key)) return;
    probedUnmarkedRef.current.add(key);
    const { id, authToken } = server;
    // Re-read: the entry may have been edited while the request was out. A
    // refusal only says something about the URL and token that were asked.
    const markIfUnchanged = (keepCopy = false) => {
      const servers = serverRegistry$.get().servers;
      // A different probe may have established app ownership while this one waited.
      if (servers.some((s) => s.sidecarManaged)) return;
      const current = servers.find((s) => s.id === id);
      if (
        current?.authToken === authToken &&
        current.baseUrl.replace(/\/+$/, '') === probedUrl &&
        !current.sidecarManaged
      ) {
        const appId = keepCopy ? keepServerCopy(id) : id;
        if (appId) updateServer(appId, { sidecarManaged: true });
      }
    };
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 3000);
    void fetch(`${probedUrl}/api/v2/conversations?limit=1`, {
      headers: { Authorization: `Bearer ${authToken}` },
      signal: controller.signal,
    })
      .finally(() => clearTimeout(timer))
      .then((response) => {
        if (response.status === 401 || response.status === 403) markIfUnchanged();
      })
      .catch((error: unknown) => {
        // Too slow says nothing about the token (a server that is starting up).
        if (error instanceof DOMException && error.name === 'AbortError') return;
        // Not readable from here: nothing answered, or what holds 5700 refuses
        // the preflight the webview sends first. That is a program that is not a
        // gptme server, or the user's own server without this origin in its CORS
        // list. The app cannot use it now, so the entry follows the app's own
        // server, but the token may be good: keep it.
        markIfUnchanged(true);
      });
  }, [activeServer, registry.servers, tauriServerStatus]);

  const shouldSkipInitialMobileAutoConnect =
    isTauri && managesLocalServer === false && isDefaultLoopbackTarget(connectionConfig.baseUrl);
  const shouldSkipHostedLoopbackAutoConnectOnFirstLoad = shouldSkipHostedLoopbackAutoConnect(
    connectionConfig.baseUrl,
    window.location.origin,
    isTauri
  );

  // Primary client from pool (re-resolved each render to pick up changes)
  const api = getPrimaryClient();

  // Attempt initial connection (skip if auth code exchange is happening)
  useEffect(() => {
    // The target changed. The previous client's pending retry, in-flight probe
    // and spent attempts do not apply to it, even if no new loop starts below.
    stopAutoConnect();

    const currentHash = window.location.hash.substring(1);
    if (hasAuthCodeInHash(currentHash)) return;
    if (isTauri && isLoadingTauriStatus) return;
    if (needsTauriServerUrlSync) return;
    if (shouldSkipInitialMobileAutoConnect) return;
    if (shouldSkipHostedLoopbackAutoConnectOnFirstLoad) return;

    console.log('[ApiContext] Attempting initial connection');
    void autoConnect(true);
  }, [
    activeServer?.id,
    autoConnect,
    connectionConfig.baseUrl,
    // A credential change swaps in a fresh, not-yet-connected client (the pool
    // keys clients on the auth header) — e.g. gptme.ai refreshing its session
    // token hourly. Probe it right away instead of leaving it disconnected until
    // something else happens to call connect().
    connectionConfig.authToken,
    connectionConfig.useAuthToken,
    connectionConfig.sseToken,
    isLoadingTauriStatus,
    isTauri,
    needsTauriServerUrlSync,
    shouldSkipHostedLoopbackAutoConnectOnFirstLoad,
    shouldSkipInitialMobileAutoConnect,
  ]);

  return (
    <ApiContext.Provider
      value={{
        api,
        getClient,
        isConnecting$,
        isConnected$: api.isConnected$,
        isAutoConnecting$,
        isExchangingAuthCode,
        autoConnectSkipped:
          shouldSkipInitialMobileAutoConnect || shouldSkipHostedLoopbackAutoConnectOnFirstLoad,
        connectionConfig,
        updateConfig,
        connect,
        switchServer,
        stopAutoConnect,
        retryConnection,
        restartAutoConnect,
      }}
    >
      {children}
    </ApiContext.Provider>
  );
}

export function useApi() {
  const context = useContext(ApiContext);
  if (!context) {
    throw new Error('useApi must be used within an ApiProvider');
  }
  return context;
}
