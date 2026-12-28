import { useCallback, useEffect, useRef } from 'react';
import { use$ } from '@legendapp/state/react';
import { useApi } from '@/contexts/ApiContext';
import { providerHealth$ } from '@/stores/providerHealth';
import type { ProviderHealthResponse } from '@/stores/providerHealth';
import { setupWizard$ } from '@/stores/setupWizard';
import { isDemoMode } from '@/utils/connectionConfig';
import { formatUnknownError } from '@/utils/errors';

export const POLL_INTERVAL_MS = 30_000;

// The request whose answer counts. Shared by all users of the hook, like providerHealth$.
let latestRequest: { force: boolean; target: string } | null = null;

/**
 * Fetch provider health from the server and share state via the global
 * providerHealth$ observable. When `poll` is true, re-fetches every 30s
 * while the calling component is mounted. Saving a key or finishing setup
 * re-fetches at once.
 */
export function useProviderHealth(poll = false) {
  const { api, isConnected$ } = useApi();
  const isConnected = use$(isConnected$);
  const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const demoMode = isDemoMode();
  const providerStatusVersion = use$(setupWizard$.providerStatusVersion);
  const previousProviderStatusVersion = useRef(providerStatusVersion);

  const fetchHealth = useCallback(
    async (force = false) => {
      if (demoMode) {
        latestRequest = null;
        providerHealth$.data.set({ providers: {} });
        providerHealth$.isLoading.set(false);
        providerHealth$.error.set(null);
        return;
      }
      const target = `${api.baseUrl} ${api.authHeader ?? ''}`;
      // The server may answer a plain request from its cache, so it must not replace a
      // forced one that is still on its way.
      if (!force && latestRequest?.force && latestRequest.target === target) return;
      const request = { force, target };
      latestRequest = request;
      providerHealth$.isLoading.set(true);
      providerHealth$.error.set(null);
      try {
        const headers: Record<string, string> = {};
        if (api.authHeader) headers.Authorization = api.authHeader;
        const suffix = force ? '?force=1' : '';
        const response = await fetch(`${api.baseUrl}/api/v2/providers/health${suffix}`, {
          headers,
        });
        if (latestRequest !== request) return;
        if (response.status === 404) {
          // Older gptme-server versions don't expose /api/v2/providers/health.
          // Treat as "no provider health data" rather than an error so the UI
          // degrades gracefully instead of surfacing a background 404.
          providerHealth$.data.set({ providers: {} });
          return;
        }
        if (!response.ok) {
          let detail = response.statusText;
          try {
            const body: unknown = await response.json();
            detail = formatUnknownError(body, detail);
          } catch {
            // Body is not JSON; keep statusText.
          }
          const suffix = detail ? `: ${detail}` : ` (${response.status})`;
          throw new Error(`Failed to fetch provider health${suffix}`);
        }
        const data = (await response.json()) as ProviderHealthResponse;
        if (latestRequest !== request) return;
        providerHealth$.data.set(data);
      } catch (err) {
        if (latestRequest !== request) return;
        providerHealth$.error.set(formatUnknownError(err, 'Failed to fetch provider health'));
      } finally {
        if (latestRequest === request) {
          latestRequest = null;
          providerHealth$.isLoading.set(false);
        }
      }
    },
    [api.authHeader, api.baseUrl, demoMode]
  );

  useEffect(() => {
    // Don't make requests until connected — avoids LNA/CORS errors on hosted
    // pages (e.g. chat.gptme.org) that would try http://127.0.0.1:5700 before
    // any server is confirmed reachable.
    if (!demoMode && !isConnected) {
      providerHealth$.isLoading.set(false);
      return;
    }
    void fetchHealth();
    if (!demoMode && poll) {
      intervalRef.current = setInterval(() => void fetchHealth(), POLL_INTERVAL_MS);
    }
    return () => {
      if (intervalRef.current) {
        clearInterval(intervalRef.current);
        intervalRef.current = null;
      }
    };
  }, [demoMode, fetchHealth, isConnected, poll]);

  useEffect(() => {
    if (previousProviderStatusVersion.current === providerStatusVersion) return;
    previousProviderStatusVersion.current = providerStatusVersion;
    // Forced: the server's cached result is from before the change.
    if (isConnected && !demoMode) void fetchHealth(true);
  }, [demoMode, fetchHealth, isConnected, providerStatusVersion]);

  const data = use$(providerHealth$.data);
  const isLoading = use$(providerHealth$.isLoading);
  const error = use$(providerHealth$.error);

  return { data, isLoading, error, refresh: fetchHealth };
}
