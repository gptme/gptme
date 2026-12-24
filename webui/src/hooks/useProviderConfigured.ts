import { useEffect, useState } from 'react';
import { use$ } from '@legendapp/state/react';
import { useApi } from '@/contexts/ApiContext';
import { serverRegistry$ } from '@/stores/servers';
import { setupWizard$ } from '@/stores/setupWizard';
import { fetchProviderConfigured } from '@/utils/providerStatus';

/**
 * Whether the active server has an LLM provider.
 *
 * `null` until known, or when the server cannot say (older server, request
 * failed, not connected, or `serverId` names another server): callers must treat only `false` as "no provider".
 * Re-checked when the setup wizard changes provider status.
 */
export function useProviderConfigured(serverId?: string): boolean | null {
  const { api, isConnected$, connectionConfig } = useApi();
  const activeServerId = use$(serverRegistry$.activeServerId);
  const isConnected = use$(isConnected$) && (!serverId || serverId === activeServerId);
  const providerStatusVersion = use$(setupWizard$.providerStatusVersion);
  const [result, setResult] = useState<{ key: string; configured: boolean } | null>(null);
  const key = `${connectionConfig.baseUrl}\u0000${api.authHeader ?? ''}\u0000${providerStatusVersion}`;

  useEffect(() => {
    if (!isConnected) return;
    const controller = new AbortController();
    fetchProviderConfigured(connectionConfig.baseUrl, api.authHeader, controller.signal)
      .then((configured) => setResult({ key, configured }))
      .catch((error) => {
        if (!(error instanceof Error && error.name === 'AbortError')) setResult(null);
      });
    return () => controller.abort();
  }, [api.authHeader, connectionConfig.baseUrl, isConnected, key]);

  // A result for another server, account or provider-status version is not ours.
  return isConnected && result?.key === key ? result.configured : null;
}
