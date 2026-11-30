import { useCallback, useEffect, useMemo, useRef } from 'react';
import { isCancelledError, useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { use$ } from '@legendapp/state/react';
import { useApi } from '@/contexts/ApiContext';
import { setupWizard$ } from '@/stores/setupWizard';
import { buildModelsFetchError } from '@/utils/modelsError';
import { isDemoMode } from '@/utils/connectionConfig';
import { formatUnknownError } from '@/utils/errors';

export interface ModelInfo {
  id: string;
  provider: string;
  model: string;
  context: number;
  max_output?: number | null;
  deprecated?: boolean;
  supports_streaming: boolean;
  supports_vision: boolean;
  supports_reasoning: boolean;
  reasoning_effort_levels?: string[];
  price_input?: number | null;
  price_output?: number | null;
}

export interface ModelsResponse {
  models: ModelInfo[];
  default: string | null;
  recommended: string[];
  favorites?: string[];
}

const EMPTY_MODELS: ModelInfo[] = [];
const EMPTY_IDS: string[] = [];

export function useModels() {
  const { api, isConnected$ } = useApi();
  const { baseUrl, authHeader } = api;
  const isConnected = use$(isConnected$);
  // Setup can restart the same server without changing its URL, token or
  // connected flag. Refresh the catalog/default alongside provider status.
  const providerStatusVersion = use$(setupWizard$.providerStatusVersion);
  const queryClient = useQueryClient();
  // All mounted pickers share one catalog, scoped to the server and credentials.
  // Read mutations from this cache too: a second consumer may save before React
  // has rendered the first consumer's optimistic update.
  const queryKey = useMemo(() => ['models', baseUrl, authHeader] as const, [baseUrl, authHeader]);
  const enabled = isConnected && !isDemoMode();
  const previousProviderStatusVersion = useRef(providerStatusVersion);
  useEffect(() => {
    if (previousProviderStatusVersion.current === providerStatusVersion) return;
    previousProviderStatusVersion.current = providerStatusVersion;
    // Setup refreshes this server's catalog, not its identity. Keep pending
    // preference mutations and every consumer on the same cache and write queue.
    void queryClient
      .cancelQueries({ queryKey, exact: true }, { revert: false })
      .then(() =>
        queryClient.invalidateQueries({ queryKey, exact: true }, { cancelRefetch: false })
      );
  }, [providerStatusVersion, queryClient, queryKey]);

  const authedHeaders = useCallback(() => {
    const headers: Record<string, string> = { 'Content-Type': 'application/json' };
    if (authHeader) headers.Authorization = authHeader;
    return headers;
  }, [authHeader]);

  const { data, isLoading, error, refetch } = useQuery<ModelsResponse>({
    queryKey,
    enabled,
    queryFn: async ({ signal }) => {
      const response = await fetch(`${baseUrl}/api/v2/models`, {
        headers: authedHeaders(),
        signal,
      });
      if (!response.ok) throw await buildModelsFetchError(response);
      return response.json();
    },
    retry: false,
    // Re-activating a cached server must refresh externally changed preferences.
    staleTime: 0,
  });

  // Setup can replace a read while a preference write is waiting on it. Follow
  // the replacement instead of deriving a write from the pre-refresh snapshot.
  const settleCatalog = async () => {
    for (;;) {
      try {
        await queryClient.fetchQuery<ModelsResponse>({
          queryKey,
          staleTime: queryClient.getQueryState(queryKey)?.fetchStatus === 'fetching' ? 0 : Infinity,
        });
        if (queryClient.getQueryState(queryKey)?.fetchStatus !== 'fetching') return;
      } catch (err) {
        if (!isCancelledError(err)) throw err;
      }
    }
  };

  // Persist the favorites list. Optimistically updates shared state and reverts on failure.
  const favoritesMutation = useMutation({
    // Detach queued writes on an account/server switch so React Query cannot
    // replace their mutation function with the new owner's credentials/cache.
    mutationKey: [...queryKey, 'favorites'],
    // Serialize writes from every consumer so rapid toggles cannot send competing
    // replacement lists or roll back a newer successful save.
    scope: { id: JSON.stringify(queryKey) },
    mutationFn: async (change: { next: string[] } | { modelId: string }): Promise<boolean> => {
      // Join any activation/Settings refresh before deriving a replacement list.
      // Cancelling it would discard newer favorites and default-model settings.
      try {
        await settleCatalog();
      } catch (err) {
        console.error('Failed to refresh models before saving favorites:', err);
        return false;
      }
      const prev = queryClient.getQueryData<ModelsResponse>(queryKey)?.favorites || [];
      const next =
        'next' in change
          ? change.next
          : prev.includes(change.modelId)
            ? prev.filter((id) => id !== change.modelId)
            : [...prev, change.modelId];
      const applyFavorites = (favorites: string[]) => {
        queryClient.setQueryData<ModelsResponse>(queryKey, (current) =>
          current ? { ...current, favorites } : current
        );
      };
      applyFavorites(next);
      try {
        const response = await fetch(`${baseUrl}/api/v2/user/favorites`, {
          method: 'POST',
          headers: authedHeaders(),
          body: JSON.stringify({ favorites: next }),
        });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const saved = (await response.json()) as { favorites?: string[] };
        // A read started during the POST can still contain the old favorites.
        // Let it finish (preserving other refreshed settings), then publish the
        // confirmed write. A failed refresh must not undo a successful POST.
        try {
          await settleCatalog();
        } catch (err) {
          console.error('Failed to refresh models after saving favorites:', err);
        }
        applyFavorites(saved.favorites ?? next);
        return true;
      } catch (err) {
        console.error('Failed to save favorites:', err);
        applyFavorites(prev);
        return false;
      }
    },
  });
  const saveFavorites = (next: string[]) => favoritesMutation.mutateAsync({ next });
  const toggleFavorite = (modelId: string) => favoritesMutation.mutateAsync({ modelId });

  // Persist the default model for new chats. Returns whether a server restart is required.
  // Shares the favorites scope so saves from every consumer run one at a time: a
  // delayed confirmation for an earlier save cannot publish after a later one.
  const defaultModelMutation = useMutation({
    mutationKey: [...queryKey, 'default-model'],
    scope: { id: JSON.stringify(queryKey) },
    // The mutation publishes the confirmed value into the models cache itself.
    // The app-wide onSuccess would refetch /api/v2/models right after, and a
    // restart-required save is not yet visible to the running server: that read
    // reports the old default and would overwrite the model just saved.
    onSuccess: () => {},
    mutationFn: async (modelId: string): Promise<{ ok: boolean; restartRequired: boolean }> => {
      try {
        const response = await fetch(`${baseUrl}/api/v2/user/default-model`, {
          method: 'POST',
          headers: authedHeaders(),
          body: JSON.stringify({ model: modelId }),
        });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const saved = (await response.json()) as { restart_required?: boolean };
        // Preserve the initial/setup catalog and refreshed favorites. Joining the
        // read before publishing also prevents its old default overwriting this save.
        try {
          await settleCatalog();
        } catch (err) {
          // The preference POST succeeded even if the independent catalog failed.
          console.error('Failed to refresh models after saving default:', err);
        }
        let confirmedDefault: string | null = modelId;
        // A changed cached value might come from a read older than this save, or
        // from a newer Settings save. Read after the POST to distinguish them.
        // When restart is required the running server still reports the old model.
        if (!saved.restart_required) {
          try {
            const latest = await fetch(`${baseUrl}/api/v2/models`, { headers: authedHeaders() });
            if (!latest.ok) throw await buildModelsFetchError(latest);
            confirmedDefault = ((await latest.json()) as ModelsResponse).default;
          } catch (err) {
            console.error('Failed to confirm default model after saving:', err);
          }
        }
        queryClient.setQueryData<ModelsResponse>(queryKey, (current) => ({
          models: EMPTY_MODELS,
          recommended: EMPTY_IDS,
          ...current,
          default: confirmedDefault,
        }));
        return { ok: true, restartRequired: !!saved.restart_required };
      } catch (err) {
        console.error('Failed to save default model:', err);
        return { ok: false, restartRequired: false };
      }
    },
  });
  const saveDefaultModel = (modelId: string) => defaultModelMutation.mutateAsync(modelId);

  const models = data?.models || EMPTY_MODELS;
  return {
    models,
    availableModels: models.map((model) => model.id),
    defaultModel: data?.default || null,
    isLoading: enabled && isLoading,
    error: error ? formatUnknownError(error, 'Failed to fetch models') : null,
    recommendedModels: data?.recommended || EMPTY_IDS,
    favorites: data?.favorites || EMPTY_IDS,
    saveFavorites,
    toggleFavorite,
    saveDefaultModel,
    refetch,
  };
}
