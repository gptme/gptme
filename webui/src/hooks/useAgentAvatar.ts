import { useCallback, useEffect, useState } from 'react';
import { withLocalAddressSpace } from '@/utils/addressSpace';

export interface AgentAvatarServer {
  baseUrl: string;
  authToken?: string | null;
  useAuthToken?: boolean;
  authHeader?: string | null;
}

export interface UseAgentAvatarResult {
  src: string | null;
  isLoading: boolean;
  error: boolean;
  onError: () => void;
}

interface CacheEntry {
  url: string;
  authHeader: string | null;
  refCount: number;
  status: 'loading' | 'ready' | 'error';
  blobUrl: string | null;
  controller: AbortController | null;
  subscribers: Set<() => void>;
}

interface AvatarSnapshot {
  key: string | null;
  status: 'idle' | 'loading' | 'ready' | 'error';
  blobUrl: string | null;
}

const avatarCache = new Map<string, CacheEntry>();

function resolveAuthHeader(server?: AgentAvatarServer | null): string | null {
  if (!server) return null;
  if (server.authHeader !== undefined) return server.authHeader;
  return server.useAuthToken && server.authToken ? `Bearer ${server.authToken}` : null;
}

function buildAvatarUrl(baseUrl: string, path: string): string {
  const normalizedBaseUrl = baseUrl.replace(/\/+$/, '');
  return `${normalizedBaseUrl}/api/v2/agents/avatar?path=${encodeURIComponent(path)}`;
}

function getSnapshot(cacheKey: string | null): AvatarSnapshot {
  if (!cacheKey) {
    return { key: null, status: 'idle', blobUrl: null };
  }
  const entry = avatarCache.get(cacheKey);
  if (!entry) {
    return { key: cacheKey, status: 'loading', blobUrl: null };
  }
  return {
    key: cacheKey,
    status: entry.status,
    blobUrl: entry.blobUrl,
  };
}

function notifySubscribers(entry: CacheEntry): void {
  for (const subscriber of entry.subscribers) {
    subscriber();
  }
}

async function fetchAvatarEntry(key: string, entry: CacheEntry): Promise<void> {
  const signal = entry.controller?.signal;
  try {
    const headers = entry.authHeader ? { Authorization: entry.authHeader } : undefined;
    const response = await fetch(
      entry.url,
      withLocalAddressSpace(entry.url, {
        headers,
        signal,
      })
    );
    if (!response.ok) {
      throw new Error(`Failed to fetch agent avatar: HTTP ${response.status}`);
    }
    const blob = await response.blob();
    if (signal?.aborted || entry.refCount <= 0 || avatarCache.get(key) !== entry) {
      return;
    }
    entry.blobUrl = URL.createObjectURL(blob);
    entry.status = 'ready';
    entry.controller = null;
  } catch {
    if (signal?.aborted || entry.refCount <= 0 || avatarCache.get(key) !== entry) {
      return;
    }
    entry.status = 'error';
    entry.controller = null;
  }
  notifySubscribers(entry);
}

/** Test-only: clear the module-scoped avatar cache and revoke cached blob URLs. */
export function clearAgentAvatarCacheForTests(): void {
  for (const entry of avatarCache.values()) {
    entry.controller?.abort();
    if (entry.blobUrl) {
      URL.revokeObjectURL(entry.blobUrl);
    }
  }
  avatarCache.clear();
}

/**
 * Fetch an agent avatar with the server's bearer auth header and expose it as
 * an object URL, caching across concurrent consumers and revoking on unmount.
 */
export function useAgentAvatar(
  server: AgentAvatarServer | null | undefined,
  path: string | null | undefined,
  enabled = true
): UseAgentAvatarResult {
  const normalizedBaseUrl = server?.baseUrl ? server.baseUrl.replace(/\/+$/, '') : '';
  const authHeader = resolveAuthHeader(server);
  const canFetch =
    enabled &&
    Boolean(normalizedBaseUrl) &&
    !normalizedBaseUrl.startsWith('demo://') &&
    Boolean(path);
  const avatarUrl = canFetch && path ? buildAvatarUrl(normalizedBaseUrl, path) : null;
  const cacheKey = avatarUrl ? JSON.stringify([avatarUrl, authHeader ?? '']) : null;

  const [snapshot, setSnapshot] = useState<AvatarSnapshot>(() => getSnapshot(cacheKey));

  useEffect(() => {
    if (!cacheKey || !avatarUrl) {
      setSnapshot({ key: null, status: 'idle', blobUrl: null });
      return;
    }

    let entry = avatarCache.get(cacheKey);
    const shouldFetch = !entry;
    if (!entry) {
      entry = {
        url: avatarUrl,
        authHeader,
        refCount: 0,
        status: 'loading',
        blobUrl: null,
        controller: new AbortController(),
        subscribers: new Set(),
      };
      avatarCache.set(cacheKey, entry);
    }

    const sync = () => {
      setSnapshot(getSnapshot(cacheKey));
    };
    entry.refCount += 1;
    entry.subscribers.add(sync);

    if (shouldFetch) {
      void fetchAvatarEntry(cacheKey, entry);
    }
    sync();

    return () => {
      entry.subscribers.delete(sync);
      entry.refCount -= 1;
      if (entry.refCount <= 0) {
        entry.controller?.abort();
        entry.controller = null;
        if (entry.blobUrl) {
          URL.revokeObjectURL(entry.blobUrl);
          entry.blobUrl = null;
        }
        if (avatarCache.get(cacheKey) === entry) {
          avatarCache.delete(cacheKey);
        }
      }
    };
  }, [cacheKey, avatarUrl, authHeader]);

  const onError = useCallback(() => {
    if (!cacheKey) return;
    const entry = avatarCache.get(cacheKey);
    if (!entry) return;
    if (entry.blobUrl) {
      URL.revokeObjectURL(entry.blobUrl);
      entry.blobUrl = null;
    }
    entry.status = 'error';
    notifySubscribers(entry);
  }, [cacheKey]);

  const effective = snapshot.key === cacheKey ? snapshot : getSnapshot(cacheKey);

  return {
    src: effective.status === 'ready' ? effective.blobUrl : null,
    isLoading: effective.status === 'loading',
    error: effective.status === 'error',
    onError,
  };
}
