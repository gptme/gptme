import { useEffect, useState } from 'react';
import type { IApiClient } from '@/utils/api';
import { withLocalAddressSpace } from '@/utils/addressSpace';

/** The part of an API client needed to fetch an avatar. */
export type AgentAvatarClient = Pick<IApiClient, 'baseUrl' | 'authHeader'>;

/** How long an unused blob URL is kept, so navigating between views reuses it. */
export const AVATAR_RELEASE_DELAY_MS = 30_000;

interface CacheEntry {
  promise: Promise<string>;
  url: string | null;
  refs: number;
  releaseTimer?: ReturnType<typeof setTimeout>;
}

const cache = new Map<string, CacheEntry>();

export function agentAvatarUrl(baseUrl: string, path: string): string {
  return `${baseUrl.replace(/\/+$/, '')}/api/v2/agents/avatar?path=${encodeURIComponent(path)}`;
}

/**
 * Fetch an agent avatar with the client's bearer token.
 *
 * A plain `<img src>` can't send an `Authorization` header, so on any server
 * that requires auth (e.g. gptme.ai instances behind the fleet proxy) the
 * avatar would 401. Fetch it like any other API call and hand the browser a
 * blob URL instead. Never put the token in the query string.
 */
async function fetchAvatarBlobUrl(
  baseUrl: string,
  authHeader: string | null,
  path: string
): Promise<string> {
  const url = agentAvatarUrl(baseUrl, path);
  const response = await fetch(
    url,
    withLocalAddressSpace(url, {
      headers: authHeader ? { Authorization: authHeader } : undefined,
    })
  );
  if (!response.ok) {
    throw new Error(`Failed to load agent avatar: HTTP ${response.status}`);
  }
  return URL.createObjectURL(await response.blob());
}

function acquire(key: string, load: () => Promise<string>): CacheEntry {
  let entry = cache.get(key);
  if (!entry) {
    const created: CacheEntry = { promise: load(), url: null, refs: 0 };
    created.promise.then(
      (url) => {
        created.url = url;
      },
      () => {
        // Don't cache failures: the next mount (or a refreshed token) retries.
        if (cache.get(key) === created) cache.delete(key);
      }
    );
    cache.set(key, created);
    entry = created;
  }
  if (entry.releaseTimer !== undefined) {
    clearTimeout(entry.releaseTimer);
    entry.releaseTimer = undefined;
  }
  entry.refs += 1;
  return entry;
}

function release(key: string, entry: CacheEntry): void {
  entry.refs -= 1;
  if (entry.refs > 0) return;
  entry.releaseTimer = setTimeout(() => {
    if (entry.refs > 0) return;
    if (cache.get(key) === entry) cache.delete(key);
    entry.promise.then(
      (url) => URL.revokeObjectURL(url),
      () => {}
    );
  }, AVATAR_RELEASE_DELAY_MS);
}

/** Test helper: drop every cached avatar and revoke its blob URL. */
export function clearAgentAvatarCache(): void {
  for (const entry of cache.values()) {
    if (entry.releaseTimer !== undefined) clearTimeout(entry.releaseTimer);
    if (entry.url) URL.revokeObjectURL(entry.url);
  }
  cache.clear();
}

export interface AgentAvatarState {
  /** Blob URL to render, or null while loading, disabled or failed. */
  src: string | null;
  /** True when the avatar request failed; render a fallback. */
  failed: boolean;
}

/**
 * Load an agent's avatar through the authenticated API client.
 *
 * Blob URLs are shared between every component showing the same avatar and
 * revoked once none of them has used it for {@link AVATAR_RELEASE_DELAY_MS}.
 * Pass a null client or path to skip loading (e.g. the agent has no avatar).
 */
export function useAgentAvatar(
  client: AgentAvatarClient | null | undefined,
  path: string | null | undefined
): AgentAvatarState {
  const baseUrl = client?.baseUrl || null;
  const authHeader = client?.authHeader ?? null;
  // The credential is part of the key: a request (or image) obtained with one
  // token is never handed to a component holding another, so a token that
  // arrives while an unauthenticated request is still in flight gets its own.
  const key =
    baseUrl && path ? JSON.stringify([baseUrl.replace(/\/+$/, ''), authHeader, path]) : null;
  const [state, setState] = useState<AgentAvatarState & { key: string | null }>(() => ({
    key,
    src: (key && cache.get(key)?.url) || null,
    failed: false,
  }));

  useEffect(() => {
    if (!key || !baseUrl || !path) {
      setState({ key, src: null, failed: false });
      return;
    }
    let active = true;
    const entry = acquire(key, () => fetchAvatarBlobUrl(baseUrl, authHeader, path));
    setState({ key, src: entry.url, failed: false });
    entry.promise.then(
      (url) => {
        if (active) setState({ key, src: url, failed: false });
      },
      () => {
        if (active) setState({ key, src: null, failed: true });
      }
    );
    return () => {
      active = false;
      release(key, entry);
    };
  }, [key, baseUrl, authHeader, path]);

  if (state.key !== key) {
    return { src: (key && cache.get(key)?.url) || null, failed: false };
  }
  return { src: state.src, failed: state.failed };
}
