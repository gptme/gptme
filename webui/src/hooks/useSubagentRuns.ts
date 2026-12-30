import { useEffect, useRef } from 'react';
import { useQuery } from '@tanstack/react-query';
import { useApi } from '@/contexts/ApiContext';
import { conversationsCredentialsScope } from '@/hooks/useConversationsInfiniteQuery';
import type { ServerSubagentRun, SubagentListResponse } from '@/types/subagent';
import { withLocalAddressSpace } from '@/utils/addressSpace';
import { readApiError } from '@/utils/artifactsApi';

const POLL_MS = 3000;

interface Options {
  conversationId: string;
  branch?: string;
  /** Server that owns the conversation; defaults to the primary server. */
  serverId?: string;
  /** The parent is generating, so it may start or finish runs at any time. */
  isGenerating: boolean;
  enabled: boolean;
}

/** The server's view of a conversation's subagent runs, polled while work is in progress. */
export function useSubagentRuns({
  conversationId,
  branch,
  serverId,
  isGenerating,
  enabled,
}: Options) {
  const api = useApi().getClient(serverId);
  const credentials = conversationsCredentialsScope({
    baseUrl: api.baseUrl,
    useAuthToken: !!api.authHeader,
    authToken: api.authHeader?.replace(/^Bearer /, '') ?? null,
  });
  const query = useQuery({
    queryKey: ['subagent-runs', api.baseUrl, credentials, conversationId, branch],
    queryFn: async ({ signal }): Promise<ServerSubagentRun[]> => {
      const search = branch ? `?branch=${encodeURIComponent(branch)}` : '';
      const url = `${api.baseUrl}/api/v2/conversations/${encodeURIComponent(conversationId)}/subagents${search}`;
      const response = await fetch(
        url,
        withLocalAddressSpace(url, {
          headers: api.authHeader ? { Authorization: api.authHeader } : undefined,
          signal,
        })
      );
      if (!response.ok) throw new Error(await readApiError(response, 'Failed to load subagents'));
      return ((await response.json()) as SubagentListResponse).subagents;
    },
    enabled,
    // The panel unmounts with its tab and the app disables refetch on mount, so
    // reopening it would otherwise keep showing runs from before it was closed.
    refetchOnMount: 'always',
    retry: false,
    refetchInterval: ({ state }) =>
      isGenerating || state.data?.some((run) => run.status === 'running') ? POLL_MS : false,
  });

  // Polling stops with the turn; read once more so its last results are shown.
  const { refetch } = query;
  // Only on the turn ending: refetching on mount would cancel the mount fetch.
  const wasGenerating = useRef(isGenerating);
  useEffect(() => {
    const turnEnded = wasGenerating.current && !isGenerating;
    wasGenerating.current = isGenerating;
    if (enabled && turnEnded) void refetch();
  }, [enabled, isGenerating, refetch]);

  return query;
}
