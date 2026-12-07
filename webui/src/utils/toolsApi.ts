import type { ConversationToolsResponse } from '@/types/tool';
import { useApi } from '@/contexts/ApiContext';
import { serverRegistry$ } from '@/stores/servers';
import { use$ } from '@legendapp/state/react';
import { withLocalAddressSpace } from '@/utils/addressSpace';
import { useMemo } from 'react';

export function useToolsApi(conversationId: string, serverId?: string) {
  const { getClient } = useApi();
  const hasOwner = use$(
    () => !serverId || serverRegistry$.servers.get().some((server) => server.id === serverId)
  );
  const client = hasOwner ? getClient(serverId) : null;
  const baseUrl = client?.baseUrl;
  const authHeader = client?.authHeader;

  return useMemo(() => {
    async function listTools(signal?: AbortSignal): Promise<ConversationToolsResponse> {
      if (baseUrl === undefined) {
        throw new Error('The server for this conversation is missing.');
      }
      const url = `${baseUrl}/api/v2/conversations/${encodeURIComponent(conversationId)}/tools`;

      const response = await fetch(
        url,
        withLocalAddressSpace(url, {
          headers: authHeader ? { Authorization: authHeader } : undefined,
          signal,
        })
      );

      if (!response.ok) {
        throw new Error(`Failed to load tools (${response.status})`);
      }

      return (await response.json()) as ConversationToolsResponse;
    }

    return { listTools };
    // Distinct server IDs must invalidate panel data even when their URLs/auth match.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [conversationId, serverId, baseUrl, authHeader]);
}
