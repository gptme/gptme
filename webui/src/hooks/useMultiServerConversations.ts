import { useQueries } from '@tanstack/react-query';
import { use$ } from '@legendapp/state/react';
import { serverRegistry$ } from '@/stores/servers';
import { getClientForServer } from '@/stores/serverClients';
import type { ConversationSummary } from '@/types/conversation';
import { isImplicitLocalServer } from '@/utils/localServer';
import { useMemo } from 'react';

/**
 * Fetches conversation lists from all connected servers (except the primary/active one,
 * which is handled by the existing useConversationsInfiniteQuery).
 *
 * Returns conversations tagged with serverId/serverName for the unified view.
 */
export function useSecondaryServerConversations() {
  const registry = use$(serverRegistry$);

  // The implicit Local preset of a hosted build stays in connectedServerIds after
  // another server becomes primary; it must not count as a server of the user's.
  const connectedServers = useMemo(() => {
    return registry.servers.filter(
      (s) => registry.connectedServerIds.includes(s.id) && !isImplicitLocalServer(s)
    );
  }, [registry]);

  // Determine which servers are secondary (connected but not the active/primary)
  const secondaryServers = useMemo(() => {
    return connectedServers.filter((s) => s.id !== registry.activeServerId);
  }, [connectedServers, registry.activeServerId]);

  const { secondaryConversations, isAnyLoading } = useQueries({
    queries: secondaryServers.map((server) => ({
      queryKey: ['secondary-conversations', server.id, server.baseUrl, server.authToken ?? ''],
      queryFn: async (): Promise<ConversationSummary[]> => {
        const client = getClientForServer(server.id);
        if (!client) return [];

        try {
          // connectedServerIds survives a reload but the pooled client's connected
          // state does not, and nothing else probes secondaries on startup.
          // Without this the list call throws "Not connected to API" and the
          // server's conversations silently vanish until a manual reconnect.
          // The probe stays inside the try: a throwing checkConnection must not
          // turn into a query error, it is just another unreachable server.
          if (!client.isConnected$.get() && !(await client.checkConnection())) {
            console.warn(
              `[MultiServer] "${server.name}" is unreachable; skipping its conversations`
            );
            return [];
          }

          const result = await client.getConversationsPaginated(undefined, 50);
          return result.conversations.map((conv) => ({
            ...conv,
            serverId: server.id,
            serverName: server.name,
          }));
        } catch (error) {
          console.warn(`[MultiServer] Failed to fetch from "${server.name}":`, error);
          return [];
        }
      },
      enabled: true,
      staleTime: 30_000,
      gcTime: 5 * 60 * 1000,
      refetchOnWindowFocus: false,
      retry: 1,
    })),
    combine: (results) => ({
      secondaryConversations: results.flatMap((query) => query.data ?? []),
      isAnyLoading: results.some((query) => query.isLoading),
    }),
  });

  return {
    secondaryConversations,
    isLoading: isAnyLoading,
    connectedServerCount: connectedServers.length,
  };
}
