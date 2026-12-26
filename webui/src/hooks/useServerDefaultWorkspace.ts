import { use$ } from '@legendapp/state/react';
import { useQuery } from '@tanstack/react-query';
import { useApi } from '@/contexts/ApiContext';
import { conversationsCredentialsScope } from '@/hooks/useConversationsInfiniteQuery';
import { formatPath } from '@/utils/workspaceUtils';
import type { ServerInfo } from '@/types/api';

export type ServerDefaultWorkspace = { name: string; path: string };

/** The server's --default-workspace, named after its agent or its folder. Undefined when it has none. */
export function serverDefaultWorkspace(
  info: ServerInfo | undefined
): ServerDefaultWorkspace | undefined {
  const workspace = info?.default_workspace;
  if (!workspace?.path) return undefined;
  const name = workspace.agent_name || workspace.path.split(/[\\/]/).pop() || workspace.path;
  return { name, path: workspace.path };
}

/**
 * Label for the composer's unset-workspace choice when the server has a
 * --default-workspace, e.g. "Bob (~/bob)". Undefined when it has none, so the
 * selector keeps its usual label.
 */
export function serverDefaultWorkspaceLabel(info: ServerInfo | undefined): string | undefined {
  const workspace = serverDefaultWorkspace(info);
  return workspace && `${workspace.name} (${formatPath(workspace.path)})`;
}

/** Shares the sidebar's server-info query. */
function useServerInfo(): ServerInfo | undefined {
  const { api, isConnected$, connectionConfig } = useApi();
  const isConnected = use$(isConnected$);
  const { data } = useQuery({
    queryKey: [
      'server-info',
      connectionConfig.baseUrl,
      conversationsCredentialsScope(connectionConfig),
    ],
    queryFn: () => api.getServerInfo(),
    enabled: isConnected,
    staleTime: 60 * 1000,
  });
  return data;
}

export function useServerDefaultWorkspace(): ServerDefaultWorkspace | undefined {
  return serverDefaultWorkspace(useServerInfo());
}

export function useServerDefaultWorkspaceLabel(): string | undefined {
  return serverDefaultWorkspaceLabel(useServerInfo());
}
