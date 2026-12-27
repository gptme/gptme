import { useMemo } from 'react';
import { use$ } from '@legendapp/state/react';
import { useQuery } from '@tanstack/react-query';
import { useApi } from '@/contexts/ApiContext';
import { useServerDefaultWorkspace } from '@/hooks/useServerDefaultWorkspace';
import { useFolderDialog } from '@/hooks/useFolderDialog';
import { useTauriServerStatus } from '@/hooks/useTauriServerStatus';
import { conversationsCredentialsScope } from '@/hooks/useConversationsInfiniteQuery';
import { useWorkspaces } from '@/hooks/useWorkspaces';
import { folderName } from '@/utils/workspaceUtils';
import type { WorkspaceProject } from '@/utils/workspaceUtils';

/** The workspaces to offer, with the folder the server was started in on top. */
export function withServerDirectory(
  workspaces: WorkspaceProject[],
  path: string | null | undefined
): WorkspaceProject[] {
  if (!path) return workspaces;
  const known = workspaces.find((ws) => ws.path === path);
  const serverDirectory = known ?? {
    path,
    name: folderName(path),
    conversationCount: 0,
    lastUsed: new Date(0).toISOString(),
  };
  return [serverDirectory, ...workspaces.filter((ws) => ws.path !== path)];
}

/**
 * Workspaces a new chat can start in. `serverDirectory` is the folder
 * gptme-server was started in; undefined while unknown and on older servers.
 * `serverDefault` is its --default-workspace: where a chat without a choice runs.
 * `chooseFolder` opens the system's folder dialog, in the desktop app. There
 * `serverDirectory` is undefined: the app's server usually starts in no folder
 * the user knows (the AppImage's `usr`, `/` on macOS).
 */
export function useNewChatWorkspaces(isNewChat: boolean) {
  const { workspaces, addCustomWorkspace } = useWorkspaces(false);
  const { api, isConnected$, connectionConfig } = useApi();
  const isConnected = use$(isConnected$);
  const chooseFolder = useFolderDialog();
  // Until the desktop app has said which server is its own, offer neither.
  const { isLoading: isDesktopLoading } = useTauriServerStatus();
  const hideServerDirectory = isDesktopLoading || chooseFolder !== undefined;
  const { data } = useQuery({
    queryKey: [
      'server-directory',
      connectionConfig.baseUrl,
      conversationsCredentialsScope(connectionConfig),
    ],
    queryFn: () => api.getServerDirectory(),
    enabled: isNewChat && isConnected && !hideServerDirectory,
    staleTime: 60 * 1000,
    retry: false, // older servers answer 404
  });
  const path = hideServerDirectory ? undefined : data;
  const serverDefault = useServerDefaultWorkspace();
  const offered = useMemo(() => withServerDirectory(workspaces, path), [workspaces, path]);
  return {
    workspaces: offered,
    serverDirectory: path ? offered[0] : undefined,
    serverDefault,
    chooseFolder,
    addCustomWorkspace,
  };
}
