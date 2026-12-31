import { useSyncExternalStore } from 'react';
import { useApi } from '@/contexts/ApiContext';
import { conversationsCredentialsScope } from '@/hooks/useConversationsInfiniteQuery';

// One selection per server/account, shared by Tasks and Sessions across navigation.
// Keep canonical server paths verbatim; basename labels are not identities.
const selections = new Map<string, string>();
const listeners = new Set<() => void>();
const subscribe = (listener: () => void) => {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
};

export function useWorkspaceSelection() {
  const { api } = useApi();
  const credentials = conversationsCredentialsScope({
    baseUrl: api.baseUrl,
    useAuthToken: !!api.authHeader,
    authToken: api.authHeader?.replace(/^Bearer /, '') ?? null,
  });
  const scope = `${api.baseUrl}\n${credentials}`;
  const workspace = useSyncExternalStore(subscribe, () => selections.get(scope) ?? '');
  const setWorkspace = (path: string) => {
    selections.set(scope, path);
    listeners.forEach((listener) => listener());
  };
  /** Replace `from` with the path the server uses for it, unless another choice was made since. */
  const replaceWorkspace = (from: string, to: string) => {
    if (selections.get(scope) === from) setWorkspace(to);
  };
  return { workspace, setWorkspace, replaceWorkspace, scope };
}
