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
    useAuthToken: !!api.authHeader,
    authToken: api.authHeader?.replace(/^Bearer /, '') ?? null,
  });
  const scope = `${api.baseUrl}\n${credentials}`;
  const workspace = useSyncExternalStore(subscribe, () => selections.get(scope) ?? '');
  const setWorkspace = (path: string) => {
    selections.set(scope, path);
    listeners.forEach((listener) => listener());
  };
  return { workspace, setWorkspace, scope };
}
