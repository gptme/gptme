import { createContext, useContext, useEffect, useState, type FC, type ReactNode } from 'react';
import { useLocation } from 'react-router-dom';
import { use$ } from '@legendapp/state/react';
import { serverRegistry$ } from '@/stores/servers';
import type { ServerConfig } from '@/types/servers';
import { appRoute } from '@/utils/routes';

interface ChatLocation {
  path: string;
  primary: ServerConfig;
  owner: ServerConfig;
  unresolvedAccountScope?: string;
}

const ChatNavigationContext = createContext<string | null>(null);

function sameAccount(saved: ServerConfig, current: ServerConfig | undefined): boolean {
  return (
    !!current &&
    saved.id === current.id &&
    saved.baseUrl === current.baseUrl &&
    saved.useAuthToken === current.useAuthToken &&
    saved.authToken === current.authToken
  );
}

function accountScopeFor(servers: ServerConfig[]): string {
  return JSON.stringify(
    servers.map(({ id, baseUrl, useAuthToken, authToken }) => [
      id,
      baseUrl,
      useAuthToken,
      authToken,
    ])
  );
}

/** Remember only a location, never mounted chat/approval state or transcript data. */
export const ChatNavigationProvider: FC<{ children: ReactNode }> = ({ children }) => {
  const location = useLocation();
  const registry = use$(serverRegistry$);
  const [lastChats, setLastChats] = useState<Record<string, ChatLocation>>({});
  // Legend mutates registry objects in place, so an effect on [registry] alone
  // misses nested credential changes (and could resurrect a logged-out entry).
  const accountScope = accountScopeFor(registry.servers);

  useEffect(() => {
    if (location.pathname !== '/' && !/^\/chat(?:\/[^/]+)?\/?$/.test(location.pathname)) return;
    const params = new URLSearchParams(location.search);
    // External transcripts and agent-history landings are not native chat destinations.
    if (
      params.has('external') ||
      (params.has('split') && !params.get('server')) ||
      (params.has('agentPath') && !location.pathname.startsWith('/chat/'))
    )
      return;
    const current = serverRegistry$.peek();
    const primary = current.servers.find((server) => server.id === current.activeServerId);
    const owner = current.servers.find(
      (server) => server.id === (params.get('server') || current.activeServerId)
    );
    if (!primary || !owner) {
      setLastChats((previous) => {
        const next = { ...previous };
        delete next[current.activeServerId];
        return next;
      });
      return;
    }
    const safeParams = new URLSearchParams();
    for (const key of ['demo', 'agentPath']) {
      const value = params.get(key);
      if (value) safeParams.set(key, value);
    }
    // A bare conversation URL has no resolved owner yet. MainLayout may pin
    // it later, but incomplete discovery must not invent a primary owner here.
    if (params.get('server') || !location.pathname.startsWith('/chat/')) {
      safeParams.set('server', owner.id);
    }
    // Deliberately omit step, external, split and list-search state.
    const pathname = location.pathname === '/' ? '/chat' : location.pathname;
    const search = safeParams.toString();
    setLastChats((previous) => ({
      ...previous,
      [primary.id]: {
        path: search ? `${pathname}?${search}` : pathname,
        primary: { ...primary },
        owner: { ...owner },
        // Until discovery resolves the owner, any server may own this URL.
        unresolvedAccountScope:
          location.pathname.startsWith('/chat/') && !params.get('server')
            ? accountScopeFor(current.servers)
            : undefined,
      },
    }));
    // Registry/account changes invalidate remembered destinations, but must not
    // recapture the old account's still-visible URL as a new account's history.
  }, [location.pathname, location.search]);

  useEffect(() => {
    setLastChats((previous) => {
      const entries = Object.entries(previous).filter(
        ([, saved]) =>
          (saved.unresolvedAccountScope === undefined ||
            saved.unresolvedAccountScope === accountScope) &&
          sameAccount(
            saved.primary,
            registry.servers.find((server) => server.id === saved.primary.id)
          ) &&
          sameAccount(
            saved.owner,
            registry.servers.find((server) => server.id === saved.owner.id)
          )
      );
      return entries.length === Object.keys(previous).length
        ? previous
        : Object.fromEntries(entries);
    });
  }, [accountScope, registry]);

  const saved = lastChats[registry.activeServerId];
  const primary = registry.servers.find((server) => server.id === registry.activeServerId);
  const owner = saved && registry.servers.find((server) => server.id === saved.owner.id);
  const returnPath =
    saved &&
    (saved.unresolvedAccountScope === undefined || saved.unresolvedAccountScope === accountScope) &&
    sameAccount(saved.primary, primary) &&
    sameAccount(saved.owner, owner)
      ? saved.path
      : null;

  return (
    <ChatNavigationContext.Provider value={returnPath}>{children}</ChatNavigationContext.Provider>
  );
};

/** Only section navigation resumes a chat; /chat and New chat stay explicit. */
export function useChatReturnPath(): string {
  return useContext(ChatNavigationContext) ?? appRoute('/chat');
}
