import { appRoutes } from '@/appRoutes';
import type { Agent } from './workspaceUtils';

export function agentRoute(agent: Pick<Agent, 'path' | 'serverId'>): string {
  const params = new URLSearchParams(currentSearchParams());
  params.set('path', agent.path);
  if (agent.serverId) params.set('server', agent.serverId);
  return `/agents/overview?${params}`;
}

export function agentConversationsRoute(agent: Pick<Agent, 'path' | 'serverId'>): string {
  const params = new URLSearchParams(currentSearchParams());
  params.set('agentPath', agent.path);
  if (agent.serverId) params.set('server', agent.serverId);
  return `/chat?${params}`;
}

export function appRoute(path: string): string {
  const search = currentSearchParams();
  return `${path}${search ? `?${search}` : ''}`;
}

export function chatRoute(conversationId: string, queryString?: string): string {
  const encodedId = encodeURIComponent(conversationId);
  const search = queryString ?? currentSearchParams();
  return `/chat/${encodedId}${search ? `?${search}` : ''}`;
}

// Only forward params that are safe to carry across navigation.
// ?step=true is ephemeral (cleaned up by MainLayout's replace); forwarding it
// would trigger auto-generation on the wrong conversation if the user navigates
// before the cleanup fires.
const FORWARDED_PARAMS = new Set(['demo']);

function currentSearchParams(): string {
  if (typeof window === 'undefined') {
    return '';
  }

  const params = new URLSearchParams(window.location.search);
  const forwarded = new URLSearchParams();
  for (const [key, value] of params) {
    if (FORWARDED_PARAMS.has(key)) {
      forwarded.set(key, value);
    }
  }
  return forwarded.toString();
}

/**
 * Recover the exact conversation id from a raw (still percent-encoded)
 * `/chat/<id>` pathname, i.e. `useLocation().pathname`.
 *
 * `chatRoute()` encodes the id once, so it must be decoded exactly once.
 * The router's `:id` param cannot be used for this: react-router already
 * decodes it once and then also rewrites every `%2F` to `/`, so an id
 * containing a literal `%2F` (or any `%XX` if decoded again) comes back as a
 * different id than the one that was linked.
 */
export function chatConversationIdFromPathname(pathname: string): string | undefined {
  const prefix = `${appRoutes.chat}/`;
  // react-router matches routes case-insensitively, so `/CHAT/<id>` renders
  // the same page and must decode the same way.
  if (pathname.slice(0, prefix.length).toLowerCase() !== prefix) {
    return undefined;
  }

  // A raw `/` can only be a path separator (an id's own `/` is encoded as
  // `%2F`), so drop the optional trailing slash the `/chat/:id` route accepts.
  const segment = pathname.slice(prefix.length).replace(/\/$/, '');
  if (!segment) {
    return undefined;
  }

  try {
    return decodeURIComponent(segment);
  } catch {
    // Hand-typed URLs can contain a bare `%`; keep the raw segment.
    return segment;
  }
}
