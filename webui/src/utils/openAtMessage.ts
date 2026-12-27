import type { Location, NavigateFunction } from 'react-router-dom';
import type { TextHit } from '@/types/conversation';
import { chatRoute } from './routes';

/** Where to stand when a conversation opens from a text search. */
export interface OpenAt {
  /** One per click: the browser copies the state, so the object itself is no identity. */
  id: string;
  conversationId: string;
  /** Absolute position in the log. */
  messageIndex: number;
  query: string;
}

/**
 * Open a conversation at the message that was found. The place travels in the
 * history entry, not in the URL: it must not follow the user to the next chat.
 */
export function openHit(
  navigate: NavigateFunction,
  hit: TextHit,
  query: string,
  options: { queryString?: string; replace?: boolean } = {}
): void {
  const openAt: OpenAt = {
    id: `${Date.now()}-${Math.random()}`,
    conversationId: hit.id,
    messageIndex: hit.message_index,
    query,
  };
  // Start from what `chatRoute` forwards (`demo`), so opening a hit keeps the
  // same params a title row in the same list keeps; then add the caller's own.
  const [pathname, forwarded] = chatRoute(hit.id).split('?');
  const params = new URLSearchParams(forwarded);
  for (const [key, value] of new URLSearchParams(options.queryString)) params.set(key, value);
  if (hit.serverId) params.set('server', hit.serverId);
  const queryText = params.toString();
  navigate(`${pathname}${queryText ? `?${queryText}` : ''}`, {
    state: { openAt },
    replace: options.replace,
  });
}

export function openAtFrom(location: Location | undefined, conversationId: string): OpenAt | null {
  const openAt = (location?.state as { openAt?: OpenAt } | null | undefined)?.openAt;
  return openAt?.conversationId === conversationId ? openAt : null;
}
