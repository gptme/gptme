import { useCallback, useEffect, useRef, useState } from 'react';
import { use$ } from '@legendapp/state/react';
import { useApi } from '@/contexts/ApiContext';
import type { TextHit } from '@/types/conversation';
import { serverRegistry$ } from '@/stores/servers';

const MIN_TEXT_SEARCH_LEN = 2;
const DEBOUNCE_MS = 300;
// One empty list, so that clearing an empty result does not render again.
const NO_HITS: TextHit[] = [];

export interface TextSearch {
  /** The query the hits belong to: the one being typed, trimmed. */
  query: string;
  hits: TextHit[];
  isSearching: boolean;
  /** The server stopped before the oldest conversation. */
  hasOlder: boolean;
  searchOlder: () => void;
}

/**
 * Finds conversations by what was said in them, newest first. The server stops
 * after a short time; `searchOlder` goes on from there. A server without this
 * search gives no hits.
 */
export function useTextSearch(rawQuery: string): TextSearch {
  const { api } = useApi();
  const isConnected = use$(api.isConnected$);
  // The client is swapped on a credential refresh; the results belong to the server,
  // as the sidebar list does (MainLayout keeps it through the same swap).
  const serverId = use$(serverRegistry$.activeServerId);
  const query = rawQuery.trim();
  const [hits, setHits] = useState(NO_HITS);
  const [cursor, setCursor] = useState<string | null>(null);
  const [isSearching, setIsSearching] = useState(false);
  // Only the newest request may write: typing on, or another server, ends the others.
  const requestRef = useRef(0);
  const hasPagedRef = useRef(false);
  const apiRef = useRef(api);
  apiRef.current = api;

  const search = useCallback(
    async (from?: string) => {
      const request = ++requestRef.current;
      setIsSearching(true);
      try {
        const page = await apiRef.current.searchMessages(query, from);
        if (request !== requestRef.current) return;
        const ownedHits = page.hits.map((hit) => ({ ...hit, serverId }));
        setHits((previous) => {
          if (!from) {
            if (previous.length === 0) return ownedHits;
            // Reconnect refresh: put fresh hits first and keep older loaded hits.
            const byId = new Map<string, TextHit>(ownedHits.map((hit) => [hit.id, hit]));
            for (const hit of previous) {
              if (!byId.has(hit.id)) byId.set(hit.id, hit);
            }
            return [...byId.values()];
          }
          // One that changed since the last page is searched again: its new hit
          // takes the old one's place, as the message may have moved.
          const byId = new Map(previous.map((hit) => [hit.id, hit]));
          for (const hit of ownedHits) byId.set(hit.id, hit);
          return [...byId.values()];
        });
        if (from) {
          hasPagedRef.current = true;
          setCursor(page.next_cursor);
        } else if (!hasPagedRef.current) {
          setCursor(page.next_cursor);
        }
      } catch (error) {
        if (request !== requestRef.current) return;
        // Keep the cursor after a failed "older" request, so it can be retried.
        console.warn('[useTextSearch] Search failed:', error);
      }
      setIsSearching(false);
    },
    [query, serverId]
  );

  useEffect(() => {
    hasPagedRef.current = false;
    setHits(NO_HITS);
    setCursor(null);
  }, [serverId, query]);

  // A reconnect searches again but leaves what is on screen until it has answered.
  useEffect(() => {
    if (!isConnected || query.length < MIN_TEXT_SEARCH_LEN) {
      setIsSearching(false);
      return;
    }
    setIsSearching(true);
    const timer = setTimeout(() => void search(), DEBOUNCE_MS);
    return () => {
      clearTimeout(timer);
      requestRef.current++;
    };
  }, [isConnected, query, search]);

  const searchOlder = useCallback(() => {
    if (cursor) void search(cursor);
  }, [cursor, search]);

  return { query, hits, isSearching, hasOlder: cursor !== null, searchOlder };
}
