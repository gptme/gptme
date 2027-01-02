import { useCallback, useRef } from 'react';
import { useObservable } from '@legendapp/state/react';
import type { useConversation } from '@/hooks/useConversation';

/** What the message search bar of one conversation shows. */
export function useMessageSearchState() {
  const searchVisible$ = useObservable(false);
  const searchQuery$ = useObservable('');
  const searchMatchIndices$ = useObservable<number[]>([]);
  const searchCurrentMatch$ = useObservable(0);
  // Opened from a search result: the bar must not take the focus (or, on a
  // phone, bring up the keyboard).
  const searchOpenedByHitRef = useRef(false);
  return {
    searchVisible$,
    searchQuery$,
    searchMatchIndices$,
    searchCurrentMatch$,
    searchOpenedByHitRef,
  };
}

interface Args {
  state: ReturnType<typeof useMessageSearchState>;
  conversation$: ReturnType<typeof useConversation>['conversation$'];
  /** Takes a local index in the loaded window. */
  isMessageHidden: (idx: number, ignoreFolds?: boolean) => boolean;
  /** Scroll to a message, by absolute index, and mark it. */
  highlightSearchMatch: (msgIndex: number) => void;
  clearSearchHighlights: () => void;
}

/** What the message search bar does: find, step through the matches, close. */
export function useMessageSearchActions({
  state,
  conversation$,
  isMessageHidden,
  highlightSearchMatch,
  clearSearchHighlights,
}: Args) {
  const {
    searchVisible$,
    searchQuery$,
    searchMatchIndices$,
    searchCurrentMatch$,
    searchOpenedByHitRef,
  } = state;

  const computeSearchMatches = useCallback(
    (query: string): number[] => {
      if (!query.trim()) return [];
      const q = query.toLowerCase();
      const messages = conversation$?.data.log.get();
      if (!messages) return [];
      // Read logOffset inside the callback so it's always fresh.
      const logOffset = conversation$?.logOffset?.get() ?? 0;
      return messages
        .map((msg, i) => {
          const content = typeof msg.content === 'string' ? msg.content.toLowerCase() : '';
          // Return ABSOLUTE index so highlightSearchMatch finds the right data-message-index.
          return !isMessageHidden(i, true) && content.includes(q) ? logOffset + i : -1;
        })
        .filter((i) => i >= 0);
    },
    [conversation$, isMessageHidden]
  );

  const resetSearchState = useCallback(() => {
    searchOpenedByHitRef.current = false;
    searchVisible$.set(false);
    searchQuery$.set('');
    searchMatchIndices$.set([]);
    searchCurrentMatch$.set(0);
    clearSearchHighlights();
  }, [
    clearSearchHighlights,
    searchCurrentMatch$,
    searchMatchIndices$,
    searchOpenedByHitRef,
    searchQuery$,
    searchVisible$,
  ]);

  const handleSearchQueryChange = useCallback(
    (query: string) => {
      searchQuery$.set(query);
      const matches = computeSearchMatches(query);
      searchMatchIndices$.set(matches);
      searchCurrentMatch$.set(0);
      if (matches.length > 0) highlightSearchMatch(matches[0]);
      else clearSearchHighlights();
    },
    [
      clearSearchHighlights,
      searchQuery$,
      searchMatchIndices$,
      searchCurrentMatch$,
      computeSearchMatches,
      highlightSearchMatch,
    ]
  );

  const handleSearchNext = useCallback(() => {
    const matches = searchMatchIndices$.get();
    if (!matches.length) return;
    const next = (searchCurrentMatch$.get() + 1) % matches.length;
    searchCurrentMatch$.set(next);
    highlightSearchMatch(matches[next]);
  }, [searchMatchIndices$, searchCurrentMatch$, highlightSearchMatch]);

  const handleSearchPrev = useCallback(() => {
    const matches = searchMatchIndices$.get();
    if (!matches.length) return;
    const prev = (searchCurrentMatch$.get() - 1 + matches.length) % matches.length;
    searchCurrentMatch$.set(prev);
    highlightSearchMatch(matches[prev]);
  }, [searchMatchIndices$, searchCurrentMatch$, highlightSearchMatch]);

  /** Open the bar on a message found elsewhere; the caller scrolls to it. */
  const showSearchHit = (query: string, messageIndex: number) => {
    const matches = computeSearchMatches(query);
    searchOpenedByHitRef.current = true;
    searchVisible$.set(true);
    searchQuery$.set(query);
    searchMatchIndices$.set(matches);
    searchCurrentMatch$.set(Math.max(0, matches.indexOf(messageIndex)));
  };

  return {
    resetSearchState,
    handleSearchQueryChange,
    handleSearchNext,
    handleSearchPrev,
    showSearchHit,
  };
}
