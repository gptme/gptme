import type { FC } from 'react';
import { Loader2 } from 'lucide-react';
import { Button } from '@/components/ui/button';
import type { TextSearch } from '@/hooks/useTextSearch';
import type { ConversationSummary, TextHit } from '@/types/conversation';
import { displayNameFromId } from '@/utils/conversationId';
import { getRelativeTimeString } from '@/utils/time';

export const FOUND_IN_TEXT = 'Found in the text';
export const SEARCH_OLDER = 'Search older ones too';

/** Title hits, without those that a text hit lists with its line: each conversation shows once. */
export function withoutTextHits(
  conversations: ConversationSummary[],
  { hits }: Pick<TextSearch, 'hits'>
): ConversationSummary[] {
  if (!hits.length) return conversations;
  const foundById = new Map<string, Set<string | undefined>>();
  for (const hit of hits) {
    let servers = foundById.get(hit.id);
    if (!servers) {
      servers = new Set();
      foundById.set(hit.id, servers);
    }
    servers.add(hit.serverId);
  }
  return conversations.filter((conv) => {
    const servers = foundById.get(conv.id);
    if (!servers) return true;
    return conv.serverId !== undefined && !servers.has(undefined) && !servers.has(conv.serverId);
  });
}

/** The conversation, and the line around the word. */
export const TextHitLines: FC<{ hit: TextHit }> = ({ hit }) => (
  <div className="min-w-0 flex-1">
    <div className="flex items-baseline justify-between gap-2">
      <span className="truncate font-medium">{hit.name || displayNameFromId(hit.id)}</span>
      <span className="flex-shrink-0 text-xs text-muted-foreground">
        {getRelativeTimeString(new Date(hit.modified * 1000))}
      </span>
    </div>
    <p className="line-clamp-2 break-words text-xs text-muted-foreground">
      {hit.role === 'user' && 'You: '}
      {hit.before}
      <mark className="rounded-sm bg-yellow-500/40 text-foreground">{hit.match}</mark>
      {hit.after}
    </p>
  </div>
);

interface Props {
  search: TextSearch;
  onOpen: (hit: TextHit) => void;
}

/** "Found in the text", below the title hits of a conversation search. */
export const TextSearchResults: FC<Props> = ({ search, onOpen }) => {
  const { hits, isSearching, hasOlder, searchOlder } = search;
  if (!hits.length && !isSearching && !hasOlder) return null;
  return (
    <section aria-label={FOUND_IN_TEXT} className="px-2 pb-2">
      <h3 className="px-2 py-1.5 text-xs font-medium text-muted-foreground">{FOUND_IN_TEXT}</h3>
      {hits.map((hit) => (
        <button
          key={hit.id}
          type="button"
          className="flex w-full rounded-md px-2 py-1.5 text-left text-sm hover:bg-accent/50"
          onClick={() => onOpen(hit)}
        >
          <TextHitLines hit={hit} />
        </button>
      ))}
      {isSearching ? (
        <div role="status" className="flex items-center px-2 py-1.5 text-xs text-muted-foreground">
          <Loader2 className="mr-2 h-3 w-3 animate-spin" />
          Searching the messages…
        </div>
      ) : (
        hasOlder && (
          <Button variant="ghost" size="sm" className="w-full" onClick={searchOlder}>
            {SEARCH_OLDER}
          </Button>
        )
      )}
    </section>
  );
};
