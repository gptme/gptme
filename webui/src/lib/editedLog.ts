import { conversations$ } from '@/stores/conversations';
import type { Message } from '@/types/conversation';
import { sameLogMessage } from '@/utils/api';

/**
 * The log after the server changed rows in place, e.g. to add the answer of a tool
 * call. An unchanged prompt keeps what only this window knows: the spelling of its
 * timestamp, by which a later refusal finds it, its error and its Retry.
 */
export function keepPromptState(conversationId: string, edited: Message[]): Message[] {
  const local = conversations$.get(conversationId)?.data.log.peek() ?? [];
  return edited.map((entry) => {
    if (entry.role !== 'user') return entry;
    const known = local.find(
      (candidate) => candidate.content === entry.content && sameLogMessage(candidate, entry)
    );
    return known ? { ...known, ...entry, timestamp: known.timestamp } : entry;
  });
}
