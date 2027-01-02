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
    if (!known) return entry;
    // The server owns every serialized field, including omitted/cleared values.
    // Only identity and window-local send/retry state survive an unchanged prompt.
    return {
      ...entry,
      timestamp: known.timestamp,
      _status: known._status,
      _error: known._error,
      _retry: known._retry,
      _sendId: known._sendId,
      _savedAt: known._savedAt,
    };
  });
}
