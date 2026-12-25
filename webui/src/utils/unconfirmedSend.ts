import { conversations$, replaceLog } from '@/stores/conversations';
import type { Message } from '@/types/conversation';
import { ApiClientError, SAVED_BUT_UNFINISHED } from '@/utils/api';

/** Time for a save that is still under way when its answer gets lost. */
export const CONFIRM_SAVE_DELAY_MS = 3000;

// These are returned before append; timeouts, aborts, proxy errors and 5xx are ambiguous: never repost.
export const isRejectedSend = (error: unknown) =>
  ApiClientError.isApiError(error) &&
  [400, 401, 403, 404, 409, 413, 422].includes(error.status ?? 0);

/** Whether the event stream has shown the prompt sent at `timestamp` as saved. */
export const isKnownSaved = (conversationId: string, timestamp?: string) =>
  !!conversations$
    .get(conversationId)
    ?.data.log.peek()
    .some((entry) => entry.timestamp === timestamp && entry._retry?.persistence === 'saved');

/**
 * A live `message_added` that is our own prompt: it is saved, even if the answer
 * to its POST gets lost. A retried one moves behind the rows below it, as on the
 * server. False if the message isn't ours.
 */
export function adoptOwnPrompt(conversationId: string, message: Message): boolean {
  const log = (conversations$.get(conversationId)?.data.log.peek() ?? []) as Message[];
  const own = log.find(
    (entry) =>
      message.role === 'user' &&
      entry._retry?.persistence === 'unknown' &&
      entry.content === message.content
  );
  if (!own?._retry) return false;
  replaceLog(conversationId, [
    ...log.filter((entry) => entry !== own),
    {
      ...own,
      _retry: { ...own._retry, persistence: 'saved' },
      ...(own._status === 'failed' ? { _error: SAVED_BUT_UNFINISHED } : {}),
    },
  ]);
  return true;
}
