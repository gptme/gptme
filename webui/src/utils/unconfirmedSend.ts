import { conversations$, replaceLogWindow } from '@/stores/conversations';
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
  timestamp !== undefined &&
  !!conversations$
    .get(conversationId)
    ?.data.log.peek()
    .some((entry) => entry.timestamp === timestamp && entry._retry?.persistence === 'saved');

/**
 * A live `message_added` that is the prompt sent from here as `sendId`: it is
 * saved, even if the answer to its POST gets lost. A retried one moves behind the
 * rows below it, as on the server. False if this window didn't send it.
 */
export function adoptOwnPrompt(conversationId: string, message: Message, sendId: string): boolean {
  const state = conversations$.get(conversationId);
  const log = (state?.data.log.peek() ?? []) as Message[];
  const own = log.find((entry) => entry._sendId === sendId);
  if (!state || !own) return false;
  const saved: Message = { ...own, _savedAt: message.timestamp };
  // Also a "rejected" one: the server saved it after the history was looked at.
  const unsaved = ['unknown', 'rejected'].includes(own._retry?.persistence ?? '');
  if (own._retry && unsaved) {
    saved._retry = { ...own._retry, persistence: 'saved' };
    if (own._status === 'failed') saved._error = SAVED_BUT_UNFINISHED;
  }
  if (log.at(-1) === own || !unsaved) {
    state.data.log[log.indexOf(own)].set(saved);
  } else {
    replaceLogWindow(
      conversationId,
      [...log.filter((entry) => entry !== own), saved],
      state.logOffset.peek(),
      state.hasMoreBefore.peek()
    );
  }
  return true;
}
