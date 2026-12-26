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

/** Whether `log` already has an assistant reply after `index` (past any prior continuation). */
export function hasAssistantReplyAfter(
  log: Message[],
  index: number,
  continuationLen = 0
): boolean {
  return index >= 0 && log.slice(index + 1 + continuationLen).some((m) => m.role === 'assistant');
}

export function isStepAlreadyAnswered(conversationId: string, prompt: Message): boolean {
  const log = (conversations$.get(conversationId)?.data.log.peek() ?? []) as Message[];
  const idx = log.findIndex((m) => m.timestamp === prompt.timestamp);
  return hasAssistantReplyAfter(log, idx, prompt._retry?.continuation?.length ?? 0);
}

/**
 * Clear a red "failed" mark left by a lost `/step` answer once an assistant
 * reply for that turn is present. Real mid-turn errors do not set
 * `stepUnconfirmed` and stay visible.
 */
export function clearUnconfirmedStepFailure(conversationId: string): void {
  const log$ = conversations$.get(conversationId)?.data.log;
  const log = (log$?.peek() ?? []) as Message[];
  for (let i = 0; i < log.length; i++) {
    const entry = log[i];
    if (entry._status !== 'failed' || !entry._retry?.stepUnconfirmed) continue;
    if (hasAssistantReplyAfter(log, i, entry._retry.continuation?.length ?? 0)) {
      const { stepUnconfirmed: _drop, ...retry } = entry._retry;
      log$![i].set({ ...entry, _status: 'sent', _error: '', _retry: retry });
    }
  }
}

export function setPromptRetryState(
  conversationId: string,
  timestamp: string | undefined,
  persistence: 'saved' | 'rejected' | 'unknown',
  options: NonNullable<Message['_retry']>['options'],
  stepUnconfirmed?: true
): void {
  const log = conversations$.get(conversationId)?.data.log;
  const index = log?.get().findIndex((m) => m.timestamp === timestamp);
  if (log && index !== undefined && index >= 0) {
    const { stepUnconfirmed: _drop, ...prev } = log[index]._retry.get() ?? {};
    log[index]._retry.set({
      ...prev,
      persistence,
      options,
      ...(stepUnconfirmed ? { stepUnconfirmed } : {}),
    });
  }
}
