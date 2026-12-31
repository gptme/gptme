import type { Message } from '@/types/conversation';

type MessageRetry = NonNullable<Message['_retry']>;

export function findLatestAssistantIndexForError(log?: Pick<Message, 'role'>[]): number {
  if (!log?.length) {
    return -1;
  }

  const lastIndex = log.length - 1;
  if (log[lastIndex]?.role === 'assistant') {
    return lastIndex;
  }

  if (log[lastIndex]?.role === 'system' && log[lastIndex - 1]?.role === 'assistant') {
    return lastIndex - 1;
  }

  return -1;
}

/** The retry state of a refused prompt; `later` is the log after that prompt. */
export function retryAfterRefusal(
  retry: MessageRetry,
  later: Message[],
  error: string
): MessageRetry {
  return {
    ...retry,
    // Snapshot only the active turn. A newer queued user prompt
    // must never become part of an earlier prompt's Retry.
    continuation: later.some((message) => message.role === 'user')
      ? undefined
      : later.map(({ role, content, timestamp }) => ({ role, content, timestamp })),
    diagnostics: [...new Set([...(retry.diagnostics ?? []), `Error: ${error}`])],
  };
}
