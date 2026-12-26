import type { Message } from '@/types/conversation';

/**
 * Whether `log` already has an assistant reply after `index` (past any prior
 * continuation) and before the next user prompt: a later prompt's reply does
 * not answer this one.
 */
export function hasAssistantReplyAfter(
  log: Message[],
  index: number,
  continuation: Pick<Message, 'role' | 'content'>[] = []
): boolean {
  if (index < 0) return false;
  // The recorded continuation can be stale after history edits (a peer may
  // delete rows from it), so it is matched row by row: a row that no longer
  // equals its recorded counterpart is new, and a new assistant row answers.
  const rows = log.slice(index + 1);
  let inContinuation = true;
  for (let i = 0; i < rows.length; i++) {
    const row = rows[i];
    if (row.role === 'user') return false;
    const saved = continuation[i];
    inContinuation =
      inContinuation &&
      saved !== undefined &&
      saved.role === row.role &&
      saved.content === row.content;
    if (!inContinuation && row.role === 'assistant') return true;
  }
  return false;
}
