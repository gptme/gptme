import type { Message } from '@/types/conversation';

/**
 * Whether `log` already has an assistant reply after `index` (past any prior
 * continuation) and before the next user prompt: a later prompt's reply does
 * not answer this one.
 */
export function hasAssistantReplyAfter(
  log: Message[],
  index: number,
  continuationLen = 0
): boolean {
  if (index < 0) return false;
  // The recorded continuation can be stale after history edits, so it never
  // hides a later prompt: rows inside it only skip the assistant check.
  const rows = log.slice(index + 1);
  for (let i = 0; i < rows.length; i++) {
    if (rows[i].role === 'user') return false;
    if (i >= continuationLen && rows[i].role === 'assistant') return true;
  }
  return false;
}
