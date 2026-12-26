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
  for (const m of log.slice(index + 1 + continuationLen)) {
    if (m.role === 'user') return false;
    if (m.role === 'assistant') return true;
  }
  return false;
}
