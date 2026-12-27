import type { Message } from '@/types/conversation';

/**
 * Whether `log` already has an assistant reply after `index` (past any prior
 * continuation) and before the next user prompt: a later prompt's reply does
 * not answer this one.
 */
export function hasAssistantReplyAfter(
  log: Message[],
  index: number,
  continuation: Pick<Message, 'role' | 'content' | 'timestamp'>[] = []
): boolean {
  if (index < 0) return false;
  // The recorded continuation can be stale after history edits (a peer may
  // delete rows from it, shifting the rest), so rows are matched by content,
  // not position: a row equal to a recorded one is old, any other assistant
  // row is a new answer.
  // Date.parse drops sub-millisecond digits; Python logs carry microseconds.
  const micros = (t: string) => (t.match(/\.(\d+)/)?.[1] ?? '').slice(3).replace(/0+$/, '');
  const sameInstant = (a?: string, b?: string) =>
    a === undefined ||
    b === undefined ||
    (Date.parse(a) === Date.parse(b) && micros(a) === micros(b));
  const isRecorded = (row: Message) =>
    continuation.some(
      (saved) =>
        saved.role === row.role &&
        saved.content === row.content &&
        sameInstant(saved.timestamp, row.timestamp)
    );
  for (const row of log.slice(index + 1)) {
    // Generated context is not a new request: the reply after it still answers this prompt.
    if (row.role === 'user') {
      if (row.metadata?.context_only) continue;
      return false;
    }
    // An empty row is a streaming placeholder that an error removes again.
    if (row.role === 'assistant' && row.content !== '' && !isRecorded(row)) return true;
  }
  return false;
}
