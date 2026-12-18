import type { Message } from '@/types/conversation';
import { scanMarkdownFences } from './markdownFences';

/** One minimap tick: a user turn and the virtual row it jumps to. */
export interface TurnTick {
  /** Index into the virtualized row list (for `scrollToIndex`). */
  virtualIndex: number;
  /** Local log index of the turn's first user message. */
  logIndex: number;
}

export interface TurnPreview {
  user: string;
  reply?: string;
}

/**
 * One tick per rendered user row. Rows are the virtualizer's rows after
 * `mergeUserRuns`, so consecutive user messages already share one row, and
 * assistant replies, tool results and progress updates never add a tick.
 */
export function deriveTurnTicks(
  rows: readonly number[],
  isUserMessage: (logIndex: number) => boolean
): TurnTick[] {
  const ticks: TurnTick[] = [];
  rows.forEach((logIndex, virtualIndex) => {
    if (isUserMessage(logIndex)) ticks.push({ virtualIndex, logIndex });
  });
  return ticks;
}

const THINKING_RE = /<(think|thinking)>[\s\S]*?(<\/\1>|$)/gi;

/** Strip whole fenced blocks using the renderer's own fence rules. */
function stripFences(content: string): string {
  return scanMarkdownFences(content)
    .filter((fence) => fence.depth === 0)
    .reduceRight(
      (text, fence) => `${text.slice(0, fence.start)} ${text.slice(fence.end)}`,
      content
    );
}

/** Plain one-paragraph text for a preview card: no thinking, code or extra whitespace. */
export function previewText(content: string, maxChars = 280): string {
  // Drop thinking first: an unterminated fence inside a streamed thinking block
  // would otherwise swallow the prose that follows it.
  const text = stripFences(content.replace(THINKING_RE, ' ')).replace(/\s+/g, ' ').trim();
  return text.length > maxChars ? `${text.slice(0, maxChars - 1).trimEnd()}…` : text;
}

/** Preview for a user turn whose content is entirely fenced code. */
export const CODE_ONLY_PREVIEW = '(code)';

/** Message content is typed as a string, but a malformed payload can reach here. */
function contentText(content: unknown): string {
  return typeof content === 'string' ? content : '';
}

/**
 * Preview for a turn: the run's user text, then the first assistant text after
 * it, stopping at the next user message (a turn with no reply yet has none).
 */
export function turnPreview(
  log: readonly (Message | undefined)[],
  runIndices: readonly number[],
  /** Mirror the conversation's `showHiddenMessages` setting: hidden messages are not previewed unless shown. */
  includeHidden = false
): TurnPreview {
  // Strip each message on its own: an unclosed fence in one message must not
  // swallow the next (the rendered row closes it before joining).
  const texts = runIndices.map((i) => contentText(log[i]?.content)).filter(Boolean);
  const stripped = previewText(texts.map((text) => previewText(text, Infinity)).join(' '));
  // A message made only of code has no prose to show; say so rather than "empty".
  const user = stripped || (texts.length ? CODE_ONLY_PREVIEW : '');
  const last = runIndices.length ? Math.max(...runIndices) : -1;
  for (let i = last + 1; i < log.length; i++) {
    const msg = log[i];
    if (!msg || (msg.hide && !includeHidden)) continue;
    if (msg.role === 'user') break;
    if (msg.role !== 'assistant') continue;
    const reply = previewText(contentText(msg.content));
    if (reply) return { user, reply };
  }
  return { user };
}
