import type { ConversationResponse } from '@/types/api';
import type { Message } from '@/types/conversation';

/**
 * Aggregate cost/token usage for a conversation, summed from per-message
 * metadata that gptme-server attaches to assistant messages.
 *
 * `totalTokens` is the total context processed: input + output + cache read +
 * cache creation tokens. For Anthropic, `input_tokens` is the non-cached
 * portion only, so cache tokens are additive (not double-counted).
 */
export interface ConversationCostSummary {
  totalCost: number;
  inputTokens: number;
  outputTokens: number;
  cacheReadTokens: number;
  cacheCreationTokens: number;
  totalTokens: number;
  messagesWithCost: number;
  hasData: boolean;
}

export function computeConversationCost(messages: Message[]): ConversationCostSummary {
  let totalCost = 0;
  let inputTokens = 0;
  let outputTokens = 0;
  let cacheReadTokens = 0;
  let cacheCreationTokens = 0;
  let messagesWithCost = 0;

  for (const msg of messages) {
    const meta = msg.metadata;
    if (!meta) continue;

    if (typeof meta.cost === 'number') {
      totalCost += meta.cost;
      messagesWithCost += 1;
    }

    const usage = meta.usage;
    if (usage) {
      inputTokens += usage.input_tokens ?? 0;
      outputTokens += usage.output_tokens ?? 0;
      cacheReadTokens += usage.cache_read_tokens ?? 0;
      cacheCreationTokens += usage.cache_creation_tokens ?? 0;
    }
  }

  const totalTokens = inputTokens + outputTokens + cacheReadTokens + cacheCreationTokens;

  return {
    totalCost,
    inputTokens,
    outputTokens,
    cacheReadTokens,
    cacheCreationTokens,
    totalTokens,
    messagesWithCost,
    hasData: messagesWithCost > 0 || totalTokens > 0,
  };
}

/**
 * Usage of a whole conversation from the store, whose `log` may hold only the
 * latest page. The messages before `logOffset` are taken from `branches.main`,
 * which the server always sends in full; only the main branch is ever paged.
 */
export function computeStoredConversationCost(conv: {
  data: Pick<ConversationResponse, 'log' | 'branches'>;
  logOffset: number;
}): ConversationCostSummary {
  const older = conv.data.branches?.main?.slice(0, conv.logOffset) ?? [];
  return computeConversationCost([...older, ...conv.data.log]);
}

/** Format a USD cost. Sub-cent costs keep 4 decimals so they don't render as $0.00. */
export function formatCost(cost: number): string {
  if (cost === 0) return '$0.00';
  if (cost < 0.01) return `$${cost.toFixed(4)}`;
  return `$${cost.toFixed(2)}`;
}

/** Format a token count with locale grouping (e.g. 1,234). */
export function formatTokens(tokens: number): string {
  return tokens.toLocaleString('en-US');
}
