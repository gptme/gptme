/**
 * Host analytics hook for pages that embed the web UI (e.g. gptme.ai).
 *
 * The web UI has no analytics of its own and sends nothing anywhere. It only
 * dispatches a `CustomEvent` named {@link HOST_ANALYTICS_EVENT} on `window`,
 * with `detail: { event, properties }`. A host that imports the web UI into its
 * own window can listen for it and forward the events it allowlists:
 *
 *   window.addEventListener('gptme:analytics', (e) => {
 *     const { event, properties } = (e as CustomEvent).detail;
 *   });
 *
 * Without a listener (the standalone web UI) dispatching is a no-op.
 *
 * Properties carry metadata only: never message content, tool arguments or
 * code, file names or file contents.
 *
 * Events:
 * - `tool_confirmation_resolved` — one per resolved tool approval:
 *   `conversation_id`, `tool` (tool name), `decision` and `approval_source`.
 *   At a prompt (`approval_source: 'prompt'`), emitted after the server accepted
 *   the answer: Execute/Enter is `accept_once`, "Accept this turn" and
 *   "Auto-confirm N×" are `accept_turn`, "Accept for this session" is
 *   `accept_session`, plus `skip` and `edit`. A failed or already-handled
 *   answer is not reported. A tool the server approved without a prompt is
 *   reported when announced, as `accept_turn` with source `turn` or
 *   `accept_session` with source `session_policy`.
 * - `user_message_sent` — one per user-authored message the server saved:
 *   `conversation_id`, `has_files`, `new_conversation` (sent from the new-chat
 *   view, creating the conversation) and `source`: `composer`, `queue`
 *   (queued while busy, flushed later), `seed` (host seed prompt auto-send) or
 *   `retry` (Retry of a message the server had rejected). Tool continuations,
 *   regeneration and edits of earlier messages are not reported.
 */

export const HOST_ANALYTICS_EVENT = 'gptme:analytics';

export type HostAnalyticsProperties = Record<string, string | number | boolean | undefined>;

export interface HostAnalyticsDetail {
  event: string;
  properties: HostAnalyticsProperties;
}

/** How the user answered a tool approval, or which grant approved it. */
export type ToolConfirmationDecision =
  'accept_once' | 'accept_turn' | 'accept_session' | 'skip' | 'edit';

/** Where a tool approval came from: a prompt the user answered, or a server-side grant. */
export type ToolApprovalSource = 'prompt' | 'turn' | 'session_policy';

/** What sent a user message: the composer, the queue flush, a host seed, or Retry. */
export type UserMessageSource = 'composer' | 'queue' | 'seed' | 'retry';

/** Dispatch an analytics event to the embedding host. Never throws. */
export function emitHostAnalytics(event: string, properties: HostAnalyticsProperties): void {
  try {
    if (typeof window === 'undefined' || typeof window.dispatchEvent !== 'function') return;
    const detail: HostAnalyticsDetail = { event, properties };
    window.dispatchEvent(new CustomEvent(HOST_ANALYTICS_EVENT, { detail }));
  } catch (error) {
    // Analytics must never break the UI. (Exceptions thrown by a listener are
    // reported by the browser, not rethrown here; this guards the dispatch.)
    console.warn('[hostAnalytics] Failed to emit', event, error);
  }
}

// Keys already emitted in this window. Split panes share one window and event
// replays redeliver tool events, so the same approval can be observed twice.
const MAX_EMITTED_KEYS = 1000;
const emittedKeys = new Set<string>();

/**
 * Emit at most once per `key` in this window. Returns whether it emitted.
 * The oldest keys are forgotten past a bound, so memory stays flat.
 */
export function emitHostAnalyticsOnce(
  key: string,
  event: string,
  properties: HostAnalyticsProperties
): boolean {
  if (emittedKeys.has(key)) return false;
  emittedKeys.add(key);
  if (emittedKeys.size > MAX_EMITTED_KEYS) {
    const oldest = emittedKeys.values().next().value;
    if (oldest !== undefined) emittedKeys.delete(oldest);
  }
  emitHostAnalytics(event, properties);
  return true;
}

/** Report one resolved tool approval (at most once per tool call). */
export function emitToolConfirmationResolved({
  conversationId,
  toolId,
  tool,
  decision,
  approvalSource,
}: {
  conversationId: string;
  toolId: string;
  tool: string | undefined;
  decision: ToolConfirmationDecision;
  approvalSource: ToolApprovalSource;
}): void {
  emitHostAnalyticsOnce(`tool:${conversationId}:${toolId}`, 'tool_confirmation_resolved', {
    conversation_id: conversationId,
    tool,
    decision,
    approval_source: approvalSource,
  });
}

// Analytics decision for each confirm action. "Execute" (and Enter) runs only
// this tool; "Accept this turn" and "Auto-confirm N×" are both turn grants
// (`auto` with a count) that reset when the next message is sent.
const CONFIRM_ACTION_DECISION = {
  confirm: 'accept_once',
  edit: 'edit',
  skip: 'skip',
  auto: 'accept_turn',
} as const satisfies Record<string, ToolConfirmationDecision>;

/** Report the answer to a tool prompt once the server accepted it. */
export function emitToolPromptAnswered(
  conversationId: string,
  toolId: string,
  tool: string | undefined,
  action: keyof typeof CONFIRM_ACTION_DECISION,
  /** Overrides the action's decision (Accept for this session). */
  decision?: ToolConfirmationDecision
): void {
  emitToolConfirmationResolved({
    conversationId,
    toolId,
    tool,
    decision: decision ?? CONFIRM_ACTION_DECISION[action],
    approvalSource: 'prompt',
  });
}

/**
 * Report a tool the server approved without a prompt. Only a tagged source is
 * reported; older servers do not say which grant applied.
 */
export function emitServerApprovedTool(
  conversationId: string,
  toolId: string,
  tool: string | undefined,
  autoConfirm: boolean | undefined,
  approvalSource: string | null | undefined
): void {
  if (!autoConfirm) return;
  if (approvalSource !== 'turn' && approvalSource !== 'session_policy') return;
  emitToolConfirmationResolved({
    conversationId,
    toolId,
    tool,
    decision: approvalSource === 'turn' ? 'accept_turn' : 'accept_session',
    approvalSource,
  });
}

/** Report one user-authored message that the server saved. */
export function emitUserMessageSent({
  conversationId,
  hasFiles,
  newConversation = false,
  source,
}: {
  conversationId: string;
  hasFiles: boolean;
  newConversation?: boolean;
  source: UserMessageSource;
}): void {
  emitHostAnalytics('user_message_sent', {
    conversation_id: conversationId,
    has_files: hasFiles,
    new_conversation: newConversation,
    source,
  });
}
