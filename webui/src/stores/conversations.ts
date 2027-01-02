import { batch, mergeIntoObservable, observable } from '@legendapp/state';
import type { ChatConfig, ConversationResponse } from '@/types/api';
import type { GenerationRetry, Message, StreamingMessage, ToolUse } from '@/types/conversation';
import { DEMO_AGENT, demoConversations, getDemoMessages } from '@/democonversations';

export interface PendingTool {
  id: string;
  tooluse: ToolUse;
}

/** A pending tool plus whether the server runs it without asking. */
export interface AnnouncedTool extends PendingTool {
  auto: boolean;
}

/** A structured-input request from the agent (``elicit_pending`` SSE event). */
export interface PendingElicitation {
  id: string;
  type: string;
  prompt: string;
  options?: string[];
  fields?: ElicitFormField[];
  default?: string | boolean | number;
  description?: string;
}

export interface ElicitFormField {
  name: string;
  prompt: string;
  type: string;
  options?: string[] | null;
  required?: boolean;
  default?: string | boolean | number | null;
}

export interface ExecutingTool {
  id: string;
  tooluse: ToolUse;
  startedAt: number;
  partialOutput: string;
}

export type ConversationConnectionStatus =
  // Never connected yet, or intentionally disconnected (e.g. evicted to respect
  // the connection cap, or torn down on page unload). This is the initial state
  // and must NOT surface an alarming "disconnected" banner — no established
  // stream has dropped and no connection attempt has failed.
  | 'idle'
  // A connection attempt is in progress (initial connect). No banner.
  | 'connecting'
  | 'connected'
  // An established stream dropped and is auto-retrying. Shows a banner.
  | 'reconnecting'
  // Genuine failure: the stream dropped or the initial connect failed and
  // retries are exhausted. Shows a banner.
  | 'disconnected';

export interface ConversationState {
  // The conversation data
  data: ConversationResponse;
  // Server that loaded this entry. The store is keyed by bare conversation ID,
  // but IDs are only unique per server, so sidebar rows must check this before
  // reading live state or a cached title for a same-ID conversation on another
  // server. `undefined` means the primary/active server.
  serverId?: string;
  // Whether this conversation is currently generating
  isGenerating: boolean;
  /** Set while the server waits to repeat a failed model request. */
  generationRetry?: GenerationRetry | null;
  // Accepted steering messages still waiting for the next tool boundary
  pendingSteers?: { clientId: string; content: string }[];
  // Whether this conversation has an active event stream
  isConnected: boolean;
  // Generation of the pooled client that owns the current event subscription.
  // Lets an open conversation re-subscribe after a credential-driven client
  // replacement, while a second split-view instance sees the shared value and
  // does not restart the live stream.
  streamClientGeneration?: number | null;
  // Prompt owning the accepted step, shared with every split-view subscriber.
  generationPrompt?: string;
  // Disconnected owner, inactive until the server confirms a running/paused turn.
  // Kept separately so a new send cannot inherit a stale owner.
  disconnectedGenerationPrompt?: string;
  // Candidate awaiting HTTP acceptance; a delayed prior completion transfers
  // ownership here without resurrecting a request that itself completed.
  pendingGenerationPrompt?: string;
  // Terminal SSE/local-stop events invalidate late step HTTP acknowledgments.
  generationRevision?: number;
  // A new generation invalidates approval reconciliation from the previous one.
  toolGenerationRevision?: number;
  // Shared tool/generation transitions invalidate delayed confirmation snapshots.
  toolStateRevision?: number;
  connectionStatus: ConversationConnectionStatus;
  reconnectAttempt: number | null;
  reconnectMaxAttempts: number | null;
  reconnectRetryInMs: number | null;
  reconnectRetryStartedAt: number | null;
  connectionError: string | null;
  // Error message if loading the conversation from the API failed
  loadError: string | null;
  // Any pending tool
  pendingTool: PendingTool | null;
  // Every announced tool the server may still hold, in announcement order.
  // `pendingTool` shows one of these; a message can announce several.
  announcedTools?: AnnouncedTool[];
  // Any pending elicitation (choice/form/text/... question from the agent)
  pendingElicitation: PendingElicitation | null;
  // Invalidates in-flight answers when the stream replaces or clears a question.
  elicitationRevision?: number;
  // An answer POST is in flight. Store-level, so every pane showing this
  // conversation shares one guard instead of one per InlineElicitation.
  elicitationSubmitting?: boolean;
  // Any executing tool
  executingTool: ExecutingTool | null;
  // Whether the turn can still run a tool; isGenerating drops between its steps.
  // Follows the event stream (trackToolTurn), so it also holds in a tab that did
  // not send the prompt.
  toolTurnOpen?: boolean;
  // Result of the most recently completed tool (cleared when next tool starts)
  lastCompletedTool: {
    toolId?: string;
    toolName: string;
    durationMs: number;
    completedAt: number;
    success: boolean;
  } | null;
  // Last received message
  lastMessage?: Message;
  // Whether to show the initial system message
  showInitialSystem: boolean;
  // The chat config.
  // undefined = not yet fetched (show loading skeleton).
  // null = fetch was attempted but failed (show fallback, no skeleton).
  // ChatConfig = successfully fetched.
  chatConfig: ChatConfig | null | undefined;
  // Whether this conversation needs initial step after connecting
  // Used to fix race condition where step() was called before event subscription
  needsInitialStep: boolean;
  // Stream setting captured when creating a placeholder conversation.
  // The initial step starts before chatConfig is always loaded into the store.
  initialStepStream?: boolean;
  // Model the user sent with when creating a placeholder conversation. Shown by
  // the model selector until the real chatConfig arrives, so the pill does not
  // flash a skeleton right after send. chatConfig takes precedence once loaded.
  pendingModel?: string;
  // Currently displayed branch name
  currentBranch: string;
  // Incremented whenever the displayed log is replaced wholesale without a
  // necessarily observable count/offset change (edit, branch switch, reload).
  logRevision: number;
  // Regroup an in-place reply update without invalidating fetched history or row identities.
  stepGroupingRevision?: number;
  // A late attachment POST saved, but server order has not yet been confirmed.
  // Independent of Retry persistence: reposting a saved message is not recovery.
  historyOrderUncertain?: boolean;
  // Max tokens setting for model responses, persisted across operations.
  // Set by ChatInput when sending a message; read by all step() call sites.
  maxTokens?: number;
  // Sampling temperature, persisted across operations. Undefined = provider default.
  temperature?: number;
  // Nucleus sampling top_p, persisted across operations. Undefined = provider default.
  topP?: number;
  // Window metadata: tracks which slice of the full conversation is loaded.
  // Absolute index of log[0] in the full conversation; 0 = full log from start.
  logOffset: number;
  // True when there are older messages that exist before logOffset.
  hasMoreBefore: boolean;
  // False for placeholder/prefetch entries that have not been properly hydrated
  // from the API. Replaces the fragile hasExistingMessages check.
  isWindowHydrated: boolean;
}

// Central store for all conversations
export const conversations$ = observable(new Map<string, ConversationState>());

// Currently selected conversation. Starts empty (no selection) so a normal
// user never has a demo fixture selected before their instance connects.
// MainLayout resolves the real selection from the URL on mount; in demo mode
// the demo conversations are still selectable from the sidebar.
export const selectedConversation$ = observable<string>('');

// Helper functions
export function updateConversation(id: string, update: Partial<ConversationState>) {
  // Note: conversations$.get(id) returns a truthy lazy node even for missing
  // keys, so check the actual value via peek() to detect non-existent entries.
  if (!conversations$.get(id)?.peek()) {
    // Initialize with defaults if conversation doesn't exist
    conversations$.set(id, {
      data: { id, name: '', log: [], logfile: id, branches: {}, workspace: '/default/workspace' },
      isGenerating: false,
      isConnected: false,
      connectionStatus: 'idle',
      reconnectAttempt: null,
      reconnectMaxAttempts: null,
      reconnectRetryInMs: null,
      connectionError: null,
      reconnectRetryStartedAt: null,
      loadError: null,
      pendingTool: null,
      pendingElicitation: null,
      executingTool: null,
      lastCompletedTool: null,
      showInitialSystem: false,
      chatConfig: undefined,
      needsInitialStep: false,
      initialStepStream: undefined,
      currentBranch: 'main',
      logRevision: 0,
      logOffset: 0,
      hasMoreBefore: false,
      isWindowHydrated: false,
    });
  }
  // A retry notice belongs to one running generation; a start or an end drops it.
  // A reconnect snapshot that only confirms the running generation keeps it.
  if (
    'isGenerating' in update &&
    update.isGenerating !== conversations$.get(id)?.isGenerating.peek()
  ) {
    update = { ...update, generationRetry: null };
  }
  if ('isGenerating' in update || 'pendingTool' in update || 'executingTool' in update) {
    update = {
      ...update,
      toolStateRevision: (conversations$.get(id)?.toolStateRevision.peek() ?? 0) + 1,
    };
  }
  // mergeIntoObservable treats an undefined value as "delete this key". `data`
  // is required, so a stray `{ data: undefined }` (e.g. an API call resolving
  // to undefined) would wipe it and leave a dataless entry that crashes every
  // reader. Drop it from the merge so existing/default data is preserved.
  if ('data' in update && update.data === undefined) {
    const { data: _ignored, ...rest } = update;
    mergeIntoObservable(conversations$.get(id), rest);
  } else {
    mergeIntoObservable(conversations$.get(id), update);
  }
}

export function addMessage(id: string, message: Message | StreamingMessage) {
  const conv = conversations$.get(id);
  if (conv) {
    // New rows always belong to main (the server appends there), never to a
    // backup branch that happens to be shown (gptme/gptme#6800).
    showMainForLiveEvent(id);
    conv.data.log.push(message);
  }
}

/** True while a send, stream or tool run can still write to the shown log. Live writers target data.log, so leaving main now would freeze the
 *  in-flight row in the main snapshot and send later events to another branch
 *  (gptme/gptme#6800). A settled failure (`failed`, Retry persistence
 *  `unknown`) is not in flight: nothing writes to it until the user acts.
 *
 *  `pendingGenerationPrompt` covers the window after a prompt is marked `sent`
 *  but before the first SSE event sets `isGenerating`: the step HTTP request is
 *  still outstanding, and its failure writes the inline error and Retry to the
 *  shown log. */
export function hasLiveLogWrites(id: string): boolean {
  const conv = conversations$.get(id);
  if (!conv?.peek()) return false;
  return (
    conv.isGenerating.peek() ||
    conv.executingTool.peek() !== null ||
    conv.pendingGenerationPrompt.peek() !== undefined ||
    (conv.data.log.peek() ?? []).some((message) => message._status === 'pending')
  );
}

/** Like showMainForLiveEvent, but only while a turn is open. Transport errors
 *  on an idle conversation have no main row to clean up, so they leave the
 *  branch the user is browsing alone. */
export function showMainForOpenTurn(id: string) {
  const conv = conversations$.get(id);
  if (
    conv?.isGenerating.peek() ||
    conv?.generationPrompt.peek() !== undefined ||
    conv?.pendingGenerationPrompt.peek() !== undefined
  ) {
    showMainForLiveEvent(id);
  }
}

/** Why the user may not switch to `branch` right now, or null when it is safe.
 *  Returning to main is always allowed (gptme/gptme#6800). */
export function branchSwitchBlockReason(
  id: string,
  branch: string
): { title: string; description: string } | null {
  if (branch === 'main' || conversations$.get(id)?.currentBranch.peek() === branch) return null;
  if (!hasLiveLogWrites(id)) return null;
  return {
    title: 'Response in progress',
    description: 'Wait for the current message or response to finish before switching branches.',
  };
}

/** Show main before a live event writes to the displayed log. Live events
 *  (stream start, tokens, added messages, sends) always belong to main; while a
 *  backup branch is shown they would otherwise land in that branch's view and
 *  be dropped when the user returns to main (gptme/gptme#6800). */
export function showMainForLiveEvent(id: string) {
  const conv = conversations$.get(id);
  if (!conv?.peek() || conv.currentBranch.peek() === 'main') return;
  setCurrentBranch(id, 'main');
}

/** Update the _status of the last message with the given timestamp */
export function setMessageStatus(
  id: string,
  timestamp: string,
  status: 'pending' | 'sent' | 'failed',
  error?: string
) {
  const conv = conversations$.get(id);
  if (!conv) return;
  // Rows are looked up in the shown log, and live rows belong to main. Do not
  // rely on hasLiveLogWrites() having kept the user off a backup branch.
  showMainForLiveEvent(id);
  const log = conv.data.log.get();
  // Find the message by timestamp (searching from end since it's usually the latest)
  for (let i = log.length - 1; i >= 0; i--) {
    if (log[i].timestamp === timestamp) {
      conv.data.log[i]._status.set(status);
      if (error !== undefined) {
        conv.data.log[i]._error.set(error);
      }
      break;
    }
  }
}

/** Remove a message by timestamp */
export function removeMessage(id: string, timestamp: string) {
  const conv = conversations$.get(id);
  if (!conv) return;
  showMainForLiveEvent(id); // same reason as setMessageStatus
  const log = conv.data.log.get();
  const idx = log.findIndex((m) => m.timestamp === timestamp);
  if (idx !== -1) {
    conv.data.log.splice(idx, 1);
  }
}

/**
 * A step that ends without a reply (the model had nothing to add to a tool's
 * result) would leave its placeholder saying "Thinking...".
 */
export function removeEmptyPlaceholder(id: string) {
  showMainForLiveEvent(id); // same reason as setMessageStatus
  const log$ = conversations$.get(id)?.data.log;
  const log = log$?.peek() ?? [];
  const unanswered = [...log]
    .reverse()
    .find((message) => 'isComplete' in message && !message.isComplete);
  // Not by timestamp: the prompt before it can be from the same millisecond.
  if (unanswered?.content === '') log$?.splice(log.indexOf(unanswered), 1);
}

/** Steering messages the server accepted but has not added to the log yet. */
export function addPendingSteer(id: string, content: string, clientId: string) {
  const conv = conversations$.get(id);
  if (!conv) return;
  const pending = conv.pendingSteers.peek() ?? [];
  if (!pending.some((item) => item.clientId === clientId)) {
    conv.pendingSteers.set([...pending, { clientId, content }]);
  }
}

/** Only claim a delivery when it matches a steer from this client. */
export function removePendingSteer(id: string, content: string, clientId?: string): boolean {
  const conv = conversations$.get(id);
  const pending = conv?.pendingSteers.peek();
  if (!conv || !pending) return false;
  // Older servers return only the trimmed text.
  const index = pending.findIndex((item) =>
    clientId ? item.clientId === clientId : item.content.trim() === content.trim()
  );
  if (index < 0) return false;
  conv.pendingSteers.set(pending.filter((_, i) => i !== index));
  return true;
}

export function setGenerationRetry(id: string, generationRetry: GenerationRetry | null) {
  // Called for every streamed token, so write only when there is something to change.
  if (generationRetry || conversations$.get(id)?.generationRetry?.peek()) {
    updateConversation(id, { generationRetry });
  }
}

export function setGenerating(id: string, isGenerating: boolean) {
  updateConversation(id, { isGenerating });
}

export function setConnected(id: string, isConnected: boolean) {
  updateConversation(id, {
    isConnected,
    // A false here means an *intentional* teardown (evicting a background
    // conversation to respect the connection cap, or closing the stream on page
    // unload) — not a failure. Treat it as 'idle' so re-opening reconnects
    // cleanly without flashing the "disconnected" banner. Genuine drops/failures
    // come through setConnectionStatus(id, 'disconnected', ...) instead.
    connectionStatus: isConnected ? 'connected' : 'idle',
    reconnectAttempt: null,
    reconnectMaxAttempts: null,
    reconnectRetryInMs: null,
    connectionError: null,
  });
}

export function setConnectionStatus(
  id: string,
  status: ConversationConnectionStatus,
  options?: {
    attempt?: number;
    maxAttempts?: number;
    retryInMs?: number;
    error?: string | null;
  }
) {
  updateConversation(id, {
    isConnected: status === 'connected',
    connectionStatus: status,
    reconnectAttempt: options?.attempt ?? null,
    reconnectMaxAttempts: options?.maxAttempts ?? null,
    reconnectRetryInMs: options?.retryInMs ?? null,
    reconnectRetryStartedAt: status === 'reconnecting' && options?.retryInMs ? Date.now() : null,
    connectionError: options?.error ?? null,
  });
}

export function setPendingTool(id: string, toolId: string | null, tooluse: ToolUse | null) {
  updateConversation(id, {
    pendingTool: toolId && tooluse ? { id: toolId, tooluse } : null,
  });
}

export function setAnnouncedTools(id: string, tools: AnnouncedTool[]) {
  // updateConversation() merges in place, which would rewrite these entries and
  // any tool-use object they share with the pendingTool card.
  conversations$
    .get(id)
    ?.announcedTools?.set(tools.map((tool) => ({ ...tool, tooluse: { ...tool.tooluse } })));
}

/** Show the oldest approval the user has not answered, if no card is up. */
export function showNextApproval(id: string) {
  const conversation = conversations$.get(id);
  if (conversation?.pendingTool.peek()) return;
  const next = conversation?.announcedTools?.peek()?.find((tool) => !tool.auto);
  if (!next) return;
  updateConversation(id, {
    isGenerating: false,
    pendingTool: { id: next.id, tooluse: { ...next.tooluse } },
  });
}

/** Forget a tool that started, was skipped, or was already handled. */
export function dropAnnouncedTool(id: string, toolId: string) {
  const tools = conversations$.get(id)?.announcedTools?.peek() ?? [];
  if (tools.some((tool) => tool.id === toolId)) {
    setAnnouncedTools(
      id,
      tools.filter((tool) => tool.id !== toolId)
    );
  }
}

// Approvals answered here or by another viewer, by tool id: a tool skipped here
// may already run because another viewer approved it. Kept apart from
// announcedTools, which holds only what the server still waits on: after a Skip
// no start follows, and a leftover there would keep the turn from settling.
// Most never start, so only the latest are kept.
const answeredTools = new Map<string, ToolUse>();
const MAX_ANSWERED_TOOLS = 20;

/** Drop an answered approval, but remember its tool in case it starts anyway. */
export function markAnswered(id: string, toolId: string, tooluse: ToolUse) {
  dropAnnouncedTool(id, toolId);
  answeredTools.delete(toolId);
  answeredTools.set(toolId, tooluse);
  if (answeredTools.size > MAX_ANSWERED_TOOLS) {
    answeredTools.delete(answeredTools.keys().next().value!);
  }
}

/** Take the tool-use of a tool that starts now, if this page knows it. */
export function takeStartingTool(id: string, toolId: string): ToolUse | undefined {
  const tools = conversations$.get(id)?.announcedTools?.peek() ?? [];
  const tooluse = tools.find((tool) => tool.id === toolId)?.tooluse ?? answeredTools.get(toolId);
  dropAnnouncedTool(id, toolId);
  answeredTools.delete(toolId);
  return tooluse;
}

export function setPendingElicitation(id: string, elicitation: PendingElicitation | null) {
  updateConversation(id, {
    pendingElicitation: elicitation,
    elicitationRevision: (conversations$.get(id)?.elicitationRevision.peek() ?? 0) + 1,
    // A replaced/cleared question cannot still have an answer in flight from
    // its predecessor, so never inherit a stuck guard.
    elicitationSubmitting: false,
  });
}

/**
 * Marks an elicitation answer as in flight for a conversation.
 *
 * Kept in the store rather than component state so that two panes showing the
 * same conversation (split view can open the same id in both panes) share one
 * guard: the second pane's controls disable instead of issuing a duplicate
 * POST for the same elicit_id.
 */
export function setElicitationSubmitting(id: string, submitting: boolean) {
  updateConversation(id, { elicitationSubmitting: submitting });
}

export function setExecutingTool(
  id: string,
  toolId: string | null,
  tooluse: ToolUse | null,
  startedAt?: number
) {
  const update: Partial<ConversationState> = {
    executingTool:
      toolId && tooluse
        ? { id: toolId, tooluse, startedAt: startedAt ?? Date.now(), partialOutput: '' }
        : null,
  };
  if (toolId) {
    // Clear the completion badge when a new tool starts executing
    update.lastCompletedTool = null;
  }
  updateConversation(id, update);
}

export function setToolOutput(id: string, output: string) {
  const conversation = conversations$.get(id);
  if (!conversation) return;
  const executing = conversation.executingTool.get();
  if (!executing) return;
  conversation.executingTool.set({
    ...executing,
    partialOutput: (executing.partialOutput || '') + output,
  });
}

export function setToolComplete(
  id: string,
  toolName: string,
  durationMs: number,
  success: boolean
) {
  updateConversation(id, {
    executingTool: null,
    lastCompletedTool: {
      toolId: conversations$.get(id)?.executingTool.peek()?.id,
      toolName,
      durationMs,
      completedAt: Date.now(),
      success,
    },
  });
}

// Initialize a new conversation in the store
export function initConversation(
  id: string,
  data?: ConversationResponse,
  options?: { needsInitialStep?: boolean; initialStepStream?: boolean; pendingModel?: string }
) {
  const initial: ConversationState = {
    toolStateRevision: (conversations$.get(id)?.toolStateRevision.peek() ?? 0) + 1,
    data: data || {
      id,
      name: '',
      log: [],
      logfile: id,
      branches: {},
      workspace: '/default/workspace',
    },
    isGenerating: false,
    isConnected: false,
    connectionStatus: 'idle',
    reconnectAttempt: null,
    reconnectMaxAttempts: null,
    reconnectRetryInMs: null,
    connectionError: null,
    reconnectRetryStartedAt: null,
    loadError: null,
    pendingTool: null,
    pendingElicitation: null,
    executingTool: null,
    lastCompletedTool: null,
    showInitialSystem: false,
    chatConfig: undefined,
    needsInitialStep: options?.needsInitialStep ?? false,
    initialStepStream: options?.initialStepStream,
    pendingModel: options?.pendingModel,
    currentBranch: 'main',
    logRevision: 0,
    logOffset: 0,
    hasMoreBefore: false,
    // Treat pre-supplied data (e.g. demo conversations) as hydrated;
    // placeholder conversations created without data are NOT hydrated.
    isWindowHydrated: data !== undefined,
  };
  conversations$.set(id, initial);
}

export function setNeedsInitialStep(id: string, needsInitialStep: boolean) {
  updateConversation(id, { needsInitialStep });
}

export function clearInitialStepState(id: string) {
  const conversation = conversations$.get(id);
  if (!conversation) return;

  batch(() => {
    conversation.needsInitialStep.set(false);
    conversation.initialStepStream.delete();
  });
}

export function setMaxTokens(id: string, maxTokens: number | undefined) {
  updateConversation(id, { maxTokens });
}

export function setTemperature(id: string, temperature: number | undefined) {
  updateConversation(id, { temperature });
}

export function setTopP(id: string, topP: number | undefined) {
  updateConversation(id, { topP });
}

// Index translation helpers — all server-bound ops and index-keyed maps use absolute indices.
export function toAbsoluteIndex(logOffset: number, localIndex: number): number {
  return logOffset + localIndex;
}
export function toLocalIndex(logOffset: number, absoluteIndex: number): number {
  return absoluteIndex - logOffset;
}

// Update conversation data in the store, extracting window metadata from the response.
// 'before' in a paged response = absolute index of log[0] when has_more=true.
/** The content of a demo conversation, undefined for any other. */
export function getDemoData(id: string): ConversationResponse | undefined {
  const demoConv = demoConversations.find((conv) => conv.id === id);
  if (!demoConv) return undefined;
  return {
    id,
    name: demoConv.name,
    log: getDemoMessages(id),
    logfile: id,
    branches: {},
    workspace: demoConv.workspace || '/demo/workspace',
    agent: DEMO_AGENT,
  };
}

export function updateConversationData(id: string, data: ConversationResponse) {
  const conv = conversations$.get(id);
  if (!conv) return;
  // Derive offset: server sets 'before = start' only when has_more (start > 0).
  const logOffset = data.has_more ? (data.before ?? 0) : 0;
  batch(() => {
    conv.data.set(data);
    conv.historyOrderUncertain.set(false);
    conv.logRevision.set((revision) => revision + 1);
    conv.logOffset.set(logOffset);
    conv.hasMoreBefore.set(data.has_more ?? false);
    conv.isWindowHydrated.set(true);
  });
}

/** Switch to a different branch, updating the displayed log.
 *  Leaving for a backup branch is refused while live writes are in flight
 *  (see hasLiveLogWrites); returning to main is always allowed. */
export function setCurrentBranch(id: string, branch: string) {
  const conv = conversations$.get(id);
  if (!conv) return;
  const branches = conv.data.branches?.get();
  if (!branches || !branches[branch]) return;
  if (branch !== 'main' && hasLiveLogWrites(id)) return;
  // Sends, streaming and SSE append to data.log only, so branches.main goes
  // stale after load. Save the live main log before leaving it; a windowed log
  // keeps the snapshot's older messages before logOffset.
  let nextBranches = branches;
  if (conv.currentBranch.get() === 'main' && branch !== 'main') {
    const olderMessages = (branches.main ?? []).slice(0, conv.logOffset.get());
    nextBranches = {
      ...branches,
      main: [...olderMessages, ...conv.data.log.get()],
    };
  }
  // Reset window metadata: branch logs are always full logs, never windowed.
  batch(() => {
    if (nextBranches !== branches) conv.data.branches.set(nextBranches);
    conv.currentBranch.set(branch);
    // Copy the messages too, not just the array: field writes through
    // data.log[i] (interrupt/error/status) would otherwise land in the snapshot.
    conv.data.log.set(nextBranches[branch].map((message) => ({ ...message })));
    conv.logRevision.set((revision) => revision + 1);
    conv.logOffset.set(0);
    conv.hasMoreBefore.set(false);
    conv.isWindowHydrated.set(true);
  });
}

/** User-initiated branch pick: re-selecting the shown branch is a no-op.
 *  setCurrentBranch replaces data.log with the stored snapshot, which would drop
 *  messages added since load when the shown branch is main. */
export function selectBranch(id: string, branch: string) {
  if (conversations$.get(id)?.currentBranch.get() === branch) return;
  setCurrentBranch(id, branch);
}

/** Replace the entire log (used after server-side edit).
 *  Server mutations (edit/delete/rerun) return the full log, so window metadata
 *  is reset to a full-log state (offset=0, no older messages). */
export function replaceLog(id: string, log: Message[]) {
  const conv = conversations$.get(id);
  if (!conv) return;
  batch(() => {
    conv.data.log.set(log);
    conv.logRevision.set((revision) => revision + 1);
    conv.logOffset.set(0);
    conv.hasMoreBefore.set(false);
    conv.isWindowHydrated.set(true);
  });
}

/** Replace the displayed log while keeping explicit window metadata.
 *  Used by the reconnect resync, which may splice a fresh server window onto
 *  older pages the user already loaded. */
export function replaceLogWindow(
  id: string,
  log: Message[],
  logOffset: number,
  hasMoreBefore: boolean
) {
  const conv = conversations$.get(id);
  if (!conv) return;
  batch(() => {
    conv.data.log.set(log);
    conv.logRevision.set((revision) => revision + 1);
    conv.logOffset.set(logOffset);
    conv.hasMoreBefore.set(hasMoreBefore);
    conv.isWindowHydrated.set(true);
  });
}

/** Prepend an older page of messages (for "load older" UX in Slice 2).
 *  Updates logOffset and hasMoreBefore to reflect the newly extended window. */
export function prependLogPage(
  id: string,
  olderLog: Message[],
  olderOffset: number,
  hasMoreBefore: boolean
) {
  const conv = conversations$.get(id);
  if (!conv) return;
  const currentLog = conv.data.log.get() as Message[];
  batch(() => {
    conv.data.log.set([...olderLog, ...currentLog]);
    conv.logOffset.set(olderOffset);
    conv.hasMoreBefore.set(hasMoreBefore);
  });
}

/** Update branch data */
export function updateBranches(id: string, branches: Record<string, Message[]>) {
  const conv = conversations$.get(id);
  if (!conv) return;
  conv.data.branches.set(branches);
}

// Update conversation name in the store
export function updateConversationName(id: string, name: string) {
  const conv = conversations$.get(id);
  if (conv?.data) {
    conv.data.name.set(name);
    console.log(`[conversations] Updated conversation name: ${id} -> "${name}"`);
  }
}

// Initialize conversations with their data
export async function initializeConversations(
  api: { getConversation: (id: string) => Promise<ConversationResponse> },
  conversationIds: string[],
  limit: number = 10
) {
  // Initialize all conversations in store first
  conversationIds.forEach((id) => {
    if (!conversations$.get(id)) {
      // Check if this is a demo conversation
      const demoData = getDemoData(id);
      if (demoData) {
        initConversation(id, demoData);
        return;
      }
      initConversation(id);
    }
  });

  // Then load data for the first N non-demo conversations
  const toLoad = conversationIds
    .filter((id) => !demoConversations.some((conv) => conv.id === id))
    .slice(0, limit);

  if (toLoad.length === 0) {
    console.log('[conversations] No non-demo conversations to load');
    return;
  }

  console.log(`[conversations] Loading ${toLoad.length} conversations into store`);

  // Load conversations in parallel
  const results = await Promise.allSettled(
    toLoad.map(async (id) => {
      try {
        const data = await api.getConversation(id);
        updateConversationData(id, data);
        return id;
      } catch (error) {
        console.error(`Failed to load conversation ${id}:`, error);
        throw error;
      }
    })
  );

  // Log results
  const succeeded = results.filter(
    (r): r is PromiseFulfilledResult<string> => r.status === 'fulfilled'
  );
  const failed = results.filter((r): r is PromiseRejectedResult => r.status === 'rejected');

  if (succeeded.length) {
    console.log(
      `[conversations] Loaded ${succeeded.length} conversations:`,
      succeeded.map((r) => r.value)
    );
  }
  if (failed.length) {
    console.warn(
      `[conversations] Failed to load ${failed.length} conversations:`,
      failed.map((r) => r.reason)
    );
  }
}
