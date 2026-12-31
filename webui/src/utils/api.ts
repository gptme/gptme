import type { ProjectPermission } from '@/components/settings/ProjectPermissions';
import { type CreateAgentResponse, type CreateAgentRequest } from '@/components/CreateAgentDialog';
import type {
  ActiveSession,
  ApiError,
  ApiErrorDetails,
  ApprovalPolicy,
  ChatConfig,
  ConversationResponse,
  CreateConversationRequest,
  ExternalSessionCatalogItem,
  ExternalSessionDetail,
  SessionCatalogQuery,
  SessionCatalogResponse,
  SendMessageRequest,
  ServerHealth,
  ServerInfo,
  SkillListResponse,
  UserInfo,
  VoiceSessionTicket,
  VoiceStatus,
} from '@/types/api';
import type { ConversationSummary, GenerationRetry, Message, ToolUse } from '@/types/conversation';
import type { PendingElicitation } from '@/stores/conversations';
import { hasAssistantReplyAfter } from '@/utils/assistantReply';
import { getApiBaseUrl } from '@/utils/connectionConfig';
import {
  CLOUD_SIGN_IN_ENDED,
  cloudSignInExpired,
  hasAppPass,
  isSignInEnded,
  storeStreamToken,
  streamTokenRunsOut,
  streamTokenUrl,
} from '@/utils/cloudSession';
import { isTauriAndroid } from '@/utils/tauri';
import { getTargetAddressSpace, isLocalUrl, withLocalAddressSpace } from '@/utils/addressSpace';
import {
  displayNameFromId,
  generateConversationId,
  rememberConversationIds,
} from '@/utils/conversationId';
import { emitServerApprovedTool } from '@/lib/hostAnalytics';
import { type Observable } from '@legendapp/state';
import { batch, observable } from '@legendapp/state';
import {
  initConversation,
  setGenerating,
  setMaxTokens,
  setTemperature,
  setTopP,
  clearInitialStepState,
  replaceLog,
  replaceLogWindow,
  removeMessage,
  addMessage,
  updateBranches,
  updateConversation,
  setConnected,
  conversations$,
} from '@/stores/conversations';

// Add DOM types
type RequestInit = globalThis.RequestInit;
type Response = globalThis.Response;
type HeadersInit = globalThis.HeadersInit;

export interface AudioTranscriptionResponse {
  text: string;
  model: string;
  usage?: Record<string, number> | null;
}

// Error type for API client
export class ApiClientError extends Error {
  status?: number;
  code?: string;
  type?: string;
  details?: ApiErrorDetails;

  constructor(
    message: string,
    status?: number,
    options?: {
      code?: string;
      type?: string;
      details?: ApiErrorDetails;
    }
  ) {
    super(message);
    this.status = status;
    this.code = options?.code;
    this.type = options?.type;
    this.details = options?.details;
    this.name = 'ApiClientError';
  }

  static isApiError(error: unknown): error is ApiClientError {
    return error instanceof ApiClientError;
  }
}

/** Upload failed before message persistence; keep the draft for deliberate retry. */
export class AttachmentUploadError extends Error {
  cause: unknown;

  constructor(cause: unknown) {
    super('Attached files could not be uploaded. Check the files and try Send again.');
    this.cause = cause;
    this.name = 'AttachmentUploadError';
  }
}

// Returns undefined for unset / default '.' workspace so the server can apply
// its own @log (isolated per-conversation) default. Explicit non-default paths
// (e.g. '/workspace/project') are passed through unchanged.
function requestWorkspace(workspace?: string): string | undefined {
  if (!workspace || workspace === '.') {
    return undefined;
  }
  return workspace;
}

function conversationHasOtherMessages(conversationId: string, timestamp: string): boolean {
  const log = conversations$.get(conversationId)?.data.log.get() ?? [];
  return log.some((entry) => entry.timestamp !== timestamp);
}

function currentLogRevision(conversationId: string): number {
  return conversations$.get(conversationId)?.logRevision.get() ?? 0;
}

/** The server pings every 15 s; three missed pings mean the connection is dead. */
const EVENT_STREAM_SILENCE_MS = 45_000;
/** Time for a request sent before the event stream reconnected to still get its answer. */
const ANSWER_AFTER_RECONNECT_MS = 10_000;

/**
 * Verbose event-stream logging (keep-alive pings). Enable from the browser
 * console with `localStorage.setItem('gptme:debug-events', '1')`.
 */
function isEventDebugEnabled(): boolean {
  try {
    return globalThis.localStorage?.getItem('gptme:debug-events') === '1';
  } catch {
    return false;
  }
}

/** The id a message was sent with. Older servers don't save it. */
const sendIdOf = (message: Message) => message._sendId ?? message.metadata?.client_id;

/** The same message by its id, even if a window edited its text since. */
const sameSend = (a: Message, b: Message) => !!sendIdOf(a) && sendIdOf(a) === sendIdOf(b);

export function sameLogMessage(a: Message, b: Message): boolean {
  const [aId, bId] = [sendIdOf(a), sendIdOf(b)];
  if (aId && bId) return aId === bId;
  // A prompt sent from here keeps its own timestamp; the server saved it under another.
  const [at, bt] = [a._savedAt ?? a.timestamp, b._savedAt ?? b.timestamp];
  if (at === undefined || bt === undefined) return false;
  // Date.parse normalizes timezone/formatting but drops sub-millisecond digits.
  // Preserve those digits too: Python logs can contain microsecond timestamps.
  const remainder = (timestamp: string) =>
    (timestamp.match(/\.(\d+)/)?.[1] ?? '').slice(3).replace(/0+$/, '');
  return a.role === b.role && Date.parse(at) === Date.parse(bt) && remainder(at) === remainder(bt);
}

/** The server's log with what this window knows about its rows, then the local rows it lacks. */
export function mergeAuthoritativeLogPrefix(
  conversationId: string,
  snapshot: Message[]
): Message[] {
  // A chat opened by its address has no log here yet.
  const local = conversations$.get(conversationId)?.data.log.get() ?? [];
  return [
    ...snapshot.map((entry, snapshotIndex) => {
      const previous = local.find((candidate) => sameLogMessage(candidate, entry));
      // Preserve the local identity spelling used by in-flight status updates.
      // The server may serialize the same instant with different precision/zone.
      if (!previous) return entry;
      const stepAnswered =
        previous._status === 'failed' &&
        previous._retry?.stepUnconfirmed &&
        hasAssistantReplyAfter(snapshot, snapshotIndex, previous._retry.continuation);
      const retry =
        stepAnswered && previous._retry
          ? (({ stepUnconfirmed: _drop, ...rest }) => rest)(previous._retry)
          : previous._retry;
      return {
        ...previous,
        ...entry,
        timestamp: previous.timestamp,
        ...(stepAnswered
          ? { _status: 'sent' as const, _error: '', _retry: retry }
          : previous._status
            ? { _status: previous._status }
            : {}),
        ...('isComplete' in previous && previous.isComplete === false
          ? { content: previous.content, isComplete: false }
          : {}),
      };
    }),
    ...local.filter((entry) => !snapshot.some((saved) => sameLogMessage(entry, saved))),
  ];
}

/** Per-conversation reconnect resync state (see ApiClient.resyncLogAfterReconnect). */
interface LogResync {
  rerun: boolean;
  epoch: number;
  running: Promise<void>;
  /** Timeouts already retried by this resync loop (bounded). */
  timeouts: number;
  /** Snapshots thrown away because the log changed meanwhile (bounded). */
  stale: number;
  /** The last attempt brought no usable history. */
  missed: boolean;
}

/** Snapshots a changing log may outdate before the resync waits a moment. */
const RECONNECT_RESYNC_MAX_STALE = 3;

/** Waits before the history is asked for again: 3 s, doubling, at most a minute. */
const RESYNC_AGAIN_DELAY_MS = 3000;
const RESYNC_AGAIN_MAX_DELAY_MS = 60_000;
const RESYNC_AGAIN_MAX_ATTEMPTS = 10;

/** Window size for the reconnect resync; matches the initial conversation load. */
const RECONNECT_RESYNC_LIMIT = 50;

/**
 * Deadline for the reconnect resync's history request. A stalled server or
 * proxy must not hold the recovery (and every later reconnect queued behind
 * it) open indefinitely; the next reconnect retries the resync.
 */
const RECONNECT_RESYNC_TIMEOUT_MS = 10_000;

/**
 * A timed-out resync is retried this many times before the recovery gives up
 * until the next reconnect: the history fetch is the only way events persisted
 * during the outage come back, so a slow server must not silently lose them.
 */
const RECONNECT_RESYNC_MAX_TIMEOUT_RETRIES = 2;

/** Shown with Retry, which then only asks for the reply. */
export const SAVED_BUT_UNFINISHED = 'Message saved, but sending it did not finish';

/**
 * Settle prompts whose save could not be confirmed (the answer to the POST was
 * lost), now that the server has shown its log: `saved`, or `rejected`, which
 * offers Retry. The server saves the id a prompt was sent with. A row without one
 * (from an older server) has only the server's own time, so look for the same text
 * after the last row both sides know, past earlier prompts with that text.
 */
function settleUnconfirmedPrompts(
  local: Message[],
  snapshot: Message[],
  options: { fromStart: boolean; pendingAtStart?: Message[] }
): Message[] {
  const samePrompt = (a: Message, b: Message) =>
    a.role === b.role &&
    a.content === b.content &&
    JSON.stringify(a.files ?? []) === JSON.stringify(b.files ?? []);
  return local.map((entry, index) => {
    if (entry._status !== 'failed') return entry;
    if (entry._retry?.stepUnconfirmed) {
      const at = snapshot.findIndex(
        (saved) =>
          sameLogMessage(entry, saved) ||
          (entry._savedAt !== undefined &&
            sameLogMessage({ ...entry, timestamp: entry._savedAt }, saved))
      );
      if (at < 0) return entry;
      const answered = hasAssistantReplyAfter(snapshot, at, entry._retry.continuation);
      if (!answered) return entry;
      const { stepUnconfirmed: _drop, ...retry } = entry._retry;
      return {
        ...entry,
        _retry: retry,
        _status: 'sent',
        _error: '',
      };
    }
    if (entry._retry?.persistence !== 'unknown') return entry;
    // Still being sent when the snapshot was requested: it may predate the save.
    if (options.pendingAtStart?.includes(entry)) return entry;
    let at = snapshot.findIndex(
      (saved) =>
        sameSend(entry, saved) || (sameLogMessage(entry, saved) && samePrompt(entry, saved))
    );
    if (at < 0) {
      let known = -1;
      let before = index - 1;
      for (; before >= 0; before--) {
        const row = local[before];
        known = snapshot.findIndex((saved) => sameLogMessage(row, saved) && samePrompt(row, saved));
        if (known >= 0) break;
      }
      if (known < 0 && !options.fromStart) return entry;
      const earlier = local
        .slice(before + 1, index)
        .filter(
          (row) =>
            samePrompt(row, entry) &&
            row._retry?.persistence !== 'rejected' &&
            !snapshot.some((saved) => sameSend(row, saved))
        ).length;
      // A row with an id was compared above: it is another window's message.
      const candidates = [...snapshot.keys()].filter(
        (key) =>
          key > known && !snapshot[key].metadata?.client_id && samePrompt(snapshot[key], entry)
      );
      at = candidates[earlier] ?? -1;
    }
    if (at < 0) return { ...entry, _retry: { ...entry._retry, persistence: 'rejected' } };
    const answered = snapshot.slice(at + 1).some((saved) => saved.role === 'assistant');
    return {
      ...entry,
      timestamp: snapshot[at].timestamp,
      _retry: { ...entry._retry, persistence: 'saved' },
      _status: answered ? 'sent' : 'failed',
      _error: answered ? '' : SAVED_BUT_UNFINISHED,
    };
  });
}

/**
 * Merge a fresh server window into the local log after an event-stream
 * reconnect. The snapshot recovers persisted changes that replay missed.
 *
 * - When the local log contains the snapshot's first message at the same
 *   server index (`localOffset + anchor === snapshot start`), older pages the
 *   user loaded are kept and the snapshot replaces everything from there on.
 *   An index mismatch means history shifted (e.g. a peer deleted a message),
 *   so the kept rows would carry wrong indices for edit/delete.
 * - Otherwise the snapshot becomes the new window (`window` is returned so the
 *   caller resets pagination).
 * - Local rows absent from the snapshot survive only when they are unsaved
 *   prompts or the last `arrivedCount` rows, which arrived over the new stream
 *   while the request was in flight. An incomplete assistant survives only
 *   while generation is still running; otherwise the server has finished (or
 *   dropped) it. An incomplete partial whose saved reply the server already
 *   finished (a later row follows it) is dropped: the server moved on, and
 *   keeping the prefix would show the reply twice. Any other absent complete
 *   row was deleted by another client and is dropped rather than resurrected
 *   at a fabricated position.
 */
export function mergeReconnectSnapshot(
  localLog: Message[],
  snapshot: Message[],
  options: {
    generating: boolean;
    localOffset: number;
    snapshotOffset: number;
    snapshotHasMore: boolean;
    arrivedCount: number;
    /** Prompts that were still unsaved when the request started: the snapshot
     *  may predate their save even if they are marked `sent` by now. */
    pendingAtStart?: Message[];
    /** The local rows (by identity) when the request started. A row not among
     *  them was added or replaced while the request was in flight (e.g. a
     *  reply completed by generation_complete), so the snapshot may predate it. */
    startRows?: Message[];
  }
): { log: Message[]; window?: { logOffset: number; hasMoreBefore: boolean } } {
  const local = settleUnconfirmedPrompts(localLog, snapshot, {
    fromStart: !options.snapshotHasMore,
    pendingAtStart: options.pendingAtStart,
  });
  const isIncomplete = (entry: Message) => 'isComplete' in entry && entry.isComplete === false;
  const matches = (entry: Message, saved: Message) => {
    const unsavedPrompt =
      entry.role === 'user' &&
      (entry._status === 'pending' ||
        (entry._status === 'failed' && entry._retry?.persistence !== 'saved') ||
        options.pendingAtStart?.some((prompt) => prompt === entry));
    // A timestamp is not a server identity for a local unsaved prompt. A
    // colliding peer prompt must not inherit its Retry state or swallow it.
    if (
      unsavedPrompt &&
      !sameSend(entry, saved) &&
      (entry.content !== saved.content ||
        JSON.stringify(entry.files ?? []) !== JSON.stringify(saved.files ?? []))
    ) {
      return false;
    }
    return (
      sameLogMessage(entry, saved) ||
      (!entry.timestamp && entry.role === saved.role && entry.content === saved.content)
    );
  };
  // While generating, the snapshot may already hold the saved copy of the
  // reply the stream is still filling (generation_complete not yet received).
  // Pair the partial with that row so it keeps the stream's identity instead
  // of surviving next to it and being completed into a duplicate.
  const folded = new Map<number, Message>();
  // A partial whose saved copy the server already finished and moved past: a
  // tool ran (or a later turn was written) after it, so the local copy is a
  // stale prefix and keeping it would show the reply twice.
  const superseded = new Set<Message>();
  const startRows = options.startRows ? new Set(options.startRows) : undefined;
  if (options.generating) {
    const lastAssistant = snapshot.map((entry) => entry.role).lastIndexOf('assistant');
    // Only the tail can be the reply the server is still writing. Anything
    // after the saved assistant means it is complete and generation moved on
    // to a new message, which the resync does not observe (`generation_started`
    // for it is not replayed), so folding would hand the partial's timestamp to
    // a finished row and let the new reply's tokens overwrite it.
    const isTail = lastAssistant === snapshot.length - 1;
    local.forEach((entry, index) => {
      if (lastAssistant < 0 || entry.role !== 'assistant' || !isIncomplete(entry)) return;
      // A reply that started while the fetch was in flight is new: it can only
      // look like an older saved reply (empty placeholder, shared opening text)
      // by accident, so folding or dropping it would strand its later tokens.
      if (startRows && !startRows.has(entry)) return;
      if (snapshot.some((saved) => matches(entry, saved))) return;
      const saved = snapshot[lastAssistant];
      if (folded.has(lastAssistant) || !saved.content.startsWith(entry.content)) return;
      if (local.some((candidate) => matches(candidate, saved))) return;
      // The saved reply must come after the row the partial followed locally.
      const before = index > 0 ? snapshot.findIndex((row) => matches(local[index - 1], row)) : -1;
      if (index > 0 && before < 0) return;
      if (before >= lastAssistant) return;
      if (isTail) folded.set(lastAssistant, entry);
      else superseded.add(entry);
    });
  }
  const foldedRows = new Set(folded.values());
  const inSnapshot = (entry: Message) =>
    foldedRows.has(entry) || snapshot.some((saved) => matches(entry, saved));
  const pendingAtStart = options.pendingAtStart ?? [];
  const merged = snapshot.map((entry, snapshotIndex) => {
    const previous =
      local.find((candidate) => matches(candidate, entry)) ?? folded.get(snapshotIndex);
    if (!previous) return entry;
    // Start from the server row (a field it omits, e.g. `files` after the
    // last attachment was removed, is gone) and keep only the local identity
    // spelling and the client-only `_` fields.
    const clientFields = Object.fromEntries(
      Object.entries(previous).filter(([key]) => key.startsWith('_'))
    );
    return {
      ...entry,
      ...clientFields,
      timestamp: previous.timestamp ?? entry.timestamp,
      // A live partial the server has not saved keeps streaming. A partial
      // folded into its saved copy takes the saved text: the stream does not
      // replay generation_complete, so the partial would stay cut off.
      ...(options.generating && isIncomplete(previous) && !folded.has(snapshotIndex)
        ? { content: previous.content, isComplete: false }
        : {}),
    } as Message;
  });
  const snapshotStart = options.snapshotHasMore ? options.snapshotOffset : 0;
  const anchor = snapshot.length > 0 ? local.findIndex((entry) => matches(entry, snapshot[0])) : -1;
  // A local row the snapshot does not have survives only if it is an
  // unacknowledged prompt or a row the stream delivered while the request was
  // in flight. A complete row the server no longer has was deleted by another
  // client; keeping it would resurrect it at a fabricated position, and the
  // positional edit/delete guard does not cover persisted rows.
  const arrivedFrom = local.length - Math.max(0, options.arrivedCount);
  // Rows before the first surviving start row were prepended ("Load older
  // messages"), not written during the request.
  const startFloor = startRows ? local.findIndex((entry) => startRows.has(entry)) : -1;
  const survives = (entry: Message, index: number) =>
    !inSnapshot(entry) &&
    !superseded.has(entry) &&
    (options.generating || !isIncomplete(entry)) &&
    (entry._status === 'pending' ||
      // A failed send the server never persisted is a local draft. One it did
      // persist is a server row: if the snapshot no longer has it, a peer
      // deleted it and keeping it would resurrect it at a fabricated position.
      (entry._status === 'failed' && entry._retry?.persistence !== 'saved') ||
      entry._synthetic === true ||
      pendingAtStart.some((prompt) => matches(entry, prompt)) ||
      (startRows !== undefined && index > startFloor && !startRows.has(entry)) ||
      index >= arrivedFrom ||
      isIncomplete(entry));
  if (anchor >= 0 && options.localOffset + anchor === snapshotStart) {
    const tail = local.slice(anchor).filter((entry, index) => survives(entry, index + anchor));
    return { log: [...local.slice(0, anchor), ...merged, ...tail] };
  }
  // No aligned overlap: older local rows cannot be placed relative to the
  // snapshot. Keep rows the server has not acknowledged yet, plus rows that
  // arrived during the request (the snapshot may predate them).
  const kept = local.filter(survives);
  return {
    log: [...merged, ...kept],
    window: { logOffset: snapshotStart, hasMoreBefore: options.snapshotHasMore },
  };
}

function stopPlaceholderGeneration(conversationId: string, placeholderTimestamp: string): void {
  const laterActivity = conversationHasOtherMessages(conversationId, placeholderTimestamp);
  clearInitialStepState(conversationId);
  if (!laterActivity) {
    setGenerating(conversationId, false);
  }
}

function replaceMessageByTimestamp(conversationId: string, timestamp: string, next: Message): void {
  const log = conversations$.get(conversationId)?.data.log.get();
  if (!log) {
    addMessage(conversationId, next);
    return;
  }
  const idx = log.findIndex((entry) => entry.timestamp === timestamp);
  if (idx === -1) {
    addMessage(conversationId, next);
    return;
  }
  const updated = [...log];
  updated[idx] = next;
  replaceLog(conversationId, updated);
}

/** Compact user-facing cause for a provider credit-limit refusal. */
const CREDIT_LIMIT_ERROR_DESCRIPTION =
  'Provider credit limit reached. Select another available model or provider, or replenish the provider balance.';

/**
 * A raw provider payload (OpenRouter et al.) is unreadable on a phone: it can
 * repeat nested `previous_errors` and bury the cause in JSON. Detect only
 * structured payloads with a credit/payment signal so ordinary diagnostics
 * that merely mention credits keep their original text.
 */
function isProviderCreditLimitDump(message: string): boolean {
  if (!/[{}[\]]/.test(message)) return false;

  const hasProviderPayload =
    /previous_errors/i.test(message) || /["'](?:error|message|metadata)["']\s*:/.test(message);
  const hasCreditSignal =
    /\b(?:can only afford|requires more credits|not enough credits|out of credits|insufficient credits?|credit balance)\b/i.test(
      message
    ) ||
    /["'](?:type|code)["']\s*:\s*["'](?:payment_required|insufficient_credits|no_subscription)["']/i.test(
      message
    );
  const hasPaymentStatus =
    /["'](?:code|status)["']\s*:\s*["']?402\b/.test(message) ||
    /^\s*(?:error:\s*)?(?:error code|http(?: status)?)\s*:?\s*402\b/i.test(message) ||
    /^\s*402\s*[:-]/.test(message);

  return hasProviderPayload && (hasCreditSignal || hasPaymentStatus);
}

/** Shown on the user's message when the server has no LLM provider at all. */
export const NO_PROVIDER_ERROR_DESCRIPTION =
  'No LLM provider is configured on this server, so there is nothing to answer this message. Add an API key, or sign in to gptme.ai, then retry.';

const NO_PROVIDER_SERVER_ERROR = /^(?:error:\s*)?no model specified and no default model set\b/i;

/**
 * A refusal the user must act on, as opposed to a transport error: it is kept
 * on the message that triggered it instead of vanishing with a toast.
 */
export function isProviderRefusalTitle(title: string): boolean {
  return (
    title === 'Payment required' ||
    title === 'Authentication failed' ||
    title === 'Provider not configured'
  );
}

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : typeof error === 'string' ? error : '';
}

export function getApiErrorPresentation(
  error: unknown,
  options?: {
    fallbackTitle?: string;
    fallbackDescription?: string;
  }
): { title: string; description: string; details?: string } {
  let title = options?.fallbackTitle ?? 'Error';
  let description = options?.fallbackDescription ?? 'Something went wrong';

  if (ApiClientError.isApiError(error)) {
    description = error.message || description;

    if (
      error.status === 402 ||
      error.type === 'payment_required' ||
      error.code === 'insufficient_credits' ||
      error.code === 'no_subscription'
    ) {
      title = 'Payment required';
    } else if (error.status === 401 || error.type === 'authentication_error') {
      title = 'Authentication failed';
    }
  } else if (error instanceof Error && error.message) {
    description = error.message;
  } else if (typeof error === 'string' && error) {
    description = error;
  }

  // The server answers 400 when no provider (and so no default model) exists.
  // No model can answer then, so say that instead of the model detail.
  if (title !== 'Payment required' && title !== 'Authentication failed') {
    if (NO_PROVIDER_SERVER_ERROR.test(errorText(error).trim())) {
      return { title: 'Provider not configured', description: NO_PROVIDER_ERROR_DESCRIPTION };
    }
  }

  // SSE sends provider text directly; HTTP can wrap the same text in a 500
  // ApiClientError. Classify both transports alike, without overriding an
  // explicit payment/authentication status or inspecting fallback prose.
  const message = errorText(error);
  if (title !== 'Payment required' && title !== 'Authentication failed') {
    // Require an HTTP/provider status label, not a port or subprocess exit code.
    // Plain reason phrases are accepted only at the start of the error text.
    const status = message
      .trim()
      .match(/^(?:error:\s*)?(?:error code|http(?: status)?)\s*:?\s*(401|402)\b/i)?.[1];
    if (status === '402' || /^(?:error:\s*)?payment required\b/i.test(message.trim())) {
      title = 'Payment required';
    } else if (
      status === '401' ||
      /^(?:error:\s*)?unauthori[sz]ed\b/i.test(message.trim()) ||
      // The server's own text (credential_errors.py), which names the key to replace.
      /^(?:error:\s*)?\S+ rejected the (?:api key|sign-in) \(\d{3}:/i.test(message.trim())
    ) {
      title = 'Authentication failed';
    }
  }

  // Keep a raw nested provider dump out of the compact message, but hand it
  // back as `details` so the UI can show it in a collapsed technical section.
  // An explicit auth refusal stays auth even if the payload also mentions a
  // nested 402.
  if (title !== 'Authentication failed' && isProviderCreditLimitDump(message)) {
    title = 'Payment required';
    return {
      title,
      description: CREDIT_LIMIT_ERROR_DESCRIPTION,
      details: message,
    };
  }

  return { title, description };
}

// Parse an error response body as JSON, returning null for non-JSON bodies
// while propagating cancellation (AbortError) and other non-parse rejections.
async function parseErrorJson(response: Response): Promise<unknown> {
  try {
    return await response.json();
  } catch (error) {
    if (error instanceof SyntaxError || (error instanceof Error && error.name === 'SyntaxError')) {
      return null;
    }
    throw error;
  }
}

// Type guard for API error responses
function isApiErrorResponse(response: unknown): response is ApiError {
  return typeof response === 'object' && response !== null && 'error' in response;
}

function normalizeApiError(
  response: ApiError,
  httpStatus?: number
): {
  message: string;
  status?: number;
  code?: string;
  type?: string;
  details?: ApiErrorDetails;
} {
  if (typeof response.error === 'string') {
    return {
      message: response.error,
      status: response.status ?? httpStatus,
    };
  }

  const details = response.error;
  const fallbackMessage =
    typeof response.status === 'number'
      ? `HTTP error! status: ${response.status}`
      : typeof httpStatus === 'number'
        ? `HTTP error! status: ${httpStatus}`
        : 'Unknown API error';

  // Guard against null or non-object error details (e.g. {"error": null})
  if (details == null || typeof details !== 'object') {
    return {
      message: fallbackMessage,
      status:
        typeof response.status === 'number'
          ? response.status
          : typeof httpStatus === 'number'
            ? httpStatus
            : undefined,
    };
  }

  const message =
    typeof details.message === 'string' && details.message.trim().length > 0
      ? details.message
      : typeof details.code === 'string' && details.code.trim().length > 0
        ? details.code
        : fallbackMessage;
  const status =
    typeof response.status === 'number'
      ? response.status
      : typeof details.status === 'number'
        ? details.status
        : typeof httpStatus === 'number'
          ? httpStatus
          : undefined;

  return {
    message,
    status,
    code: typeof details.code === 'string' ? details.code : undefined,
    type: typeof details.type === 'string' ? details.type : undefined,
    details,
  };
}

/**
 * Heuristic: Chrome reports Private Network Access (PNA) and genuine network
 * failures identically as "TypeError: Failed to fetch". When a public origin
 * (e.g. chat.gptme.org) tries to reach a private/local address, "Failed to
 * fetch" almost certainly means PNA blocking — not a transient server-down that
 * would resolve by retrying. Classify it as 'cors' so the auto-connect loop exits.
 */
export function isLikelyChromeCorsPna(targetUrl: string): boolean {
  try {
    const hostname = typeof window !== 'undefined' ? window.location.hostname : '';
    const isPublicOrigin = !isLocalUrl(`http://${hostname}`);
    return isLocalUrl(targetUrl) && isPublicOrigin;
  } catch {
    return false;
  }
}

/**
 * WebKit (Safari, and every browser on iOS) refuses an http request from an
 * https page, loopback included, before the server sees it.
 */
export function isLikelyInsecureContentBlock(targetUrl: string): boolean {
  if (typeof window === 'undefined') return false;
  const ua = window.navigator.userAgent;
  return (
    window.location.protocol === 'https:' &&
    targetUrl.startsWith('http:') &&
    /AppleWebKit\//.test(ua) &&
    !/(Chrome|Chromium)\//.test(ua)
  );
}

async function isLocalNetworkAccessGranted(targetUrl: string): Promise<boolean> {
  const space = getTargetAddressSpace(targetUrl) === 'loopback' ? 'loopback' : 'local';
  // Newer Chrome splits the permission; the first name the browser knows decides.
  for (const name of [`${space}-network`, 'local-network-access']) {
    try {
      const status = await navigator.permissions.query({ name: name as PermissionName });
      return status.state === 'granted';
    } catch {
      // Unknown permission name, or no Permissions API.
    }
  }
  return false;
}

/** Whether anything answers at all. A no-cors request is not subject to CORS. */
async function isAnswering(url: string): Promise<boolean> {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 3000);
  try {
    await fetch(
      url,
      withLocalAddressSpace(url, { mode: 'no-cors', cache: 'no-store', signal: controller.signal })
    );
    return true;
  } catch {
    return false;
  } finally {
    clearTimeout(timeoutId);
  }
}

function inferTranscriptionFormat(blobType: string | undefined): string {
  const mimeType = (blobType ?? '').split(';', 1)[0].trim().toLowerCase();
  switch (mimeType) {
    case 'audio/aac':
      return 'aac';
    case 'audio/flac':
      return 'flac';
    case 'audio/m4a':
    case 'audio/mp4':
      return 'm4a';
    case 'audio/mp3':
    case 'audio/mpeg':
      return 'mp3';
    case 'audio/ogg':
      return 'ogg';
    case 'audio/wav':
    case 'audio/x-wav':
      return 'wav';
    case 'audio/webm':
    default:
      return 'webm';
  }
}

// Keep this in sync with gptme.server.openapi_docs. A client may still connect to
// other revisions; these constants only define when to surface a compatibility warning.
export const CLIENT_API_VERSION = 2;
export const CLIENT_MIN_CONTRACT_REVISION = 1;

export type ApiCompatibilityWarning =
  | {
      kind: 'api_major_mismatch';
      serverApiVersion: number;
      serverContractRevision: number;
      clientApiVersion: number;
      minimumContractRevision: number;
    }
  | {
      kind: 'server_older';
      serverApiVersion: number;
      serverContractRevision: number;
      clientApiVersion: number;
      minimumContractRevision: number;
    };

interface ApiRootMetadata {
  api_version?: number;
  contract_revision?: number;
}

export function getApiCompatibilityWarning(
  metadata: ApiRootMetadata
): ApiCompatibilityWarning | null {
  const { api_version: serverApiVersion, contract_revision: serverContractRevision } = metadata;

  // Servers released before contract metadata was introduced remain usable. We
  // cannot make a sound compatibility claim, so preserve the legacy behavior.
  if (serverApiVersion === undefined || serverContractRevision === undefined) {
    return null;
  }

  const common = {
    serverApiVersion,
    serverContractRevision,
    clientApiVersion: CLIENT_API_VERSION,
    minimumContractRevision: CLIENT_MIN_CONTRACT_REVISION,
  };

  if (serverApiVersion !== CLIENT_API_VERSION) {
    return { kind: 'api_major_mismatch', ...common };
  }
  if (serverContractRevision < CLIENT_MIN_CONTRACT_REVISION) {
    return { kind: 'server_older', ...common };
  }
  return null;
}

// Result of a connection probe — captures enough context for a useful user-facing message.
export type ConnectionProbeResult =
  | { ok: true; url: string }
  | {
      ok: false;
      url: string;
      reason: 'network' | 'http_error' | 'parse_error' | 'timeout' | 'cors';
      status?: number;
      message: string;
      /** Set when the probe could tell what stopped it, so the UI need not guess. */
      blocker?: 'insecure_content' | 'cross_origin';
    };

/** Transient probe failures that can recover by retrying the same origin. */
export function isRetryableConnectionFailure(
  result: ConnectionProbeResult | null | undefined
): boolean {
  return (
    result != null && !result.ok && (result.reason === 'network' || result.reason === 'timeout')
  );
}

export interface ToolPendingEvent {
  type: 'tool_pending';
  tool_id: string;
  tooluse: ToolUse;
  auto_confirm: boolean;
  /** Why no confirmation is needed: a turn grant or the saved session policy. */
  approval_source?: 'turn' | 'session_policy' | null;
}

export interface ElicitPendingEvent {
  type: 'elicit_pending';
  elicit_id: string;
  elicit_type: string;
  prompt: string;
  options?: string[];
  fields?: PendingElicitation['fields'];
  default?: string | boolean | number;
  description?: string;
}

/** Executing tool IDs from a snapshot; undefined when an older server omits them. */
function toExecutingToolIds(value: unknown): string[] | undefined {
  if (!Array.isArray(value)) return undefined;
  return value.filter((id): id is string => typeof id === 'string');
}

function toPendingElicitation(event: ElicitPendingEvent): PendingElicitation {
  return {
    id: event.elicit_id,
    type: event.elicit_type,
    prompt: event.prompt,
    options: event.options,
    fields: event.fields,
    default: event.default,
    description: event.description,
  };
}

export interface ElicitationResponse {
  action: 'accept' | 'decline' | 'cancel';
  /** Text/choice/secret/confirmation ("yes"/"no") value, or JSON for forms. */
  value?: string;
  /** Selected options for ``multi_choice``. */
  values?: string[];
}

export interface ToolCompleteEvent {
  type: 'tool_complete';
  tool_id: string;
  duration_ms: number;
  success: boolean;
}

export interface ToolConfirmResult {
  alreadyHandled: boolean;
  /** Whether the server started a reply for this decision. */
  continuationStarted: boolean;
  /** Approvals still pending after this decision; the first is the next card. */
  pendingTools: Array<{ tool_id: string; tooluse: ToolUse; auto_confirm: boolean }>;
}

export interface ToolConfirmationRequest {
  session_id: string;
  tool_id: string;
  action: 'confirm' | 'edit' | 'skip' | 'auto';
  content?: string;
  count?: number;
}

/** Why no reply appears although the server is there: shown on the page and with a failed message. */
export const EVENT_STREAM_HELD =
  "The server answers, but its live updates don't get through, so replies can't appear here. " +
  'A proxy in front of the server is probably holding them back: turn off response buffering there.';

export type EventStreamConnectionState =
  | { status: 'connecting' }
  | { status: 'connected' }
  | {
      status: 'reconnecting';
      attempt: number;
      maxAttempts: number;
      retryInMs: number;
      /** The cause, once it is known. */
      message?: string;
    }
  | { status: 'disconnected'; message: string };

export interface WatchEvent {
  type: 'watch_event';
  kind: string;
  status: string;
  ref: string;
  message: string;
}

function formatWatchEventContent(event: {
  status?: string;
  ref?: string;
  message?: string;
}): string {
  const ref = event.ref ?? 'unknown';
  const summary = event.message ?? '';
  switch (event.status) {
    case 'success':
      return `✅ Subagent '${ref}' completed: ${summary}`;
    case 'clarification_needed':
      return (
        `❓ Subagent '${ref}' needs clarification: ${summary}\n` +
        `Call subagent_reply('${ref}', '<your answer>') to continue.`
      );
    case 'timeout':
      return `⏱️ Subagent '${ref}' timed out: ${summary}`;
    case 'running':
      return `⏳ Subagent '${ref}' progress: ${summary}`;
    default:
      return `❌ Subagent '${ref}' failed: ${summary}`;
  }
}

/**
 * One connection-probe attempt. A superseded probe adopts the result of the
 * attempt that took over from it, rather than whichever probe happens to be
 * newest when its response finally lands.
 */
interface ProbeAttempt {
  /** This attempt's own result. Created before the probe starts, so a probe
   * that adopts it can never observe a null or placeholder promise. */
  promise: Promise<boolean>;
  /** Settles `promise` exactly once when the probe finishes. */
  settle: (value: boolean) => void;
  /** Result to adopt if this attempt is superseded. Starts as the attempt's own
   * promise; the next attempt replaces it with its own when it starts. */
  adopt: Promise<boolean>;
}

// Chats whose creation failed: the function that repeats it on a client (the
// failed one may have been replaced since), and whether the server can't have
// the chat. After a lost answer or a proxy's error, it may.
const failedCreations = new Map<string, { retry: (client: ApiClient) => void; refused: boolean }>();

/** How long an event stream waits for a new token before it opens with the old one. */
const TOKEN_RENEWAL_MS = 4000;

export class ApiClient {
  public baseUrl: string;
  public authHeader: string | null = null;
  /** Short-lived instance-scoped token used specifically for EventSource ?token= (gptme-cloud#1076). */
  public sseToken: string | null = null;
  public readonly isConnected$: Observable<boolean> = observable(false);
  /** The gptme.ai sign-in ran out. Stays set: signing in again makes a new client. */
  public readonly signInEnded$: Observable<boolean> = observable(false);
  public readonly lastConnectionResult$: Observable<ConnectionProbeResult | null> =
    observable<ConnectionProbeResult | null>(null);
  public readonly compatibilityWarning$: Observable<ApiCompatibilityWarning | null> =
    observable<ApiCompatibilityWarning | null>(null);
  private identifier: string;
  private controller: AbortController | null = null;
  public sessions$: Observable<Map<string, string>> = observable(new Map()); // Map conversation IDs to session IDs
  public userInfo$: Observable<UserInfo | null> = observable<UserInfo | null>(null);
  private eventSources: Map<string, EventSource> = new Map(); // Map conversation IDs to EventSource instances
  private eventCursors = new Map<string, string>();
  private eventStreamTimers = new Map<
    string,
    { reconnectTimer?: number; sessionIdTimeout?: number; silenceTimer?: number }
  >();
  // Callbacks of every stream the app still wants open, so a stream that died
  // (reconnect budget exhausted, e.g. during a server/proxy outage) can be
  // re-opened later without the component re-subscribing. Cleared only by the
  // public closeEventStream(), i.e. when the app deliberately stops listening.
  // In-flight reconnect resyncs, keyed by conversation (see resyncLogAfterReconnect).
  // `epoch` is bumped by closeEventStream: a request started under an older
  // epoch no longer owns the conversation (it may now be open on another server).
  private logResyncs = new Map<string, LogResync>();
  // Messages and steps the server has not answered yet (see postWhileAlive).
  private unansweredPosts = new Map<string, Set<AbortController>>();
  // Another look at the history is due (see resyncAgainIfUnsettled).
  private resyncsAgain = new Map<string, { attempt: number; timer: number }>();
  // A replay gap outlives a failed fetch. A new gap gets a new token so an
  // older in-flight snapshot cannot mark it recovered.
  private pendingFullLogResyncs = new Map<string, symbol>();
  // In-flight resync requests, so closeEventStream can cancel one whose stream
  // is gone instead of letting it run to its own deadline.
  private logResyncAborts = new Map<string, AbortController>();
  private eventCallbacks = new Map<string, Parameters<ApiClient['subscribeToEvents']>[1]>();
  // Slow background retries for streams whose fast reconnect budget ran out.
  private deadStreamRetries = new Map<string, { attempt: number; timer?: number }>();
  // Streams that got no greeting in time, `times` in a row, although nothing refused
  // them. `held`: a normal request was answered meanwhile (see checkHeldStream).
  private ungreetedStreams = new Map<string, { times: number; held: boolean }>();
  // The last event stream failed before it opened, perhaps because of its token.
  private streamTokenDoubtful = false;
  private wakeListenersInstalled = false;
  private wakeHandler: (() => void) | null = null;
  private isCleaningUp = false;
  private authCookieSet = false;
  private authCookieSetAt: number | null = null;
  private authCookiePromise: Promise<void> | null = null;
  private _probeNonce = 0;
  private latestProbe: ProbeAttempt | null = null;
  // Tracks in-flight server-side conversation creation so subscribeToEvents
  // can await server readiness before opening the SSE stream.  This lets
  // createConversationWithPlaceholder return (and the UI navigate) immediately
  // while the REST call still completes in the background.
  private pendingServerCreations = new Map<string, Promise<void>>();

  /**
   * Resolves when the background server-side creation for a given conversation
   * is complete (or immediately if no creation is in flight).  Useful for tests
   * that need to assert on server request details after calling
   * createConversationWithPlaceholder.
   */
  async waitForConversationCreation(conversationId: string): Promise<void> {
    const pending = this.pendingServerCreations.get(conversationId);
    if (pending) {
      await pending;
    }
  }

  /**
   * Create a chat again after its creation failed, with the same id and first
   * message. False if that isn't what `message` failed on, or if this client
   * knows of no failed creation for the chat.
   */
  retryConversationCreation(conversationId: string, message: Message): boolean {
    const failed = failedCreations.get(conversationId);
    if (!failed || message._retry?.persistence !== 'uncreated') return false;
    failedCreations.delete(conversationId);
    failed.retry(this);
    return true;
  }

  constructor(
    baseUrl: string = getApiBaseUrl(),
    authHeader: string | null = null,
    sseToken: string | null = null
  ) {
    this.baseUrl = baseUrl;
    this.authHeader = authHeader;
    this.sseToken = sseToken;
    this.identifier = crypto.randomUUID();
    console.log(`[ApiClient] Identifier: ${this.identifier}`);

    // Set auth cookie eagerly (for SSE connections that need it later).
    // Skip for cross-origin servers: SameSite=Lax cookies aren't sent on cross-origin
    // EventSource requests, so cookie auth would silently fail with a 401 and the
    // query-param fallback would be suppressed (authCookieSet=true). Use query params instead.
    if (this.authHeader && !this.isBaseUrlCrossOrigin()) {
      this.authCookiePromise = this.ensureAuthCookie();
    }
  }

  /**
   * Re-open dead event streams when the page comes back (tab focus/visible,
   * network online). A tab left open through an outage otherwise stays dead —
   * no session id, so every send failed with "Session ID not found" — until a
   * manual reload.
   */
  private installWakeListeners(): void {
    if (this.wakeListenersInstalled || typeof window === 'undefined') return;
    this.wakeListenersInstalled = true;
    const wake = () => {
      if (typeof document !== 'undefined' && document.visibilityState === 'hidden') return;
      this.reviveDeadStreams();
    };
    this.wakeHandler = wake;
    window.addEventListener('online', wake);
    window.addEventListener('focus', wake);
    document.addEventListener('visibilitychange', wake);
  }

  /** Re-open the streams that gave up, now that the server is known to be back. */
  reviveDeadStreams(): void {
    for (const conversationId of Array.from(this.deadStreamRetries.keys())) {
      this.reviveEventStream(conversationId);
    }
  }

  /**
   * Detach the wake listeners installed by {@link installWakeListeners}.
   *
   * Without this, a client dropped from the pool (the auth header changing —
   * gptme.ai refreshes the session token hourly, and the pool keys clients on
   * the header) would leave its listeners and wake closure attached for the
   * life of the page. Every focus/online/visibilitychange would then re-open
   * SSE streams under the old client's rotated credentials, and the listener
   * count would grow by one client per token refresh.
   */
  private teardownWakeListeners(): void {
    if (!this.wakeListenersInstalled || typeof window === 'undefined') return;
    this.wakeListenersInstalled = false;
    const wake = this.wakeHandler;
    this.wakeHandler = null;
    if (!wake) return;
    window.removeEventListener('online', wake);
    window.removeEventListener('focus', wake);
    document.removeEventListener('visibilitychange', wake);
  }

  /** Queue a snapshot on the live stream, preserving its cursor and messages. */
  async refreshEventState(conversationId: string): Promise<void> {
    if (!this.eventCallbacks.has(conversationId)) return;
    await this.fetchJson(
      `${this.baseUrl}/api/v2/conversations/${encodeURIComponent(conversationId)}/events/refresh`,
      {
        method: 'POST',
      }
    );
  }

  /**
   * Run a request the chat's next message waits for. It has no deadline (a slash
   * command can take minutes), but is given up when the chat's event stream shows
   * that the connection is dead: it goes silent, or had to connect anew meanwhile.
   */
  private async postWhileAlive<T>(
    conversationId: string,
    controller: AbortController,
    post: () => Promise<T>
  ): Promise<T> {
    const posts = this.unansweredPosts.get(conversationId) ?? new Set();
    this.unansweredPosts.set(conversationId, posts.add(controller));
    try {
      return await post();
    } finally {
      posts.delete(controller);
    }
  }

  /** Give up those of `posts` that are still unanswered. */
  private giveUpPosts(conversationId: string, posts: AbortController[]): void {
    for (const post of posts) {
      // An answered step's controller lives on, so don't abort that one.
      if (!this.unansweredPosts.get(conversationId)?.has(post)) continue;
      post.abort(new ApiClientError('The connection was lost'));
      // Later requests take over the signal of the latest step, so drop a dead one.
      if (this.controller === post) this.controller = null;
    }
  }

  /** Re-open a stream the app still wants but whose connection gave up. */
  private reviveEventStream(conversationId: string): boolean {
    const callbacks = this.eventCallbacks.get(conversationId);
    if (!callbacks) return false;
    const dead = this.deadStreamRetries.get(conversationId);
    if (dead?.timer !== undefined) window.clearTimeout(dead.timer);
    console.log(`[ApiClient] Re-opening event stream for ${conversationId}`);
    // A revived stream starts a fresh fast-retry budget: the slow counter that
    // gave up says how long the outage lasted, not how many fast attempts this
    // new connection gets. It is reported separately so the handshake can still
    // tell the consumer that events may have been lost meanwhile.
    this.subscribeToEvents(
      conversationId,
      callbacks,
      0,
      false,
      Math.max(1, dead?.attempt ?? 1)
    ).catch((err) => {
      console.error('[ApiClient] Re-opening event stream failed:', err);
    });
    return true;
  }

  /**
   * After the fast reconnect budget is exhausted, keep retrying slowly (30s,
   * 60s, … capped at 5 min) instead of staying dead until reload.
   */
  private scheduleDeadStreamRetry(conversationId: string): void {
    if (!this.eventCallbacks.has(conversationId)) return;
    this.installWakeListeners();
    const prev = this.deadStreamRetries.get(conversationId);
    if (prev?.timer !== undefined) window.clearTimeout(prev.timer);
    const attempt = (prev?.attempt ?? 0) + 1;
    const delay = Math.min(30_000 * Math.pow(2, attempt - 1), 300_000);
    const timer = window.setTimeout(() => this.reviveEventStream(conversationId), delay);
    this.deadStreamRetries.set(conversationId, { attempt, timer });
  }

  /**
   * Session id for `conversationId`, waiting for (and if needed re-opening) the
   * event stream that delivers it. The `connected` SSE event is the only source
   * of session ids, so a send while the stream is down, still connecting, or
   * gave up during an outage must heal the stream rather than fail.
   */
  private async ensureSession(
    conversationId: string,
    { timeoutMs = 15_000, signal }: { timeoutMs?: number; signal?: AbortSignal } = {}
  ): Promise<string> {
    // Before the cached id: a chat that was connected keeps its session id, and a
    // request with it would go out with the token that was refused.
    if (this.signInEnded$.get()) throw new ApiClientError(CLOUD_SIGN_IN_ENDED, 401);
    const existing = this.sessions$.get(conversationId).get();
    if (existing) return existing;

    const source = this.eventSources.get(conversationId);
    const EVENT_SOURCE_CLOSED = 2; // EventSource.CLOSED
    const streamAlive = source !== undefined && source.readyState !== EVENT_SOURCE_CLOSED;
    if (!streamAlive && !this.reviveEventStream(conversationId)) {
      // Nothing has ever subscribed to this conversation, so no session is coming.
      throw new ApiClientError('No active session for this conversation', 404);
    }
    // Otherwise the stream is connecting, or was dead / in a reconnect back-off and
    // has just been re-opened because the user is waiting on it.

    const deadline = Date.now() + timeoutMs;
    while (Date.now() < deadline) {
      if (signal?.aborted)
        throw new DOMException('Aborted while waiting for session', 'AbortError');
      if (this.signInEnded$.get()) throw new ApiClientError(CLOUD_SIGN_IN_ENDED, 401);
      const sessionId = this.sessions$.get(conversationId).get();
      if (sessionId) return sessionId;
      await new Promise((resolve) => setTimeout(resolve, 100));
    }
    const held = this.heldStreamReason(conversationId);
    if (held) throw new ApiClientError(held, 503);
    throw new ApiClientError(
      'Could not connect the event stream for this conversation — check your connection and retry',
      503
    );
  }

  private heldStreamReason(conversationId: string): string | undefined {
    // Once can be a slow server; the next attempt waits longer.
    const seen = this.ungreetedStreams.get(conversationId);
    return seen?.held && seen.times > 1 ? EVENT_STREAM_HELD : undefined;
  }

  /**
   * The stream was not refused, but its greeting never came. If a normal request is
   * answered at the same time, something between us and the server holds the stream
   * back. A server that is down or busy doesn't answer that request either.
   */
  private async checkHeldStream(conversationId: string, onHeld: () => void): Promise<void> {
    const previous = this.ungreetedStreams.get(conversationId);
    const seen = { times: (previous?.times ?? 0) + 1, held: previous?.held ?? false };
    this.ungreetedStreams.set(conversationId, seen);
    let answered = false;
    try {
      const response = await this.fetchWithTimeout(`${this.baseUrl}/api/v2`, {}, 3000, 0);
      answered = response.ok;
    } catch {
      // No answer to this either: the connection itself is the problem.
    }
    // Greeted, refused, closed or superseded while we asked: this answer is stale.
    if (this.ungreetedStreams.get(conversationId) !== seen) return;
    seen.held = answered;
    onHeld();
  }

  /** Drop a session id the server no longer knows (restart/eviction) and get a fresh one. */
  private async renewSession(conversationId: string): Promise<string> {
    this.sessions$.delete(conversationId);
    this.teardownEventStream(conversationId);
    return this.ensureSession(conversationId);
  }

  /** Run `request` with the conversation's session, renewing it once if the server dropped it. */
  private async withSession<T>(
    conversationId: string,
    request: (sessionId: string) => Promise<T>
  ): Promise<T> {
    const sessionId = await this.ensureSession(conversationId);
    try {
      return await request(sessionId);
    } catch (error) {
      if (!ApiClient.isSessionGoneError(error)) throw error;
      console.warn(`[ApiClient] Session ${sessionId} expired on the server; renewing`);
      return request(await this.renewSession(conversationId));
    }
  }

  private static isSessionGoneError(error: unknown): boolean {
    return (
      ApiClientError.isApiError(error) &&
      error.status === 404 &&
      /session not found/i.test(error.message)
    );
  }

  /**
   * Returns true if baseUrl is on a different origin than the current page.
   * Cross-origin EventSource requests do not send SameSite=Lax cookies, so
   * we fall back to query-param auth in that case.
   */
  private isBaseUrlCrossOrigin(): boolean {
    try {
      return new URL(this.baseUrl).origin !== window.location.origin;
    } catch {
      return false;
    }
  }

  /**
   * Reset cookie state and re-initiate cookie setup if cookie is near expiry.
   * Called on reconnect to handle expired cookies (24h TTL).
   * Skips refresh when cookie was set recently to avoid hammering the endpoint
   * on flaky connections that reconnect frequently.
   */
  private resetAuthCookie(): void {
    const now = Date.now();
    const ttlMs = 86400 * 1000; // keep in sync with AUTH_COOKIE_MAX_AGE on server
    const isExpired = this.authCookieSetAt === null || now - this.authCookieSetAt > ttlMs * 0.9;
    if (isExpired) {
      this.authCookieSet = false;
      if (this.authHeader && !this.isBaseUrlCrossOrigin()) {
        this.authCookiePromise = this.ensureAuthCookie();
      }
    }
  }

  /**
   * Set an HttpOnly auth cookie via the server's cookie endpoint.
   * This allows SSE/EventSource connections to authenticate via cookies
   * instead of exposing tokens in query parameters.
   */
  private async ensureAuthCookie(): Promise<void> {
    if (this.authCookieSet || !this.authHeader) return;

    try {
      const cookieUrl = `${this.baseUrl}/api/v2/auth/cookie`;
      const response = await fetch(
        cookieUrl,
        withLocalAddressSpace(cookieUrl, {
          method: 'POST',
          headers: { Authorization: this.authHeader },
          credentials: 'include',
        })
      );
      if (response.ok) {
        this.authCookieSet = true;
        this.authCookieSetAt = Date.now();
        console.log('[ApiClient] Auth cookie set for SSE connections');
      } else {
        console.warn('[ApiClient] Failed to set auth cookie:', response.status);
      }
    } catch (error) {
      // Non-fatal: fall back to query param auth for SSE
      console.warn('[ApiClient] Could not set auth cookie, will use query param fallback:', error);
    }
  }

  private async fetchWithTimeout(
    url: string,
    options: RequestInit = {},
    timeoutMs: number = 5000,
    maxRetries: number = 5,
    initialBackoffMs: number = 500
  ): Promise<Response> {
    let retryCount = 0;
    let lastError: Error | null = null;

    while (retryCount <= maxRetries) {
      const controller = new AbortController();
      const timeoutId = setTimeout(() => {
        console.log('[ApiClient] Fetch timeout, aborting request');
        controller.abort('timeout');
      }, timeoutMs);

      let headers = {
        ...options.headers,
      };

      if (this.authHeader) {
        headers = {
          ...headers,
          Authorization: this.authHeader,
        };
      }

      try {
        const response = await fetch(
          url,
          withLocalAddressSpace(url, {
            ...options,
            headers,
            signal: controller.signal,
          })
        );
        console.log('[ApiClient] Fetch completed, clearing timeout');
        clearTimeout(timeoutId);
        return response;
      } catch (error: unknown) {
        console.log('[ApiClient] Fetch error, clearing timeout');
        clearTimeout(timeoutId);

        // Save the error for potential re-throwing
        lastError = error instanceof Error ? error : new Error(String(error));

        // Check if error can be retried - using type narrowing for safety
        const isAbortError = error instanceof DOMException && error.name === 'AbortError';
        const isTimeout = isAbortError && error.message === 'timeout';
        const isTypeError = error instanceof TypeError;

        // Don't retry if the request was deliberately aborted or for certain error types
        if (
          (isAbortError && !isTimeout) ||
          isTypeError || // for CORS, etc.
          retryCount >= maxRetries
        ) {
          break;
        }

        // Calculate backoff with exponential increase
        const backoffTime = initialBackoffMs * Math.pow(2, retryCount);

        console.log(
          `[ApiClient] Retrying fetch (${retryCount + 1}/${maxRetries + 1}) after ${backoffTime.toFixed(0)}ms`
        );
        retryCount++;

        // Wait for the backoff period
        await new Promise((resolve) => setTimeout(resolve, backoffTime));
      }
    }

    // If we've reached this point, all retries have failed
    throw lastError || new Error('Request failed after multiple retries');
  }

  private async fetchJson<T>(
    url: string,
    options: RequestInit = {},
    preserveHttpError = false
  ): Promise<T> {
    const headers: HeadersInit = {
      ...options.headers,
      'Content-Type': 'application/json',
    };

    if (this.authHeader) {
      (headers as Record<string, string>)['Authorization'] = this.authHeader;
    }

    const response = await fetch(
      url,
      withLocalAddressSpace(url, {
        ...options,
        headers,
      })
    );

    if (!response.ok) {
      // Try to extract error message from response body (may be non-JSON, e.g. proxy HTML)
      // An expired JWT needs only the refusal status, not a possibly stalled body.
      const errorData = isSignInEnded(this, response, null)
        ? null
        : await parseErrorJson(response).catch((err) => {
            // Operator polling must retain a refusal even if its body is aborted.
            // Other callers keep their existing cancellation/error behaviour.
            if (preserveHttpError) return null;
            throw err;
          });
      if (isSignInEnded(this, response, errorData)) {
        this.signInEnded$.set(true);
        throw new ApiClientError(CLOUD_SIGN_IN_ENDED, 401); // not the gateway's "invalid or expired token"
      }
      if (isApiErrorResponse(errorData)) {
        const apiError = normalizeApiError(errorData, response.status);
        throw new ApiClientError(apiError.message, apiError.status, apiError);
      } else {
        throw new ApiClientError(`HTTP error! status: ${response.status}`, response.status);
      }
    }

    const data = await response.json();

    // Check if the response is an error (for successful HTTP status but API error)
    if (isApiErrorResponse(data)) {
      const apiError = normalizeApiError(data, response.status);
      throw new ApiClientError(apiError.message, apiError.status, apiError);
    }

    return data as T;
  }

  /**
   * How the app's gptme.ai instance is doing (`ready`, `sleeping`, `creating`, …);
   * null if this server is none.
   * `wake` starts a sleeping instance, which costs its owner: only when a person asks.
   * `renew` keeps the new token for the event stream that comes with the answer. That
   * changes the server's entry, and the app connects anew: not for merely looking.
   */
  async getCloudInstanceStatus({ wake = false, renew = false } = {}): Promise<string | null> {
    const url = streamTokenUrl(this);
    if (!url) return null;
    const abort = new AbortController();
    const timer = window.setTimeout(() => abort.abort(), wake ? 15_000 : TOKEN_RENEWAL_MS);
    try {
      const { status, sseToken } = await this.fetchJson<{ status?: string; sseToken?: string }>(
        url,
        { signal: abort.signal, ...(wake && { headers: { 'x-wake-request': '1' } }) },
        true
      );
      // A sleeping instance gets a token too, but there is nothing to open a stream to.
      if (renew && sseToken && status === 'ready') {
        this.sseToken = sseToken;
        this.streamTokenDoubtful = false;
        storeStreamToken(this);
      }
      return status ?? null;
    } finally {
      window.clearTimeout(timer);
    }
  }

  public async cancelPendingRequests() {
    if (this.isCleaningUp) return;

    try {
      this.isCleaningUp = true;
      if (this.controller) {
        this.controller.abort('cancelPendingRequests called');
        // Wait a bit for abort event handlers to complete
        await new Promise<void>((resolve) => {
          setTimeout(resolve, 50);
        });
        this.controller = null;
      }

      // Close all event sources
      for (const conversationId of Array.from(this.eventSources.keys())) {
        this.closeEventStream(conversationId);
      }
    } finally {
      this.isCleaningUp = false;
    }
  }

  /**
   * Release everything this client holds when it is dropped from the pool.
   *
   * The pool swaps in a fresh client whenever a server's auth header changes
   * (gptme.ai rotates the session token hourly), so a dropped client must not
   * keep DOM listeners, reconnect timers or SSE streams alive: they would fire
   * under superseded credentials and keep stale React callbacks referenced.
   */
  public dispose(): void {
    this.teardownWakeListeners();
    void this.cancelPendingRequests();
    for (const conversationId of Array.from(this.eventCallbacks.keys())) {
      this.closeEventStream(conversationId);
    }
    for (const conversationId of Array.from(this.deadStreamRetries.keys())) {
      this.closeEventStream(conversationId);
    }
  }

  private get isConnected(): boolean {
    return this.isConnected$.get();
  }

  checkConnection(): Promise<boolean> {
    let settle!: (value: boolean) => void;
    const promise = new Promise<boolean>((resolve) => {
      settle = resolve;
    });
    const probe: ProbeAttempt = { promise, settle, adopt: promise };
    // Link the attempt this call replaces to us: when it later notices it was
    // superseded it adopts our promise — not whichever probe is newest by then
    // — so an unrelated later probe cannot rewrite its verdict. `promise`
    // already exists, so there is no window where a successor reads null.
    if (this.latestProbe) this.latestProbe.adopt = promise;
    this.latestProbe = probe;
    void this.probeConnection(probe).then(
      (value) => probe.settle(value),
      () => probe.settle(false)
    );
    return promise;
  }

  /** Whether a refused probe means that the gptme.ai sign-in has ended. */
  private async probeSignInEnded(response: Response): Promise<boolean> {
    let body: unknown = null;
    if (response.status === 401 && hasAppPass(this)) {
      // fetchWithTimeout ends at the headers. A gateway can leave its error
      // body unfinished; don't let that stop connection retries indefinitely.
      let timer: ReturnType<typeof setTimeout> | undefined;
      try {
        body = await Promise.race([
          parseErrorJson(response).catch(() => null),
          new Promise<null>((resolve) => {
            timer = setTimeout(() => resolve(null), 3000);
          }),
        ]);
      } finally {
        clearTimeout(timer);
      }
    }
    return isSignInEnded(this, response, body);
  }

  private adoptSupersedingProbe(probe: ProbeAttempt): Promise<boolean> {
    // Reached only once _probeNonce has moved on, which means a newer
    // checkConnection() already replaced `adopt` with its own promise. Each
    // attempt is superseded at most once, so following adoptions walks the
    // takeover chain to the attempt that ultimately owns this result; only
    // that attempt publishes isConnected$/lastConnectionResult$ (nonce guard).
    return probe.adopt;
  }

  private async probeConnection(probe: ProbeAttempt): Promise<boolean> {
    const url = `${this.baseUrl}/api/v2`;
    const nonce = ++this._probeNonce;
    console.log('[ApiClient] Checking connection to', this.baseUrl);
    try {
      const response = await this.fetchWithTimeout(url, {}, 3000);
      // Superseded callers must share the probe that replaced them, not report
      // a fabricated failure that makes an explicit connect() disconnect a
      // successfully probed client.
      if (this._probeNonce !== nonce) return this.adoptSupersedingProbe(probe);
      if (!response.ok) {
        console.error('API endpoint returned non-OK status:', response.status);
        const ended = await this.probeSignInEnded(response);
        if (this._probeNonce !== nonce) return this.adoptSupersedingProbe(probe);
        if (ended) this.signInEnded$.set(true);
        this.isConnected$.set(false);
        this.compatibilityWarning$.set(null);
        this.lastConnectionResult$.set({
          ok: false,
          url,
          reason: 'http_error',
          status: response.status,
          message: ended
            ? CLOUD_SIGN_IN_ENDED
            : `Server responded with HTTP ${response.status} ${response.statusText || ''}`.trim(),
        });
        return false;
      }

      // Parse the root response both to validate JSON and to inspect the API
      // contract metadata advertised by newer servers.
      try {
        const metadata = (await response.json()) as ApiRootMetadata;
        if (this._probeNonce !== nonce) return this.adoptSupersedingProbe(probe);
        this.compatibilityWarning$.set(getApiCompatibilityWarning(metadata));
      } catch (parseError) {
        if (this._probeNonce !== nonce) return this.adoptSupersedingProbe(probe);
        console.error(`[ApiClient] Failed to parse API response from ${url}:`, parseError);
        this.isConnected$.set(false);
        this.compatibilityWarning$.set(null);
        this.lastConnectionResult$.set({
          ok: false,
          url,
          reason: 'parse_error',
          message:
            parseError instanceof Error
              ? `Server response was not valid JSON: ${parseError.message}`
              : 'Server response was not valid JSON',
        });
        return false;
      }

      // /api/v2 is intentionally unauthenticated (version/capability discovery).
      // After gptme#3430 a live local server still 200s that probe without a
      // bearer token, then 401-loops on conversations. Confirm auth against a
      // protected route before reporting connected. Not the conversation list:
      // even with limit=1 the server reads every conversation for it, which
      // takes longer than this timeout with a long history on a small machine,
      // and the app then never connects.
      let authUrl = `${this.baseUrl}/api/v2/user`;
      let authResponse = await this.fetchWithTimeout(authUrl, {}, 3000);
      if (this._probeNonce !== nonce) return this.adoptSupersedingProbe(probe);
      if (authResponse.status === 404) {
        // Servers from before /api/v2/user existed (gptme#1252).
        authUrl = `${this.baseUrl}/api/v2/conversations?limit=1`;
        authResponse = await this.fetchWithTimeout(authUrl, {}, 3000);
        if (this._probeNonce !== nonce) return this.adoptSupersedingProbe(probe);
      }
      if (authResponse.status === 401 || isSignInEnded(this, authResponse, null)) {
        console.error(
          'API accepted the root probe but rejected authenticated routes:',
          authResponse.status
        );
        const ended = await this.probeSignInEnded(authResponse);
        if (this._probeNonce !== nonce) return this.adoptSupersedingProbe(probe);
        if (ended) this.signInEnded$.set(true);
        this.isConnected$.set(false);
        this.compatibilityWarning$.set(null);
        this.lastConnectionResult$.set({
          ok: false,
          url: authUrl,
          reason: 'http_error',
          status: authResponse.status,
          message: ended
            ? CLOUD_SIGN_IN_ENDED
            : 'Server is running but requires a bearer token. Paste the token printed by gptme-server.',
        });
        return false;
      }
      if (!authResponse.ok) {
        console.error('Protected probe failed with status:', authResponse.status);
        this.isConnected$.set(false);
        this.compatibilityWarning$.set(null);
        this.lastConnectionResult$.set({
          ok: false,
          url: authUrl,
          reason: 'http_error',
          status: authResponse.status,
          message: `Server returned ${authResponse.status} on the authenticated probe.`,
        });
        return false;
      }

      this.isConnected$.set(true);
      this.lastConnectionResult$.set({ ok: true, url });
      return true;
    } catch (error) {
      const isAbort =
        (error instanceof DOMException && error.name === 'AbortError') ||
        (error instanceof Error && error.name === 'AbortError');
      const isNetwork =
        error instanceof TypeError &&
        (error.message.includes('Failed to fetch') ||
          error.message.includes('NetworkError') ||
          error.message.includes('CORS'));
      let reason: 'network' | 'cors' | 'timeout';
      let message: string;
      let blocker: 'insecure_content' | 'cross_origin' | undefined;
      if (isAbort) {
        reason = 'timeout';
        message = 'Request timed out after 3s — server may be slow or unreachable';
      } else if (error instanceof TypeError && isTauriAndroid() && url.startsWith('http:')) {
        // The release APK sets usesCleartextTraffic=false: the request never leaves the phone.
        reason = 'cors'; // retrying will not help
        blocker = 'insecure_content';
        message =
          `The Android app only connects over https, so it cannot open ${this.baseUrl}. ` +
          'Put the server behind an https address and start it with ' +
          `--cors-origin='${window.location.origin}'.`;
      } else if (error instanceof TypeError && isLikelyInsecureContentBlock(url)) {
        reason = 'cors'; // retrying will not help
        blocker = 'insecure_content';
        message =
          `This browser does not let an https page connect to an http server. Open ${this.baseUrl} ` +
          'in a new tab instead: gptme-server serves the web UI there. If that page does not ' +
          'load, start the server first.';
      } else if (
        error instanceof TypeError &&
        error.message.includes('Failed to fetch') &&
        (isTauriAndroid() ||
          (isLikelyChromeCorsPna(url) && (await isLocalNetworkAccessGranted(url))))
      ) {
        // Chrome is not blocking, so either nothing answers or it is CORS.
        if (await isAnswering(url)) {
          // A no-cors answer is opaque: a proxy's 502 for a stopped server, a
          // network login page or another program on the port look the same
          // as gptme-server without --cors-origin, so name them all.
          const origin = window.location.origin;
          reason = 'cors';
          blocker = 'cross_origin';
          message =
            `Something answers at ${this.baseUrl}, but it does not allow requests from ${origin}. ` +
            `If that is gptme-server, restart it with --cors-origin='${origin}'. ` +
            'If it is a proxy, a network login page or another program, check that gptme-server ' +
            'is running and reachable there.';
        } else {
          reason = 'network';
          message = url.startsWith('https:')
            ? 'Could not reach server (connection refused, no DNS, or a certificate this device does not trust)'
            : 'Could not reach server (connection refused or no DNS)';
        }
      } else if (
        error instanceof TypeError &&
        (error.message.includes('CORS') ||
          error.message.includes('NetworkError') ||
          (error.message.includes('Failed to fetch') && isLikelyChromeCorsPna(url)))
      ) {
        reason = 'cors';
        message =
          'Network or CORS error — server may not allow requests from this origin: ' +
          (typeof window !== 'undefined' ? window.location.origin : 'unknown');
      } else if (isNetwork) {
        reason = 'network';
        message = 'Could not reach server (connection refused or no DNS)';
      } else {
        reason = 'network';
        message = error instanceof Error ? error.message : String(error);
      }

      // Connection probes run on every page load; a missing local server is
      // routine and the UI already surfaces it, so don't log it as an error.
      if (isNetwork || isAbort) {
        console.warn('[ApiClient] Connection check failed:', message);
      } else {
        console.warn('[ApiClient] Connection check failed:', error);
      }
      if (this._probeNonce !== nonce) return this.adoptSupersedingProbe(probe);
      this.isConnected$.set(false);
      this.compatibilityWarning$.set(null);
      this.lastConnectionResult$.set({ ok: false, url, reason, message, blocker });
      return false;
    }
  }

  async getSkills(): Promise<SkillListResponse> {
    return this.fetchJson<SkillListResponse>(`${this.baseUrl}/api/v2/skills`);
  }

  // Add method to explicitly set connection state
  setConnected(connected: boolean) {
    if (connected && !this.isConnected) {
      console.warn('Manually setting connected state without verification');
    }
    this.isConnected$.set(connected);
  }

  async subscribeToEvents(
    conversationId: string,
    callbacks: {
      onMessageStart: () => void;
      onToken: (token: string) => void;
      onGenerationRetry?: (retry: GenerationRetry) => void;
      onMessageComplete: (message: Message) => void;
      onMessageAdded: (message: Message, sendId?: string) => void;
      onToolPending: (toolId: string, tooluse: ToolUse, auto_confirm: boolean) => void;
      onToolExecuting: (toolId: string) => void;
      onToolOutput?: (toolId: string, output: string) => void;
      onToolComplete?: (toolId: string, durationMs: number, success: boolean) => void;
      onElicitPending?: (elicitation: PendingElicitation) => void;
      onInterrupted: (message?: Message) => void;
      onError: (error: string) => void;
      onConfigChanged?: (config: ChatConfig, changedFields: string[]) => void;
      onConversationDeleted?: () => void;
      onConnected?: () => void;
      onConnectionState?: (state: EventStreamConnectionState) => void;
      onToolState?: (state: {
        generating: boolean;
        pendingTools: ToolConfirmResult['pendingTools'];
        /** IDs of every tool executing now. Undefined on older servers (unknown);
         *  an empty list means authoritatively nothing is running. */
        executingTools?: string[];
      }) => void;
      onReconnectState?: (state: {
        generating: boolean;
        latestUserTimestamp?: string;
        /** Connection attempts made before this handshake (0 = first try).
         *  A non-zero value means events may have been lost between the
         *  initial load and the handshake, even though it is the first
         *  handshake this page sees. */
        reconnectAttempt?: number;
        /** Whether the server replayed all missed events. Absent on older servers. */
        resumed?: boolean;
        pendingTools: Array<{
          tool_id: string;
          tooluse: ToolUse;
          auto_confirm: boolean;
        }>;
        /** IDs of every tool executing now. Undefined on older servers (unknown);
         *  an empty list means authoritatively nothing is running. */
        executingTools?: string[];
        /** Unanswered ``elicit_pending`` requests, oldest first (undefined on older servers). */
        pendingElicitations?: PendingElicitation[];
      }) => void;
      onStepComplete?: () => void;
      onConversationEdited?: (data: {
        index: number;
        truncated: boolean;
        log: Message[];
        branches: Record<string, Message[]>;
      }) => void;
      onWatchEvent?: (event: {
        kind: string;
        status: string;
        ref: string;
        message: string;
      }) => void;
    },
    reconnectAttempt = 0,
    // When true, skip both sseToken and the JWT-in-URL fallback for this attempt.
    // Set when a previous attempt used the sseToken and failed, to avoid permanently
    // downgrading the pooled client (this.sseToken is never cleared — just bypassed
    // for the current reconnect cycle so the token remains available for future
    // subscriptions if the failure was transient).
    skipSseToken = false,
    // Attempts that already failed *before* this subscription existed (a revived
    // dead stream). Reported to the consumer as the lost-events hint without
    // consuming this connection's fast retries.
    resumeAttempt = 0
  ): Promise<void> {
    const maxReconnects = 5;

    // If this conversation was just created via createConversationWithPlaceholder,
    // wait for the background server-side creation to finish before opening the
    // SSE stream.  Without this the EventSource would hit a 404 because the
    // conversation doesn't exist on the server yet.
    const pendingCreation = this.pendingServerCreations.get(conversationId);
    if (pendingCreation) {
      // Keep the promise in the map until it settles so that concurrent
      // subscribers (e.g. navigate away and back while creation is pending)
      // also wait on it instead of bypassing the gate.
      try {
        await pendingCreation;
      } catch (error) {
        console.error('[ApiClient] Background server creation failed:', error);
        callbacks.onError(
          error instanceof Error ? error.message : 'Failed to create conversation on server'
        );
        return;
      } finally {
        // Delete after settling (success or failure) so no further subscriber
        // can block on a stale entry.
        this.pendingServerCreations.delete(conversationId);
      }
    }

    // Nothing to listen to: the server refused to create the chat. Its message
    // says why and offers Retry, which subscribes again.
    if (failedCreations.get(conversationId)?.refused) return;

    // A fresh subscription supersedes pending diagnostics; internal retries
    // still share the probe started by their greeting timeout.
    if (reconnectAttempt === 0) {
      const seen = this.ungreetedStreams.get(conversationId);
      if (seen) this.ungreetedStreams.set(conversationId, { ...seen });
    }
    // Close any existing event stream for this conversation (keeping its
    // callbacks: this is a (re)subscription, not the app giving up on it).
    this.teardownEventStream(conversationId);
    this.eventCallbacks.set(conversationId, callbacks);
    // Every retry, slow or on wake, comes through here: none can succeed any more.
    if (this.signInEnded$.get()) {
      callbacks.onConnectionState?.({ status: 'disconnected', message: CLOUD_SIGN_IN_ENDED });
      return;
    }
    const held = this.heldStreamReason(conversationId);
    callbacks.onConnectionState?.(
      reconnectAttempt > 0
        ? {
            status: 'reconnecting',
            attempt: reconnectAttempt,
            maxAttempts: maxReconnects,
            retryInMs: 0,
            ...(held && { message: held }),
          }
        : { status: 'connecting' }
    );

    // Function to reconnect to the event stream if it fails, or we fail to get a session ID.
    // skipSse: propagated when the sseToken was used and failed, so all retries in this cycle
    // avoid both the sseToken and the JWT-in-URL fallback (credential isolation is preserved).
    const reconnect = (attempt: number, skipSse = false) => {
      console.log(`[ApiClient] Attempting reconnection for ${conversationId}`);
      this.teardownEventStream(conversationId);
      // Reset cookie state so expired cookies (24h TTL) are re-fetched on reconnect
      this.resetAuthCookie();
      this.subscribeToEvents(conversationId, callbacks, attempt, skipSse, resumeAttempt).catch(
        (err) => {
          console.error('[ApiClient] Reconnect failed:', err);
          callbacks.onError?.(String(err));
        }
      );
    };

    const renewsToken =
      streamTokenUrl(this) !== null &&
      (this.streamTokenDoubtful || streamTokenRunsOut(this.sseToken));
    // Reconnect if the server doesn't greet us in time. Not only while we have no session
    // ID: a reconnect that reuses one can hang on a dead connection just the same.
    // Later attempts get longer, for a server that is slow rather than gone.
    const sessionIdTimeout = window.setTimeout(
      () => {
        console.log(
          `[ApiClient] Timed out waiting for session ID for ${conversationId}, reconnecting`
        );
        const nextAttempt = reconnectAttempt + 1;
        const report = () => {
          const held = this.heldStreamReason(conversationId);
          callbacks.onConnectionState?.(
            nextAttempt <= maxReconnects
              ? {
                  status: 'reconnecting',
                  attempt: nextAttempt,
                  maxAttempts: maxReconnects,
                  retryInMs: 0,
                  ...(held && { message: held }),
                }
              : {
                  status: 'disconnected',
                  message: held ?? 'Timed out waiting for event stream session',
                }
          );
        };
        void this.checkHeldStream(conversationId, report);
        if (nextAttempt <= maxReconnects) {
          report();
          // A session-ID timeout is NOT an auth failure: an auth rejection fires
          // onerror (which clears this timeout), so reaching here means the stream
          // either connected (auth already succeeded) or is still connecting with no
          // response yet. There is no evidence the sseToken was rejected, so keep the
          // current credential choice and only carry forward an existing skip decision.
          // (Dropping the sseToken here would downgrade a valid instance-scoped token to
          // cookie/JWT auth for the rest of the reconnect cycle for no reason.)
          reconnect(nextAttempt, skipSseToken);
        } else {
          this.teardownEventStream(conversationId);
          this.scheduleDeadStreamRetry(conversationId);
          report();
          callbacks.onError?.('Timed out waiting for event stream session');
        }
      },
      5000 * (reconnectAttempt + 1) + (renewsToken ? TOKEN_RENEWAL_MS : 0)
    );
    this.eventStreamTimers.set(conversationId, {
      ...this.eventStreamTimers.get(conversationId),
      sessionIdTimeout,
    });

    /**
     * For SSE connections, we prefer cookie-based authentication (set via
     * ensureAuthCookie). If the cookie is set, EventSource sends it
     * automatically with withCredentials: true.
     *
     * Falls back to query parameter auth if the cookie endpoint failed.
     */
    const url = new URL(
      `${this.baseUrl}/api/v2/conversations/${encodeURIComponent(conversationId)}/events`
    );

    // Pass existing session_id if available to reuse the session
    const existingSessionId = this.sessions$.get(conversationId).get();
    if (existingSessionId) {
      url.searchParams.set('session_id', existingSessionId);
      console.log(`[ApiClient] Reusing existing session ID for SSE: ${existingSessionId}`);
    }

    // An empty cursor opts in to gap detection even on the initial connection.
    url.searchParams.set('cursor', this.eventCursors.get(conversationId) ?? '');

    // Wait for the cookie setup to complete before deciding auth method.
    // This eliminates the race condition where SSE connects before cookie is set.
    if (this.authCookiePromise || renewsToken) {
      await this.authCookiePromise;
      // An open stream outlives its token, so this is early enough to renew it. If
      // it fails, the old token stays and the next attempt asks again.
      if (renewsToken) {
        await this.getCloudInstanceStatus({ renew: true }).catch((error) => {
          console.warn('[ApiClient] Could not renew the event stream token:', error);
        });
      }
      // Closed or replaced meanwhile: a stream opened now would belong to nobody.
      const current = this.eventStreamTimers.get(conversationId)?.sessionIdTimeout;
      if (current !== sessionIdTimeout) return;
      if (this.signInEnded$.get()) {
        this.teardownEventStream(conversationId);
        callbacks.onConnectionState?.({ status: 'disconnected', message: CLOUD_SIGN_IN_ENDED });
        return;
      }
    }

    // Only bypass the sseToken when cookie auth is actually available right now.
    // resetAuthCookie (called on reconnect) can clear authCookieSet for an expired
    // cookie while skipSseToken is still carried forward from a prior attempt; in
    // that case honoring the skip would leave the retry with no credentials at all
    // (no cookie, and the JWT fallback is suppressed by the same flag). Retrying
    // with the sseToken is strictly better than an unauthenticated request.
    const skipSseTokenEffective = skipSseToken && this.authCookieSet;
    if (this.sseToken && !skipSseTokenEffective) {
      // Prefer the instance-scoped SSE token (gptme-cloud#1076): it is bound to
      // this instance/user/purpose and never exposes the Supabase JWT in the URL.
      url.searchParams.set('token', this.sseToken);
      console.log('[ApiClient] Using instance-scoped SSE token for EventSource ?token=');
    } else if (this.authHeader && !this.authCookieSet && !skipSseToken && !hasAppPass(this)) {
      // Fallback: pass token as query param if cookie endpoint was unavailable.
      // Suppressed when skipSseToken=true (we already tried with the sseToken in this
      // reconnect cycle and failed) — avoid exposing the broader user token in a URL
      // (never an app's pass: it lasts for weeks, and the server refuses it there)
      // when the sseToken failure may have been transient. Try cookie/no-auth instead.
      const token = this.authHeader.split(' ')[1];
      if (!token) {
        console.error('[ApiClient] Invalid auth header format, expected "Bearer <token>"');
        throw new ApiClientError('Invalid auth header format');
      }
      url.searchParams.set('token', token);
      console.warn('[ApiClient] Using query param auth for SSE (cookie not available)');
    } else if (this.authHeader) {
      console.log(`[ApiClient] Connecting to event stream: ${url.toString()} (with auth cookie)`);
    } else {
      console.log(`[ApiClient] Connecting to event stream without auth: ${url.toString()}`);
    }

    const eventSource = new EventSource(url.toString(), { withCredentials: true });
    this.eventSources.set(conversationId, eventSource);

    // Add connect event notification
    let isConnected = false;
    let reconnectCount = reconnectAttempt;

    const isCurrentEventSource = () => this.eventSources.get(conversationId) === eventSource;

    // Handle connection open
    eventSource.onopen = () => {
      if (!isCurrentEventSource()) return;
      console.log(`[ApiClient] Event stream connected for ${conversationId}`);
      isConnected = true;
      this.streamTokenDoubtful = false;
    };

    // A connection can die without an error (laptop sleep, network change, a
    // proxy that dropped it): the browser keeps waiting and the chat looks idle.
    const watchForSilence = () => {
      const timers = this.eventStreamTimers.get(conversationId);
      window.clearTimeout(timers?.silenceTimer);
      const silenceTimer = window.setTimeout(() => {
        console.warn(`[ApiClient] Event stream for ${conversationId} went silent, reconnecting`);
        this.giveUpPosts(conversationId, [...(this.unansweredPosts.get(conversationId) ?? [])]);
        handleStreamError(true);
      }, EVENT_STREAM_SILENCE_MS);
      this.eventStreamTimers.set(conversationId, { ...timers, silenceTimer });
    };

    eventSource.onmessage = (event) => {
      if (!isCurrentEventSource()) return;
      watchForSilence();
      try {
        const data = JSON.parse(event.data);
        if (typeof data.event_cursor === 'string') {
          this.eventCursors.set(conversationId, data.event_cursor);
        } else if (data.type === 'connected') {
          this.eventCursors.delete(conversationId);
        }

        // Skip logging pings to avoid console spam
        //if (data.type !== 'ping') {
        //  console.log(`[ApiClient] Event received for ${conversationId}:`, {
        //    ...data,
        //    eventSourceUrl: eventSource.url,
        //  });
        //}

        switch (data.type) {
          case 'message_added':
            console.log(`[ApiClient] Message added:`, data.message);
            callbacks.onMessageAdded(data.message, data.client_id);
            break;

          case 'generation_started':
            console.log(`[ApiClient] Generation started`, data);
            callbacks.onMessageStart();
            break;

          case 'generation_progress':
            //console.log(`[ApiClient] Generation progress:`, data.token);
            callbacks.onToken(data.token);
            break;

          case 'generation_retry':
            callbacks.onGenerationRetry?.({
              attempt: data.attempt,
              maxAttempts: data.max_attempts,
              delay: data.delay,
              reason: data.reason,
            });
            break;

          case 'generation_complete':
            console.log(`[ApiClient] Generation complete:`, data.message);
            callbacks.onMessageComplete(data.message);
            break;

          case 'step_complete':
            console.log(`[ApiClient] Step complete`);
            callbacks.onStepComplete?.();
            break;

          case 'tool_pending': {
            console.log(`[ApiClient] Tool pending:`, data);
            const pendingToolEvent = data as ToolPendingEvent;
            emitServerApprovedTool(
              conversationId,
              pendingToolEvent.tool_id,
              pendingToolEvent.tooluse?.tool,
              pendingToolEvent.auto_confirm,
              pendingToolEvent.approval_source
            );
            callbacks.onToolPending(
              pendingToolEvent.tool_id,
              pendingToolEvent.tooluse,
              pendingToolEvent.auto_confirm
            );
            break;
          }

          case 'tool_executing': {
            console.log(`[ApiClient] Tool executing:`, data);
            const toolExecutingEvent = data as { tool_id: string };
            callbacks.onToolExecuting(toolExecutingEvent.tool_id);
            break;
          }

          case 'tool_output': {
            console.log(`[ApiClient] Tool output:`, data);
            const toolOutputEvent = data as { tool_id: string; output: string };
            callbacks.onToolOutput?.(toolOutputEvent.tool_id, toolOutputEvent.output);
            break;
          }

          case 'tool_complete': {
            console.log(`[ApiClient] Tool complete:`, data);
            const toolCompleteEvent = data as ToolCompleteEvent;
            callbacks.onToolComplete?.(
              toolCompleteEvent.tool_id,
              toolCompleteEvent.duration_ms,
              toolCompleteEvent.success
            );
            break;
          }

          case 'elicit_pending': {
            callbacks.onElicitPending?.(toPendingElicitation(data as ElicitPendingEvent));
            break;
          }

          case 'error':
            console.error(`[ApiClient] Error event:`, data);
            callbacks.onError(data.error);
            break;

          case 'ping':
            // Pings arrive several times a second; log them only when asked.
            if (isEventDebugEnabled()) console.debug(`[ApiClient] ping`);
            break;

          case 'tool_state':
            callbacks.onToolState?.({
              generating: data.generating ?? false,
              pendingTools: data.pending_tools ?? [],
              executingTools: toExecutingToolIds(data.executing_tools),
            });
            break;

          case 'connected':
            console.log(`[ApiClient] Session connected event:`, data);
            // Resolve the promise with the session ID
            this.sessions$.set(conversationId, data.session_id);
            // Clear the session ID timeout
            window.clearTimeout(sessionIdTimeout);
            this.ungreetedStreams.delete(conversationId);
            this.eventStreamTimers.set(conversationId, {
              ...this.eventStreamTimers.get(conversationId),
              sessionIdTimeout: undefined,
            });
            reconnectCount = 0; // Reset reconnect count after the server handshake succeeds
            {
              // Everything sent before this greeting went out on the old connection,
              // also what was sent after this stream was created but before it answered.
              const olderPosts = [...(this.unansweredPosts.get(conversationId) ?? [])];
              if (olderPosts.length > 0) {
                setTimeout(
                  () => this.giveUpPosts(conversationId, olderPosts),
                  ANSWER_AFTER_RECONNECT_MS
                );
              }
            }
            {
              const dead = this.deadStreamRetries.get(conversationId);
              if (dead?.timer !== undefined) window.clearTimeout(dead.timer);
              this.deadStreamRetries.delete(conversationId);
            }
            // Notify that connection is established
            callbacks.onConnectionState?.({ status: 'connected' });
            // Apply the snapshot before onConnected can start new local work;
            // the server captured it before any step requested by that callback.
            // Report idle handshakes too, so consumers can discard disconnected
            // turn recovery rather than retaining it for a later unrelated turn.
            if (callbacks.onReconnectState) {
              callbacks.onReconnectState({
                generating: data.generating ?? false,
                latestUserTimestamp: data.latest_user_timestamp ?? undefined,
                reconnectAttempt: Math.max(reconnectAttempt, resumeAttempt),
                resumed: data.resumed,
                pendingTools: data.pending_tools ?? [],
                executingTools: toExecutingToolIds(data.executing_tools),
                // Absent on servers that predate the replay: leave state alone.
                pendingElicitations: Array.isArray(data.pending_elicitations)
                  ? (data.pending_elicitations as ElicitPendingEvent[]).map(toPendingElicitation)
                  : undefined,
              });
            }
            callbacks.onConnected?.();
            break;

          case 'conversation_edited':
            console.log(`[ApiClient] Conversation edited:`, data);
            callbacks.onConversationEdited?.(data);
            break;

          case 'interrupted':
            callbacks.onInterrupted(data.message);
            break;

          case 'config_changed':
            console.log(`[ApiClient] Config changed:`, data);
            if (callbacks.onConfigChanged) {
              callbacks.onConfigChanged(data.config, data.changed_fields || []);
            }
            break;

          case 'conversation_deleted':
            // Nothing is left to reconnect to.
            this.closeEventStream(conversationId);
            if (!this.deletedHere.has(conversationId)) callbacks.onConversationDeleted?.();
            break;

          case 'watch_event': {
            console.log(`[ApiClient] Watch event:`, data);
            const watch = data as {
              kind: string;
              status: string;
              ref: string;
              message: string;
            };
            callbacks.onWatchEvent?.(watch);
            callbacks.onMessageAdded({
              role: 'system',
              content: formatWatchEventContent(watch),
              timestamp: new Date().toISOString(),
              // No server row will ever match it; the reconnect resync keeps it.
              _synthetic: true,
            });
            break;
          }

          default:
            console.warn(`[ApiClient] Unknown event type:`, data);
            break;
        }
      } catch (e) {
        console.error('Error parsing event data:', e);
      }
    };

    const handleStreamError = (wentSilent = false) => {
      if (!isCurrentEventSource()) return;
      window.clearTimeout(this.eventStreamTimers.get(conversationId)?.silenceTimer);
      console.error(`[ApiClient] Event stream error for ${conversationId}:`);

      // Clear the session ID timeout
      window.clearTimeout(sessionIdTimeout);
      this.ungreetedStreams.delete(conversationId);
      this.eventStreamTimers.set(conversationId, {
        ...this.eventStreamTimers.get(conversationId),
        sessionIdTimeout: undefined,
      });

      // Close the old EventSource and clean up — we'll reconnect from scratch
      const wasConnected = isConnected;
      if (!wasConnected) this.streamTokenDoubtful = true;
      if (isConnected) {
        isConnected = false;
      }
      eventSource.close();
      this.eventSources.delete(conversationId);

      // The error carries no status. Ask with a normal request, whose refusal
      // sets signInEnded$ (fetchJson) and so ends the retries scheduled below.
      if (cloudSignInExpired(this)) {
        this.fetchJson(`${this.baseUrl}/api/v2/user`).catch(() => {});
      }

      // Decide whether to skip the sseToken on the next retry.
      // Never clear this.sseToken: the ApiClient is pooled and clearing it would
      // permanently downgrade ALL future subscriptions from this client instance to
      // JWT-in-URL, even if the failure was a transient network error.
      //
      // Only bypass the sseToken when cookie auth is actually available as a fallback.
      // EventSource.onerror carries no status code, so it cannot distinguish a transient
      // network failure from an auth rejection. On a cross-origin server authCookieSet is
      // false and skipping the sseToken leaves the retry with NO credentials at all
      // (the JWT-in-URL branch is suppressed by the same flag), so a network blip would
      // permanently drop a valid token for the whole reconnect cycle. Retry with the same
      // token instead. When a cookie IS set, downgrading to cookie auth is safe.
      // Note: this.sseToken is set once in the constructor and never cleared, so
      // the sseToken branch always fires before the JWT-fallback branch when
      // skipSseToken=false — there is no JWT exposure risk in the cross-origin path.
      const nextSkipSse =
        skipSseToken || // already bypassing — keep it bypassed
        // Silence says nothing about credentials: the stream had been accepted.
        (!wentSilent && this.sseToken !== null && this.authCookieSet); // only bypass when cookie auth is available
      if (nextSkipSse && !skipSseToken && this.sseToken !== null) {
        console.warn(
          '[ApiClient] SSE token bypassed for reconnect (may be expired or connection issue). ' +
            `wasConnected=${wasConnected}, attempt=${reconnectCount}. ` +
            'Token preserved on client for future subscriptions.'
        );
      }

      // Attempt retry with exponential backoff regardless of whether
      // we were previously connected (dropped stream) or never connected
      // (initial failure). Both paths use the same retry budget.
      if (reconnectCount < maxReconnects) {
        reconnectCount++;

        const delay = Math.pow(2, reconnectCount - 1) * 1000;

        console.log(
          `[ApiClient] Reconnecting in ${delay}ms (attempt ${reconnectCount}/${maxReconnects})`
        );

        callbacks.onConnectionState?.({
          status: 'reconnecting',
          attempt: reconnectCount,
          maxAttempts: maxReconnects,
          retryInMs: delay,
        });

        const reconnectTimer = window.setTimeout(() => {
          reconnect(reconnectCount, nextSkipSse);
        }, delay);
        this.eventStreamTimers.set(conversationId, {
          ...this.eventStreamTimers.get(conversationId),
          reconnectTimer,
        });
      } else {
        console.warn(
          `[ApiClient] Max reconnects (${maxReconnects}) reached; retrying slowly in the background`
        );
        this.scheduleDeadStreamRetry(conversationId);
        callbacks.onConnectionState?.({
          status: 'disconnected',
          message: wasConnected
            ? 'Connection lost and max reconnects reached'
            : 'Failed to connect to event stream',
        });
        callbacks.onError?.(
          wasConnected
            ? 'Connection lost and max reconnects reached'
            : 'Failed to connect to event stream'
        );
      }
    };
    eventSource.onerror = () => handleStreamError();
  }

  /** Close the stream of a hidden page until it is shown again, then replay what it missed. */
  pauseEventStream(conversationId: string): void {
    if (!this.eventCallbacks.has(conversationId)) return;
    window.clearTimeout(this.deadStreamRetries.get(conversationId)?.timer);
    this.teardownEventStream(conversationId);
    // Preserve the diagnosis for wake, but invalidate a pending probe's callback.
    const seen = this.ungreetedStreams.get(conversationId);
    if (seen) this.ungreetedStreams.set(conversationId, { ...seen });
    this.deadStreamRetries.set(conversationId, { attempt: 1 });
    this.installWakeListeners();
  }

  // Conversations this page deleted itself; their own echo needs no notice.
  private deletedHere = new Set<string>();

  /** The app no longer wants events for this conversation. */
  closeEventStream(conversationId: string): void {
    this.eventCallbacks.delete(conversationId);
    this.eventCursors.delete(conversationId);
    this.pendingFullLogResyncs.delete(conversationId);
    const resync = this.logResyncs.get(conversationId);
    if (resync) {
      // The in-flight and queued resyncs belong to the closed stream.
      resync.rerun = false;
      resync.epoch += 1;
    }
    this.logResyncAborts.get(conversationId)?.abort();
    window.clearTimeout(this.resyncsAgain.get(conversationId)?.timer);
    this.resyncsAgain.delete(conversationId);
    const dead = this.deadStreamRetries.get(conversationId);
    if (dead?.timer !== undefined) window.clearTimeout(dead.timer);
    this.deadStreamRetries.delete(conversationId);
    this.ungreetedStreams.delete(conversationId);
    this.teardownEventStream(conversationId);
  }

  /** Close the current connection and its timers; callbacks survive for a reconnect. */
  private teardownEventStream(conversationId: string): void {
    const timers = this.eventStreamTimers.get(conversationId);
    if (timers?.reconnectTimer !== undefined) {
      window.clearTimeout(timers.reconnectTimer);
    }
    if (timers?.sessionIdTimeout !== undefined) {
      window.clearTimeout(timers.sessionIdTimeout);
    }
    window.clearTimeout(timers?.silenceTimer);
    this.eventStreamTimers.delete(conversationId);

    if (this.eventSources.has(conversationId)) {
      this.eventSources.get(conversationId)!.close();
      this.eventSources.delete(conversationId);
    }
  }

  async getUserInfo(): Promise<UserInfo> {
    if (!this.isConnected) {
      throw new ApiClientError('Not connected to API');
    }
    // Return cached if available
    const cached = this.userInfo$.get();
    if (cached) return cached;
    const info = await this.fetchJson<UserInfo>(`${this.baseUrl}/api/v2/user`);
    this.userInfo$.set(info);
    return info;
  }

  /** Server --default-workspace from the last getServerInfo(), if any. */
  private serverDefaultWorkspace: string | undefined;

  async getServerInfo(): Promise<ServerInfo> {
    if (!this.isConnected) {
      throw new ApiClientError('Not connected to API');
    }
    const data = await this.fetchJson<ServerInfo>(`${this.baseUrl}/api/v2`);
    this.serverDefaultWorkspace = data.default_workspace?.path;
    return data;
  }

  /** The folder the server was started in; null when it has none to offer. */
  async getServerDirectory(): Promise<string | null> {
    if (!this.isConnected) {
      throw new ApiClientError('Not connected to API');
    }
    const { path } = await this.fetchJson<{ path: string | null }>(
      `${this.baseUrl}/api/v2/server/directory`
    );
    return path;
  }

  async getConversations(
    limit: number = 100,
    detail: boolean = false
  ): Promise<ConversationSummary[]> {
    if (!this.isConnected) {
      throw new ApiClientError('Not connected to API');
    }
    try {
      const conversations = await this.fetchJson<ConversationSummary[]>(
        `${this.baseUrl}/api/v2/conversations?limit=${limit}&detail=${detail}`
      );
      rememberConversationIds(conversations.map((conv) => conv.id));
      return conversations;
    } catch (error) {
      if (error instanceof DOMException && error.name === 'AbortError') {
        throw new ApiClientError('Request aborted', 499);
      }
      throw error;
    }
  }

  async searchConversations(
    query: string,
    limit: number = 20,
    detail: boolean = false
  ): Promise<ConversationSummary[]> {
    if (!this.isConnected) {
      throw new ApiClientError('Not connected to API');
    }
    try {
      const conversations = await this.fetchJson<ConversationSummary[]>(
        `${this.baseUrl}/api/v2/conversations?q=${encodeURIComponent(query)}&limit=${limit}&detail=${detail}`
      );
      rememberConversationIds(conversations.map((conv) => conv.id));
      return conversations;
    } catch (error) {
      if (error instanceof DOMException && error.name === 'AbortError') {
        throw new ApiClientError('Request aborted', 499);
      }
      throw error;
    }
  }

  async getConversationsPaginated(
    cursor: string | undefined = undefined,
    pageSize: number = 50,
    detail: boolean = false
  ): Promise<{
    conversations: ConversationSummary[];
    nextCursor: string | undefined;
  }> {
    if (!this.isConnected) {
      throw new ApiClientError('Not connected to API');
    }
    try {
      let url = `${this.baseUrl}/api/v2/conversations?limit=${pageSize}&paginated=1&detail=${detail}`;
      if (cursor !== undefined) {
        url += `&cursor=${encodeURIComponent(cursor)}`;
      }
      // Tolerate both the paginated shape ({ conversations, next_cursor })
      // and a legacy bare-list shape ([...]) returned by servers older than #2860.
      const response = await this.fetchJson<
        | {
            conversations: ConversationSummary[];
            next_cursor: string | null;
          }
        | ConversationSummary[]
      >(url);

      const conversations = Array.isArray(response)
        ? response
        : Array.isArray(response?.conversations)
          ? response.conversations
          : [];
      const nextCursor = Array.isArray(response) ? undefined : (response.next_cursor ?? undefined);

      rememberConversationIds(conversations.map((conv) => conv.id));
      return { conversations, nextCursor };
    } catch (error) {
      if (error instanceof DOMException && error.name === 'AbortError') {
        throw new ApiClientError('Request aborted', 499);
      }
      throw error;
    }
  }

  async getConversation(
    logfile: string,
    params?: { limit?: number; before?: number },
    options?: { detached?: boolean; signal?: AbortSignal }
  ): Promise<ConversationResponse> {
    if (!this.isConnected) {
      throw new ApiClientError(
        `Not connected to ${this.baseUrl}. Check that the server runs at this address.`
      );
    }
    try {
      let url = `${this.baseUrl}/api/v2/conversations/${encodeURIComponent(logfile)}`;
      if (params?.limit !== undefined || params?.before !== undefined) {
        const qs = new URLSearchParams();
        if (params.limit !== undefined) qs.set('limit', String(params.limit));
        if (params.before !== undefined) qs.set('before', String(params.before));
        url = `${url}?${qs.toString()}`;
      }
      // A detached request (the reconnect resync) must not share the last
      // step()'s controller: the next step() aborts it first thing. It passes
      // its own signal instead, so a stalled history request cannot outlive
      // the recovery attempt (see resyncLogOnce).
      const response = await this.fetchJson<ConversationResponse>(url, {
        signal: options?.signal ?? (options?.detached ? undefined : this.controller?.signal),
      });
      return response;
    } catch (error) {
      if (error instanceof DOMException && error.name === 'AbortError') {
        throw new ApiClientError('Request aborted', 499);
      }
      console.log('[ApiClient] getConversation error:', error);
      throw error;
    }
  }

  async forkConversation(
    logfile: string,
    afterMessage: number,
    branch: string = 'main'
  ): Promise<string> {
    if (!this.isConnected) {
      throw new ApiClientError('Not connected to API');
    }
    try {
      const params = new URLSearchParams({
        after_message: String(afterMessage),
      });
      if (branch && branch !== 'main') {
        params.set('branch', branch);
      }
      const response = await this.fetchJson<{
        status: string;
        session_id: string;
        conversation_id: string;
      }>(
        `${this.baseUrl}/api/v2/conversations/${encodeURIComponent(logfile)}/fork?${params.toString()}`,
        {
          method: 'POST',
        }
      );
      this.sessions$.set(response.conversation_id, response.session_id);
      return response.conversation_id;
    } catch (error) {
      if (error instanceof DOMException && error.name === 'AbortError') {
        throw new ApiClientError('Request aborted', 499);
      }
      throw error;
    }
  }

  async createConversation(
    logfile: string,
    messages: Message[],
    config?: {
      chat?: { model?: string; reasoning_effort?: string; stream?: boolean; workspace?: string };
    }
  ): Promise<{ status: string; session_id: string }> {
    if (!this.isConnected) {
      console.error('Attempted to create conversation while disconnected');
      throw new ApiClientError('Not connected to API');
    }
    try {
      // '.' is the selector's unset choice: send no workspace so the server
      // applies its default (--default-workspace, else @log), as text sends do.
      const chat = config?.chat && {
        ...config.chat,
        workspace: requestWorkspace(config.chat.workspace),
      };
      const request: CreateConversationRequest = {
        messages,
        ...(config && { config: { ...config, ...(chat && { chat }) } }),
      };
      const response = await this.fetchJson<{
        status: string;
        session_id: string;
        conversation_id: string;
      }>(`${this.baseUrl}/api/v2/conversations/${encodeURIComponent(logfile)}`, {
        method: 'PUT',
        body: JSON.stringify(request),
      });

      // Store the session ID only if not already set by SSE
      const existingSessionId = this.sessions$.get(logfile).get();
      if (!existingSessionId) {
        this.sessions$.set(logfile, response.session_id);
        console.log(
          `[ApiClient] Stored session ID from createConversation: ${response.session_id}`
        );
      } else {
        console.log(
          `[ApiClient] Session ID already exists from SSE, not overwriting: ${existingSessionId}`
        );
      }

      return response;
    } catch (error) {
      if (error instanceof DOMException && error.name === 'AbortError') {
        throw new ApiClientError('Request aborted', 499);
      }
      console.error('Create conversation error:', error);
      throw error;
    }
  }

  /**
   * Reconcile local log order with the server after a late attachment POST
   * or a successful Retry of a previously rejected POST. Edit/delete bump
   * logRevision; a snapshot fetched across that change is stale and can
   * restore deleted messages or overwrite edits. Retry once, then keep
   * local if the log is still mutating.
   */
  async reconcileLateUploadOrder(conversationId: string): Promise<void> {
    const state = conversations$.get(conversationId);
    // A fallback order is not authoritative, even though the POST succeeded.
    // Keep positional mutations blocked on GET failure or a repeatedly stale GET.
    state?.historyOrderUncertain.set(true);
    const applyIfUnchanged = async (revision: number): Promise<boolean> => {
      const controller = new AbortController();
      const data = await this.postWhileAlive(conversationId, controller, () =>
        this.getConversation(conversationId, undefined, { signal: controller.signal })
      );
      if (currentLogRevision(conversationId) !== revision) {
        return false;
      }
      const local = state?.data.log.get() ?? [];
      // A live assistant has a client-generated timestamp until completion.
      // Do not guess its server identity or publish duplicate positional rows.
      // Timestamp-less local rows are similarly ambiguous; an authoritative
      // history reload remains the safe recovery path in that case.
      if (
        local.some(
          (entry) =>
            !entry.timestamp ||
            ('isComplete' in entry &&
              entry.isComplete === false &&
              !data.log.some((saved) => sameLogMessage(entry, saved)))
        )
      ) {
        return false;
      }
      // Keep Retry metadata and append entries absent from this snapshot in
      // their local order (including newer SSE messages). Only the snapshot
      // prefix has authoritative server indices.
      replaceLog(conversationId, mergeAuthoritativeLogPrefix(conversationId, data.log));
      state?.historyOrderUncertain.set(false);
      return true;
    };

    const firstRevision = currentLogRevision(conversationId);
    if (await applyIfUnchanged(firstRevision)) {
      return;
    }
    const retryRevision = currentLogRevision(conversationId);
    await applyIfUnchanged(retryRevision);
  }

  /**
   * Recover persisted messages after reconnect. An expired cursor needs a
   * full log because the missing events may include changes to older rows.
   * A local edit/delete while the request is in flight already returned an
   * authoritative log, so the snapshot is discarded in that case.
   */
  async resyncLogAfterReconnect(
    conversationId: string,
    { full = false }: { full?: boolean } = {}
  ): Promise<void> {
    if (full) this.pendingFullLogResyncs.set(conversationId, Symbol());
    // Serialize per conversation. Concurrent requests would read the same
    // logRevision, and the first write would make the second (possibly newer)
    // snapshot look stale. A reconnect during a resync re-runs it afterwards.
    const active = this.logResyncs.get(conversationId);
    if (active) {
      active.rerun = true;
      return active.running;
    }
    const entry: LogResync = {
      rerun: false,
      epoch: 0,
      running: Promise.resolve(),
      timeouts: 0,
      stale: 0,
      missed: true,
    };
    this.logResyncs.set(conversationId, entry);
    entry.running = (async () => {
      try {
        for (;;) {
          entry.rerun = false;
          try {
            await this.resyncLogOnce(conversationId, entry);
          } catch (error) {
            if (!entry.rerun) throw error;
            continue;
          }
          if (!entry.rerun) return;
        }
      } finally {
        this.logResyncs.delete(conversationId);
        if (entry.epoch === 0) this.resyncAgainIfUnsettled(conversationId, entry.missed);
      }
    })();
    return entry.running;
  }

  /**
   * The event stream can be back while the history request still fails, or the log
   * can change under every snapshot. No reconnect follows then, so without another
   * look missed messages stay missing and a send stays unconfirmed, with no Retry.
   */
  private resyncAgainIfUnsettled(conversationId: string, missed: boolean): void {
    const previous = this.resyncsAgain.get(conversationId);
    window.clearTimeout(previous?.timer);
    this.resyncsAgain.delete(conversationId);
    const log = (conversations$.get(conversationId)?.data.log.peek() ?? []) as Message[];
    const unconfirmed = log.some(
      (message) => message._status === 'failed' && message._retry?.persistence === 'unknown'
    );
    const attempt = (previous?.attempt ?? 0) + 1;
    if ((!missed && !unconfirmed) || attempt > RESYNC_AGAIN_MAX_ATTEMPTS) return;
    const delay = Math.min(RESYNC_AGAIN_DELAY_MS * 2 ** (attempt - 1), RESYNC_AGAIN_MAX_DELAY_MS);
    const timer = window.setTimeout(() => {
      this.resyncLogAfterReconnect(conversationId).catch(() => {});
    }, delay);
    this.resyncsAgain.set(conversationId, { attempt, timer });
  }

  private async resyncLogOnce(conversationId: string, entry: LogResync): Promise<void> {
    const state = conversations$.get(conversationId);
    if (!state?.peek()) return;
    const branch = state.currentBranch.peek();
    const full = this.pendingFullLogResyncs.get(conversationId);
    // A normal refresh is for the main log window. A replay gap also needs
    // fresh branch histories, without switching the user's selected branch.
    entry.missed = full !== undefined || branch === 'main';
    if (!entry.missed) return;
    const revision = currentLogRevision(conversationId);
    const epoch = entry.epoch;
    // Copy: legend-state replaces rows inside the live array in place.
    const logAtStart = [...(state.data.log.peek() as Message[])];
    const lastAtStart = logAtStart[logAtStart.length - 1];
    const lengthAtStart = logAtStart.length;
    const pendingAtStart = logAtStart.filter((message) => message._status === 'pending');
    // Only the rows before a prompt tell where the server has it. The last page alone may
    // not reach back to them, and the prompt would then be kept behind that page for good.
    const unconfirmed = logAtStart.some(
      (message) => message._status !== 'sent' && message._retry?.persistence === 'unknown'
    );
    const offsetAtStart = state.logOffset.peek();
    // The resync has its own cancellation, independent of `step()`: a stalled
    // history request would otherwise block every later reconnect (they wait
    // on this promise) and keep its result applied after the stream closed.
    const abort = new AbortController();
    this.logResyncAborts.set(conversationId, abort);
    let timedOut = false;
    const timeout = setTimeout(() => {
      timedOut = true;
      abort.abort();
    }, RECONNECT_RESYNC_TIMEOUT_MS);
    let data: ConversationResponse;
    try {
      data = await this.getConversation(
        conversationId,
        full || unconfirmed ? undefined : { limit: RECONNECT_RESYNC_LIMIT },
        { detached: true, signal: abort.signal }
      );
    } catch (error) {
      // A cancelled attempt (stream closed, log edited) recovers nothing; the
      // next reconnect retries it. A timeout is not a decision to stop: the
      // history fetch is the only way lost events come back, so retry it a
      // bounded number of times instead of silently leaving the gap.
      if (abort.signal.aborted) {
        if (timedOut && entry.timeouts < RECONNECT_RESYNC_MAX_TIMEOUT_RETRIES) {
          entry.timeouts += 1;
          entry.rerun = true;
        }
        return;
      }
      throw error;
    } finally {
      clearTimeout(timeout);
      if (this.logResyncAborts.get(conversationId) === abort) {
        this.logResyncAborts.delete(conversationId);
      }
    }
    const snapshot = branch === 'main' ? data?.log : data?.branches?.[branch];
    if (
      entry.epoch !== epoch ||
      !state.peek() ||
      currentLogRevision(conversationId) !== revision ||
      state.currentBranch.peek() !== branch ||
      !Array.isArray(snapshot)
    ) {
      if (entry.epoch === epoch && entry.stale++ < RECONNECT_RESYNC_MAX_STALE) entry.rerun = true;
      return;
    }
    entry.missed = false;
    const local = state.data.log.peek() as Message[];
    // Rows the stream delivered are the ones after the last row present at
    // the start. "Load older messages" prepends without bumping logRevision,
    // so growth alone would count an older page as arrivals. Without a start
    // row to anchor on, fall back to discounting the cursor move.
    const anchor = lastAtStart === undefined ? -1 : local.lastIndexOf(lastAtStart);
    const arrivedCount =
      anchor >= 0
        ? local.length - 1 - anchor
        : Math.max(0, local.length - lengthAtStart - (offsetAtStart - state.logOffset.peek()));
    const mergeOptions = {
      generating: state.isGenerating.peek(),
      localOffset: state.logOffset.peek(),
      arrivedCount,
      pendingAtStart,
      startRows: logAtStart,
    };
    const { log, window } = mergeReconnectSnapshot(local, snapshot, {
      ...mergeOptions,
      snapshotOffset: branch === 'main' ? (data.before ?? 0) : 0,
      snapshotHasMore: branch === 'main' && (data.has_more ?? false),
    });
    const unchanged =
      !window &&
      log.length === local.length &&
      log.every((entry, index) => JSON.stringify(entry) === JSON.stringify(local[index]));
    batch(() => {
      // Branch arrays are full histories: never put the paginated display
      // window in branches.main. Keep live rows in the selected branch.
      if (Array.isArray(data.branches?.[branch])) {
        const branchLog =
          branch === 'main'
            ? mergeReconnectSnapshot(local, data.branches.main, {
                ...mergeOptions,
                snapshotOffset: 0,
                snapshotHasMore: false,
              }).log
            : log;
        updateBranches(conversationId, { ...data.branches, [branch]: branchLog });
      }
      if (!unchanged) {
        replaceLogWindow(
          conversationId,
          log,
          window?.logOffset ?? state.logOffset.peek(),
          window?.hasMoreBefore ?? state.hasMoreBefore.peek()
        );
      }
    });
    if (full && !data.has_more && this.pendingFullLogResyncs.get(conversationId) === full) {
      this.pendingFullLogResyncs.delete(conversationId);
    }
  }

  /**
   * Create a conversation with immediate placeholder and background sync.
   * This ensures instant navigation while handling server sync transparently.
   */
  async createConversationWithPlaceholder(
    userMessage: string,
    options?: {
      model?: string;
      stream?: boolean;
      workspace?: string;
      pendingFiles?: File[];
      onFilesUploaded?: () => void;
      /** Called once the server has saved the initial message. */
      onMessageSaved?: (conversationId: string) => void;
      maxTokens?: number;
      temperature?: number;
      topP?: number;
      reasoningEffort?: string;
    }
  ): Promise<string> {
    // Generate conversation ID immediately
    const conversationId = generateConversationId();

    // Create user message (files will be added after upload)
    const message: Message = {
      role: 'user',
      content: userMessage,
      timestamp: new Date().toISOString(),
      _status: 'pending',
    };

    // Create placeholder conversation in store immediately.
    // needsInitialStep is always true: useConversation triggers step() after subscribing,
    // which fixes the race condition where step() was called before the chat page mounted.
    initConversation(
      conversationId,
      {
        id: conversationId,
        name: displayNameFromId(conversationId),
        log: [message],
        logfile: conversationId,
        branches: {},
        // Unset workspace: the server applies its --default-workspace, else @log.
        workspace: requestWorkspace(options?.workspace) ?? this.serverDefaultWorkspace ?? '@log',
      },
      {
        needsInitialStep: true,
        initialStepStream: options?.stream,
        pendingModel: options?.model,
      }
    );
    // Pre-set generating so Stop appears with the first chat render, collapsing
    // "message appears" and "response starts indicating" into one visual event.
    // Stop before the SSE session exists cancels this pending initial step
    // (useConversation.interruptGeneration). A rejected initial step() also
    // clears the flag. onMessageStart re-sets it (no-op); onError/onInterrupted
    // remain the SSE failure/interrupt paths.
    setGenerating(conversationId, true);
    if (options?.maxTokens !== undefined) {
      setMaxTokens(conversationId, options.maxTokens);
    }
    if (options?.temperature !== undefined) {
      setTemperature(conversationId, options.temperature);
    }
    if (options?.topP !== undefined) {
      setTopP(conversationId, options.topP);
    }

    // Fire server-side creation in the background so the caller can navigate
    // immediately without waiting for the round-trip.  subscribeToEvents
    // awaits this promise before opening the SSE stream, preserving the
    // invariant that the conversation exists on the server before any event
    // subscription is attempted.
    const create = async (client: ApiClient, isRetry: boolean) => {
      if (options?.pendingFiles?.length) {
        // When files are attached: create an empty conversation first (no message yet),
        // upload files, then send ONE complete message with file paths.
        // This avoids the duplicate-message bug where createConversation sent msg_no_files
        // and sendMessage sent a second copy of msg_with_files.
        await this.createConversation(conversationId, [], {
          chat: {
            model: options?.model,
            reasoning_effort: options?.reasoningEffort,
            stream: options?.stream,
            workspace: requestWorkspace(options?.workspace),
          },
        });
        let uploadResult;
        try {
          uploadResult = await this.uploadFiles(conversationId, options.pendingFiles);
        } catch (error) {
          throw new AttachmentUploadError(error);
        }
        const filePaths = uploadResult.files.map((f) => f.path);
        const attachedMessage = { ...message, files: filePaths };
        replaceMessageByTimestamp(conversationId, message.timestamp!, attachedMessage);
        let saved = false;
        try {
          const sent = await this.sendMessage(conversationId, attachedMessage);
          // A command that left nothing to answer must not be stepped.
          if (sent?.awaiting_reply === false) {
            stopPlaceholderGeneration(conversationId, message.timestamp!);
          }
          attachedMessage._status = 'sent';
          attachedMessage._retry = {
            persistence: 'saved',
            options: {
              model: options?.model,
              reasoningEffort: options?.reasoningEffort,
              stream: options?.stream,
              maxTokens: options?.maxTokens,
              temperature: options?.temperature,
              topP: options?.topP,
            },
          };
          replaceMessageByTimestamp(conversationId, message.timestamp!, attachedMessage);
          saved = true;
        } catch (error) {
          // Upload succeeded: transfer ownership to the visible failed message,
          // not back to a composer that might blindly duplicate an ambiguous POST.
          // Patch in place so a newer send during the pending upload is kept.
          stopPlaceholderGeneration(conversationId, message.timestamp!);
          const rejected =
            ApiClientError.isApiError(error) &&
            [400, 401, 403, 404, 409, 413, 422].includes(error.status ?? 0);
          replaceMessageByTimestamp(conversationId, message.timestamp!, {
            ...attachedMessage,
            _status: 'failed',
            // The message row adds what to do: Retry, or check the history first.
            _error: rejected ? 'Message could not be saved' : 'Saving the message may have failed',
            _retry: {
              persistence: rejected ? 'rejected' : 'unknown',
              options: {
                model: options?.model,
                stream: options?.stream,
                maxTokens: options?.maxTokens,
                temperature: options?.temperature,
                topP: options?.topP,
              },
            },
          });
        }
        if (saved) options.onMessageSaved?.(conversationId);
        if (saved && conversationHasOtherMessages(conversationId, message.timestamp!)) {
          // POST appends at save time, not at the placeholder's original position.
          // Timestamp sorting is wrong too: this message still has its old timestamp.
          // Move it to the end as a fallback, then obtain authoritative server order
          // (including any intervening assistant/tool messages) for positional edits.
          const log = conversations$.get(conversationId)!.data.log.get();
          replaceLog(conversationId, [
            ...log.filter((entry) => entry.timestamp !== message.timestamp),
            attachedMessage,
          ]);
          try {
            await this.reconcileLateUploadOrder(conversationId);
          } catch (error) {
            // The POST succeeded. A refresh failure must not turn it into a
            // rejected message whose Retry could duplicate the saved prompt.
            console.warn('[ApiClient] Failed to reconcile uploaded message order:', error);
          }
        }
        // Keep the new-chat draft locked through persistence. The caller
        // navigates as soon as creation resolves, discarding any new files
        // attached if we release the composer while the POST is still pending.
        options.onFilesUploaded?.();
      } else {
        // No files: create conversation with the initial message.
        // useConversation will call step() after subscribing (needsInitialStep: true above).
        try {
          await client.createConversation(conversationId, [message], {
            chat: {
              model: options?.model,
              reasoning_effort: options?.reasoningEffort,
              stream: options?.stream,
              workspace: requestWorkspace(options?.workspace),
            },
          });
        } catch (error) {
          // The id is ours: a conflict means that an earlier attempt was saved
          // and only its response got lost.
          const saved = isRetry && ApiClientError.isApiError(error) && error.status === 409;
          if (!saved) throw error;
        }
        options?.onMessageSaved?.(conversationId);
        // Only a confirmed save permits Retry without risking a duplicate POST.
        replaceMessageByTimestamp(conversationId, message.timestamp!, {
          ...message,
          _status: 'sent',
          _retry: {
            persistence: 'saved',
            options: {
              model: options?.model,
              reasoningEffort: options?.reasoningEffort,
              stream: options?.stream,
              maxTokens: options?.maxTokens,
              temperature: options?.temperature,
              topP: options?.topP,
            },
          },
        });
      }
    };

    const start = (client: ApiClient, isRetry = false): Promise<void> => {
      // Without a connection, createConversation throws before it sends anything.
      const sent = client.isConnected;
      const serverCreation = create(client, isRetry);
      // Attach a catch handler so that if no subscriber ever calls
      // subscribeToEvents, an abandoned rejection doesn't become an
      // UnhandledPromiseRejection and the map entry is cleaned up.
      serverCreation.catch((error) => {
        console.warn('[ApiClient] Background server creation failed (no subscriber):', error);
        if (!options?.pendingFiles?.length) {
          stopPlaceholderGeneration(conversationId, message.timestamp!);
          replaceMessageByTimestamp(conversationId, message.timestamp!, {
            ...message,
            _status: 'failed',
            _error: getApiErrorPresentation(error).description,
            // Creation may have reached the server. Retry repeats the creation
            // under the same id, never the message alone.
            _retry: {
              persistence: 'uncreated',
              options: {
                model: options?.model,
                stream: options?.stream,
                maxTokens: options?.maxTokens,
                temperature: options?.temperature,
                topP: options?.topP,
              },
            },
          });
          const status = ApiClientError.isApiError(error) ? error.status : undefined;
          failedCreations.set(conversationId, {
            refused: !sent || (status !== undefined && ![499, 502, 503, 504].includes(status)),
            retry: (retryClient) => {
              // A stream may have connected if the chat was saved after all. The
              // hook sends the first step when it connects, so connect again.
              retryClient.closeEventStream(conversationId);
              setConnected(conversationId, false);
              replaceMessageByTimestamp(conversationId, message.timestamp!, message);
              updateConversation(conversationId, {
                needsInitialStep: true,
                initialStepStream: options?.stream,
                chatConfig: undefined,
              });
              setGenerating(conversationId, true);
              void start(retryClient, true);
            },
          });
        }
        client.pendingServerCreations.delete(conversationId);
      });
      client.pendingServerCreations.set(conversationId, serverCreation);
      return serverCreation;
    };
    const serverCreation = start(this);

    // NOTE: step() is NOT called here — useConversation calls it after subscribing to SSE.

    // Retain the new-chat composer until attachment upload succeeds. Text-only
    // chats still navigate immediately; a failed attachment attempt may leave
    // an empty server conversation, but must never generate from a stripped one.
    if (options?.pendingFiles?.length) {
      try {
        await serverCreation;
      } catch (error) {
        // Only this placeholder is unsent: another composer may have saved
        // newer messages while the upload was pending. Keep those intact.
        // A later send may already own generation; do not idle it.
        stopPlaceholderGeneration(conversationId, message.timestamp!);
        removeMessage(conversationId, message.timestamp!);
        throw error;
      }
    }
    return conversationId;
  }

  /**
   * Save a user message or run a slash command. `awaiting_reply` is false when a
   * command left nothing for the model to answer; older servers omit it.
   */
  async sendMessage(
    logfile: string,
    message: Message,
    branch: string = 'main'
  ): Promise<{ awaiting_reply?: boolean } | undefined> {
    if (!this.isConnected) {
      throw new ApiClientError('Not connected to API');
    }
    try {
      const request: SendMessageRequest = { ...message, branch, client_id: message._sendId };
      const controller = new AbortController();
      const cancel = this.controller?.signal;
      const forward = () => controller.abort(cancel?.reason);
      if (cancel?.aborted) forward();
      cancel?.addEventListener('abort', forward);
      return await this.postWhileAlive(logfile, controller, () =>
        this.fetchJson<{ status: string; awaiting_reply?: boolean }>(
          `${this.baseUrl}/api/v2/conversations/${encodeURIComponent(logfile)}`,
          {
            method: 'POST',
            body: JSON.stringify(request),
            signal: controller.signal,
          }
        )
      ).finally(() => cancel?.removeEventListener('abort', forward));
    } catch (error) {
      if (error instanceof DOMException && error.name === 'AbortError') {
        throw new ApiClientError('Request aborted', 499);
      }
      throw error;
    }
  }

  /** Add a user message to the running turn; 409 when there is none to steer. */
  async steerConversation(logfile: string, content: string, clientId?: string): Promise<void> {
    // Not fetchJson: an older server answers with HTML, and the status must
    // survive so the message can be queued instead.
    const url = `${this.baseUrl}/api/v2/conversations/${encodeURIComponent(logfile)}/steer`;
    const controller = new AbortController();
    const response = await this.postWhileAlive(logfile, controller, () =>
      fetch(
        url,
        withLocalAddressSpace(url, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            ...(this.authHeader ? { Authorization: this.authHeader } : {}),
          },
          body: JSON.stringify({ content, client_id: clientId }),
          signal: controller.signal,
        })
      )
    );
    if (!response.ok) {
      throw new ApiClientError(`Steer failed: HTTP ${response.status}`, response.status);
    }
  }

  async editMessage(
    logfile: string,
    index: number,
    content?: string,
    truncate: boolean = false,
    files?: string[]
  ): Promise<ConversationResponse> {
    if (!this.isConnected) {
      throw new ApiClientError('Not connected to API');
    }

    // Truncation precedes Regenerate / edit-and-regenerate / tool reruns. Do
    // not remove saved replies until their replacement can use a session.
    // Refuse rather than queue a destructive edit behind a slow handshake:
    // Stop or a newer user action may supersede it while the stream connects.
    // Cached ids survive navigation; require a subscription that can renew them.
    if (truncate && (!this.sessions$.get(logfile).get() || !this.eventCallbacks.has(logfile))) {
      throw new ApiClientError('Conversation is still connecting — retry when connected', 503);
    }
    const url = `${this.baseUrl}/api/v2/conversations/${encodeURIComponent(logfile)}/messages/${index}${truncate ? '?truncate=1' : ''}`;
    const body: Record<string, unknown> = {};
    if (content !== undefined) body.content = content;
    if (files !== undefined) body.files = files;
    return this.fetchJson<ConversationResponse>(url, {
      method: 'PATCH',
      body: JSON.stringify(body),
    });
  }

  async deleteMessage(logfile: string, index: number): Promise<ConversationResponse> {
    if (!this.isConnected) {
      throw new ApiClientError('Not connected to API');
    }
    const url = `${this.baseUrl}/api/v2/conversations/${encodeURIComponent(logfile)}/messages/${index}`;
    return this.fetchJson<ConversationResponse>(url, {
      method: 'DELETE',
    });
  }

  async rerunTools(logfile: string): Promise<{ status: string; tool_ids: string[] }> {
    if (!this.isConnected) {
      throw new ApiClientError('Not connected to API');
    }
    return this.withSession(logfile, (sessionId) =>
      this.fetchJson(`${this.baseUrl}/api/v2/conversations/${encodeURIComponent(logfile)}/rerun`, {
        method: 'POST',
        body: JSON.stringify({ session_id: sessionId }),
      })
    );
  }

  async uploadFiles(
    conversationId: string,
    files: File[]
  ): Promise<{
    files: Array<{
      name: string;
      path: string;
      type: string;
      size: number;
      modified: string;
      mime_type: string | null;
    }>;
  }> {
    if (!this.isConnected) {
      throw new ApiClientError('Not connected to API');
    }

    const formData = new FormData();
    for (const file of files) {
      formData.append('file', file, file.name);
    }

    const headers: Record<string, string> = {};
    if (this.authHeader) {
      headers['Authorization'] = this.authHeader;
    }
    // Note: do NOT set Content-Type — browser sets it with boundary for multipart

    const uploadUrl = `${this.baseUrl}/api/v2/conversations/${encodeURIComponent(conversationId)}/workspace/upload`;
    const response = await fetch(
      uploadUrl,
      withLocalAddressSpace(uploadUrl, { method: 'POST', headers, body: formData })
    );

    if (!response.ok) {
      const errorData = await parseErrorJson(response);
      if (isApiErrorResponse(errorData)) {
        const apiError = normalizeApiError(errorData, response.status);
        throw new ApiClientError(apiError.message, apiError.status, apiError);
      }
      throw new ApiClientError(`Upload failed: ${response.status}`, response.status);
    }
    const data = await response.json();
    return data;
  }

  async transcribeAudio(
    audio: Blob,
    options?: { language?: string; model?: string; signal?: AbortSignal }
  ): Promise<AudioTranscriptionResponse> {
    if (!this.isConnected) {
      throw new ApiClientError('Not connected to API');
    }

    const format = inferTranscriptionFormat(audio.type);
    const formData = new FormData();
    formData.append('file', audio, `speech.${format}`);
    formData.append('format', format);
    if (options?.language) {
      formData.append('language', options.language);
    }
    if (options?.model) {
      formData.append('model', options.model);
    }

    const headers: Record<string, string> = {};
    if (this.authHeader) {
      headers.Authorization = this.authHeader;
    }

    const url = `${this.baseUrl}/api/v2/audio/transcriptions`;
    const response = await fetch(
      url,
      withLocalAddressSpace(url, {
        method: 'POST',
        headers,
        body: formData,
        signal: options?.signal,
      })
    );
    if (!response.ok) {
      const errorData = await parseErrorJson(response);
      if (isApiErrorResponse(errorData)) {
        const apiError = normalizeApiError(errorData, response.status);
        throw new ApiClientError(apiError.message, apiError.status, apiError);
      }
      throw new ApiClientError(`Transcription failed: ${response.status}`, response.status);
    }

    const data = await response.json();
    return data as AudioTranscriptionResponse;
  }

  async step(
    logfile: string,
    model?: string,
    stream: boolean = true,
    branch: string = 'main',
    maxTokens?: number,
    temperature?: number,
    topP?: number,
    reasoningEffort?: string
  ): Promise<void> {
    if (!this.isConnected) {
      throw new Error('Not connected to API');
    }

    // Only abort the previous step request if there is one
    if (this.controller) {
      this.controller.abort();
      this.controller = null;
    }

    // Create new controller for this request
    this.controller = new AbortController();
    // Capture this step's own controller: a newer step() replaces
    // this.controller, so abort checks must use the captured one — otherwise a
    // superseded step sees a live (newer) controller and leaks its AbortError
    // to the caller instead of returning silently.
    const controller = this.controller;

    try {
      // Wait for (or heal) the event stream that supplies the session id.
      let sessionId = await this.ensureSession(logfile, {
        signal: controller.signal,
      });
      console.log(`[ApiClient] Using session ID for generation: ${sessionId}`);

      let headers: {
        [key: string]: string;
      } = {
        'Content-Type': 'application/json',
        Connection: 'keep-alive',
      };

      if (this.authHeader) {
        headers = {
          ...headers,
          Authorization: this.authHeader,
        };
      }

      // Start generation. If the server no longer knows our session (restart or
      // eviction while the tab was open), get a fresh one and retry once.
      if (controller.signal.aborted) {
        throw new DOMException('Superseded by a newer step', 'AbortError');
      }
      const postStep = (sid: string) =>
        this.fetchJson<{ status: string; message: string; session_id: string }>(
          `${this.baseUrl}/api/v2/conversations/${encodeURIComponent(logfile)}/step`,
          {
            method: 'POST',
            headers,
            body: JSON.stringify({
              session_id: sid,
              model,
              branch,
              stream,
              ...(maxTokens !== undefined ? { max_tokens: maxTokens } : {}),
              ...(temperature !== undefined ? { temperature } : {}),
              ...(topP !== undefined ? { top_p: topP } : {}),
              ...(reasoningEffort !== undefined ? { reasoning_effort: reasoningEffort } : {}),
            }),
            signal: controller.signal,
          }
        );
      let request: { status: string; message: string; session_id: string };
      try {
        request = await this.postWhileAlive(logfile, controller, () => postStep(sessionId));
      } catch (error) {
        if (!ApiClient.isSessionGoneError(error)) throw error;
        console.warn(`[ApiClient] Session ${sessionId} expired on the server; renewing`);
        sessionId = await this.renewSession(logfile);
        request = await this.postWhileAlive(logfile, controller, () => postStep(sessionId));
      }
      console.log(`[ApiClient] Generation started:`, request);
    } catch (error) {
      if (controller.signal.aborted && !ApiClientError.isApiError(controller.signal.reason)) {
        console.log('Generation request aborted');
        return;
      }
      throw error;
    }
  }

  /** Answer a pending ``elicit_pending`` request (docs: POST .../elicit/respond). */
  async respondToElicitation(
    logfile: string,
    elicitId: string,
    response: ElicitationResponse
  ): Promise<void> {
    if (!this.isConnected) {
      throw new ApiClientError('Not connected to API');
    }
    await this.fetchJson<{ status: string }>(
      `${this.baseUrl}/api/v2/conversations/${encodeURIComponent(logfile)}/elicit/respond`,
      {
        method: 'POST',
        body: JSON.stringify({
          elicit_id: elicitId,
          action: response.action,
          value: response.value,
          values: response.values,
        }),
        signal: this.controller?.signal,
      }
    );
  }

  async confirmTool(
    logfile: string,
    toolId: string,
    action: 'confirm' | 'edit' | 'skip' | 'auto',
    options?: {
      content?: string;
      count?: number;
    }
  ): Promise<ToolConfirmResult> {
    if (!this.isConnected) {
      throw new ApiClientError('Not connected to API');
    }

    console.log(`[ApiClient] Confirming tool: ${toolId}, action: ${action}`);

    try {
      // Session id from the (healed, if needed) event stream; renewed once if
      // the server no longer knows it.
      const result = await this.withSession(logfile, (sessionId) => {
        const request: ToolConfirmationRequest = {
          session_id: sessionId,
          tool_id: toolId,
          action,
        };

        if (action === 'edit' && options?.content) {
          request.content = options.content;
        } else if (action === 'auto' && options?.count) {
          request.count = options.count;
        }

        console.log(`[ApiClient] Sending tool confirmation request:`, request);

        return this.fetchJson<{
          status: string;
          message?: string;
          continuation_started?: boolean;
          pending_tools?: ToolConfirmResult['pendingTools'];
        }>(`${this.baseUrl}/api/v2/conversations/${encodeURIComponent(logfile)}/tool/confirm`, {
          method: 'POST',
          body: JSON.stringify(request),
          signal: this.controller?.signal,
        });
      });

      console.log(`[ApiClient] Tool confirmation successful`);
      return {
        alreadyHandled: result.message === 'Tool already handled',
        // Older servers omit the field; they always started the reply.
        continuationStarted: result.continuation_started ?? true,
        pendingTools: result.pending_tools ?? [],
      };
    } catch (error) {
      console.error(`[ApiClient] Tool confirmation failed:`, error);
      if (error instanceof DOMException && error.name === 'AbortError') {
        throw new ApiClientError('Request aborted', 499);
      }
      throw error;
    }
  }

  async interruptGeneration(logfile: string): Promise<void> {
    if (!this.isConnected) {
      throw new ApiClientError('Not connected to API');
    }

    try {
      // Get the session ID
      const sessionId: string | undefined = this.sessions$.get(logfile).get();

      if (!sessionId) {
        // Stop clicked before the SSE handshake supplied a session. Nothing to
        // interrupt on the server; the caller cancels any pending local initial-step.
        return;
      }

      await this.fetchJson<{ status: string }>(
        `${this.baseUrl}/api/v2/conversations/${encodeURIComponent(logfile)}/interrupt`,
        {
          method: 'POST',
          body: JSON.stringify({ session_id: sessionId }),
          signal: this.controller?.signal,
        }
      );
    } catch (error) {
      if (error instanceof DOMException && error.name === 'AbortError') {
        throw new ApiClientError('Request aborted', 499);
      }
      throw error;
    }
  }

  async getChatConfig(logfile: string): Promise<ChatConfig> {
    if (!this.isConnected) {
      throw new ApiClientError('Not connected to API');
    }

    const response = await this.fetchJson<ChatConfig>(
      `${this.baseUrl}/api/v2/conversations/${encodeURIComponent(logfile)}/config`
    );

    return response;
  }

  async updateChatConfig(logfile: string, config: ChatConfig): Promise<void> {
    if (!this.isConnected) {
      throw new ApiClientError('Not connected to API');
    }

    await this.fetchJson<{ status: string }>(
      `${this.baseUrl}/api/v2/conversations/${encodeURIComponent(logfile)}/config`,
      {
        method: 'PATCH',
        body: JSON.stringify(config),
        signal: this.controller?.signal,
      }
    );
  }

  /** Save ('session') or revoke ('ask') the conversation's tool approval. Works mid-generation. */
  async setApprovalPolicy(conversationId: string, policy: ApprovalPolicy): Promise<void> {
    if (!this.isConnected) {
      throw new ApiClientError('Not connected to API');
    }

    await this.fetchJson<{ status: string }>(
      `${this.baseUrl}/api/v2/conversations/${encodeURIComponent(conversationId)}/approval-policy`,
      {
        method: 'PUT',
        body: JSON.stringify({ policy }),
        signal: this.controller?.signal,
      }
    );
  }

  /** Keep "don't ask again" for a waiting call. It still has to be confirmed. */
  async rememberPermission(conversationId: string, toolId: string, label: string): Promise<void> {
    await this.fetchJson(
      `${this.baseUrl}/api/v2/conversations/${encodeURIComponent(conversationId)}/project-permissions`,
      {
        method: 'POST',
        body: JSON.stringify({ tool_id: toolId, label }),
        signal: this.controller?.signal,
      }
    );
  }

  async getProjectPermissions(): Promise<ProjectPermission[]> {
    const { projects } = await this.fetchJson<{ projects: ProjectPermission[] }>(
      `${this.baseUrl}/api/v2/project-permissions`,
      { signal: this.controller?.signal }
    );
    return projects;
  }

  async removeProjectPermission(project: string, rule: string[] | null): Promise<void> {
    await this.fetchJson(`${this.baseUrl}/api/v2/project-permissions`, {
      method: 'DELETE',
      body: JSON.stringify({ project, rule }),
      signal: this.controller?.signal,
    });
  }

  async patchConversationMetadata(
    conversationId: string,
    metadata: { starred?: boolean; description?: string | null; tags?: string[] | null }
  ): Promise<void> {
    if (!this.isConnected) {
      throw new ApiClientError('Not connected to API');
    }

    await this.fetchJson<{ starred: boolean; description?: string | null; tags?: string[] }>(
      `${this.baseUrl}/api/v2/conversations/${encodeURIComponent(conversationId)}/metadata`,
      {
        method: 'PATCH',
        body: JSON.stringify(metadata),
        signal: this.controller?.signal,
      }
    );
  }

  async getConversationMetadata(conversationId: string): Promise<{
    starred: boolean;
    description?: string | null;
    tags?: string[];
    pinned_order?: number | null;
  }> {
    if (!this.isConnected) {
      throw new ApiClientError('Not connected to API');
    }

    return this.fetchJson(
      `${this.baseUrl}/api/v2/conversations/${encodeURIComponent(conversationId)}/metadata`
    );
  }

  async deleteConversation(logfile: string): Promise<void> {
    if (!this.isConnected) {
      throw new ApiClientError('Not connected to API');
    }

    this.deletedHere.add(logfile);
    try {
      await this.fetchJson<{ status: string }>(
        `${this.baseUrl}/api/v2/conversations/${encodeURIComponent(logfile)}`,
        {
          method: 'DELETE',
          signal: this.controller?.signal,
        }
      );
    } catch (error) {
      // Refused: a later delete on another device is news again.
      this.deletedHere.delete(logfile);
      throw error;
    }
  }

  async createAgent(agentData: CreateAgentRequest): Promise<CreateAgentResponse> {
    if (!this.isConnected) {
      throw new ApiClientError('Not connected to API');
    }

    console.log('[ApiClient] Creating agent:', agentData);

    try {
      const response = await this.fetchJson<CreateAgentResponse>(`${this.baseUrl}/api/v2/agents`, {
        method: 'PUT',
        body: JSON.stringify(agentData),
        signal: this.controller?.signal,
      });
      console.log('[ApiClient] Agent created successfully:', response);
      return response;
    } catch (error) {
      console.error('[ApiClient] Failed to create agent:', error);
      throw error;
    }
  }

  /**
   * List external sessions. Rejects with a 503 ApiClientError (code
   * not_installed / import_failed / cli_broken / cli_outdated) when the server
   * has no usable provider, and a 500 with code scan_failed when discovery
   * fails — an empty array always means "discovery ran and found nothing".
   * Pass `refresh` to make the server re-probe provider availability.
   */
  async getExternalSessions(
    days = 30,
    options?: { refresh?: boolean }
  ): Promise<ExternalSessionCatalogItem[]> {
    const refresh = options?.refresh ? '&refresh=1' : '';
    const url = `${this.baseUrl}/api/v2/external-sessions?days=${days}${refresh}`;
    const resp = await this.fetchJson<{ sessions: ExternalSessionCatalogItem[] }>(url);
    return resp.sessions ?? [];
  }

  async getSessionCatalog(query: SessionCatalogQuery = {}): Promise<SessionCatalogResponse> {
    const params = new URLSearchParams();
    for (const [key, value] of Object.entries(query)) {
      if (value !== undefined && value !== '' && value !== false) params.set(key, String(value));
    }
    const qs = params.toString();
    return await this.fetchJson<SessionCatalogResponse>(
      `${this.baseUrl}/api/v2/session-catalog${qs ? `?${qs}` : ''}`
    );
  }

  async getExternalSession(id: string, days = 30): Promise<ExternalSessionDetail> {
    const url = `${this.baseUrl}/api/v2/external-sessions/${id}?days=${days}`;
    return await this.fetchJson<ExternalSessionDetail>(url);
  }

  async steerExternalSession(id: string, message: string): Promise<void> {
    const url = `${this.baseUrl}/api/v2/external-sessions/${id}/steer`;
    await this.fetchJson<{ status: string }>(url, {
      method: 'POST',
      body: JSON.stringify({ message }),
    });
  }

  async getSessions(): Promise<ActiveSession[]> {
    const url = `${this.baseUrl}/api/v2/sessions`;
    return await this.fetchJson<ActiveSession[]>(url);
  }

  async getServerHealth(): Promise<ServerHealth> {
    const url = `${this.baseUrl}/api/v2/server/health`;
    return await this.fetchJson<ServerHealth>(url);
  }

  async deleteSession(sessionId: string): Promise<void> {
    const url = `${this.baseUrl}/api/v2/sessions/${sessionId}`;
    await this.fetchJson<{ status: string }>(url, { method: 'DELETE' });
  }

  /** Whether realtime voice works on this server (configured server-side). */
  async getVoiceStatus(): Promise<VoiceStatus> {
    return await this.fetchJson<VoiceStatus>(`${this.baseUrl}/api/v2/voice`);
  }

  /** Get a single-use ticket for a voice call bound to a conversation. */
  async createVoiceSession(conversationId: string, provider?: string): Promise<VoiceSessionTicket> {
    return await this.fetchJson<VoiceSessionTicket>(
      `${this.baseUrl}/api/v2/conversations/${encodeURIComponent(conversationId)}/voice/session`,
      { method: 'POST', body: JSON.stringify(provider ? { provider } : {}) }
    );
  }

  /**
   * WebSocket URL for a voice session: on the API's own host, or on the shared
   * voice gateway when the server is in gateway mode.
   */
  async voiceWebSocketUrl(session: VoiceSessionTicket, conversationId: string): Promise<string> {
    if (session.mode === 'gateway') {
      return await this.gatewayVoiceUrl(session.ticket_url, session.provider, conversationId);
    }
    // Concatenate (not resolve) so a baseUrl with a path prefix is kept.
    const url = new URL(`${this.baseUrl.replace(/\/$/, '')}${session.path}`, window.location.href);
    url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:';
    url.searchParams.set('ticket', session.ticket);
    return url.toString();
  }

  /** Redeem a gateway-mode session with the ticket issuer the server named. */
  private async gatewayVoiceUrl(
    ticketUrl: string,
    provider: string,
    conversationId: string
  ): Promise<string> {
    // Never downgrade: the server token and the call's audio may only travel in
    // plaintext if this server connection already does.
    const plaintextServer = this.baseUrl.startsWith('http:');
    const issuer = new URL(ticketUrl);
    if (issuer.protocol !== 'https:' && !(plaintextServer && issuer.protocol === 'http:')) {
      throw new Error('Voice gateway ticket URL must use https');
    }
    // A stalled issuer must not leave the call connecting with the mic open.
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 15_000);
    let response: Response;
    let body: { url?: string; ticket?: string; error?: string } | null;
    try {
      response = await fetch(issuer.toString(), {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          ...(this.authHeader ? { Authorization: this.authHeader } : {}),
        },
        body: JSON.stringify({ conversationId, provider }),
        signal: controller.signal,
      });
      body = await response.json().catch(() => null);
    } catch (error) {
      if (!controller.signal.aborted) throw error;
      throw new Error('Voice gateway did not respond in time');
    } finally {
      clearTimeout(timeoutId);
    }
    // Headers arrived but the body stalled until the deadline.
    if (controller.signal.aborted) throw new Error('Voice gateway did not respond in time');
    if (!response.ok || !body?.url || !body.ticket) {
      throw new Error(body?.error || `Voice gateway refused the call (HTTP ${response.status})`);
    }
    const url = new URL(body.url);
    if (url.protocol !== 'wss:' && !(plaintextServer && url.protocol === 'ws:')) {
      throw new Error('Voice gateway URL must use wss');
    }
    url.searchParams.set('ticket', body.ticket);
    // Ask for a resume token, so the call survives a lost connection.
    url.searchParams.set('resumable', '1');
    return url.toString();
  }
}

/**
 * Public surface of {@link ApiClient}, with the class's private members
 * stripped. `keyof` on a class type excludes `private`/`protected` members, so
 * `Pick<ApiClient, keyof ApiClient>` yields exactly the public API as a plain
 * structural type — `ApiClient` satisfies it for free, and an alternative
 * implementation (e.g. the offline `createDemoApiClient`) can satisfy it
 * *without* re-declaring the private fields a `class … extends ApiClient`
 * would inherit. This is the seam the client pool (`stores/serverClients.ts`)
 * and `ApiContext` are typed against so a live or demo backend can be swapped
 * transparently. Self-maintaining: a new public method on `ApiClient` is
 * automatically required of every `IApiClient` implementation.
 */
export type IApiClient = Pick<ApiClient, keyof ApiClient>;

// Identity for the pooled-client lifecycle. `serverClients.ts` replaces a client
// whenever a server's auth header changes, so a conversation can detect that the
// event stream recorded in its store belongs to a superseded client — even
// though the store still reports it as connected. Lazy per-object assignment
// keeps the value stable for a client's lifetime without widening the
// `IApiClient` interface (the demo client is covered too).
let _clientGenerationCounter = 0;
const _clientGeneration = new WeakMap<object, number>();
export function getClientGeneration(client: object): number {
  let generation = _clientGeneration.get(client);
  if (generation === undefined) {
    generation = ++_clientGenerationCounter;
    _clientGeneration.set(client, generation);
  }
  return generation;
}

export const createApiClient = (
  baseUrl?: string,
  authHeader?: string | null,
  sseToken?: string | null
): ApiClient => {
  return new ApiClient(baseUrl, authHeader, sseToken);
};
