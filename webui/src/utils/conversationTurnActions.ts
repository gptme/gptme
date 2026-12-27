import { observe } from '@legendapp/state';
import { serverRegistry$ } from '@/stores/servers';
import { composerDraftKey } from '@/utils/composerDraft';
import { isTurnRunning } from '@/utils/turnState';
import { ApiClientError, type IApiClient, type ElicitationResponse } from '@/utils/api';
import {
  addPendingSteer,
  conversations$,
  hasLiveLogWrites,
  removePendingSteer,
  setElicitationSubmitting,
  setGenerating,
  setPendingElicitation,
} from '@/stores/conversations';

/** Make an actually delivered steer the owner of any subsequent refusal/Retry. */
export function ownDeliveredSteer(
  conversationId: string,
  message: import('@/types/conversation').Message
) {
  const conversation$ = conversations$.get(conversationId);
  const previous = conversation$?.data.log
    .peek()
    .find((entry) => entry.timestamp === conversation$?.generationPrompt.peek());
  const config = conversation$?.chatConfig.peek()?.chat;
  message._status = 'sent';
  message._retry = {
    persistence: 'saved',
    options: previous?._retry?.options ?? {
      model: config?.model ?? undefined,
      reasoningEffort: config?.reasoning_effort ?? undefined,
      stream: true,
      maxTokens: conversation$?.maxTokens.peek(),
      temperature: conversation$?.temperature.peek(),
      topP: conversation$?.topP.peek(),
    },
  };
  conversation$?.generationPrompt.set(message.timestamp);
  conversation$?.pendingGenerationPrompt.set(undefined);
}

/**
 * The answer to a steering message was lost, so the server may have it.
 * `delivered` settles once the message shows up in the conversation, if it does.
 */
export class SteerUnconfirmedError extends Error {
  constructor(
    cause: unknown,
    readonly delivered: Promise<void>
  ) {
    super(cause instanceof Error ? cause.message : String(cause));
    this.name = 'SteerUnconfirmedError';
  }
}

/** Steers whose answer was lost, scoped like the draft and its queue. */
type UnconfirmedSteer = {
  id: string;
  forget: (delivered?: boolean) => void;
  /** Stop watching; the returned function settles this send and the ones it took over. */
  handOver: () => () => void;
};
const unconfirmedSteers = new Map<string, UnconfirmedSteer>();
const steerKey = (draftKey: string, text: string) => `${draftKey}\0${text}`;

/** An idle draft can retry for 30 minutes. A queued retry keeps its own ID until sent or edited. */
export function unconfirmedSteerId(draftKey: string, text: string): string | undefined {
  return unconfirmedSteers.get(steerKey(draftKey, text))?.id;
}

/** After this, with no turn running, a message with the same text is taken for a new one. */
const UNCONFIRMED_STEER_MS = 30 * 60_000;

function watchUnconfirmedSteer(
  conversationId: string,
  key: string,
  id: string,
  arrived: () => boolean,
  slotAtStart?: UnconfirmedSteer
): Promise<void> {
  const current = unconfirmedSteers.get(key);
  // A request that fails late does not displace a retry that failed after it started.
  const yields = !!current && current !== slotAtStart;
  // A replaced send still has callers waiting to hear that the message arrived.
  const inherited = yields ? undefined : current?.handOver();
  return new Promise((resolve) => {
    let dispose = () => {};
    let timer: ReturnType<typeof setTimeout>;
    const settle = () => {
      resolve();
      inherited?.();
    };
    const entry: UnconfirmedSteer = {
      id,
      handOver: () => {
        clearTimeout(timer);
        dispose();
        return settle;
      },
      // `delivered`: the server answered a retry, so the original send is settled too.
      forget: (delivered = false) => {
        clearTimeout(timer);
        dispose();
        if (delivered) settle();
        // A newer send of this text may hold the slot by now; leave it alone.
        if (unconfirmedSteers.get(key) === entry) {
          unconfirmedSteers.delete(key);
        }
      },
    };
    const forget = entry.forget;
    // The server may still hold the message while its turn runs, however long a command takes.
    const expire = () => {
      const turn = conversations$.get(conversationId);
      if (turn?.peek() && (hasLiveLogWrites(conversationId) || turn.toolTurnOpen.peek())) {
        timer = setTimeout(expire, UNCONFIRMED_STEER_MS);
      } else {
        forget();
      }
    };
    timer = setTimeout(expire, UNCONFIRMED_STEER_MS);
    if (!yields) unconfirmedSteers.set(key, entry);
    dispose = observe((event) => {
      if (!arrived()) return;
      event.cancel = true; // It may have arrived before the request failed.
      forget();
      settle();
    });
  });
}

/** Mid-turn actions capture the client and conversation that own the request. */
export function conversationTurnActions(api: IApiClient, conversationId: string) {
  const conversation$ = conversations$.get(conversationId);

  /** Add to the running turn. False: the server can't steer it, so keep it queued. */
  const steerMessage = async (message: string, queuedId?: string): Promise<boolean> => {
    // While a retry waited in the queue, its original may have arrived and
    // a different message with the same text may now own the slot.
    const authToken = api.authHeader?.replace(/^Bearer /, '') ?? null;
    const draftKey = composerDraftKey(
      { baseUrl: api.baseUrl, authToken, useAuthToken: !!authToken },
      conversationId
    );
    const key = steerKey(draftKey, message);
    const current = unconfirmedSteers.get(key);
    const earlier = queuedId && current?.id !== queuedId ? undefined : current;
    const retryId = queuedId ?? earlier?.id;
    // An idle retry can confirm a message already in the log. No message_added
    // event will follow to clear a new pending badge in that case.
    const turn = conversation$?.peek();
    const showPending = !retryId || (turn && isTurnRunning(turn));
    // A bare conversation ID can be reused by another server or account.
    // Only the original draft's log can acknowledge this request.
    const owner = turn?.serverId;
    const ownsLog = () => {
      if (conversation$?.serverId.peek() !== owner) return false;
      if (owner === undefined) return true;
      const server = serverRegistry$.servers.peek().find((s) => s.id === owner);
      return !!server && composerDraftKey(server, conversationId) === draftKey;
    };
    const id = retryId ?? crypto.randomUUID();
    // Added first: message_added can arrive before the POST response.
    if (showPending) addPendingSteer(conversationId, message, id);
    // A log can outlive an account switch. Attribute a message when it arrives,
    // even if the POST fails only after the original user returns.
    const start = conversation$?.logOffset.peek() ?? 0;
    const text = message.trim();
    let initial: number | undefined;
    let before = 0;
    let receivedById = false;
    let receivedByText = false;
    const arrived = () => {
      if (receivedById) return true;
      const log = conversation$?.data.log.get() ?? [];
      const older = Math.max(0, start - (conversation$?.logOffset.get() ?? 0));
      let count = 0;
      for (let i = log.length - 1; i >= older; i--) {
        const row = log[i];
        if (row.role !== 'user') continue;
        const clientId = row._sendId ?? row.metadata?.client_id;
        if (clientId === id) {
          receivedById = ownsLog();
          return receivedById;
        }
        // Older servers don't save IDs. Never count another sender's ID as ours.
        if (!clientId && row.content.trim() === text) count++;
      }
      // Restoring a cleared log can bring back copies that predate this send.
      initial ??= count;
      receivedByText ||= count > Math.max(initial, before) && ownsLog();
      before = count;
      return receivedByText;
    };
    // A log refresh can clear the row again before the retry returns.
    const stop = observe((event) => {
      if (arrived() && (!retryId || receivedById)) event.cancel = true;
    });
    try {
      await api.steerConversation(conversationId, message, id);
      // The server has the message: settle the entry now holding it too, which another
      // retry may have put in place of the one captured at start. A newer message with
      // the same text has its own id and is not this one.
      const held = unconfirmedSteers.get(key);
      if (held?.id === id) held.forget(true);
      earlier?.forget(true);
      return true;
    } catch (error) {
      if (showPending && ownsLog()) removePendingSteer(conversationId, message, id);
      // Rejected before queueing: no running turn, a command, or an older server.
      if (
        ApiClientError.isApiError(error) &&
        [400, 401, 403, 404, 405, 409].includes(error.status ?? 0)
      ) {
        if (retryId && error.status !== 409) throw error;
        // Use the ID seen while this account owned the log. The current log
        // may already be empty or belong to a different session.
        const delivered = !!retryId && receivedById;
        earlier?.forget(delivered);
        return delivered;
      }
      // The queued item already holds its ID. Don't put it back on a fresh draft.
      if (queuedId) throw error;
      const delivered = watchUnconfirmedSteer(conversationId, key, id, arrived, earlier);
      throw new SteerUnconfirmedError(error, delivered);
    } finally {
      stop();
    }
  };

  const respondToElicitation = async (response: ElicitationResponse) => {
    const pending = conversation$?.pendingElicitation.get();
    if (!pending) {
      console.warn('No pending elicitation to answer');
      return;
    }
    // Store-level guard: a second pane showing this conversation would
    // otherwise issue a duplicate POST for the same elicit_id, because its
    // InlineElicitation has its own local submitting state.
    if (conversation$?.elicitationSubmitting.peek()) return;
    setElicitationSubmitting(conversationId, true);
    // Keep the question mounted during the POST so failures preserve the user's
    // input. Stream events invalidate this revision, including in split views.
    const revision = conversation$?.elicitationRevision.peek();
    const generationRevision = conversation$?.generationRevision.peek();
    const isCurrent = () =>
      conversation$?.elicitationRevision.peek() === revision &&
      conversation$?.generationRevision.peek() === generationRevision &&
      conversation$?.pendingElicitation.id.peek() === pending.id;
    // The server resumes the blocked agent step; mark generating so ChatInput
    // does not flush queued messages into the gap before the next event.
    setGenerating(conversationId, true);
    try {
      await api.respondToElicitation(conversationId, pending.id, response);
      if (isCurrent()) setPendingElicitation(conversationId, null);
    } catch (error) {
      console.error('[useConversation] Elicitation response failed:', error);
      if (isCurrent()) {
        setGenerating(conversationId, false);
        throw error;
      }
      // Another viewer answered, or the turn stopped/resumed. This stale
      // failure must not resurrect the question or alter the current turn.
    } finally {
      // A newer question resets the guard and may already have its own POST
      // in flight. Only this question's revision owns the flag we acquired.
      if (conversation$?.elicitationRevision.peek() === revision) {
        setElicitationSubmitting(conversationId, false);
      }
    }
  };

  return { steerMessage, respondToElicitation };
}
