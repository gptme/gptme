import { useCallback, useEffect, useRef, useState } from 'react';
import { useApi } from '@/contexts/ApiContext';
import { useEmbeddedContext } from '@/contexts/EmbeddedContext';
import { useToast } from '@/components/ui/use-toast';
import type { Message, StreamingMessage } from '@/types/conversation';
import { conversationTurnActions, ownDeliveredSteer } from '@/utils/conversationTurnActions';
import type { ChatOptions, PickedModel } from '@/components/ChatInput';
import { DEMO_AGENT, demoConversations, getDemoMessages } from '@/democonversations';
import { isDemoMode } from '@/utils/connectionConfig';
import { serverRegistry$ } from '@/stores/servers';
import { getClientForServer } from '@/stores/serverClients';
import { use$ } from '@legendapp/state/react';
import {
  conversations$,
  updateConversation,
  updateConversationData,
  setGenerating,
  removePendingSteer,
  setConnected,
  setConnectionStatus,
  setPendingTool,
  setAnnouncedTools,
  markAnswered,
  takeStartingTool,
  showNextApproval,
  setPendingElicitation,
  setExecutingTool,
  setToolOutput,
  setToolComplete,
  addMessage,
  setMessageStatus,
  removeEmptyPlaceholder,
  removeMessage,
  replaceLog,
  updateBranches,
  selectBranch,
  setCurrentBranch,
  showMainForLiveEvent,
  showMainForOpenTurn,
  branchSwitchBlockReason,
  initConversation,
  updateConversationName,
  clearInitialStepState,
  setMaxTokens,
  setTemperature,
  setTopP,
  setGenerationRetry,
} from '@/stores/conversations';
import { playChime } from '@/utils/audio';
import { speakText } from '@/utils/tts';
import { findLatestAssistantIndexForError } from '@/utils/conversationErrorHandling';
import { notifyGenerationComplete, notifyToolConfirmation } from '@/utils/notifications';
import {
  ApiClientError,
  AttachmentUploadError,
  getApiErrorPresentation,
  isProviderRefusalTitle,
  getClientGeneration,
  sameLogMessage,
} from '@/utils/api';
import {
  adoptOwnPrompt,
  clearUnconfirmedStepFailure,
  CONFIRM_SAVE_DELAY_MS,
  isKnownSaved,
  isRejectedSend,
  isStepAlreadyAnswered,
  setPromptRetryState,
} from '@/utils/unconfirmedSend';
import { STEP_409_BACKOFF_MS, toastStepStartError } from '@/utils/stepErrorHandling';
import { deletedElsewhere } from '@/utils/deletedElsewhere';
import { positionalMutationBlockReason } from '@/utils/positionalMutationGuard';
import * as hostAnalytics from '@/lib/hostAnalytics';
import { markLastReplyInterrupted } from '@/lib/interruptedReply';
import { reconcileExecutingTool, toAnnouncedTool, trackToolTurn } from '@/lib/toolSnapshots';
import { makeRoomForStream, showOnScreen } from '@/utils/backgroundStreams';
import { cancelUnattendedLoad, keepLoading } from '@/lib/unattendedLoads';
import { useOlderMessages } from '@/hooks/useOlderMessages';

export function useConversation(conversationId: string, serverId?: string) {
  const { getClient, isConnected$ } = useApi();
  // Resolve the implicit owner reactively: hosted startup can switch the
  // primary server after this hook mounted on a direct conversation route.
  const requestedOwner = use$(() => serverId ?? serverRegistry$.activeServerId.get());
  const api = getClient(requestedOwner);
  const { toast } = useToast();
  const conversation$ = conversations$.get(conversationId);
  const isConnected = use$(isConnected$);
  const maxTokens = use$(() => conversation$?.maxTokens.get());
  const temperature = use$(() => conversation$?.temperature.get());
  const topP = use$(() => conversation$?.topP.get());

  const messageJustCompleted = useRef(false);
  // A ref, so a host passing a new function doesn't resubscribe the event stream.
  const { getCreditPurchaseUrl } = useEmbeddedContext();
  const getCreditPurchaseUrlRef = useRef(getCreditPurchaseUrl);
  getCreditPurchaseUrlRef.current = getCreditPurchaseUrl;
  // Replace a possibly stale card only without executing IDs or successful replay.
  // Authoritative snapshots reconcile exactly instead.
  const reconcileExecutionRef = useRef(false);
  // Auto-confirmed siblings that started while another tool held the single
  // execution slot. They complete without touching the card of the shown tool.
  const runningSiblingsRef = useRef(new Set<string>());
  // Timer ID for the generation_complete 100ms fallback; cleared by step_complete
  const generationCompleteTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  // Last completed message content; used by onStepComplete for chime/TTS/notification
  const lastCompletedMessageRef = useRef<Message | null>(null);
  // Stop during the new-chat handshake: onConnected / onMessageStart must not
  // restart generation after the user already cancelled the pending initial step.
  const stopRequestedRef = useRef(false);
  // True from a local Stop until the stream shows newer server state. Only
  // snapshots in that window can restore canceled approvals.
  const stopUnsettledRef = useRef(false);
  const generationEpochRef = useRef(0);
  // Stop and replacing actions invalidate queued sends. A plain send advances
  // only the generation epoch so earlier sends still persist.
  const actionEpochRef = useRef(0);
  const generationChainRef = useRef<Promise<void> | null>(null);
  // Deferred step: set when post-persistence 409 retries exhaust; fired by onStepComplete.
  const pendingStepRef = useRef<(() => Promise<void>) | null>(null);
  const { isLoadingOlderMessages, loadOlderMessages } = useOlderMessages(
    conversationId,
    api,
    toast
  );
  // Bumped by retryLoad() to re-run the load+connect effect after a failure.
  const [retryNonce, setRetryNonce] = useState(0);

  // Share ownership with the retained subscription, not the hook that sends.
  // Keep an active turn's owner during 409 backoff. When idle, publish the
  // candidate before awaiting HTTP: SSE can report an early refusal first.
  const stepForPrompt = useCallback(
    async (
      timestamp: string | undefined,
      model?: string,
      stream?: boolean,
      branch = 'main',
      maxTokens?: number,
      temperature?: number,
      topP?: number,
      reasoningEffort?: string
    ) => {
      // Retrying the same saved prompt must not erase its outage recovery
      // candidate. A different prompt still invalidates the old candidate.
      if (conversation$?.disconnectedGenerationPrompt.peek() !== timestamp) {
        conversation$?.disconnectedGenerationPrompt.set(undefined);
      }
      const previous = conversation$?.generationPrompt.peek();
      const revision = conversation$?.generationRevision.peek();
      conversation$?.pendingGenerationPrompt.set(timestamp);
      if (!previous) conversation$?.generationPrompt.set(timestamp);
      try {
        await api.step(
          conversationId,
          model,
          stream,
          branch,
          maxTokens,
          temperature,
          topP,
          reasoningEffort
        );
        // Completion, refusal or Stop may arrive before this HTTP response.
        // An acknowledgment must not resurrect ownership released by that event.
        if (
          conversation$?.generationRevision.peek() === revision &&
          conversation$?.pendingGenerationPrompt.peek() === timestamp
        ) {
          conversation$?.generationPrompt.set(timestamp);
        }
      } catch (error) {
        const { title, description } = getApiErrorPresentation(error);
        // Retry looks for the row the server saves, which has its own words.
        const raw = error instanceof Error ? error.message : description;
        if (timestamp && isProviderRefusalTitle(title)) {
          showMainForLiveEvent(conversationId);
          const log$ = conversation$?.data.log;
          const index = log$?.peek().findIndex((message) => message.timestamp === timestamp) ?? -1;
          const retry = index >= 0 ? log$?.[index]._retry.peek() : undefined;
          if (retry && log$) {
            log$[index]._retry.set({
              ...retry,
              diagnostics: [...new Set([...(retry.diagnostics ?? []), `Error: ${raw}`])],
              continuation: log$
                .peek()
                .slice(index + 1)
                .some((message) => message.role === 'user')
                ? undefined
                : log$
                    .peek()
                    .slice(index + 1)
                    .map(({ role, content, timestamp }) => ({ role, content, timestamp })),
            });
          }
          setMessageStatus(conversationId, timestamp, 'failed', description);
        } else if (timestamp && ApiClientError.isApiError(error)) {
          // Any other error the server answered with, such as a model the provider
          // refuses: remember its words, so Retry knows the saved row as this failure.
          showMainForLiveEvent(conversationId);
          const log$ = conversation$?.data.log;
          const index = log$?.peek().findIndex((message) => message.timestamp === timestamp) ?? -1;
          const retry = index >= 0 ? log$?.[index]._retry.peek() : undefined;
          if (retry) {
            log$![index]._retry.set({
              ...retry,
              diagnostics: [...new Set([...(retry.diagnostics ?? []), `Error: ${raw}`])],
            });
          }
        }
        if (conversation$?.generationPrompt.peek() === timestamp) {
          conversation$?.generationPrompt.set(
            conversation$?.generationRevision.peek() === revision ? previous : undefined
          );
        }
        throw error;
      } finally {
        if (conversation$?.pendingGenerationPrompt.peek() === timestamp) {
          conversation$?.pendingGenerationPrompt.set(undefined);
        }
      }
    },
    [api, conversation$, conversationId]
  );

  // Initialize conversation in store if needed
  useEffect(() => {
    if (!conversation$) {
      initConversation(conversationId);
    }
  }, [conversationId, conversation$]);

  // Record which server loaded this bare-ID store entry. Sidebar rows compare
  // this against their own owner before trusting the cached title or live state,
  // because the same conversation ID can exist on two servers.
  useEffect(() => {
    const entry = conversation$?.peek();
    if (entry?.serverId !== undefined && entry.serverId !== requestedOwner) {
      // The same bare ID was previously loaded from another server. Its cached
      // payload does not belong to the requested owner, and the load effect
      // would skip the fetch because the entry looks hydrated. Start fresh so
      // the data is re-fetched from the requested server. Close the previous
      // owner's live stream first: its callbacks address the entry by bare ID
      // (setGenerating/addMessage/...), so a still-open stream would keep
      // writing the old server's events into the entry that now belongs to
      // the requested server.
      getClientForServer(entry.serverId)?.closeEventStream(conversationId);
      initConversation(conversationId);
    }
    conversation$?.serverId.set(requestedOwner);
  }, [conversation$, conversationId, requestedOwner]);

  useEffect(() => showOnScreen(conversationId, api), [conversationId, api]);

  // Ensure the conversation's chat config is loaded whenever it's missing.
  // The main load+connect effect below early-returns for already-connected
  // conversations, so without this, switching to a previously-opened
  // conversation leaves chatConfig (and thus the model selector) stale until
  // the user opens Chat Settings.
  useEffect(() => {
    if (!isConnected || isDemoMode()) return;
    if (demoConversations.some((c) => c.id === conversationId)) return;
    // Only handle the already-connected case; the load+connect effect below
    // fetches chatConfig for not-yet-connected conversations, so skipping here
    // avoids a duplicate request on initial open.
    if (!conversation$?.isConnected.peek()) return;
    if (conversation$?.chatConfig.peek()) return;
    let cancelled = false;
    api
      .getChatConfig(conversationId)
      .then((chatConfig) => {
        if (!cancelled) updateConversation(conversationId, { chatConfig });
      })
      .catch((error) => {
        console.warn(
          `[useConversation] Failed to preload chat config for ${conversationId}:`,
          error
        );
        // Set chatConfig: null (not undefined) so the model selector skeleton
        // clears — null means "fetch attempted, no config", not "still loading".
        if (!cancelled) updateConversation(conversationId, { chatConfig: null });
      });
    return () => {
      cancelled = true;
    };
  }, [conversationId, isConnected, api, conversation$]);

  // Load conversation data and connect to event stream
  useEffect(() => {
    cancelUnattendedLoad(conversationId);
    // A credential refresh swaps the pooled client (serverClients.ts disposes the
    // replaced one), closing its stream while the conversation still reports
    // "connected". The generation stored by the subscription then no longer
    // matches the current client, so the effect re-subscribes on the
    // replacement. Reading the generation from the shared store (rather than a
    // per-instance ref) also keeps a second split-view instance from restarting
    // the live stream: once the first instance subscribes, every instance sees
    // the same generation.
    const clientGeneration = getClientGeneration(api);
    const stillConnectedOnThisClient =
      conversation$?.isConnected.get() === true &&
      conversation$?.streamClientGeneration?.get() === clientGeneration;
    if (!isConnected || stillConnectedOnThisClient) return;
    let cancelled = false;
    let left = false;
    // Once its page was left, a load only goes on for a first step that is still
    // to come: not for a chat that was stopped, deleted or never created.
    const isCancelled = () => cancelled || (left && !conversation$?.needsInitialStep.peek());
    const loadAndConnect = async () => {
      try {
        // Check if this is a demo conversation
        const demoConv = demoConversations.find((conv) => conv.id === conversationId);
        if (demoConv) {
          // Initialize with demo data
          const messages = getDemoMessages(demoConv.id);
          updateConversation(conversationId, {
            data: {
              id: conversationId,
              name: demoConv.name,
              log: messages,
              logfile: conversationId,
              branches: {},
              workspace: demoConv.workspace || '/demo/workspace',
              agent: DEMO_AGENT,
            },
          });
          return;
        }

        // Only fetch from API when the window has not been properly hydrated.
        // A non-zero log.length is not sufficient: a windowed prefetch or
        // a placeholder conversation with injected messages would bypass the
        // real API load and leave indices wrong. isWindowHydrated is set by
        // updateConversationData() and initConversation(data).
        const isWindowHydrated = conversation$?.isWindowHydrated?.peek() === true;
        if (!isWindowHydrated) {
          // Only load from API if we don't already have conversation data
          try {
            const data = await api.getConversation(conversationId, { limit: 50 });
            if (isCancelled()) return;

            // Paint history as soon as it arrives; optional model/config loading
            // must not add another network round trip to the visible transcript.
            updateConversationData(conversationId, data);
            updateConversation(conversationId, { loadError: null });

            // Also load the chat config
            try {
              const chatConfig = await api.getChatConfig(conversationId);
              if (isCancelled()) return;
              updateConversation(conversationId, { chatConfig, loadError: null });
            } catch (error) {
              if (isCancelled()) return;
              console.warn(
                `[useConversation] Failed to load chat config for ${conversationId}:`,
                error
              );
              // History is already visible even if config fails.
              // Set chatConfig: null (not undefined) so the model selector skeleton
              // clears — null means "fetch attempted, no config", not "still loading".
              updateConversation(conversationId, { chatConfig: null, loadError: null });
            }
          } catch (error) {
            if (isCancelled()) return;
            console.warn(
              `[useConversation] Failed to load conversation ${conversationId} from API:`,
              error
            );
            // Don't overwrite existing placeholder data if API call fails, but
            // surface the failure so the user isn't left staring at a blank chat.
            const message = error instanceof Error ? error.message : 'Failed to load conversation';
            // Set chatConfig: null (not undefined) so the model selector shows the
            // fallback model rather than an inert loading skeleton indefinitely.
            updateConversation(conversationId, { chatConfig: null, loadError: message });
            // A new task was marked as generating, but its first step can't start now.
            // Retry still starts it.
            if (conversation$?.needsInitialStep.peek()) setGenerating(conversationId, false);
            toast({
              variant: 'destructive',
              title: 'Failed to load conversation',
              description: message,
            });
            return;
          }
        } else if (conversation$?.chatConfig?.peek() === undefined) {
          // Conversations created through createConversationWithPlaceholder()
          // arrive already hydrated, so the branch above — the only other place
          // that loads chatConfig on first open — is skipped for them.  The
          // "ensure chat config is loaded" effect above cannot cover this case
          // either: it bails on !conversation$.isConnected.peek(), and peek()
          // does not subscribe, so it never re-runs once the conversation
          // connects.  Without this fetch chatConfig stays `undefined` forever
          // and the model selector is stuck on its loading skeleton for the
          // whole life of every newly created conversation.
          try {
            // Gate on any in-flight background server creation before fetching
            // config: the config endpoint returns 404 until the PUT completes.
            await api.waitForConversationCreation(conversationId);
            const chatConfig = await api.getChatConfig(conversationId);
            if (!isCancelled()) updateConversation(conversationId, { chatConfig });
          } catch (error) {
            console.warn(
              `[useConversation] Failed to load chat config for ${conversationId}:`,
              error
            );
            // null (not undefined) = "fetch attempted, no config", which clears
            // the skeleton and falls back to the default model.
            if (!isCancelled()) updateConversation(conversationId, { chatConfig: null });
          }
        }

        // A superseded load must neither overwrite the new owner's entry nor
        // reconnect the old owner's stream after the ownership reset closed it.
        if (isCancelled()) return;

        makeRoomForStream(conversationId);

        // The first handshake follows the load above; later ones are reconnects
        // (the callbacks survive api.ts retries) and must re-sync the log.
        // Re-subscribing a cached window skips the load (a background chat gave
        // up its stream, credential-driven client replacement), so when an
        // earlier stream existed its outage must be recovered on the first
        // handshake too. streamClientGeneration is recorded just below.
        const resubscribedWithoutLoad =
          isWindowHydrated && conversation$?.streamClientGeneration?.peek() != null;
        let handshakes = resubscribedWithoutLoad ? 1 : 0;

        // Keep stream ownership by identity: a late attachment POST can append
        // a user message after the assistant currently receiving tokens.
        let streamingTimestamp: string | undefined;
        const streamingMessage = (options: { allowComplete?: boolean } = {}) => {
          showMainForLiveEvent(conversationId);
          const messages = conversation$?.data.log.get() ?? [];
          // Only an incomplete row can still be receiving tokens. A row with a
          // matching timestamp that is already complete belongs to a finished
          // generation whose successor's generation_started was lost; appending
          // to it would corrupt the saved reply (see the rebind fallback below).
          // A completion event may target a complete row: when a reconnect fold
          // merged the live partial into its saved copy the row lost
          // `isComplete: false`, and a late generation_complete for that same
          // reply must complete it rather than create a duplicate.
          const index = streamingTimestamp
            ? messages.findIndex(
                (message) =>
                  message.role === 'assistant' &&
                  message.timestamp === streamingTimestamp &&
                  (options.allowComplete === true ||
                    ('isComplete' in message && !message.isComplete))
              )
            : -1;
          if (index >= 0) return conversation$?.data.log[index];
          // Only an incomplete row can own the ongoing generation. A saved
          // reply followed by tool output belongs to an earlier generation;
          // its successor's generation_started may have been lost in the outage.
          const lastAssistant = messages
            .map(
              (message) =>
                message.role === 'assistant' && 'isComplete' in message && !message.isComplete
            )
            .lastIndexOf(true);
          if (lastAssistant >= 0) {
            const rebound = conversation$?.data.log[lastAssistant];
            streamingTimestamp = rebound?.timestamp.get();
            return rebound;
          }
          const placeholder: StreamingMessage = {
            role: 'assistant',
            content: '',
            timestamp: new Date().toISOString(),
            isComplete: false,
          };
          addMessage(conversationId, placeholder);
          streamingTimestamp = placeholder.timestamp;
          return conversation$?.data.log[conversation$.data.log.length - 1];
        };

        // Connect to event stream. Record the client generation that owns the
        // stream so all instances of this conversation agree a live subscription
        // exists, and a replaced client is detected as stale.
        updateConversation(conversationId, { streamClientGeneration: clientGeneration });
        trackToolTurn(api, stopUnsettledRef)
          .subscribeToEvents(conversationId, {
            onMessageStart: () => {
              conversation$?.toolGenerationRevision.set((value) => (value ?? 0) + 1);
              if (conversation$?.pendingElicitation.peek()) {
                setPendingElicitation(conversationId, null);
              }
              if (stopRequestedRef.current) {
                // Handshake started generation after Stop. Keep the UI stopped
                // and interrupt now that a session is likely present.
                setGenerating(conversationId, false);
                void api.interruptGeneration(conversationId);
                return;
              }
              showMainForLiveEvent(conversationId);
              setGenerating(conversationId, true);
              // The server generates only once a turn's tools are settled.
              setAnnouncedTools(conversationId, []);
              setExecutingTool(conversationId, null, null); // Clear executing tool when starting new generation
              messageJustCompleted.current = false;

              // Add empty message placeholder if needed
              const messages$ = conversation$?.data.log;
              const lastMessage$ = messages$?.[messages$.length - 1];
              if (
                !lastMessage$ ||
                lastMessage$.role.get() !== 'assistant' ||
                lastMessage$.content.get() !== ''
              ) {
                const streamingMessage: StreamingMessage = {
                  role: 'assistant',
                  content: '',
                  timestamp: new Date().toISOString(),
                  isComplete: false,
                };
                addMessage(conversationId, streamingMessage);
                streamingTimestamp = streamingMessage.timestamp;
              } else {
                streamingTimestamp = lastMessage$.timestamp.get();
              }
              clearUnconfirmedStepFailure(conversationId);
            },
            onGenerationRetry: (info) => {
              if (stopRequestedRef.current) return;
              // The reply is written again from the start.
              streamingMessage()?.content.set('');
              setGenerationRetry(conversationId, info);
            },
            onToken: (token) => {
              setGenerationRetry(conversationId, null);
              const lastMessage$ = streamingMessage();
              if (lastMessage$?.role?.get() === 'assistant') {
                const first = token && !lastMessage$.content.peek();
                lastMessage$.content.set((prev) => prev + token);
                if (first) clearUnconfirmedStepFailure(conversationId);
              } else {
                console.warn(
                  '[useConversation] No assistant message to append token to. Last message role:',
                  lastMessage$?.role?.get()
                );
              }
            },
            onMessageComplete: (message) => {
              updateConversation(conversationId, {
                toolStateRevision: (conversation$?.toolStateRevision.peek() ?? 0) + 1,
              });
              messageJustCompleted.current = true;
              lastCompletedMessageRef.current = message;

              // Update the stream-owned message even if a late POST follows it.
              // allowComplete: a reconnect fold may have merged the partial into
              // its saved copy, dropping `isComplete: false`; the late completion
              // must complete that row, not add a duplicate.
              const lastMessage$ = streamingMessage({ allowComplete: true });
              if (lastMessage$?.role.get() === 'assistant') {
                lastMessage$.content.set(message.content);
                if (message.metadata) {
                  lastMessage$.metadata.set(message.metadata);
                }
                if (message.timestamp) {
                  lastMessage$.timestamp.set(message.timestamp);
                }
                if ('isComplete' in lastMessage$.get()) {
                  lastMessage$.set({ ...lastMessage$.get(), isComplete: true } as StreamingMessage);
                }
                clearUnconfirmedStepFailure(conversationId);
              }

              // Fallback: clear generating state after 100ms to allow onToolPending to
              // fire first. On updated servers this timer is cancelled and superseded by
              // onStepComplete (which fires after generating=False on the server), closing
              // the race window between generation_complete and generating=False entirely.
              if (generationCompleteTimerRef.current !== null) {
                clearTimeout(generationCompleteTimerRef.current);
              }
              generationCompleteTimerRef.current = setTimeout(() => {
                generationCompleteTimerRef.current = null;
                if (messageJustCompleted.current) {
                  messageJustCompleted.current = false;
                  setGenerating(conversationId, false);
                  playChime().catch((error) => {
                    console.warn('Failed to play completion chime:', error);
                  });
                  speakText(message.content);
                  notifyGenerationComplete(conversation$?.data.name.get()).catch((error) => {
                    console.warn('Failed to show completion notification:', error);
                  });
                }
              }, 100);
            },
            onStepComplete: () => {
              // A step can end at a manual-confirmation pause. The next model
              // call belongs to the same prompt and starts without stepForPrompt.
              // A delayed completion of the original step is not a Stop
              // acknowledgment. Keep failed-Stop recovery eligible until the
              // interrupt request or a newer server event settles it.
              // Announced tools (an auto-confirmed one not yet started) also
              // continue this prompt.
              if (
                !stopUnsettledRef.current &&
                !conversation$?.pendingTool.peek() &&
                !conversation$?.executingTool.peek() &&
                !conversation$?.announcedTools?.peek()?.length
              ) {
                conversation$?.disconnectedGenerationPrompt.set(undefined);
                conversation$?.generationRevision.set((value) => (value ?? 0) + 1);
                const pending = conversation$?.pendingGenerationPrompt.peek();
                const owner = conversation$?.generationPrompt.peek();
                conversation$?.generationPrompt.set(pending !== owner ? pending : undefined);
              }
              // step_complete fires after session.generating=False on the server,
              // so it's safe to clear generating immediately — no need to guess.
              // Cancel the 100ms fallback timer from onMessageComplete if still pending;
              // we take over its responsibilities here (chime, TTS, notification).
              if (generationCompleteTimerRef.current !== null) {
                clearTimeout(generationCompleteTimerRef.current);
                generationCompleteTimerRef.current = null;
              }
              if (messageJustCompleted.current) {
                // No tool continuation — finalize the turn with chime/TTS/notification
                messageJustCompleted.current = false;
                const completedMessage = lastCompletedMessageRef.current;
                lastCompletedMessageRef.current = null;
                setGenerating(conversationId, false);
                playChime().catch((error) => {
                  console.warn('Failed to play completion chime:', error);
                });
                if (completedMessage) {
                  speakText(completedMessage.content);
                }
                notifyGenerationComplete(conversation$?.data.name.get()).catch((error) => {
                  console.warn('Failed to show completion notification:', error);
                });
              } else {
                // step_complete without a preceding generation_complete, OR after
                // onToolPending cleared messageJustCompleted (tool continuation that
                // ends without another LLM round).  In all cases the server has
                // already set generating=False before emitting step_complete, so
                // clearing it here is safe.  For non-auto-confirm tools,
                // onToolPending already cleared generating, making this a no-op.
                setGenerating(conversationId, false);
                removeEmptyPlaceholder(conversationId);
              }
              // Fire any step that was deferred because the retry window exhausted
              // while the server was still busy.  step_complete is the authoritative
              // idle signal, so the deferred call is safe to make now.
              const pendingStep = pendingStepRef.current;
              if (pendingStep) {
                pendingStepRef.current = null;
                pendingStep().catch((error) => {
                  if (ApiClientError.isApiError(error) && error.status === 409) {
                    // Server still busy; re-park and wait for the next step_complete.
                    pendingStepRef.current = pendingStep;
                  } else {
                    console.error('Deferred step failed:', error);
                    const { title, description } = getApiErrorPresentation(error, {
                      fallbackTitle: 'Step failed',
                      fallbackDescription: 'Failed to resume generation after retry',
                    });
                    toast({ variant: 'destructive', title, description });
                  }
                });
              }
            },
            onMessageAdded: (incoming, sendId) => {
              showMainForLiveEvent(conversationId);
              // Keep event-only IDs in the log. Otherwise a different window's
              // message can confirm a lost steer just by having the same text.
              const message =
                sendId && !incoming.metadata?.client_id
                  ? { ...incoming, metadata: { ...incoming.metadata, client_id: sendId } }
                  : incoming;
              const clientId = message.metadata?.client_id;
              if (message.role === 'user') {
                if (removePendingSteer(conversationId, message.content, clientId)) {
                  ownDeliveredSteer(conversationId, message);
                }
                // A steer after the final reply: another step follows, so the
                // turn-finished fallback must not run.
                if (messageJustCompleted.current && generationCompleteTimerRef.current !== null) {
                  clearTimeout(generationCompleteTimerRef.current);
                  generationCompleteTimerRef.current = null;
                  messageJustCompleted.current = false;
                }
              }
              if (sendId && adoptOwnPrompt(conversationId, message, sendId)) return;
              // A reconnect resync may already have restored this saved row,
              // possibly followed by later rows: match by identity across the log.
              // Timestamp-only identity is too coarse: two prompts or notices
              // can share a timestamp, so a replay must also match content.
              const messages$ = conversation$?.data.log;
              const log = (messages$?.peek() ?? []) as Message[];
              if (
                log.some(
                  (entry) =>
                    sameLogMessage(entry, message) &&
                    entry.content === message.content &&
                    entry._synthetic === message._synthetic
                )
              ) {
                return;
              }
              // Check if this message already exists (ignoring timestamp)
              const lastMessage$ = messages$?.[messages$.length - 1];
              // Only fall back to the last row's text when there's no ID.
              if (
                !clientId &&
                lastMessage$?.role.get() === message.role &&
                lastMessage$?.content.get() === message.content
              ) {
                return;
              }
              // Now, not at step_complete: a queued steer goes on with a new step.
              if (message.metadata?.empty_reply) removeEmptyPlaceholder(conversationId);
              addMessage(conversationId, message);
              if (message.role === 'assistant') clearUnconfirmedStepFailure(conversationId);
            },
            onToolPending: (toolId, tooluse, auto_confirm) => {
              stopUnsettledRef.current = false;
              if (messageJustCompleted.current) {
                messageJustCompleted.current = false;
                // Keep generating true as we're continuing with tool execution
              }

              // One message can announce several tools, but one card shows. Keep
              // the first unanswered approval on screen: replacing it would hide
              // a tool the server waits for, and the turn would never continue.
              const announced = (conversation$?.announcedTools?.peek() ?? []).filter(
                (tool) => tool.id !== toolId
              );
              const shownId = conversation$?.pendingTool.peek()?.id;
              const shownAwaitsUser = announced.some((tool) => tool.id === shownId && !tool.auto);
              setAnnouncedTools(conversationId, [
                ...announced,
                { id: toolId, tooluse, auto: auto_confirm },
              ]);
              // An auto-confirmed tool needs no answer: an approval card for it
              // only flashes until tool_executing, and in a batch it would
              // replace a sibling's card. onToolExecuting finds it in the
              // announced tools instead (gptme/gptme#5736).
              if (!auto_confirm && !shownAwaitsUser) {
                setPendingTool(conversationId, toolId, tooluse);
              }

              if (!auto_confirm) {
                // Always set generating to false and play chime for manual confirmation
                setGenerating(conversationId, false);
                playChime().catch((error) => {
                  console.warn('Failed to play tool confirmation chime:', error);
                });
                notifyToolConfirmation(tooluse?.tool, conversation$?.data.name.get()).catch(
                  (error) => {
                    console.warn('Failed to show tool confirmation notification:', error);
                  }
                );
              }
              // Auto-confirm tools are already scheduled by the server. Sending
              // another approval from every viewer races that execution.
            },
            onElicitPending: (elicitation) => {
              // Registration precedes emission: a reconnect snapshot (or another
              // viewer) may already have restored this request. Do not invalidate
              // its in-flight answer or reset its generating state on redelivery.
              if (conversation$?.pendingElicitation.peek()?.id === elicitation.id) return;
              // The agent is blocked on this answer; show it like a pending tool.
              setGenerating(conversationId, false);
              setPendingElicitation(conversationId, elicitation);
              playChime().catch((error) => {
                console.warn('Failed to play elicitation chime:', error);
              });
            },
            onToolExecuting: (toolId) => {
              const reconcileExecution = reconcileExecutionRef.current;
              reconcileExecutionRef.current = false;
              // A sibling may start while Skip has temporarily hidden the card.
              // Even without a matching card, its event supersedes the HTTP snapshot.
              updateConversation(conversationId, {
                toolStateRevision: (conversation$?.toolStateRevision.peek() ?? 0) + 1,
              });
              // Agent resumed: any elicitation was answered (possibly in another viewer).
              if (conversation$?.pendingElicitation.peek()) {
                setPendingElicitation(conversationId, null);
              }
              // Move the tool to executing state. A confirmed tool is the shown
              // card; an auto-confirmed one was only announced (no card).
              const pendingTool = conversation$?.pendingTool.get();
              const starting = takeStartingTool(conversationId, toolId);
              if (pendingTool && pendingTool.id === toolId) {
                // Move from pending to executing (generating stays false - tools can't be interrupted)
                setPendingTool(conversationId, null, null);
                setExecutingTool(conversationId, toolId, pendingTool.tooluse, Date.now());
              } else if (starting) {
                // Leave any other card up: it still awaits the user. The view
                // has one execution slot; a running tool keeps it.
                if (!conversation$?.executingTool.peek() || reconcileExecution) {
                  setExecutingTool(conversationId, toolId, { ...starting }, Date.now());
                } else {
                  runningSiblingsRef.current.add(toolId);
                }
              } else {
                console.warn(
                  '[useConversation] No matching pending tool found for executing tool:',
                  toolId
                );
              }
            },
            onToolOutput: (toolId, content) => {
              const executingTool = conversation$?.executingTool.get();
              if (executingTool && executingTool.id === toolId) {
                setToolOutput(conversationId, content);
              }
            },
            onToolComplete: (toolId, durationMs, success) => {
              updateConversation(conversationId, {
                toolStateRevision: (conversation$?.toolStateRevision.peek() ?? 0) + 1,
              });
              // The server waits for every approval of the batch before it replies,
              // so show the next one now that this tool is done.
              showNextApproval(conversationId);
              const executingTool = conversation$?.executingTool.get();
              const wasSibling = runningSiblingsRef.current.delete(toolId);
              if (wasSibling && executingTool?.id !== toolId) return;
              if (!executingTool) {
                console.warn(
                  '[useConversation] tool_complete received with no executing tool — ignoring stale event:',
                  { toolId }
                );
                return;
              }
              if (executingTool.id !== toolId) {
                console.warn(
                  '[useConversation] tool_complete ID mismatch — ignoring stale event:',
                  { received: toolId, executing: executingTool.id }
                );
                return;
              }
              const toolName = executingTool.tooluse.tool;
              setToolComplete(conversationId, toolName, durationMs, success);
            },
            onInterrupted: (message) => {
              stopUnsettledRef.current = false;
              conversation$?.disconnectedGenerationPrompt.set(undefined);
              conversation$?.generationRevision.set((value) => (value ?? 0) + 1);
              conversation$?.generationPrompt.set(undefined);
              conversation$?.pendingGenerationPrompt.set(undefined);
              setGenerating(conversationId, false);
              setPendingTool(conversationId, null, null);
              setAnnouncedTools(conversationId, []);
              setPendingElicitation(conversationId, null);
              setExecutingTool(conversationId, null, null);
              messageJustCompleted.current = false;

              showMainForLiveEvent(conversationId);
              if (message) {
                // The saved copy has no unfinished tool call, and the identity a reload uses.
                const reply$ = streamingMessage({ allowComplete: true });
                reply$?.set({ ...message, isComplete: true } as StreamingMessage);
              } else {
                markLastReplyInterrupted(conversation$?.data.log);
              }
              clearUnconfirmedStepFailure(conversationId);
            },
            onError: (error) => {
              console.error('[useConversation] Error:', error);
              showMainForOpenTurn(conversationId);
              setGenerating(conversationId, false);
              setPendingTool(conversationId, null, null);
              setAnnouncedTools(conversationId, []);
              setPendingElicitation(conversationId, null);
              setExecutingTool(conversationId, null, null);
              messageJustCompleted.current = false;

              const messages$ = conversation$?.data.log;
              const assistantIndex = findLatestAssistantIndexForError(messages$?.peek());
              const assistantMessage$ =
                assistantIndex >= 0 ? messages$?.[assistantIndex] : undefined;
              const streamingAssistantMessage$ = assistantMessage$ as
                | (typeof assistantMessage$ & { isComplete?: { set: (value: boolean) => void } })
                | undefined;

              if (assistantMessage$?.role.get() === 'assistant') {
                const content = assistantMessage$.content.get();
                if (content === '') {
                  const timestamp = assistantMessage$.timestamp?.get();
                  if (timestamp) {
                    removeMessage(conversationId, timestamp);
                  }
                } else if (streamingAssistantMessage$?.isComplete) {
                  streamingAssistantMessage$.isComplete.set(true);
                }
              }

              // Classify so a refusal the user must act on (HTTP 402 payment
              // required, 401) is labelled as such instead of a generic
              // "Error", and keep it visible after the toast is dismissed by
              // attaching it to the user message that triggered the generation.
              // ChatMessage renders `_error` inline with a Retry button, which
              // keeps the refusal diagnosable after the transient toast closes.
              const { title, description } = getApiErrorPresentation(error, {
                fallbackTitle: 'Generation failed',
                fallbackDescription: error,
              });

              // Transport errors share this callback but do not mean the
              // generation was refused. The server may still be working.
              if (isProviderRefusalTitle(title)) {
                // The server persists a system error before emitting `error`.
                // A step whose HTTP response has not landed yet is still the
                // newest request the server could be failing, so prefer the
                // pending owner over an older accepted one.
                const log = messages$?.peek() ?? [];
                const owner =
                  conversation$?.pendingGenerationPrompt.peek() ??
                  conversation$?.generationPrompt.peek();
                const index = owner ? log.findIndex((message) => message.timestamp === owner) : -1;
                const userMessage = log[index];
                const timestamp = userMessage?.timestamp;
                if (timestamp) {
                  if (userMessage._retry) {
                    messages$![index]._retry.set({
                      ...userMessage._retry,
                      // Snapshot only the active turn. A newer queued user prompt
                      // must never become part of an earlier prompt's Retry.
                      continuation: log.slice(index + 1).some((message) => message.role === 'user')
                        ? undefined
                        : log
                            .slice(index + 1)
                            .map(({ role, content, timestamp }) => ({ role, content, timestamp })),
                      diagnostics: [
                        ...new Set([...(userMessage._retry.diagnostics ?? []), `Error: ${error}`]),
                      ],
                    });
                  }
                  setMessageStatus(conversationId, timestamp, 'failed', description);
                }
              }
              // Keep a recovery candidate separate from active ownership. Only a
              // reconnect handshake reporting an active turn may restore it; a new
              // send/Stop invalidates it. Repeated connection errors retain it.
              const refused = isProviderRefusalTitle(title);
              conversation$?.disconnectedGenerationPrompt.set(
                refused
                  ? undefined
                  : (conversation$?.generationPrompt.peek() ??
                      conversation$?.disconnectedGenerationPrompt.peek())
              );
              // Prevent late HTTP acknowledgments from restoring active ownership.
              conversation$?.generationRevision.set((value) => (value ?? 0) + 1);
              conversation$?.generationPrompt.set(undefined);
              conversation$?.pendingGenerationPrompt.set(undefined);

              // The host explains its own credit refusals, and the message keeps
              // the error. A toast would be a third notice on top of both.
              if (getCreditPurchaseUrlRef.current?.(error, api.baseUrl)) return;
              toast({
                variant: 'destructive',
                title,
                description,
              });
            },
            onConfigChanged: (config, changedFields) => {
              updateConversation(conversationId, { chatConfig: config });
              if (changedFields.includes('name') && config.chat.name) {
                updateConversationName(conversationId, config.chat.name);
              }
            },
            onConversationDeleted: () => toast(deletedElsewhere(conversationId)),
            onConnected: () => {
              // Check if this conversation needs initial step (was created from WelcomeView)
              // This fixes the race condition where step() was called before subscription.
              // Re-read immediately before stepping so a Stop click during the handshake
              // (which clears needsInitialStep / stopRequestedRef) is honored.
              if (stopRequestedRef.current || !conversation$?.needsInitialStep?.get()) {
                return;
              }
              const initialStepStream = conversation$?.initialStepStream?.get();
              const log = conversation$?.data.log.get() ?? [];
              const index = log.length - 1;
              const prompt = log[index];
              if (prompt?._retry) {
                conversation$!.data.log[index]._retry.options.set({
                  ...prompt._retry.options,
                  stream: initialStepStream ?? true,
                  maxTokens: conversation$?.maxTokens?.get(),
                  temperature: conversation$?.temperature?.get(),
                  topP: conversation$?.topP?.get(),
                });
              }
              clearInitialStepState(conversationId);
              // The handshake snapshot precedes this request. Keep Stop available
              // while step() starts, before the first generation_started event.
              setGenerating(conversationId, true);
              stepForPrompt(
                prompt?.role === 'user' ? prompt.timestamp : undefined,
                undefined,
                initialStepStream ?? true,
                'main',
                conversation$?.maxTokens?.get(),
                conversation$?.temperature?.get(),
                conversation$?.topP?.get()
              ).catch((error) => {
                console.error('[useConversation] Error triggering initial step:', error);
                setGenerating(conversationId, false);
                const { title, description } = getApiErrorPresentation(error);
                if (prompt?.timestamp && isProviderRefusalTitle(title)) {
                  setMessageStatus(conversationId, prompt.timestamp, 'failed', description);
                }
                toastStepStartError(toast, error);
              });
            },
            onConnectionState: (state) => {
              switch (state.status) {
                case 'connected':
                  setConnectionStatus(conversationId, 'connected');
                  break;
                case 'reconnecting':
                  setConnectionStatus(conversationId, 'reconnecting', {
                    attempt: state.attempt,
                    maxAttempts: state.maxAttempts,
                    retryInMs: state.retryInMs,
                    error: state.message,
                  });
                  break;
                case 'disconnected':
                  setConnectionStatus(conversationId, 'disconnected', { error: state.message });
                  break;
                case 'connecting':
                  setConnectionStatus(conversationId, 'connecting');
                  break;
              }
            },
            onToolState: (state) => {
              if (stopUnsettledRef.current) return;
              if (state.executingTools)
                reconcileExecutingTool(conversationId, state.executingTools);
              setPendingTool(conversationId, null, null);
              setAnnouncedTools(conversationId, state.pendingTools.map(toAnnouncedTool));
              const next = state.pendingTools.find((tool) => !tool.auto_confirm);
              setGenerating(conversationId, state.generating);
              if (next) {
                setPendingTool(conversationId, next.tool_id, next.tooluse);
                setGenerating(conversationId, false);
              }
            },
            onReconnectState: (state) => {
              // An explicit list lets the snapshot decide exactly. Without one,
              // successful replay already reconciled execution; only a missed
              // replay can leave a stale card for the next execution to replace.
              reconcileExecutionRef.current = !state.executingTools && state.resumed !== true;
              if (state.executingTools)
                reconcileExecutingTool(conversationId, state.executingTools);
              const recovery = conversation$?.disconnectedGenerationPrompt.peek();
              const log = conversation$?.data.log.peek() ?? [];
              // Timestamp-only identity cannot distinguish colliding prompts.
              // Withhold recovery rather than attach a refusal/Retry snapshot
              // to either message when the local history is ambiguous.
              const index = log.findIndex((message) => message.timestamp === recovery);
              const uniqueOwner =
                index >= 0 &&
                !log.slice(index + 1).some((message) => message.timestamp === recovery);
              if (
                !stopRequestedRef.current &&
                (state.generating || state.pendingTools.length > 0) &&
                !conversation$?.generationPrompt.peek() &&
                !conversation$?.pendingGenerationPrompt.peek() &&
                uniqueOwner &&
                // Local history can miss a newer peer prompt during an outage.
                // Older servers without turn identity cannot safely recover it.
                !!state.latestUserTimestamp &&
                !!recovery &&
                sameLogMessage(log[index], {
                  role: 'user',
                  content: '',
                  timestamp: state.latestUserTimestamp,
                }) &&
                log[index]._retry?.persistence === 'saved' &&
                !log.slice(index + 1).some((message) => message.role === 'user')
              ) {
                conversation$?.generationPrompt.set(recovery);
              }
              conversation$?.disconnectedGenerationPrompt.set(undefined);
              setGenerating(conversationId, state.generating);
              // An idle server has delivered everything; the resync shows it.
              if (!state.generating && state.pendingTools.length === 0) {
                conversation$?.pendingSteers.set([]);
              }
              setPendingTool(conversationId, null, null);
              setAnnouncedTools(conversationId, state.pendingTools.map(toAnnouncedTool));
              // Auto tools are already scheduled; only restore a manual approval.
              const pt = state.pendingTools.find((tool) => !tool.auto_confirm);
              if (pt) {
                setPendingTool(conversationId, pt.tool_id, pt.tooluse);
                setGenerating(conversationId, false);
              }
              // The server emits elicit_pending once, so a (re)connect while the
              // agent waits would otherwise never show the question.
              if (state.pendingElicitations) {
                const latest = state.pendingElicitations.at(-1) ?? null;
                if (state.pendingElicitations.length > 1) {
                  console.warn(
                    '[useConversation] Multiple pending elicitations on reconnect — only restoring the latest'
                  );
                }
                const current = conversation$?.pendingElicitation.peek();
                // Keep the shown request (and any in-flight answer) when it is unchanged.
                if ((current?.id ?? null) !== (latest?.id ?? null)) {
                  setPendingElicitation(conversationId, latest);
                }
                if (latest) {
                  // The agent is blocked on this answer, not generating.
                  setGenerating(conversationId, false);
                }
              }
              // A first handshake after retries may also have missed edits
              // between the original load and the successful connection.
              const reconnecting = handshakes++ > 0 || (state.reconnectAttempt ?? 0) > 0;
              if (reconnecting) {
                // The latest window also catches saved appends made outside the
                // SSE session. A replay gap can hide changes anywhere in the log.
                const resync =
                  state.resumed === false
                    ? api.resyncLogAfterReconnect(conversationId, { full: true })
                    : api.resyncLogAfterReconnect(conversationId);
                resync.catch((error) => {
                  console.warn('[useConversation] Failed to re-sync log after reconnect:', error);
                });
              }
            },
            onConversationEdited: (data) => {
              updateBranches(conversationId, data.branches);
              setCurrentBranch(conversationId, 'main'); // also replaces data.log
            },
          })
          .catch((err) => {
            console.error('[useConversation] Failed to subscribe to events:', err);
            setGenerating(conversationId, false);
            toast({
              variant: 'destructive',
              title: 'Error',
              description: 'Failed to connect to event stream',
            });
          });
      } catch (error) {
        console.error('Error loading conversation:', error);
        toast({
          variant: 'destructive',
          title: 'Error',
          description: 'Failed to load conversation',
        });
      }
    };

    void loadAndConnect();

    // Cleanup function - only disconnect if page is being unloaded
    return () => {
      left = true;
      if (document.hidden) cancelled = true;
      else if (!isCancelled()) keepLoading(conversationId, () => (cancelled = true));
      if (document.hidden) {
        api.closeEventStream(conversationId);
        setConnected(conversationId, false);
      }
    };
  }, [conversationId, isConnected, api, conversation$, toast, retryNonce, stepForPrompt]);

  // A new user-initiated generation supersedes any prior Stop. Without this,
  // onMessageStart treats the next edit/rerun/regenerate as part of the
  // cancelled request and immediately interrupts it.
  //
  // Call this BEFORE the first await of the path, never after. Clearing the
  // flag once a request is already in flight would also swallow a *newer* Stop
  // the user pressed while waiting for that request.
  //
  // Epoch + chain: a later action may call this while an older rerunTools() is
  // still in flight. That clear is current user intent, but the older request
  // must still re-interrupt leftover auto-confirm tools before the newer path
  // starts its first API call. The chain serializes those paths so the
  // re-interrupt cannot kill the new generation.
  const beginGeneration = (queuedSend = false) => {
    generationEpochRef.current += 1;
    if (!queuedSend) {
      actionEpochRef.current += 1;
    }
    stopRequestedRef.current = false;
    stopUnsettledRef.current = false;
    return generationEpochRef.current;
  };

  const generationIsStale = (epoch: number) =>
    stopRequestedRef.current || generationEpochRef.current !== epoch;

  const runGeneration = async (
    work: (epoch: number) => Promise<void>,
    { queuedSend = false }: { queuedSend?: boolean } = {}
  ) => {
    const epoch = beginGeneration(queuedSend);
    const actionEpoch = actionEpochRef.current;
    const previous = generationChainRef.current;
    let release: () => void = () => {};
    const current = new Promise<void>((resolve) => {
      release = resolve;
    });
    generationChainRef.current = current;
    try {
      // Only yield when another generation is actually in flight. Awaiting an
      // already-resolved tail would let Stop land before this path's first
      // API call — a different race than the one we serialize.
      if (previous) {
        await previous.catch(() => undefined);
      }
      // Queued sends can persist even if a newer plain send owns the step.
      const superseded = queuedSend
        ? stopRequestedRef.current || actionEpochRef.current !== actionEpoch
        : generationIsStale(epoch);
      if (superseded) return;
      await work(epoch);
    } finally {
      release();
      if (generationChainRef.current === current) {
        generationChainRef.current = null;
      }
    }
  };

  const runQueuedSend = (work: (epoch: number) => Promise<void>) =>
    runGeneration(work, { queuedSend: true });

  const sendMessage = async ({ message, options }: { message: string; options?: ChatOptions }) => {
    if (!conversation$) {
      throw new Error('Conversation not initialized');
    }

    await runQueuedSend(async (epoch) => {
      // Clear any pending or executing tool when sending a new message
      const pendingTool = conversation$?.pendingTool.get();
      const executingTool = conversation$?.executingTool.get();
      if (pendingTool) {
        setPendingTool(conversationId, null, null);
      }
      setAnnouncedTools(conversationId, []);
      if (executingTool) {
        setExecutingTool(conversationId, null, null);
      }

      // Upload pending files first if any
      let filePaths = options?.files || [];
      if (options?.pendingFiles?.length) {
        try {
          const uploadResult = await api.uploadFiles(conversationId, options.pendingFiles);
          filePaths = [...filePaths, ...uploadResult.files.map((f) => f.path)];
        } catch (error) {
          console.error('[useConversation] File upload failed:', error);
          toast({
            variant: 'destructive',
            title: 'Upload failed',
            description: 'Your message was not sent. Check the files and try Send again.',
          });
          throw new AttachmentUploadError(error);
        }
        options.onFilesUploaded?.();
      }

      // Create user message with pending status
      const userMessage: Message = {
        role: 'user',
        content: message,
        timestamp: new Date().toISOString(),
        ...(filePaths.length > 0 ? { files: filePaths } : {}),
        _status: 'pending',
        _sendId: crypto.randomUUID(),
      };

      // Add message to conversation (optimistic)
      addMessage(conversationId, userMessage);

      await sendOrResumeMessage(userMessage, options, epoch, false);
    });
  };

  const sendOrResumeMessage = async (
    userMessage: Message,
    options: ChatOptions | undefined,
    epoch: number,
    messageSent: boolean,
    requeueOnBusy = true,
    sendSource: hostAnalytics.UserMessageSource = options?.sendSource ?? 'composer'
  ) => {
    const resumingSavedMessage = messageSent;
    // Set when Retry itself is withheld: that failure is not a lost /step answer.
    let retryWithheld = false;
    const checkRetryTurn = () => {
      showMainForLiveEvent(conversationId); // validate main's log, not a backup browsed during 409 backoff or a parked step
      // step() always uses current history, not the message selected for Retry.
      // Never truncate newer turns or silently answer them with older settings.
      const log = conversation$?.data.log.get() ?? [];
      const index = log.findIndex((message) => message.timestamp === userMessage.timestamp);
      // The persisted diagnostic for this refusal is not a newer turn. Keep
      // it in history, but withhold Retry for any unrelated/newer activity.
      // Diagnostics are stored with an `Error: ` prefix while the persisted
      // system message may carry only the description (or a provider variant),
      // so compare normalized text instead of raw strings.
      const normalizeDiagnostic = (text: string) => text.trim().replace(/^Error:\s*/i, '');
      const refusalDiagnostics = (userMessage._retry?.diagnostics ?? []).map(normalizeDiagnostic);
      // Neither this refusal nor gptme's hidden notes (token budget, other agents).
      const isNoNewerTurn = (message: Message) =>
        message.role === 'system' &&
        (message.hide || refusalDiagnostics.includes(normalizeDiagnostic(message.content)));
      const onlyRefusalDiagnostics = index >= 0 && log.slice(index + 1).every(isNoNewerTurn);
      const continuation = userMessage._retry?.continuation;
      const trailing = log.slice(index + 1);
      const sameRefusedTurn =
        index >= 0 &&
        continuation !== undefined &&
        trailing.length >= continuation.length &&
        continuation.every((saved, offset) => {
          const current = trailing[offset];
          // A history refresh can reserialize the same instant. Preserve
          // microsecond identity and exact content without rewriting history.
          return (
            current.role === saved.role &&
            current.content === saved.content &&
            (current.timestamp === saved.timestamp || sameLogMessage(current, saved))
          );
        }) &&
        trailing.slice(continuation.length).every(isNoNewerTurn);
      if (resumingSavedMessage && !onlyRefusalDiagnostics && !sameRefusedTurn) {
        retryWithheld = true;
        throw new Error(
          'Conversation has moved on. Resend this prompt as a new message, or use Edit and regenerate to explicitly rerun the earlier turn.'
        );
      }
    };
    const retryOptions = {
      model: options?.model,
      reasoningEffort: options?.reasoningEffort,
      stream: options?.stream,
      maxTokens: options?.maxTokens,
      temperature: options?.temperature,
      topP: options?.topP,
    };
    const setRetryState = (p: 'saved' | 'rejected' | 'unknown', stepUnconfirmed?: true) =>
      setPromptRetryState(conversationId, userMessage.timestamp, p, retryOptions, stepUnconfirmed);
    const takeStep = () =>
      stepForPrompt(
        userMessage.timestamp,
        options?.model,
        options?.stream,
        'main',
        options?.maxTokens,
        options?.temperature,
        options?.topP,
        options?.reasoningEffort
      );
    let awaitingReply = true;
    try {
      checkRetryTurn();
      if (!messageSent) {
        // A missing response does not prove rejection: the server may have saved it.
        setRetryState('unknown');
        const saved = await api.sendMessage(conversationId, userMessage).catch((error) => {
          // The answer got lost, but the event stream has shown the saved message.
          const known = isKnownSaved(conversationId, userMessage.timestamp);
          if (!known || isRejectedSend(error)) throw error;
        });
        awaitingReply = saved?.awaiting_reply !== false;
        messageSent = true;
        hostAnalytics.emitUserMessageSent({
          conversationId,
          hasFiles: (userMessage.files?.length ?? 0) > 0,
          source: sendSource,
        });
      }
      // Retry appends at save time. If another message already occupies the
      // original placeholder slot, local history stays [retried, newer] while
      // the server is [newer, retried] — reconcile before lifting the
      // positional-mutation guard.
      if (
        !requeueOnBusy &&
        !resumingSavedMessage &&
        userMessage.timestamp &&
        (conversations$.get(conversationId)?.data.log.get() ?? []).some(
          (entry) => entry.timestamp !== userMessage.timestamp
        )
      ) {
        const log = conversations$.get(conversationId)!.data.log.get();
        const current = log.find((entry) => entry.timestamp === userMessage.timestamp);
        if (current) {
          replaceLog(conversationId, [
            ...log.filter((entry) => entry.timestamp !== userMessage.timestamp),
            current,
          ]);
        }
        try {
          await api.reconcileLateUploadOrder(conversationId);
        } catch (error) {
          console.warn('[useConversation] Failed to reconcile retried message order:', error);
        }
      }
      options?.onPersistenceOutcome?.('saved');
      setRetryState('saved');
      setMessageStatus(conversationId, userMessage.timestamp!, 'sent', '');
      // Keep settings even when the step fails or waits for server-idle.
      setMaxTokens(conversationId, options?.maxTokens);
      setTemperature(conversationId, options?.temperature);
      setTopP(conversationId, options?.topP);

      if (generationIsStale(epoch)) return;
      // e.g. /skills list: the command already answered the user.
      if (!awaitingReply) return;

      // Start generation. The message is already persisted, so a 409 here
      // (server still finalizing a previous step) must retry step() only —
      // re-sending the message would duplicate it in the log.
      for (let attempt = 0; ; attempt++) {
        try {
          checkRetryTurn();
          await takeStep();
          break;
        } catch (stepError) {
          const busy = ApiClientError.isApiError(stepError) && stepError.status === 409;
          if (!busy) throw stepError;
          if (attempt >= STEP_409_BACKOFF_MS.length) {
            // Retry window exhausted; message is already persisted, so re-sending
            // would duplicate it.  Instead, park the step call and fire it from
            // onStepComplete — the authoritative server-idle signal — so the
            // message is not falsely marked failed.
            const capturedEpoch = epoch;
            pendingStepRef.current = () => {
              if (generationIsStale(capturedEpoch)) return Promise.resolve();
              try {
                checkRetryTurn();
              } catch (error) {
                const description = (error as Error).message;
                setMessageStatus(conversationId, userMessage.timestamp!, 'failed', description);
                toast({ variant: 'destructive', title: 'Retry withheld', description });
                return Promise.resolve();
              }
              return takeStep();
            };
            return;
          }
          await new Promise((resolve) => setTimeout(resolve, STEP_409_BACKOFF_MS[attempt]));
          if (generationIsStale(epoch)) return;
        }
      }
    } catch (error) {
      const rejected = isRejectedSend(error);
      options?.onPersistenceOutcome?.(messageSent ? 'saved' : rejected ? 'rejected' : 'unknown');
      console.error('Error sending message:', error);
      // 409 before the message was persisted: remove the optimistic copy and
      // re-throw so the caller (e.g. ChatInput queue flush) can requeue it.
      // Once persisted, a 409 falls through to the failed-status path below —
      // a requeue would re-send and duplicate the message.
      if (
        !messageSent &&
        requeueOnBusy &&
        ApiClientError.isApiError(error) &&
        error.status === 409
      ) {
        removeMessage(conversationId, userMessage.timestamp!);
        throw error;
      }
      if (!messageSent) setRetryState(rejected ? 'rejected' : 'unknown');
      else if (!rejected) {
        showMainForLiveEvent(conversationId); // mark main's prompt, not a backup browsed during the step
        if (!retryWithheld && isStepAlreadyAnswered(conversationId, userMessage)) return;
        setRetryState('saved', retryWithheld ? undefined : true);
      }
      const { title, description } = getApiErrorPresentation(error, {
        fallbackTitle: 'Failed to send',
        fallbackDescription: 'Failed to send message',
      });
      showMainForLiveEvent(conversationId); // a step that outlived Stop can fail after a backup switch
      setMessageStatus(conversationId, userMessage.timestamp!, 'failed', description);
      if (!messageSent && !rejected) {
        // Look whether the server has it. If it can't be reached, the next reconnect does.
        setTimeout(() => {
          api.resyncLogAfterReconnect(conversationId).catch(() => {});
        }, CONFIRM_SAVE_DELAY_MS);
      }
      toast({
        variant: 'destructive',
        title,
        description,
      });
    }
  };

  const { steerMessage, respondToElicitation } = conversationTurnActions(api, conversationId);

  const confirmTool = async (
    action: 'confirm' | 'edit' | 'skip' | 'auto',
    options?: { content?: string; count?: number; decision?: 'accept_session' }
  ) => {
    const pendingTool = conversation$?.pendingTool.get();
    if (!pendingTool) {
      console.warn('No pending tool to confirm');
      return;
    }

    // Skip has no tool_executing event. Reserve the continuation before clearing
    // pendingTool so ChatInput cannot flush its queue in the HTTP/SSE gap.
    // Completion/error events release isGenerating, even before HTTP returns.
    if (action === 'skip') {
      setGenerating(conversationId, true);
      setPendingTool(conversationId, null, null);
      // A sibling finishing meanwhile must not show this card again.
      markAnswered(conversationId, pendingTool.id, { ...pendingTool.tooluse });
    }
    const confirmedToolId = pendingTool.id;
    // A copy: the store merges the next card into this object in place.
    const skippedTool = { id: pendingTool.id, tooluse: { ...pendingTool.tooluse } };
    const toolGenerationRevision = conversation$?.toolGenerationRevision.peek();
    const revision = conversation$?.toolStateRevision.peek();
    const generationRevision = conversation$?.generationRevision.peek();
    const generationEpoch = generationEpochRef.current;
    const owner = conversation$?.serverId.peek();
    const clientGeneration = conversation$?.streamClientGeneration.peek();
    const ownsTurn = () =>
      conversation$?.toolGenerationRevision.peek() === toolGenerationRevision &&
      conversation$?.generationRevision.peek() === generationRevision &&
      generationEpochRef.current === generationEpoch &&
      conversation$?.serverId.peek() === owner &&
      conversation$?.streamClientGeneration.peek() === clientGeneration;
    const isCurrent = () => conversation$?.toolStateRevision.peek() === revision && ownsTurn();
    const restoreSkippedTool = () => {
      const others = (conversation$?.announcedTools?.peek() ?? []).filter(
        (tool) => tool.id !== confirmedToolId
      );
      setAnnouncedTools(conversationId, [{ ...skippedTool, auto: false }, ...others]);
    };
    const clearAnsweredCard = () => {
      if (conversation$?.pendingTool.peek()?.id !== confirmedToolId) return;
      setPendingTool(conversationId, null, null);
      if (action !== 'skip') showNextApproval(conversationId);
    };
    const refreshApprovals = () => {
      void api.refreshEventState(conversationId)?.catch((error) => {
        console.error('Error refreshing tool approvals:', error);
      });
    };
    const confirmOnce = async (): Promise<void> => {
      try {
        const { alreadyHandled, continuationStarted, pendingTools } = await api.confirmTool(
          conversationId,
          confirmedToolId,
          action,
          { content: options?.content, count: options?.count }
        );
        if (!alreadyHandled) {
          hostAnalytics.emitToolPromptAnswered(
            conversationId,
            confirmedToolId,
            skippedTool.tooluse.tool,
            action,
            options?.decision
          );
        }
        if (alreadyHandled) {
          markAnswered(conversationId, confirmedToolId, skippedTool.tooluse);
        }
        if (!isCurrent()) {
          // Sibling events invalidate the HTTP snapshot, not the turn. A
          // duplicate receipt still proves this exact approval is gone.
          if (ownsTurn()) {
            if (alreadyHandled) clearAnsweredCard();
            if (
              !conversation$?.pendingTool.peek() &&
              ((action === 'skip' && !continuationStarted) || alreadyHandled)
            ) {
              refreshApprovals();
            }
          } else if (action === 'skip' && !continuationStarted) {
            // A generation boundary can land between the request and this
            // deferred response: Skip clears the card optimistically, and the
            // skipped tool's own step_complete then bumps generationRevision.
            // Drop the stale snapshot, but not the server's remaining
            // approvals — without a refresh the batch stays hidden here and
            // the turn cannot continue.
            refreshApprovals();
          }
          return;
        }
        // Normally onToolExecuting owns the transition. A duplicate may arrive
        // after completion, with no new event forthcoming; clear only that ID.
        if (action === 'skip' || alreadyHandled) clearAnsweredCard();
        if (action === 'skip' && !alreadyHandled && !continuationStarted) {
          // The server deferred this turn's reply to a sibling tool, so no
          // generation started. It returns what still awaits approval; restore
          // that card instead of leaving the page busy on a reply that will
          // only start when another tool of the batch resolves.
          setAnnouncedTools(conversationId, pendingTools.map(toAnnouncedTool));
          const next = pendingTools[0];
          if (next) {
            setGenerating(conversationId, false);
            setPendingTool(conversationId, next.tool_id, next.tooluse);
          }
        }
        if (action === 'skip' && alreadyHandled) {
          // No continuation was dispatched for this duplicate. Reconcile with
          // the server instead of waiting for an event that may already have
          // passed, or declaring an actually running peer continuation idle.
          const sessions = await api.getSessions();
          if (isCurrent()) {
            setGenerating(
              conversationId,
              sessions.some(
                (session) => session.conversation_id === conversationId && session.generating
              )
            );
            showNextApproval(conversationId);
          }
        }
      } catch (error) {
        // A newer event or owner has already settled this request's UI state.
        // Still preserve the rejection contract for non-Skip approvals.
        if (!isCurrent()) {
          if (action !== 'skip') throw error;
          // Only the server knows whether it still holds this tool or another
          // viewer ran it meanwhile, so ask even if a sibling's card is up.
          if (ownsTurn()) refreshApprovals();
          return;
        }
        console.error('Error confirming tool:', error);

        // A rejected Skip never started its continuation; release its reservation
        // and restore the confirmation UI. The server still holds the pending
        // tool, so dropping it locally would strand the tool until a reload.
        if (action === 'skip') {
          setGenerating(conversationId, false);
          if (conversation$?.pendingTool.get()?.id !== confirmedToolId) {
            setPendingTool(conversationId, skippedTool.id, skippedTool.tooluse);
          }
          restoreSkippedTool();
        }

        const { title, description } = getApiErrorPresentation(error, {
          fallbackTitle: 'Error',
          fallbackDescription: 'Failed to confirm tool',
        });
        toast({
          variant: 'destructive',
          title,
          description,
        });

        throw error;
      }
    };

    await confirmOnce();
  };

  const interruptGeneration = async () => {
    // Unconditional local cancel. Stop must hide immediately even if
    // onConnected already consumed needsInitialStep and step() is in flight
    // without a session id yet. The API interrupt is best-effort and no-ops
    // until a session exists.
    actionEpochRef.current += 1;
    stopRequestedRef.current = true;
    stopUnsettledRef.current = true;
    conversation$?.disconnectedGenerationPrompt.set(undefined);
    conversation$?.generationRevision.set((value) => (value ?? 0) + 1);
    conversation$?.generationPrompt.set(undefined);
    conversation$?.pendingGenerationPrompt.set(undefined);
    clearInitialStepState(conversationId);
    // Canceled approvals must not block a later batch or reappear on completion.
    setPendingTool(conversationId, null, null);
    setAnnouncedTools(conversationId, []);
    setPendingElicitation(conversationId, null);
    updateConversation(conversationId, { isGenerating: false, toolTurnOpen: false });
    const epoch = generationEpochRef.current;
    const revision = conversation$?.generationRevision.peek();

    try {
      await api.interruptGeneration(conversationId);
    } catch (error) {
      // A transport failure does not prove the server canceled the batch. Let
      // its snapshot recover approvals, unless newer user intent superseded Stop.
      if (
        stopUnsettledRef.current &&
        generationEpochRef.current === epoch &&
        conversation$?.generationRevision.peek() === revision
      ) {
        stopUnsettledRef.current = false;
        stopRequestedRef.current = false;
        void api.refreshEventState(conversationId)?.catch((refreshError) => {
          console.error('Error refreshing tool approvals after failed Stop:', refreshError);
        });
      }
      console.error('Error interrupting generation:', error);
      toast({
        variant: 'destructive',
        title: 'Error',
        description: 'Failed to interrupt generation',
      });
    }
  };

  const retryMessage = async (failedMessage: Message, picked?: PickedModel) => {
    if (!conversation$) return;
    if (api.retryConversationCreation(conversationId, failedMessage)) {
      stopRequestedRef.current = false; // An earlier Stop doesn't apply to this attempt.
      return retryLoad();
    }
    if (!['saved', 'rejected'].includes(failedMessage._retry?.persistence ?? '')) {
      toast({
        variant: 'destructive',
        title: 'Message save unconfirmed',
        description:
          'Refresh and check conversation history before sending again. Retry was withheld to avoid a duplicate message.',
      });
      return;
    }
    // Queued like a send: it must not cancel a message still waiting for its turn.
    await runQueuedSend(async (epoch) => {
      // Reuse the optimistic entry, uploaded paths, and original generation settings.
      // Another Retry may have completed while this one waited on the chain.
      showMainForLiveEvent(conversationId);
      const current = conversation$?.data.log
        .get()
        .find((m) => m.timestamp === failedMessage.timestamp);
      if (
        current?._status !== 'failed' ||
        !current._retry ||
        current._retry.persistence === 'unknown'
      )
        return;
      // Snapshot the refusal diagnostic before clearing the observable error.
      const retryMessage = { ...current };
      // "Choose another model", then Retry: ask the model picked since, not the refused one.
      const options = { ...current._retry.options };
      const chat = conversation$?.chatConfig.peek()?.chat;
      // Sent without a model of its own, the step follows the chat's settings anyway.
      if (options.model && chat?.model && chat.model !== options.model) {
        options.model = chat.model; // changed in the chat's settings
        options.reasoningEffort = chat.reasoning_effort ?? undefined;
      }
      if (picked?.model) {
        options.model = picked.model;
        // Not known yet: keep the effort the prompt was sent with.
        if (picked.reasoningEffort !== undefined) options.reasoningEffort = picked.reasoningEffort;
      }
      setMessageStatus(conversationId, failedMessage.timestamp!, 'pending', '');
      await sendOrResumeMessage(
        retryMessage,
        options,
        epoch,
        current._retry.persistence === 'saved',
        false,
        'retry'
      );
    });
  };

  // Server mutations use log positions. An unsaved/uncertain local entry can
  // shift every later index, so withhold positional operations until Retry or
  // a history refresh restores a fully persisted log. Never guess an index.
  const positionalMutationBlocked = (allowNonMainBranch = false) => {
    const reason = positionalMutationBlockReason(conversationId, allowNonMainBranch);
    if (reason) toast({ variant: 'destructive', ...reason });
    return reason !== null;
  };

  const prepareHistoryGeneration = () => {
    const log$ = conversation$?.data.log;
    const log = log$?.peek() ?? [];
    let index = log.length - 1;
    while (index >= 0 && log[index].role !== 'user') index--;
    const prompt = log[index];
    if (prompt && log$) {
      log$[index]._retry.set({
        persistence: 'saved',
        options: { stream: true, maxTokens, temperature, topP },
      });
    }
    return prompt?.timestamp;
  };

  const stepFromHistory = () =>
    stepForPrompt(
      prepareHistoryGeneration(),
      undefined,
      true,
      'main',
      maxTokens,
      temperature,
      topP
    );

  const editMessage = async (
    index: number,
    content: string,
    truncate: boolean = false,
    files?: string[],
    pendingFiles?: File[]
  ) => {
    if (positionalMutationBlocked()) return false;
    let saved = false;
    const applyEdit = async (epoch?: number) => {
      try {
        // Upload any new files first, then merge with existing file paths
        let allFiles = files;
        if (pendingFiles?.length) {
          const uploadResult = await api.uploadFiles(conversationId, pendingFiles);
          const newPaths = uploadResult.files.map((f) => f.path);
          allFiles = [...(files || []), ...newPaths];
        }
        if (positionalMutationBlocked()) return;
        const result = await api.editMessage(conversationId, index, content, truncate, allFiles);
        saved = true;
        // Use API response directly (SSE event may also arrive, but this is immediate)
        replaceLog(conversationId, result.log);
        if (result.branches) {
          updateBranches(conversationId, result.branches);
        }

        // After truncation, trigger re-generation unless Stop landed while
        // the edit request was in flight, or a newer action superseded it.
        if (truncate) {
          if (epoch === undefined || generationIsStale(epoch)) return;
          await stepFromHistory();
        }
      } catch (error) {
        console.error('Error editing message:', error);
        const errorMsg = error instanceof Error ? error.message : 'Failed to edit message';
        toast({ variant: 'destructive', title: 'Edit failed', description: errorMsg });
      }
    };

    // A truncating edit re-generates, so it owns the stop flag from here on.
    if (truncate) {
      await runGeneration(applyEdit);
    } else {
      await applyEdit();
    }
    return saved;
  };

  const deleteMessage = async (index: number) => {
    if (positionalMutationBlocked()) return;
    try {
      const result = await api.deleteMessage(conversationId, index);
      replaceLog(conversationId, result.log);
      if (result.branches) {
        updateBranches(conversationId, result.branches);
      }
    } catch (error) {
      console.error('Error deleting message:', error);
      const errorMsg = error instanceof Error ? error.message : 'Failed to delete message';
      toast({ variant: 'destructive', title: 'Delete failed', description: errorMsg });
    }
  };

  const rerunFromMessage = async (index: number) => {
    if (!conversation$ || positionalMutationBlocked()) return;
    const conv$ = conversation$;

    await runGeneration(async (epoch) => {
      if (positionalMutationBlocked()) return;
      const log = conv$.data.log.get();
      const localIndex = index - conv$.logOffset.get();
      const isLastMessage = localIndex === log.length - 1;

      try {
        if (!isLastMessage) {
          // Truncate after this message (creates backup branch)
          const result = await api.editMessage(conversationId, index, undefined, true);
          replaceLog(conversationId, result.log);
          if (result.branches) {
            updateBranches(conversationId, result.branches);
          }
        }
        if (generationIsStale(epoch)) return;
        // Re-run tools from the (now last) assistant message
        // This parses tool uses and sets them as pending, without calling the LLM.
        // Auto-confirm tools can start executing on the server before this
        // request returns, so a Stop that lands in-flight may interrupt nothing.
        const previousOwner = conv$.generationPrompt.peek();
        const revision = conv$.generationRevision.peek();
        const rerunOwner = prepareHistoryGeneration();
        try {
          conv$.disconnectedGenerationPrompt.set(undefined);
          conv$.generationPrompt.set(rerunOwner);
          // Stay busy before removing the old card, or ChatInput can flush a
          // queued prompt and supersede this rerun before its tools arrive.
          setGenerating(conversationId, true);
          // Reruns announce a new batch without a generation_started event.
          setPendingTool(conversationId, null, null);
          setAnnouncedTools(conversationId, []);
          await api.rerunTools(conversationId);
          if (generationIsStale(epoch)) {
            setGenerating(conversationId, false);
            try {
              await api.interruptGeneration(conversationId);
            } catch (error) {
              console.error('Error interrupting generation after Stop raced with rerun:', error);
            }
            return;
          }
        } catch {
          // Undo the speculative rerun owner before stepForPrompt captures its
          // rollback state. Never restore an owner released by a terminal event.
          if (
            conv$.generationRevision.peek() === revision &&
            conv$.generationPrompt.peek() === rerunOwner
          ) {
            conv$.generationPrompt.set(previousOwner);
          }
          // No tools found — fall back to step() (regenerate)
          if (generationIsStale(epoch)) return;
          await stepFromHistory();
        }
      } catch (error) {
        if (!generationIsStale(epoch)) {
          // Neither failed HTTP request establishes which approvals survived.
          void api.refreshEventState(conversationId)?.catch((refreshError) => {
            console.error('Error refreshing tool approvals after failed rerun:', refreshError);
          });
        }
        console.error('Error re-running from message:', error);
        const errorMsg = error instanceof Error ? error.message : 'Failed to re-run';
        toast({ variant: 'destructive', title: 'Re-run failed', description: errorMsg });
      }
    });
  };

  const regenerateMessage = async (index: number) => {
    if (!conversation$ || positionalMutationBlocked()) return;
    // Remove the assistant message and everything after, then step to regenerate
    // Truncate at the message BEFORE this one (the user message)
    const prevIndex = index - 1;
    if (prevIndex < 0) return;

    await runGeneration(async (epoch) => {
      try {
        if (positionalMutationBlocked()) return;
        const result = await api.editMessage(conversationId, prevIndex, undefined, true);
        replaceLog(conversationId, result.log);
        if (result.branches) {
          updateBranches(conversationId, result.branches);
        }
        if (generationIsStale(epoch)) return;
        await stepFromHistory();
      } catch (error) {
        console.error('Error regenerating message:', error);
        const errorMsg = error instanceof Error ? error.message : 'Failed to regenerate';
        toast({ variant: 'destructive', title: 'Regenerate failed', description: errorMsg });
      }
    });
  };

  const forkConversation = async (index: number) => {
    if (positionalMutationBlocked(true)) return null;
    try {
      const branch = conversation$?.currentBranch.get() ?? 'main';
      return await api.forkConversation(conversationId, index, branch);
    } catch (error) {
      console.error('Error forking conversation:', error);
      const errorMsg = error instanceof Error ? error.message : 'Failed to fork conversation';
      toast({ variant: 'destructive', title: 'Fork failed', description: errorMsg });
      return null;
    }
  };

  const switchBranch = (branchName: string) => {
    const reason = branchSwitchBlockReason(conversationId, branchName);
    if (reason) toast({ variant: 'destructive', ...reason });
    else selectBranch(conversationId, branchName);
  };

  // Re-attempt loading the conversation after a load failure. Bumping the nonce
  // re-runs the load+connect effect, which both re-fetches data AND re-subscribes
  // to the SSE event stream (the data-only retry left the conversation
  // permanently disconnected).
  const retryLoad = useCallback(() => {
    updateConversation(conversationId, { loadError: null });
    setRetryNonce((n) => n + 1);
  }, [conversationId]);

  return {
    conversation$,
    retryLoad,
    sendMessage,
    steerMessage,
    retryMessage,
    editMessage,
    deleteMessage,
    rerunFromMessage,
    regenerateMessage,
    forkConversation,
    switchBranch,
    confirmTool,
    respondToElicitation,
    interruptGeneration,
    isLoadingOlderMessages,
    loadOlderMessages,
  };
}
