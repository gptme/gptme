import type { FC } from 'react';
import { useRef, useEffect, useLayoutEffect, useCallback, useMemo, useState } from 'react';
import { measureElement, useVirtualizer } from '@tanstack/react-virtual';
import { useNavigate } from 'react-router-dom';
import { useQueryClient } from '@tanstack/react-query';
import { ChatMessage, isSystemErrorContent } from './ChatMessage';
import { followingToolCallIdsKey } from '@/utils/nativeToolCalls';
import { MergedUserMessage } from './MergedUserMessage';
import { mergeUserRuns } from '@/utils/messageUtils';
import { deriveTurnTicks, turnPreview, type TurnTick } from '@/utils/turnMinimap';
import { ConversationMinimap } from './ConversationMinimap';
import { ChatInput, type ChatOptions, type PickedModel } from './ChatInput';
import { CollapsedStepGroup } from './CollapsedStepGroup';
import { TurnFileChangesRow } from './TurnFileChangesRow';
import { isCommandMessage, turnBefore, useTurnFileChanges } from '@/hooks/useTurnFileChanges';
import type { TurnFileChanges } from '@/utils/fileChangesApi';
import { describeToolResult } from '@/utils/toolResultRows';
import {
  buildInlineToolFolds,
  foldStandIn,
  resolveToolFolds,
  runsWatchedLive,
  toggleToolFold,
  type ToolFold,
  type ToolFoldView,
} from '@/utils/inlineToolFolds';
import { ToolFoldRow } from './ToolFoldRow';
import { ReplyImages, ViewedImageThumbnails } from './ViewedImageThumbnails';
import { useConversation } from '@/hooks/useConversation';
import { useStableActions } from '@/hooks/useStableActions';
import { useOpenAtMessage } from '@/hooks/useOpenAtMessage';
import { useReadingAnchor } from '@/hooks/useReadingAnchor';
import { clearMarkedText, markText } from '@/utils/markText';
import { BranchIndicator } from './BranchIndicator';
import { computeForkPoints } from '@/utils/branchUtils';
import { buildStepRoles, groupMemberIndices, type StepRole } from '@/utils/stepGrouping';
import {
  openStepInPanel,
  selectedStep$,
  stepGroupMembers$,
  stepGroupResponses$,
  retainStepGroupView,
  rightSidebarActiveTab$,
  rightSidebarVisible$,
} from '@/stores/sidebar';
import type { Message } from '@/types/conversation';

import { ChatAnnouncer } from './ChatAnnouncer';
import { InlineToolConfirmation } from './InlineToolConfirmation';
import { InlineElicitation } from './InlineElicitation';
import { MessageSearchBar } from './MessageSearchBar';
import { InlineToolExecution } from './InlineToolExecution';
import { OpenConversationPathButton } from './OpenConversationPathButton';
import { CloudInstanceNotice } from './CloudInstanceNotice';
import { ConversationLoadError } from './ConversationLoadError';
import { CloudSignInEndedBanner } from './CloudSignInEndedBanner';
import { observable } from '@legendapp/state';
import { Memo, use$, useObservable, useObserveEffect } from '@legendapp/state/react';
import { useApi } from '@/contexts/ApiContext';
import { useCloudInstance } from '@/hooks/useCloudInstance';
import { useConnectionStatus } from '@/hooks/useConnectionStatus';
import { useSettings } from '@/contexts/SettingsContext';
import { useModels } from '@/hooks/useModels';
import { appRoute, chatRoute } from '@/utils/routes';
import { ArrowDown, ChevronUp, RefreshCw, WifiOff } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { isDemoMode } from '@/utils/connectionConfig';
import { isLikelyChromeCorsPna } from '@/utils/api';
import { getClientForServer } from '@/stores/serverClients';
import { useEmbeddedContext } from '@/contexts/EmbeddedContext';
import { isDefaultLocalServerUrl } from '@/utils/localServer';

interface Props {
  conversationId: string;
  serverId?: string;
  isReadOnly?: boolean;
}

// Which ConversationContent instance owns keyboard shortcuts. Kept outside the DOM so a
// pane that swaps to a loading/error view (its <main> detaches) stays the active pane
// instead of handing shortcuts and tool approvals to the remaining split pane.
let activePaneOwner: symbol | null = null;
const mountedPanes = new Map<symbol, () => void>();
// Shared empty fold-choice map for a log that has no stored choices yet.
const NO_FOLD_CHOICES: ReadonlyMap<string, boolean> = new Map();

export const ConversationContent: FC<Props> = ({ conversationId, serverId, isReadOnly }) => {
  const {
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
  } = useConversation(conversationId, serverId);
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const loadError = use$(() => conversation$?.loadError.get() ?? null);
  const messageCount = use$(() => conversation$?.data.log.get()?.length ?? 0);
  const connectionStatus = use$(() => conversation$?.connectionStatus.get() ?? 'idle');
  const reconnectAttempt = use$(() => conversation$?.reconnectAttempt.get() ?? null);
  const reconnectMaxAttempts = use$(() => conversation$?.reconnectMaxAttempts.get() ?? null);
  const reconnectRetryInMs = use$(() => conversation$?.reconnectRetryInMs.get() ?? null);
  const connectionError = use$(() => conversation$?.connectionError.get() ?? null);
  const generationRetry = use$(() => conversation$?.generationRetry?.get() ?? null);
  const hasMoreBefore = use$(() => conversation$?.hasMoreBefore.get() ?? false);
  const elicitationSubmitting = use$(() => conversation$?.elicitationSubmitting.get() ?? false);
  // State to track when to auto-focus the input
  const shouldFocus$ = useObservable(false);
  // Store the previous conversation ID to detect changes
  const prevConversationIdRef = useRef<string | null>(null);
  const paneRef = useRef<HTMLElement | null>(null);
  const pickedModelRef = useRef<PickedModel | undefined>(undefined);
  const paneOwnerRef = useRef<symbol>(Symbol('conversation-pane'));

  const { api, connectionConfig, connect, getClient } = useApi();
  const { hideLocalConnectionHelp } = useEmbeddedContext();
  // When a conversation's server is removed from the registry, getClient(serverId) silently
  // falls back to the primary client. Detect this so the banner can report "server not found"
  // instead of showing the wrong server's connection status.
  const serverNotFound = !!serverId && !getClientForServer(serverId);
  // Use the conversation's server client when serverId is provided, not the primary.
  const serverClient = serverId ? getClient(serverId) : api;
  const isConnected = use$(serverClient.isConnected$);
  const signInEnded = use$(serverClient.signInEnded$);
  const lastConnectionResult = use$(serverClient.lastConnectionResult$);
  const serverConnectionStatus = useConnectionStatus(serverClient);
  const [isRetryingConnection, setIsRetryingConnection] = useState(false);
  const hasSession$ = useObservable<boolean>(false);
  // The tool card stays up for the turn, except while an approval waits.
  const toolTurnOpen$ = useObservable(
    () => !conversation$?.pendingTool.get() && !!conversation$?.toolTurnOpen.get(),
    [conversation$]
  );
  const { defaultModel } = useModels();

  // Message search state — declared early so keyboard handlers can reference them
  const searchVisible$ = useObservable(false);
  const searchQuery$ = useObservable('');
  const searchMatchIndices$ = useObservable<number[]>([]);
  const searchCurrentMatch$ = useObservable(0);
  // Opened from a search result: the bar must not take the focus (or, on a
  // phone, bring up the keyboard).
  const searchOpenedByHitRef = useRef(false);

  const activatePane = useCallback(() => {
    const pane = paneRef.current;
    if (!pane) return;

    activePaneOwner = paneOwnerRef.current;
    document
      .querySelectorAll<HTMLElement>('[data-conversation-pane-active="true"]')
      .forEach((activePane) => {
        if (activePane !== pane) {
          activePane.removeAttribute('data-conversation-pane-active');
        }
      });
    pane.dataset.conversationPaneActive = 'true';
  }, []);

  const isActivePane = useCallback(() => {
    if (!paneRef.current) return false;
    if (activePaneOwner) return activePaneOwner === paneOwnerRef.current;

    return document.querySelectorAll('[data-conversation-pane]').length <= 1;
  }, []);

  // Transfer ownership on unmount, not when <main> temporarily detaches for an error.
  useEffect(() => {
    const owner = paneOwnerRef.current;
    mountedPanes.set(owner, activatePane);
    if (!activePaneOwner) activatePane();
    return () => {
      mountedPanes.delete(owner);
      if (activePaneOwner === owner) {
        const nextPane = mountedPanes.entries().next().value;
        activePaneOwner = nextPane?.[0] ?? null;
        nextPane?.[1]();
      }
    };
  }, [activatePane]);

  // Fetch user identity for the conversation's server (cached on the client).
  // ChatMessage reads userInfo$ from getClient(serverId), so a secondary
  // conversation needs that client's identity, not only the primary.
  useEffect(() => {
    if (!isConnected || serverNotFound) return;
    serverClient.getUserInfo().catch(() => {});
  }, [serverClient, isConnected, serverNotFound]);

  useObserveEffect(api.sessions$.get(conversationId), () => {
    if (!isReadOnly) {
      hasSession$.set(api.sessions$.get(conversationId).get() !== undefined);
    }
  });

  // Detect when the conversation changes and set focus
  useEffect(() => {
    if (conversationId !== prevConversationIdRef.current) {
      // New conversation detected - set focus flag
      shouldFocus$.set(true);
      // Store the current conversation ID for future comparisons
      prevConversationIdRef.current = conversationId;
    }
  }, [conversationId, shouldFocus$]);

  // Add keyboard shortcut for focusing the input
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (!isActivePane()) {
        return;
      }

      // Only handle 'i' key when:
      // - Not in an input/textarea
      // - Not in read-only mode
      // - Has an active session
      if (
        e.key === 'i' &&
        !isReadOnly &&
        hasSession$.get() &&
        !(e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement)
      ) {
        e.preventDefault();
        shouldFocus$.set(true);
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [isReadOnly, hasSession$, isActivePane, shouldFocus$]);

  // Ctrl+F / Cmd+F to open message search (or re-focus if already open)
  useEffect(() => {
    const handleSearchKeyDown = (e: KeyboardEvent) => {
      if (!isActivePane()) {
        return;
      }

      if ((e.ctrlKey || e.metaKey) && e.key === 'f') {
        e.preventDefault();
        if (searchVisible$.get()) {
          paneRef.current?.querySelector<HTMLInputElement>('[data-search-input]')?.focus();
        } else {
          searchVisible$.set(true);
        }
      }
    };
    window.addEventListener('keydown', handleSearchKeyDown);
    return () => window.removeEventListener('keydown', handleSearchKeyDown);
  }, [isActivePane, searchVisible$]);

  // The pane can mount after a loading/error view, without this component remounting.
  const attachPane = useCallback(
    (pane: HTMLElement | null) => {
      paneRef.current?.removeAttribute('data-conversation-pane-active');
      paneRef.current = pane;
      // A pane that was active before its <main> detached reclaims the marker on re-attach.
      if (pane && (!activePaneOwner || activePaneOwner === paneOwnerRef.current)) {
        activatePane();
      }
    },
    [activatePane]
  );

  const firstNonSystemIndex$ = useObservable(() => {
    return conversation$?.get()?.data?.log?.findIndex((msg) => msg.role !== 'system') ?? 0;
  });

  // Update the firstNonSystemIndex$ when the conversationId changes
  useEffect(() => {
    firstNonSystemIndex$.set(
      conversation$?.get()?.data?.log?.findIndex((msg) => msg.role !== 'system') ?? 0
    );
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [conversationId]);

  // Import settings from global context
  const { settings } = useSettings();

  // Create observables for settings that need to be reactive in the For loop
  // (Legend State's <For> only re-renders on observable changes, not React state)
  const showInitialSystem$ = useObservable(settings.showInitialSystem);
  const showHiddenMessages$ = useObservable(settings.showHiddenMessages);
  const groupTurns$ = useObservable(settings.groupTurns ?? true);

  // Sync observables when settings change
  useEffect(() => {
    showInitialSystem$.set(settings.showInitialSystem);
  }, [settings.showInitialSystem, showInitialSystem$]);

  useEffect(() => {
    showHiddenMessages$.set(settings.showHiddenMessages);
  }, [settings.showHiddenMessages, showHiddenMessages$]);

  useEffect(() => {
    groupTurns$.set(settings.groupTurns ?? true);
  }, [settings.groupTurns, groupTurns$]);

  // Step grouping: compute roles and track expanded groups
  const stepRoles$ = useObservable<Record<number, StepRole>>({});
  // Must be an observable (not React state) so changes trigger re-renders inside <For>
  const expandedGroups$ = useObservable<Set<number>>(new Set<number>());

  // Reset expanded state when switching conversations
  useEffect(() => {
    expandedGroups$.set(new Set<number>());
  }, [conversationId, expandedGroups$]);

  // Turning grouping off discards the expansion state, so re-enabling grouping
  // starts from a fresh collapsed view instead of reviving stale group IDs.
  // (Plain read + guarded write — this must not subscribe, or every expand
  // would re-run the structural effect that computes step roles.)
  useEffect(() => {
    if (!(settings.groupTurns ?? true) && expandedGroups$.get().size > 0) {
      expandedGroups$.set(new Set<number>());
    }
  }, [settings.groupTurns, expandedGroups$]);

  const toggleGroup = (groupId: number) => {
    const prev = expandedGroups$.get();
    const next = new Set(prev);
    if (next.has(groupId)) {
      next.delete(groupId);
    } else {
      next.add(groupId);
    }
    expandedGroups$.set(next);
  };

  // Structural key: encodes message count, logOffset, and wholesale-log revision.
  // The selector re-runs on every log mutation (including streaming tokens), but its
  // VALUE (e.g. "12:0:3") changes only when messages are added/removed, the window
  // shifts, or the log is replaced after an edit/branch switch/reload. Legend State
  // compares by value, so downstream observers skip per-token content updates.
  const logStructureKey$ = useObservable(() => {
    const count = conversation$?.data.log.get()?.length ?? 0;
    const offset = conversation$?.logOffset?.get() ?? 0;
    const revision = conversation$?.logRevision?.get() ?? 0;
    return `${count}:${offset}:${revision}`;
  });

  // Index of the last reply that names its model. Only this value (not the log)
  // is read by the header, so streamed tokens don't re-render it.
  const lastModelIndex$ = useObservable(() => {
    const log = conversation$?.data.log.get() ?? [];
    for (let i = log.length - 1; i >= 0; i--) {
      if (log[i].role === 'assistant' && log[i].metadata?.model) return i;
    }
    return -1;
  });

  // Recompute step roles when the message structure or visibility settings change.
  // Subscribes to logStructureKey$ (not the full log) so it does NOT re-run on
  // every streaming token — only when message count, logOffset, or settings change.
  useObserveEffect(() => {
    const structureKey = logStructureKey$.get();
    const firstNonSystem = firstNonSystemIndex$.get();
    const showInitial = showInitialSystem$.get();
    const showHidden = showHiddenMessages$.get();
    const doGroupTurns = groupTurns$.get();

    const [messageCountText, logOffsetText] = structureKey.split(':');
    const messageCount = parseInt(messageCountText, 10);
    const logOffset = parseInt(logOffsetText, 10);

    if (!messageCount) {
      stepRoles$.set({});
      stepGroupMembers$[conversationId].set({});
      stepGroupResponses$[conversationId].set({});
      return;
    }

    // Peek (non-reactive read) — structural changes are already tracked via logStructureKey$.
    const messages = conversation$?.data.log.peek() as Message[] | undefined;
    if (!messages?.length) {
      stepRoles$.set({});
      stepGroupMembers$[conversationId].set({});
      stepGroupResponses$[conversationId].set({});
      return;
    }

    // isHidden receives LOCAL indices (array positions in messages[]).
    const isHidden = (idx: number) => {
      const msg = messages[idx];
      if (!msg) return false;
      const isInitial = msg.role === 'system' && (firstNonSystem === -1 || idx < firstNonSystem);
      if (isInitial && !showInitial) return true;
      if (msg.hide && !showHidden) return true;
      return false;
    };

    // buildStepRoles emits absolute-indexed keys (localIdx + logOffset).
    // Convert to a plain Record so Legend State can do fine-grained key diffing;
    // rows subscribe to stepRoles$[absoluteIndex] and only re-render on their key changing.
    const roles = buildStepRoles(messages as Message[], isHidden, logOffset);
    if (!doGroupTurns) {
      // Steps stay visible without grouping; only the images a reply is about
      // still need their role, so keep those entries alone.
      stepRoles$.set(
        Object.fromEntries([...roles].filter(([, role]) => role.type === 'response' && role.viewed))
      );
      stepGroupMembers$[conversationId].set({});
      stepGroupResponses$[conversationId].set({});
      return;
    }
    stepRoles$.set(Object.fromEntries(roles) as Record<number, StepRole>);
    stepGroupMembers$[conversationId].set(groupMemberIndices(roles));
    stepGroupResponses$[conversationId].set(
      Object.fromEntries(
        [...roles].flatMap(([index, role]) =>
          role.type === 'group-start' && role.responseIndex !== undefined
            ? [[index, role.responseIndex]]
            : []
        )
      )
    );
  });

  // Split panes share membership; only the last view may remove it.
  useEffect(() => retainStepGroupView(conversationId), [conversationId]);

  // Create a ref for the scroll container
  const scrollContainerRef = useRef<HTMLDivElement>(null);

  // Reactive reads for virtualizer rendering — using use$() so changes trigger
  // a React re-render and the virtualizer map gets fresh values.
  const expandedGroups = use$(expandedGroups$);
  const logOffsetValue = use$(() => conversation$?.logOffset?.get() ?? 0);
  const currentBranchValue = use$(() => conversation$?.currentBranch?.get() ?? 'main');
  const stepRolesValue = use$(stepRoles$);
  const selectedStepValue = use$(selectedStep$);
  const stepPanelVisible = use$(
    () => rightSidebarVisible$.get() && rightSidebarActiveTab$.get() === 'step'
  );

  // Virtualize only rows that can render content. Hidden messages otherwise
  // reserve their estimate until ResizeObserver measures a zero-height wrapper,
  // creating blank regions and shifting scroll positions.
  // Compute fork points once (reactive: recomputes when branches/currentBranch change)
  const forkPoints$ = useObservable(() => {
    const branches = conversation$?.data.branches?.get();
    const currentBranch = conversation$?.currentBranch?.get() || 'main';
    if (!branches || Object.keys(branches).length <= 1) return new Map();
    return computeForkPoints(currentBranch, branches);
  });

  // Which prompts failed to send (a failed one isn't merged): their _status
  // only, so streamed content doesn't re-run this.
  const failedPromptsKey = use$(() => {
    const log = conversation$?.data.log;
    const count = log?.peek()?.length ?? 0;
    const failed: number[] = [];
    for (let i = 0; i < count; i++) {
      if (log?.[i]?._status?.get() === 'failed') failed.push(i);
    }
    return failed.join(',');
  });
  const forkPointsValue = use$(forkPoints$);

  // Expanded turns fold each completed call (and run of same-tool calls) behind
  // one row. The reader's open/closed choice per fold survives re-renders; a
  // failed or unrun call starts open. Keys carry the absolute start index, so
  // they belong to one log (edit, branch switch, conversation). Choices are
  // stored with that log's scope and ignored during render once it changes, so
  // the first render of a new log never applies the old log's choices (#6883).
  const logRevisionValue = use$(() => conversation$?.logRevision?.get() ?? 0);
  const foldScope = `${serverId ?? ''}:${conversationId}:${logRevisionValue}`;
  const [foldChoiceState, setFoldChoiceState] = useState<{
    scope: string;
    choices: ReadonlyMap<string, boolean>;
  }>(() => ({ scope: foldScope, choices: new Map() }));
  const foldChoice =
    foldChoiceState.scope === foldScope ? foldChoiceState.choices : NO_FOLD_CHOICES;
  const toolFoldsRef = useRef<{ folds: ToolFold[]; view: ToolFoldView; scope: string }>({
    folds: [],
    view: resolveToolFolds([], new Map()),
    scope: foldScope,
  });
  const toggleFold = useCallback((key: string) => {
    const { folds, view, scope } = toolFoldsRef.current;
    setFoldChoiceState((prev) => ({
      scope,
      choices: toggleToolFold(
        folds,
        view,
        prev.scope === scope ? prev.choices : NO_FOLD_CHOICES,
        key
      ),
    }));
  }, []);
  const toolFolds = useMemo(() => {
    const roles = Object.entries(stepRolesValue);
    if (roles.length === 0 || expandedGroups.size === 0) return [];
    const byGroup = new Map<number, number[]>();
    for (const [absolute, role] of roles) {
      if (role.type === 'response' || !expandedGroups.has(role.groupId)) continue;
      const members = byGroup.get(role.groupId) ?? [];
      members.push(Number(absolute) - logOffsetValue);
      byGroup.set(role.groupId, members);
    }
    const messages = (conversation$?.data.log.peek() ?? []) as Message[];
    return buildInlineToolFolds(
      messages,
      [...byGroup.values()].map((members) => members.sort((a, b) => a - b)),
      logOffsetValue,
      (local) => forkPointsValue.has(logOffsetValue + local)
    );
    // messageCount tracks pairing: a call folds only once its result exists; a
    // log replacement at the same length (edit, branch switch) bumps the revision.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [
    conversation$,
    expandedGroups,
    forkPointsValue,
    logOffsetValue,
    logRevisionValue,
    messageCount,
    stepRolesValue,
  ]);
  // A call that was on screen while it ran folds to its row when its result
  // arrives; the run it forms stays open (as in Turn details) so the output
  // being read doesn't collapse. Only a recompute with the same expanded turns
  // counts: expanding a turn must not open every run it already holds.
  const watched = useRef({
    scope: '',
    seen: null as Set<string> | null,
    groups: new Set<number>(),
    open: new Set<string>(),
  });
  const watchedRuns = useMemo(() => {
    const state = watched.current;
    // Keys are absolute, so a window shift (loading older messages) keeps them.
    const scope = `${conversationId}:${logRevisionValue}`;
    if (state.scope !== scope) {
      state.scope = scope;
      state.seen = null;
      state.open = new Set();
    }
    const sameGroups =
      state.groups.size === expandedGroups.size &&
      [...expandedGroups].every((g) => state.groups.has(g));
    if (state.seen && sameGroups) {
      for (const key of runsWatchedLive(toolFolds, state.seen)) state.open.add(key);
    }
    state.seen = new Set(toolFolds.filter((fold) => fold.kind === 'unit').map((fold) => fold.key));
    state.groups = new Set(expandedGroups);
    return new Set(state.open);
  }, [toolFolds, expandedGroups, conversationId, logRevisionValue]);
  const toolFoldView = useMemo(
    () => resolveToolFolds(toolFolds, foldChoice, watchedRuns),
    [toolFolds, foldChoice, watchedRuns]
  );
  toolFoldsRef.current = { folds: toolFolds, view: toolFoldView, scope: foldScope };

  // Consecutive user messages render as one row (userRuns: the run's indices
  // by its first); the run's later messages get no row of their own.
  const { rows: visibleMessageIndices, runs: userRuns } = useMemo(() => {
    const indices: number[] = [];
    const firstNonSystemIndex = firstNonSystemIndex$.peek();

    for (let index = 0; index < messageCount; index++) {
      const msg = conversation$?.data.log[index]?.peek();
      if (!msg) continue;

      const isInitialSystem =
        msg.role === 'system' && (firstNonSystemIndex === -1 || index < firstNonSystemIndex);
      if (isInitialSystem && !settings.showInitialSystem) continue;
      if (msg.hide && !settings.showHiddenMessages) continue;

      const stepRole = stepRolesValue[logOffsetValue + index];
      if (
        (stepRole?.type === 'grouped' || stepRole?.type === 'tool-result') &&
        !expandedGroups.has(stepRole.groupId)
      )
        continue;
      if (toolFoldView.dropped.has(index)) continue;
      indices.push(index);
    }
    const failed = new Set(failedPromptsKey.split(',').filter(Boolean).map(Number));
    return mergeUserRuns(
      indices,
      // a failed prompt keeps its own row, with its error and Retry
      (index) => conversation$?.data.log[index]?.peek()?.role === 'user' && !failed.has(index),
      (index) => forkPointsValue.has(logOffsetValue + index)
    );
  }, [
    failedPromptsKey,
    forkPointsValue,
    conversation$,
    expandedGroups,
    firstNonSystemIndex$,
    logOffsetValue,
    messageCount,
    settings.showHiddenMessages,
    settings.showInitialSystem,
    stepRolesValue,
    toolFoldView,
  ]);

  // Virtualizer: renders only visible messages, dramatically reducing DOM nodes
  // for long conversations. estimateSize is a rough average; measureElement
  // (ResizeObserver-based) corrects actual heights after first render.
  const virtualizer = useVirtualizer({
    count: visibleMessageIndices.length,
    getScrollElement: () => scrollContainerRef.current,
    estimateSize: () => 150,
    overscan: 5,
    // A cached summary height puts the following result on top of the
    // expanded reply until ResizeObserver runs. Read the actual height on
    // group ref attachment. Keep the normal cache for all other messages.
    measureElement: (element, entry, instance) =>
      !entry && element instanceof HTMLElement && element.hasAttribute('data-step-group')
        ? element.offsetHeight
        : measureElement(element, entry, instance),
    getItemKey: (virtualIndex) => {
      const index = visibleMessageIndices[virtualIndex];
      const off = conversation$?.logOffset?.peek() ?? 0;
      // Completion replaces the locally assigned timestamp with the server's.
      // Keep the mounted message (and streaming parser) across that update.
      // A wholesale log replacement still needs fresh rows even at the same
      // indices; logRevision covers edits, reloads and branch switches.
      const revision = conversation$?.logRevision?.peek() ?? 0;
      return `${revision}:${off + index}`;
    },
  });

  // Switch ref identity on disclosure to remeasure without remounting
  // the summary button (which would drop keyboard focus).
  const measureCollapsedStep = useCallback(
    (element: HTMLDivElement | null) => virtualizer.measureElement(element),
    [virtualizer]
  );

  // Mutable refs so effects/callbacks always hold the latest virtualizer and
  // visible index mapping without stale-closure issues.
  const virtualizerRef = useRef(virtualizer);
  const visibleMessageIndicesRef = useRef(visibleMessageIndices);
  const userRunsRef = useRef(userRuns);
  virtualizerRef.current = virtualizer;
  const isGenerating = use$(() => conversation$?.isGenerating.get() ?? false);
  const fileChanges = useTurnFileChanges(
    conversationId,
    serverId,
    !isReadOnly && isConnected && !serverNotFound,
    isGenerating ? 'working' : `idle:${visibleMessageIndices.length}`
  );
  const fileChangesRow = (changes: TurnFileChanges | undefined) =>
    changes && (
      <TurnFileChangesRow
        key={changes.turn}
        changes={changes}
        conversationId={conversationId}
        serverId={serverId}
        disabled={isGenerating}
        onRestored={fileChanges.reload}
      />
    );
  visibleMessageIndicesRef.current = visibleMessageIndices;
  userRunsRef.current = userRuns;
  const readingAnchor = useReadingAnchor(
    virtualizerRef,
    conversationId,
    () => conversation$?.isGenerating.peek() ?? false
  );

  // The rows of a replaced log are in the document: put back the message the reader
  // was at (remembered below, in the observer that sees the replacement first).
  useLayoutEffect(() => {
    readingAnchor.afterReplace((message) =>
      visibleMessageIndicesRef.current.indexOf(message - (conversation$?.logOffset.peek() ?? 0))
    );
  }, [conversation$, logRevisionValue, readingAnchor]);

  // Pending rAF handle for scroll-to-bottom — cancelled before re-scheduling so
  // a burst of log updates queues at most one scroll per animation frame.
  const scrollRAFRef = useRef<number | null>(null);

  // A replaced log (e.g. the whole history after a reconnect) mounts new rows, and
  // measuring them moves the view before the queued frame follows it to the end.
  // onScroll must not take that for the reader leaving the end.
  const followedRevisionRef = useRef(0);
  const followsReplacedLogRef = useRef(false);
  // The reader's own scroll in that time still counts, so their input ends the wait.
  const heedReaderScroll = () => {
    followsReplacedLogRef.current = false;
  };

  // Clicking a message leaves the focus on the page's body, so a key that scrolls the
  // chat never reaches the scroll container. Listen on the window instead, but not to
  // keys typed into the composer: those don't scroll the chat.
  useEffect(() => {
    const handleScrollKey = (e: KeyboardEvent) => {
      if (!isActivePane()) return;
      const scrollsUp =
        ['PageUp', 'ArrowUp', 'Home'].includes(e.key) || (e.key === ' ' && e.shiftKey);
      const target = e.target;
      const typing =
        target instanceof HTMLInputElement ||
        target instanceof HTMLTextAreaElement ||
        (target instanceof HTMLElement && target.isContentEditable);
      if (scrollsUp && !typing) followsReplacedLogRef.current = false;
    };
    window.addEventListener('keydown', handleScrollKey);
    return () => window.removeEventListener('keydown', handleScrollKey);
  }, [isActivePane]);

  // Monotonically-increasing counter: each scrollToBottom call increments it.
  // The inner rAF checks that its captured gen still matches before clearing
  // isAutoScrolling$, so an older cycle cannot kill a newer one mid-flight.
  const scrollGenRef = useRef(0);
  // Bumped by each minimap jump so in-flight bottom-scroll frames can stand down.
  const jumpGenRef = useRef(0);

  // Observable for if the conversation is auto-scrolling
  const isAutoScrolling$ = useObservable(false);

  // Observable for if the user scrolled during generation
  const autoScrollAborted$ = useObservable(false);

  // Observable for if the user is scrolled away from the bottom
  // (used to show the scroll-to-bottom button)
  const isScrolledUp$ = useObservable(false);

  // The composer floats over the bottom of the message list and grows with a
  // long draft (the textarea alone reaches 400px). Publish its measured height
  // on the pane as --composer-height so the bottom spacer and scroll-to-bottom
  // button clear it; a fixed spacer let a tall composer cover the last
  // messages with no way to scroll them into view (gptme-cloud#1474).
  // Written straight to the DOM, so typing does not re-render the message list.
  const composerObserverRef = useRef<ResizeObserver | null>(null);
  // Running total of scrollTop moves caused by composer resizes. Sending a long
  // draft shrinks the composer and spacer, which lowers scrollTop; scrollToBottom
  // subtracts this so it does not read that move as the user scrolling up.
  const composerScrollShiftRef = useRef(0);
  const composerRef = useCallback(
    (el: HTMLDivElement | null) => {
      composerObserverRef.current?.disconnect();
      composerObserverRef.current = null;
      if (!el || typeof ResizeObserver === 'undefined') return;
      let viewportHeight = scrollContainerRef.current?.clientHeight;
      const observer = new ResizeObserver((entries) => {
        const pane = paneRef.current;
        if (!pane) return;
        const container = scrollContainerRef.current;
        // Measure before the spacer changes: a reader at the bottom stays at
        // the bottom, so the newest message rises above the grown composer.
        const scrollTopBefore = container?.scrollTop ?? 0;
        const viewportResized =
          entries.some((entry) => entry.target === container) &&
          container?.clientHeight !== viewportHeight;
        if (viewportResized) viewportHeight = container?.clientHeight;
        const wasAtBottom =
          (viewportResized && !autoScrollAborted$.peek()) ||
          (!!container && container.scrollHeight - scrollTopBefore - container.clientHeight <= 1);
        pane.style.setProperty('--composer-height', `${el.offsetHeight}px`);
        if (container) {
          if (wasAtBottom) {
            container.scrollTop = container.scrollHeight - container.clientHeight;
          }
          // Reading scrollTop here also catches the browser clamping it when
          // a shrinking spacer pulls the bottom up past the viewport.
          composerScrollShiftRef.current += container.scrollTop - scrollTopBefore;
        }
      });
      observer.observe(el);
      // A phone's keyboard takes half the height and leaves scrollTop alone, which
      // would put the newest message or the approval card behind the composer.
      const viewport = scrollContainerRef.current;
      if (viewport) observer.observe(viewport);
      composerObserverRef.current = observer;
    },
    [autoScrollAborted$, paneRef, scrollContainerRef]
  );

  // Re-arm auto-scroll when a generation starts or ends, but only for a reader
  // at the tail or one who just sent a message. Each agent step starts a new
  // generation; re-arming unconditionally pulled a reader who had scrolled up
  // (or jumped to an earlier turn) back to the bottom on every step. Measure
  // the viewport rather than infer the reader's position from UI state.
  useObserveEffect(conversation$?.isGenerating, () => {
    const log = conversation$?.data.log.peek();
    const justSent = log?.[log.length - 1]?.role === 'user';
    const el = scrollContainerRef.current;
    const atBottom = !el || Math.abs(el.scrollHeight - (el.scrollTop + el.clientHeight)) <= 1;
    if (justSent || atBottom) autoScrollAborted$.set(false);
  });

  const scrollToBottom = useCallback(() => {
    const count = visibleMessageIndicesRef.current.length;
    if (count <= 0) return;
    readingAnchor.release();
    isAutoScrolling$.set(true);
    // Capture a generation token so the inner rAF only clears isAutoScrolling$
    // when no newer scrollToBottom call has started.  Without this, overlapping
    // rAF chains (e.g. a log update fires while executingTool$ is also
    // transitioning) let an older cycle unconditionally clear the flag before
    // the newest cycle reaches the true bottom, causing onScroll to classify
    // the ongoing programmatic scroll as manual and abort auto-scroll.
    const gen = ++scrollGenRef.current;
    const jumpGen = jumpGenRef.current;
    // Snapshot position before programmatic scroll.  scrollToEnd only moves the
    // viewport downward (to the end of the list); if scrollTop drops below this value
    // in the first rAF, the user dragged the viewport up while isAutoScrolling$
    // blocked onScroll — honour their position instead of snapping to the bottom.
    const scrollTopSnapshot = scrollContainerRef.current?.scrollTop ?? 0;
    // Composer resizes move scrollTop without the user (gptme-cloud#1474);
    // discount those moves when comparing against the snapshot.
    const composerShiftAtSnapshot = composerScrollShiftRef.current;
    // scrollToEnd ensures the last virtual item is rendered before measuring.
    // Not scrollToIndex(count - 1): the virtualizer re-aims an index scroll for
    // a few frames, and once a new row arrives in that time the index is no
    // longer the last one. It then moves up to that row's end, short of the
    // bottom spacer, and the check below takes it for the user scrolling up.
    virtualizerRef.current.scrollToEnd();
    // A second rAF scrolls the container to its true bottom so elements below
    // the virtual list (InlineToolExecution card, completion badge, bottom pad)
    // are also in view.  isAutoScrolling$ stays true across both frames so the
    // onScroll handler does not mistake the intermediate position for a manual
    // scroll and abort auto-scroll.
    requestAnimationFrame(() => {
      // A minimap jump after this frame was queued wins: do not snap to the
      // bottom over it, even when the tail grew past the snapshot.
      if (jumpGenRef.current !== jumpGen) {
        if (scrollGenRef.current === gen) isAutoScrolling$.set(false);
        return;
      }
      const container = scrollContainerRef.current;
      const pinnedTop = container ? container.scrollHeight - container.clientHeight : 0;
      if (container) {
        // If scrollTop regressed below where we started, the user scrolled up
        // during the isAutoScrolling$ lock window.  Abort without snapping.
        const composerShift = composerScrollShiftRef.current - composerShiftAtSnapshot;
        if (container.scrollTop - composerShift < scrollTopSnapshot) {
          autoScrollAborted$.set(true);
          isScrolledUp$.set(true);
          if (scrollGenRef.current === gen) isAutoScrolling$.set(false);
          return;
        }
        container.scrollTop = pinnedTop;
      }
      // Compare against the position we assigned, not the next frame's bottom:
      // streamed content can grow the tail without the reader moving at all.
      const composerShiftAtPin = composerScrollShiftRef.current;
      requestAnimationFrame(() => {
        if (scrollGenRef.current === gen) {
          // onScroll exits early during the lock. Detect backward movement here,
          // discounting composer shifts and browser clamping if content shrank.
          const c = scrollContainerRef.current;
          const composerShift = composerScrollShiftRef.current - composerShiftAtPin;
          if (
            c &&
            c.scrollTop < Math.min(pinnedTop + composerShift, c.scrollHeight - c.clientHeight) - 1
          ) {
            autoScrollAborted$.set(true);
            isScrolledUp$.set(true);
          }
          isAutoScrolling$.set(false);
        }
      });
    });
  }, [autoScrollAborted$, isAutoScrolling$, isScrolledUp$, readingAnchor, scrollContainerRef]);

  // Turn minimap: one tick per user row. Roles of rendered rows do not change
  // while streaming, so ticks only recompute when the row list does.
  const minimapTicks = useMemo(
    () =>
      deriveTurnTicks(
        visibleMessageIndices,
        (index) => conversation$?.data.log[index]?.peek()?.role === 'user'
      ),
    [conversation$, visibleMessageIndices]
  );
  const getMinimapPreview = useCallback(
    (tick: TurnTick) =>
      turnPreview(
        (conversation$?.data.log.peek() ?? []) as Message[],
        userRunsRef.current.get(tick.logIndex) ?? [tick.logIndex],
        settings.showHiddenMessages
      ),
    [conversation$, settings.showHiddenMessages]
  );
  const jumpToTurn = useCallback(
    (tick: TurnTick) => {
      // A streamed update may have queued a bottom-scroll frame a moment ago.
      // Cancel it before jumping: its callback would run after this call,
      // snapshot the jumped position and scroll straight back to the tail.
      if (scrollRAFRef.current !== null) {
        cancelAnimationFrame(scrollRAFRef.current);
        scrollRAFRef.current = null;
      }
      jumpGenRef.current++;
      readingAnchor.release();
      // Abort synchronously so no log update between the jump and its settle
      // frame can schedule another scroll to the tail.
      autoScrollAborted$.set(true);
      virtualizerRef.current.scrollToIndex(tick.virtualIndex, { align: 'start' });
      // Settle the scroll flags from where the jump landed, as onScroll does. A
      // jump that lands at the tail (or does not move) must not leave streaming
      // auto-scroll aborted or the scroll-to-bottom button showing.
      requestAnimationFrame(() => {
        const el = scrollContainerRef.current;
        if (!el) return;
        const atBottom = Math.abs(el.scrollHeight - (el.scrollTop + el.clientHeight)) <= 1;
        autoScrollAborted$.set(!atBottom);
        isScrolledUp$.set(!atBottom);
      });
    },
    [autoScrollAborted$, isScrolledUp$, readingAnchor, scrollContainerRef]
  );

  // Auto-scroll when the conversation is updated (e.g., streaming response).
  // Cancel any pending rAF before scheduling a new one so rapid log updates
  // (one per streaming token) collapse to at most one scroll per animation frame
  // instead of queuing hundreds of layout-forcing scrollHeight reads.
  useObserveEffect(conversation$?.data.log, () => {
    const revision = conversation$?.logRevision.peek() ?? 0;
    const replaced = revision !== followedRevisionRef.current;
    followedRevisionRef.current = revision;
    if (replaced) readingAnchor.beforeReplace(autoScrollAborted$.peek());
    if (!autoScrollAborted$.get()) {
      if (scrollRAFRef.current !== null) {
        cancelAnimationFrame(scrollRAFRef.current);
      } else {
        // A minimap jump may have cancelled the frame that would have cleared this.
        followsReplacedLogRef.current = false;
      }
      if (replaced) followsReplacedLogRef.current = true;
      scrollRAFRef.current = requestAnimationFrame(() => {
        scrollRAFRef.current = null;
        followsReplacedLogRef.current = false;
        // Re-check inside the frame: a manual scroll or a minimap jump can land
        // between scheduling and this callback, and without the recheck the
        // queued scrollToBottom would override it.
        if (autoScrollAborted$.get()) return;
        scrollToBottom();
      });
    }
  });

  // When the executing-tool card appears or disappears its height is added to /
  // removed from the scroll container outside the virtualizer.  Fire an explicit
  // scroll-to-bottom on those transitions so the card stays in view and the
  // onScroll handler does not abort auto-scroll from a stale intermediate position.
  // Re-check autoScrollAborted$ inside the rAF (not just when scheduling it): a
  // manual scroll can land in the gap between scheduling and the frame firing,
  // and without the recheck the queued scrollToBottom would override it.
  useObserveEffect(conversation$?.executingTool, () => {
    if (!autoScrollAborted$.get()) {
      requestAnimationFrame(() => {
        if (!autoScrollAborted$.get()) {
          scrollToBottom();
        }
      });
    }
  });
  // The executing card appears only after a show delay, so follow it again then.
  const followToolCard = useCallback(() => {
    if (autoScrollAborted$.peek()) return;
    requestAnimationFrame(() => {
      if (!autoScrollAborted$.peek()) scrollToBottom();
    });
  }, [autoScrollAborted$, scrollToBottom]);

  // The approval card also renders below the list. It can mount after the last log
  // update was followed, and nothing else would bring its buttons into view.
  useObserveEffect(conversation$?.pendingTool, () => followToolCard());

  // Scroll to bottom when switching conversations so the latest response is visible
  useEffect(() => {
    requestAnimationFrame(scrollToBottom);
  }, [conversationId, scrollToBottom]);

  const handleSendMessage = (message: string, options?: ChatOptions): Promise<void> => {
    return sendMessage({ message, options });
  };

  const handleLoadOlderMessages = useCallback(async () => {
    const container = scrollContainerRef.current;
    if (!container) {
      await loadOlderMessages();
      return;
    }

    const previousScrollHeight = container.scrollHeight;
    const previousScrollTop = container.scrollTop;
    autoScrollAborted$.set(true);
    isScrolledUp$.set(true);

    await loadOlderMessages();

    requestAnimationFrame(() => {
      container.scrollTop = previousScrollTop + (container.scrollHeight - previousScrollHeight);
    });
  }, [autoScrollAborted$, isScrolledUp$, loadOlderMessages]);

  const searchHighlightRAFRef = useRef<number | null>(null);

  const clearSearchHighlights = useCallback(() => {
    if (searchHighlightRAFRef.current !== null) {
      cancelAnimationFrame(searchHighlightRAFRef.current);
      searchHighlightRAFRef.current = null;
    }
    clearMarkedText(scrollContainerRef);
    scrollContainerRef.current
      ?.querySelectorAll<HTMLElement>('[data-message-index]')
      .forEach((el) => {
        el.style.outline = '';
        el.style.outlineOffset = '';
      });
  }, [scrollContainerRef]);

  const isMessageHidden = useCallback(
    // `ignoreFolds`: search still matches output behind a closed fold row (the
    // jump lands on that row).
    (idx: number, ignoreFolds = false) => {
      // idx is a LOCAL index (array position in the current log window).
      const messages = conversation$.data.log.get();
      const msg = messages?.[idx];
      if (!msg) return false;

      const firstNonSystemIndex = firstNonSystemIndex$.get();
      const isInitialSystem =
        msg.role === 'system' && (firstNonSystemIndex === -1 || idx < firstNonSystemIndex);
      if (isInitialSystem && !showInitialSystem$.get()) return true;
      if (msg.hide && !showHiddenMessages$.get()) return true;

      // stepRoles$ is keyed by ABSOLUTE index.
      const logOffset = conversation$?.logOffset?.get() ?? 0;
      const stepRole = stepRoles$[logOffset + idx].get();
      if (
        (stepRole?.type === 'group-start' ||
          stepRole?.type === 'grouped' ||
          stepRole?.type === 'tool-result') &&
        !expandedGroups$.get().has(stepRole.groupId)
      ) {
        return true;
      }

      return !ignoreFolds && toolFoldView.dropped.has(idx);
    },
    [
      toolFoldView,
      conversation$,
      expandedGroups$,
      firstNonSystemIndex$,
      showHiddenMessages$,
      showInitialSystem$,
      stepRoles$,
    ]
  );

  // Search helpers: imperative DOM highlight + scroll, avoids re-rendering all messages.
  // With virtualization the target element may not be in the DOM yet, so we first
  // scroll the virtualizer to bring it into the rendered range, then query + highlight.
  const highlightSearchMatch = useCallback(
    (msgIndex: number) => {
      clearSearchHighlights();
      const logOff = conversation$?.logOffset?.get() ?? 0;
      let localIndex = msgIndex - logOff;
      for (const [head, run] of userRunsRef.current) {
        if (run.includes(localIndex)) localIndex = head;
      }
      // A message inside a closed fold is found at the row standing in for it.
      localIndex = foldStandIn(toolFoldsRef.current.folds, toolFoldsRef.current.view, localIndex);
      const virtualIndex = visibleMessageIndicesRef.current.indexOf(localIndex);
      if (virtualIndex === -1) return;
      const rowIndex = logOff + localIndex;

      readingAnchor.release();
      virtualizerRef.current.scrollToIndex(virtualIndex, { align: 'center' });

      // Variable-height rendering can take more than a fixed number of frames.
      // Retry for a short bounded window until the target row mounts.
      let attemptsRemaining = 10;
      const applyHighlight = () => {
        const el = scrollContainerRef.current?.querySelector<HTMLElement>(
          `[data-message-index="${rowIndex}"]`
        );
        if (el) {
          el.style.outline = '2px solid rgba(234,179,8,0.6)';
          el.style.outlineOffset = '-2px';
          markText(scrollContainerRef, el, searchQuery$.peek());
          searchHighlightRAFRef.current = null;
          return;
        }
        attemptsRemaining--;
        searchHighlightRAFRef.current =
          attemptsRemaining > 0 ? requestAnimationFrame(applyHighlight) : null;
      };
      searchHighlightRAFRef.current = requestAnimationFrame(applyHighlight);
    },
    [clearSearchHighlights, conversation$, readingAnchor, searchQuery$]
  );

  // The target may be virtualized out of the DOM. Reuse the search jump's
  // absolute-index handling and bounded wait for the row to mount.
  useEffect(() => {
    const jump = (event: Event) => {
      const { detail } = event as CustomEvent<{ conversationId: string; messageIndex: number }>;
      if (detail?.conversationId !== conversationId) return;
      if (scrollRAFRef.current !== null) {
        cancelAnimationFrame(scrollRAFRef.current);
        scrollRAFRef.current = null;
      }
      jumpGenRef.current++;
      autoScrollAborted$.set(true);
      highlightSearchMatch(detail.messageIndex);
      requestAnimationFrame(() => {
        const el = scrollContainerRef.current;
        if (!el) return;
        const atBottom = Math.abs(el.scrollHeight - (el.scrollTop + el.clientHeight)) <= 1;
        autoScrollAborted$.set(!atBottom);
        isScrolledUp$.set(!atBottom);
      });
    };
    window.addEventListener('gptme:jump-to-message', jump);
    return () => window.removeEventListener('gptme:jump-to-message', jump);
  }, [conversationId, highlightSearchMatch, autoScrollAborted$, isScrolledUp$]);

  const computeSearchMatches = useCallback(
    (query: string): number[] => {
      if (!query.trim()) return [];
      const q = query.toLowerCase();
      const messages = conversation$.data.log.get();
      if (!messages) return [];
      // Read logOffset inside the callback so it's always fresh.
      const logOffset = conversation$?.logOffset?.get() ?? 0;
      return messages
        .map((msg, i) => {
          const content = typeof msg.content === 'string' ? msg.content.toLowerCase() : '';
          // Return ABSOLUTE index so highlightSearchMatch finds the right data-message-index.
          return !isMessageHidden(i, true) && content.includes(q) ? logOffset + i : -1;
        })
        .filter((i) => i >= 0);
    },
    [conversation$, isMessageHidden]
  );

  const resetSearchState = useCallback(() => {
    searchOpenedByHitRef.current = false;
    searchVisible$.set(false);
    searchQuery$.set('');
    searchMatchIndices$.set([]);
    searchCurrentMatch$.set(0);
    clearSearchHighlights();
  }, [
    clearSearchHighlights,
    searchCurrentMatch$,
    searchMatchIndices$,
    searchQuery$,
    searchVisible$,
  ]);

  const handleSearchQueryChange = useCallback(
    (query: string) => {
      searchQuery$.set(query);
      const matches = computeSearchMatches(query);
      searchMatchIndices$.set(matches);
      searchCurrentMatch$.set(0);
      if (matches.length > 0) highlightSearchMatch(matches[0]);
      else clearSearchHighlights();
    },
    [
      clearSearchHighlights,
      searchQuery$,
      searchMatchIndices$,
      searchCurrentMatch$,
      computeSearchMatches,
      highlightSearchMatch,
    ]
  );

  const handleSearchNext = useCallback(() => {
    const matches = searchMatchIndices$.get();
    if (!matches.length) return;
    const next = (searchCurrentMatch$.get() + 1) % matches.length;
    searchCurrentMatch$.set(next);
    highlightSearchMatch(matches[next]);
  }, [searchMatchIndices$, searchCurrentMatch$, highlightSearchMatch]);

  const handleSearchPrev = useCallback(() => {
    const matches = searchMatchIndices$.get();
    if (!matches.length) return;
    const prev = (searchCurrentMatch$.get() - 1 + matches.length) % matches.length;
    searchCurrentMatch$.set(prev);
    highlightSearchMatch(matches[prev]);
  }, [searchMatchIndices$, searchCurrentMatch$, highlightSearchMatch]);

  const handleSearchClose = useCallback(() => {
    resetSearchState();
  }, [resetSearchState]);

  useEffect(() => {
    resetSearchState();
    return () => clearMarkedText(scrollContainerRef);
  }, [conversationId, resetSearchState, scrollContainerRef]);

  useOpenAtMessage({
    conversationId,
    branch: currentBranchValue,
    showMain: () => switchBranch('main'),
    messageCount,
    logOffset: logOffsetValue,
    loadOlder: loadOlderMessages,
    loadNewer: () => serverClient.resyncLogAfterReconnect(conversationId),
    open: ({ messageIndex, query }) => {
      // The steps of a turn are folded into one row: open the one that holds it.
      const role = stepRoles$[messageIndex].peek();
      if (role && role.type !== 'response' && !expandedGroups$.peek().has(role.groupId)) {
        expandedGroups$.set(new Set([...expandedGroups$.peek(), role.groupId]));
      }
      const matches = computeSearchMatches(query);
      searchOpenedByHitRef.current = true;
      searchVisible$.set(true);
      searchQuery$.set(query);
      searchMatchIndices$.set(matches);
      searchCurrentMatch$.set(Math.max(0, matches.indexOf(messageIndex)));
      requestAnimationFrame(() => {
        // Expanding the turn creates inline call/run folds on the next render.
        // Reveal each fold covering the hit before measuring its target row.
        const { folds, scope } = toolFoldsRef.current;
        const localIndex = messageIndex - (conversation$?.logOffset?.peek() ?? 0);
        setFoldChoiceState((prev) => {
          const choices = new Map(prev.scope === scope ? prev.choices : []);
          for (const fold of folds) {
            if (fold.indices.includes(localIndex)) choices.set(fold.key, true);
          }
          return { scope, choices };
        });
        requestAnimationFrame(() =>
          window.dispatchEvent(
            new CustomEvent('gptme:jump-to-message', { detail: { conversationId, messageIndex } })
          )
        );
      });
    },
  });

  // Handle tool confirmation
  const handleConfirmTool = async () => {
    await confirmTool('confirm');
  };

  const handleEditTool = async (content: string) => {
    await confirmTool('edit', { content });
  };

  const handleSkipTool = async () => {
    await confirmTool('skip');
  };

  const handleAutoConfirmTool = async (count: number) => {
    await confirmTool('auto', { count });
  };

  // Session-wide approval is saved server-side per conversation (gptme/gptme#5695),
  // so it survives turns, reconnects and restarts and never leaks to another chat.
  const approvalPolicy = use$(
    () => conversation$?.chatConfig.get()?.chat?.approval_policy ?? 'ask'
  );
  const [policyUpdating, setPolicyUpdating] = useState(false);

  const handleAcceptSession = async () => {
    await serverClient.setApprovalPolicy(conversationId, 'session');
    await confirmTool('confirm', { decision: 'accept_session' });
  };

  const handleRevokeSession = async () => {
    setPolicyUpdating(true);
    try {
      await serverClient.setApprovalPolicy(conversationId, 'ask');
    } catch (error) {
      console.error('Error revoking session tool approval:', error);
    } finally {
      setPolicyUpdating(false);
    }
  };

  const handleScrollToBottom = () => {
    const count = visibleMessageIndicesRef.current.length;
    if (count > 0) {
      // The keyboard presses this button too, and that alone doesn't end the hold.
      readingAnchor.release();
      isAutoScrolling$.set(true);
      virtualizerRef.current.scrollToEnd({ behavior: 'smooth' });
      const container = scrollContainerRef.current;
      if (container) {
        container.addEventListener('scrollend', () => isAutoScrolling$.set(false), {
          once: true,
        });
      }
    }
    autoScrollAborted$.set(false);
    isScrolledUp$.set(false);
  };

  const handleForkMessage = async (index: number) => {
    const forkedConversationId = await forkConversation(index);
    if (!forkedConversationId) return;

    await queryClient.invalidateQueries({
      predicate: (query) => {
        const key = query.queryKey[0];
        return typeof key === 'string' && key.startsWith('conversation');
      },
    });

    const params = new URLSearchParams(window.location.search);
    params.delete('split');
    if (serverId) {
      params.set('server', serverId);
    } else {
      params.delete('server');
    }
    navigate(chatRoute(forkedConversationId, params.toString()));
  };

  // Every message row gets these as props. This view re-renders on each scroll
  // step and row measurement, so new functions would re-render every row.
  const messageActions = useStableActions(
    {
      onRetry: (message: Message) => retryMessage(message, pickedModelRef.current),
      onEdit: editMessage,
      onDelete: deleteMessage,
      onRerun: rerunFromMessage,
      onRegenerate: regenerateMessage,
      onFork: handleForkMessage,
    },
    [conversationId, serverClient]
  );

  // Only surface the event-stream banner for a genuine problem: an established
  // stream that dropped ('reconnecting') or a genuine failure with retries
  // exhausted ('disconnected'). The initial 'idle' and in-progress 'connecting'
  // states show nothing, so opening a conversation no longer flashes the banner
  // during the normal idle → connecting → connected handshake.
  const showConnectionBanner =
    !isReadOnly &&
    !signInEnded &&
    (connectionStatus === 'reconnecting' || connectionStatus === 'disconnected');

  // Top-of-view banner when the API server itself is unreachable (not in intentional demo mode).
  // This is distinct from the SSE-level reconnect banner above which fires after a successful
  // connection drops mid-session. This fires on load when the server was never reachable.
  // Only once the server is genuinely unreachable — not during the initial probe or a
  // client swap (token refresh), which used to flash this banner on every load.
  // A host such as gptme.ai drops the entry of a sleeping instance and shows its own
  // notice with a wake button. Only the local preset is left then. With another server
  // as the fallback the banner stays: the chat would silently use the wrong server.
  const hostHandlesConnection =
    hideLocalConnectionHelp && isDefaultLocalServerUrl(serverClient.baseUrl);
  const showServerDisconnectedBanner =
    (serverNotFound || serverConnectionStatus === 'disconnected') &&
    !hostHandlesConnection &&
    !(signInEnded && !isReadOnly) &&
    !isDemoMode();
  const cloudInstance = useCloudInstance(
    serverClient,
    showServerDisconnectedBanner && !serverNotFound
      ? 'unreachable'
      : showConnectionBanner
        ? connectionStatus
        : null
  );

  // Classify failure reason to give actionable guidance (mirrors WelcomeView logic).
  const disconnectedDesc = (() => {
    if (!lastConnectionResult || lastConnectionResult.ok) return null;
    const { reason, url, blocker, message } = lastConnectionResult;
    // Both carry a message that names what the probe could and could not tell.
    if (blocker === 'insecure_content' || blocker === 'cross_origin') return message;
    if (reason === 'cors') {
      return isLikelyChromeCorsPna(url)
        ? 'Chrome blocked this connection (Local Network Access). Allow the permission prompt, then retry.'
        : `The server rejected cross-origin requests from this page. Restart it with --cors-origin='${window.location.origin}' to allow this page.`;
    }
    if (reason === 'network')
      return 'Cannot reach the server — check that it is running and the URL is correct.';
    if (reason === 'timeout')
      return 'Connection timed out. The server may be starting up — retry in a moment.';
    return null;
  })();

  const handleRetryConnection = async () => {
    setIsRetryingConnection(true);
    try {
      if (serverId) {
        // Retry the conversation's specific server, not the primary.
        await serverClient.checkConnection();
      } else {
        await connect();
      }
    } catch {
      // connect()/checkConnection() shows toast on failure; swallow to avoid double-toast
    } finally {
      setIsRetryingConnection(false);
    }
  };

  // Live countdown timer — decrements every second while reconnecting
  const [reconnectRetrySeconds, setReconnectRetrySeconds] = useState<number | null>(null);
  useEffect(() => {
    if (connectionStatus !== 'reconnecting' || !reconnectRetryInMs) {
      setReconnectRetrySeconds(null);
      return;
    }
    // Compute remaining seconds from the retry interval
    const computeRemaining = () => {
      if (!conversation$?.reconnectRetryStartedAt?.get()) return null;
      const elapsed = Date.now() - conversation$.reconnectRetryStartedAt.get()!;
      const remaining = Math.max(0, reconnectRetryInMs! - elapsed);
      return Math.ceil(remaining / 1000);
    };
    setReconnectRetrySeconds(computeRemaining());
    const interval = setInterval(() => {
      const remaining = computeRemaining();
      if (remaining !== null && remaining <= 0) {
        setReconnectRetrySeconds(null);
        clearInterval(interval);
      } else {
        setReconnectRetrySeconds(remaining);
      }
    }, 250); // update 4×/s for smooth countdown
    return () => clearInterval(interval);
  }, [connectionStatus, reconnectRetryInMs, conversation$]);

  const isScrolledUp = use$(isScrolledUp$);

  if (!conversation$) {
    return (
      <div className="flex h-full items-center justify-center">
        <div className="text-muted-foreground">Loading conversation...</div>
      </div>
    );
  }

  if (loadError && messageCount === 0) {
    return (
      <ConversationLoadError
        error={loadError}
        signInEnded={signInEnded && !isReadOnly}
        cloudInstance={cloudInstance}
        onRetry={retryLoad}
        onNewChat={() => navigate(appRoute('/chat'))}
      />
    );
  }

  return (
    <main
      ref={attachPane}
      data-conversation-pane
      className="relative flex h-full flex-col"
      onFocus={activatePane}
      onPointerDown={activatePane}
    >
      <Memo>
        {() =>
          searchVisible$.get() ? (
            <MessageSearchBar
              query={searchQuery$.get()}
              matchCount={searchMatchIndices$.get().length}
              currentMatch={searchCurrentMatch$.get() + 1}
              onQueryChange={handleSearchQueryChange}
              onNext={handleSearchNext}
              onPrev={handleSearchPrev}
              onClose={handleSearchClose}
              autoFocus={!searchOpenedByHitRef.current}
            />
          ) : null
        }
      </Memo>

      {showServerDisconnectedBanner && !cloudInstance.state && (
        <div className="flex shrink-0 items-center gap-3 border-b border-amber-500/30 bg-amber-500/10 px-4 py-2 text-sm">
          <WifiOff className="h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400" />
          <span className="min-w-0 flex-1 text-amber-800 dark:text-amber-200">
            <span className="font-medium">Server not connected</span>
            {serverNotFound
              ? ' — the server for this conversation is no longer registered. Add it again in settings to reconnect.'
              : disconnectedDesc
                ? ` — ${disconnectedDesc}`
                : ' — browsing demo data. Connect a server to start a real conversation.'}
          </span>
          {!serverNotFound && (
            <Button
              type="button"
              variant="ghost"
              size="sm"
              className="h-7 shrink-0 gap-1.5 text-xs text-amber-700 hover:bg-amber-500/20 hover:text-amber-900 dark:text-amber-300 dark:hover:text-amber-100"
              onClick={() => void handleRetryConnection()}
              disabled={isRetryingConnection}
            >
              <RefreshCw className={`h-3.5 w-3.5 ${isRetryingConnection ? 'animate-spin' : ''}`} />
              {isRetryingConnection ? 'Retrying…' : 'Retry'}
            </Button>
          )}
        </div>
      )}

      <ConversationMinimap
        ticks={minimapTicks}
        getPreview={getMinimapPreview}
        onJump={jumpToTurn}
      />

      <div
        className="flex-1 overflow-y-auto"
        data-testid="message-scroll-viewport"
        ref={scrollContainerRef}
        onWheel={(e) => {
          if (e.deltaY < 0) heedReaderScroll();
        }}
        onTouchMove={heedReaderScroll}
        onPointerDown={heedReaderScroll}
        onScroll={() => {
          if (!scrollContainerRef.current || isAutoScrolling$.get()) return;
          if (scrollRAFRef.current !== null && followsReplacedLogRef.current) return;
          const isBottom =
            Math.abs(
              scrollContainerRef.current.scrollHeight -
                (scrollContainerRef.current.scrollTop + scrollContainerRef.current.clientHeight)
            ) <= 1;
          if (isBottom) {
            autoScrollAborted$.set(false);
            isScrolledUp$.set(false);
          } else {
            autoScrollAborted$.set(true);
            isScrolledUp$.set(true);
          }
        }}
      >
        <Memo>
          {() => {
            const index = lastModelIndex$.get();
            const metadata = index >= 0 ? conversation$.data.log[index].metadata.get() : undefined;
            const activeModel = metadata?.model;
            const activeResolvedModel = metadata?.resolved_model;
            return (
              <OpenConversationPathButton
                logdir={conversation$.data.logdir.get()}
                baseUrl={connectionConfig.baseUrl}
                activeModel={activeModel}
                activeResolvedModel={activeResolvedModel}
              />
            );
          }}
        </Memo>

        {hasMoreBefore && (
          <div className="flex justify-center py-2">
            <Button
              variant="outline"
              size="sm"
              onClick={() => void handleLoadOlderMessages()}
              disabled={isLoadingOlderMessages}
              className="gap-1 text-xs text-muted-foreground"
            >
              <ChevronUp className={`h-3 w-3 ${isLoadingOlderMessages ? 'animate-pulse' : ''}`} />
              {isLoadingOlderMessages ? 'Loading older messages' : 'Load older messages'}
            </Button>
          </div>
        )}

        {/* Virtual message list — only visible rows are in the DOM.
            The outer div establishes the total scroll height; each item is
            absolutely positioned via transform so the container never reflows. */}
        <div
          ref={readingAnchor.listRef}
          style={{
            height: `${virtualizer.getTotalSize()}px`,
            width: '100%',
            position: 'relative',
          }}
        >
          {virtualizer.getVirtualItems().map((virtualItem) => {
            const index = visibleMessageIndices[virtualItem.index];
            // Guard against count/log getting briefly out of sync.
            // Indexing an observable array always returns a proxy: check the value.
            const msg$ = conversation$?.data.log[index];
            if (!msg$?.peek()) return null;

            // absoluteIndex is the position in the full conversation (server-space).
            // All server-bound operations and index-keyed maps use absoluteIndex.
            const absoluteIndex = logOffsetValue + index;

            // Wrapper shared by every case: TanStack Virtual needs data-index on
            // the element passed to measureElement so it can track heights.
            const wrapperStyle: React.CSSProperties = {
              position: 'absolute',
              top: 0,
              transform: `translateY(${virtualItem.start}px)`,
              width: '100%',
            };

            // Get the previous and next *visible* messages for chain context
            // (skip hidden messages so they don't break chain grouping).
            let prevIdx = index - 1;
            while (prevIdx >= 0 && isMessageHidden(prevIdx)) prevIdx--;
            const previousMessage$ = prevIdx >= 0 ? conversation$.data.log[prevIdx] : undefined;

            const run = userRuns.get(index);
            const turnEndIdx = run ? run[run.length - 1] : index;
            let nextIdx = turnEndIdx + 1;
            while (conversation$.data.log[nextIdx]?.peek() && isMessageHidden(nextIdx)) nextIdx++;
            const nextMessage$ = conversation$.data.log[nextIdx]?.peek()
              ? conversation$.data.log[nextIdx]
              : undefined;

            // Saved-log neighbours, ignoring step grouping. A persisted step
            // error is collapsed into a "1 step — error" row, so nextMessage$
            // above skips it; the inline failure indicator needs the raw
            // neighbours to surface it on a reloaded prompt.
            const logLength = conversation$.data.log.peek()?.length ?? 0;
            // Locate the persisted `Error:` row after this turn, skipping any
            // leading non-error system rows (a hidden notice, say). Only that
            // row is the refusal a reloaded prompt should surface.
            let persistedErrorIdx = -1;
            for (let i = turnEndIdx + 1; i < logLength; i++) {
              const candidate = conversation$.data.log[i]?.peek();
              if (!candidate || candidate.role !== 'system') break; // answer / next turn
              if (!candidate.call_id && isSystemErrorContent(candidate.content)) {
                persistedErrorIdx = i;
                break;
              }
            }
            // Only surface the persisted error inline when the row itself is
            // hidden behind the step group. If it is visible (group expanded,
            // or grouping turned off) it already renders directly under the
            // prompt, so an inline copy would show the same error twice.
            const errorRowHidden = persistedErrorIdx >= 0 && isMessageHidden(persistedErrorIdx);
            const nextLogMessage$ =
              errorRowHidden && persistedErrorIdx >= 0
                ? conversation$.data.log[persistedErrorIdx]
                : undefined;
            // A retry that fails again appends another `Error:` system message,
            // so the message right after the first error is not necessarily the
            // reply. Hand the remaining saved log to `persistedPromptError` so
            // it can skip consecutive system errors before deciding.
            const messagesAfterNextLog$ =
              nextLogMessage$ && persistedErrorIdx + 1 < logLength
                ? observable(
                    (conversation$.data.log.peek() ?? [])
                      .slice(persistedErrorIdx + 1)
                      // Production stores each log row as an observable; test
                      // fixtures store plain messages. Resolve both shapes.
                      .map((m) =>
                        m && typeof (m as unknown as { peek?: unknown }).peek === 'function'
                          ? (m as unknown as { peek: () => Message | undefined }).peek()
                          : (m as unknown as Message)
                      )
                      .filter((m): m is Message => Boolean(m))
                  )
                : undefined;

            // stepRolesValue is read via use$() at the component level, so any
            // structural change that updates stepRoles$ triggers a re-render here.
            const stepRole = stepRolesValue[absoluteIndex];

            // If this is a group-start, render the summary bar
            // (when collapsed, replaces the message; when expanded, shown above it)
            const groupSummary =
              stepRole?.type === 'group-start' ? (
                <CollapsedStepGroup
                  // Same element collapsed and expanded, so its button keeps the focus.
                  key="step-group"
                  count={stepRole.count}
                  tools={stepRole.tools}
                  steps={stepRole.steps}
                  isExpanded={expandedGroups.has(stepRole.groupId)}
                  onToggle={() => toggleGroup(stepRole.groupId)}
                  onOpenInPanel={() => openStepInPanel(conversationId, stepRole.groupId)}
                  isSelected={
                    stepPanelVisible &&
                    selectedStepValue?.conversationId === conversationId &&
                    selectedStepValue.groupId === stepRole.groupId
                  }
                >
                  {stepRole.viewed && (
                    <ViewedImageThumbnails
                      images={stepRole.viewed}
                      conversationId={conversationId}
                      serverId={serverId}
                    />
                  )}
                </CollapsedStepGroup>
              ) : null;

            if (stepRole?.type === 'group-start' && !expandedGroups.has(stepRole.groupId)) {
              return (
                <div
                  key={virtualItem.key}
                  data-index={virtualItem.index}
                  data-step-group=""
                  ref={measureCollapsedStep}
                  style={wrapperStyle}
                >
                  <div>{groupSummary}</div>
                </div>
              );
            }

            // Fold rows for a completed call or run starting here. While one is
            // closed it stands in for the message, so only the rows render.
            const foldRows = toolFoldView.rowsAt
              .get(index)
              ?.map((fold) => (
                <ToolFoldRow
                  key={fold.key}
                  fold={fold}
                  open={toolFoldView.open.get(fold.key) ?? false}
                  onToggle={toggleFold}
                />
              ));
            if (toolFoldView.replaced.has(index)) {
              return (
                <div
                  key={virtualItem.key}
                  data-index={virtualItem.index}
                  data-step-group={groupSummary ? '' : undefined}
                  ref={virtualizer.measureElement}
                  style={wrapperStyle}
                >
                  <div data-message-index={absoluteIndex}>
                    {groupSummary}
                    {foldRows}
                  </div>
                </div>
              );
            }

            const baseUrl = connectionConfig.baseUrl.replace(/\/+$/, '');
            const agentAvatarUrl = conversation$.data.agent?.avatar?.peek()
              ? `${baseUrl}/api/v2/conversations/${encodeURIComponent(conversationId)}/agent/avatar`
              : undefined;
            const agentName = conversation$.data.agent?.name?.peek();
            const agentColor = conversation$.data.agent?.color?.peek();
            // Bare plugin tool names are recognized by matching a following
            // tool-result `call_id`. Peek (not get) so this stays a structural
            // read; the parent re-renders when the log grows. Pass the
            // serialized key, not a Set, so `memo(ChatMessage)` keeps skipping
            // unchanged rows.
            const knownCallIdsKey = followingToolCallIdsKey(
              (conversation$.data.log.peek() ?? []) as Message[],
              index + 1
            );
            // A tool result inside an expanded turn sits behind one row naming its call.
            const toolResult =
              stepRole?.type === 'tool-result' && !toolFoldView.unitResults.has(index)
                ? describeToolResult((conversation$.data.log.peek() ?? []) as Message[], index)
                : null;
            const messageProps = {
              resultTool: toolResult?.tool,
              resultSummary: toolResult?.summary,
              resultLines: toolResult?.lines,
              resultFailed: toolResult?.failed,
              resultDenied: toolResult?.denied,
              previousMessage$,
              nextMessage$,
              nextLogMessage$,
              messagesAfterNextLog$,
              knownCallIdsKey,
              conversationId,
              serverId,
              agentAvatarUrl,
              agentName,
              agentColor,
              ...(isReadOnly ? undefined : messageActions),
              messageIndex: absoluteIndex,
              hideAvatar:
                (stepRole?.type === 'group-start' && expandedGroups.has(stepRole.groupId)) ||
                stepRole?.type === 'tool-result',
              isToolResult:
                stepRole?.type === 'tool-result' ||
                (stepRole?.type === 'group-start' &&
                  stepRole.isToolOutput === true &&
                  expandedGroups.has(stepRole.groupId)),
            };

            return (
              <div
                key={virtualItem.key}
                data-index={virtualItem.index}
                data-step-group={groupSummary ? '' : undefined}
                ref={virtualizer.measureElement}
                style={wrapperStyle}
              >
                {/* data-message-index is used by search highlight and branch indicator */}
                <div data-message-index={absoluteIndex}>
                  {/* What the turn before this message changed in files */}
                  {msg$.peek()?.role === 'user' &&
                    !isCommandMessage(msg$.peek()?.content ?? '') &&
                    fileChangesRow(
                      turnBefore(fileChanges.turns, conversation$.data.log.peek(), index)
                    )}
                  {/* Show summary bar above first message when group is expanded */}
                  {groupSummary}
                  {foldRows}
                  {run ? (
                    // one message for the run; editing or deleting it would
                    // need to change several log messages, so it's not offered
                    <MergedUserMessage
                      messages$={run.map((i) => conversation$.data.log[i])}
                      runKey={run.join(',')}
                      {...messageProps}
                      onEdit={undefined}
                      onDelete={undefined}
                      messageIndex={logOffsetValue + run[run.length - 1]}
                    />
                  ) : (
                    <ChatMessage message$={msg$} {...messageProps} />
                  )}
                  {stepRole?.type === 'response' && stepRole.viewed && (
                    <ReplyImages
                      // The image arrives after the last scroll; follow it too.
                      onImageLoad={followToolCard}
                      images={stepRole.viewed}
                      message$={msg$}
                      // The last message may still turn out to be another step.
                      isUnfinished={() =>
                        !nextMessage$ &&
                        (conversation$.isGenerating.get() ||
                          !!conversation$.pendingTool.get() ||
                          !!conversation$.executingTool.get() ||
                          !!conversation$.pendingElicitation.get())
                      }
                      conversationId={conversationId}
                      serverId={serverId}
                    />
                  )}
                  {/* Branch indicator at fork points */}
                  <Memo>
                    {() => {
                      // a run ends at a fork point: it can only be the last
                      const last = run ? logOffsetValue + run[run.length - 1] : absoluteIndex;
                      const forkInfo = forkPoints$.get().get(last);
                      if (!forkInfo) return null;
                      return (
                        <div className="mx-auto max-w-3xl">
                          <div className="md:px-12">
                            <BranchIndicator forkInfo={forkInfo} onSwitchBranch={switchBranch} />
                          </div>
                        </div>
                      );
                    }}
                  </Memo>
                </div>
              </div>
            );
          })}
        </div>

        {/* What the newest turn changed in files */}
        {fileChangesRow(
          turnBefore(
            fileChanges.turns,
            conversation$?.data.log.peek() ?? [],
            conversation$?.data.log.peek()?.length ?? 0
          )
        )}

        {/* Effective approval policy, revocable at any time (also mid-generation) */}
        {approvalPolicy === 'session' && !isReadOnly && (
          <div className="mx-auto max-w-3xl px-4 md:px-12">
            <div
              className="flex items-center justify-between gap-2 rounded-md border border-amber-200 bg-amber-50 px-3 py-1.5 text-xs text-amber-800 dark:border-amber-800 dark:bg-amber-950/30 dark:text-amber-200"
              data-testid="approval-policy-indicator"
            >
              <span>Tools are auto-approved for this conversation.</span>
              <Button
                variant="outline"
                size="sm"
                className="h-6 px-2 text-xs"
                onClick={handleRevokeSession}
                disabled={policyUpdating}
              >
                Ask again
              </Button>
            </div>
          </div>
        )}

        {/* Inline Tool Confirmation */}
        <InlineToolConfirmation
          pendingTool$={conversation$?.pendingTool}
          executingTool$={conversation$?.executingTool}
          onConfirm={handleConfirmTool}
          onEdit={handleEditTool}
          onSkip={handleSkipTool}
          onAuto={handleAutoConfirmTool}
          onAcceptSession={isReadOnly ? undefined : handleAcceptSession}
          isActivePane={isActivePane}
        />

        {/* Agent question (elicit tool): text, choice, form, ... */}
        {!isReadOnly && (
          <InlineElicitation
            pendingElicitation$={conversation$?.pendingElicitation}
            onRespond={respondToElicitation}
            isActivePane={isActivePane}
            submitting={elicitationSubmitting}
          />
        )}

        {/* Inline Tool Execution: one card for the turn's tools, finished ones included */}
        <InlineToolExecution
          key={conversationId}
          executingTool$={conversation$?.executingTool}
          lastCompletedTool$={conversation$?.lastCompletedTool}
          turnOpen$={toolTurnOpen$}
          onShown={followToolCard}
        />

        {/* Reserve room for the floating composer: never less than the old
            fixed 10rem, and as tall as the composer once a long draft grows it. */}
        <div
          data-testid="composer-spacer"
          aria-hidden="true"
          style={{ height: 'max(10rem, var(--composer-height, 0px))' }}
        />
      </div>

      {/* Scroll-to-bottom button — appears when user scrolls up from bottom */}
      {isScrolledUp && (
        <button
          onClick={handleScrollToBottom}
          style={{ bottom: 'calc(max(10rem, var(--composer-height, 0px)) + 1rem)' }}
          className="absolute right-6 z-10 flex h-8 w-8 items-center justify-center rounded-full border border-border/50 bg-background/90 text-muted-foreground shadow-md transition-colors hover:bg-accent hover:text-accent-foreground"
          aria-label="Scroll to bottom"
        >
          <ArrowDown className="h-4 w-4" />
        </button>
      )}

      <div
        ref={composerRef}
        data-testid="floating-composer"
        className="absolute bottom-0 left-0 right-0 z-10 bg-gradient-to-t from-background via-background/80 to-transparent"
      >
        <div className="mx-auto max-w-2xl p-4">
          {/* In flow, not absolute: an overlay covered the queued-message badge and
              its inline editor and swallowed clicks on Save while reconnecting. */}
          {signInEnded && !isReadOnly && <CloudSignInEndedBanner />}
          {cloudInstance.state && (
            <CloudInstanceNotice state={cloudInstance.state} onWake={cloudInstance.wake} />
          )}
          {showConnectionBanner && !cloudInstance.state && (
            <div className="mb-2 rounded-md border border-border bg-background/95 px-3 py-2 text-sm shadow-sm">
              {connectionStatus === 'reconnecting' ? (
                <div className="flex items-center gap-2 text-muted-foreground">
                  <RefreshCw className="h-4 w-4 shrink-0 animate-spin text-amber-500" />
                  <span className={connectionError ? 'min-w-0 break-words' : 'truncate'}>
                    {connectionError ? `${connectionError} ` : ''}Reconnecting event stream
                    {reconnectAttempt && reconnectMaxAttempts
                      ? ` (${reconnectAttempt}/${reconnectMaxAttempts})`
                      : ''}
                    {reconnectRetrySeconds ? ` in ${reconnectRetrySeconds}s` : ''}
                  </span>
                </div>
              ) : (
                <div className="flex items-center gap-2 text-muted-foreground">
                  <WifiOff className="h-4 w-4 shrink-0 text-destructive" />
                  <span className="min-w-0 break-words">
                    {connectionError || 'Event stream disconnected'}
                  </span>
                </div>
              )}
            </div>
          )}
          {generationRetry && (
            <div
              role="status"
              className="mb-2 flex items-start gap-2 rounded-md border border-border bg-background/95 px-3 py-2 text-sm text-muted-foreground shadow-sm"
            >
              <RefreshCw className="mt-0.5 h-4 w-4 shrink-0 animate-spin text-amber-500" />
              <span className="min-w-0 break-words">
                Model request failed:{' '}
                {generationRetry.reason.replace(/[.?!]?$/, (end) => end || '.')} Retrying (attempt{' '}
                {generationRetry.attempt + 1} of {generationRetry.maxAttempts}, pause{' '}
                {Math.ceil(generationRetry.delay)}s).
              </span>
            </div>
          )}
          <ChatInput
            pickedModelRef={pickedModelRef}
            conversationId={conversationId}
            serverId={serverId}
            onSend={handleSendMessage}
            onInterrupt={interruptGeneration}
            onSteer={steerMessage}
            isReadOnly={isReadOnly}
            defaultModel={defaultModel || undefined}
            autoFocus$={shouldFocus$}
          />
        </div>
      </div>
      <ChatAnnouncer conversation$={conversation$} isActivePane={isActivePane} />
    </main>
  );
};
