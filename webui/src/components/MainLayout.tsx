import { type FC, lazy, useState, useEffect, useRef, useMemo, useCallback } from 'react';
import type { ImperativePanelHandle } from 'react-resizable-panels';
import { ResizablePanelGroup, ResizablePanel, ResizableHandle } from '@/components/ui/resizable';
import { Sheet, SheetContent, SheetHeader, SheetTitle } from '@/components/ui/sheet';
import { WelcomeView } from '@/components/WelcomeView';
import { LazyPane } from '@/components/ErrorBoundary';
import {
  ExternalSessionDetail,
  externalSessionSource,
  useExternalSessionDetail,
} from '@/components/ExternalSessionDetail';
import { useConversationName } from '@/components/ConversationItem';
import { ConversationTitleBar } from '@/components/ConversationTitleBar';
import { RightSidebar } from '@/components/RightSidebar';
import { TaskCreationDialog } from '@/components/TaskCreationDialog';
import { SidebarIcons } from '@/components/SidebarIcons';
import { SettingsModal } from '@/components/SettingsModal';
import { MobileBottomNav } from '@/components/MobileBottomNav';
import { UnifiedSidebar } from '@/components/UnifiedSidebar';
import { appRoutes } from '@/appRoutes';

// Lazy-load secondary views so the welcome screen and composer become interactive
// without downloading conversation, workspace, task, or agent bundles first.
const loadConversationContent = () =>
  import('@/components/ConversationContent').then((m) => ({ default: m.ConversationContent }));
const ConversationContent = lazy(loadConversationContent);
const SplitConversationView = lazy(() =>
  import('@/components/SplitConversationView').then((m) => ({ default: m.SplitConversationView }))
);
const RightSidebarContent = lazy(() =>
  import('@/components/RightSidebarContent').then((m) => ({ default: m.RightSidebarContent }))
);
const TaskDetails = lazy(() =>
  import('@/components/TaskDetails').then((m) => ({ default: m.TaskDetails }))
);
const GptodoTasksView = lazy(() =>
  import('@/components/GptodoTasksView').then((m) => ({ default: m.GptodoTasksView }))
);
const AgentsView = lazy(() =>
  import('@/components/AgentsView').then((m) => ({ default: m.AgentsView }))
);
const AgentOverview = lazy(() =>
  import('@/components/AgentOverview').then((m) => ({ default: m.AgentOverview }))
);
const WorkspacesView = lazy(() =>
  import('@/components/WorkspacesView').then((m) => ({ default: m.WorkspacesView }))
);
import {
  APP_TITLE,
  applyWindowTitle,
  formatWindowTitle,
  type WindowSessionDescriptor,
} from '@/utils/title';
import { useSettings } from '@/contexts/SettingsContext';
import { agentRoute, chatRoute } from '@/utils/routes';
import { useQueryClient } from '@tanstack/react-query';
import { useConversationsInfiniteQuery } from '@/hooks/useConversationsInfiniteQuery';
import { useSecondaryServerConversations } from '@/hooks/useMultiServerConversations';
import { useApi } from '@/contexts/ApiContext';
import { useConnectionStatus } from '@/hooks/useConnectionStatus';
import { serverRegistry$, setActiveServer } from '@/stores/servers';
import { DEMO_AGENT, demoConversations, getDemoMessages } from '@/democonversations';
import { shouldShowDemoContent } from '@/utils/connectionConfig';
import { Link, useSearchParams, useNavigate, useLocation } from 'react-router-dom';
import { Memo, use$, useObservable, useObserveEffect } from '@legendapp/state/react';
import { Loader2 } from 'lucide-react';
import { Button } from '@/components/ui/button';
import type { ConversationSummary } from '@/types/conversation';
import type { Task, CreateTaskRequest } from '@/types/task';
import {
  selectedConversation$,
  initConversation,
  conversations$,
  setGenerating,
} from '@/stores/conversations';
import {
  leftSidebarVisible$,
  rightSidebarVisible$,
  rightSidebarActiveTab$,
  rightSidebarOpenTabs$,
  leftSidebarCollapsed$,
  setLeftPanelRef,
  setRightPanelRef,
  setRightSidebarSheetOpen,
} from '@/stores/sidebar';
import { useTasksQuery, useTaskQuery, useCreateTaskMutation } from '@/stores/tasks';
import { getPrimaryClient } from '@/stores/serverClients';

interface Props {
  conversationId?: string;
  taskId?: string;
}

const MainLayout: FC<Props> = ({ conversationId, taskId }) => {
  const [searchParams] = useSearchParams();
  const navigate = useNavigate();
  const location = useLocation();
  const serverParam = searchParams.get('server');
  const splitParam = searchParams.get('split');
  const externalParam = searchParams.get('external');
  const splitIds = useMemo((): [string, string] | null => {
    if (!splitParam) return null;
    const ids = splitParam.split(',').filter(Boolean).slice(0, 2);
    return ids.length === 2 ? (ids as [string, string]) : null;
  }, [splitParam]);
  const { api } = useApi();
  const queryClient = useQueryClient();
  const connectionStatus = useConnectionStatus();
  const conversation$ = useObservable<ConversationSummary | undefined>(undefined);
  const selectedTaskId = taskId;

  // Determine current section from URL
  const currentSection = location.pathname.startsWith('/tasks')
    ? 'tasks'
    : location.pathname.startsWith('/agents')
      ? 'agents'
      : location.pathname.startsWith('/workspaces')
        ? 'workspaces'
        : 'chat';

  // Mobile detection
  const [isMobile, setIsMobile] = useState(false);
  const prevMobileRef = useRef(false);

  useEffect(() => {
    const checkMobile = () => {
      const mobile = window.innerWidth < 768;
      // Close left sidebar when entering mobile mode to prevent Sheet auto-opening
      if (mobile && !prevMobileRef.current) {
        leftSidebarVisible$.set(false);
      }
      prevMobileRef.current = mobile;
      setIsMobile(mobile);
    };

    checkMobile();
    window.addEventListener('resize', checkMobile);
    return () => window.removeEventListener('resize', checkMobile);
  }, []);

  // Task dialog state
  const [showCreateTaskDialog, setShowCreateTaskDialog] = useState(false);

  // Initialize demo conversations and handle selection on mount
  useEffect(() => {
    // Only hydrate demo fixtures when demo content is explicitly enabled — a
    // normal signed-in user must never see them, not even briefly while their
    // instance is still connecting.
    if (shouldShowDemoContent()) {
      demoConversations.forEach((conv) => {
        const messages = getDemoMessages(conv.id);
        initConversation(conv.id, {
          id: conv.id,
          name: conv.name,
          log: messages,
          logfile: conv.name,
          branches: {},
          workspace: conv.workspace || '/demo/workspace',
          agent: DEMO_AGENT,
        });
      });
    }

    // Handle initial conversation/task selection
    if (conversationId && selectedConversation$.get() !== conversationId) {
      selectedConversation$.set(conversationId);
    } else if (!conversationId && !taskId) {
      // Only clear if they're not already empty
      if (selectedConversation$.get() !== '') {
        selectedConversation$.set('');
      }
    }
  }, [conversationId, taskId]);

  // Sidebar state
  const leftVisible = use$(leftSidebarVisible$);
  const leftCollapsed = use$(leftSidebarCollapsed$);
  const rightVisible = use$(rightSidebarVisible$);
  const rightActiveTab = use$(rightSidebarActiveTab$);
  const rightOpenTabs = use$(rightSidebarOpenTabs$);
  // Reactive read: the chat section is rendered by renderMainContent(), a plain
  // function rather than a <Memo> block, so a bare conversation$.get() there
  // never subscribes.  Without this, a freshly created conversation renders as
  // `null` until some *unrelated* state change re-renders MainLayout (in
  // practice the next conversation-list refetch, seconds later).
  const currentConversation = use$(conversation$);

  // The step bottom sheet is for a workspace showing only Step Details. Choosing it per
  // active tab would swap sheet trees on every tab switch and unmount the other panels, so
  // once the open sheet has shown another panel it stays a side sheet. Closing the sheet
  // unmounts them all, so tabs left over from an earlier opening don't count (gptme#6639).
  const [sidePanelShown, setSidePanelShown] = useState(false);
  const stepOnlyWorkspace =
    rightActiveTab === 'step' &&
    (!sidePanelShown || rightOpenTabs.every((tabId) => tabId === 'step'));
  const showingSidePanel =
    isMobile &&
    currentSection === 'chat' &&
    !!currentConversation &&
    rightVisible &&
    !!rightActiveTab &&
    !stepOnlyWorkspace;
  if (showingSidePanel !== sidePanelShown) setSidePanelShown(showingSidePanel);

  // Dismissing drops the Step tab and may activate a leftover one, which would flip
  // `stepOnlyWorkspace` on the very render the sheet starts closing and swap the tree mid
  // exit animation. While closed (closing), keep the variant the open sheet had.
  const rightSheetOpen = rightVisible && !!rightActiveTab && !!currentConversation;
  const openStepOnlyRef = useRef(stepOnlyWorkspace);
  if (rightSheetOpen) openStepOnlyRef.current = stepOnlyWorkspace;
  const stepBottomSheet = rightSheetOpen ? stepOnlyWorkspace : openStepOnlyRef.current;

  // Fetch conversations from primary server
  const { data, isError, error, isLoading, isFetching, fetchNextPage, hasNextPage, refetch } =
    useConversationsInfiniteQuery();

  // Fetch conversations from secondary connected servers
  const { secondaryConversations, connectedServerCount } = useSecondaryServerConversations();
  const registry = use$(serverRegistry$);

  // Bare deep links can resolve to a secondary server once its list loads.
  // Wait for the primary list before making a provisional secondary match
  // authoritative, then pin the same owner used by ConversationContent.
  useEffect(() => {
    if (
      !conversationId ||
      isLoading ||
      isError ||
      !data ||
      (currentConversation?.serverId !== registry.activeServerId &&
        (hasNextPage ||
          data.pages.some((page) =>
            page.conversations.some((conv) => conv.id === conversationId)
          ))) ||
      currentConversation?.id !== conversationId ||
      !currentConversation.serverId ||
      serverParam ||
      externalParam ||
      splitParam
    )
      return;
    const params = new URLSearchParams(location.search);
    params.set('server', currentConversation.serverId);
    // Keep the state: it can say at which message to open the conversation.
    navigate(`${location.pathname}?${params}`, { replace: true, state: location.state });
  }, [
    conversationId,
    isLoading,
    isError,
    data,
    hasNextPage,
    registry.activeServerId,
    currentConversation,
    serverParam,
    externalParam,
    splitParam,
    location.pathname,
    location.search,
    location.state,
    navigate,
  ]);

  const apiConversations = useMemo(() => {
    const primaryServer = registry.servers.find((s) => s.id === registry.activeServerId);
    const all =
      data?.pages.flatMap(
        (page: { conversations: ConversationSummary[]; nextCursor: string | undefined }) =>
          (page.conversations ?? []).map((conv) => ({
            ...conv,
            serverId: registry.activeServerId,
            serverName: primaryServer?.name,
          }))
      ) ?? [];
    // Deduplicate across pages (overlapping pagination can produce duplicates)
    const seen = new Set<string>();
    return all.filter((conv) => {
      if (seen.has(conv.id)) return false;
      seen.add(conv.id);
      return true;
    });
  }, [data, registry.activeServerId, registry.servers]);

  // Fetch tasks
  const {
    data: tasks = [],
    isLoading: tasksLoading,
    error: tasksError,
    refetch: refetchTasks,
  } = useTasksQuery(currentSection === 'tasks');
  const { data: selectedTask } = useTaskQuery(selectedTaskId || null);
  const createTaskMutation = useCreateTaskMutation();

  if (isError) {
    console.error('Conversation query error:', error);
  }

  // Demo fixtures are merged into the sidebar list only in explicit demo mode
  // (or the dev server); otherwise this is empty so nothing flashes on connect.
  const demoItems: ConversationSummary[] = useMemo(
    () => (shouldShowDemoContent() ? demoConversations : []),
    []
  );

  // Keep the last-known-good list while (re)connecting — e.g. gptme.ai swaps in a
  // fresh client on every hourly token refresh — and only clear it once the
  // server is genuinely unreachable, so the sidebar doesn't blank and refill.
  const apiItems: ConversationSummary[] = useMemo(() => {
    if (connectionStatus === 'disconnected') return [];
    return apiConversations;
  }, [connectionStatus, apiConversations]);

  // Reactive computation for store conversations using Legend State
  const storeConversations$ = useObservable(() => {
    const storeConvs = Array.from(conversations$.get().entries())
      .filter(([id, state]) => {
        // Only include non-demo conversations that have actual data
        const isDemoConv = demoItems.some((demo) => demo.id === id);
        return !isDemoConv && state.data.log && state.data.log.length > 0;
      })
      .map(([id, state]): ConversationSummary => {
        const firstTimestamp = state.data.log?.[0]?.timestamp;
        const lastTimestamp = state.lastMessage?.timestamp;
        return {
          id,
          name: state.data.name || 'New conversation',
          // Carry the entry's owner so its own row can read live state and
          // mutations still target the right server before the conversation
          // appears in that server's list (e.g. a just-created chat).
          serverId: state.serverId,
          // Convert to seconds (groupByDate expects Unix seconds, not ms)
          created: firstTimestamp ? new Date(firstTimestamp).getTime() / 1000 : undefined,
          modified: lastTimestamp ? new Date(lastTimestamp).getTime() / 1000 : Date.now() / 1000,
          messages: state.data.log?.length || 0,
          workspace: state.data.workspace || '.',
          readonly: false,
        };
      });
    return storeConvs;
  });

  const showServerLabels = connectedServerCount > 1;

  const allConversations: ConversationSummary[] = useMemo(() => {
    const storeConvs = storeConversations$.get();

    // Combine demo, API (primary), secondary servers, store conversations
    // Deduplicate by serverId:id compound key (or just id for demos/store)
    const conversationMap = new Map<string, ConversationSummary>();

    // Add in order of preference: API items (most up-to-date), secondary, store items, demo items
    // Server-sourced items use serverId:id compound key so the same conversation name on
    // different servers is preserved.  Store/demo items (no serverId) use bare id and are
    // skipped when a server-sourced copy with the same id already exists.
    const seenIds = new Set<string>();
    [...apiItems, ...secondaryConversations, ...storeConvs, ...demoItems].forEach((conv) => {
      const key = conv.serverId ? `${conv.serverId}:${conv.id}` : conv.id;
      if (conv.serverId) {
        // Server items: deduplicate by compound key only — allow same id across servers
        if (!conversationMap.has(key)) {
          conversationMap.set(key, conv);
        }
      } else {
        // Store/demo items: also check bare id to avoid duplicating server entries
        if (!conversationMap.has(key) && !seenIds.has(conv.id)) {
          conversationMap.set(key, conv);
        }
      }
      seenIds.add(conv.id);
    });

    return Array.from(conversationMap.values());
  }, [demoItems, apiItems, secondaryConversations, storeConversations$]);

  const handleSelectConversation = useCallback(
    (id: string, serverId?: string) => {
      if (id === selectedConversation$.get()) {
        return;
      }
      queryClient.cancelQueries({
        queryKey: ['conversation', selectedConversation$.get()],
      });
      selectedConversation$.set(id);

      const newParams = new URLSearchParams(searchParams);
      newParams.delete('split');
      newParams.delete('external');
      if (serverId) {
        newParams.set('server', serverId);
      } else {
        newParams.delete('server');
      }
      const queryString = newParams.toString();
      const url = chatRoute(id, queryString);
      navigate(url);
    },
    [queryClient, navigate, searchParams]
  );

  const handleSelectTask = useCallback(
    (task: Task) => {
      navigate(`/tasks/${task.id}`);
    },
    [navigate]
  );

  const handleCreateTask = useCallback(
    async (taskRequest: CreateTaskRequest) => {
      // The dialog shows a failure
      const newTask = await createTaskMutation.mutateAsync(taskRequest);
      // A completed request must not navigate the newly selected server.
      if (getPrimaryClient() !== api) return;
      setShowCreateTaskDialog(false);
      const conversationId = newTask.conversation_ids.at(-1);
      if (!conversationId) {
        navigate(`/tasks/${newTask.id}`, { replace: true });
        return;
      }
      // The server only saves the task. Opening its conversation starts the work,
      // like a new chat, where the user can also confirm the tools it wants to run.
      initConversation(conversationId, undefined, { needsInitialStep: true });
      // Offer Stop from the start: it also cancels a start that is still connecting.
      setGenerating(conversationId, true);
      navigate(chatRoute(conversationId));
      void refetch();
    },
    [createTaskMutation, api, navigate, refetch]
  );

  // Constructed fallback summaries must keep a stable reference: legend's
  // conversation$ notifies subscribers on every set, so a fresh object per call
  // makes the sync effect below re-render forever.
  const fallbackSummaries = useRef(new Map<string, ConversationSummary>());

  const getSelectedConversationSummary = useCallback(
    (selectedConversation: string): ConversationSummary => {
      // IDs are only unique per server: when the route names a server, use that
      // server's copy and never fall back to another server's. While the
      // selected server's list is still loading, another server's name/starred
      // would drive the title menu's mutations on the wrong server.
      const conversation = serverParam
        ? allConversations.find(
            (conv) => conv.id === selectedConversation && conv.serverId === serverParam
          )
        : allConversations.find((conv) => conv.id === selectedConversation);
      if (conversation) return conversation;

      const storeConversation = conversations$.get(selectedConversation)?.get();
      // Ownerless store entries belong to the active server, as in the title
      // bar's rename path. A copy from any other server must still be excluded.
      const storeOwner = storeConversation?.serverId ?? registry.activeServerId ?? undefined;
      const storeData =
        storeConversation?.data && (!serverParam || storeOwner === serverParam)
          ? storeConversation
          : undefined;
      // The id must be part of the key: two empty chats have identical content.
      const cacheKey = JSON.stringify(
        storeData
          ? [
              'store',
              selectedConversation,
              storeOwner,
              storeData.data.name,
              storeData.lastMessage?.timestamp,
              storeData.data.log?.length,
              storeData.data.workspace,
            ]
          : ['loading', selectedConversation, serverParam]
      );
      const cached = fallbackSummaries.current.get(cacheKey);
      if (cached) return cached;

      // The route names the owner; the summary has no list entry to take it from.
      const owner = serverParam ?? undefined;
      const summary: ConversationSummary = storeData
        ? {
            // Create conversation summary even if no messages yet - let ConversationContent handle loading
            id: selectedConversation,
            serverId: storeOwner,
            name: storeData.data.name || 'New conversation',
            modified: storeData.lastMessage
              ? new Date(storeData.lastMessage.timestamp || Date.now()).getTime()
              : Date.now(),
            messages: storeData.data.log?.length || 0,
            workspace: storeData.data.workspace || '.',
            readonly: false,
          }
        : {
            // Even if not in store yet, create a minimal conversation to trigger ConversationContent loading
            id: selectedConversation,
            serverId: owner,
            name: 'Loading...',
            modified: Date.now(),
            messages: 0,
            workspace: '.',
            readonly: false,
          };
      fallbackSummaries.current.set(cacheKey, summary);
      return summary;
    },
    [allConversations, serverParam, registry.activeServerId]
  );

  // Immediately clear conversation state when no conversationId is provided
  if (!conversationId && !taskId) {
    if (selectedConversation$.get() !== '' || conversation$.get() !== undefined) {
      selectedConversation$.set('');
      conversation$.set(undefined);
    }
  }

  // Update conversation$ when selected conversation changes
  useObserveEffect(selectedConversation$, ({ value: selectedConversation }) => {
    if (selectedConversation) {
      conversation$.set(getSelectedConversationSummary(selectedConversation));
    } else {
      conversation$.set(undefined);
    }
  });

  useEffect(() => {
    const selectedId = selectedConversation$.get();
    if (selectedId) {
      conversation$.set(getSelectedConversationSummary(selectedId));
    } else {
      // Ensure conversation is cleared when no conversation is selected
      conversation$.set(undefined);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [allConversations, getSelectedConversationSummary]); // conversation$ is an observable we're setting, not reading

  // Window title (document + native desktop window). Only the viewed — in
  // split view, the focused — session is attributed; non-chat views and
  // unresolved navigation (no serverId or transcript yet) carry no marker.
  // External transcripts are attributed to their *source* harness and full
  // source session ID, scoped to the active server they are loaded from.
  const { settings } = useSettings();
  const [focusedSplitPane, setFocusedSplitPane] = useState<0 | 1>(0);
  const activeServerId = use$(serverRegistry$.activeServerId);
  // Mirrors the chat render precedence below: the inline external transcript
  // is shown only when no split, conversation or pending conversation wins.
  const viewedExternalId =
    currentSection === 'chat' && !splitIds && !currentConversation && !conversationId
      ? externalParam
      : null;
  const {
    data: externalDetail,
    isLoading: externalLoading,
    error: externalError,
  } = useExternalSessionDetail(viewedExternalId);
  const externalSource = useMemo(
    () =>
      viewedExternalId && !externalLoading && !externalError
        ? externalSessionSource(externalDetail)
        : null,
    [viewedExternalId, externalDetail, externalLoading, externalError]
  );
  useEffect(() => {
    // A new split always starts attributed to the left pane.
    if (!splitIds) setFocusedSplitPane(0);
  }, [splitIds]);
  let titleConversation: ConversationSummary | undefined;
  if (currentSection === 'chat' && !viewedExternalId) {
    titleConversation = splitIds
      ? getSelectedConversationSummary(splitIds[focusedSplitPane])
      : currentConversation;
  }
  const titleName = useConversationName(titleConversation);
  const windowTitle = useMemo(() => {
    // The server whose copy of the conversation is actually rendered: the same
    // choice ConversationContent receives below (split panes ignore the
    // summary owner and load from the URL server or the active server).
    let titleServerId: string | undefined;
    let fallbackTitle: string | undefined;
    let session: WindowSessionDescriptor | null = null;
    if (viewedExternalId) {
      if (externalSource && activeServerId) {
        session = { ...externalSource, serverId: activeServerId };
      }
    } else if (currentSection === 'chat') {
      if (splitIds) {
        titleServerId = titleConversation?.serverId
          ? serverParam || activeServerId || undefined
          : undefined;
      } else {
        titleServerId = serverParam || titleConversation?.serverId;
      }
    } else if (currentSection === 'tasks' && selectedTask) {
      fallbackTitle = `Task: ${selectedTask.content.substring(0, 50)}...`;
    }
    if (titleConversation?.serverId && titleServerId) {
      session = {
        harness: 'gptme',
        sessionId: titleConversation.id,
        serverId: titleServerId,
        title: titleName,
      };
    } else if (titleConversation) {
      // Demo/loading entries are not server sessions: title only, no marker.
      fallbackTitle = titleName;
    }
    return formatWindowTitle(settings.windowTitleMode ?? 'title', session, fallbackTitle);
  }, [
    currentSection,
    viewedExternalId,
    externalSource,
    serverParam,
    activeServerId,
    splitIds,
    titleConversation,
    titleName,
    selectedTask,
    settings.windowTitleMode,
  ]);
  useEffect(() => {
    void applyWindowTitle(windowTitle);
  }, [windowTitle]);
  useEffect(() => () => void applyWindowTitle(APP_TITLE), []);

  const leftPanelRef = useRef<ImperativePanelHandle>(null);
  const rightPanelRef = useRef<ImperativePanelHandle>(null);

  useEffect(() => {
    if (!isMobile) {
      setLeftPanelRef(leftPanelRef.current);
      setRightPanelRef(rightPanelRef.current);
    }
    return () => {
      setLeftPanelRef(null);
      setRightPanelRef(null);
    };
  }, [isMobile]);

  // Handle navigating a split pane to a different conversation
  const handleNavigatePane = useCallback(
    (paneIndex: 0 | 1, newId: string, _newServerId?: string) => {
      if (!splitIds) return;
      const ids = [...splitIds];
      ids[paneIndex] = newId;
      const params = new URLSearchParams(searchParams);
      params.set('split', `${ids[0]},${ids[1]}`);
      // NOTE: We intentionally do not update the shared server= param here.
      // Both panes share one server= URL param; updating it for one pane silently
      // breaks the other. Per-pane server tracking is tracked for a future slice.
      navigate(`?${params.toString()}`);
    },
    [splitIds, searchParams, navigate]
  );

  // Handle "Open in split view" from a conversation list context menu
  const handleOpenInSplitView = useCallback(
    (conversationId: string) => {
      const params = new URLSearchParams(searchParams);
      if (splitIds) {
        // Already in split view: put clicked conversation in right pane, keep left
        params.set('split', `${splitIds[0]},${conversationId}`);
      } else {
        const currentId = selectedConversation$.get();
        if (currentId) {
          params.set('split', `${currentId},${conversationId}`);
        } else {
          params.set('split', `${conversationId},${conversationId}`);
        }
      }
      navigate(`?${params.toString()}`);
    },
    [splitIds, searchParams, navigate]
  );

  // Keyboard shortcut: Ctrl+Shift+\ (Cmd+Shift+\ on Mac) to toggle split view
  useEffect(() => {
    const toggleSplit = (e: KeyboardEvent) => {
      if (e.code !== 'Backslash' || !e.shiftKey || !(e.ctrlKey || e.metaKey)) return;
      const target = e.target as HTMLElement | null;
      if (
        target instanceof HTMLInputElement ||
        target instanceof HTMLTextAreaElement ||
        target?.isContentEditable
      ) {
        return;
      }
      if (splitIds) {
        // Close split view
        e.preventDefault();
        const params = new URLSearchParams(searchParams);
        params.delete('split');
        const qs = params.toString();
        navigate(chatRoute(splitIds[0], qs));
      } else {
        // Open split view
        const conversation = conversation$.get();
        if (!conversation) return;
        e.preventDefault();
        const params = new URLSearchParams(searchParams);
        params.set('split', `${conversation.id},${conversation.id}`);
        navigate(`?${params.toString()}`);
      }
    };

    document.addEventListener('keydown', toggleSplit);
    return () => document.removeEventListener('keydown', toggleSplit);
  }, [splitIds, navigate, searchParams, conversation$]);

  // Warm the ConversationContent chunk once the browser is idle so sending the
  // first message from the welcome screen renders immediately without waiting.
  useEffect(() => {
    if (typeof window === 'undefined') return;
    // Ignore a failed prefetch: rendering the view reports a chunk that cannot load.
    const prefetch = () => {
      loadConversationContent().catch(() => {});
    };
    if ('requestIdleCallback' in window) {
      const id = window.requestIdleCallback(prefetch);
      return () => window.cancelIdleCallback(id);
    }
    const timer = setTimeout(prefetch, 1500);
    return () => clearTimeout(timer);
  }, []);

  // Render main content based on current section
  const renderMainContent = () => {
    const content = renderMainContentInner();
    return <LazyPane resetKey={location.pathname + location.search}>{content}</LazyPane>;
  };

  const renderMainContentInner = () => {
    if (currentSection === 'agents') {
      if (location.pathname.replace(/\/+$/, '') === appRoutes.agentOverview) {
        return (
          <AgentOverview
            conversations={allConversations}
            isLoading={isLoading || isFetching}
            hasMore={serverParam === registry.activeServerId && hasNextPage}
            onLoadMore={() => void fetchNextPage()}
            onActivateServer={
              serverParam &&
              serverParam !== registry.activeServerId &&
              registry.servers.some((server) => server.id === serverParam)
                ? () => setActiveServer(serverParam)
                : undefined
            }
          />
        );
      }
      return <AgentsView conversations={allConversations} />;
    }

    if (currentSection === 'workspaces') {
      return <WorkspacesView conversations={allConversations} />;
    }

    if (currentSection === 'tasks') {
      if (selectedTask) {
        // The list is kept up to date; the details are loaded once, because they ask git and GitHub
        const listed = tasks.find((task) => task.id === selectedTask.id);
        return (
          <TaskDetails
            task={{ ...selectedTask, activity: listed ? listed.activity : selectedTask.activity }}
          />
        );
      }
      if (selectedTaskId) {
        return (
          <div className="flex h-full flex-1 items-center justify-center text-muted-foreground">
            <div className="text-center">
              <Loader2 className="mx-auto mb-4 h-8 w-8 animate-spin" />
              <p className="mb-2 text-lg">Loading task details...</p>
            </div>
          </div>
        );
      }
      const tasksOutOfSight = isMobile || !leftVisible;
      const showTasks = () => {
        leftSidebarVisible$.set(true);
        leftPanelRef.current?.expand(); // on a desktop the list is a panel
      };
      return (
        <GptodoTasksView
          onCreateTask={() => setShowCreateTaskDialog(true)}
          onShowTasks={tasksOutOfSight && (tasks.length > 0 || tasksError) ? showTasks : undefined}
        />
      );
    }

    // Chat section — split view
    if (splitIds) {
      const leftConversation = getSelectedConversationSummary(splitIds[0]);
      const rightConversation = getSelectedConversationSummary(splitIds[1]);

      return (
        <SplitConversationView
          leftId={splitIds[0]}
          rightId={splitIds[1]}
          allConversations={allConversations}
          serverId={serverParam || undefined}
          leftIsReadOnly={leftConversation.readonly}
          rightIsReadOnly={rightConversation.readonly}
          vertical={isMobile}
          onNavigateLeft={(id, serverId) => handleNavigatePane(0, id, serverId)}
          onNavigateRight={(id, serverId) => handleNavigatePane(1, id, serverId)}
          onFocusPane={setFocusedSplitPane}
          onClose={() => {
            const params = new URLSearchParams(searchParams);
            params.delete('split');
            const qs = params.toString();
            navigate(chatRoute(splitIds[0], qs));
          }}
        />
      );
    }

    // Chat section — single conversation.
    // Use the reactively-tracked value from the component body — see the note
    // at its declaration for why a bare conversation$.get() is not enough here.
    const conversation = currentConversation;
    if (conversation) {
      return (
        <div className="flex h-full flex-col overflow-hidden">
          <ConversationTitleBar
            key={`title-${conversation.id}`}
            conversation={conversation}
            serverId={serverParam || conversation.serverId}
            onOpenInSplitView={() => {
              const params = new URLSearchParams(searchParams);
              params.set('split', `${conversation.id},${conversation.id}`);
              navigate(`?${params.toString()}`);
            }}
          />
          <div className="min-h-0 flex-1">
            <ConversationContent
              key={conversation.id}
              conversationId={conversation.id}
              serverId={serverParam || conversation.serverId}
              isReadOnly={conversation.readonly}
            />
          </div>
        </div>
      );
    }

    // If a conversationId is in the URL but not loaded yet, show nothing (avoid flash)
    if (conversationId) {
      return null;
    }

    // External session selected from sidebar — show transcript inline in the native chat layout
    if (externalParam) {
      return (
        <div className="h-full overflow-hidden">
          <ExternalSessionDetail key={externalParam} sessionId={externalParam} />
        </div>
      );
    }

    // An agent filter is a history destination, not a new-chat selection.
    // The generic composer uses the active API/workspace, which may belong to
    // a different server or agent than this deep link.
    const agentPath = searchParams.get('agentPath');
    if (agentPath) {
      return (
        <div className="flex h-full items-center justify-center p-6">
          <section className="max-w-lg space-y-4 rounded-lg border bg-card p-6">
            <h1 className="text-xl font-semibold">Agent conversation history</h1>
            <p className="text-sm text-muted-foreground">
              Select a conversation from the sidebar to open it on its owning server. This view only
              browses existing conversations; it does not start a new chat.
            </p>
            <Button variant="outline" asChild>
              <Link to={agentRoute({ path: agentPath, serverId: serverParam || undefined })}>
                Back to agent overview
              </Link>
            </Button>
          </section>
        </div>
      );
    }

    return (
      <div className="flex h-full flex-1 items-center justify-center">
        <WelcomeView />
      </div>
    );
  };

  if (isMobile) {
    return (
      <div
        className="flex min-h-0 flex-1 flex-col"
        data-tool-panel-host={currentSection === 'chat' && currentConversation ? '' : undefined}
      >
        {/* Mobile Layout */}
        <Sheet
          open={leftVisible}
          onOpenChange={(open) => {
            leftSidebarVisible$.set(open);
          }}
        >
          <SheetContent side="left" className="flex w-full flex-col p-0 sm:max-w-md">
            <SheetHeader className="flex-shrink-0 border-b p-4">
              <SheetTitle className="text-left text-base font-semibold">Navigation</SheetTitle>
            </SheetHeader>
            <nav aria-label="Conversations" className="min-h-0 flex-1">
              <UnifiedSidebar
                conversations={allConversations}
                selectedConversationId$={selectedConversation$}
                selectedExternalId={externalParam ?? undefined}
                onSelectConversation={(id, serverId) => {
                  handleSelectConversation(id, serverId);
                  leftSidebarVisible$.set(false);
                }}
                conversationsLoading={isLoading}
                conversationsFetching={isFetching}
                conversationsError={isError}
                conversationsErrorObj={error as Error}
                onConversationsRetry={() => refetch()}
                fetchNextPage={fetchNextPage}
                hasNextPage={hasNextPage}
                showServerLabels={showServerLabels}
                tasks={tasks}
                selectedTaskId={selectedTaskId || undefined}
                onSelectTask={(task) => {
                  handleSelectTask(task);
                  leftSidebarVisible$.set(false);
                }}
                onCreateTask={() => setShowCreateTaskDialog(true)}
                tasksLoading={tasksLoading}
                tasksError={!!tasksError}
                onTasksRetry={() => refetchTasks()}
                onOpenInSplitView={handleOpenInSplitView}
              />
            </nav>
          </SheetContent>
        </Sheet>

        {/* Main Content */}
        <main role="main" aria-label="Chat content" className="flex-1 overflow-hidden">
          {renderMainContent()}
        </main>

        {/* Right Sidebar - Sheet for mobile. Step/tool-output details open as a bottom
            sheet (keeps the chat visible above it); other panels use the side sheet. */}
        {currentSection === 'chat' && (
          <Sheet open={rightSheetOpen} onOpenChange={setRightSidebarSheetOpen}>
            {stepBottomSheet ? (
              <SheetContent
                side="bottom"
                // The sheet brings its own close button; hide the panel's to avoid two overlapping X's.
                className="flex h-[75dvh] max-h-[75dvh] flex-col rounded-t-xl p-0 [&_[data-step-panel-close]]:hidden"
                data-testid="step-bottom-sheet"
              >
                <SheetTitle className="sr-only">Turn details</SheetTitle>
                <div className="flex min-h-0 flex-1">
                  <div className="min-w-0 flex-1">
                    <Memo>
                      {() => {
                        const conversation = conversation$.get();
                        return conversation ? (
                          <LazyPane resetKey={`${conversation.id}:step`}>
                            <RightSidebarContent
                              conversationId={conversation.id}
                              serverId={serverParam || conversation.serverId}
                              activeTab="step"
                            />
                          </LazyPane>
                        ) : null;
                      }}
                    </Memo>
                  </div>
                  {/* Keep panel navigation reachable, below the sheet's close button. */}
                  <div className="w-12 flex-shrink-0 overflow-y-auto pt-12">
                    <Memo>
                      {() => {
                        const conversation = conversation$.get();
                        return conversation ? (
                          <RightSidebar
                            conversationId={conversation.id}
                            serverId={serverParam || conversation.serverId}
                          />
                        ) : null;
                      }}
                    </Memo>
                  </div>
                </div>
              </SheetContent>
            ) : (
              <SheetContent
                side="right"
                // The tab bar closes tabs and the sheet closes the workspace; hide the panel's own X.
                className="h-full w-full p-0 sm:max-w-md [&_[data-step-panel-close]]:hidden"
              >
                <div className="flex h-full">
                  <div className="flex-1">
                    <Memo>
                      {() => {
                        const activeTab = use$(rightSidebarActiveTab$);
                        const conversation = conversation$.get();

                        return activeTab && conversation ? (
                          <LazyPane resetKey={`${conversation.id}:${activeTab}`}>
                            <RightSidebarContent
                              conversationId={conversation.id}
                              serverId={serverParam || conversation.serverId}
                              activeTab={activeTab}
                            />
                          </LazyPane>
                        ) : (
                          <div className="flex h-full items-center justify-center text-muted-foreground">
                            Select a tab to view content
                          </div>
                        );
                      }}
                    </Memo>
                  </div>

                  <div className="w-12 flex-shrink-0">
                    <Memo>
                      {() => {
                        const conversation = conversation$.get();
                        return conversation ? (
                          <RightSidebar
                            conversationId={conversation.id}
                            serverId={serverParam || conversation.serverId}
                          />
                        ) : null;
                      }}
                    </Memo>
                  </div>
                </div>
              </SheetContent>
            )}
          </Sheet>
        )}

        {/* Mobile Bottom Navigation */}
        <MobileBottomNav />

        {/* Headless SettingsModal mount — desktop has it inside SidebarIcons, mobile needs it here */}
        <SettingsModal />

        <TaskCreationDialog
          open={showCreateTaskDialog}
          onOpenChange={setShowCreateTaskDialog}
          onTaskCreated={handleCreateTask}
        />
      </div>
    );
  }

  // Desktop Layout
  return (
    <div
      className="flex min-h-0 flex-1"
      data-tool-panel-host={currentSection === 'chat' && currentConversation ? '' : undefined}
    >
      {/* Fixed icon sidebar - always visible */}
      <SidebarIcons tasks={tasks} />

      <ResizablePanelGroup direction="horizontal" className="h-full">
        <ResizablePanel
          id="conversations"
          order={1}
          ref={leftPanelRef}
          // PanelGroup recalculates defaults when the right panel mounts/unmounts.
          // Preserve the user's collapsed preference through that recalculation.
          defaultSize={leftCollapsed ? 0 : 25}
          minSize={22.5}
          maxSize={40}
          collapsible
          collapsedSize={0}
          onCollapse={() => {
            leftSidebarVisible$.set(false);
            leftSidebarCollapsed$.set(true);
          }}
          onExpand={() => {
            leftSidebarVisible$.set(true);
            leftSidebarCollapsed$.set(false);
          }}
        >
          <nav aria-label="Conversations" className="h-full">
            <UnifiedSidebar
              conversations={allConversations}
              selectedConversationId$={selectedConversation$}
              selectedExternalId={externalParam ?? undefined}
              onSelectConversation={handleSelectConversation}
              conversationsLoading={isLoading}
              conversationsFetching={isFetching}
              conversationsError={isError}
              conversationsErrorObj={error as Error}
              onConversationsRetry={() => refetch()}
              fetchNextPage={fetchNextPage}
              hasNextPage={hasNextPage}
              showServerLabels={showServerLabels}
              tasks={tasks}
              selectedTaskId={selectedTaskId || undefined}
              onSelectTask={handleSelectTask}
              onCreateTask={() => setShowCreateTaskDialog(true)}
              tasksLoading={tasksLoading}
              tasksError={!!tasksError}
              onTasksRetry={() => refetchTasks()}
              onOpenInSplitView={handleOpenInSplitView}
            />
          </nav>
        </ResizablePanel>

        <ResizableHandle />

        <ResizablePanel
          id="chat"
          order={2}
          defaultSize={60}
          minSize={30}
          className="overflow-hidden"
        >
          <main role="main" aria-label="Chat content" className="h-full overflow-hidden">
            {renderMainContent()}
          </main>
        </ResizablePanel>

        {/* Fixed navigation icons for chat - only visible when a conversation is selected.
            Before the panel, so that Tab leads from a button into the panel it opened;
            `order-1` still shows them at the right edge. */}
        <Memo>
          {() => {
            const conversation = conversation$.get();
            return currentSection === 'chat' && conversation ? (
              <div className="order-1 w-12 flex-shrink-0">
                <RightSidebar
                  conversationId={conversation.id}
                  serverId={serverParam || conversation.serverId}
                />
              </div>
            ) : null;
          }}
        </Memo>

        {/* Conditional right sidebar for chat */}
        {currentSection === 'chat' && (
          <Memo>
            {() => {
              const rightVisible = use$(rightSidebarVisible$);
              const activeTab = use$(rightSidebarActiveTab$);
              const conversation = conversation$.get();

              return rightVisible && activeTab && conversation ? (
                <>
                  <ResizableHandle />
                  <ResizablePanel
                    id="chat-details"
                    order={3}
                    ref={rightPanelRef}
                    defaultSize={25}
                    minSize={15}
                    maxSize={40}
                    collapsible
                    collapsedSize={0}
                    onCollapse={() => rightSidebarVisible$.set(false)}
                    onExpand={() => rightSidebarVisible$.set(true)}
                  >
                    <LazyPane resetKey={`${conversation.id}:${activeTab}`}>
                      <RightSidebarContent
                        conversationId={conversation.id}
                        serverId={serverParam || conversation.serverId}
                        activeTab={activeTab}
                      />
                    </LazyPane>
                  </ResizablePanel>
                </>
              ) : null;
            }}
          </Memo>
        )}
      </ResizablePanelGroup>

      <TaskCreationDialog
        open={showCreateTaskDialog}
        onOpenChange={setShowCreateTaskDialog}
        onTaskCreated={handleCreateTask}
      />
    </div>
  );
};

export default MainLayout;
