import {
  PenSquare,
  Plus,
  Filter,
  Upload,
  Clock,
  CheckCircle,
  XCircle,
  RefreshCw,
  GitBranch,
  Search,
} from 'lucide-react';
import { Button } from '@/components/ui/button';
import { ConversationList } from './ConversationList';
import { useLocation, useNavigate, useSearchParams } from 'react-router-dom';
import { matchesAgent } from '@/utils/workspaceUtils';

import type { ConversationSummary } from '@/types/conversation';
import type { Task } from '@/types/task';
import type { ExternalSessionCatalogItem } from '@/types/api';
import { serverRegistry$ } from '@/stores/servers';
import { useWorkspaceSelection } from '@/hooks/useWorkspaceSelection';
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from '@/components/ui/tooltip';
import { selectedAgent$ } from '@/stores/sidebar';
import { Card, CardContent } from '@/components/ui/card';
import { useApi } from '@/contexts/ApiContext';
import { initConversation } from '@/stores/conversations';
import { parseConversationImportJSON } from '@/utils/exportConversation';
import { appRoute } from '@/utils/routes';
import { isDemoMode } from '@/utils/connectionConfig';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { toast } from 'sonner';

import type { ChangeEvent, FC } from 'react';
import { use$ } from '@legendapp/state/react';
import { type Observable } from '@legendapp/state';
import { useState, useMemo, useRef, useCallback, useEffect } from 'react';
import {
  conversationsQueryKey,
  conversationsCredentialsScope,
} from '@/hooks/useConversationsInfiniteQuery';
import { displayNameFromId, generateConversationId } from '@/utils/conversationId';

// Simplified task display component for sidebar
const TaskListItem: FC<{ task: Task; isSelected: boolean; onClick: () => void }> = ({
  task,
  isSelected,
  onClick,
}) => {
  const getStatusIcon = (status: Task['status']) => {
    switch (status) {
      case 'pending':
        return <Clock className="h-3 w-3 text-yellow-500" />;
      case 'active':
        return <RefreshCw className="h-3 w-3 animate-spin text-blue-500" />;
      case 'completed':
        return <CheckCircle className="h-3 w-3 text-green-700 dark:text-green-400" />;
      case 'failed':
        return <XCircle className="h-3 w-3 text-red-500" />;
    }
  };

  return (
    <div
      role="button"
      tabIndex={0}
      aria-pressed={isSelected}
      className={`mb-1 cursor-pointer rounded-md p-2 text-sm transition-colors hover:bg-accent/50 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring ${
        isSelected ? 'bg-accent ring-1 ring-primary' : ''
      }`}
      onClick={onClick}
      onKeyDown={(e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          onClick();
        }
      }}
    >
      <div className="flex items-start gap-2">
        {getStatusIcon(task.status)}
        <div className="flex-1 overflow-hidden">
          <p className="line-clamp-2 text-xs font-medium">{task.content}</p>
          <p className="text-xs text-muted-foreground">
            {new Date(task.created_at).toLocaleDateString()}
          </p>
        </div>
      </div>
    </div>
  );
};

interface Props {
  // Conversation props
  conversations: ConversationSummary[];
  selectedConversationId$: Observable<string | null>;
  onSelectConversation: (id: string, serverId?: string) => void;
  conversationsLoading?: boolean;
  conversationsFetching?: boolean;
  conversationsError?: boolean;
  conversationsErrorObj?: Error;
  onConversationsRetry?: () => void;
  fetchNextPage: () => void;
  hasNextPage?: boolean;

  // Multi-backend
  showServerLabels?: boolean;

  // Split view
  onOpenInSplitView?: (conversationId: string) => void;

  // External sessions
  selectedExternalId?: string;

  // Task props
  tasks: Task[];
  selectedTaskId?: string;
  onSelectTask: (task: Task) => void;
  onCreateTask: () => void;
  tasksLoading?: boolean;
  tasksError?: boolean;
  onTasksRetry?: () => void;
}

export const UnifiedSidebar: FC<Props> = ({
  conversations,
  selectedConversationId$,
  onSelectConversation,
  conversationsLoading = false,
  conversationsFetching = false,
  conversationsError = false,
  conversationsErrorObj,
  onConversationsRetry,
  fetchNextPage,
  hasNextPage = false,
  showServerLabels = false,
  tasks,
  selectedTaskId,
  onSelectTask,
  onCreateTask,
  tasksLoading = false,
  tasksError = false,
  onTasksRetry,
  onOpenInSplitView,
  selectedExternalId,
}) => {
  const activeServerId = use$(serverRegistry$.activeServerId);
  const { workspace: selectedWorkspace, setWorkspace: setCatalogWorkspace } =
    useWorkspaceSelection();
  const selectedAgent = use$(selectedAgent$);
  const location = useLocation();
  const navigate = useNavigate();
  const [searchParams, setSearchParams] = useSearchParams();
  const routeAgentPath = searchParams.get('agentPath');
  const routeAgentServer = searchParams.get('server') || undefined;
  const hasSessionFilters =
    location.pathname.startsWith('/external-sessions') &&
    ['workspace', 'agent', 'harness', 'kind'].some((key) => !!searchParams.get(key));

  const { api, connectionConfig, isConnected$ } = useApi();
  const isConnected = use$(isConnected$);
  const queryClient = useQueryClient();
  const importInputRef = useRef<HTMLInputElement>(null);
  const searchInputRef = useRef<HTMLInputElement>(null);
  const searchButtonRef = useRef<HTMLButtonElement>(null);
  const [searchOpen, setSearchOpen] = useState(false);
  useEffect(() => {
    if (searchOpen) searchInputRef.current?.focus();
  }, [searchOpen]);
  const handleSearchOpenChange = useCallback((open: boolean) => {
    setSearchOpen(open);
    if (!open) searchButtonRef.current?.focus();
  }, []);
  const demoMode = isDemoMode();

  // Navigation state - agents/workspaces show chat sidebar content
  const currentSection = location.pathname.startsWith('/tasks') ? 'tasks' : 'chat';

  // Servers without a session provider answer /api/v2/external-sessions with 503
  // on every chat load (gptme/gptme#4112). Read the capability flag from
  // GET /api/v2 and only ask for the catalog when it is on. Default retries
  // cover a transient lookup failure; the short staleTime means a reconnect
  // (the query is re-enabled when isConnected flips back) re-reads the flag,
  // so a server restarted with a different provider is picked up.
  const { data: serverInfo } = useQuery({
    queryKey: [
      'server-info',
      connectionConfig.baseUrl,
      conversationsCredentialsScope(connectionConfig),
    ],
    queryFn: () => api.getServerInfo(),
    enabled: isConnected && !demoMode,
    staleTime: 60 * 1000,
  });
  const hasExternalSessionCatalog = serverInfo?.capabilities?.external_session_catalog === true;

  // Use the same projection as Sessions; adapt only the legacy row-renderer
  // shape. Native sessions already come from the conversation list. The inline
  // list is deliberately capped at 50 (ConversationList's rendering budget);
  // the Sessions page exposes the full inventory and pagination.
  const { data: sidebarCatalog } = useQuery({
    queryKey: [
      'sidebar-session-catalog',
      api.baseUrl,
      conversationsCredentialsScope(connectionConfig),
      selectedWorkspace,
      routeAgentPath,
      routeAgentServer,
      selectedAgent?.path,
      selectedAgent?.serverId,
    ],
    queryFn: () =>
      api.getSessionCatalog({
        days: 30,
        kind: 'external',
        limit: 50,
        workspace: !routeAgentPath && selectedWorkspace ? selectedWorkspace : undefined,
        agent: routeAgentPath || selectedAgent?.path || undefined,
      }),
    enabled:
      isConnected &&
      currentSection === 'chat' &&
      hasExternalSessionCatalog &&
      (!routeAgentServer || routeAgentServer === activeServerId) &&
      (!selectedAgent?.serverId || selectedAgent.serverId === activeServerId),
    staleTime: 60 * 1000,
    retry: false,
  });

  const externalSessions: ExternalSessionCatalogItem[] | undefined = sidebarCatalog?.sessions
    .filter((session) => session.route.kind === 'external')
    .map((session) => ({
      id: session.route.id,
      session_id: session.source.session_id,
      harness: session.harness,
      session_name: session.name,
      project: session.workspace.path,
      model: session.model,
      started_at: session.started_at,
      last_activity: session.last_activity,
      capabilities: [],
      trajectory_path: '',
    }));

  const handleSelectExternal = useCallback(
    (id: string) => {
      navigate(`/chat?external=${encodeURIComponent(id)}`);
    },
    [navigate]
  );

  // Filter state for tasks
  const [selectedTargetTypes, setSelectedTargetTypes] = useState<Set<string>>(new Set(['all']));
  const [showFilters, setShowFilters] = useState(false);

  // Filter conversations based on selected workspace and agent
  const filteredConversations = useMemo(() => {
    let filtered = conversations;

    // A deep-linked agent filter is authoritative; stale workspace/store filters
    // must not hide that agent's conversations or merge same-named agents.
    if (routeAgentPath) {
      return filtered.filter((conv) =>
        matchesAgent(conv, { path: routeAgentPath, serverId: routeAgentServer })
      );
    }
    if (selectedWorkspace) {
      filtered = filtered.filter((conv) =>
        selectedWorkspace === 'unknown' ? !conv.workspace : conv.workspace === selectedWorkspace
      );
    }

    if (selectedAgent) {
      filtered = filtered.filter((conv) =>
        matchesAgent(conv, {
          path: selectedAgent.path,
          serverId: selectedAgent.serverId,
        })
      );
    }

    return filtered;
  }, [conversations, selectedWorkspace, selectedAgent, routeAgentPath, routeAgentServer]);

  // Filter and sort tasks
  const sortedTasks = useMemo(() => {
    // Filter by target type
    let filtered = tasks;
    if (!selectedTargetTypes.has('all')) {
      filtered = tasks.filter((task) => selectedTargetTypes.has(task.target_type));
    }

    // Sort by status
    return [...filtered].sort((a, b) => {
      const statusOrder = { active: 0, pending: 1, failed: 2, completed: 3 };
      return statusOrder[a.status] - statusOrder[b.status];
    });
  }, [tasks, selectedTargetTypes]);

  const handleNewConversation = () => {
    navigate(appRoute('/chat'));
  };

  const handleImportConversation = useCallback(
    async (file: File) => {
      if (!isConnected) {
        toast.error('Connect to a gptme server before importing a conversation');
        return;
      }

      try {
        const imported = parseConversationImportJSON(await file.text());
        const conversationId = generateConversationId();
        let restoredName = !imported.name;

        await api.createConversation(conversationId, imported.messages);

        let workspace = '.';
        if (imported.name) {
          try {
            const currentConfig = await api.getChatConfig(conversationId);
            workspace = currentConfig.chat.workspace || '.';
            await api.updateChatConfig(conversationId, {
              ...currentConfig,
              chat: {
                ...currentConfig.chat,
                name: imported.name,
              },
            });
            restoredName = true;
          } catch (error) {
            console.warn(
              '[UnifiedSidebar] Imported conversation but failed to restore the name:',
              error
            );
          }
        }

        initConversation(conversationId, {
          id: conversationId,
          name: imported.name || displayNameFromId(conversationId),
          log: imported.messages,
          logfile: conversationId,
          branches: {},
          workspace,
        });

        await queryClient.invalidateQueries({
          queryKey: conversationsQueryKey(connectionConfig.baseUrl),
        });

        toast.success(
          restoredName
            ? 'Conversation imported'
            : 'Conversation imported, but the conversation name could not be restored'
        );
        onSelectConversation(conversationId);
      } catch (error) {
        toast.error(error instanceof Error ? error.message : 'Failed to import conversation');
      }
    },
    [api, connectionConfig.baseUrl, isConnected, onSelectConversation, queryClient]
  );

  const handleImportChange = useCallback(
    (event: ChangeEvent<HTMLInputElement>) => {
      const file = event.target.files?.[0];
      event.target.value = '';
      if (!file) return;
      void handleImportConversation(file);
    },
    [handleImportConversation]
  );

  // Content for the selected section only (navigation is handled by SidebarIcons)
  return (
    <div className="flex h-full flex-col">
      <input
        ref={importInputRef}
        type="file"
        accept=".json,application/json"
        className="hidden"
        aria-label="Import conversation JSON"
        onChange={handleImportChange}
      />
      {/* Chats Section Header */}
      {currentSection === 'chat' && (
        <div className="flex items-center gap-2 bg-background px-2 py-1.5">
          <span className="ml-1 text-[13px] font-medium">Chats</span>
          {(selectedWorkspace || selectedAgent || routeAgentPath || hasSessionFilters) && (
            <TooltipProvider>
              <Tooltip>
                <TooltipTrigger asChild>
                  <Button
                    variant="ghost"
                    size="icon"
                    className="h-5 w-5 text-muted-foreground"
                    onClick={() => {
                      setCatalogWorkspace('');
                      selectedAgent$.set(null);
                      const params = new URLSearchParams(searchParams);
                      params.delete('agentPath');
                      if (location.pathname.startsWith('/external-sessions')) {
                        for (const key of ['workspace', 'agent', 'harness', 'kind']) {
                          params.delete(key);
                        }
                      }
                      setSearchParams(params);
                    }}
                    aria-label="Clear filters"
                  >
                    <Filter className="h-3 w-3" />
                  </Button>
                </TooltipTrigger>
                <TooltipContent>
                  Filtered by{' '}
                  {[
                    routeAgentPath
                      ? `agent: ${routeAgentPath}`
                      : selectedAgent && `agent: ${selectedAgent.name}`,
                    selectedWorkspace && `workspace: ${selectedWorkspace.split('/').pop()}`,
                  ]
                    .filter(Boolean)
                    .join(', ')}{' '}
                  — click to clear
                </TooltipContent>
              </Tooltip>
            </TooltipProvider>
          )}
          <div className="flex-1" />
          <TooltipProvider>
            <Tooltip>
              <TooltipTrigger asChild>
                <Button
                  ref={searchButtonRef}
                  variant="ghost"
                  size="icon"
                  className="h-6 w-6"
                  onClick={() => {
                    setSearchOpen(true);
                    searchInputRef.current?.focus();
                  }}
                  aria-label="Search conversations"
                >
                  <Search className="h-4 w-4" />
                </Button>
              </TooltipTrigger>
              <TooltipContent side="right" className="pointer-events-none max-w-64">
                Search conversations (/ or Alt+F); command palette: Cmd+K / Ctrl+K
              </TooltipContent>
            </Tooltip>
            <Tooltip>
              <TooltipTrigger asChild>
                <Button
                  variant="ghost"
                  size="icon"
                  className="h-6 w-6 aria-disabled:opacity-50"
                  onClick={() => {
                    if (isConnected) importInputRef.current?.click();
                  }}
                  aria-label="Import conversation JSON"
                  aria-disabled={!isConnected}
                >
                  <Upload className="h-4 w-4" />
                </Button>
              </TooltipTrigger>
              <TooltipContent side="right" className="pointer-events-none">
                {isConnected ? 'Import conversation JSON' : 'Connect to import conversation JSON'}
              </TooltipContent>
            </Tooltip>
            <Tooltip>
              <TooltipTrigger asChild>
                <Button
                  variant="ghost"
                  size="icon"
                  className="h-6 w-6"
                  onClick={handleNewConversation}
                  aria-label="New conversation"
                >
                  <PenSquare className="h-4 w-4" />
                </Button>
              </TooltipTrigger>
              <TooltipContent side="right" className="pointer-events-none">
                New conversation
              </TooltipContent>
            </Tooltip>
          </TooltipProvider>
        </div>
      )}
      {/* Tasks Section Header */}
      {currentSection === 'tasks' && (
        <>
          <div className="flex items-center gap-2 bg-background px-2 py-1.5">
            <span className="ml-1 text-[13px] font-medium">Tasks</span>
            <div className="flex-1" />
            <Button
              variant="ghost"
              size="icon"
              className="h-6 w-6"
              onClick={() => setShowFilters(!showFilters)}
              aria-label={showFilters ? 'Hide filters' : 'Show filters'}
            >
              <Filter className="h-4 w-4" />
            </Button>
            {!demoMode && (
              <Button
                variant="ghost"
                size="icon"
                className="h-6 w-6"
                onClick={onCreateTask}
                aria-label="Create task"
              >
                <Plus className="h-4 w-4" />
              </Button>
            )}
          </div>

          {demoMode && (
            <p className="px-3 pb-2 text-xs text-muted-foreground">
              Task creation requires a live gptme server.
            </p>
          )}

          {/* Task Filters */}
          {showFilters && (
            <div className="border-b bg-muted/30 p-2">
              <div className="flex flex-wrap gap-1">
                {(['all', 'pr', 'email', 'tweet', 'stdout'] as const).map((type) => {
                  const isSelected = selectedTargetTypes.has(type);
                  return (
                    <Button
                      key={type}
                      variant={isSelected ? 'default' : 'outline'}
                      size="sm"
                      className="h-7 px-2 text-xs"
                      onClick={() => {
                        const newTypes = new Set(selectedTargetTypes);
                        if (type === 'all') {
                          setSelectedTargetTypes(new Set(['all']));
                        } else {
                          newTypes.delete('all');
                          if (isSelected) {
                            newTypes.delete(type);
                            if (newTypes.size === 0) {
                              setSelectedTargetTypes(new Set(['all']));
                            } else {
                              setSelectedTargetTypes(newTypes);
                            }
                          } else {
                            newTypes.add(type);
                            setSelectedTargetTypes(newTypes);
                          }
                        }
                      }}
                    >
                      {type === 'all'
                        ? 'All'
                        : type === 'pr'
                          ? 'PR'
                          : type.charAt(0).toUpperCase() + type.slice(1)}
                    </Button>
                  );
                })}
              </div>
            </div>
          )}
        </>
      )}

      {/* Content Lists - fills available space */}
      <div className="flex min-h-0 flex-1 flex-col">
        <div className="flex-1 overflow-y-auto">
          {/* Conversations Section */}
          {currentSection === 'chat' && (
            <ConversationList
              conversations={filteredConversations}
              searchOpen={searchOpen}
              onSearchOpenChange={handleSearchOpenChange}
              searchInputRef={searchInputRef}
              selectedId$={selectedConversationId$}
              onSelect={onSelectConversation}
              isLoading={conversationsLoading}
              isFetching={conversationsFetching}
              isError={conversationsError}
              error={conversationsErrorObj}
              onRetry={onConversationsRetry}
              fetchNextPage={fetchNextPage}
              hasNextPage={hasNextPage}
              showServerLabels={showServerLabels}
              onOpenInSplitView={onOpenInSplitView}
              externalSessions={externalSessions}
              onSelectExternal={handleSelectExternal}
              selectedExternalId={selectedExternalId}
            />
          )}

          {currentSection === 'chat' && sidebarCatalog && sidebarCatalog.total > 50 && (
            <Button
              variant="link"
              size="sm"
              className="w-full"
              onClick={() => {
                const params = new URLSearchParams({
                  kind: 'external',
                  workspace: routeAgentPath ? '' : selectedWorkspace,
                });
                const agent = routeAgentPath || selectedAgent?.path;
                if (agent) params.set('agent', agent);
                navigate(`/external-sessions?${params}`);
              }}
            >
              View all {sidebarCatalog.total} external sessions
            </Button>
          )}

          {/* Tasks Section */}
          {currentSection === 'tasks' && (
            <div>
              <div className="p-2">
                {isConnected && tasksError && onTasksRetry && (
                  <Card className="mb-4 border-red-200 bg-red-50">
                    <CardContent className="p-3">
                      <p className="text-sm text-red-700">Failed to load tasks</p>
                      <Button size="sm" variant="outline" onClick={onTasksRetry} className="mt-2">
                        Retry
                      </Button>
                    </CardContent>
                  </Card>
                )}

                {(!isConnected || (!tasksLoading && !tasksError && tasks.length === 0)) && (
                  <div className="py-8 text-center">
                    <GitBranch className="mx-auto mb-2 h-8 w-8 text-muted-foreground opacity-50" />
                    <p className="text-sm text-muted-foreground">
                      {isConnected ? 'No tasks yet' : 'Connect to a gptme server to view tasks.'}
                    </p>
                  </div>
                )}

                {isConnected &&
                  sortedTasks
                    .slice(0, 20)
                    .map((task) => (
                      <TaskListItem
                        key={task.id}
                        task={task}
                        isSelected={selectedTaskId === task.id}
                        onClick={() => onSelectTask(task)}
                      />
                    ))}
              </div>
            </div>
          )}
        </div>

        {/* Agents and Workspaces now have their own views via sidebar icons */}
      </div>
    </div>
  );
};
