import { useEffect, useState, useMemo, useCallback, useRef } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import {
  CommandDialog,
  CommandEmpty,
  CommandGroup,
  CommandInput,
  CommandItem,
  CommandList,
  CommandSeparator,
} from './ui/command';
import {
  Settings,
  Plus,
  FileText,
  Users,
  Sparkles,
  Home,
  MessageSquare,
  Download,
  Clipboard,
} from 'lucide-react';
import { FOUND_IN_TEXT, SEARCH_OLDER, TextHitLines, withoutTextHits } from './TextSearchResults';
import { useApi } from '@/contexts/ApiContext';
import { useTextSearch } from '@/hooks/useTextSearch';
import { openHit } from '@/utils/openAtMessage';
import type { ConversationSummary } from '@/types/conversation';
import { use$ } from '@legendapp/state/react';
import { conversations$, selectedConversation$ } from '@/stores/conversations';
import { demoConversations } from '@/democonversations';
import { commandPaletteOpen$ } from '@/stores/commandPalette';
import { getClientForServer } from '@/stores/serverClients';
import {
  exportConversationAsMarkdown,
  exportConversationAsJSON,
  copyConversationToClipboard,
  getExportableMessages,
  loadExportLog,
  reportDownloadOutcome,
} from '@/utils/exportConversation';
import { appRoute, chatRoute } from '@/utils/routes';
import { isDemoMode } from '@/utils/connectionConfig';
import { toast } from 'sonner';

interface CommandAction {
  id: string;
  label: string;
  description?: string;
  icon: React.ReactNode;
  keywords: string[];
  action: () => void;
  group: string;
}

interface CopyTrajectoryOptions {
  includeThinking: boolean;
  includeTools: boolean;
  successMessage: string;
}

export function CommandPalette() {
  const [open, setOpenState] = useState(false);
  const [search, setSearch] = useState('');
  const [conversationSearch, setConversationSearch] = useState<{
    query: string;
    results: ConversationSummary[];
  }>({ query: '', results: [] });
  const [isSearching, setIsSearching] = useState(false);
  const navigate = useNavigate();
  const location = useLocation();
  const { api, getClient } = useApi();
  const searchTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  // Sync open state bidirectionally with the observable (for external control, e.g. MenuBar search button)
  const setOpen = useCallback((value: boolean) => {
    setOpenState(value);
    commandPaletteOpen$.set(value);
  }, []);

  useEffect(() => {
    return commandPaletteOpen$.onChange(({ value }) => {
      setOpenState(value);
    });
  }, []);

  // Toggle command palette with Cmd+K or Ctrl+K; close on Escape.
  // The Escape handler is explicit because cmdk v1 intercepts the key at the
  // element level before Radix UI Dialog's DismissableLayer sees it.
  useEffect(() => {
    const down = (e: KeyboardEvent) => {
      if (e.key === 'k' && (e.metaKey || e.ctrlKey)) {
        e.preventDefault();
        setOpenState((prev) => {
          const next = !prev;
          commandPaletteOpen$.set(next);
          return next;
        });
      } else if (e.key === 'Escape') {
        setOpen(false);
      }
    };

    document.addEventListener('keydown', down);
    return () => document.removeEventListener('keydown', down);
  }, [setOpen]);

  // Alt+N — new conversation (skip when typing in an input)
  useEffect(() => {
    const down = (e: KeyboardEvent) => {
      if (e.code !== 'KeyN' || !e.altKey || e.metaKey || e.ctrlKey) return;
      const target = e.target as HTMLElement | null;
      if (
        target instanceof HTMLInputElement ||
        target instanceof HTMLTextAreaElement ||
        target?.isContentEditable
      ) {
        return;
      }
      e.preventDefault();
      navigate(appRoute('/'));
      setOpen(false);
    };
    document.addEventListener('keydown', down);
    return () => document.removeEventListener('keydown', down);
  }, [navigate, setOpen]);

  const textSearch = useTextSearch(open ? search : '');
  const currentConversationResults =
    conversationSearch.query === search ? conversationSearch.results : [];
  const titleResults = withoutTextHits(currentConversationResults, textSearch);

  // Reset search when closing
  useEffect(() => {
    if (!open) {
      setSearch('');
      setConversationSearch({ query: '', results: [] });
      setIsSearching(false);
    }
  }, [open]);

  // Debounced conversation search
  useEffect(() => {
    if (searchTimerRef.current) {
      clearTimeout(searchTimerRef.current);
    }

    if (!search || search.length < 2) {
      setConversationSearch({ query: '', results: [] });
      setIsSearching(false);
      return;
    }

    let cancelled = false;
    setIsSearching(true);
    const currentSearch = search;
    searchTimerRef.current = setTimeout(async () => {
      try {
        const results = await api.searchConversations(currentSearch, 10);
        if (!cancelled) {
          setConversationSearch({ query: currentSearch, results });
        }
      } catch {
        if (!cancelled) {
          setConversationSearch({ query: currentSearch, results: [] });
        }
      } finally {
        if (!cancelled) {
          setIsSearching(false);
        }
      }
    }, 200);

    return () => {
      cancelled = true;
      if (searchTimerRef.current) {
        clearTimeout(searchTimerRef.current);
      }
    };
  }, [search, api]);

  const copyTrajectory = useCallback(
    async ({ includeThinking, includeTools, successMessage }: CopyTrajectoryOptions) => {
      const convId = selectedConversation$.get();
      if (!convId) {
        toast.error('No messages to copy');
        return;
      }

      try {
        const serverId = new URLSearchParams(location.search).get('server');
        const isDemo = isDemoMode() && demoConversations.some(({ id }) => id === convId);
        if (!isDemo && serverId && !getClientForServer(serverId)) {
          toast.error('Server not found');
          return;
        }
        const storeConv = conversations$.get(convId);
        // Remove the action before awaiting history or clipboard writes to prevent repeat selections.
        setOpen(false);
        const loaded = await loadExportLog({
          conversationId: convId,
          loadedLog: storeConv?.data?.log?.peek() ?? [],
          hasMoreBefore: storeConv?.hasMoreBefore?.peek() ?? false,
          client: serverId ? getClient(serverId) : api,
          isDemo,
          serverId,
        });
        if (!loaded) return;
        if (!loaded.messages.length) {
          toast.error('No messages to copy');
          return;
        }
        await copyConversationToClipboard(loaded.name, loaded.messages, {
          includeThinking,
          includeTools,
        });
        toast.success(successMessage);
      } catch {
        toast.error('Failed to copy to clipboard');
      }
    },
    [api, getClient, location.search, setOpen]
  );

  const exportConversation = useCallback(
    async (format: 'markdown' | 'json') => {
      const convId = selectedConversation$.get();
      if (!convId) {
        toast.error('No messages to export');
        return;
      }
      const serverId = new URLSearchParams(location.search).get('server');
      const isDemo = isDemoMode() && demoConversations.some(({ id }) => id === convId);
      if (!isDemo && serverId && !getClientForServer(serverId)) {
        toast.error('Server not found');
        return;
      }
      const client = serverId ? getClient(serverId) : api;
      const storeConv = conversations$.get(convId);
      const loadedLog = storeConv?.data?.log?.peek() ?? [];
      const hasMoreBefore = storeConv?.hasMoreBefore?.peek() ?? false;
      // Remove the action before awaiting the full-history fetch to prevent repeat selections.
      setOpen(false);
      const loaded = await loadExportLog({
        conversationId: convId,
        loadedLog,
        hasMoreBefore,
        client,
        isDemo,
        serverId,
      });
      if (!loaded) return;
      if (!loaded.messages.length) {
        toast.error('No messages to export');
        return;
      }
      if (format === 'markdown') {
        const exportableMessages = getExportableMessages(loaded.messages);
        if (!exportableMessages.length) {
          toast.error('No visible messages to export');
          return;
        }
        reportDownloadOutcome(
          exportConversationAsMarkdown(convId, loaded.name, exportableMessages),
          'Exported as Markdown'
        );
      } else {
        reportDownloadOutcome(
          exportConversationAsJSON(convId, loaded.name, loaded.messages),
          'Exported as JSON'
        );
      }
    },
    [api, getClient, location.search, setOpen]
  );

  // Track selected conversation reactively so the actions memo recomputes when it changes.
  // Without this, the copy-trajectory commands won't appear after navigating to a
  // conversation post-mount (memo stays stale because selectedConversation$ is not a dep).
  const selectedConvId = use$(selectedConversation$);

  // Define available actions
  const actions = useMemo<CommandAction[]>(
    () => [
      {
        id: 'new-conversation',
        label: 'New Conversation',
        description: 'Start a new chat',
        icon: <Plus className="mr-2 h-4 w-4" />,
        keywords: ['new', 'chat', 'conversation', 'create'],
        action: () => {
          navigate(appRoute('/'));
          setOpen(false);
        },
        group: 'Actions',
      },
      {
        id: 'create-agent',
        label: 'Create Agent',
        description: 'Set up a new AI agent',
        icon: <Sparkles className="mr-2 h-4 w-4" />,
        keywords: ['agent', 'create', 'new', 'ai'],
        action: () => {
          navigate(appRoute('/agents'));
          setOpen(false);
        },
        group: 'Actions',
      },
      {
        id: 'settings',
        label: 'Settings',
        description: 'Configure application',
        icon: <Settings className="mr-2 h-4 w-4" />,
        keywords: ['settings', 'preferences', 'config'],
        action: () => {
          setOpen(false);
          navigate(appRoute('/settings'));
        },
        group: 'Navigation',
      },
      {
        id: 'home',
        label: 'Home',
        description: 'Go to home page',
        icon: <Home className="mr-2 h-4 w-4" />,
        keywords: ['home', 'main'],
        action: () => {
          navigate(appRoute('/'));
          setOpen(false);
        },
        group: 'Navigation',
      },
      {
        id: 'workspaces',
        label: 'Workspaces',
        description: 'Manage workspaces',
        icon: <FileText className="mr-2 h-4 w-4" />,
        keywords: ['workspace', 'folder', 'project'],
        action: () => {
          navigate(appRoute('/workspaces'));
          setOpen(false);
        },
        group: 'Navigation',
      },
      {
        id: 'agents',
        label: 'Agents',
        description: 'View all agents',
        icon: <Users className="mr-2 h-4 w-4" />,
        keywords: ['agents', 'list', 'view'],
        action: () => {
          navigate(appRoute('/agents'));
          setOpen(false);
        },
        group: 'Navigation',
      },
      // Conversation-specific actions (only when a conversation is selected)
      ...(selectedConvId
        ? [
            {
              id: 'copy-trajectory-markdown',
              label: 'Copy trajectory as Markdown',
              description: 'Copy whole conversation without thinking or tool output',
              icon: <Clipboard className="mr-2 h-4 w-4" />,
              keywords: ['copy', 'clipboard', 'trajectory', 'markdown', 'transcript', 'share'],
              action: () =>
                copyTrajectory({
                  includeThinking: false,
                  includeTools: false,
                  successMessage: 'Trajectory copied to clipboard',
                }),
              group: 'Conversation',
            },
            {
              id: 'copy-trajectory-markdown-full',
              label: 'Copy trajectory as Markdown (full)',
              description: 'Copy whole conversation including thinking and tool output',
              icon: <Clipboard className="mr-2 h-4 w-4" />,
              keywords: [
                'copy',
                'clipboard',
                'trajectory',
                'markdown',
                'full',
                'tools',
                'thinking',
              ],
              action: () =>
                copyTrajectory({
                  includeThinking: true,
                  includeTools: true,
                  successMessage: 'Full trajectory copied to clipboard',
                }),
              group: 'Conversation',
            },
            {
              id: 'export-markdown',
              label: 'Export as Markdown',
              description: 'Download current conversation as .md',
              icon: <Download className="mr-2 h-4 w-4" />,
              keywords: ['export', 'download', 'markdown', 'save', 'share'],
              action: () => exportConversation('markdown'),
              group: 'Conversation',
            },
            {
              id: 'export-json',
              label: 'Export as JSON',
              description: 'Download current conversation as .json',
              icon: <Download className="mr-2 h-4 w-4" />,
              keywords: ['export', 'download', 'json', 'save', 'data'],
              action: () => exportConversation('json'),
              group: 'Conversation',
            },
          ]
        : []),
    ],
    [navigate, setOpen, copyTrajectory, exportConversation, selectedConvId]
  );

  // Filter actions based on search query
  const filteredActions = useMemo(() => {
    if (!search) return actions;

    const searchLower = search.toLowerCase();
    return actions.filter((action) => {
      if (action.label.toLowerCase().includes(searchLower)) return true;
      if (action.description?.toLowerCase().includes(searchLower)) return true;
      return action.keywords.some((keyword) => keyword.toLowerCase().includes(searchLower));
    });
  }, [search, actions]);

  // Group filtered actions by category
  const groupedActions = useMemo(() => {
    const groups = new Map<string, CommandAction[]>();
    filteredActions.forEach((action) => {
      const group = groups.get(action.group) || [];
      group.push(action);
      groups.set(action.group, group);
    });
    return Array.from(groups.entries());
  }, [filteredActions]);

  // Handle action execution
  const handleSelect = useCallback((action: CommandAction) => {
    action.action();
  }, []);

  // Format relative time for conversation results
  const formatRelativeTime = useCallback((timestamp: number) => {
    const now = Date.now() / 1000;
    const diff = now - timestamp;
    if (diff < 60) return 'just now';
    if (diff < 3600) return `${Math.floor(diff / 60)}m ago`;
    if (diff < 86400) return `${Math.floor(diff / 3600)}h ago`;
    if (diff < 604800) return `${Math.floor(diff / 86400)}d ago`;
    return new Date(timestamp * 1000).toLocaleDateString();
  }, []);

  // Strip leading date prefix from conversation name (matches ConversationList behavior)
  const stripDatePrefix = useCallback((name: string) => {
    return name.replace(/^\d{4}-\d{2}-\d{2}[- ]?/, '');
  }, []);

  return (
    // The lists below are already filtered. A second filter here would drop the
    // conversations that the server found by their text.
    <CommandDialog open={open} onOpenChange={setOpen} shouldFilter={false}>
      <CommandInput
        placeholder="Type a command or search conversations..."
        value={search}
        onValueChange={setSearch}
      />
      <CommandList>
        <CommandEmpty>
          {isSearching || textSearch.isSearching ? 'Searching...' : 'No results found.'}
        </CommandEmpty>

        {/* Conversation search results */}
        {titleResults.length > 0 && (
          <>
            <CommandGroup heading="Conversations">
              {titleResults.map((conv) => (
                <CommandItem
                  key={`conv-${conv.id}`}
                  value={`conv-${conv.id} ${conv.name}`}
                  onSelect={() => {
                    navigate(chatRoute(conv.id));
                    setOpen(false);
                  }}
                >
                  <MessageSquare className="mr-2 h-4 w-4" />
                  <div className="flex flex-1 flex-col overflow-hidden">
                    <span className="truncate">{stripDatePrefix(conv.name)}</span>
                    <span className="text-xs text-muted-foreground">
                      {conv.messages ?? 0} messages · {formatRelativeTime(conv.modified)}
                    </span>
                  </div>
                </CommandItem>
              ))}
            </CommandGroup>
            {groupedActions.length > 0 && <CommandSeparator />}
          </>
        )}

        {(textSearch.hits.length > 0 || textSearch.hasOlder) && (
          <>
            <CommandGroup heading={FOUND_IN_TEXT}>
              {textSearch.hits.map((hit) => (
                <CommandItem
                  key={`text-${hit.id}`}
                  value={`text-${hit.id}`}
                  onSelect={() => {
                    openHit(navigate, hit, textSearch.query);
                    setOpen(false);
                  }}
                >
                  <MessageSquare className="mr-2 h-4 w-4" />
                  <TextHitLines hit={hit} />
                </CommandItem>
              ))}
              {textSearch.hasOlder && (
                <CommandItem
                  value="text-search-older"
                  disabled={textSearch.isSearching}
                  onSelect={textSearch.searchOlder}
                >
                  {textSearch.isSearching ? 'Searching...' : SEARCH_OLDER}
                </CommandItem>
              )}
            </CommandGroup>
            {groupedActions.length > 0 && <CommandSeparator />}
          </>
        )}

        {/* Static actions */}
        {groupedActions.map(([groupName, groupActions], index) => (
          <div key={groupName}>
            {index > 0 && <CommandSeparator />}
            <CommandGroup heading={groupName}>
              {groupActions.map((action) => (
                <CommandItem
                  key={action.id}
                  value={action.id}
                  onSelect={() => handleSelect(action)}
                >
                  {action.icon}
                  <div className="flex flex-col">
                    <span>{action.label}</span>
                    {action.description && (
                      <span className="text-xs text-muted-foreground">{action.description}</span>
                    )}
                  </div>
                </CommandItem>
              ))}
            </CommandGroup>
          </div>
        ))}
      </CommandList>
    </CommandDialog>
  );
}
