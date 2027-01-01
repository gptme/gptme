import { Loader2, Search, BookOpen, X, Star, ArrowUpDown, Layers } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Badge } from '@/components/ui/badge';
import { useApi } from '@/contexts/ApiContext';
import { useEmbeddedContext } from '@/contexts/EmbeddedContext';
import { isDefaultLocalServerUrl } from '@/utils/localServer';
import { useConnectionStatus } from '@/hooks/useConnectionStatus';
import { useTextSearch } from '@/hooks/useTextSearch';
import { openHit } from '@/utils/openAtMessage';
import { groupByDate, getRelativeTimeString } from '@/utils/time';
import { demoConversations } from '@/democonversations';
import {
  exportConversationAsMarkdown,
  exportConversationAsJSON,
  getExportableMessages,
  reportDownloadOutcome,
} from '@/utils/exportConversation';

import { TextSearchResults, withoutTextHits } from './TextSearchResults';
import { DeleteConversationConfirmationDialog } from './DeleteConversationConfirmationDialog';
import {
  ConversationItem,
  getConversationKey,
  getConversationName,
  storeEntryOwnedByRow,
} from './ConversationItem';

import { useConversationMetadata } from '@/hooks/useConversationMetadata';
import { conversationsQueryKey } from '@/hooks/useConversationsInfiniteQuery';
import { getClientForServer } from '@/stores/serverClients';
import { useQueryClient } from '@tanstack/react-query';
import type { ConversationSummary, Message, TextHit } from '@/types/conversation';
import type { ExternalSessionCatalogItem } from '@/types/api';
import { type FC, type RefObject, useRef, useEffect, useState, useCallback } from 'react';
import { useNavigate, useSearchParams } from 'react-router-dom';
import { use$ } from '@legendapp/state/react';
import { type Observable } from '@legendapp/state';
import { conversations$ } from '@/stores/conversations';
import { serverRegistry$ } from '@/stores/servers';
import { getClientGeneration } from '@/utils/api';
import { toast } from 'sonner';

const HARNESS_LABELS: Record<string, string> = {
  'claude-code': 'CC',
  gptme: 'gptme',
  codex: 'Codex',
  copilot: 'Copilot',
};

type SortBy = 'recent' | 'longest' | 'alpha';
const SORT_STORAGE_KEY = 'gptme:conv-sort';
const SORT_VALUES: SortBy[] = ['recent', 'longest', 'alpha'];

function readSortPreference(): SortBy {
  try {
    const raw = localStorage.getItem(SORT_STORAGE_KEY);
    return (SORT_VALUES.includes(raw as SortBy) ? raw : 'recent') as SortBy;
  } catch {
    return 'recent';
  }
}

function writeSortPreference(value: SortBy): void {
  try {
    localStorage.setItem(SORT_STORAGE_KEY, value);
  } catch {
    // Silently ignore storage errors (restricted environments, quota exceeded)
  }
}

const SHOW_EXTERNAL_KEY = 'gptme:show-external-sessions';

// The end-of-list message only helps when the list was long enough to paginate
// (first page is 50). Short lists and filtered views are trivially "all there is".
const END_MESSAGE_MIN_CONVERSATIONS = 50;

function readShowExternal(): boolean {
  try {
    return localStorage.getItem(SHOW_EXTERNAL_KEY) === 'true';
  } catch {
    return false;
  }
}

function writeShowExternal(value: boolean): void {
  try {
    localStorage.setItem(SHOW_EXTERNAL_KEY, value ? 'true' : 'false');
  } catch {
    // Silently ignore storage errors
  }
}

interface Props {
  conversations: ConversationSummary[];
  onSelect: (id: string, serverId?: string) => void;
  isLoading?: boolean;
  isFetching?: boolean;
  isError?: boolean;
  error?: Error;
  onRetry?: () => void;
  fetchNextPage: () => void;
  hasNextPage?: boolean;
  selectedId$?: Observable<string | null>;
  showServerLabels?: boolean;
  onOpenInSplitView?: (conversationId: string) => void;
  externalSessions?: ExternalSessionCatalogItem[];
  onSelectExternal?: (id: string) => void;
  selectedExternalId?: string;
  searchOpen?: boolean;
  onSearchOpenChange?: (open: boolean) => void;
  searchInputRef?: RefObject<HTMLInputElement | null>;
}

export const ConversationList: FC<Props> = ({
  conversations,
  onSelect,
  isLoading = false,
  isFetching = false,
  isError = false,
  error,
  onRetry,
  fetchNextPage,
  hasNextPage = false,
  selectedId$,
  showServerLabels = false,
  onOpenInSplitView,
  externalSessions,
  onSelectExternal,
  selectedExternalId,
  searchOpen = true,
  onSearchOpenChange,
  searchInputRef,
}) => {
  const { api, getClient, isConnected$, connectionConfig } = useApi();
  const isConnected = use$(isConnected$);
  const connectionStatus = useConnectionStatus();
  const { hideLocalConnectionHelp } = useEmbeddedContext();
  const queryClient = useQueryClient();

  const { toggleStar } = useConversationMetadata();

  const [showStarredOnly, setShowStarredOnly] = useState(false);

  const [sortBy, setSortBy] = useState<SortBy>(readSortPreference);
  const useInfiniteScroll = sortBy === 'recent';
  const handleSortChange = (value: SortBy) => {
    setSortBy(value);
    writeSortPreference(value);
  };

  const [showExternal, setShowExternal] = useState(readShowExternal);
  const handleToggleExternal = () => {
    const next = !showExternal;
    writeShowExternal(next);
    setShowExternal(next);
  };

  // Separately track local star state for optimistic UI updates.
  // Keyed by the scoped server:id tuple, since the same conversation ID can
  // exist independently on two registered servers.
  const [optimisticStars, setOptimisticStars] = useState<Record<string, boolean>>({});

  // Determine effective starred state: optimistic (if set) > server state
  const getIsStarred = useCallback(
    (conv: ConversationSummary) => {
      const key = getConversationKey(conv);
      if (key in optimisticStars) return optimisticStars[key];
      return conv.starred ?? false;
    },
    [optimisticStars]
  );

  // Context menu state. Server identity is part of the delete/rename target so
  // a later confirmation cannot silently fall back to the primary server.
  const [deleteTarget, setDeleteTarget] = useState<{
    id: string;
    name: string;
    serverId?: string;
  } | null>(null);
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [renameValue, setRenameValueState] = useState('');
  // Mirror the controlled input value in a ref. The rename row lives inside a
  // Legend <Computed>, so a submit handler must not rely on a possibly stale
  // render closure for the just-typed value.
  const renameValueRef = useRef('');
  const setRenameValue = useCallback((value: string) => {
    renameValueRef.current = value;
    setRenameValueState(value);
  }, []);
  // Guard against double-submit: onKeyDown(Enter) sets this before onBlur fires
  const renameCommittedRef = useRef(false);
  const localFilterInputRef = useRef<HTMLInputElement>(null);
  const filterInputRef = searchInputRef ?? localFilterInputRef;

  // URL-synced search state: local state for immediate input responsiveness,
  // with debounced writes to ?search= URL param.
  const [searchParams, setSearchParams] = useSearchParams();
  const urlSearch = searchParams.get('search') ?? '';
  const [filterQuery, setFilterQuery] = useState(urlSearch);
  // A message hit does not say whether its conversation is starred.
  const textSearch = useTextSearch(showStarredOnly ? '' : filterQuery);
  const navigate = useNavigate();
  const handleOpenHit = (hit: TextHit) => {
    // Selecting is the owner's business (and closes the drawer on a phone); the
    // entry it leaves in the history then gets the place to stand at.
    onSelect(hit.id, hit.serverId);
    // `openHit` keeps the params `chatRoute` forwards (`demo`) and adds these, as
    // a title row in this list does; passing only `search` here dropped them.
    const queryString = filterQuery ? new URLSearchParams({ search: filterQuery }).toString() : '';
    openHit(navigate, hit, textSearch.query, { queryString, replace: true });
  };
  const filterDebounceRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  // Track our own URL writes to avoid echo-syncing back to local state.
  const prevUrlSearchRef = useRef(urlSearch);

  /**
   * Fetch from the server that owns this sidebar row. The store is keyed only
   * by conversation ID, so its cached log/name may belong to another server
   * with the same ID. The loaded window is never mutated.
   */
  const loadFullExportLog = useCallback(
    async (conv: ConversationSummary): Promise<{ messages: Message[]; name: string } | null> => {
      const servers = serverRegistry$.get().servers;
      const storeConv = conversations$.get(conv.id);
      const cachedGeneration = storeConv?.streamClientGeneration?.peek();
      const cachedOwnerId = storeConv?.serverId?.peek();
      // Prefer the stable owner recorded by useConversation. Legacy entries
      // without it can still recover ownership from the live client identity.
      const ownerId =
        conv.serverId ??
        cachedOwnerId ??
        (typeof cachedGeneration === 'number'
          ? servers.find((server) => getClientGeneration(getClient(server.id)) === cachedGeneration)
              ?.id
          : undefined);
      // getClient() falls back to primary for unknown IDs; validate first.
      if (!ownerId || !servers.some((server) => server.id === ownerId)) {
        toast.error('Cannot export: conversation server is unavailable');
        return null;
      }

      const client = getClient(ownerId);
      // Snapshot the selected branch before awaiting. The store is shared by
      // conversation ID, so verify the owner before trusting its branch. Client
      // replacement (e.g. token refresh) changes generation, not server identity.
      const cacheBelongsToRow =
        cachedOwnerId !== undefined
          ? cachedOwnerId === ownerId
          : typeof cachedGeneration === 'number' &&
            cachedGeneration === getClientGeneration(client);
      const selectedBranch = cacheBelongsToRow
        ? (storeConv?.currentBranch?.peek() ?? 'main')
        : 'main';

      try {
        const full = await client.getConversation(conv.id);
        // Branch logs in the response are complete; the cached window never is.
        // A selected named branch that the fresh response cannot resolve must
        // fail closed rather than silently exporting main instead.
        const branchLog = selectedBranch !== 'main' ? full.branches?.[selectedBranch] : undefined;
        if (selectedBranch !== 'main' && !branchLog) {
          toast.error(`Cannot export: branch "${selectedBranch}" is unavailable`);
          return null;
        }
        return {
          messages: branchLog ?? full.log,
          name: full.name || conv.name || conv.id,
        };
      } catch {
        toast.error('Failed to load full conversation history');
        return null;
      }
    },
    [getClient]
  );

  const handleExportMarkdown = useCallback(
    async (conv: ConversationSummary) => {
      const result = await loadFullExportLog(conv);
      if (!result) return;
      if (result.messages.length === 0) {
        toast.error('No messages to export');
        return;
      }
      reportDownloadOutcome(
        exportConversationAsMarkdown(conv.id, result.name, getExportableMessages(result.messages)),
        'Exported as Markdown'
      );
    },
    [loadFullExportLog]
  );

  const handleExportJSON = useCallback(
    async (conv: ConversationSummary) => {
      const result = await loadFullExportLog(conv);
      if (!result) return;
      if (result.messages.length === 0) {
        toast.error('No messages to export');
        return;
      }
      reportDownloadOutcome(
        exportConversationAsJSON(conv.id, result.name, getExportableMessages(result.messages)),
        'Exported as JSON'
      );
    },
    [loadFullExportLog]
  );

  const handleStartRename = useCallback((conv: ConversationSummary) => {
    // getConversationName is owner-aware: secondary rows never prefill from the
    // primary's bare-ID cache.
    const currentName = getConversationName(conv);
    renameCommittedRef.current = false;
    renameValueRef.current = currentName;
    setRenamingId(getConversationKey(conv));
    setRenameValueState(currentName);
  }, []);

  const handleRenameCancel = useCallback(() => {
    renameCommittedRef.current = true;
    setRenamingId(null);
  }, []);

  const handleRenameSubmit = useCallback(
    async (convId: string, serverId?: string, submittedValue?: string) => {
      if (renameCommittedRef.current) return;
      renameCommittedRef.current = true;

      const trimmed = (submittedValue ?? renameValueRef.current).trim();
      if (!trimmed) {
        setRenamingId(null);
        return;
      }
      // A row carrying a serverId is owned by that server. If the owner has
      // disappeared, fail closed instead of renaming the primary's same-ID log.
      const owner = serverId ? getClientForServer(serverId) : api;
      if (!owner) {
        toast.error('Failed to rename conversation: owning server is no longer available');
        setRenamingId(null);
        return;
      }
      try {
        const currentConfig = await owner.getChatConfig(convId);
        await owner.updateChatConfig(convId, {
          ...currentConfig,
          chat: { ...currentConfig.chat, name: trimmed },
        });
        // `api` is getPrimaryClient() — the *active* server's pooled client,
        // not a fixed primary. The active server's rows are served by the
        // ['conversations', baseUrl] family; every other connected server is
        // served by ['secondary-conversations', serverId]
        // (useMultiServerConversations excludes the active server). So client
        // identity is the family test: owner === api means this row is in the
        // active family, whether that server is the first one or a promoted
        // secondary.
        const isPrimary = owner === api;
        // The global conversation store is keyed by bare ID, so only write the
        // optimistic title when the loaded entry actually belongs to this row —
        // whichever server that is. A secondary chat's loaded name outranks the
        // refreshed list, so skipping this write leaves the row on the old name.
        if (storeEntryOwnedByRow({ id: convId, serverId })) {
          const conv = conversations$.get(convId);
          if (conv?.data) {
            conv.data.name.set(trimmed);
          }
        }
        await queryClient.invalidateQueries({
          queryKey: isPrimary
            ? conversationsQueryKey(owner.baseUrl)
            : ['secondary-conversations', serverId],
        });
        toast.success('Conversation renamed');
      } catch {
        toast.error('Failed to rename conversation');
      }
      setRenamingId(null);
    },
    [api, queryClient]
  );

  // Sync URL → local state on browser back/forward (skip our own debounced writes).
  // Cancel any pending debounced write so a navigation event can't overwrite the new URL.
  useEffect(() => {
    if (prevUrlSearchRef.current !== urlSearch) {
      if (filterDebounceRef.current) clearTimeout(filterDebounceRef.current);
      prevUrlSearchRef.current = urlSearch;
      setFilterQuery(urlSearch);
    }
  }, [urlSearch]);

  // Flush debounce timer on unmount.
  useEffect(() => {
    return () => {
      if (filterDebounceRef.current) clearTimeout(filterDebounceRef.current);
    };
  }, []);

  const handleFilterChange = useCallback(
    (value: string) => {
      setFilterQuery(value);
      if (filterDebounceRef.current) clearTimeout(filterDebounceRef.current);
      filterDebounceRef.current = setTimeout(() => {
        prevUrlSearchRef.current = value;
        setSearchParams(
          (prev) => {
            const next = new URLSearchParams(prev);
            if (value) next.set('search', value);
            else next.delete('search');
            return next;
          },
          { replace: true }
        );
      }, 300);
    },
    [setSearchParams]
  );

  // Refs for infinite scrolling
  const scrollContainerRef = useRef<HTMLDivElement>(null);
  const loadMoreSentinelRef = useRef<HTMLDivElement>(null);
  const observer = useRef<IntersectionObserver | null>(null);
  const isFetchingRef = useRef(isFetching);
  isFetchingRef.current = isFetching;

  // Keep infinite scroll for the date-grouped default view only.
  // Flat sorts use an explicit pager so loaded pages do not reshuffle mid-scroll.
  useEffect(() => {
    if (observer.current) observer.current.disconnect();

    const container = scrollContainerRef.current;
    const sentinel = loadMoreSentinelRef.current;

    if (!useInfiniteScroll || !container || !sentinel || !hasNextPage) {
      return;
    }

    observer.current = new IntersectionObserver(
      (entries) => {
        const entry = entries[0];
        if (entry.isIntersecting && hasNextPage && !isFetchingRef.current) {
          const containerHeight = container.clientHeight;
          const scrollHeight = container.scrollHeight;
          const scrollTop = container.scrollTop;

          const hasScrollableContent = scrollHeight > containerHeight;
          const nearBottom = scrollTop + containerHeight >= scrollHeight - 100;

          if (!hasScrollableContent || nearBottom) {
            console.log('[ConversationList] Loading more conversations...');
            fetchNextPage();
          }
        }
      },
      {
        root: container,
        threshold: 0.1,
        rootMargin: '0px 0px 50px 0px',
      }
    );

    observer.current.observe(sentinel);

    return () => {
      if (observer.current) observer.current.disconnect();
    };
  }, [useInfiniteScroll, hasNextPage, fetchNextPage]); // isFetching accessed via ref to avoid observer recreation

  const searchVisible = searchOpen || filterQuery.length > 0;
  const focusFilter = useCallback(() => {
    onSearchOpenChange?.(true);
    filterInputRef.current?.focus();
    filterInputRef.current?.select();
  }, [onSearchOpenChange, filterInputRef]);

  useEffect(() => {
    const handleFilterShortcut = (e: KeyboardEvent) => {
      if (e.key.toLowerCase() !== 'f' || !e.altKey || e.metaKey || e.ctrlKey) return;
      e.preventDefault();
      focusFilter();
    };

    window.addEventListener('keydown', handleFilterShortcut);
    return () => window.removeEventListener('keydown', handleFilterShortcut);
  }, [focusFilter]);

  useEffect(() => {
    const handleSlashShortcut = (e: KeyboardEvent) => {
      if (e.key !== '/' || e.altKey || e.metaKey || e.ctrlKey || e.shiftKey) return;
      // Don't steal '/' from other focused inputs/textareas/contenteditable
      const active = document.activeElement;
      if (
        active instanceof HTMLInputElement ||
        active instanceof HTMLTextAreaElement ||
        active instanceof HTMLSelectElement ||
        (active instanceof HTMLElement && active.isContentEditable)
      ) {
        return;
      }
      e.preventDefault();
      focusFilter();
    };

    window.addEventListener('keydown', handleSlashShortcut);
    return () => window.removeEventListener('keydown', handleSlashShortcut);
  }, [focusFilter]);

  if (!conversations) {
    return null;
  }

  // Separate demo conversations from real ones
  const demoIds = new Set(demoConversations.map((d) => d.id));
  const realConversations = conversations.filter((c) => !demoIds.has(c.id));
  const demos = conversations.filter((c) => demoIds.has(c.id));
  const hasListControls =
    realConversations.length > 0 ||
    !!(onSelectExternal && externalSessions && externalSessions.length > 0);
  const stickyHeaderOffset = searchVisible
    ? hasListControls
      ? 'top-[68px]'
      : 'top-11'
    : hasListControls
      ? 'top-9'
      : 'top-0';

  const normalizedFilter = filterQuery.trim().toLowerCase();
  const matchesFilter = (conv: ConversationSummary) =>
    !normalizedFilter || getConversationName(conv).toLowerCase().includes(normalizedFilter);

  // Filter by search query AND star state (when showStarredOnly is active)
  const filteredRealConversations = withoutTextHits(
    realConversations.filter((c) => matchesFilter(c) && (!showStarredOnly || getIsStarred(c))),
    textSearch
  );
  const filteredDemos = demos.filter(matchesFilter);
  const hasFilter = normalizedFilter.length > 0;
  const hasNoFilteredMatches =
    (hasFilter || showStarredOnly) &&
    filteredRealConversations.length === 0 &&
    filteredDemos.length === 0;

  // Sort filtered conversations. 'recent' keeps server order (modified desc); others sort flat.
  const sortedRealConversations =
    sortBy === 'recent'
      ? filteredRealConversations
      : filteredRealConversations.slice().sort((a, b) => {
          if (sortBy === 'longest') return (b.messages ?? 0) - (a.messages ?? 0);
          // alpha
          return getConversationName(a).localeCompare(getConversationName(b));
        });

  // Cap external sessions merged into the timeline to avoid unbounded rendering.
  const MAX_EXTERNAL_INLINE = 50;

  // External sessions without a usable timestamp cannot be placed honestly in a date group.
  // Keep them in an undated section instead of manufacturing a January 1970 group.
  const externalAsSummaries: ConversationSummary[] =
    showExternal && externalSessions && onSelectExternal
      ? externalSessions.slice(0, MAX_EXTERNAL_INLINE).map((item) => {
          const modifiedMs = Date.parse(item.last_activity ?? item.started_at ?? '');
          const modified = Number.isFinite(modifiedMs) && modifiedMs > 0 ? modifiedMs / 1000 : 0;
          const label = HARNESS_LABELS[item.harness] ?? item.harness;
          const name = item.session_name ?? item.session_id.slice(0, 8);
          return {
            id: `ext:${item.id}`,
            name,
            modified,
            _externalSession: { id: item.id, harness: item.harness, label },
          } satisfies ConversationSummary;
        })
      : [];
  const datedExternalSummaries = externalAsSummaries.filter((conv) => conv.modified > 0);
  const undatedExternalSummaries = externalAsSummaries.filter((conv) => conv.modified === 0);

  // For 'recent': merge and re-sort so dated external sessions appear in the right timeline position.
  const sortedConversationsWithExternal =
    sortBy === 'recent' && datedExternalSummaries.length > 0
      ? [...sortedRealConversations, ...datedExternalSummaries].sort(
          (a, b) => b.modified - a.modified
        )
      : sortedRealConversations;

  return (
    <div
      ref={scrollContainerRef}
      data-testid="conversation-list"
      className="relative h-full space-y-1 overflow-y-auto overflow-x-hidden"
    >
      {(searchVisible || (!isLoading && !isError && conversations.length > 0)) && (
        <div className="sticky top-0 z-20 bg-background/95 px-2 pb-1 pt-2 backdrop-blur supports-[backdrop-filter]:bg-background/60">
          {searchVisible && (
            <div className="relative">
              <Search className="pointer-events-none absolute left-2 top-1/2 h-4 w-4 -translate-y-1/2 text-muted-foreground" />
              <Input
                ref={filterInputRef}
                value={filterQuery}
                onFocus={() => onSearchOpenChange?.(true)}
                onChange={(e) => handleFilterChange(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Escape') {
                    e.preventDefault();
                    onSearchOpenChange?.(false);
                  }
                }}
                placeholder="Search conversations"
                aria-label="Search conversations"
                className="h-8 pl-8 pr-8 text-sm"
              />
              {filterQuery && (
                <Button
                  type="button"
                  variant="ghost"
                  size="icon"
                  aria-label="Clear conversation search"
                  className="absolute right-1 top-1/2 h-6 w-6 -translate-y-1/2"
                  onClick={() => {
                    onSearchOpenChange?.(true);
                    handleFilterChange('');
                    filterInputRef.current?.focus();
                  }}
                >
                  <X className="h-3.5 w-3.5" />
                </Button>
              )}
            </div>
          )}
          {/* Star filter toggle + sort control + external sessions toggle */}
          {hasListControls && (
            <div className="flex items-center justify-between px-1 pt-1">
              {realConversations.length > 0 ? (
                <button
                  aria-label={
                    showStarredOnly ? 'Starred: show all conversations' : 'All: show starred only'
                  }
                  aria-pressed={showStarredOnly}
                  className={`flex items-center gap-1 rounded px-2 py-0.5 text-xs transition-colors ${
                    showStarredOnly
                      ? 'bg-yellow-500/20 text-yellow-600 dark:text-yellow-400'
                      : 'text-muted-foreground hover:text-foreground'
                  }`}
                  onClick={() => setShowStarredOnly((v) => !v)}
                >
                  <Star className="h-3 w-3" fill={showStarredOnly ? 'currentColor' : 'none'} />
                  {showStarredOnly ? 'Starred' : 'All'}
                </button>
              ) : (
                <div />
              )}
              <div className="flex items-center gap-1">
                {realConversations.length > 0 && (
                  <button
                    aria-label={`Sort conversations: ${sortBy === 'recent' ? 'Recent' : sortBy === 'longest' ? 'Longest' : 'A-Z'} (click to cycle)`}
                    className="flex items-center gap-1 rounded px-2 py-0.5 text-xs text-muted-foreground transition-colors hover:text-foreground"
                    onClick={() => {
                      const next: SortBy =
                        sortBy === 'recent' ? 'longest' : sortBy === 'longest' ? 'alpha' : 'recent';
                      handleSortChange(next);
                    }}
                    title={`Sort: ${sortBy === 'recent' ? 'Recent' : sortBy === 'longest' ? 'Longest' : 'A-Z'} (click to cycle)`}
                  >
                    <ArrowUpDown className="h-3 w-3" />
                    {sortBy === 'recent' ? 'Recent' : sortBy === 'longest' ? 'Longest' : 'A-Z'}
                  </button>
                )}
                {onSelectExternal && externalSessions && externalSessions.length > 0 && (
                  <button
                    aria-label={showExternal ? 'Hide external sessions' : 'Show external sessions'}
                    aria-pressed={showExternal}
                    className={`flex items-center gap-1 rounded px-2 py-0.5 text-xs transition-colors ${
                      showExternal
                        ? 'bg-primary/10 text-primary'
                        : 'text-muted-foreground hover:text-foreground'
                    }`}
                    onClick={handleToggleExternal}
                    title="Toggle external sessions (Claude Code, Codex, etc.)"
                  >
                    <Layers className="h-3 w-3" />
                    Ext
                  </button>
                )}
              </div>
            </div>
          )}
        </div>
      )}
      {isLoading && (
        <div className="flex items-center justify-center px-2 py-4 text-sm text-muted-foreground">
          <Loader2 className="mr-2 h-4 w-4 animate-spin" />
          Loading conversations...
        </div>
      )}
      {!isLoading && isError && (
        <div className="space-y-2 px-2 py-4 text-sm text-destructive">
          <div className="font-medium">Failed to load conversations</div>
          <div className="text-muted-foreground">{error?.message}</div>
          {onRetry && (
            <Button variant="outline" size="sm" onClick={onRetry} className="w-full">
              <Loader2 className="mr-2 h-4 w-4" />
              Retry
            </Button>
          )}
        </div>
      )}
      {!isLoading &&
        !isError &&
        connectionStatus === 'connecting' &&
        conversations.length === 0 && (
          <div
            className="flex items-center justify-center px-2 py-4 text-sm text-muted-foreground"
            data-testid="conversation-list-connecting"
          >
            <Loader2 className="mr-2 h-4 w-4 animate-spin" />
            Connecting…
          </div>
        )}
      {!isLoading &&
        !isError &&
        connectionStatus === 'disconnected' &&
        !(hideLocalConnectionHelp && isDefaultLocalServerUrl(connectionConfig.baseUrl)) &&
        conversations.length === 0 && (
          <div className="px-2 py-2 text-sm text-muted-foreground">
            Not connected to API. Pick a server from the selector in the top bar to load
            conversations.
          </div>
        )}
      {!isLoading && !isError && isConnected && conversations.length === 0 && (
        <div className="px-2 py-2 text-sm text-muted-foreground">
          No conversations found. Start a new conversation to get started.
        </div>
      )}
      {!isLoading &&
        !isError &&
        hasNoFilteredMatches &&
        !textSearch.hits.length &&
        !textSearch.isSearching && (
          <div className="px-2 py-4 text-sm text-muted-foreground">
            {showStarredOnly && !hasFilter
              ? 'No starred conversations.'
              : 'No conversations match your search.'}
          </div>
        )}

      {/* Render conversations: grouped by date for 'recent' (native + external merged), flat list for other sorts.
          External sessions render independently of the native loading/error state. */}
      {sortBy === 'recent' &&
        groupByDate<ConversationSummary>(
          isLoading || isError ? datedExternalSummaries : sortedConversationsWithExternal,
          (c) => c.created ?? c.modified
        ).map(({ group, items }) => (
          <div key={group}>
            <div
              data-testid="date-group-header"
              className={`sticky ${stickyHeaderOffset} z-10 bg-background/95 px-2 py-1.5 text-xs font-medium text-muted-foreground backdrop-blur supports-[backdrop-filter]:bg-background/60`}
            >
              {group}
            </div>
            <div className="space-y-1 px-2">
              {items.map((conv) => {
                const ext = conv._externalSession;
                if (ext) {
                  // External session: compact badge row, no context menu
                  const isExtSelected = selectedExternalId === ext.id;
                  return (
                    <button
                      key={conv.id}
                      className={`flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-sm transition-colors hover:bg-accent/50 ${
                        isExtSelected ? 'bg-accent ring-1 ring-primary' : ''
                      }`}
                      aria-pressed={isExtSelected}
                      onClick={() => onSelectExternal!(ext.id)}
                    >
                      <Badge variant="secondary" className="h-4 flex-shrink-0 px-1.5 text-[10px]">
                        {ext.label}
                      </Badge>
                      <span dir="auto" className="min-w-0 flex-1 truncate text-xs">
                        {conv.name}
                      </span>
                      {conv.modified > 0 && (
                        <span className="flex-shrink-0 text-[10px] text-muted-foreground">
                          {getRelativeTimeString(new Date(conv.modified * 1000))}
                        </span>
                      )}
                    </button>
                  );
                }
                return (
                  <ConversationItem
                    key={conv.serverId ? `${conv.serverId}:${conv.id}` : conv.id}
                    conv={conv}
                    showLabel={showServerLabels}
                    selectedId$={selectedId$}
                    onSelect={onSelect}
                    renamingId={renamingId}
                    renameValue={renameValue}
                    setRenameValue={setRenameValue}
                    onRenameSubmit={handleRenameSubmit}
                    onRenameCancel={handleRenameCancel}
                    setDeleteTarget={setDeleteTarget}
                    getIsStarred={getIsStarred}
                    toggleStar={toggleStar}
                    onExportMarkdown={handleExportMarkdown}
                    onExportJSON={handleExportJSON}
                    onStartRename={handleStartRename}
                    demoIds={demoIds}
                    normalizedFilter={normalizedFilter}
                    onOpenInSplitView={onOpenInSplitView}
                    setOptimisticStars={setOptimisticStars}
                  />
                );
              })}
            </div>
          </div>
        ))}
      {!isLoading && !isError && sortBy !== 'recent' && (
        <div className="space-y-1 px-2">
          {sortedRealConversations.map((conv) => (
            <ConversationItem
              key={conv.serverId ? `${conv.serverId}:${conv.id}` : conv.id}
              conv={conv}
              showLabel={showServerLabels}
              selectedId$={selectedId$}
              onSelect={onSelect}
              renamingId={renamingId}
              renameValue={renameValue}
              setRenameValue={setRenameValue}
              onRenameSubmit={handleRenameSubmit}
              onRenameCancel={handleRenameCancel}
              setDeleteTarget={setDeleteTarget}
              getIsStarred={getIsStarred}
              toggleStar={toggleStar}
              onExportMarkdown={handleExportMarkdown}
              onExportJSON={handleExportJSON}
              onStartRename={handleStartRename}
              demoIds={demoIds}
              normalizedFilter={normalizedFilter}
              onOpenInSplitView={onOpenInSplitView}
              setOptimisticStars={setOptimisticStars}
            />
          ))}
        </div>
      )}

      <TextSearchResults search={textSearch} onOpen={handleOpenHit} />

      {/* Loading indicator for fetching more */}
      {isFetching && !isLoading && (
        <div className="flex items-center justify-center p-4 text-sm text-muted-foreground">
          <Loader2 className="mr-2 h-4 w-4 animate-spin" />
          Loading more conversations...
        </div>
      )}

      {/* Keep flat sorts stable while still allowing more pages on demand. */}
      {!isLoading && !isError && sortBy !== 'recent' && hasNextPage && (
        <div className="px-2 pb-2">
          <Button
            variant="outline"
            size="sm"
            className="w-full"
            onClick={() => fetchNextPage()}
            disabled={isFetching}
          >
            {isFetching ? (
              <>
                <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                Loading more conversations...
              </>
            ) : (
              'Load more conversations'
            )}
          </Button>
        </div>
      )}

      {/* Sentinel element for infinite loading */}
      {useInfiniteScroll && <div ref={loadMoreSentinelRef} style={{ height: '1px' }} />}

      {/* End message */}
      {!hasFilter &&
        !showStarredOnly &&
        !hasNextPage &&
        realConversations.length > END_MESSAGE_MIN_CONVERSATIONS && (
          <div className="py-4 text-center text-sm text-muted-foreground">
            You've reached the end of your conversations.
          </div>
        )}

      {/* Demo conversations pinned at bottom */}
      {!isLoading && !isError && filteredDemos.length > 0 && (
        <div>
          <div className="flex items-center gap-1 px-2 py-1.5 text-xs font-medium text-muted-foreground">
            <BookOpen className="h-3 w-3" />
            Getting Started
          </div>
          <div className="space-y-1 px-2">
            {filteredDemos.map((conv) => (
              <ConversationItem
                key={conv.id}
                conv={conv}
                selectedId$={selectedId$}
                onSelect={onSelect}
                renamingId={renamingId}
                renameValue={renameValue}
                setRenameValue={setRenameValue}
                onRenameSubmit={handleRenameSubmit}
                onRenameCancel={handleRenameCancel}
                setDeleteTarget={setDeleteTarget}
                getIsStarred={getIsStarred}
                toggleStar={toggleStar}
                onExportMarkdown={handleExportMarkdown}
                onExportJSON={handleExportJSON}
                onStartRename={handleStartRename}
                demoIds={demoIds}
                normalizedFilter={normalizedFilter}
                onOpenInSplitView={onOpenInSplitView}
                setOptimisticStars={setOptimisticStars}
              />
            ))}
          </div>
        </div>
      )}

      {/* Non-recency sorts cannot rank external sessions alongside native conversations. Undated
          sessions also live here in the recent view because they have no honest timeline position. */}
      {((sortBy !== 'recent' && externalAsSummaries.length > 0) ||
        (sortBy === 'recent' && undatedExternalSummaries.length > 0)) &&
        onSelectExternal && (
          <div>
            <div className="flex items-center gap-1 px-2 py-1.5 text-xs font-medium text-muted-foreground">
              <Layers className="h-3 w-3" />
              {sortBy === 'recent' ? 'External Sessions — Unknown date' : 'External Sessions'}
            </div>
            <div className="space-y-1 px-2">
              {(sortBy === 'recent' ? undatedExternalSummaries : externalAsSummaries).map(
                (conv) => {
                  const ext = conv._externalSession!;
                  const isExtSelected = selectedExternalId === ext.id;
                  return (
                    <button
                      key={conv.id}
                      className={`flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-sm transition-colors hover:bg-accent/50 ${
                        isExtSelected ? 'bg-accent ring-1 ring-primary' : ''
                      }`}
                      aria-pressed={isExtSelected}
                      onClick={() => onSelectExternal(ext.id)}
                    >
                      <Badge variant="secondary" className="h-4 flex-shrink-0 px-1.5 text-[10px]">
                        {ext.label}
                      </Badge>
                      <span dir="auto" className="min-w-0 flex-1 truncate text-xs">
                        {conv.name}
                      </span>
                      {conv.modified > 0 && (
                        <span className="flex-shrink-0 text-[10px] text-muted-foreground">
                          {getRelativeTimeString(new Date(conv.modified * 1000))}
                        </span>
                      )}
                    </button>
                  );
                }
              )}
            </div>
          </div>
        )}

      {/* Delete confirmation dialog */}
      {deleteTarget && (
        <DeleteConversationConfirmationDialog
          conversationName={deleteTarget.id}
          displayName={deleteTarget.name}
          serverId={deleteTarget.serverId}
          open={!!deleteTarget}
          onOpenChange={(open) => {
            if (!open) setDeleteTarget(null);
          }}
          onDelete={() => setDeleteTarget(null)}
        />
      )}
    </div>
  );
};
