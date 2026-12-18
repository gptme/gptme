import { type FC, useState, useEffect, useMemo, useRef } from 'react';
import { useInfiniteQuery } from '@tanstack/react-query';
import {
  Bot,
  Clock,
  Cpu,
  FolderOpen,
  AlertCircle,
  Search,
  ChevronRight,
  X,
  User,
} from 'lucide-react';
import { Input } from '@/components/ui/input';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { useApi } from '@/contexts/ApiContext';
import { use$ } from '@legendapp/state/react';
import { useNavigate, useSearchParams } from 'react-router-dom';
import { getRelativeTimeString } from '@/utils/time';
import type { SessionCatalogItem, SessionCatalogProvider } from '@/types/api';
import {
  ExternalSessionDetail,
  useExternalSessionWindowTitle,
} from '@/components/ExternalSessionDetail';
import { appRoutes } from '@/appRoutes';
import { useWorkspaceSelection } from '@/hooks/useWorkspaceSelection';
import { CatalogWorkspaceSelector } from '@/components/CatalogWorkspaceSelector';

const HARNESS_LABELS: Record<string, string> = {
  'claude-code': 'Claude Code',
  gptme: 'gptme',
  codex: 'Codex',
  copilot: 'Copilot',
  agy: 'agy',
  pi: 'Pi',
};

const UNKNOWN = 'unknown';
const PAGE_SIZE = 50;
// One window for listing and for the transcript lookup, so a deep link opened
// before the catalog resolves uses the same discovery window as the list.
const CATALOG_DAYS = 30;

const workspaceName = (path: string | null | undefined): string => {
  if (!path || path === UNKNOWN) return 'Unknown workspace';
  return path;
};

const agentLabel = (session: SessionCatalogItem): string =>
  session.agent.name ?? session.agent.path?.split('/').filter(Boolean).pop() ?? 'unknown agent';

interface SessionCardProps {
  session: SessionCatalogItem;
  onClick: () => void;
  selected: boolean;
}

const SessionCard: FC<SessionCardProps> = ({ session, onClick, selected }) => {
  const displayName = session.name ?? session.source.session_id.slice(0, 8);
  const harness = HARNESS_LABELS[session.harness] ?? session.harness;
  const lastSeen = session.last_activity ?? session.started_at;
  const timeStr = lastSeen ? getRelativeTimeString(new Date(lastSeen)) : null;

  return (
    <button
      className={`w-full rounded-lg border p-3 text-left transition-colors hover:bg-muted/50 ${
        selected ? 'border-primary bg-muted/30' : 'bg-card'
      }`}
      onClick={onClick}
    >
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-2">
            <Bot className="h-3.5 w-3.5 flex-shrink-0 text-muted-foreground" />
            <span className="truncate text-sm font-medium">{displayName}</span>
          </div>
          <div className="mt-1 flex flex-wrap items-center gap-1.5 text-xs text-muted-foreground">
            <Badge variant="outline" className="h-4 px-1.5 text-[10px]">
              {harness}
            </Badge>
            {session.runtime_state !== 'unknown' && (
              <Badge
                variant={session.runtime_state === 'running' ? 'default' : 'secondary'}
                className="h-4 px-1.5 text-[10px]"
              >
                {session.runtime_state}
              </Badge>
            )}
            <span className="flex items-center gap-0.5" title={`agent (${session.agent.source})`}>
              <User className="h-3 w-3" />
              {agentLabel(session)}
            </span>
            {session.model && (
              <span className="flex items-center gap-0.5">
                <Cpu className="h-3 w-3" />
                {session.model}
              </span>
            )}
          </div>
        </div>
        <div className="flex flex-shrink-0 flex-col items-end gap-1">
          {timeStr && (
            <span className="flex items-center gap-0.5 text-xs text-muted-foreground">
              <Clock className="h-3 w-3" />
              {timeStr}
            </span>
          )}
          <ChevronRight className="h-3.5 w-3.5 text-muted-foreground" />
        </div>
      </div>
    </button>
  );
};

interface FilterSelectProps {
  label: string;
  allLabel: string;
  value: string;
  counts: Record<string, number>;
  format: (key: string) => string;
  onChange: (value: string) => void;
}

const FilterSelect: FC<FilterSelectProps> = ({
  label,
  allLabel,
  value,
  counts,
  format,
  onChange,
}) => {
  const keys = Object.keys(counts).sort((a, b) => counts[b] - counts[a] || a.localeCompare(b));
  // A selected value that no longer has rows must stay selectable so it can be cleared.
  if (value && !(value in counts)) keys.unshift(value);
  return (
    <select
      className="h-7 min-w-0 flex-1 rounded-md border bg-background px-1.5 text-xs"
      aria-label={`Filter by ${label}`}
      value={value}
      onChange={(e) => onChange(e.target.value)}
    >
      <option value="">{allLabel}</option>
      {keys.map((key) => (
        <option key={key} value={key}>
          {format(key)} ({counts[key] ?? 0})
        </option>
      ))}
    </select>
  );
};

const isDiscovering = (providers?: SessionCatalogProvider[]) =>
  providers?.some((p) => p.scan?.loading === true) ?? false;

const ProviderNotice: FC<{
  provider: SessionCatalogProvider;
  onRecheck: () => void;
  rechecking: boolean;
}> = ({ provider, onRecheck, rechecking }) => {
  if (provider.scan?.loading) {
    return (
      <p role="status" className="px-4 py-2 text-sm">
        Loading external sessions…
      </p>
    );
  }
  if (provider.status === 'available' && !provider.truncated) return null;
  const text =
    provider.status === 'unavailable'
      ? `External sessions unavailable: ${provider.reason ?? 'no provider configured'}.`
      : provider.status === 'error'
        ? `External session discovery reported errors: ${provider.reason ?? 'unknown error'}. Results may be incomplete.`
        : 'External discovery hit its scan budget: external counts are lower bounds.';
  return (
    <div
      role="status"
      className="flex items-center gap-2 border-b bg-muted/40 px-4 py-2 text-xs text-muted-foreground"
    >
      <span>{text}</span>
      {provider.status === 'unavailable' && (
        <Button variant="outline" size="sm" disabled={rechecking} onClick={onRecheck}>
          Check again
        </Button>
      )}
    </div>
  );
};

interface SessionDetailProps {
  sessionId: string;
  days?: number;
  onClose: () => void;
}

const SessionDetail: FC<SessionDetailProps> = ({ sessionId, days, onClose }) => {
  return (
    <div className="flex h-full flex-col">
      <div className="flex items-center justify-between border-b px-4 py-2">
        <h2 className="text-sm font-medium">Session details</h2>
        <Button
          variant="ghost"
          size="icon"
          className="h-7 w-7"
          onClick={onClose}
          aria-label="Close session details"
        >
          <X className="h-4 w-4" />
        </Button>
      </div>
      <div className="min-h-0 flex-1 overflow-hidden">
        <ExternalSessionDetail sessionId={sessionId} days={days} />
      </div>
    </div>
  );
};

interface Filters {
  workspace: string;
  agent: string;
  harness: string;
  kind: string;
}

export const ExternalSessionsView: FC = () => {
  const { api } = useApi();
  const navigate = useNavigate();
  const isConnected = use$(api.isConnected$);
  const [search, setSearch] = useState('');
  const { workspace, setWorkspace, scope } = useWorkspaceSelection();
  const [searchParams, setSearchParams] = useSearchParams();
  const urlWorkspace = searchParams.get('workspace');
  const filters: Filters = {
    workspace: urlWorkspace ?? workspace,
    agent: searchParams.get('agent') ?? '',
    harness: searchParams.get('harness') ?? '',
    kind: searchParams.get('kind') === 'external' ? 'external' : '',
  };
  const selectedParam = searchParams.get('selected');
  const [selectedId, setSelectedId] = useState<string | null>(selectedParam);

  // Only selection navigation changes the open transcript, not unrelated filters.
  useEffect(() => {
    setSelectedId(selectedParam);
  }, [selectedParam]);

  // Inventory links carry explicit scope, including an empty All workspaces value.
  useEffect(() => {
    if (urlWorkspace !== null && workspace !== urlWorkspace) setWorkspace(urlWorkspace);
  }, [urlWorkspace, workspace, setWorkspace]);

  // Filters, counts and pagination are server-side so they cover the whole
  // inventory rather than the loaded page. Pages are fetched by offset (the
  // server clamps limit), and the key carries the server identity so another
  // server's rows are never served from cache or shown as placeholder.

  const recheckProviderRef = useRef(false);
  const {
    data: pages,
    isLoading,
    error,
    fetchNextPage,
    hasNextPage,
    isFetchingNextPage,
    isFetchNextPageError,
    isRefetchError,
    isRefetching,
    refetch,
  } = useInfiniteQuery({
    queryKey: ['session-catalog', scope, filters],
    queryFn: async ({ pageParam }) => {
      // "Check again" re-probes the provider once, on the first page only.
      // Retain the intent across failed requests so query retries still re-probe.
      const refresh = recheckProviderRef.current && pageParam === 0;
      const result = await api.getSessionCatalog({
        workspace: filters.workspace || undefined,
        agent: filters.agent || undefined,
        harness: filters.harness || undefined,
        kind: filters.kind === 'external' ? 'external' : undefined,
        background: true,
        days: CATALOG_DAYS,
        limit: PAGE_SIZE,
        offset: pageParam,
        refresh,
      });
      if (refresh) recheckProviderRef.current = false;
      return result;
    },
    refetchInterval: ({ state }) => {
      // A failed background refetch retains the previous page. Keep polling
      // pending discovery with backoff, but don't retry unrelated errors.
      const providers = state.data?.pages[0]?.providers;
      if (isDiscovering(providers)) return state.status === 'error' ? 30000 : 3000;
      // A failed scan backs off on the server. Keep checking at a lower
      // frequency so an open view can recover without a manual reload.
      return providers?.some((p) => p.scan?.refresh_error) ? 30000 : false;
    },
    initialPageParam: 0,
    getNextPageParam: (last) => {
      if (isDiscovering(last.providers)) return undefined;
      const next = last.offset + last.sessions.length;
      return last.sessions.length > 0 && next < last.total ? next : undefined;
    },
    enabled: isConnected,
    staleTime: 30 * 1000,
    // Keep rows while a filter change loads, but only within the same server.
    placeholderData: (previous, previousQuery) =>
      previousQuery?.queryKey[1] === scope ? previous : undefined,
  });

  const catalog = pages?.pages.at(-1);
  const sessions = useMemo(() => {
    const seen = new Set<string>();
    // Offsets can shift between page fetches; keep each source session once.
    return (pages?.pages ?? [])
      .flatMap((page) => page.sessions)
      .filter((s) => !seen.has(s.source.key) && seen.add(s.source.key));
  }, [pages]);
  const total = catalog?.total ?? 0;
  const facets = catalog?.facets;
  const providers = catalog?.providers ?? [];

  const setFilter = (key: keyof Filters) => (value: string) => {
    const next = new URLSearchParams(searchParams);
    if (value || key === 'workspace') next.set(key, value);
    else next.delete(key);
    setSearchParams(next);
  };

  const filtered = sessions.filter((s) => {
    if (!search) return true;
    const q = search.toLowerCase();
    return (
      (s.name ?? '').toLowerCase().includes(q) ||
      s.source.session_id.toLowerCase().includes(q) ||
      s.harness.toLowerCase().includes(q) ||
      (s.model ?? '').toLowerCase().includes(q) ||
      (s.workspace.path ?? '').toLowerCase().includes(q) ||
      agentLabel(s).toLowerCase().includes(q)
    );
  });

  // Group by canonical workspace; unknown stays an explicit group, listed last.
  const workspaceGroups = new Map<string, SessionCatalogItem[]>();
  for (const s of filtered) {
    const key = s.workspace.path ?? UNKNOWN;
    const group = workspaceGroups.get(key);
    if (group) group.push(s);
    else workspaceGroups.set(key, [s]);
  }
  const orderedGroups = [...workspaceGroups.entries()].sort(([a], [b]) => {
    if (a === UNKNOWN) return 1;
    if (b === UNKNOWN) return -1;
    return a.localeCompare(b);
  });

  const selectedSession = sessions.find(
    (s) => s.route.kind === 'external' && s.route.id === selectedId
  );

  const openSession = (session: SessionCatalogItem) => {
    if (session.route.kind === 'native') {
      navigate(`${appRoutes.chat}/${encodeURIComponent(session.route.id)}`);
    } else {
      setSelectedId(selectedId === session.route.id ? null : session.route.id);
    }
  };

  // The detail panel stays mounted through catalog errors to preserve drafts.
  // Attribute its visible transcript, not the catalog request's status.
  useExternalSessionWindowTitle(isConnected ? selectedId : null, CATALOG_DAYS);

  const hasActiveFilter = Object.values(filters).some(Boolean);

  return (
    <div className="flex h-full">
      {/* List panel */}
      <div
        className={`flex flex-col border-r ${isConnected && selectedId ? 'w-96 flex-shrink-0' : 'flex-1'}`}
      >
        {/* Header */}
        <div className="border-b px-4 py-3">
          <h1 className="text-base font-semibold">Sessions</h1>
          <p className="text-xs text-muted-foreground">
            Native and external sessions (Claude Code, Codex, agy, ...) grouped by workspace
          </p>
        </div>

        {isConnected &&
          providers.map((p) => (
            <ProviderNotice
              key={p.name}
              provider={p}
              rechecking={isRefetching}
              onRecheck={() => {
                recheckProviderRef.current = true;
                void refetch();
              }}
            />
          ))}

        {/* Filters */}
        {isConnected && (
          <div className="flex gap-1.5 border-b px-3 py-2">
            <CatalogWorkspaceSelector
              value={filters.workspace}
              workspaces={facets?.workspace ?? {}}
              onChange={(value) => {
                setWorkspace(value);
                setFilter('workspace')(value);
              }}
            />
            <FilterSelect
              label="agent"
              allLabel="All agents"
              value={filters.agent}
              counts={facets?.agent ?? {}}
              format={(k) => (k === UNKNOWN ? 'unknown agent' : k)}
              onChange={setFilter('agent')}
            />
            <FilterSelect
              label="harness"
              allLabel="All harnesses"
              value={filters.harness}
              counts={facets?.harness ?? {}}
              format={(k) => HARNESS_LABELS[k] ?? k}
              onChange={setFilter('harness')}
            />
            <FilterSelect
              label="kind"
              allLabel="All session kinds"
              value={filters.kind}
              counts={{ external: facets?.kind.external ?? 0 }}
              format={() => 'External'}
              onChange={setFilter('kind')}
            />
          </div>
        )}

        {/* Search */}
        <div className="border-b px-3 py-2">
          <div className="relative">
            <Search className="absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted-foreground" />
            <Input
              className="h-8 pl-8 text-sm"
              placeholder="Search loaded sessions…"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              aria-label="Search sessions"
            />
          </div>
        </div>

        {/* Sessions list */}
        <div className="flex-1 overflow-y-auto p-2">
          {isConnected && isLoading ? (
            <div className="flex items-center justify-center py-12 text-sm text-muted-foreground">
              Loading sessions…
            </div>
          ) : isConnected && error && !pages ? (
            <div role="alert" className="flex flex-col items-center gap-2 py-12 text-sm">
              <AlertCircle className="h-8 w-8 text-destructive" />
              <h2>Failed to load sessions</h2>
              <p>{error instanceof Error ? error.message : 'An unexpected error occurred.'}</p>
              <Button variant="outline" size="sm" onClick={() => void refetch()}>
                Retry loading sessions
              </Button>
            </div>
          ) : !isConnected || filtered.length === 0 ? (
            <div className="flex flex-col items-center justify-center gap-2 py-12 text-center text-sm text-muted-foreground">
              <Bot className="h-8 w-8" />
              {!isConnected ? (
                <p>Connect to a gptme server to view external sessions.</p>
              ) : isDiscovering(providers) ? null : search ? (
                <p>No sessions match &ldquo;{search}&rdquo;</p>
              ) : hasActiveFilter ? (
                <p>No sessions match the selected filters</p>
              ) : (
                <>
                  <p>No sessions found</p>
                  <p className="text-xs">Sessions from the last 30 days will appear here</p>
                </>
              )}
            </div>
          ) : (
            <div className="space-y-4">
              {orderedGroups.map(([workspace, items]) => (
                <div key={workspace}>
                  <div
                    className="mb-1 flex items-center gap-1 px-1 text-xs font-medium text-muted-foreground"
                    title={workspace === UNKNOWN ? undefined : workspace}
                  >
                    <FolderOpen className="h-3 w-3" />
                    <span className="min-w-0 break-all">{workspaceName(workspace)}</span>
                    <span>
                      ({search ? items.length : (facets?.workspace[workspace] ?? items.length)})
                    </span>
                  </div>
                  <div className="space-y-1">
                    {items.map((session) => (
                      <SessionCard
                        key={session.source.key}
                        session={session}
                        selected={
                          session.route.kind === 'external' && selectedId === session.route.id
                        }
                        onClick={() => openSession(session)}
                      />
                    ))}
                  </div>
                </div>
              ))}
            </div>
          )}
          {isConnected && error && pages && (
            <div role="alert" className="mt-2 text-sm text-destructive">
              {isFetchNextPageError
                ? 'Failed to load more sessions.'
                : 'Failed to refresh sessions.'}{' '}
              {error instanceof Error ? error.message : 'An unexpected error occurred.'}
              {isRefetchError && (
                <Button
                  variant="outline"
                  size="sm"
                  disabled={isRefetching}
                  onClick={() => void refetch()}
                >
                  Retry refreshing sessions
                </Button>
              )}
            </div>
          )}
          {/* Outside the empty/results branches: a search can match nothing in the
              loaded rows while more pages remain. */}
          {isConnected && hasNextPage && (
            <Button
              variant="outline"
              size="sm"
              className="mt-2 w-full"
              disabled={isFetchingNextPage || isRefetching}
              onClick={() => void fetchNextPage()}
            >
              {isFetchNextPageError ? 'Retry loading more' : 'Load more'} (
              {Math.max(total - sessions.length, 0)} remaining)
            </Button>
          )}
        </div>

        {/* Footer stats */}
        {isConnected && catalog && (
          <div className="border-t px-4 py-2 text-xs text-muted-foreground">
            {total} session{total !== 1 ? 's' : ''}
            {hasActiveFilter ? ' (filtered)' : ''} · last {CATALOG_DAYS} days
          </div>
        )}
      </div>

      {/* Keep detail state (including unsent steer drafts) across temporary disconnects. */}
      {selectedId && (
        <div className="flex-1 overflow-hidden" hidden={!isConnected}>
          <SessionDetail
            key={`${scope}:${selectedId}`}
            sessionId={selectedId}
            days={selectedSession?.route.days ?? CATALOG_DAYS}
            onClose={() => setSelectedId(null)}
          />
        </div>
      )}
    </div>
  );
};
