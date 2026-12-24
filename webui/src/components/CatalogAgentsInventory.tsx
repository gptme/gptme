import { useQuery } from '@tanstack/react-query';
import { use$ } from '@legendapp/state/react';
import { Link } from 'react-router-dom';
import { useApi } from '@/contexts/ApiContext';
import { useWorkspaceSelection } from '@/hooks/useWorkspaceSelection';
import { conversationsCredentialsScope } from '@/hooks/useConversationsInfiniteQuery';
import { Button } from '@/components/ui/button';

/** Full-inventory counts, independent of the native chat pages loaded below. */
export function CatalogAgentsInventory() {
  const { api, connectionConfig } = useApi();
  const connected = use$(api.isConnected$);
  const { scope } = useWorkspaceSelection();
  // Same key as the sidebar, so both share one server-info request.
  const serverInfo = useQuery({
    queryKey: [
      'server-info',
      connectionConfig.baseUrl,
      conversationsCredentialsScope(connectionConfig),
    ],
    queryFn: () => api.getServerInfo(),
    enabled: connected,
    staleTime: 60 * 1000,
  });
  // Servers without the external-session catalog (e.g. hosted instances) 404
  // on it; that is not a failure to report.
  const hasCatalog = serverInfo.data?.capabilities?.external_session_catalog === true;
  const query = useQuery({
    queryKey: ['catalog-agents', scope],
    queryFn: () => api.getSessionCatalog({ limit: 1, days: 30 }),
    enabled: connected && hasCatalog,
    retry: false,
    staleTime: 30_000,
  });
  if (!connected)
    return <p role="status">Connect to a server to load the cross-harness agent inventory.</p>;
  if (serverInfo.isPending) return <p role="status">Loading cross-harness agents…</p>;
  // A probe that failed with nothing cached is unknown, not "no catalog": say so rather than hide
  // the panel. A failed background refetch keeps the earlier data, which still answers.
  if (serverInfo.error && !serverInfo.data)
    return (
      <div role="alert">
        Agent inventory unavailable: {serverInfo.error.message}{' '}
        <Button variant="link" onClick={() => void serverInfo.refetch()}>
          Retry agent inventory
        </Button>
      </div>
    );
  if (!hasCatalog) return null;
  if (query.isPending) return <p role="status">Loading cross-harness agents…</p>;
  if (query.error)
    return (
      <div role="alert">
        Agent inventory unavailable: {query.error.message}{' '}
        <Button variant="link" onClick={() => void query.refetch()}>
          Retry agent inventory
        </Button>
      </div>
    );
  const agents = Object.entries(query.data?.facets.agent ?? {}).sort(([a], [b]) =>
    a.localeCompare(b)
  );
  const incomplete = query.data?.providers.some(
    (provider) => provider.status !== 'available' || provider.truncated
  );
  return (
    <section
      aria-label="Cross-harness agent inventory"
      className="mb-6 space-y-3 rounded-lg border p-4"
    >
      <h2 className="font-medium">Cross-harness sessions by agent</h2>
      <p className="text-xs text-muted-foreground">
        All catalog sessions in the last 30 days, across workspaces and harnesses. Native agent
        setup cards remain below.
      </p>
      {incomplete && (
        <p role="status" className="text-sm">
          External discovery is unavailable or incomplete; these counts may be lower bounds. Open
          Sessions for provider diagnostics.
        </p>
      )}
      {!agents.length && (
        <p className="text-sm text-muted-foreground">No attributed sessions in this window.</p>
      )}
      <div className="flex flex-wrap gap-2">
        {agents.map(([agent, count]) => (
          <Link
            key={agent}
            className="rounded-md border px-3 py-2 text-sm hover:bg-accent"
            to={`/external-sessions?workspace=&agent=${encodeURIComponent(agent)}`}
          >
            {agent === 'unknown' ? 'Unknown agent' : agent} ({count} session{count === 1 ? '' : 's'}
            )
          </Link>
        ))}
      </div>
    </section>
  );
}
