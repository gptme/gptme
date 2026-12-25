import { useQuery } from '@tanstack/react-query';
import { use$ } from '@legendapp/state/react';
import { useApi } from '@/contexts/ApiContext';
import { useWorkspaceSelection } from '@/hooks/useWorkspaceSelection';
import { getGptodoStatus } from '@/utils/gptodoApi';

interface Props {
  value: string;
  onChange: (path: string) => void;
  workspaces: Record<string, number>;
}

/** Shared inventory: session facets plus explicit task-store workspace mappings. */
export function CatalogWorkspaceSelector({ value, onChange, workspaces }: Props) {
  const { api } = useApi();
  const { scope } = useWorkspaceSelection();
  const connected = use$(api.isConnected$);
  const { data: status } = useQuery({
    queryKey: ['gptodo-status', scope],
    queryFn: () => getGptodoStatus(api),
    enabled: connected,
    retry: false,
    staleTime: 60_000,
  });
  const paths = new Set(Object.keys(workspaces));
  status?.workspaces?.forEach((item) => paths.add(item.workspace));
  if (value) paths.add(value);
  return (
    <select
      className="h-7 min-w-0 flex-1 rounded-md border bg-background px-1.5 text-xs"
      aria-label="Filter by workspace"
      value={value}
      onChange={(event) => onChange(event.target.value)}
    >
      <option value="">All workspaces</option>
      {[...paths].sort().map((path) => (
        <option key={path} value={path}>
          {path === 'unknown' ? 'Unknown workspace' : path} ({workspaces[path] ?? 0})
        </option>
      ))}
    </select>
  );
}
