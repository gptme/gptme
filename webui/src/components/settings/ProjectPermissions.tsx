import { useCallback, useEffect, useRef, useState } from 'react';
import { use$ } from '@legendapp/state/react';
import { Button } from '@/components/ui/button';
import { useApi } from '@/contexts/ApiContext';

export interface ProjectPermission {
  project: string;
  entries: { rule: string[] | null; label: string }[];
}

/** What each project may do without asking, with a way to take it back. */
export function ProjectPermissions() {
  const { api, isConnected$ } = useApi();
  const isConnected = use$(isConnected$);
  const [projects, setProjects] = useState<ProjectPermission[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const currentApi = useRef(api);
  const latestLoad = useRef(0);
  currentApi.current = api;

  const load = useCallback(async () => {
    if (currentApi.current !== api) return;
    const request = ++latestLoad.current;
    try {
      const projects = await api.getProjectPermissions();
      if (currentApi.current !== api || request !== latestLoad.current) return;
      setProjects(projects);
      setError(null);
    } catch {
      if (currentApi.current === api && request === latestLoad.current)
        setError('Could not load what is allowed on this server.');
    }
  }, [api]);

  useEffect(() => {
    setProjects(null);
    if (isConnected) void load();
  }, [isConnected, load]);

  const remove = async (project: string, rule: string[] | null) => {
    try {
      await api.removeProjectPermission(project, rule);
    } catch {
      if (currentApi.current === api)
        setError('Could not remove it. gptme still does this without asking.');
      return;
    }
    await load();
  };

  return (
    <section aria-label="Allowed without asking" className="space-y-3">
      <h3 className="text-sm font-medium">Allowed without asking</h3>
      <p className="text-sm text-muted-foreground">
        What you answered with &quot;Don&apos;t ask again&quot;, for each project.
      </p>
      {error && (
        <p role="alert" className="text-sm text-destructive">
          {error}
        </p>
      )}
      {projects?.length === 0 && <p className="text-sm">Nothing yet.</p>}
      {projects?.map(({ project, entries }) => (
        <div key={project} className="space-y-1">
          <p className="break-all font-mono text-xs text-muted-foreground">{project}</p>
          <ul className="space-y-1">
            {entries.map(({ rule, label }) => (
              <li key={label} className="flex items-center justify-between gap-2 text-sm">
                <span className="min-w-0 break-words">{label}</span>
                <Button
                  variant="outline"
                  size="sm"
                  className="coarse:h-11"
                  aria-label={`Remove: ${label} in ${project}`}
                  onClick={() => remove(project, rule)}
                >
                  Remove
                </Button>
              </li>
            ))}
          </ul>
        </div>
      ))}
    </section>
  );
}
