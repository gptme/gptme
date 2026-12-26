import { useState } from 'react';
import { use$ } from '@legendapp/state/react';
import { useQuery } from '@tanstack/react-query';
import { useApi } from '@/contexts/ApiContext';
import { useWorkspaceSelection } from '@/hooks/useWorkspaceSelection';
import {
  getGptodoStatus,
  getGptodoTask,
  getGptodoTasks,
  GPTODO_BUCKETS,
  type GptodoBucket,
  type GptodoStore,
  type GptodoTaskDetail,
} from '@/utils/gptodoApi';
import { Button } from '@/components/ui/button';
import { PreviewTabs } from '@/components/PreviewTabs';
import { CatalogWorkspaceSelector } from './CatalogWorkspaceSelector';

function StoreDiagnostics({ stores }: { stores: GptodoStore[] }) {
  const problems = stores.filter((store) => store.status !== 'ok' || store.load_errors?.length);
  if (!problems.length) return null;
  return (
    <section
      aria-label="Task store diagnostics"
      className="space-y-2 rounded-md border border-amber-500/50 p-3 text-sm"
    >
      <h2 className="font-medium">Task store diagnostics</h2>
      {problems.map((store) => (
        <div key={store.name}>
          <p>
            {store.name} · {store.path} · {store.status}
            {store.error ? `: ${store.error}` : ''}
          </p>
          {store.load_errors?.map((error, index) => (
            <p key={`${error.path}:${index}`} className="break-words text-muted-foreground">
              {error.path}: {error.error}
            </p>
          ))}
        </div>
      ))}
    </section>
  );
}

function TrackingLink({ value }: { value?: string | null }) {
  if (!value) return null;
  // Task frontmatter is untrusted. Never turn arbitrary URL schemes into links.
  let url: URL;
  try {
    url = new URL(value);
  } catch {
    return <p>Tracking issue: {value}</p>;
  }
  if (!['https:', 'http:'].includes(url.protocol)) return <p>Tracking issue: {value}</p>;
  return (
    <a
      className="break-all text-primary underline"
      href={url.href}
      target="_blank"
      rel="noopener noreferrer"
    >
      Tracking issue: {value}
    </a>
  );
}

function TaskDetails({ task }: { task: GptodoTaskDetail }) {
  return (
    <section aria-label="Task details" className="min-w-0 space-y-4 rounded-lg border p-4">
      <div>
        <h2 className="text-lg font-semibold">{task.title || task.name}</h2>
        <p className="break-all font-mono text-xs text-muted-foreground">{task.key}</p>
        <p className="text-sm">
          {task.state} · {task.bucket} · {task.ready ? 'Ready' : 'Not ready'}
        </p>
        <p className="break-all text-xs text-muted-foreground">{task.path}</p>
      </div>
      <div>
        <h3 className="font-medium">Next action</h3>
        <p className="whitespace-pre-wrap text-sm">
          {task.next_action || 'No next action recorded.'}
        </p>
      </div>
      <div>
        <h3 className="font-medium">Blockers</h3>
        {task.waiting_for && (
          <p className="whitespace-pre-wrap text-sm">Waiting for: {task.waiting_for}</p>
        )}
        {task.blocking_reasons.length ? (
          <ul className="list-inside list-disc text-sm">
            {task.blocking_reasons.map((reason, index) => (
              <li key={index}>{reason}</li>
            ))}
          </ul>
        ) : (
          <p className="text-sm text-muted-foreground">No blockers recorded.</p>
        )}
        {!!task.depends?.length && (
          <p className="text-sm">Dependencies: {task.depends.join(', ')}</p>
        )}
      </div>
      <TrackingLink value={task.tracking_issue} />
      <div>
        <h3 className="mb-2 font-medium">Task body</h3>
        {task.body ? (
          <PreviewTabs variant="panel" content={task.body} language="markdown" />
        ) : (
          <p className="text-sm text-muted-foreground">No task body.</p>
        )}
      </div>
    </section>
  );
}

/** Remounted by complete source identity, so selection never follows a bare ID. */
function WorkspaceTasks({ workspace, scope }: { workspace: string; scope: string }) {
  const { api } = useApi();
  const [selectedKey, setSelectedKey] = useState<string | null>(null);
  const [bucket, setBucket] = useState<GptodoBucket | null>(null);
  const list = useQuery({
    queryKey: ['gptodo-tasks', scope, workspace],
    queryFn: () => getGptodoTasks(api, workspace),
    retry: false,
  });
  const detail = useQuery({
    queryKey: ['gptodo-task', scope, workspace, selectedKey],
    queryFn: () => getGptodoTask(api, workspace, selectedKey!),
    enabled: !!selectedKey,
    retry: false,
  });
  if (list.isPending) return <p role="status">Loading tasks…</p>;
  if (list.error)
    return (
      <div role="alert">
        Could not load tasks: {list.error.message}{' '}
        <Button variant="outline" onClick={() => void list.refetch()}>
          Retry tasks
        </Button>
      </div>
    );
  const data = list.data;
  if (!data) return null;
  if (!data.available)
    return (
      <p role="status">
        gptodo unavailable: {data.reason || 'Optional gptodo package is not available.'}
      </p>
    );
  const visible = data.tasks.filter((task) => !bucket || task.bucket === bucket);
  return (
    <div className="space-y-4">
      <StoreDiagnostics stores={data.stores} />
      <div className="flex flex-wrap gap-2" aria-label="Task overview">
        <Button variant={bucket === null ? 'secondary' : 'outline'} onClick={() => setBucket(null)}>
          All {data.tasks.length}
        </Button>
        {GPTODO_BUCKETS.map((name) => (
          <Button
            key={name}
            variant={bucket === name ? 'secondary' : 'outline'}
            aria-pressed={bucket === name}
            onClick={() => setBucket(name)}
          >
            {name[0].toUpperCase() + name.slice(1)} {data.overview[name] ?? 0}
          </Button>
        ))}
      </div>
      {data.state === 'unconfigured' && (
        <p role="status">
          No task stores configured for this workspace. Configure plugin.gptodo.workspaces or add a
          tasks/ directory.
        </p>
      )}
      {data.state === 'error' && (
        <p role="alert">Task stores could not be loaded. See the store diagnostics.</p>
      )}
      {data.state === 'empty' && <p role="status">No tasks found in this workspace.</p>}
      {data.state === 'ok' && !visible.length && <p role="status">No tasks in this bucket.</p>}
      <div className="grid items-start gap-4 lg:grid-cols-2">
        <ul aria-label="Tasks" className="space-y-2">
          {visible.map((task) => (
            <li key={task.key}>
              <button
                className={`w-full rounded-lg border p-3 text-left hover:bg-accent/50 ${selectedKey === task.key ? 'bg-accent' : ''}`}
                aria-pressed={selectedKey === task.key}
                onClick={() => setSelectedKey(task.key)}
              >
                <span className="block font-medium">{task.title || task.name}</span>
                <span className="block break-all font-mono text-xs text-muted-foreground">
                  {task.key}
                </span>
                <span className="text-xs text-muted-foreground">
                  {task.bucket}
                  {task.next_action ? ` · ${task.next_action}` : ''}
                </span>
              </button>
            </li>
          ))}
        </ul>
        {selectedKey && (
          <div className="min-w-0 space-y-3">
            <Button variant="ghost" onClick={() => setSelectedKey(null)}>
              Close details
            </Button>
            {detail.isPending && <p role="status">Loading task details…</p>}
            {detail.error && (
              <div role="alert">
                Could not load task details: {detail.error.message}{' '}
                <Button variant="outline" onClick={() => void detail.refetch()}>
                  Retry details
                </Button>
              </div>
            )}
            {!detail.error &&
              detail.data &&
              ('available' in detail.data ? (
                <p role="status">gptodo unavailable: {detail.data.reason}</p>
              ) : (
                <TaskDetails task={detail.data} />
              ))}
          </div>
        )}
      </div>
    </div>
  );
}

interface Props {
  onCreateTask: () => void;
  /** Only where the list of tasks is out of sight, as on a phone. */
  onShowTasks?: () => void;
}

export function GptodoTasksView({ onCreateTask, onShowTasks }: Props) {
  const { api } = useApi();
  const connected = use$(api.isConnected$) && api.baseUrl !== 'demo://offline';
  const { workspace, setWorkspace, scope } = useWorkspaceSelection();
  const status = useQuery({
    queryKey: ['gptodo-status', scope],
    queryFn: () => getGptodoStatus(api),
    enabled: connected,
    retry: false,
    staleTime: 60_000,
  });
  const available = !!status.data?.available;
  // gptodo is optional. Only somebody who configured it, or has a version that is
  // too old ("No module named 'gptodo.stores'"), needs to hear that it is unavailable.
  const missing =
    !!status.data &&
    !available &&
    (!!status.data.workspaces?.length || !!status.data.reason?.includes('gptodo.stores'));
  const inventory = useQuery({
    queryKey: ['gptodo-workspace-inventory', scope],
    queryFn: () => api.getSessionCatalog({ limit: 1, days: 30 }),
    enabled: connected && available,
    retry: false,
    staleTime: 60_000,
  });
  return (
    <div className="h-full overflow-y-auto">
      <main className="mx-auto max-w-6xl space-y-5 p-6">
        <header className="space-y-4">
          <div>
            <h1 className="text-2xl font-semibold">Tasks</h1>
            <p className="text-sm text-muted-foreground">
              A task is a job you hand to gptme. Describe what you want done and choose a folder;
              gptme works on it in a conversation of its own.
            </p>
          </div>
          {connected ? (
            <div className="flex flex-wrap gap-2">
              <Button onClick={onCreateTask}>Create task</Button>
              {onShowTasks && (
                <Button variant="outline" onClick={onShowTasks}>
                  Show your tasks
                </Button>
              )}
            </div>
          ) : (
            <p role="status">Connect to a gptme server to create and see tasks.</p>
          )}
        </header>
        {connected && status.error && (
          <div role="alert">
            Could not load gptodo source: {status.error.message}{' '}
            <Button variant="outline" onClick={() => void status.refetch()}>
              Retry source
            </Button>
          </div>
        )}
        {connected && missing && (
          <p role="status">
            gptodo unavailable: {status.data?.reason || 'Optional gptodo package is not available.'}
          </p>
        )}
        {connected && available && (
          <section aria-labelledby="gptodo-heading" className="space-y-5 border-t pt-5">
            <div>
              <h2 id="gptodo-heading" className="text-lg font-semibold">
                Task files
              </h2>
              <p className="text-sm text-muted-foreground">
                Read-only gptodo tasks from workspace stores. Changes are made in the source
                Markdown files.
              </p>
            </div>
            <div className="flex max-w-xl items-center gap-3">
              <span className="text-sm">Workspace</span>
              <CatalogWorkspaceSelector
                value={workspace}
                onChange={setWorkspace}
                workspaces={inventory.data?.facets.workspace ?? {}}
              />
            </div>
            {inventory.error && (
              <p role="alert" className="text-sm">
                Session workspace discovery failed: {inventory.error.message}. Configured task
                workspaces remain available.
              </p>
            )}
            {workspace === 'unknown' ? (
              <p role="status">
                Unknown workspace sessions have no canonical path to select a task store.
              </p>
            ) : workspace ? (
              <WorkspaceTasks
                key={JSON.stringify([scope, workspace])}
                workspace={workspace}
                scope={scope}
              />
            ) : (
              <p role="status">Select a workspace to view its task overview and details.</p>
            )}
          </section>
        )}
      </main>
    </div>
  );
}

export default GptodoTasksView;
