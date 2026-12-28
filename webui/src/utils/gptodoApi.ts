import { withLocalAddressSpace } from '@/utils/addressSpace';

/** Only the read-only gptodo endpoints belong here, never native JSON task APIs. */
export interface GptodoApi {
  baseUrl: string;
  authHeader: string | null;
}

export const GPTODO_BUCKETS = [
  'active',
  'ready',
  'waiting',
  'blocked',
  'review',
  'backlog',
  'closed',
] as const;
export type GptodoBucket = (typeof GPTODO_BUCKETS)[number];

export interface GptodoStore {
  name: string;
  path: string;
  status: 'ok' | 'missing' | 'error';
  error: string | null;
  load_errors: { path: string; error: string }[];
  count: number;
  exists?: boolean;
}

export interface GptodoStatus {
  available: boolean;
  reason: string | null;
  read_only: true;
  workspaces: { workspace: string; source: 'config'; stores: GptodoStore[] }[];
}

export interface GptodoUnavailable {
  available: false;
  state: 'unavailable';
  reason: string | null;
}

export interface GptodoTask {
  /** Stable store-qualified identity; bare IDs are not unique across overlays. */
  key: string;
  id: string;
  name: string;
  store: string;
  path: string;
  title: string | null;
  state: string;
  bucket: GptodoBucket;
  ready: boolean;
  blocking_reasons: string[];
  next_action?: string | null;
  waiting_for?: string | null;
  tracking_issue?: string | null;
  requires?: string[];
  depends?: string[];
  related?: string[];
  tags?: string[];
}

export interface GptodoTaskList {
  available: true;
  state: 'unconfigured' | 'error' | 'empty' | 'ok';
  workspace: string;
  mapping_source: 'config' | 'workspace' | 'none';
  stores: GptodoStore[];
  overview: Record<GptodoBucket, number>;
  tasks: GptodoTask[];
}
export interface GptodoTaskDetail extends GptodoTask {
  body: string;
}

async function get<T>(api: GptodoApi, endpoint: string, params?: URLSearchParams): Promise<T> {
  const url = `${api.baseUrl}/api/v2/gptodo/${endpoint}${params ? `?${params}` : ''}`;
  const response = await fetch(
    url,
    withLocalAddressSpace(url, {
      headers: api.authHeader ? { Authorization: api.authHeader } : undefined,
      // Leave credentials at fetch's same-origin default, as in the other clients.
    })
  );
  if (!response.ok) {
    let message = `Failed to load gptodo ${endpoint} (${response.status})`;
    try {
      const error = await response.json();
      if (typeof error.error === 'string') message = error.error;
      else if (typeof error.error?.message === 'string') message = error.error.message;
    } catch {
      // HTML/proxy errors still retain a useful HTTP status.
    }
    throw Object.assign(new Error(message), { status: response.status });
  }
  return response.json() as Promise<T>;
}

export async function getGptodoStatus(api: GptodoApi): Promise<GptodoStatus> {
  try {
    return await get<GptodoStatus>(api, 'status');
  } catch (error) {
    // Servers before 0.40.0 have no gptodo source. That is not a failure to report.
    if ((error as { status?: number }).status !== 404) throw error;
    return { available: false, reason: null, read_only: true, workspaces: [] };
  }
}
export function getGptodoTasks(
  api: GptodoApi,
  workspace: string
): Promise<GptodoTaskList | GptodoUnavailable> {
  return get(api, 'tasks', new URLSearchParams({ workspace }));
}
export function getGptodoTask(
  api: GptodoApi,
  workspace: string,
  key: string
): Promise<GptodoTaskDetail | GptodoUnavailable> {
  return get(api, 'task', new URLSearchParams({ workspace, key }));
}
