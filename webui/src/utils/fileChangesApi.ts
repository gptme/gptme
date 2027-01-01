import { useMemo } from 'react';
import { useApi } from '@/contexts/ApiContext';
import { withLocalAddressSpace } from '@/utils/addressSpace';
import { readApiError } from '@/utils/artifactsApi';

export interface FileChange {
  path: string;
  status: 'changed' | 'created' | 'not_kept' | 'taken_back';
  changed_since: boolean;
  diff: string | null;
}

export interface TurnFileChanges {
  turn: string;
  message_timestamp: string;
  files: FileChange[];
  commands: string[];
  /** The chat shown begins within this turn: compaction dropped its prompt. */
  prompt_compacted?: boolean;
}

export interface RestoreResult {
  done: string[];
  changed_since: string[];
  failed: string[];
}

export type RestoreAction = 'take-back' | 'put-back';

/** `serverId` is the server that owns the conversation; defaults to the primary server. */
export function useFileChangesApi(serverId?: string) {
  const { getClient } = useApi();
  const api = getClient(serverId);

  return useMemo(() => {
    async function request<T>(path: string, fallback: string, body?: object): Promise<T> {
      const url = `${api.baseUrl}/api/v2/conversations/${path}`;
      const headers: Record<string, string> = body ? { 'Content-Type': 'application/json' } : {};
      if (api.authHeader) headers['Authorization'] = api.authHeader;
      const response = await fetch(
        url,
        withLocalAddressSpace(url, {
          headers,
          ...(body ? { method: 'POST', body: JSON.stringify(body) } : {}),
        })
      );
      if (!response.ok) throw new Error(await readApiError(response, fallback));
      return (await response.json()) as T;
    }

    const base = (conversationId: string) => `${encodeURIComponent(conversationId)}/file-changes`;

    return {
      /** `diffTurn` adds that turn's diffs to the answer. */
      async listFileChanges(conversationId: string, diffTurn?: string) {
        const query = diffTurn ? `?diff=${encodeURIComponent(diffTurn)}` : '';
        const data = await request<{ turns: TurnFileChanges[] }>(
          `${base(conversationId)}${query}`,
          'Failed to load file changes'
        );
        return data.turns;
      },
      restoreFiles(conversationId: string, turn: string, action: RestoreAction, force = false) {
        return request<RestoreResult>(
          `${base(conversationId)}/${encodeURIComponent(turn)}/${action}`,
          action === 'take-back' ? 'Failed to take back' : 'Failed to put back',
          { force }
        );
      },
    };
  }, [api.baseUrl, api.authHeader]);
}
