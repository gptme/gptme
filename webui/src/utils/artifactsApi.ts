import type { ApiError } from '@/types/api';
import type { Artifact, ArtifactListResponse } from '@/types/artifact';
import { useApi } from '@/contexts/ApiContext';
import { withLocalAddressSpace } from '@/utils/addressSpace';
import { useMemo } from 'react';

export async function readApiError(response: Response, fallback: string): Promise<string> {
  try {
    const error = (await response.json()) as ApiError;
    if (typeof error.error === 'string') {
      return error.error;
    }
    if (typeof error.error?.message === 'string') {
      return error.error.message;
    }
  } catch {
    // Fall through to the generic message when the error body is not JSON.
  }

  return `${fallback} (${response.status})`;
}

/** `serverId` is the server that owns the conversation; defaults to the primary server. */
export function useArtifactsApi(serverId?: string) {
  const { getClient } = useApi();
  const api = getClient(serverId);

  return useMemo(() => {
    async function listArtifacts(
      conversationId: string,
      signal?: AbortSignal
    ): Promise<Artifact[]> {
      const url = `${api.baseUrl}/api/v2/conversations/${encodeURIComponent(conversationId)}/artifacts`;

      const response = await fetch(
        url,
        withLocalAddressSpace(url, {
          headers: api.authHeader ? { Authorization: api.authHeader } : undefined,
          signal,
        })
      );

      if (!response.ok) {
        throw new Error(await readApiError(response, 'Failed to load artifacts'));
      }

      const data = (await response.json()) as ArtifactListResponse;
      return data.artifacts;
    }

    return {
      listArtifacts,
    };
  }, [api.baseUrl, api.authHeader]);
}
