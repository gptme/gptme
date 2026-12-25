import type { FileType, FilePreview } from '@/types/workspace';
import type { WorkspaceRoot } from '@/stores/workspaceExplorer';
import { useApi } from '@/contexts/ApiContext';
import { useMemo } from 'react';

/** `serverId` is the server that owns the conversation; defaults to the primary server. */
export function useWorkspaceApi(serverId?: string) {
  const { getClient } = useApi();
  const api = getClient(serverId);

  return useMemo(() => {
    async function listWorkspace(
      conversationId: string,
      path?: string,
      showHidden = false,
      root: WorkspaceRoot = 'workspace'
    ): Promise<FileType[]> {
      const params = new URLSearchParams({ show_hidden: String(showHidden) });
      if (root !== 'workspace') params.set('root', root);
      const pathSegment = path ? '/' + path.split('/').map(encodeURIComponent).join('/') : '';
      const url = `${api.baseUrl}/api/v2/conversations/${encodeURIComponent(conversationId)}/workspace${pathSegment}?${params}`;

      const response = await fetch(url, {
        headers: api.authHeader ? { Authorization: api.authHeader } : undefined,
      });

      if (!response.ok) {
        const error = await response.json();
        throw new Error(error.error || 'Failed to list workspace');
      }

      return response.json();
    }

    async function previewFile(
      conversationId: string,
      path: string,
      root: WorkspaceRoot = 'workspace',
      signal?: AbortSignal
    ): Promise<FilePreview> {
      const params = new URLSearchParams();
      if (root !== 'workspace') params.set('root', root);
      const query = params.toString() ? `?${params}` : '';
      const pathSegment = path.split('/').map(encodeURIComponent).join('/');
      const url = `${api.baseUrl}/api/v2/conversations/${encodeURIComponent(conversationId)}/workspace/${pathSegment}/preview${query}`;

      const response = await fetch(url, {
        headers: api.authHeader ? { Authorization: api.authHeader } : undefined,
        signal,
      });

      if (!response.ok) {
        const error = await response.json();
        throw new Error(error.error || 'Failed to preview file');
      }

      const contentType = response.headers.get('Content-Type') ?? '';
      if (contentType.startsWith('image/')) {
        return {
          type: 'image',
          content: URL.createObjectURL(await response.blob()),
        };
      }
      const media = contentType.startsWith('audio/')
        ? 'audio'
        : contentType.startsWith('video/')
          ? 'video'
          : contentType.startsWith('application/pdf')
            ? 'pdf'
            : null;
      if (media) {
        // The blob keeps the server's type, so it is never sniffed as a page.
        return { type: media, content: URL.createObjectURL(await response.blob()) };
      }
      if (contentType.startsWith('model/')) {
        // GLB and USDZ are self-contained binary formats — no external relative
        // references. Fetch via the authenticated client and return a blob URL,
        // exactly as images are handled. This ensures bearer-authenticated
        // deployments work correctly.
        const isSelfContained = /\.(glb|usdz)$/i.test(path);
        if (isSelfContained) {
          return {
            type: 'model3d',
            content: URL.createObjectURL(await response.blob()),
            mime_type: contentType,
          };
        }
        // glTF sibling buffers/textures resolve relative to the model URL and
        // discard its query. Keep the selected root in the path. These browser
        // subrequests use the existing auth cookie established by ApiClient.
        const workspaceUrl = `${api.baseUrl}/api/v2/conversations/${encodeURIComponent(conversationId)}/${root}/${pathSegment}`;
        return { type: 'model3d', content: workspaceUrl, mime_type: contentType };
      }

      return response.json();
    }

    async function downloadFile(
      conversationId: string,
      path: string,
      root: WorkspaceRoot = 'workspace'
    ): Promise<void> {
      const params = new URLSearchParams();
      if (root !== 'workspace') params.set('root', root);
      const query = params.toString() ? `?${params}` : '';
      const pathSegment = path.split('/').map(encodeURIComponent).join('/');
      const url = `${api.baseUrl}/api/v2/conversations/${encodeURIComponent(conversationId)}/workspace/${pathSegment}/download${query}`;

      const response = await fetch(url, {
        headers: api.authHeader ? { Authorization: api.authHeader } : undefined,
      });

      if (!response.ok) {
        const error = await response.json();
        throw new Error(error.error || 'Failed to download file');
      }

      const blob = await response.blob();
      const blobUrl = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = blobUrl;
      a.download = path.split('/').pop() || 'download';
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(blobUrl);
    }

    return {
      listWorkspace,
      previewFile,
      downloadFile,
    };
  }, [api.baseUrl, api.authHeader]);
}
