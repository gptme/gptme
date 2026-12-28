import type { FileType, FilePreview } from '@/types/workspace';
import type { WorkspaceRoot } from '@/stores/workspaceExplorer';
import { useApi } from '@/contexts/ApiContext';
import { useMemo } from 'react';

export function saveBlob(blob: Blob, name: string) {
  const blobUrl = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = blobUrl;
  a.download = name;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(blobUrl);
}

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
        const error = await response.json().catch(() => ({}));
        throw new Error(error.error || 'Failed to list workspace');
      }

      return response.json();
    }

    async function previewFile(
      conversationId: string,
      path: string,
      root: WorkspaceRoot = 'workspace',
      signal?: AbortSignal,
      /** Text files: send only this many bytes from the start. */
      maxBytes?: number
    ): Promise<FilePreview> {
      const params = new URLSearchParams();
      if (root !== 'workspace') params.set('root', root);
      if (maxBytes) params.set('max_bytes', String(maxBytes));
      const query = params.toString() ? `?${params}` : '';
      const pathSegment = path.split('/').map(encodeURIComponent).join('/');
      const url = `${api.baseUrl}/api/v2/conversations/${encodeURIComponent(conversationId)}/workspace/${pathSegment}/preview${query}`;

      const response = await fetch(url, {
        headers: api.authHeader ? { Authorization: api.authHeader } : undefined,
        signal,
      });

      if (!response.ok) {
        const error = await response.json().catch(() => ({}));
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
        const blob = await response.blob();
        // The header can name two types, and Firefox gives the blob the last one:
        // an <object> with a text/html blob would run its script as this page.
        const content = media === 'pdf' ? new Blob([blob], { type: 'application/pdf' }) : blob;
        return { type: media, content: URL.createObjectURL(content) };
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
        const error = await response.json().catch(() => ({}));
        throw new Error(error.error || 'Failed to download file');
      }

      saveBlob(await response.blob(), path.split('/').pop() || 'download');
    }

    /** "Download all as ZIP" for a folder; the server refuses too much in words. */
    async function downloadFolderZip(
      conversationId: string,
      path: string,
      showHidden: boolean,
      root: WorkspaceRoot = 'workspace'
    ): Promise<void> {
      const params = new URLSearchParams({ show_hidden: String(showHidden) });
      if (path) params.set('path', path);
      if (root !== 'workspace') params.set('root', root);
      const url = `${api.baseUrl}/api/v2/conversations/${encodeURIComponent(conversationId)}/workspace-zip?${params}`;
      const response = await fetch(url, {
        headers: api.authHeader ? { Authorization: api.authHeader } : undefined,
      });
      if (!response.ok) {
        const error = await response.json().catch(() => ({}));
        throw new Error(error.error || 'Failed to download the folder');
      }
      const name = path.split('/').pop() || (root === 'workspace' ? 'workspace' : root);
      saveBlob(await response.blob(), `${name}.zip`);
    }

    return {
      listWorkspace,
      previewFile,
      downloadFile,
      downloadFolderZip,
    };
  }, [api.baseUrl, api.authHeader]);
}
