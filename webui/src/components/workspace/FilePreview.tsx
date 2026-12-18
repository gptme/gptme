import { lazy, Suspense, useEffect, useRef, useState, useCallback } from 'react';
import { Download, Loader2 } from 'lucide-react';
import { formatDistanceToNow } from 'date-fns';
import { useWorkspaceApi } from '@/utils/workspaceApi';
import type { FileType, FilePreview } from '@/types/workspace';
import type { WorkspaceRoot } from '@/stores/workspaceExplorer';
import { CodeDisplay } from '@/components/CodeDisplay';
import { ErrorBoundary } from '@/components/ErrorBoundary';
import { Button } from '@/components/ui/button';
import { MarkdownPreviewTabs } from './MarkdownPreviewTabs';

// Loaded on demand: @google/model-viewer pulls in three.js, which would
// otherwise ship in every chat bundle for a preview few users ever open.
// React.lazy caches a rejected import for the component's lifetime, so a
// failed load swaps in a fresh loader: the next attempt imports again.
function createModelViewer() {
  return lazy(() =>
    import('./ModelViewer').catch((error: unknown) => {
      ModelViewer = createModelViewer();
      throw error;
    })
  );
}
let ModelViewer = createModelViewer();

// Helper function to check if a file is a markdown file
function isMarkdownFileType(file: FileType): boolean {
  const fileName = file.name.toLowerCase();
  return (
    fileName.endsWith('.md') || fileName.endsWith('.markdown') || file.mime_type === 'text/markdown'
  );
}

function FileHeader({
  file,
  onDownload,
  downloadError,
}: {
  file: FileType;
  onDownload: () => void;
  downloadError?: string | null;
}) {
  return (
    <div className="flex flex-col border-b">
      <div className="flex items-start justify-between p-2">
        <div>
          <h3 className="font-medium">{file.name}</h3>
          <div className="space-y-1 text-sm text-muted-foreground">
            <div>
              {(file.size / 1024).toFixed(1)} KB • {file.mime_type || 'Unknown type'}
            </div>
            <div>Modified {formatDistanceToNow(new Date(file.modified), { addSuffix: true })}</div>
          </div>
        </div>
        <Button
          variant="ghost"
          size="icon"
          title="Download file"
          aria-label="Download file"
          onClick={onDownload}
        >
          <Download className="h-4 w-4" />
        </Button>
      </div>
      {downloadError && <div className="px-2 pb-2 text-sm text-destructive">{downloadError}</div>}
    </div>
  );
}

interface FilePreviewProps {
  file: FileType;
  conversationId: string;
  root?: WorkspaceRoot;
  /** Server that owns the conversation; defaults to the primary server. */
  serverId?: string;
}

export function FilePreview({
  file,
  conversationId,
  root = 'workspace',
  serverId,
}: FilePreviewProps) {
  const [preview, setPreview] = useState<FilePreview | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [downloadError, setDownloadError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [viewerAttempt, setViewerAttempt] = useState(0);
  const activeControllerRef = useRef<AbortController | null>(null);

  const { previewFile, downloadFile } = useWorkspaceApi(serverId);

  const loadPreview = useCallback(async () => {
    // Abort any in-flight fetch to prevent stale blob URLs being created
    // after the component unmounts or switches to a different file.
    activeControllerRef.current?.abort();
    const controller = new AbortController();
    activeControllerRef.current = controller;

    try {
      setLoading(true);
      setError(null);
      setDownloadError(null);
      const data = await previewFile(conversationId, file.path, root, controller.signal);
      if (controller.signal.aborted) {
        // Revoke any blob URL that was created before the abort was detected.
        if (
          'content' in data &&
          typeof data.content === 'string' &&
          data.content.startsWith('blob:')
        ) {
          URL.revokeObjectURL(data.content);
        }
        return;
      }
      setPreview(data);
    } catch (err) {
      if (controller.signal.aborted) return;
      setError(err instanceof Error ? err.message : 'Failed to load preview');
    } finally {
      if (!controller.signal.aborted) {
        setLoading(false);
      }
    }
  }, [file.path, conversationId, previewFile, root]);

  const handleDownload = useCallback(async () => {
    try {
      setDownloadError(null);
      await downloadFile(conversationId, file.path, root);
    } catch (err) {
      setDownloadError(err instanceof Error ? err.message : 'Download failed');
    }
  }, [downloadFile, conversationId, file.path, root]);

  useEffect(() => {
    loadPreview();
  }, [loadPreview]);

  // Abort any in-flight preview fetch on unmount.
  useEffect(() => {
    return () => {
      activeControllerRef.current?.abort();
    };
  }, []);

  // Revoke blob URLs when the preview changes or on unmount.
  // Covers images and self-contained model formats (GLB/USDZ) that use blob URLs.
  // glTF previews use direct workspace URLs, so no revocation is needed there.
  useEffect(() => {
    return () => {
      if (preview && preview.type !== 'binary') {
        const { content } = preview;
        if (content.startsWith('blob:')) {
          URL.revokeObjectURL(content);
        }
      }
    };
  }, [preview]);

  if (loading) {
    return (
      <div className="flex h-full items-center justify-center">
        <Loader2 className="h-6 w-6 animate-spin" />
      </div>
    );
  }

  if (error) {
    return <div className="flex h-full items-center justify-center text-destructive">{error}</div>;
  }

  if (!preview) {
    return null;
  }

  const isMarkdownFile = isMarkdownFileType(file);

  switch (preview.type) {
    case 'text':
      return (
        <div className="flex h-full flex-col">
          <FileHeader file={file} onDownload={handleDownload} downloadError={downloadError} />
          <div className="flex-1 overflow-auto">
            {isMarkdownFile ? (
              <MarkdownPreviewTabs
                content={preview.content}
                language={file.mime_type?.split('/')[1] || 'markdown'}
              />
            ) : (
              <CodeDisplay
                code={preview.content}
                language={file.mime_type?.split('/')[1] || 'plaintext'}
                maxHeight="none"
              />
            )}
          </div>
        </div>
      );
    case 'image':
      return (
        <div className="flex h-full flex-col">
          <FileHeader file={file} onDownload={handleDownload} downloadError={downloadError} />
          <div className="flex flex-1 items-center justify-center overflow-auto p-4">
            <img
              src={preview.content}
              alt={file.name}
              className="max-h-full max-w-full object-contain"
            />
          </div>
        </div>
      );
    case 'model3d': {
      // glTF/GLB/USDZ get an interactive 3D viewer; OBJ/STL get a download prompt.
      const isGltfLike = /\.(gltf|glb|usdz)$/i.test(file.name);
      return (
        <div className="flex h-full flex-col">
          <FileHeader file={file} onDownload={handleDownload} downloadError={downloadError} />
          <div className="flex flex-1 items-center justify-center overflow-hidden">
            {isGltfLike ? (
              <Suspense fallback={<Loader2 className="h-6 w-6 animate-spin" />}>
                {/* The lazy chunk can fail to load (stale tab after a redeploy,
                    transient network). Without a local boundary that error would
                    reach the page-wide boundary and replace the whole chat, so a
                    failed optional preview gets an inline fallback instead. */}
                <ErrorBoundary
                  key={`${file.path}:${viewerAttempt}`}
                  fallback={
                    <div className="flex flex-col items-center gap-2 p-4 text-center text-sm text-muted-foreground">
                      <p>Could not load the 3D viewer.</p>
                      <p>Use the download button above to open this file locally.</p>
                      <Button
                        variant="outline"
                        size="sm"
                        onClick={() => setViewerAttempt((n) => n + 1)}
                      >
                        Try again
                      </Button>
                    </div>
                  }
                >
                  <ModelViewer src={preview.content} />
                </ErrorBoundary>
              </Suspense>
            ) : (
              <div className="flex flex-col items-center gap-2 text-center text-muted-foreground">
                <p>OBJ/STL preview not available inline.</p>
                <p className="text-sm">Use the download button to open in a local viewer.</p>
              </div>
            )}
          </div>
        </div>
      );
    }
    case 'binary':
      return (
        <div className="flex h-full flex-col">
          <FileHeader file={file} onDownload={handleDownload} downloadError={downloadError} />
          <div className="flex flex-1 items-center justify-center">
            <p className="text-muted-foreground">Binary file — use the download button above</p>
          </div>
        </div>
      );
    default:
      return null;
  }
}
