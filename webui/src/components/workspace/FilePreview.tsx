import { lazy, Suspense, useEffect, useRef, useState, useCallback } from 'react';
import { Download, Loader2 } from 'lucide-react';
import { formatDistanceToNow } from 'date-fns';
import { useWorkspaceApi } from '@/utils/workspaceApi';
import type { FileType, FilePreview } from '@/types/workspace';
import type { WorkspaceRoot } from '@/stores/workspaceExplorer';
import { ErrorBoundary } from '@/components/ErrorBoundary';
import { Button } from '@/components/ui/button';
import { PreviewTabs } from '@/components/PreviewTabs';
import { CsvTable } from './CsvTable';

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

const OFFICE_KINDS: Record<string, string> = {
  doc: 'a Word document',
  docx: 'a Word document',
  xls: 'an Excel workbook',
  xlsx: 'an Excel workbook',
  ppt: 'a PowerPoint presentation',
  pptx: 'a PowerPoint presentation',
  zip: 'a ZIP archive',
};

// A long text file loads this much first; "Show more" asks for four times as much,
// up to the server's limit (MAX_PREVIEW_BYTES).
const FIRST_TEXT_BYTES = 256 * 1024;
const MAX_TEXT_BYTES = 10 * 1024 * 1024;

// Files that get the rendered Preview tab, by extension or MIME type.
function previewLanguageFor(file: FileType): 'markdown' | 'html' | null {
  const fileName = file.name.toLowerCase();
  if (/\.(md|markdown)$/.test(fileName) || file.mime_type === 'text/markdown') return 'markdown';
  if (/\.html?$/.test(fileName) || file.mime_type === 'text/html') return 'html';
  return null;
}

function FileHeader({
  file,
  onDownload,
  downloadError,
  busy,
}: {
  file: FileType;
  busy?: boolean;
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
        {busy && <Loader2 className="ml-auto mt-3 h-4 w-4 animate-spin" />}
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
  // How much of a long text file to load (the panel mounts a new preview per file).
  const [textBytes, setTextBytes] = useState(FIRST_TEXT_BYTES);
  // Which file is on screen, and how much of it was asked for.
  const [shown, setShown] = useState<{ path: string; bytes: number } | null>(null);
  const shownPathRef = useRef<string | null>(null);
  shownPathRef.current = shown?.path ?? null;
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
      const data = await previewFile(conversationId, file.path, root, controller.signal, textBytes);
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
      setShown({ path: file.path, bytes: textBytes });
    } catch (err) {
      if (controller.signal.aborted) return;
      // Keep the existing preview on screen if a background refresh fails.
      if (shownPathRef.current === file.path) return;
      setError(err instanceof Error ? err.message : 'Failed to load preview');
    } finally {
      if (!controller.signal.aborted) {
        setLoading(false);
      }
    }
  }, [file.path, conversationId, previewFile, root, textBytes]);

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
    // Read it again when gptme writes the open file.
  }, [loadPreview, file.modified, file.size]);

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

  // "Show more" and a rewritten file keep the preview on screen, with its view and
  // scroll position.
  const refreshing = loading && preview !== null && shown?.path === file.path;

  if (loading && !refreshing) {
    return (
      <div className="flex h-full items-center justify-center">
        <Loader2 className="h-6 w-6 animate-spin" />
      </div>
    );
  }

  if (error) {
    return <div className="flex h-full items-center justify-center text-destructive">{error}</div>;
  }

  if (!preview || !shown) {
    return null;
  }

  const previewLanguage = previewLanguageFor(file);
  const showMore =
    shown.bytes < MAX_TEXT_BYTES
      ? () => {
          const bytes = Math.min(shown.bytes * 4, MAX_TEXT_BYTES);
          // Already asked for that much and it failed: ask again.
          if (bytes === textBytes) void loadPreview();
          else setTextBytes(bytes);
        }
      : undefined;

  switch (preview.type) {
    case 'text':
      if (/\.(csv|tsv)$/i.test(file.name)) {
        return (
          <div className="flex h-full flex-col">
            <FileHeader
              file={file}
              onDownload={handleDownload}
              downloadError={downloadError}
              busy={refreshing}
            />
            <CsvTable
              content={preview.content}
              separator={/\.tsv$/i.test(file.name) ? '\t' : undefined}
              truncated={preview.truncated}
              onShowMore={showMore}
            />
          </div>
        );
      }
      return (
        <div className="flex h-full flex-col">
          <FileHeader
            file={file}
            onDownload={handleDownload}
            downloadError={downloadError}
            busy={refreshing}
          />
          <div className="flex min-h-0 flex-1 flex-col overflow-auto">
            <PreviewTabs
              variant="panel"
              content={preview.content}
              language={previewLanguage ?? (file.mime_type?.split('/')[1] || 'plaintext')}
              truncated={preview.truncated}
              totalSize={preview.total_size}
              onShowMore={showMore}
            />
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
    case 'audio':
    case 'video':
    case 'pdf':
      return (
        <div className="flex h-full flex-col">
          <FileHeader file={file} onDownload={handleDownload} downloadError={downloadError} />
          <div className="flex min-h-0 flex-1 items-center justify-center p-2">
            {preview.type === 'audio' && (
              <audio controls src={preview.content} aria-label={file.name} className="w-full" />
            )}
            {preview.type === 'video' && (
              <video
                controls
                src={preview.content}
                aria-label={file.name}
                className="max-h-full max-w-full"
              />
            )}
            {preview.type === 'pdf' && (
              // <object> shows its children where the browser has no PDF view (phones).
              <object
                data={preview.content}
                type="application/pdf"
                aria-label={file.name}
                className="h-full w-full"
              >
                <div className="flex flex-col items-center gap-2 p-4 text-center">
                  <p>This browser can't show a PDF here.</p>
                  <Button variant="outline" onClick={handleDownload}>
                    Download
                  </Button>
                </div>
              </object>
            )}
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
          <div className="flex flex-1 flex-col items-center justify-center gap-2 p-4 text-center">
            <p className="text-muted-foreground">
              {`This is ${OFFICE_KINDS[file.name.split('.').pop()?.toLowerCase() ?? ''] ?? 'a file'} that can't be shown here.`}
            </p>
            <Button variant="outline" onClick={handleDownload}>
              Download
            </Button>
          </div>
        </div>
      );
    default:
      return null;
  }
}
