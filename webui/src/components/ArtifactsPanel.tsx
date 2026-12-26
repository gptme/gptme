import { useCallback, useEffect, useRef, useState } from 'react';
import { formatDistanceToNow } from 'date-fns';
import { FolderOpen, Loader2, Package, RefreshCw } from 'lucide-react';
import { FilePreview } from '@/components/workspace/FilePreview';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { use$ } from '@legendapp/state/react';
import { artifactFocus$, rightSidebarActiveTab$, rightSidebarVisible$ } from '@/stores/sidebar';
import { workspaceNavigateTo$, type WorkspaceRoot } from '@/stores/workspaceExplorer';
import type { Artifact } from '@/types/artifact';
import type { FileType } from '@/types/workspace';
import { useArtifactsApi } from '@/utils/artifactsApi';

interface ArtifactsPanelProps {
  conversationId: string;
  /** Server that owns the conversation; defaults to the primary server. */
  serverId?: string;
}

function getAttachmentRelativePath(sourcePath: string): string {
  return sourcePath.replace(/^attachments\/?/, '');
}

/** Which workspace root an artifact is previewed/downloaded under, or null if it isn't file-backed. */
function previewRootFor(artifact: Artifact): WorkspaceRoot | null {
  if (!artifact.source.path) return null;
  if (artifact.source.type === 'attachment') return 'attachments';
  if (artifact.source.type === 'workspace') return 'workspace';
  return null;
}

function toPreviewFile(artifact: Artifact): FileType | null {
  const root = previewRootFor(artifact);
  if (!root || !artifact.source.path) {
    return null;
  }

  return {
    name: artifact.title,
    // attachment paths are stored logdir-relative ("attachments/x"); workspace
    // paths are already workspace-relative.
    path:
      root === 'attachments'
        ? getAttachmentRelativePath(artifact.source.path)
        : artifact.source.path,
    type: 'file',
    size: artifact.size ?? 0,
    modified: artifact.created_at,
    mime_type: artifact.mime_type,
  };
}

function DiffBlock({ diff }: { diff: string }) {
  return (
    <pre className="h-full overflow-auto bg-muted/30 p-3 font-mono text-xs leading-relaxed">
      {diff.split('\n').map((line, i) => {
        const cls = line.startsWith('+')
          ? 'text-green-600 dark:text-green-400'
          : line.startsWith('-')
            ? 'text-red-600 dark:text-red-400'
            : 'text-muted-foreground';
        return (
          <div key={i} className={cls}>
            {line || ' '}
          </div>
        );
      })}
    </pre>
  );
}

function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatCreatedAt(createdAt: string): string {
  const createdDate = new Date(createdAt);
  if (Number.isNaN(createdDate.getTime())) {
    return 'Unknown time';
  }

  return formatDistanceToNow(createdDate, { addSuffix: true });
}

export function ArtifactsPanel({ conversationId, serverId }: ArtifactsPanelProps) {
  const [artifacts, setArtifacts] = useState<Artifact[]>([]);
  const [selectedArtifactId, setSelectedArtifactId] = useState<string | null>(null);
  const [showDiff, setShowDiff] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  // Bumped when a load settles. A fast reload can batch loading true->false into
  // no visible change, so effects that wait for a load key on this instead.
  const [loadsSettled, setLoadsSettled] = useState(0);

  const { listArtifacts } = useArtifactsApi(serverId);
  const fetchControllerRef = useRef<AbortController | null>(null);

  const loadArtifacts = useCallback(
    async (signal?: AbortSignal) => {
      setLoading(true);
      setError(null);
      try {
        const data = await listArtifacts(conversationId, signal);
        if (!signal?.aborted) {
          setArtifacts(data);
          setLoading(false);
          setLoadsSettled((n) => n + 1);
        }
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        console.error('Error loading artifacts:', err);
        setError(err instanceof Error ? err.message : 'Failed to load artifacts');
        setLoading(false);
        setLoadsSettled((n) => n + 1);
      }
    },
    [conversationId, listArtifacts]
  );

  const startLoad = useCallback(() => {
    fetchControllerRef.current?.abort();
    const controller = new AbortController();
    fetchControllerRef.current = controller;
    void loadArtifacts(controller.signal);
  }, [loadArtifacts]);

  useEffect(() => {
    startLoad();
    return () => fetchControllerRef.current?.abort();
  }, [startLoad]);

  useEffect(() => {
    if (!artifacts.length) {
      setSelectedArtifactId(null);
      return;
    }

    if (!selectedArtifactId || !artifacts.some((artifact) => artifact.id === selectedArtifactId)) {
      setSelectedArtifactId(artifacts[0].id);
    }
  }, [artifacts, selectedArtifactId]);

  // A focus request (e.g. from the conversation summary) waits until its artifact
  // is in the loaded list, then selects it once. Declared after the default
  // selection so its update wins when both run in the same commit.
  // If the panel was already open, the artifact can be newer than its list:
  // reload once per request, then give up rather than loop.
  const focus = use$(artifactFocus$);
  const reloadedForFocusRef = useRef<string | null>(null);
  useEffect(() => {
    if (!focus || loading) return;
    const finish = () => {
      reloadedForFocusRef.current = null;
      artifactFocus$.set(null);
    };
    if (focus.conversationId !== conversationId) {
      finish();
      return;
    }
    if (artifacts.some((artifact) => artifact.id === focus.artifactId)) {
      setSelectedArtifactId(focus.artifactId);
      finish();
    } else if (reloadedForFocusRef.current !== focus.artifactId) {
      reloadedForFocusRef.current = focus.artifactId;
      startLoad();
    } else {
      finish();
    }
  }, [focus, artifacts, conversationId, loading, loadsSettled, startLoad]);

  const selectedArtifact = artifacts.find((artifact) => artifact.id === selectedArtifactId) ?? null;
  const selectedFile = selectedArtifact ? toPreviewFile(selectedArtifact) : null;
  const selectedDiff = selectedArtifact?.diff ?? null;

  // Default to the diff view when a selection has changes to show.
  useEffect(() => {
    setShowDiff(!!selectedDiff);
  }, [selectedArtifactId, selectedDiff]);

  const openInWorkspaceRoot: WorkspaceRoot | null = selectedArtifact
    ? previewRootFor(selectedArtifact)
    : null;

  const handleOpenInWorkspace = () => {
    if (!selectedArtifact?.source.path || !openInWorkspaceRoot) {
      return;
    }

    const relativePath =
      openInWorkspaceRoot === 'attachments'
        ? getAttachmentRelativePath(selectedArtifact.source.path)
        : selectedArtifact.source.path;
    const directory = relativePath.includes('/')
      ? relativePath.slice(0, relativePath.lastIndexOf('/'))
      : '';

    workspaceNavigateTo$.set({
      path: directory,
      root: openInWorkspaceRoot,
      selectName: relativePath.slice(relativePath.lastIndexOf('/') + 1),
    });
    rightSidebarVisible$.set(true);
    rightSidebarActiveTab$.set('workspace');
  };

  return (
    <div className="flex h-full flex-col">
      <div className="flex items-center justify-between border-b p-4">
        <div className="flex items-center gap-2">
          <Package className="h-4 w-4 text-muted-foreground" />
          <div>
            <h2 className="text-sm font-medium">Artifacts</h2>
            <p className="text-xs text-muted-foreground">
              {artifacts.length} artifact{artifacts.length === 1 ? '' : 's'}
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <Button variant="outline" size="sm" onClick={startLoad} title="Refresh">
            <RefreshCw className="mr-2 h-4 w-4" />
            Refresh
          </Button>
          <Button
            variant="outline"
            size="sm"
            onClick={handleOpenInWorkspace}
            disabled={!openInWorkspaceRoot || !selectedArtifact?.source.path}
            title="Open in workspace viewer"
          >
            <FolderOpen className="mr-2 h-4 w-4" />
            Open in workspace
          </Button>
        </div>
      </div>

      <div className="flex min-h-0 flex-1 flex-col">
        <div className="max-h-[45%] w-full shrink-0 overflow-auto border-b">
          {loading ? (
            <div className="flex h-full items-center justify-center">
              <Loader2 className="h-6 w-6 animate-spin" />
            </div>
          ) : error ? (
            <div className="flex h-full items-center justify-center p-4 text-center text-destructive">
              {error}
            </div>
          ) : artifacts.length === 0 ? (
            <div className="flex h-full items-center justify-center p-4 text-center text-muted-foreground">
              No artifacts yet. Uploaded files and generated attachments will show up here.
            </div>
          ) : (
            <div className="divide-y">
              {artifacts.map((artifact) => {
                const isSelected = artifact.id === selectedArtifactId;

                return (
                  <button
                    key={artifact.id}
                    type="button"
                    aria-pressed={isSelected}
                    onClick={() => setSelectedArtifactId(artifact.id)}
                    className={`w-full px-4 py-3 text-left transition-colors hover:bg-muted/50 ${
                      isSelected ? 'bg-muted' : ''
                    }`}
                  >
                    <div className="flex items-start justify-between gap-3">
                      <div className="min-w-0">
                        <div className="truncate text-sm font-medium">{artifact.title}</div>
                        <div className="mt-1 text-xs text-muted-foreground">
                          {formatCreatedAt(artifact.created_at)}
                          {artifact.size !== null ? ` • ${formatFileSize(artifact.size)}` : ''}
                        </div>
                      </div>
                      <Badge variant="secondary" className="shrink-0 lowercase">
                        {artifact.kind}
                      </Badge>
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </div>

        {selectedDiff && (
          <div className="flex shrink-0 items-center gap-1 border-b px-3 py-1.5">
            <Button
              variant={showDiff ? 'secondary' : 'ghost'}
              size="sm"
              className="h-6 px-2 text-xs"
              onClick={() => setShowDiff(true)}
            >
              Diff
            </Button>
            <Button
              variant={!showDiff ? 'secondary' : 'ghost'}
              size="sm"
              className="h-6 px-2 text-xs"
              onClick={() => setShowDiff(false)}
              disabled={!selectedFile || !openInWorkspaceRoot}
            >
              Preview
            </Button>
          </div>
        )}

        <div className="min-h-0 w-full flex-1 overflow-hidden">
          {selectedDiff && showDiff ? (
            <DiffBlock diff={selectedDiff} />
          ) : selectedArtifact && selectedFile && openInWorkspaceRoot ? (
            <FilePreview
              key={`${serverId}:${conversationId}:${openInWorkspaceRoot}:${selectedFile.path}`}
              file={selectedFile}
              conversationId={conversationId}
              root={openInWorkspaceRoot}
              serverId={serverId}
            />
          ) : selectedArtifact ? (
            <div className="flex h-full flex-col items-center justify-center gap-2 p-4 text-center">
              <Package className="h-8 w-8 text-muted-foreground" />
              <div className="text-sm font-medium">{selectedArtifact.title}</div>
              <div className="text-sm text-muted-foreground">
                Preview is not available for this artifact type yet.
              </div>
            </div>
          ) : (
            <div className="flex h-full items-center justify-center text-muted-foreground">
              Select an artifact to preview
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
