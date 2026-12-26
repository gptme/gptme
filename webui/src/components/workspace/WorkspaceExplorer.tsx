import { useState, useEffect, useCallback, useRef } from 'react';
import { FileArchive, Loader2, RefreshCw } from 'lucide-react';
import { useApi } from '@/contexts/ApiContext';
import { useWorkspaceApi } from '@/utils/workspaceApi';
import { FileList } from './FileList';
import { FilePreview } from './FilePreview';
import { PathSegments } from './PathSegments';
import { Switch } from '@/components/ui/switch';
import { Label } from '@/components/ui/label';
import { Button } from '@/components/ui/button';
import type { FileType } from '@/types/workspace';
import type { WorkspaceRoot } from '@/stores/workspaceExplorer';
import { workspaceNavigateTo$ } from '@/stores/workspaceExplorer';
import { use$ } from '@legendapp/state/react';

const LIST_REFRESH_MS = 5000;

interface WorkspaceExplorerProps {
  conversationId: string;
  /** Server that owns the conversation; defaults to the primary server. */
  serverId?: string;
}

export function WorkspaceExplorer(props: WorkspaceExplorerProps) {
  // A file opened from the other split pane belongs to a conversation the panel is
  // not showing. Browse that one until the panel itself moves to another conversation.
  const [source, setSource] = useState<{
    panelConversationId: string;
    panelServerId?: string;
    target: WorkspaceExplorerProps;
  } | null>(null);
  const { conversationId, serverId } =
    source?.panelConversationId === props.conversationId && source.panelServerId === props.serverId
      ? source.target
      : props;
  const [files, setFiles] = useState<FileType[]>([]);
  const [currentPath, setCurrentPath] = useState('');
  const [selectedFile, setSelectedFile] = useState<FileType | null>(null);
  const [showHidden, setShowHidden] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [activeRoot, setActiveRoot] = useState<WorkspaceRoot>('workspace');
  // The folder a ZIP download failed for, so the error stays with it.
  const [zipError, setZipError] = useState<{ folder: string; message: string } | null>(null);
  const [zipping, setZipping] = useState(false);

  const [workspaceRoot, setWorkspaceRoot] = useState<string>('');
  const { getClient } = useApi();
  const api = getClient(serverId);
  const { listWorkspace, downloadFolderZip } = useWorkspaceApi(serverId);

  // Only the latest listing request may update state: switching root, path or
  // show-hidden while a request is pending must not let the older response win.
  const latestRequestRef = useRef(0);
  // File to select once the listing requested by an external navigation lands.
  const pendingSelectRef = useRef<{
    conversationId: string;
    root: WorkspaceRoot;
    path: string;
    name: string;
  } | null>(null);
  // Bumped by external navigation so it lists again even when root and path are unchanged.
  const [navigationCount, setNavigationCount] = useState(0);

  // When the panel moves to another conversation, forget what was opened from elsewhere.
  // Otherwise returning to the first conversation would browse the old source again or
  // select a file nobody asked for. Declared before the navigation effect, so a navigation
  // arriving in the same commit sets its selection afterwards.
  useEffect(() => {
    setSource((current) =>
      current?.panelConversationId === props.conversationId &&
      current.panelServerId === props.serverId
        ? current
        : null
    );
    pendingSelectRef.current = null;
    setSelectedFile(null);
  }, [props.conversationId, props.serverId]);

  // Listen for external navigation requests (e.g. from "open in workspace" in ChatMessage)
  const navigateTo = use$(workspaceNavigateTo$);
  useEffect(() => {
    if (!navigateTo) return;
    const { root, path, selectName } = navigateTo;
    const target = navigateTo.source ?? { conversationId: props.conversationId };
    workspaceNavigateTo$.set(null);
    setSource(
      navigateTo.source
        ? {
            panelConversationId: props.conversationId,
            panelServerId: props.serverId,
            target,
          }
        : null
    );
    // Always list again: the shown files may predate the requested one, or be an error.
    // An older listing still in flight must not consume the new selection.
    latestRequestRef.current++;
    pendingSelectRef.current = selectName
      ? { conversationId: target.conversationId, root, path, name: selectName }
      : null;
    setNavigationCount((count) => count + 1);
    // A dotfile is absent from the default listing, so show hidden files to find it.
    if (selectName?.startsWith('.')) setShowHidden(true);
    setActiveRoot(root);
    setCurrentPath(path);
    setSelectedFile(null);
  }, [navigateTo, props.conversationId, props.serverId]);

  // `silent`: the periodic re-read keeps the list on screen and ignores errors.
  const loadFiles = useCallback(
    async (silent = false) => {
      const requestId = ++latestRequestRef.current;
      const isCurrent = () => requestId === latestRequestRef.current;
      try {
        if (!silent) {
          setLoading(true);
          setError(null);
        }
        const data = await listWorkspace(conversationId, currentPath, showHidden, activeRoot);
        if (isCurrent()) {
          setError(null);
          setFiles(data);
          // A file gptme wrote again: the preview reads it again.
          setSelectedFile((selected) => {
            const now = selected && data.find((f) => f.path === selected.path);
            return now && (now.modified !== selected.modified || now.size !== selected.size)
              ? now
              : selected;
          });
          const pending = pendingSelectRef.current;
          // On mount, the initial listing may still be current for another directory
          // or conversation.
          if (
            pending?.conversationId === conversationId &&
            pending.root === activeRoot &&
            pending.path === currentPath
          ) {
            pendingSelectRef.current = null;
            setSelectedFile(data.find((f) => f.type === 'file' && f.name === pending.name) ?? null);
          }
        }
      } catch (err) {
        if (!isCurrent() || silent) return;
        pendingSelectRef.current = null;
        console.error('Error loading workspace:', err);
        setError(err instanceof Error ? err.message : 'Failed to load workspace');
      } finally {
        if (isCurrent()) setLoading(false);
      }
    },
    [conversationId, currentPath, showHidden, activeRoot, listWorkspace]
  );

  // Load chat config to get workspace root path
  useEffect(() => {
    const loadChatConfig = async () => {
      try {
        const config = await api.getChatConfig(conversationId);
        setWorkspaceRoot(config.chat.workspace || '');
      } catch (err) {
        console.error('Error loading chat config:', err);
        // Set a default workspace root if config loading fails
        setWorkspaceRoot('.');
      }
    };

    loadChatConfig();
  }, [api, conversationId]);

  useEffect(() => {
    loadFiles();
  }, [loadFiles, navigationCount]);

  // Follow what gptme writes: read the folder again every few seconds while the
  // page is visible and nothing else is loading.
  // One re-read at a time: on a slow server, a newer one would discard each answer.
  // The flag belongs to this folder and server: an old request must not hold up a new one.
  useEffect(() => {
    if (loading) return;
    let pending = false;
    const timer = window.setInterval(() => {
      if (pending || document.visibilityState !== 'visible') return;
      pending = true;
      loadFiles(true).finally(() => {
        pending = false;
      });
    }, LIST_REFRESH_MS);
    return () => window.clearInterval(timer);
  }, [loadFiles, loading]);

  const folder = JSON.stringify([serverId, conversationId, activeRoot, currentPath]);

  const handleZip = async () => {
    setZipError(null);
    setZipping(true);
    try {
      await downloadFolderZip(conversationId, currentPath, showHidden, activeRoot);
    } catch (err) {
      setZipError({ folder, message: err instanceof Error ? err.message : 'Download failed' });
    } finally {
      setZipping(false);
    }
  };

  const handleFileClick = (file: FileType) => {
    setSelectedFile(file);
  };

  const handleDirectoryClick = (path: string) => {
    pendingSelectRef.current = null;
    setCurrentPath(path);
    setSelectedFile(null);
  };

  const handleRootChange = (root: WorkspaceRoot) => {
    pendingSelectRef.current = null;
    setActiveRoot(root);
    setCurrentPath('');
    setSelectedFile(null);
  };

  return (
    <div className="flex h-full flex-col">
      {/* Root selector tabs */}
      <div className="flex border-b">
        <button
          className={`flex-1 px-3 py-2 text-sm font-medium transition-colors ${
            activeRoot === 'workspace'
              ? 'border-b-2 border-primary text-primary'
              : 'text-muted-foreground hover:text-foreground'
          }`}
          onClick={() => handleRootChange('workspace')}
        >
          Workspace
        </button>
        <button
          className={`flex-1 px-3 py-2 text-sm font-medium transition-colors ${
            activeRoot === 'attachments'
              ? 'border-b-2 border-primary text-primary'
              : 'text-muted-foreground hover:text-foreground'
          }`}
          onClick={() => handleRootChange('attachments')}
        >
          Attachments
        </button>
      </div>

      {/* A long path scrolls in its own line; it must not push the buttons out of the panel. */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b p-2">
        <PathSegments
          path={currentPath}
          workspaceRoot={activeRoot === 'workspace' ? workspaceRoot : 'attachments'}
          onNavigate={handleDirectoryClick}
        />
        <div className="flex min-w-0 items-center space-x-2">
          <Button
            variant="ghost"
            size="icon"
            title="Read the folder again"
            aria-label="Read the folder again"
            onClick={() => loadFiles()}
          >
            <RefreshCw className="h-4 w-4" />
          </Button>
          <Button
            variant="ghost"
            size="icon"
            title="Download all as ZIP"
            aria-label="Download all as ZIP"
            disabled={zipping}
            onClick={handleZip}
          >
            {zipping ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <FileArchive className="h-4 w-4" />
            )}
          </Button>
          <Switch id="show-hidden" checked={showHidden} onCheckedChange={setShowHidden} />
          <Label htmlFor="show-hidden">Show hidden files</Label>
        </div>
      </div>
      {zipError?.folder === folder && (
        <div role="alert" className="border-b px-4 py-2 text-sm text-destructive">
          {zipError.message}
        </div>
      )}

      <div className="flex min-h-0 flex-1 flex-col">
        <div className="max-h-[45%] w-full shrink-0 overflow-hidden border-b">
          {error ? (
            <div className="flex h-full items-center justify-center text-destructive">{error}</div>
          ) : loading ? (
            <div
              className="flex h-full items-center justify-center"
              role="status"
              aria-label="Loading files"
            >
              <Loader2 className="h-6 w-6 animate-spin" />
            </div>
          ) : (
            <FileList
              files={files}
              currentPath={currentPath}
              onFileClick={handleFileClick}
              onDirectoryClick={handleDirectoryClick}
            />
          )}
        </div>
        <div className="min-h-0 w-full flex-1 overflow-hidden">
          {selectedFile ? (
            <FilePreview
              key={`${serverId}:${conversationId}:${activeRoot}:${selectedFile.path}`}
              file={selectedFile}
              conversationId={conversationId}
              root={activeRoot}
              serverId={serverId}
            />
          ) : (
            <div className="flex h-full items-center justify-center text-muted-foreground">
              Select a file to preview
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
