import { useCallback, useState, type FC, type ReactNode } from 'react';
import { Download, ExternalLink, FileText, FolderOpen } from 'lucide-react';
import { toast } from 'sonner';
import { Dialog, DialogContent, DialogTitle } from '@/components/ui/dialog';
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip';
import { useApi } from '@/contexts/ApiContext';
import { useImageSrc } from '@/hooks/useImageSrc';
import { rightSidebarActiveTab$, rightSidebarVisible$ } from '@/stores/sidebar';
import { workspaceNavigateTo$ } from '@/stores/workspaceExplorer';
import { withLocalAddressSpace } from '@/utils/addressSpace';
import { saveBlob } from '@/utils/workspaceApi';

interface AttachedFile {
  /** Path in the conversation folder, without parent references. */
  path: string;
  name: string;
  url: string;
  authHeader: string | null;
}

async function fetchFile({ url, authHeader }: AttachedFile): Promise<Blob> {
  const response = await fetch(
    url,
    withLocalAddressSpace(url, { headers: authHeader ? { Authorization: authHeader } : undefined })
  );
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.blob();
}

/**
 * The type a file may have in a tab of its own, or null to save it instead.
 * A blob URL belongs to this page's origin, so HTML and SVG must not run there.
 */
function tabType(type: string): string | null {
  const mime = type.split(';')[0].trim().toLowerCase();
  if (/^(application\/pdf|image\/(png|jpeg|gif|webp))$/.test(mime)) return mime;
  if (/^(text\/[\w.+-]+|application\/json)$/.test(mime)) return 'text/plain;charset=utf-8';
  return null;
}

async function openInTab(file: AttachedFile) {
  // Opened before the request: a browser blocks a tab that no click asked for.
  const tab = window.open('', '_blank');
  if (tab) tab.opener = null;
  try {
    const blob = await fetchFile(file);
    const type = tabType(blob.type);
    if (!tab || !type) {
      tab?.close();
      saveBlob(blob, file.name);
      return;
    }
    const url = URL.createObjectURL(new Blob([blob], { type }));
    tab.location.href = url;
    // Reloading the tab, or saving from its PDF viewer, reads the URL again.
    const timer = setInterval(() => {
      if (!tab.closed) return;
      clearInterval(timer);
      URL.revokeObjectURL(url);
    }, 5000);
  } catch (error) {
    tab?.close();
    throw error;
  }
}

const download = async (file: AttachedFile) => saveBlob(await fetchFile(file), file.name);

interface FileLinkProps {
  file: AttachedFile;
  /** What a click does when the browser can't follow the link itself. */
  action: (file: AttachedFile) => Promise<void>;
  className: string;
  title?: string;
  /** Attributes of the plain link. */
  link: { download: string } | { target: '_blank'; rel: string };
  children: ReactNode;
}

const NEW_TAB = { target: '_blank', rel: 'noopener noreferrer' } as const;

/**
 * A link can't send an `Authorization` header, so on a server that needs one
 * this is a button that fetches the file: a link would still offer the browser's
 * own "Save link as" and middle click, which the server refuses.
 */
const FileLink: FC<FileLinkProps> = ({ file, action, link, children, ...shared }) => {
  if (!file.authHeader) {
    return (
      <a href={file.url} {...link} {...shared} onClick={(e) => e.stopPropagation()}>
        {children}
      </a>
    );
  }
  return (
    <button
      type="button"
      {...shared}
      onClick={(e) => {
        e.stopPropagation();
        action(file).catch((error) =>
          toast.error(`Could not get ${file.name}`, {
            description: error instanceof Error ? error.message : undefined,
          })
        );
      }}
    >
      {children}
    </button>
  );
};

const AttachedImage: FC<{ file: AttachedFile }> = ({ file }) => {
  const request = `${file.url}\n${file.authHeader ?? ''}`;
  // A failure belongs to one request: a refreshed token gets a fresh try.
  const [failedRequest, setFailedRequest] = useState<string>();
  // Forget it once the request moves on, so the same token returning can try again.
  if (failedRequest !== undefined && failedRequest !== request) setFailedRequest(undefined);
  const [open, setOpen] = useState(false);
  const fail = useCallback(() => setFailedRequest(request), [request]);
  const src = useImageSrc(file.url, file.authHeader, fail);
  const extension = file.name.split('.').pop()?.toUpperCase();

  return (
    <div className="max-w-md">
      {failedRequest === request ? (
        <div className="rounded-md border border-red-200 bg-red-50 p-4 text-sm text-red-600 dark:border-red-800 dark:bg-red-900/20 dark:text-red-400">
          ⚠️ Failed to load image
        </div>
      ) : (
        <Tooltip>
          <TooltipTrigger asChild>
            <button
              type="button"
              className="block cursor-zoom-in text-left"
              onClick={() => setOpen(true)}
            >
              {src ? (
                <img
                  src={src}
                  alt={file.name}
                  className="rounded-md border border-border transition-opacity hover:opacity-90"
                  onError={fail}
                />
              ) : (
                <span className="block h-48 w-72 max-w-full animate-pulse rounded-md bg-muted" />
              )}
            </button>
          </TooltipTrigger>
          <TooltipContent side="top">
            <p className="font-medium">{file.name}</p>
            <p className="text-xs text-muted-foreground">{extension} image — click to expand</p>
          </TooltipContent>
        </Tooltip>
      )}
      <div className="mt-1 text-xs text-muted-foreground">{file.name}</div>
      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent className="max-h-[90vh] max-w-[90vw] overflow-hidden p-0">
          <div className="flex flex-col">
            <div className="flex items-center justify-between border-b px-4 py-2 pr-12">
              <DialogTitle className="truncate text-sm font-medium">{file.name}</DialogTitle>
              <FileLink
                file={file}
                action={openInTab}
                link={NEW_TAB}
                className="flex items-center gap-1 text-xs text-muted-foreground hover:text-foreground"
              >
                <ExternalLink className="h-3 w-3" />
                Open original
              </FileLink>
            </div>
            <div className="flex items-center justify-center bg-black/5 p-4 dark:bg-white/5">
              <img
                src={src}
                alt={file.name}
                className="max-h-[80vh] max-w-full rounded object-contain"
              />
            </div>
          </div>
        </DialogContent>
      </Dialog>
    </div>
  );
};

interface Props {
  files: string[];
  conversationId: string;
  serverId?: string;
}

/** The files attached to a message: pictures shown, others as a chip with actions. */
export const MessageFiles: FC<Props> = ({ files, conversationId, serverId }) => {
  const client = useApi().getClient(serverId);
  const base = `${client.baseUrl.replace(/\/+$/, '')}/api/v2/conversations/${encodeURIComponent(conversationId)}/files`;

  const openInWorkspace = (path: string) => {
    const isAttachment = path.startsWith('attachments/');
    const slash = path.lastIndexOf('/');
    const dir = slash < 0 ? '' : path.substring(0, slash);
    workspaceNavigateTo$.set({
      // The explorer root is already the conversation's attachments folder.
      path: isAttachment ? dir.replace(/^attachments\/?/, '') : dir,
      root: isAttachment ? 'attachments' : 'workspace',
      selectName: path.substring(slash + 1),
      source: { conversationId, serverId },
    });
    rightSidebarVisible$.set(true);
    rightSidebarActiveTab$.set('workspace');
  };

  const action = 'text-muted-foreground transition-colors hover:text-foreground';

  return (
    <div className="mt-2 space-y-2">
      {files.map((filename) => {
        const parts = filename.split('/').filter((part) => part !== '..');
        const path = parts.join('/');
        const name = parts[parts.length - 1] || path;
        const file: AttachedFile = {
          path,
          name,
          url: `${base}/${parts.map(encodeURIComponent).join('/')}`,
          authHeader: client.authHeader,
        };
        if (/\.(jpg|jpeg|png|gif|webp|svg)$/i.test(name)) {
          return <AttachedImage key={filename} file={file} />;
        }
        const extension = name.includes('.')
          ? name.split('.').pop()?.toUpperCase() + ' file'
          : 'File';
        return (
          <div key={filename}>
            <Tooltip>
              <TooltipTrigger asChild>
                <div className="inline-flex items-center gap-2 rounded-md border border-border bg-muted/50 px-3 py-1.5 text-sm transition-colors hover:bg-muted">
                  <FileText className="h-4 w-4 text-muted-foreground" />
                  <span className="max-w-[200px] truncate">{name}</span>
                  <FileLink
                    file={file}
                    action={download}
                    link={{ download: name }}
                    className={action}
                    title="Download"
                  >
                    <Download className="h-3.5 w-3.5" />
                  </FileLink>
                  <button
                    className={action}
                    onClick={(e) => {
                      e.stopPropagation();
                      openInWorkspace(path);
                    }}
                    title="Open in workspace viewer"
                  >
                    <FolderOpen className="h-3.5 w-3.5" />
                  </button>
                  <FileLink
                    file={file}
                    action={openInTab}
                    link={NEW_TAB}
                    className={action}
                    title="Open in new tab"
                  >
                    <ExternalLink className="h-3.5 w-3.5" />
                  </FileLink>
                </div>
              </TooltipTrigger>
              <TooltipContent side="top">
                <p className="font-medium">{name}</p>
                <p className="text-xs text-muted-foreground">
                  {extension} — {path}
                </p>
              </TooltipContent>
            </Tooltip>
          </div>
        );
      })}
    </div>
  );
};
