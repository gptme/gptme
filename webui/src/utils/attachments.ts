import { toast } from '@/components/ui/use-toast';

const MB = 1024 * 1024;

/** gptme-server refuses a larger file (`upload_files` in `gptme/server/workspace_api.py`). */
export const MAX_FILE_BYTES = 50 * MB;

/**
 * All files of a message travel in one upload request, and gptme-server reads at
 * most 256 MiB of it (`MAX_REQUEST_BYTES` in `gptme/server/app.py`). The last
 * MiB is left for the multipart framing around the files.
 */
export const MAX_MESSAGE_BYTES = 255 * MB;

/** The folders among the dropped items. Each arrives as a `File` that cannot be read. */
export function droppedFolders(data: DataTransfer): Set<File> {
  const items = Array.from(data.items ?? []).filter((item) => item.kind === 'file');
  return new Set(
    Array.from(data.files).filter(
      (_, index) => items[index]?.webkitGetAsEntry?.()?.isDirectory === true
    )
  );
}

/**
 * The files that can be sent with the message, next to the ones already
 * attached. Everything else is left out and named in one notice.
 *
 * The check has to happen before sending: the server skips hidden files without
 * a word, and a proxy that refuses an upload usually sends no CORS headers, so
 * the page only sees a failed request and cannot say why.
 */
export function acceptFiles(
  files: File[],
  attached: { file?: File }[],
  folders: Set<File> = new Set()
): File[] {
  let total = attached.reduce((sum, { file }) => sum + (file?.size ?? 0), 0);
  const refused = new Map<string, File[]>();
  const refuse = (reason: string, file: File) => {
    refused.set(reason, [...(refused.get(reason) ?? []), file]);
    return false;
  };

  const accepted = files.filter((file) => {
    if (folders.has(file)) {
      return refuse('Folders cannot be attached: pack it as a ZIP file instead', file);
    }
    if (file.name.trim().startsWith('.')) {
      return refuse('Hidden files (names starting with a dot) cannot be attached', file);
    }
    if (file.size > MAX_FILE_BYTES) {
      return refuse(`A file can be at most ${MAX_FILE_BYTES / MB} MB`, file);
    }
    if (total + file.size > MAX_MESSAGE_BYTES) {
      return refuse(`One message carries at most ${MAX_MESSAGE_BYTES / MB} MB of files`, file);
    }
    total += file.size;
    return true;
  });

  if (refused.size > 0) {
    const description = Array.from(refused, ([reason, [first, ...rest]]) => {
      const others = rest.length > 0 ? ` and ${rest.length} more` : '';
      return `${reason} ("${first.name}"${others}).`;
    }).join(' ');
    toast({ variant: 'destructive', title: 'Not attached', description });
  }
  return accepted;
}
