import { toast } from '@/components/ui/use-toast';

const MB = 1024 * 1024;

/**
 * All files of a message travel in one upload request, and gptme-server reads at
 * most 256 MiB of it (`MAX_REQUEST_BYTES` in `gptme/server/app.py`). The last
 * MiB is left for the multipart framing around the files.
 */
export const MAX_ATTACHMENT_BYTES = 255 * MB;

function refuse(title: string, description: string) {
  toast({ variant: 'destructive', title, description });
}

/**
 * The dropped files without the folders among them. A dropped folder arrives as
 * a `File` that cannot be read, so a message carrying one never gets sent.
 */
export function withoutFolders(data: DataTransfer): File[] {
  const items = Array.from(data.items ?? []).filter((item) => item.kind === 'file');
  const folders: File[] = [];
  const files = Array.from(data.files).filter((file, index) => {
    if (!items[index]?.webkitGetAsEntry?.()?.isDirectory) return true;
    folders.push(file);
    return false;
  });
  if (folders.length > 0) {
    refuse(
      'Folders cannot be attached',
      `Pack "${folders[0].name}" as a ZIP file and attach that, or choose the files in it.`
    );
  }
  return files;
}

/**
 * The files that still fit into the message, next to the ones already attached.
 * The check has to happen here: a proxy that refuses an upload usually sends no
 * CORS headers, so the page only sees a failed request and cannot say why.
 */
export function fittingFiles(files: File[], attached: { file?: File }[]): File[] {
  let total = attached.reduce((sum, { file }) => sum + (file?.size ?? 0), 0);
  const refused: File[] = [];
  const fitting = files.filter((file) => {
    if (total + file.size > MAX_ATTACHMENT_BYTES) {
      refused.push(file);
      return false;
    }
    total += file.size;
    return true;
  });
  if (refused.length > 0) {
    const [{ name, size }] = refused;
    const others = refused.length > 1 ? ` and ${refused.length - 1} more` : '';
    refuse(
      'Too large to attach',
      `"${name}" (${Math.ceil(size / MB)} MB)${others} was left out: one message carries at most ${MAX_ATTACHMENT_BYTES / MB} MB of files.`
    );
  }
  return fitting;
}
