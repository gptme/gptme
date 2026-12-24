import type { Message } from '@/types/conversation';

/** An image the agent looked at, as opposed to one it produced. */
export interface ViewedImage {
  /** The message's `files` entry for the attached image. */
  path: string;
  /** Content hash of the attached bytes, when the log recorded one. */
  hash?: string;
  /** The image the agent asked to view; `path` may be a converted temporary copy. */
  source: string;
  /** Basename of `source`. */
  name: string;
}

// The result messages of `view_image()` (gptme/tools/vision.py):
// "Viewing image at `p`", "Viewing scaled and compressed image (WxH) from p", ...
const VIEW_RESULT =
  /^Viewing (?:normalized |scaled and compressed |compressed )?image\b[^\n]*?\b(?:at|from) `?([^`\n]+)/;

export function viewedImages(message: Message): ViewedImage[] {
  if (message.role !== 'system' || !message.files?.length) return [];
  const source = VIEW_RESULT.exec(message.content)?.[1].trim();
  if (!source) return [];
  const name = source.split(/[\\/]/).pop() || source;
  return message.files.map((path) => ({
    path,
    hash: message.file_hashes?.[path],
    source,
    name,
  }));
}

/**
 * Conversation-relative file to load. The hashed snapshot is the exact bytes the
 * agent was given; the original path may since have been overwritten or deleted.
 */
export function viewedImageFile({ path, hash }: ViewedImage): string {
  if (!hash) return path;
  const suffix = /\.[^./\\]+$/.exec(path)?.[0] ?? '';
  return `files/${hash}${suffix}`;
}

/** Whether the image is a file the user uploaded, which the server keeps in `attachments/`. */
export function isUpload({ source }: ViewedImage): boolean {
  return /[\\/]attachments[\\/][^\\/]+$/.test(source);
}

const THINKING = /<(think|thinking)>[\s\S]*?(<\/\1>|$)/gi;

/** Whether `text` mentions the file name itself, not a longer name ending in it. */
function namesFile(text: string, name: string): boolean {
  for (let at = text.indexOf(name); at !== -1; at = text.indexOf(name, at + 1)) {
    const before = text.slice(0, at);
    const after = text.slice(at + name.length);
    if (!/[\p{L}\p{N}_.-]$/u.test(before) && !/^(?:[\p{L}\p{N}_-]|\.[\p{L}\p{N}])/u.test(after)) {
      return true;
    }
  }
  return false;
}

/**
 * Images a reply is about: the ones it names among those its steps viewed. An
 * agent checks a chart it made with `view_image`, so this is how a result shows
 * up in the log. A file viewed more than once counts as its last version.
 */
export function imagesNamedInReply(viewed: ViewedImage[], reply: string): ViewedImage[] {
  const text = reply.replace(THINKING, '');
  const latest = new Map(viewed.map((image) => [image.source, image]));
  return [...latest.values()].filter((image) => namesFile(text, image.name));
}
