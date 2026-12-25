import type { Message } from '@/types/conversation';

/** An image the agent looked at, as opposed to one it produced. */
export interface ViewedImage {
  /** The message's `files` entry for the attached image. */
  path: string;
  /** Content hash of the attached bytes, when the log recorded one. */
  hash?: string;
  /** Basename of the image the agent asked to view. */
  name: string;
}

// The result messages of `view_image()` (gptme/tools/vision.py):
// "Viewing image at `p`", "Viewing scaled and compressed image (WxH) from p", ...
const VIEW_RESULT =
  /^Viewing (?:normalized |scaled and compressed |compressed )?image\b[^\n]*?\b(?:at|from) `?([^`\n]+)/;

export function viewedImages(message: Message): ViewedImage[] {
  if (message.role !== 'system' || !message.files?.length) return [];
  const source = VIEW_RESULT.exec(message.content)?.[1];
  if (!source) return [];
  const name = source.trim().split(/[\\/]/).pop() || source;
  return message.files.map((path) => ({ path, hash: message.file_hashes?.[path], name }));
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
