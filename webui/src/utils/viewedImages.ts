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

/**
 * Whether the image is one of the files the user attached. When the start of the
 * conversation isn't loaded, those are not all known, so anything in an
 * `attachments/` directory (where the server keeps uploads) counts as one.
 */
export function isUpload(
  { source }: ViewedImage,
  attached: Iterable<string>,
  earlierUnloaded: boolean
): boolean {
  const viewed = source.replace(/\\/g, '/');
  if (earlierUnloaded && /\/attachments\/[^/]+$/.test(viewed)) return true;
  return [...attached].some((file) => viewed === file || viewed.endsWith(`/${file}`));
}

const THINKING = /<(think|thinking)>[\s\S]*?(<\/\1>|$)/gi;

// Chinese, Japanese and Korean put no space around a file name.
const UNSPACED = /[\p{sc=Han}\p{sc=Hiragana}\p{sc=Katakana}\p{sc=Hangul}]/u;

/** Whether the letter `next` to a name's `edge` can be part of a longer name. */
const extendsName = (next: string, edge: string) => !UNSPACED.test(next) || UNSPACED.test(edge);

/** The paths `text` uses for files called `name`; not longer names ending in it. */
function mentions(text: string, name: string): string[] {
  const found: string[] = [];
  for (let at = text.indexOf(name); at !== -1; at = text.indexOf(name, at + 1)) {
    const after = text.slice(at + name.length);
    if (/^\.[\p{L}\p{N}]/u.test(after)) continue;
    if (/^[\p{L}\p{N}_-]/u.test(after) && extendsName(after[0], name.slice(-1))) continue;
    let before = /[\p{L}\p{N}_.\-/\\]*$/u.exec(text.slice(Math.max(0, at - 500), at))![0];
    if (before && !/[/\\]$/.test(before)) {
      if (extendsName(before.slice(-1), name[0])) continue;
      before = '';
    }
    found.push(before.replace(/^(?:\.{1,2}[/\\])+/, '') + name);
  }
  return found;
}

/**
 * Images a reply is about: the ones it names among those its steps viewed. An
 * agent checks a chart it made with `view_image`, so this is how a result shows
 * up in the log. A file viewed more than once counts as its last version. When
 * several files share a name, the directories in the reply pick between them.
 */
export function imagesNamedInReply(viewed: ViewedImage[], reply: string): ViewedImage[] {
  const text = reply.replace(THINKING, '');
  const latest = [...new Map(viewed.map((image) => [image.source, image])).values()];
  const named = latest.filter((image) => mentions(text, image.name).length > 0);
  const slashes = (path: string) => path.replace(/\\/g, '/');
  const hasItsPath = ({ source, name }: ViewedImage) =>
    mentions(text, name).some(
      (path) =>
        path !== name &&
        // Whole directory names only: `before/x.png` is not in `xbefore/`.
        `/${slashes(source)}`.endsWith(`/${slashes(path).replace(/^\//, '')}`)
    );
  return named.filter(
    (image) =>
      hasItsPath(image) || !named.some((other) => other.name === image.name && hasItsPath(other))
  );
}
