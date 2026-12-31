import type { FileType } from '@/types/workspace';

/** CSS class of the wrapper that makes a verified workspace path clickable. */
export const WORKSPACE_PATH_LINK_CLASS = 'workspace-path-link';

/** A file inside the workspace; `dir` is relative to its root ('' is the root). */
export interface WorkspacePath {
  dir: string;
  name: string;
}

// One directory listing is requested per distinct parent directory. A reply that
// enumerates a whole tree keeps its later paths as plain text.
const MAX_DIRECTORIES = 20;

const LINE_SUFFIX = /(?::\d+(?:[:-]\d+)?|#L\d+(?:-L?\d+)?)$/;
const NOT_A_PATH = /[<>|*?"'`$;&{}\\:=]/;
// Needs a letter, so version and decimal numbers are not extensions.
const HAS_EXTENSION = /\.[\w+-]*[a-z][\w+-]*$/i;

const isAbsolute = (path: string) => path.startsWith('/') || path.startsWith('~/');

/**
 * The file path `text` spells, or null when it does not look like one. Inline code
 * may be a bare file name; a plain-text token also needs a directory.
 */
export function parsePathToken(text: string, inlineCode: boolean): string | null {
  const path = text.trim().replace(LINE_SUFFIX, '');
  const absolute = isAbsolute(path);
  if (!path || path.startsWith('//') || NOT_A_PATH.test(path)) return null;
  if (path.startsWith('~') && !absolute) return null;
  // `python scripts/run.py` is a command; only an absolute path may contain spaces.
  if (/\s/.test(path) && !(inlineCode && absolute)) return null;
  if (!inlineCode && !path.includes('/')) return null;
  if (/(?:^|\/)\.{0,2}$/.test(path)) return null;
  // Without an extension `and/or` and `owner/repo` would look like paths too.
  if (!HAS_EXTENSION.test(path) && !(inlineCode && (absolute || path.startsWith('./')))) {
    return null;
  }
  return path;
}

/**
 * The file path a markdown link such as `[Download the table](out/table.csv)` points
 * to, or null for web addresses and anchors. Its text says nothing about the path.
 */
export function parseLinkHref(href: string): string | null {
  const path = href.replace(/#.*$/, '').replace(LINE_SUFFIX, '');
  if (!path || path.startsWith('//') || /^[a-z][a-z\d+.-]*:/i.test(path)) return null;
  try {
    return decodeURIComponent(path);
  } catch {
    return path; // A bare `%` in a file name.
  }
}

/** Locate `path` in the workspace, known by any of `roots`; null when it is outside. */
export function toWorkspacePath(path: string, roots: string[]): WorkspacePath | null {
  let relative = path;
  if (isAbsolute(path)) {
    const prefix = roots
      .filter((root) => root !== '')
      .map((root) => `${root.replace(/\/+$/, '')}/`)
      .find((root) => path.startsWith(root));
    if (!prefix) return null;
    relative = path.slice(prefix.length);
  }
  const segments: string[] = [];
  for (const segment of relative.split('/')) {
    // `link/..` depends on where a symlink points, which only the server knows.
    if (segment === '..') return null;
    if (segment !== '' && segment !== '.') segments.push(segment);
  }
  const name = segments.pop();
  return name === undefined ? null : { dir: segments.join('/'), name };
}

type Candidate =
  | { kind: 'code'; node: HTMLElement; path: string }
  | { kind: 'link'; node: HTMLAnchorElement; path: string }
  | { kind: 'text'; run: Text[]; start: number; end: number; path: string };

// Fenced blocks, links to anything but a file, and everything React renders into the message.
const SKIP =
  `pre, a, button, summary, .inline-codeblock, .tabbed-code-block-placeholder, ` +
  `[data-tool-preview], .${WORKSPACE_PATH_LINK_CLASS}`;

const isToolBlock = (el: Element) =>
  el.tagName === 'DETAILS' && el.querySelector(':scope > summary[data-langtag]') !== null;

function collect(el: Element, found: Candidate[]): void {
  for (let child = el.firstChild; child; child = child.nextSibling) {
    if (child instanceof Text) {
      // Streaming appends one text node per chunk, which can split a path. Read
      // the run as one text, but join its nodes only where a link goes in, so
      // the DOM of a finished message without links stays as it is.
      const run: Text[] = [child];
      while (child.nextSibling instanceof Text) {
        child = child.nextSibling;
        run.push(child as Text);
      }
      const text = run.map((node) => node.data).join('');
      for (const match of text.matchAll(/\S+/g)) {
        const lead = /^[("'[]*/.exec(match[0])![0].length;
        const token = match[0].slice(lead).replace(/[)\]"'.,;:!?…]+$/, '');
        const path = parsePathToken(token, false);
        if (!path) continue;
        const start = match.index + lead;
        const end = start + token.length;
        found.push({ kind: 'text', run, start, end, path });
      }
    } else if (child instanceof HTMLAnchorElement) {
      const path = parseLinkHref(child.getAttribute('href') ?? '');
      if (path) found.push({ kind: 'link', node: child, path });
    } else if (child instanceof HTMLElement && !child.matches(SKIP) && !isToolBlock(child)) {
      if (child.tagName === 'CODE') {
        const path = parsePathToken(child.textContent ?? '', true);
        if (path) found.push({ kind: 'code', node: child, path });
      } else {
        collect(child, found);
      }
    }
  }
}

function createLink(target: WorkspacePath, onOpen: (target: WorkspacePath) => void): HTMLElement {
  // Not a <button>: its text could not be selected and copied with the sentence.
  const link = document.createElement('span');
  link.className = WORKSPACE_PATH_LINK_CLASS;
  link.setAttribute('role', 'link');
  link.tabIndex = 0;
  link.title = 'Open in side panel';
  link.addEventListener('click', () => onOpen(target));
  link.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') onOpen(target);
  });
  return link;
}

export interface WorkspacePathLinkOptions {
  /** List a workspace directory, including hidden files. Rejects when it does not exist. */
  listDirectory: (dir: string) => Promise<FileType[]>;
  /** Spellings of the workspace path; only requested when the text has absolute paths. */
  getWorkspaceRoots: () => Promise<string[]>;
  onOpen: (target: WorkspacePath) => void;
  /** False once the content was rebuilt or unmounted, so late answers are dropped. */
  isCurrent: () => boolean;
}

/**
 * Turn the file paths in a finished message into links, in inline code, plain text
 * and markdown links but not in fenced blocks. Only files that exist in the workspace
 * are linked; anything else, including a failed lookup, stays as it is.
 */
export async function linkWorkspacePaths(
  root: HTMLElement,
  { listDirectory, getWorkspaceRoots, onOpen, isCurrent }: WorkspacePathLinkOptions
): Promise<void> {
  const candidates: Candidate[] = [];
  collect(root, candidates);
  if (candidates.length === 0) return;

  const roots = candidates.some(({ path }) => isAbsolute(path))
    ? await getWorkspaceRoots().catch(() => [])
    : [];

  const located = candidates.flatMap((candidate) => {
    const target = toWorkspacePath(candidate.path, roots);
    return target ? [{ candidate, target }] : [];
  });
  const dirs = [...new Set(located.map(({ target }) => target.dir))].slice(0, MAX_DIRECTORIES);
  const files = new Map<string, Set<string>>();
  await Promise.all(
    dirs.map(async (dir) => {
      const listing = await listDirectory(dir).catch(() => null);
      // A path through a file returns that file's metadata instead of a listing.
      if (!Array.isArray(listing)) return;
      files.set(dir, new Set(listing.filter((f) => f.type === 'file').map((f) => f.name)));
    })
  );
  if (!isCurrent()) return;

  // Last to first, so splitting a text node keeps the earlier offsets valid.
  for (const { candidate, target } of located.reverse()) {
    const node = candidate.kind === 'text' ? candidate.run[0] : candidate.node;
    if (!files.get(target.dir)?.has(target.name) || !root.contains(node)) continue;
    const link = createLink(target, onOpen);
    if (candidate.kind === 'code') {
      candidate.node.replaceWith(link);
      link.append(candidate.node);
    } else if (candidate.kind === 'link') {
      // The browser would resolve the path against the page and open an empty chat.
      link.append(...candidate.node.childNodes);
      candidate.node.replaceWith(link);
    } else {
      // Candidates of one run share the array, so it is joined only once.
      for (const rest of candidate.run.splice(1)) {
        candidate.run[0].appendData(rest.data);
        rest.remove();
      }
      const text = candidate.run[0].splitText(candidate.start);
      text.splitText(candidate.end - candidate.start);
      text.replaceWith(link);
      link.append(text);
    }
  }
}
