import { toast } from 'sonner';
import { Lexer, Tokenizer } from 'marked';
import { scanMarkdownFences } from './markdownFences';
import { MarkdownContainers, indentedCodeEnd } from './markdownContainers';
import { conversations$ } from '@/stores/conversations';
import { serverRegistry$ } from '@/stores/servers';
import { getClientGeneration, type IApiClient } from '@/utils/api';
import type { Message } from '@/types/conversation';
import { isTauriEnvironment } from '@/utils/tauri';

export interface ExportMarkdownOptions {
  includeSystem?: boolean;
  includeTimestamps?: boolean;
  includeThinking?: boolean;
  includeTools?: boolean;
}

export interface ImportedConversationData {
  name: string;
  messages: Message[];
}

const importableRoles = new Set<Message['role']>(['system', 'user', 'assistant']);

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/** Strip reasoning using the same literal-code boundaries as filtered exports. */
export function stripThinkingBlocks(content: string): string {
  return filterAssistantContent(content, false, true).trim();
}

// Built-in gptme tool block types (markdown codeblock langtags that represent
// a tool invocation rather than example code). Mirrors block_types across
// gptme/tools/*.py.
const TOOL_BLOCK_TYPES = new Set([
  'clarify',
  'complete',
  'choice',
  'gh',
  'elicit',
  'form',
  'patch',
  'patch_many',
  'morph',
  'view_anchored',
  'patch_anchored',
  'progress',
  'hashline_edit',
  'ipython',
  'py',
  'mcp',
  'todo',
  'save',
  'append',
  'vent',
  'shell',
  'tmux',
  'read',
  'restart',
  'memory',
  'watch',
  'request_tool_change',
]);

// MCP server tools register block types dynamically as `{server}.{tool}`
// (see gptme/tools/mcp_adapter.py: `block_types=[f"{server_config.name}.{mcp_tool.name}"]`),
// so they can't be enumerated in TOOL_BLOCK_TYPES ahead of time.
const MCP_BLOCK_TYPE_RE = /^[\w-]+\.[\w-]+$/;

function isToolBlockTag(tag: string): boolean {
  return TOOL_BLOCK_TYPES.has(tag) || MCP_BLOCK_TYPE_RE.test(tag);
}

interface QuoteView {
  text: string;
  offsets: { logical: number; source: number }[];
  line: number;
}

/** Bound inline parsing by Markdown blocks, not just the next closing backtick. */
function inlineParagraphEnd(
  tokenizer: Tokenizer,
  content: string,
  start: number,
  quoteViews = new Map<string, QuoteView>()
): number {
  // ATX headings end at their own newline even when the first backtick is
  // mid-heading. Starting paragraph grammar at that tick loses the prefix.
  const lineStart = content.lastIndexOf('\n', start - 1) + 1;
  const quotePrefix = content.slice(lineStart, start).match(/^(?: {0,3}>[ \t]?)+/)?.[0];
  if (quotePrefix) {
    const newline = content.indexOf('\n', start);
    const lineEnd = newline === -1 ? content.length : newline;
    if (/^ {0,3}#{1,6}(?:[ \t]|$)/.test(content.slice(lineStart + quotePrefix.length, lineEnd))) {
      return lineEnd;
    }
    // Markdown parses inline spans in the quote's text, not its `>` markers.
    // Strip only the enclosing depth; a deeper quote still interrupts the
    // paragraph. Map the logical boundary back to the untouched source bytes.
    const depth = quotePrefix.split('>').length - 1;
    const key = `${depth}:${lineStart}`;
    let view = quoteViews.get(key);
    if (!view) {
      const prefixes = new RegExp(`^(?: {0,3}>[ \\t]?){1,${depth}}`);
      const offsets: QuoteView['offsets'] = [];
      const sourceLines: number[] = [];
      const lines: string[] = [];
      let logical = 0;
      let source = lineStart;
      while (source < content.length) {
        const next = content.indexOf('\n', source);
        const end = next === -1 ? content.length : next + 1;
        const line = content.slice(source, end);
        const prefix = line.match(prefixes)?.[0] ?? '';
        // Missing quote markers can be lazy continuation of the same paragraph.
        const text = line.slice(prefix.length);
        if (source > lineStart && /^[ \t]*\r?\n$/.test(text)) break;
        sourceLines.push(source);
        offsets.push({ logical, source: source + prefix.length });
        lines.push(text);
        logical += text.length;
        source = end;
      }
      const text = lines.join('');
      // Reuse this logical view across all blocks at the same quote depth.
      // Headings/lists end paragraphs, but must not cause suffix unwrapping
      // and allocation again for every following paragraph in the quote.
      sourceLines.forEach((sourceLine, line) => {
        quoteViews.set(`${depth}:${sourceLine}`, { text, offsets, line });
      });
      view = quoteViews.get(key)!;
    }
    let offset = view.offsets[view.line];
    const boundary = inlineParagraphEnd(
      tokenizer,
      view.text,
      offset.logical + start - offset.source
    );
    for (let line = view.line + 1; line < view.offsets.length; line++) {
      const entry = view.offsets[line];
      if (entry.logical > boundary) break;
      offset = entry;
    }
    return offset.source + boundary - offset.logical;
  }
  const newline = content.indexOf('\n', start);
  const lineEnd = newline === -1 ? content.length : newline;
  if (/^ {0,3}#{1,6}(?:[ \t]|$)/.test(content.slice(lineStart, lineEnd))) return lineEnd;
  const remaining = content.slice(start);
  // Use marked's paragraph grammar without tokenizing/rendering its contents.
  const paragraph = tokenizer.rules.block.paragraph.exec(remaining)?.[0] ?? remaining;
  // Setext headings may contain multiple inline lines, but their underline
  // separates them from the body even without a blank line. Limit this check
  // to the paragraph window rather than rescanning all subsequent paragraphs.
  const headingSource = content.slice(lineStart, start) + paragraph;
  const heading = tokenizer.rules.block.lheading.exec(headingSource.replace(/\r\n/g, '\n'));
  if (heading) {
    let end = 0;
    let normalized = 0;
    while (normalized < heading[1].length) {
      if (headingSource[end] === '\r' && headingSource[end + 1] === '\n') end++;
      end++;
      normalized++;
    }
    if (start < lineStart + end) return lineStart + end;
  }
  // marked expects normalized LF input; exports preserve CRLF. Transcript
  // fences also accept tabs/arbitrary indentation, unlike CommonMark fences.
  const boundary = paragraph.search(
    /\r?\n(?:[ \t]*\r?\n|[ \t]*(?:`{3,}[^`\r\n]*|~{3,}[^\r\n]*)(?:\r?\n|$))/
  );
  return start + (boundary === -1 ? paragraph.length : boundary);
}

/**
 * End of a Markdown reference definition starting at a line boundary, or null.
 * Destinations and titles are link metadata: a backtick there cannot open a
 * later code span. marked's def grammar is LF-anchored, so CRLF is mapped back.
 */
function referenceDefinitionEnd(
  tokenizer: Tokenizer,
  content: string,
  start: number
): number | null {
  let indent = start;
  while (indent < start + 3 && content[indent] === ' ') indent++;
  if (content[indent] !== '[') return null;

  let windowEnd = start;
  for (let lines = 0; lines < 4 && windowEnd < content.length; lines++) {
    const newline = content.indexOf('\n', windowEnd);
    windowEnd = newline === -1 ? content.length : newline + 1;
  }
  const window = content.slice(start, windowEnd);
  const normalized = window.includes('\r') ? window.replace(/\r\n/g, '\n') : window;
  const def = tokenizer.def(normalized);
  if (!def) return null;
  if (normalized === window) return start + def.raw.length;
  let source = 0;
  let logical = 0;
  while (logical < def.raw.length && source < window.length) {
    if (window[source] === '\r' && window[source + 1] === '\n') source++;
    source++;
    logical++;
  }
  return start + source;
}

/** End of a native JSON-object invocation, including interrupted arguments. */
function nativeCallEnd(content: string, start: number): number {
  let depth = 0;
  let inString = false;
  let escapeNext = false;
  for (let i = start; i < content.length; i++) {
    const ch = content[i];
    if (escapeNext) {
      escapeNext = false;
    } else if (ch === '\\' && inString) {
      escapeNext = true;
    } else if (ch === '"') {
      inString = !inString;
    } else if (!inString) {
      if (ch === '{') depth++;
      if (ch === '}' && --depth === 0) return i + 1;
    }
  }
  return content.length;
}

/**
 * Classify original source once: retained payloads are opaque too, so disabling
 * one category cannot expose syntax in another. Literal fences/code spans keep
 * their exact bytes. Top-level tool-tag fences and @name: JSON objects count as
 * invocations even when nearby prose calls them examples; unfinished blocks
 * extend to EOF. This is transcript filtering, not intent inference/redaction.
 */
function filterAssistantContent(
  content: string,
  includeThinking: boolean,
  includeTools: boolean
): string {
  if (includeThinking && includeTools) return content;

  const tokenizer = new Tokenizer();
  // Lexer installs marked's inline-code rules on the tokenizer (including
  // variable-length and multiline code spans), without rendering/normalizing.
  new Lexer({ tokenizer });
  const out: string[] = [];
  let i = 0;
  let paragraphEnd = 0;
  const quoteViews = new Map<string, QuoteView>();
  const linkMetadata = new Map<number, number>();
  const labelEnds: number[] = [];
  const containers = new MarkdownContainers();
  let inParagraph = false;
  while (i < content.length) {
    while (labelEnds.length && i > labelEnds[labelEnds.length - 1]) labelEnds.pop();
    const labelEnd = labelEnds[labelEnds.length - 1] ?? content.length;
    const metadataEnd = linkMetadata.get(i);
    if (metadataEnd !== undefined) {
      out.push(content.slice(i, metadataEnd));
      i = metadataEnd;
      while (labelEnds.length && i >= labelEnds[labelEnds.length - 1]) labelEnds.pop();
      continue;
    }
    // Discover fences only after skipping opaque thinking/native payloads: a
    // fence inside retained JSON/reasoning must not capture later answer text.
    if (i === 0 || content[i - 1] === '\n') {
      const newline = content.indexOf('\n', i);
      const line = content.slice(i, newline === -1 ? content.length : newline);
      const view = containers.enter(line, inParagraph);
      const continuation = containers.continuation();
      if (view.changed) inParagraph = false;
      const opener = /^[ \t]*(`{3,}|~{3,})/.test(view.text);
      const fence =
        opener &&
        scanMarkdownFences(content, true, i, 0, (source, first) =>
          first ? view.text : continuation(source)
        )[0];
      if (fence) {
        const tag = fence.tag.split(/\s+/)[0].toLowerCase();
        // Only top-level tool-tag fences are invocations; container fences are examples.
        if (view.contained || includeTools || !isToolBlockTag(tag))
          out.push(content.slice(i, fence.end));
        i = fence.end;
        inParagraph = false;
        continue;
      }
      const codeEnd = !inParagraph && indentedCodeEnd(content, i, view.text, continuation);
      if (codeEnd) {
        out.push(content.slice(i, codeEnd));
        i = codeEnd;
        continue;
      }
      // Classify headings using the container-stripped line. An unmatched
      // heading backtick cannot pair with a later paragraph in the same item.
      if (/^ {0,3}#{1,6}(?:[ \t]|$)/.test(view.text)) {
        paragraphEnd = newline === -1 ? content.length : newline;
      }
      // Indented code cannot interrupt a paragraph. Blank lines and actual
      // block headings end one; ordinary indented continuation does not.
      inParagraph =
        !/^[ \t\r]*$/.test(view.text) &&
        !/^ {0,3}(?:#{1,6}(?:[ \t]|$)|(?:=+|-+)[ \t]*\r?$)/.test(view.text) &&
        !tokenizer.rules.block.hr.test(view.text);
      // Reference definitions are block metadata, not inline-code source.
      const definitionEnd = referenceDefinitionEnd(tokenizer, content, i);
      if (definitionEnd !== null) {
        out.push(content.slice(i, definitionEnd));
        i = definitionEnd;
        inParagraph = false;
        continue;
      }
    }
    // Markdown escapes consume the following punctuation before inline parsing.
    if (content[i] === '\\' && /[\\`[\]!<]/.test(content[i + 1] ?? '')) {
      out.push(content.slice(i, i + 2));
      i += 2;
      continue;
    }
    // Link destinations/titles are metadata, not inline-code source. Keep
    // scanning labels in the original source: reasoning can cross their end.
    if (content[i] === '[' || (content[i] === '!' && content[i + 1] === '[')) {
      if (i >= paragraphEnd) paragraphEnd = inlineParagraphEnd(tokenizer, content, i, quoteViews);
      const source = content.slice(i, Math.min(paragraphEnd, labelEnd));
      const link = tokenizer.link(source);
      if (link) {
        const label = tokenizer.rules.inline.link.exec(source)![1];
        const prefix = content[i] === '!' ? '![' : '[';
        const end = i + prefix.length + label.length;
        labelEnds.push(end);
        linkMetadata.set(end, i + link.raw.length);
        out.push(prefix);
        i += prefix.length;
        continue;
      }
    }
    // Autolink text is consumed as a URL/email, not parsed for code spans.
    // A backtick in it cannot make subsequent reasoning into literal code.
    if (content[i] === '<') {
      if (i >= paragraphEnd) paragraphEnd = inlineParagraphEnd(tokenizer, content, i, quoteViews);
      const autolink = tokenizer.autolink(content.slice(i, Math.min(paragraphEnd, labelEnd)));
      if (autolink) {
        out.push(autolink.raw);
        i += autolink.raw.length;
        continue;
      }
    }
    if (content[i] === '`') {
      // Reuse the boundary for all spans in this paragraph rather than
      // searching the remaining message again for every short inline span.
      if (i >= paragraphEnd) paragraphEnd = inlineParagraphEnd(tokenizer, content, i, quoteViews);
      const code = tokenizer.codespan(content.slice(i, Math.min(paragraphEnd, labelEnd)));
      if (code) {
        out.push(code.raw);
        i += code.raw.length;
        continue;
      }
      // An unmatched run is prose, not a shorter code-span opener.
      const run = content.slice(i).match(/^`+/)![0];
      out.push(run);
      i += run.length;
      continue;
    }
    const thinking = content[i] === '<' && content.slice(i).match(/^<think(?:ing)?(?: redacted)?>/);
    if (thinking) {
      const closing = /<\/think(?:ing)?(?: redacted)?>/g;
      closing.lastIndex = i + thinking[0].length;
      const close = closing.exec(content);
      let end = close ? close.index + close[0].length : content.length;
      if (!includeThinking && content[end] === '\n') end++;
      if (includeThinking) out.push(content.slice(i, end));
      i = end;
      continue;
    }
    // HTML attributes/comments own their backticks, just like link metadata.
    // Check transcript thinking first: <think> is also a valid HTML tag.
    if (content[i] === '<') {
      const tag = tokenizer.tag(content.slice(i, Math.min(paragraphEnd, labelEnd)));
      if (tag) {
        out.push(tag.raw);
        i += tag.raw.length;
        continue;
      }
    }
    if (i === 0 || content[i - 1] === '\n') {
      const call = content.slice(i).match(/^@[\w.-]+(?:\([^)\n]*\))?:[^\S\n]*(?=\{)/);
      if (call) {
        let end = nativeCallEnd(content, i + call[0].length);
        if (includeTools) out.push(content.slice(i, end));
        else {
          // Keep same-line answer text, but omit the removed call's empty line.
          while (content[end] === ' ' || content[end] === '\t' || content[end] === '\r') end++;
          if (content[end] === '\n') end++;
        }
        i = end;
        continue;
      }
    }
    out.push(content[i]);
    i++;
  }
  return out.join('');
}

/**
 * The visible messages to export. Tool results are visible `system` messages, as
 * are gptme's own notices; the system prompt is hidden. Only demo conversations
 * have the role `tool`.
 */
export function getExportableMessages(
  messages: Message[],
  options?: Pick<ExportMarkdownOptions, 'includeSystem' | 'includeTools'>
): Message[] {
  const { includeSystem = false, includeTools = true } = options ?? {};
  const firstNonSystem = messages.findIndex((msg) => msg.role !== 'system');
  const start = firstNonSystem === -1 ? messages.length : firstNonSystem;
  return messages.filter(
    (msg, i) =>
      !msg.hide &&
      (i >= start || includeSystem) &&
      (msg.role !== 'system' || includeSystem || includeTools) &&
      (msg.role !== 'tool' || includeTools)
  );
}

function getImportableMessages(messages: Message[]): Message[] {
  return getExportableMessages(messages, { includeSystem: true }).filter((msg) =>
    importableRoles.has(msg.role)
  );
}

/**
 * Format a conversation's messages as a Markdown document.
 */
export function formatConversationAsMarkdown(
  name: string,
  messages: Message[],
  options?: ExportMarkdownOptions
): string {
  const { includeTimestamps = true, includeThinking = true, includeTools = true } = options ?? {};

  const lines: string[] = [`# ${name}`, ''];

  for (const msg of getExportableMessages(messages, options)) {
    const roleLabel = msg.role.charAt(0).toUpperCase() + msg.role.slice(1);
    let header = `## ${roleLabel}`;
    if (includeTimestamps && msg.timestamp) {
      header += `  \n*${msg.timestamp}*`;
    }
    lines.push(header, '');
    let content = msg.content;
    if (msg.role === 'assistant') {
      content = filterAssistantContent(content, includeThinking, includeTools);
    }
    lines.push(content, '');
  }

  return lines.join('\n');
}

/**
 * Copy the full conversation to the clipboard as Markdown.
 * Reads from the conversation store, not the DOM, so virtualized messages are included.
 */
export async function copyConversationToClipboard(
  name: string,
  messages: Message[],
  options?: ExportMarkdownOptions
): Promise<void> {
  const markdown = formatConversationAsMarkdown(name, messages, options);
  await navigator.clipboard.writeText(markdown);
}

export type DownloadOutcome =
  | { kind: 'browser' }
  | { kind: 'tauri'; success: true; path: string | null }
  | { kind: 'tauri'; success: false; error: string };

const TAURI_DOWNLOAD_FINISHED_EVENT = 'gptme-download-finished';
const TAURI_DOWNLOAD_TIMEOUT_MS = 60_000;

interface TauriDownloadFinishedPayload {
  url: string;
  path: string | null;
  success: boolean;
  error?: string | null;
}

function triggerAnchorDownload(url: string, filename: string) {
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
}

/**
 * Trigger a download and wait for Tauri to report the actual saved path.
 *
 * The webview's download handler emits `gptme-download-finished` only after
 * the native download either finishes or fails, so the UI must not claim
 * success before that event arrives.
 */
async function downloadInTauri(
  content: string,
  filename: string,
  mimeType: string
): Promise<DownloadOutcome> {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);

  return await new Promise<DownloadOutcome>((resolve) => {
    let settled = false;
    let unlisten: (() => void) | undefined;

    const finish = (outcome: DownloadOutcome) => {
      if (settled) return;
      settled = true;
      window.clearTimeout(timeout);
      unlisten?.();
      URL.revokeObjectURL(url);
      resolve(outcome);
    };

    const timeout = window.setTimeout(() => {
      finish({
        kind: 'tauri',
        success: false,
        error: 'Timed out waiting for the file to finish saving.',
      });
    }, TAURI_DOWNLOAD_TIMEOUT_MS);

    void (async () => {
      try {
        const { listen } = await import('@tauri-apps/api/event');
        unlisten = await listen<TauriDownloadFinishedPayload>(
          TAURI_DOWNLOAD_FINISHED_EVENT,
          (event) => {
            const payload = event.payload;
            // Exports are short-lived and sequential, but match the blob URL
            // so a concurrent download cannot settle the wrong promise.
            if (payload.url !== url) return;
            if (payload.success) {
              finish({ kind: 'tauri', success: true, path: payload.path ?? null });
            } else {
              finish({
                kind: 'tauri',
                success: false,
                error: payload.error ?? 'The file could not be saved.',
              });
            }
          }
        );
      } catch (error) {
        finish({
          kind: 'tauri',
          success: false,
          error:
            error instanceof Error ? error.message : 'Could not listen for the download to finish.',
        });
        return;
      }

      // The timeout may have fired while `listen` was being registered.
      if (settled) {
        unlisten();
        return;
      }
      triggerAnchorDownload(url, filename);
    })();
  });
}

/**
 * Trigger a file download.
 *
 * In a browser this returns synchronously after clicking the anchor. In Tauri
 * it resolves only after the native download handler reports the final path.
 */
export function downloadAsFile(
  content: string,
  filename: string,
  mimeType = 'text/markdown'
): DownloadOutcome | Promise<DownloadOutcome> {
  if (isTauriEnvironment()) {
    return downloadInTauri(content, filename, mimeType);
  }

  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  triggerAnchorDownload(url, filename);
  URL.revokeObjectURL(url);
  return { kind: 'browser' };
}

/**
 * Report an export outcome once it is known. For Tauri downloads this happens
 * after `DownloadEvent::Finished`, never before.
 */
export function reportDownloadOutcome(
  outcome: DownloadOutcome | Promise<DownloadOutcome>,
  browserSuccessMessage: string
): void {
  if (outcome instanceof Promise) {
    void outcome.then((resolved) => reportDownloadOutcome(resolved, browserSuccessMessage));
    return;
  }

  if (outcome.kind === 'browser') {
    toast.success(browserSuccessMessage);
    return;
  }

  if (!outcome.success) {
    toast.error(`Export failed: ${outcome.error}`);
    return;
  }

  // macOS reports success without a path; don't turn that into a failure.
  toast.success(
    outcome.path
      ? `Saved to ${outcome.path}`
      : 'Download complete (this platform does not report the saved path)'
  );
}

/**
 * Filename without extension for an exported conversation. Letters and digits of every script
 * stay, unsafe and invisible characters become dashes.
 */
function exportFileStem(conversationId: string, name: string): string {
  const title = name && /[\p{L}\p{N}]/u.test(name) ? name : conversationId;
  const safe = title
    .replace(/[^\p{L}\p{Mn}\p{Mc}\p{N}_\-. ]|\p{Default_Ignorable_Code_Point}/gu, '-')
    .replace(/\s+/g, '-')
    .replace(/-+/g, '-');
  const short = [...safe].slice(0, 100).join('');
  // Most file systems allow 255 bytes, and a Chinese character takes 3. Leave room for the
  // extension, " (1)" and the suffix that browsers add while they save.
  const { read } = new TextEncoder().encodeInto(short, new Uint8Array(230));
  return short.slice(0, read);
}

export interface LoadExportLogParams {
  conversationId: string;
  loadedLog: Message[];
  hasMoreBefore: boolean;
  client: IApiClient;
  isDemo?: boolean;
  serverId?: string | null;
}

/**
 * Snapshot the selected branch before fetching and replace a paginated window
 * with the complete owner log. A named branch resolved from the loaded cache
 * must come from the fresh branch map; never fall back to main or a cached
 * partial window.
 */
export async function loadExportLog({
  conversationId,
  loadedLog,
  hasMoreBefore,
  client,
  isDemo = false,
  serverId,
}: LoadExportLogParams): Promise<{ messages: Message[]; name: string } | null> {
  const loadedName = conversations$.get(conversationId)?.data?.name?.peek() || conversationId;
  if (isDemo) return { messages: loadedLog, name: loadedName };

  const storeConv = conversations$.get(conversationId);
  const cachedGeneration = storeConv?.streamClientGeneration?.peek();
  const cachedOwnerId = storeConv?.serverId?.peek();
  const ownerId = serverId ?? serverRegistry$.peek().activeServerId;
  const sameClient =
    typeof cachedGeneration === 'number' && cachedGeneration === getClientGeneration(client);
  // The selected branch belongs to the server, not a particular token's
  // client instance. Prefer stable ownership; generations cover legacy entries.
  const cacheBelongsToOwner = cachedOwnerId !== undefined ? cachedOwnerId === ownerId : sameClient;
  // Completeness is not ownership: the ID-keyed cache can still contain
  // another server's full transcript while the new owner's fetch is pending.
  if (!hasMoreBefore && cacheBelongsToOwner && sameClient) {
    return { messages: loadedLog, name: loadedName };
  }
  const selectedBranch = cacheBelongsToOwner
    ? (storeConv?.currentBranch?.peek() ?? 'main')
    : 'main';

  try {
    const full = await client.getConversation(conversationId);
    const branchLog = selectedBranch !== 'main' ? full.branches?.[selectedBranch] : undefined;
    if (selectedBranch !== 'main' && !branchLog) {
      toast.error(`Cannot export: branch "${selectedBranch}" is unavailable`);
      return null;
    }
    return {
      messages: branchLog ?? full.log,
      name: full.name || (cacheBelongsToOwner ? loadedName : conversationId),
    };
  } catch {
    toast.error('Failed to load full conversation history');
    return null;
  }
}

/**
 * Export a conversation as a Markdown file download.
 */
export function exportConversationAsMarkdown(
  conversationId: string,
  name: string,
  messages: Message[],
  options?: ExportMarkdownOptions
): DownloadOutcome | Promise<DownloadOutcome> {
  const markdown = formatConversationAsMarkdown(name, messages, options);
  return downloadAsFile(markdown, `${exportFileStem(conversationId, name)}.md`);
}

/**
 * Export a conversation as a JSON file download.
 */
export function exportConversationAsJSON(
  conversationId: string,
  name: string,
  messages: Message[]
): DownloadOutcome | Promise<DownloadOutcome> {
  const data = {
    id: conversationId,
    name,
    exported_at: new Date().toISOString(),
    messages: getImportableMessages(messages),
  };
  const json = JSON.stringify(data, null, 2);
  return downloadAsFile(json, `${exportFileStem(conversationId, name)}.json`, 'application/json');
}

export function parseConversationImportJSON(json: string): ImportedConversationData {
  let parsed: unknown;

  try {
    parsed = JSON.parse(json);
  } catch {
    throw new Error('Invalid JSON file');
  }

  if (!isRecord(parsed)) {
    throw new Error('Conversation import must be a JSON object');
  }

  if ('name' in parsed && parsed.name != null && typeof parsed.name !== 'string') {
    throw new Error('Conversation import name must be a string');
  }

  if ('id' in parsed && parsed.id != null && typeof parsed.id !== 'string') {
    throw new Error('Conversation import id must be a string');
  }

  if (!Array.isArray(parsed.messages)) {
    throw new Error('Conversation import must include a messages array');
  }

  const messages = parsed.messages.map((message, index) => {
    if (!isRecord(message)) {
      throw new Error(`Imported message ${index + 1} must be an object`);
    }

    const { role, content, timestamp } = message;

    if (role === 'tool') {
      return null;
    }

    if (typeof role !== 'string' || !importableRoles.has(role as Message['role'])) {
      const roleLabel = typeof role === 'string' ? `"${role}"` : 'a valid role';
      throw new Error(
        `Imported message ${index + 1} has unsupported role ${roleLabel}. Only system, user, and assistant messages can be restored.`
      );
    }

    if (typeof content !== 'string') {
      throw new Error(`Imported message ${index + 1} is missing a string content field`);
    }

    if (timestamp !== undefined && typeof timestamp !== 'string') {
      throw new Error(`Imported message ${index + 1} has an invalid timestamp`);
    }

    return {
      role: role as Message['role'],
      content,
      ...(timestamp !== undefined ? { timestamp } : {}),
    };
  });

  return {
    name:
      typeof parsed.name === 'string'
        ? parsed.name
        : typeof parsed.id === 'string'
          ? parsed.id
          : '',
    messages: messages.filter((message): message is Message => message !== null),
  };
}
