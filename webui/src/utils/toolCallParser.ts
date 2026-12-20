import type { ToolUse } from '@/types/conversation';
import { nativeToolCalls } from './nativeToolCalls';

/**
 * Known gptme tool names. Used to distinguish tool-call codeblocks
 * from ordinary markdown language-tagged fences (e.g. ```python for
 * a code example).
 */
export const GPTME_TOOL_ALLOWLIST = new Set([
  'shell',
  'tmux',
  'ipython',
  'python',
  'save',
  'append',
  'patch',
  'morph',
  'read',
  'browser',
  'vision',
  'gh',
  'mcp',
  'think',
  'ask',
  'subagent',
]);

export function isKnownTool(name: string): boolean {
  return GPTME_TOOL_ALLOWLIST.has(name.toLowerCase());
}

/**
 * Every core gptme tool name (`name=` of each ToolSpec in gptme/tools/).
 * Native `@name(call_id): {` headers are specific enough to accept any of
 * them, whereas fence detection keeps the shorter allowlist above so a
 * ```todo or ```memory example in prose stays an ordinary code block.
 */
const CORE_TOOL_NAMES = new Set([
  'append',
  'autocommit',
  'autocompact',
  'browser',
  'chats',
  'choice',
  'clarify',
  'complete',
  'computer',
  'convert',
  'elicit',
  'feedback',
  'form',
  'gh',
  'hashline_edit',
  'ipython',
  'jobs',
  'lessons',
  'mcp',
  'memory',
  'morph',
  'patch',
  'patch_many',
  'precommit',
  'progress',
  'rag',
  'read',
  'recall',
  'request_tool_change',
  'restart',
  'save',
  'screenshot',
  'shell',
  'subagent',
  'tmux',
  'todo',
  'vent',
  'vision',
  'watch',
  'yield',
]);

/** Native transcripts: gptme tools, or MCP names (`server.tool`, `docs/team.search`). */
export function isNativeToolName(name: string): boolean {
  return isKnownTool(name) || CORE_TOOL_NAMES.has(name.toLowerCase()) || /[./]/.test(name);
}

/**
 * Decode native tool kwargs. The server uses json_repair; the webui previously
 * used strict JSON.parse, so a brace-complete payload with a missing comma
 * collapsed to a generic ```tool-call``` block. Repair only brace-complete
 * objects so streamed prefixes stay visible as text.
 */
export function parseNativeKwargs(text: string): Record<string, unknown> | null {
  const trimmed = text.trim();
  if (!trimmed) return null;
  const parsed = parseObjectJson(trimmed);
  if (parsed) return parsed;
  if (!trimmed.startsWith('{') || !trimmed.endsWith('}')) return null;
  const repaired = repairNativeJson(trimmed);
  return repaired === null ? null : parseObjectJson(repaired);
}

function parseObjectJson(text: string): Record<string, unknown> | null {
  try {
    const parsed: unknown = JSON.parse(text);
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return null;
    return parsed as Record<string, unknown>;
  } catch {
    return null;
  }
}

function isJsonWs(ch: string): boolean {
  return ch === ' ' || ch === '\n' || ch === '\r' || ch === '\t';
}

/**
 * Conservative repairs for the cases gptme's json_repair already accepts.
 * Structural edits stay outside strings so a value like `"echo ,}"` is unchanged.
 */
function repairNativeJson(text: string): string | null {
  let out = '';
  let inString = false;
  let escaped = false;
  let pendingValue = false;
  const containers: string[] = [];
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inString) {
      if (escaped) {
        out += ch;
        escaped = false;
        continue;
      }
      if (ch === '\\') {
        out += ch;
        escaped = true;
        continue;
      }
      if (ch === '"') {
        // A quote adjacent to another token may be an unescaped inner quote.
        // Do not turn that ambiguity into invented array elements/properties.
        const next = text[i + 1];
        if (next && !isJsonWs(next) && !':,}]'.includes(next)) return null;
        out += ch;
        inString = false;
        pendingValue = true;
        continue;
      }
      if (ch === '\n') {
        out += '\\n';
        continue;
      }
      if (ch === '\r') {
        out += '\\r';
        continue;
      }
      if (ch === '\t') {
        out += '\\t';
        continue;
      }
      out += ch;
      continue;
    }
    if (isJsonWs(ch)) {
      out += ch;
      continue;
    }
    if (ch === ',') {
      let j = i + 1;
      while (j < text.length && isJsonWs(text[j])) j++;
      if (j < text.length && (text[j] === '}' || text[j] === ']')) {
        if (!pendingValue) return null;
        continue;
      }
      out += ch;
      pendingValue = false;
      continue;
    }
    if (ch === ':') {
      out += ch;
      pendingValue = false;
      continue;
    }
    if (ch === '}' || ch === ']') {
      if (containers.pop() !== (ch === '}' ? '{' : '[')) return null;
      out += ch;
      pendingValue = true;
      continue;
    }
    if (pendingValue) {
      // Only a quoted object key followed by ':' identifies a missing comma
      // unambiguously. Never invent boundaries between array elements.
      if (
        containers[containers.length - 1] !== '{' ||
        !isJsonWs(text[i - 1]) ||
        !/^"(?:[^"\\]|\\.)*"\s*:/.test(text.slice(i))
      ) {
        return null;
      }
      out += ',';
      pendingValue = false;
    }
    if (ch === '"') {
      inString = true;
      out += ch;
      continue;
    }
    if (ch === '{' || ch === '[') {
      containers.push(ch);
      out += ch;
      pendingValue = false;
      continue;
    }
    // Copy only complete JSON scalar tokens. Invalid signs, decimal points,
    // exponents and unquoted text must remain raw, not become new values.
    let end = i;
    while (end < text.length && !isJsonWs(text[end]) && !',}]'.includes(text[end])) end++;
    const token = text.slice(i, end);
    if (!/^(?:true|false|null|-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)$/.test(token)) {
      return null;
    }
    out += token;
    i = end - 1;
    pendingValue = true;
  }
  return containers.length === 0 && !inString ? out : null;
}

/**
 * Parse ToolUse objects from markdown codeblock content.
 *
 * Tool calls in gptme messages appear as fenced markdown codeblocks
 * where the "language" tag is the tool name, the first line(s) of
 * content are args, and the rest is the code/command body.
 */
export function parseToolCalls(content: string): ToolUse[] {
  const results: ToolUse[] = [];
  const codeblockRegex = /```(\w+)(?:\s+([^\n]*))?\n([\s\S]*?)```/g;

  const native = nativeToolCalls(content);
  let match: RegExpExecArray | null;
  while ((match = codeblockRegex.exec(content)) !== null) {
    // File/patch payloads may themselves contain fenced tool examples.
    if (native.some((call) => match!.index >= call.start && match!.index < call.end)) continue;
    const tool = match[1];
    if (!isKnownTool(tool)) continue;

    const inlineArgs = match[2]?.trim() || '';
    const blockContent = match[3].trim();

    // Build args array: first the inline args (after tool name on opening fence),
    // then any leading comment-like lines from the block content that look like args
    const args: string[] = [];
    if (inlineArgs) {
      args.push(inlineArgs);
    }

    // Check if first line of block content looks like an arg description
    // (e.g., "Arguments:" prefix or a path-like string)
    const lines = blockContent.split('\n');
    if (lines.length > 0) {
      const firstLine = lines[0].trim();
      if (firstLine && !firstLine.startsWith('#') && !firstLine.startsWith('//')) {
        // Could be a single-arg tool where the first line IS the arg
        // (like save where first line is filename)
        if (inlineArgs) {
          // Already captured inline arg, first line is the actual content start
        } else {
          args.push(firstLine);
        }
      }
    }

    results.push({
      tool,
      args,
      content: blockContent,
    });
  }

  for (const call of native) {
    if (!call.complete) continue;
    const kwargs = parseNativeKwargs(call.json);
    if (!kwargs) continue;
    results.push({
      tool: call.tool,
      args: null,
      content: null,
      kwargs,
    });
  }
  return results;
}

const KWARGS_SUMMARY_KEYS = [
  'command',
  'path',
  'code',
  'query',
  'url',
  'uri',
  'input',
  'content',
  'text',
] as const;

function shortSummary(value: string, limit = 80): string {
  return value.length > limit ? value.slice(0, limit - 3) + '...' : value;
}

/**
 * Get a short summary of a ToolUse for display in headers.
 *
 * Prioritizes the most informative one-line description:
 * - For shell: the command itself (first 80 chars)
 * - For save/append: the filename
 * - For patch: the target file
 * - For ipython: first non-empty line of content
 * - For native/MCP kwargs: command/path/code/query, then url/input/content
 */
export function getToolSummary(toolUse: ToolUse): string {
  const { tool, args, content, kwargs } = toolUse;
  if (kwargs) {
    for (const key of KWARGS_SUMMARY_KEYS) {
      const summary = kwargs[key];
      if (typeof summary === 'string' && summary.trim()) return shortSummary(summary);
    }
    for (const summary of Object.values(kwargs)) {
      if (typeof summary === 'string' && summary.trim()) return shortSummary(summary);
    }
  }

  // Use args if available
  if (args && args.length > 0) {
    const firstArg = args[0].trim();
    if (firstArg.length <= 60) return firstArg;
    return firstArg.substring(0, 57) + '...';
  }

  // Fall back to first line of content
  if (content) {
    const firstLine = content.split('\n')[0].trim();
    if (firstLine && firstLine.length <= 80) return firstLine;
    if (firstLine) return firstLine.substring(0, 77) + '...';
  }

  return tool || 'unknown';
}

/**
 * Get tool category for color-coding and icon selection.
 */
export type ToolCategory = 'file' | 'shell' | 'code' | 'browser' | 'vision' | 'generic';

const TOOL_CATEGORY_MAP: Record<string, ToolCategory> = {
  save: 'file',
  append: 'file',
  patch: 'file',
  morph: 'file',
  read: 'file',
  ls: 'file',
  shell: 'shell',
  tmux: 'shell',
  ipython: 'code',
  python: 'code',
  browser: 'browser',
  'chrome-devtools': 'browser',
  vision: 'vision',
  screenshot: 'vision',
};

export function getToolCategory(tool: string): ToolCategory {
  return TOOL_CATEGORY_MAP[tool.toLowerCase()] || 'generic';
}

export const CATEGORY_COLORS: Record<ToolCategory, string> = {
  file: 'border-blue-200 bg-blue-50 dark:border-blue-800 dark:bg-blue-950/20',
  shell: 'border-green-200 bg-green-50 dark:border-green-800 dark:bg-green-950/20',
  code: 'border-purple-200 bg-purple-50 dark:border-purple-800 dark:bg-purple-950/20',
  browser: 'border-orange-200 bg-orange-50 dark:border-orange-800 dark:bg-orange-950/20',
  vision: 'border-pink-200 bg-pink-50 dark:border-pink-800 dark:bg-pink-950/20',
  generic: 'border-gray-200 bg-gray-50 dark:border-gray-800 dark:bg-gray-950/20',
};

export const CATEGORY_BORDER_ONLY: Record<ToolCategory, string> = {
  file: 'border-l-blue-400 dark:border-l-blue-500',
  shell: 'border-l-green-400 dark:border-l-green-500',
  code: 'border-l-purple-400 dark:border-l-purple-500',
  browser: 'border-l-orange-400 dark:border-l-orange-500',
  vision: 'border-l-pink-400 dark:border-l-pink-500',
  generic: 'border-l-gray-400 dark:border-l-gray-500',
};
