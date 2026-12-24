import { scanMarkdownFences } from './markdownFences';
import { isNativeToolName } from './toolCallParser';

export interface NativeToolCall {
  start: number;
  end: number;
  tool: string;
  /** The `call_id` in the header; the matching tool result carries the same id. */
  callId: string;
  json: string;
  complete: boolean;
}

/**
 * Same delimiter as gptme.tools.base.toolcall_re: the name is one line, bounded
 * by `(call_id):`. Canonical MCP names may include spaces, slashes, colons, and
 * parentheses (`docs/team.search`, `docs team.search`, `docs:team.search`,
 * `docs(team).search`).
 */
const NATIVE_HEADER = /^@([^\r\n]+?)\(([\w.:-]+)\):[ \t]*(?=\{)/gm;

/** Hold a trailing native header before `{` arrives. */
const PARTIAL_NATIVE_HEADER =
  /(^|\n)@(?:[^\r\n]*\([\w.:-]*\)?:?[ \t]*|[\w./:-]*\.[\w./:-]*|[\w.-]*)$/;

/**
 * Collect tool-result `call_id`s from the consecutive system messages after a
 * turn, starting at `start`. Taking the array plus an offset avoids copying the
 * conversation tail for every row (which is O(n²) across a full log).
 */
export function followingToolCallIds(
  messages: ReadonlyArray<{ role?: string; call_id?: string } | undefined>,
  start = 0
): Set<string> {
  const ids = new Set<string>();
  for (let i = start; i < messages.length; i++) {
    const msg = messages[i];
    if (!msg) continue;
    if (msg.role !== 'system') break;
    if (msg.call_id) ids.add(msg.call_id);
  }
  return ids;
}

/**
 * Stable, memo-friendly key for `followingToolCallIds`. `ChatMessage` is
 * `memo`ized, so a fresh Set identity per parent render would defeat its prop
 * comparison; this serialized key compares by value and stays identical while
 * the ids do. Empty when there are no following tool results.
 */
export function followingToolCallIdsKey(
  messages: ReadonlyArray<{ role?: string; call_id?: string } | undefined>,
  start = 0
): string {
  const ids = followingToolCallIds(messages, start);
  return ids.size === 0 ? '' : JSON.stringify(Array.from(ids).sort());
}

/** Native transcript syntax, excluding literal examples inside fenced blocks. */
export function nativeToolCalls(
  content: string,
  knownCallIds?: ReadonlySet<string>
): NativeToolCall[] {
  const fences = scanMarkdownFences(content).filter((fence) => fence.depth === 0);
  const header = new RegExp(NATIVE_HEADER.source, NATIVE_HEADER.flags);
  const calls: NativeToolCall[] = [];
  let match: RegExpExecArray | null;
  while ((match = header.exec(content))) {
    if (fences.some((fence) => match!.index >= fence.start && match!.index < fence.end)) continue;
    // Prose like `@mention(bob): {"text":"hi"}` matches the syntax; MCP names
    // keep working via dots/slashes (`server.tool`, `docs/team.search`), and
    // plugin tools without dots/slashes match when a later tool result carries
    // the same `call_id`.
    if (!isNativeToolName(match[1]) && !knownCallIds?.has(match[2])) continue;
    const start = header.lastIndex;
    let depth = 0;
    let quoted = false;
    let escaped = false;
    let end = content.length;
    let complete = false;
    for (let i = start; i < content.length; i++) {
      const ch = content[i];
      if (quoted) {
        if (escaped) escaped = false;
        else if (ch === '\\') escaped = true;
        else if (ch === '"') quoted = false;
      } else if (ch === '"') quoted = true;
      else if (ch === '{') depth++;
      else if (ch === '}' && --depth === 0) {
        end = i + 1;
        complete = true;
        break;
      }
    }
    calls.push({
      start: match.index,
      end,
      tool: match[1],
      callId: match[2],
      json: content.slice(start, end),
      complete,
    });
    header.lastIndex = end;
  }
  return calls;
}

/** Render-only conversion. Never alter the stored transcript or executed args. */
export function renderNativeToolCalls(
  content: string,
  streaming = false,
  knownCallIds?: ReadonlySet<string>
): string {
  if (streaming) {
    // The backend can flush a header before its opening JSON brace arrives.
    // Hold this suffix out of prose instead of flashing a long call ID.
    // Keep the preceding newline: the held output must stay an append-only
    // extension of what was already rendered, or ChatMessage rebuilds the
    // parser and the painted reply tail is re-parsed mid-stream (#5023).
    content = content.replace(PARTIAL_NATIVE_HEADER, '$1');
  }
  let output = '';
  let offset = 0;
  for (const call of nativeToolCalls(content, knownCallIds)) {
    output += content.slice(offset, call.start);
    // A payload can contain arbitrary backticks (file contents, patches, etc.).
    const runs = call.json.match(/`+/g) ?? [];
    const fence = '`'.repeat(Math.max(3, ...runs.map((run) => run.length + 1)));
    output += `${fence}tool-call ${call.tool}\n${call.json}${call.complete ? `\n${fence}\n` : ''}`;
    offset = call.end;
  }
  return output + content.slice(offset);
}
