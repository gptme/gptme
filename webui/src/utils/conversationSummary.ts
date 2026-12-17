import type { Message, ToolUse } from '@/types/conversation';
import { executedToolCalls } from './toolActivity';

/**
 * Read-only grouping of a conversation's subagents and sources for the summary
 * popover. Outputs come from the artifacts API instead; see ConversationSummary.
 *
 * Everything here is derived from the loaded log. Subagent status comes from
 * the `subagent_completion` metadata the server puts on completion notices,
 * never from parsing the notice text.
 */

export type SubagentRunStatus =
  | 'started'
  | 'running'
  | 'success'
  | 'failure'
  | 'timeout'
  | 'clarification_needed'
  | 'blocked_external'
  | 'budget_exceeded'
  | 'cancelled'
  | 'cleanup_required'
  | 'unknown';

export interface SubagentRun {
  status: SubagentRunStatus;
  /** Absolute index of the spawning call's message, when the spawn is loaded. */
  spawnIndex: number | null;
  /** Absolute index of the completion notice, when one exists. */
  completionIndex: number | null;
}

export interface SubagentSummary {
  agentId: string;
  /** Runs in log order; a repeated agent id keeps its runs together. */
  runs: SubagentRun[];
  /** Absolute index of the latest message about this agent. */
  lastIndex: number;
}

export type SourceKind = 'url' | 'search';

export interface SourceSummary {
  kind: SourceKind;
  /** The URL or search query. */
  value: string;
  /** Times this exact source was retrieved. */
  count: number;
  /** Absolute index of the message whose call retrieved it most recently. */
  lastIndex: number;
}

export interface ConversationSummaryData {
  /** Most recently active first. */
  subagents: SubagentSummary[];
  /** Most recently retrieved first. */
  sources: SourceSummary[];
}

const KNOWN_STATUSES = new Set<SubagentRunStatus>([
  'success',
  'failure',
  'timeout',
  'clarification_needed',
  'blocked_external',
  'budget_exceeded',
  'cancelled',
  'cleanup_required',
]);

/** A terminal status reported by the server; unrecognized ones read as `unknown`. */
export function terminalStatus(status: string): SubagentRunStatus {
  return KNOWN_STATUSES.has(status as SubagentRunStatus)
    ? (status as SubagentRunStatus)
    : 'unknown';
}

// `subagent("id", ...)` / `subagent(agent_id="id", ...)`, not `subagent_wait(...)`
// or `obj.subagent(...)`. Continuing or answering a finished agent starts
// another run of it.
//
// The string body allows the other quote character, so `search("what's new")`
// and `search('"exact phrase" docs')` match.
const STR = String.raw`(['"])((?:\\.|(?!\1)[^\\\n])+)\1`;
const SPAWN_RE = new RegExp(
  String.raw`(?<![\w.])subagent(?:_continue|_reply)?\(\s*(?:agent_id\s*=\s*)?${STR}`,
  'g'
);
const URL_CALL_RE = new RegExp(
  String.raw`(?<![\w.])(?:read_url|screenshot_url|snapshot_url|open_page)\(\s*(?:url\s*=\s*)?${STR}`,
  'g'
);
const SEARCH_CALL_RE = new RegExp(String.raw`(?<![\w.])search\(\s*(?:query\s*=\s*)?${STR}`, 'g');

const SPAWN_FUNCTIONS = new Set(['subagent', 'subagent_continue', 'subagent_reply']);
const URL_FUNCTIONS = new Set(['read_url', 'screenshot_url', 'snapshot_url', 'open_page']);

/** Literal text of an f-string body, excluding `{...}` fields (`{{`/`}}` are literal). */
function fStringLiteralSpans(code: string, from: number, to: number): [number, number][] {
  const spans: [number, number][] = [];
  let depth = 0;
  let start = from;
  for (let k = from; k < to; k++) {
    const c = code[k];
    if (depth === 0) {
      if ((c === '{' || c === '}') && code[k + 1] === c) k++;
      else if (c === '{') {
        spans.push([start, k]);
        depth = 1;
      }
    } else if (c === '{') depth++;
    else if (c === '}' && --depth === 0) start = k + 1;
  }
  if (depth === 0) spans.push([start, to]);
  return spans;
}

/**
 * Spans of Python source that cannot run a call: comments and plain string
 * literals (docstrings, examples, `print('read_url("x")')`). In f-strings only
 * the literal text is masked: their `{...}` replacement fields execute.
 */
function nonCodeSpans(code: string): [number, number][] {
  const spans: [number, number][] = [];
  let i = 0;
  while (i < code.length) {
    const c = code[i];
    if (c === '#') {
      const eol = code.indexOf('\n', i);
      const end = eol < 0 ? code.length : eol;
      spans.push([i, end]);
      i = end;
    } else if (c === '"' || c === "'") {
      const prefix = /[a-zA-Z]{0,2}$/.exec(code.slice(Math.max(0, i - 2), i))?.[0] ?? '';
      const quote = code.startsWith(c.repeat(3), i) ? c.repeat(3) : c;
      let j = i + quote.length;
      while (j < code.length && !code.startsWith(quote, j)) {
        if (code[j] === '\\') j++;
        else if (quote.length === 1 && code[j] === '\n') break;
        j++;
      }
      const end = code.startsWith(quote, j) ? j + quote.length : Math.min(j, code.length);
      if (!/f/i.test(prefix)) {
        spans.push([i, end]);
      } else {
        spans.push(
          ...fStringLiteralSpans(
            code,
            i + quote.length,
            Math.max(i + quote.length, end - quote.length)
          )
        );
      }
      i = end;
    } else {
      i++;
    }
  }
  return spans;
}

function matches(re: RegExp, code: string): string[] {
  const spans = nonCodeSpans(code);
  return Array.from(code.matchAll(re))
    .filter((m) => !spans.some(([start, end]) => m.index >= start && m.index < end))
    .map((m) => m[2].trim())
    .filter(Boolean);
}

function stringKwarg(call: ToolUse, key: string): string | null {
  const value = call.kwargs?.[key];
  return typeof value === 'string' && value.trim() ? value.trim() : null;
}

/**
 * Python source a call runs. A fenced block's first line is parsed as its
 * inline argument (see parseToolCalls), so rejoin it with the rest.
 */
function pythonCode(call: ToolUse): string | null {
  if (call.tool.toLowerCase() !== 'ipython') return null;
  if (call.kwargs) return stringKwarg(call, 'code');
  const head = call.args?.[0];
  const body = call.content ?? '';
  return head && !body.startsWith(head) ? `${head}\n${body}` : body;
}

/** Native function calls are named `<tool>.<function>`, e.g. `browser.read_url`. */
function nativeFunction(call: ToolUse, tool: string): string | null {
  const prefix = `${tool}.`;
  const name = call.tool.toLowerCase();
  return call.kwargs && name.startsWith(prefix) ? name.slice(prefix.length) : null;
}

function spawnedAgentIds(call: ToolUse): string[] {
  const code = pythonCode(call);
  if (code) return matches(SPAWN_RE, code);
  if (SPAWN_FUNCTIONS.has(nativeFunction(call, 'subagent') ?? '')) {
    const id = stringKwarg(call, 'agent_id');
    return id ? [id] : [];
  }
  return [];
}

function retrievedSources(call: ToolUse): { kind: SourceKind; value: string }[] {
  const code = pythonCode(call);
  if (code) {
    return [
      ...matches(URL_CALL_RE, code).map((value) => ({ kind: 'url' as const, value })),
      ...matches(SEARCH_CALL_RE, code).map((value) => ({ kind: 'search' as const, value })),
    ];
  }
  const fn = nativeFunction(call, 'browser');
  if (fn && URL_FUNCTIONS.has(fn)) {
    const url = stringKwarg(call, 'url');
    return url ? [{ kind: 'url', value: url }] : [];
  }
  if (fn === 'search') {
    const query = stringKwarg(call, 'query');
    return query ? [{ kind: 'search', value: query }] : [];
  }
  return [];
}

export function buildConversationSummary(
  messages: Message[],
  logOffset = 0
): ConversationSummaryData {
  const agents = new Map<string, SubagentSummary>();
  const sources = new Map<string, SourceSummary>();

  const agent = (agentId: string, index: number) => {
    let summary = agents.get(agentId);
    if (!summary) {
      summary = { agentId, runs: [], lastIndex: index };
      agents.set(agentId, summary);
    }
    summary.lastIndex = Math.max(summary.lastIndex, index);
    return summary;
  };

  // Spawns and completions are interleaved in log order, so walk both together.
  const events: { index: number; apply: () => void }[] = [];

  for (const { call, messageIndex, denied, failed } of executedToolCalls(messages, logOffset)) {
    // A denied call never ran. A failed one may have stopped before reaching the
    // matched expression (`raise ...; read_url(...)`), so claim nothing from it.
    if (denied || failed) continue;
    for (const agentId of spawnedAgentIds(call)) {
      events.push({
        index: messageIndex,
        apply: () =>
          agent(agentId, messageIndex).runs.push({
            status: 'started',
            spawnIndex: messageIndex,
            completionIndex: null,
          }),
      });
    }
    for (const source of retrievedSources(call)) {
      const key = `${source.kind}\u0000${source.value}`;
      const existing = sources.get(key);
      if (existing) {
        existing.count++;
        existing.lastIndex = messageIndex;
      } else {
        sources.set(key, { ...source, count: 1, lastIndex: messageIndex });
      }
    }
  }

  messages.forEach((message, localIndex) => {
    const completion = message.metadata?.subagent_completion;
    if (message.role !== 'system' || !completion?.agent_id) return;
    const index = logOffset + localIndex;
    const status = terminalStatus(completion.status);
    events.push({
      index,
      apply: () => {
        const summary = agent(completion.agent_id, index);
        const open = summary.runs.find((run) => run.completionIndex === null);
        if (open) {
          open.status = status;
          open.completionIndex = index;
        } else {
          // Spawned before the loaded window, or by a batch/parallel helper.
          summary.runs.push({ status, spawnIndex: null, completionIndex: index });
        }
      },
    });
  });

  events.sort((a, b) => a.index - b.index).forEach((event) => event.apply());

  return {
    subagents: Array.from(agents.values()).sort((a, b) => b.lastIndex - a.lastIndex),
    sources: Array.from(sources.values()).sort((a, b) => b.lastIndex - a.lastIndex),
  };
}

/** The latest run decides how an agent is shown in the list. */
export function latestRun(summary: SubagentSummary): SubagentRun {
  return summary.runs[summary.runs.length - 1];
}

export const SUBAGENT_STATUS_LABELS: Record<SubagentRunStatus, string> = {
  started: 'No result yet',
  running: 'Running',
  success: 'Done',
  failure: 'Failed',
  timeout: 'Timed out',
  clarification_needed: 'Needs input',
  blocked_external: 'Yielded',
  budget_exceeded: 'Over budget',
  cancelled: 'Cancelled',
  cleanup_required: 'Needs cleanup',
  unknown: 'Finished',
};
