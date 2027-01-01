import type { Message, ToolUse, ToolApproval } from '@/types/conversation';
import { scanMarkdownFences } from './markdownFences';
import { followingToolCallIds, nativeToolCalls } from './nativeToolCalls';
import { getToolSummary, parseToolCalls } from './toolCallParser';

/** What a compact tool-result row shows once its call has been found. */
export interface ToolResultRow {
  approval?: ToolApproval;
  tool: string;
  /** One line describing the call, e.g. the shell command. */
  summary: string;
  /** Lines of output (the first fenced block, else the whole result). */
  lines: number;
  /** The call ran and failed. */
  failed: boolean;
  /** The call did not run: blocked by policy, skipped by the user or aborted. */
  denied?: boolean;
}

function countLines(text: string): number {
  const trimmed = text.replace(/\s+$/, '');
  return trimmed ? trimmed.split('\n').length : 0;
}

/** Fence tags that echo the call itself, not its output. */
const ECHO_TAGS = new Set(['bash', 'shell', 'sh', 'console', 'tmux']);

function outputLines(content: string): number {
  // Every outermost block as the transcript parses it: a failed command has a
  // separate `stderr` block, and output that itself holds fences (a README)
  // must not end the count at the first inner backticks.
  const blocks = scanMarkdownFences(content).filter((fence) => fence.depth === 0);
  if (blocks.length === 0) return countLines(content);
  // A multi-line command is echoed in a `bash` block before the output. Count
  // the output blocks only; when a result is one fenced block with a tool tag,
  // that block is the output.
  const output = blocks.filter((block) => !ECHO_TAGS.has(block.tag.toLowerCase()));
  // A result whose whole output is fenced as `shell` is not an echo: count the
  // blocks rather than reporting nothing.
  return (output.length > 0 ? output : blocks).reduce((sum, block) => {
    const lines = content.slice(block.start, block.end).replace(/\n$/, '').split('\n');
    return sum + countLines(lines.slice(1, block.closerLine === null ? undefined : -1).join('\n'));
  }, 0);
}

/**
 * Pair a tool-result message with the call that produced it. Returns null when
 * the result cannot be matched, so the caller keeps rendering it in full: an
 * unpaired result must never be hidden or relabelled.
 *
 * Matching order: native `call_id`, then the k-th call of the same tool for the
 * k-th result tagged with that tool. Untagged legacy results stay unpaired.
 * Presentation only: nothing here rewrites a stored message or executed args.
 */
function pairedToolCall(messages: readonly Message[], index: number): ToolUse | null {
  const result = messages[index];
  if (result?.role !== 'system' || !(result.call_id || result.metadata?.tool)) return null;

  let start = index;
  while (start > 0 && messages[start - 1]?.role === 'system') start--;
  const assistant = messages[start - 1];
  if (assistant?.role !== 'assistant' || !assistant.content) return null;

  const known = followingToolCallIds(messages, start);

  if (result.call_id) {
    const span = nativeToolCalls(assistant.content, known).find(
      (call) => call.callId === result.call_id
    );
    if (span) {
      const [call] = parseToolCalls(assistant.content.slice(span.start, span.end), known);
      return call ?? null;
    }
    // A call_id naming no call here is a mismatch, not an untagged result: keep
    // it in full rather than guess a call by tool order.
    return null;
  }

  const tool = result.metadata?.tool?.toLowerCase();
  if (!tool) return null;
  const calls = parseToolCalls(assistant.content, known);
  // An earlier untagged result may belong to this same tool (markdown read
  // output, for example). Filtering it out would shift the per-tool rank and
  // name the wrong call. Keep ambiguous results in full rather than guess.
  if (messages.slice(start, index).some((m) => !m.metadata?.tool)) return null;
  // Legacy results carry only a tool tag, and `tool_call` (the call's position
  // among everything the server executed) can run ahead of the calls this
  // parser recognizes, so it is never an index into `calls`. It only tells
  // results of one call apart: a call that emits several tagged messages (a
  // result plus an edit notice) counts once. Pair the k-th distinct call of
  // that tool with the k-th call of that tool.
  const results = messages
    .slice(start, index + 1)
    .filter((m) => m.metadata?.tool?.toLowerCase() === tool);
  const position = result.metadata?.tool_call;
  const rank =
    position != null
      ? new Set(results.map((m) => m.metadata?.tool_call).filter((p) => p != null && p < position))
          .size
      : results.length - 1;
  return calls.filter((c) => c.tool.toLowerCase() === tool)[rank] ?? null;
}

/** What a tool-result message shows once `pairedToolCall` has found its call. */
export function describeToolResult(
  messages: readonly Message[],
  index: number
): ToolResultRow | null {
  const call = pairedToolCall(messages, index);
  if (!call) return null;
  const status = messages[index].metadata?.tool_status;
  return {
    ...(messages[index].metadata?.approval_source === 'risk_class' && {
      approval: messages[index].metadata,
    }),
    tool: call.tool,
    summary: getToolSummary(call),
    lines: outputLines(messages[index].content ?? ''),
    failed: status === 'failed',
    ...(status === 'denied' && { denied: true }),
  };
}

export interface ToolUnit {
  approval?: ToolApproval;
  tool: string;
  /** The call message, then one paired result per call. */
  indices: number[];
  calls: number;
  failed: boolean;
  denied: boolean;
  /** The first call's one-line summary and the output lines of all its results. */
  summary: string;
  lines: number;
  /** Per-call presentation for a message containing multiple native calls. */
  entries?: (ToolResultRow & { call: ToolUse; resultIndex: number })[];
}

export type TurnSegment =
  | { type: 'message'; index: number }
  /** One call and its paired result, folded behind a single summary row. */
  | ({ type: 'unit' } & ToolUnit)
  | {
      type: 'run';
      tool: string;
      /** Messages of the run in log order: each call message, then its results. */
      indices: number[];
      /** Number of calls in the run. */
      calls: number;
      failed: boolean;
      denied: boolean;
      /** The run's units; a one-call unit gets its own summary row inside the run. */
      units: ToolUnit[];
    };

/**
 * Which call of the preceding assistant message a result belongs to, counted
 * among the calls of one tool. Null when it cannot be told.
 *
 * A native `call_id` names the call outright. Legacy results carry only a tool
 * tag and `tool_call`; a call that emits several tagged messages (its output
 * plus an edit notice) repeats the same `tool_call`, so the distinct positions
 * before this one count the calls that finished earlier.
 */
function pairedRank(messages: readonly Message[], index: number, tool: string): number | null {
  const result = messages[index];
  let start = index;
  while (start > 0 && messages[start - 1]?.role === 'system') start--;
  const assistant = messages[start - 1];
  if (assistant?.role !== 'assistant' || !assistant.content) return null;
  if (result.call_id) {
    const at = nativeToolCalls(assistant.content, followingToolCallIds(messages, start)).findIndex(
      (span) => span.callId === result.call_id
    );
    return at === -1 ? null : at;
  }
  const results = messages
    .slice(start, index + 1)
    .filter((m) => m.metadata?.tool?.toLowerCase() === tool);
  const position = result.metadata?.tool_call;
  return position != null
    ? new Set(results.map((m) => m.metadata?.tool_call).filter((p) => p != null && p < position))
        .size
    : results.length - 1;
}

/**
 * An assistant message that is nothing but complete native calls to one tool,
 * followed by one paired result per call. Prose, mixed tools and unpaired
 * results are not units, so they are never folded into a run.
 */
function toolUnit(
  messages: readonly Message[],
  visible: readonly number[],
  at: number
): ToolUnit | null {
  const index = visible[at];
  const message = messages[index];
  if (message?.role !== 'assistant' || !message.content) return null;
  const known = followingToolCallIds(messages, index + 1);
  const spans = nativeToolCalls(message.content, known);
  if (spans.length === 0 || spans.some((span) => !span.complete)) return null;
  // A multi-call unit renders per-call rows and never mounts the message, so
  // attached files would be lost: keep that message as its own row. A
  // single-call unit still mounts it and shows them.
  if (spans.length > 1 && message.files?.length) return null;
  const tool = spans[0].tool.toLowerCase();
  if (spans.some((span) => span.tool.toLowerCase() !== tool)) return null;
  let prose = message.content;
  for (const span of [...spans].reverse()) {
    prose = prose.slice(0, span.start) + prose.slice(span.end);
  }
  if (prose.trim()) return null;

  const indices = [index];
  let failed = false;
  let denied = false;
  let lines = 0;
  let summary = '';
  const entries: NonNullable<ToolUnit['entries']> = [];
  const seen = new Set<number>();
  for (let k = 0; k < spans.length; k++) {
    const next = visible[at + 1 + k];
    if (next !== index + 1 + k) return null;
    const row = describeToolResult(messages, next);
    if (!row || row.tool.toLowerCase() !== tool) return null;
    failed ||= row.failed;
    denied ||= row.denied ?? false;
    lines += row.lines;
    summary ||= row.summary;
    indices.push(next);
    if (spans.length > 1) {
      // Take the call from the rank this result pairs at, never from its
      // position: a call that emits a second tagged result (an output plus an
      // edit notice) repeats its `tool_call`, and two calls may share a summary,
      // so folding by position would present the notice as the next call and
      // leave that call's real output outside the unit.
      const rank = pairedRank(messages, next, tool);
      if (rank === null || rank >= spans.length || seen.has(rank)) return null;
      seen.add(rank);
      const span = spans[rank];
      const [call] = parseToolCalls(message.content.slice(span.start, span.end), known);
      // The row's summary and the preview must name the same call.
      if (!call || getToolSummary(call) !== row.summary) return null;
      entries.push({ ...row, call, resultIndex: next });
    }
  }
  return {
    tool,
    indices,
    calls: spans.length,
    ...(spans.length === 1 && { approval: describeToolResult(messages, indices[1])?.approval }),
    failed,
    denied,
    summary,
    lines,
    ...(entries.length > 0 && { entries }),
  };
}

/**
 * Fold a turn's messages for the panel. `visible` are local log indices in
 * order. A call with its paired result becomes one `unit`; consecutive
 * same-tool units totalling two or more calls become a `run` ("shell ×4").
 * Messages between them (prose, mixed tools, unpaired results) stay in place
 * and break a run.
 */
export function segmentToolRuns(
  messages: readonly Message[],
  visible: readonly number[]
): TurnSegment[] {
  const segments: TurnSegment[] = [];
  let at = 0;
  while (at < visible.length) {
    const run: ToolUnit[] = [];
    let cursor = at;
    for (;;) {
      const unit = toolUnit(messages, visible, cursor);
      if (!unit || (run.length > 0 && unit.tool !== run[0].tool)) break;
      run.push(unit);
      cursor += unit.indices.length;
    }
    const calls = run.reduce((sum, unit) => sum + unit.calls, 0);
    if (calls >= 2) {
      segments.push({
        type: 'run',
        tool: run[0].tool,
        indices: run.flatMap((unit) => unit.indices),
        calls,
        failed: run.some((unit) => unit.failed),
        denied: run.some((unit) => unit.denied),
        units: run,
      });
      at = cursor;
    } else if (run.length === 1) {
      segments.push({ type: 'unit', ...run[0] });
      at = cursor;
    } else {
      segments.push({ type: 'message', index: visible[at] });
      at++;
    }
  }
  return segments;
}
