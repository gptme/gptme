import type { Message } from '@/types/conversation';
import { scanMarkdownFences } from './markdownFences';
import { followingToolCallIds, nativeToolCalls } from './nativeToolCalls';
import { getToolSummary, parseToolCalls } from './toolCallParser';

/** What a compact tool-result row shows once its call has been found. */
export interface ToolResultRow {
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

function outputLines(content: string): number {
  // The outermost block as the transcript parses it: output that itself holds
  // fences (a README) must not end the count at the first inner backticks.
  const block = scanMarkdownFences(content).find((fence) => fence.depth === 0);
  if (!block) return countLines(content);
  const lines = content.slice(block.start, block.end).replace(/\n$/, '').split('\n');
  return countLines(lines.slice(1, block.closerLine === null ? undefined : -1).join('\n'));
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
export function describeToolResult(
  messages: readonly Message[],
  index: number
): ToolResultRow | null {
  const result = messages[index];
  if (result?.role !== 'system' || !(result.call_id || result.metadata?.tool)) return null;

  let start = index;
  while (start > 0 && messages[start - 1]?.role === 'system') start--;
  const assistant = messages[start - 1];
  if (assistant?.role !== 'assistant' || !assistant.content) return null;

  const known = followingToolCallIds(messages, start);
  const status = result.metadata?.tool_status;
  const row = (call: ReturnType<typeof parseToolCalls>[number]): ToolResultRow => ({
    tool: call.tool,
    summary: getToolSummary(call),
    lines: outputLines(result.content ?? ''),
    failed: status === 'failed',
    ...(status === 'denied' && { denied: true }),
  });

  if (result.call_id) {
    const span = nativeToolCalls(assistant.content, known).find(
      (call) => call.callId === result.call_id
    );
    if (span) {
      const [call] = parseToolCalls(assistant.content.slice(span.start, span.end), known);
      return call ? row(call) : null;
    }
    // A call_id naming no call here is a mismatch, not an untagged result: keep
    // it in full rather than guess a call by tool order.
    return null;
  }

  const tool = result.metadata?.tool?.toLowerCase();
  if (!tool) return null;
  const results = messages.slice(start, index + 1);
  const rank = results.filter((m) => m.metadata?.tool?.toLowerCase() === tool).length - 1;
  const call = parseToolCalls(assistant.content, known).filter(
    (c) => c.tool.toLowerCase() === tool
  )[rank];
  return call ? row(call) : null;
}

export type TurnSegment =
  | { type: 'message'; index: number }
  | {
      type: 'run';
      tool: string;
      /** Messages of the run in log order: each call message, then its results. */
      indices: number[];
      /** Number of calls in the run. */
      calls: number;
      failed: boolean;
      denied: boolean;
    };

interface ToolUnit {
  tool: string;
  indices: number[];
  calls: number;
  failed: boolean;
  denied: boolean;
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
  for (let k = 0; k < spans.length; k++) {
    const next = visible[at + 1 + k];
    if (next !== index + 1 + k) return null;
    const row = describeToolResult(messages, next);
    if (!row || row.tool.toLowerCase() !== tool) return null;
    failed ||= row.failed;
    denied ||= row.denied ?? false;
    indices.push(next);
  }
  return { tool, indices, calls: spans.length, failed, denied };
}

/**
 * Fold consecutive same-tool call/result units into runs ("shell ×4") for a
 * turn's messages. `visible` are local log indices in order. A lone unit stays
 * a plain message sequence; messages between runs (prose, other tools,
 * unpaired results) stay in place and break a run.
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
    if (run.length >= 2) {
      segments.push({
        type: 'run',
        tool: run[0].tool,
        indices: run.flatMap((unit) => unit.indices),
        calls: run.reduce((sum, unit) => sum + unit.calls, 0),
        failed: run.some((unit) => unit.failed),
        denied: run.some((unit) => unit.denied),
      });
      at = cursor;
    } else {
      segments.push({ type: 'message', index: visible[at] });
      at++;
    }
  }
  return segments;
}
