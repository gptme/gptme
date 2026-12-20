import type { Message } from '@/types/conversation';
import { followingToolCallIds, nativeToolCalls } from './nativeToolCalls';
import { getToolSummary, parseToolCalls } from './toolCallParser';

/** What a compact tool-result row shows once its call has been found. */
export interface ToolResultRow {
  tool: string;
  /** One line describing the call, e.g. the shell command. */
  summary: string;
  /** Lines of output (the first fenced block, else the whole result). */
  lines: number;
  /** The call failed or was refused, so the output should stay in view. */
  failed: boolean;
}

function countLines(text: string): number {
  const trimmed = text.replace(/\s+$/, '');
  return trimmed ? trimmed.split('\n').length : 0;
}

function outputLines(content: string): number {
  const block = /```[^\n]*\n([\s\S]*?)```/.exec(content);
  return countLines(block ? block[1] : content);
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
  const failed =
    result.metadata?.tool_status === 'failed' || result.metadata?.tool_status === 'denied';
  const row = (call: ReturnType<typeof parseToolCalls>[number]): ToolResultRow => ({
    tool: call.tool,
    summary: getToolSummary(call),
    lines: outputLines(result.content ?? ''),
    failed,
  });

  if (result.call_id) {
    const span = nativeToolCalls(assistant.content, known).find(
      (call) => call.callId === result.call_id
    );
    if (span) {
      const [call] = parseToolCalls(assistant.content.slice(span.start, span.end), known);
      return call ? row(call) : null;
    }
  }

  const tool = result.metadata?.tool?.toLowerCase();
  if (!tool) return null; // a call_id with no matching call: keep the full result
  const results = messages.slice(start, index + 1);
  const rank = results.filter((m) => m.metadata?.tool?.toLowerCase() === tool).length - 1;
  const call = parseToolCalls(assistant.content, known).filter(
    (c) => c.tool.toLowerCase() === tool
  )[rank];
  return call ? row(call) : null;
}
