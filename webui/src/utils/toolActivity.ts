import type { Message, ToolUse } from '@/types/conversation';
import { parseToolCalls, getToolSummary } from './toolCallParser';

export interface ToolCall {
  tool: string;
  args: string[];
  content: string;
  timestamp?: string;
}

export interface ToolActivityEntry {
  tool: string;
  callCount: number;
  lastCall: ToolCall;
  firstSeen?: string;
}

export interface ExecutedToolCall {
  call: ToolUse;
  /** Absolute log index of the assistant message that made the call. */
  messageIndex: number;
  timestamp?: string;
  /** The tool's policy or the user refused the call, so nothing ran. */
  denied: boolean;
  /** The call errored. A multi-call cell may have run only part of its code. */
  failed: boolean;
}

/**
 * Tool calls that have a result in the log, in log order. Calls still streaming,
 * or written without being executed, are left out.
 */
export function executedToolCalls(messages: Message[], logOffset = 0): ExecutedToolCall[] {
  const calls: ExecutedToolCall[] = [];

  for (let index = 0; index < messages.length; index++) {
    const message = messages[index];
    if (message.role !== 'assistant') continue;

    const parsedCalls = parseToolCalls(message.content);
    if (parsedCalls.length === 0) continue;

    // New result messages carry explicit tool provenance. Fall back to call_id
    // counts for older native-tool logs, then to the conservative continuation
    // heuristic for legacy markdown logs. A mixed batch can therefore match
    // identified and untagged results without treating hook output as execution.
    let next = index + 1;
    const resultMessages: Message[] = [];
    while (next < messages.length && messages[next].role === 'system') {
      resultMessages.push(messages[next]);
      next++;
    }
    // Per tool, one entry per result in log order, with its status.
    const resultsByTool = new Map<string, (string | undefined)[]>();
    for (const result of resultMessages) {
      const tool = result.metadata?.tool?.toLowerCase();
      if (!tool) continue;
      const queue = resultsByTool.get(tool) ?? [];
      queue.push(result.metadata?.tool_status);
      resultsByTool.set(tool, queue);
    }
    const identifiedResultCount = resultMessages.filter((result) => result.call_id).length;
    let fallbackCount = resultsByTool.size > 0 ? 0 : identifiedResultCount;
    if (fallbackCount === 0 && resultsByTool.size === 0) {
      fallbackCount =
        next < messages.length && messages[next].role === 'assistant' ? resultMessages.length : 0;
    }

    for (const call of parsedCalls) {
      const tool = call.tool.toLowerCase();
      let status: string | undefined;
      const queue = resultsByTool.get(tool);
      if (queue && queue.length > 0) {
        status = queue.shift();
      } else if (fallbackCount > 0) {
        fallbackCount--;
      } else {
        continue;
      }
      calls.push({
        call,
        messageIndex: logOffset + index,
        timestamp: message.timestamp,
        denied: status === 'denied',
        failed: status === 'failed',
      });
    }
  }

  return calls;
}

function parseExecutedToolCalls(messages: Message[]): ToolCall[] {
  return executedToolCalls(messages).map(({ call, timestamp }) => {
    const args = call.args ?? [];
    const content = call.content || args[0] || (call.kwargs ? getToolSummary(call) : '');
    return { tool: call.tool.toLowerCase(), args, content, timestamp };
  });
}

export function buildToolActivity(messages: Message[]): ToolActivityEntry[] {
  const byTool = new Map<string, ToolActivityEntry>();

  for (const call of parseExecutedToolCalls(messages)) {
    const existing = byTool.get(call.tool);
    if (existing) {
      existing.callCount++;
      existing.lastCall = call;
    } else {
      byTool.set(call.tool, {
        tool: call.tool,
        callCount: 1,
        lastCall: call,
        firstSeen: call.timestamp,
      });
    }
  }

  return Array.from(byTool.values()).sort((a, b) => b.callCount - a.callCount);
}
