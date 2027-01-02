import type { Message } from '@/types/conversation';
import { followingToolCallIds, nativeToolCalls } from './nativeToolCalls';
import { isKnownTool, parseToolCalls, getToolSummary } from './toolCallParser';
import { isUpload, viewedImages, type ViewedImage } from './viewedImages';

/** Detail about a single tool call within a step group */
export interface ToolStepDetail {
  tool: string;
  /** Short arg for display (filename, command, path) */
  arg: string;
  /** First line or brief snippet of the tool content */
  snippet: string;
}

/** Role each message index plays in step grouping */
export type StepRole =
  | {
      type: 'group-start';
      groupId: number;
      count: number;
      tools: string[];
      /** Final reply in this turn, when present (absolute log index). */
      responseIndex?: number;
      /** Rich detail for each tool call step (in order). Present when we have assistant
       *  messages with codeblock content to parse. */
      steps?: ToolStepDetail[];
      /** Images the agent looked at in this group, previewed while it is collapsed. */
      viewed?: ViewedImage[];
      /** True when the group-start message is itself a tool output (e.g. a bare tool
       *  result with no preceding assistant step). When expanded, indent it like other
       *  tool-result rows so the first and remaining rows share consistent indentation. */
      isToolOutput?: boolean;
    }
  | { type: 'grouped'; groupId: number } // hidden step (collapsed)
  | { type: 'tool-result'; groupId: number } // tool result indented under its step (hidden when collapsed)
  | {
      type: 'response'; // final assistant response — always visible
      /** Images its steps viewed that the user did not attach: possible results. */
      viewed?: ViewedImage[];
    };

/**
 * Detect tool names from a system message's content.
 * Returns a short label like "shell", "save", "patch", etc.
 * Returns null for non-tool-result messages (e.g. "# Relevant Lessons").
 */
function detectTool(content: string): string | null {
  const first = content.toLowerCase().trimStart();
  if (first.startsWith('saved')) return 'save';
  if (first.startsWith('appended')) return 'append';
  // gptme emits "Patch successfully applied to <file>" (and variants)
  if (first.startsWith('patched') || (first.startsWith('patch') && first.includes('appl')))
    return 'patch';
  if (first.startsWith('error')) return 'error';
  if (first.startsWith('$') || first.startsWith('```') || first.includes('exit code'))
    return 'shell';
  if (first.startsWith('ran ')) return 'shell';
  return null;
}

/**
 * Extract tool-call details from an assistant message's content.
 *
 * Parses markdown codeblocks like:
 *   ```save hello.py
 *   print("hi")
 *   ```
 *   ```shell
 *   Some output here...
 *   ```
 *
 * Returns the tool name, a short arg for display, and a content snippet.
 */
function extractToolSteps(content: string, knownCallIds?: ReadonlySet<string>): ToolStepDetail[] {
  const steps: (ToolStepDetail & { position: number })[] = [];
  const native = nativeToolCalls(content, knownCallIds);
  const regex = /```(\w+)(?:\s+([^\n]*))?\n([\s\S]*?)```/g;

  let match: RegExpExecArray | null;
  while ((match = regex.exec(content)) !== null) {
    if (native.some((call) => match!.index >= call.start && match!.index < call.end)) continue;
    const tool = match[1];
    if (!isKnownTool(tool)) continue;
    const inlineArg = (match[2] || '').trim();
    const blockContent = match[3].trim();

    // Build display arg and snippet
    let arg = inlineArg;
    let snippet = '';

    if (!arg) {
      // No inline arg — use first meaningful line of block content
      const firstLine = blockContent.split('\n')[0].trim();
      if (firstLine && !firstLine.startsWith('#') && !firstLine.startsWith('//')) {
        arg = firstLine;
        snippet = blockContent.split('\n').slice(1).join('\n').trim();
      } else {
        snippet = blockContent;
      }
    } else {
      snippet = blockContent;
    }

    // Truncate arg for display
    if (arg && arg.length > 50) {
      arg = arg.substring(0, 47) + '...';
    }

    // Truncate snippet for group summary
    if (snippet && snippet.length > 30) {
      snippet = snippet.split('\n')[0].substring(0, 27) + '...';
    }

    steps.push({ tool, arg, snippet, position: match.index });
  }

  for (const span of native) {
    // Pass knownCallIds so a bare plugin name (e.g. `feedback-extra`) that was
    // recognized in the first scan is not rejected again here; the second scan
    // sees only the span and cannot re-derive the following tool result.
    for (const call of parseToolCalls(content.slice(span.start, span.end), knownCallIds)) {
      const arg = getToolSummary(call);
      let snippet = '';
      if (call.kwargs && Object.keys(call.kwargs).length > 0) {
        const compact = JSON.stringify(call.kwargs);
        snippet = compact.length > 30 ? compact.slice(0, 27) + '...' : compact;
      }
      steps.push({ tool: call.tool, arg, snippet, position: span.start });
    }
  }
  return steps
    .sort((a, b) => a.position - b.position)
    .map(({ position: _position, ...step }) => step);
}

/** A failed model request the server saved (e.g. 402), as opposed to a tool's own error. */
function isRequestError(message: Message): boolean {
  return (
    message.role === 'system' &&
    message.content.startsWith('Error') &&
    !message.call_id &&
    message.metadata?.tool_call == null &&
    !message.metadata?.tool &&
    !message.metadata?.tool_status
  );
}

/**
 * The server ended while this command ran (`_interrupted_text` in the server's
 * session_step.py). Folded away as a step, it looks like the work just stopped.
 */
function isEndedCommand(message: Message | undefined): boolean {
  return (
    message?.role === 'system' &&
    ((message.call_id != null &&
      message.content.startsWith(
        'Tool call interrupted before it returned a result: the process'
      )) ||
      // A background job, whose own call was answered long ago (`_report_lost_jobs`).
      message.content.startsWith(
        'The gptme server restarted before it could report background shell job #'
      ))
  );
}

/**
 * Build a per-index lookup of step roles from a flat message array.
 *
 * Groups intermediate messages in each turn (between user messages),
 * keeping the last assistant message visible as the "response".
 * A "step" = one tool-use cycle (assistant action + system result).
 *
 * @param logOffset Absolute index of messages[0] in the full conversation.
 *   All map keys are emitted as absolute indices (logOffset + localIndex).
 *   isHidden is always called with LOCAL indices (array positions).
 */
export function buildStepRoles(
  messages: Message[],
  isHidden: (idx: number) => boolean,
  logOffset: number = 0
): Map<number, StepRole> {
  const roles = new Map<number, StepRole>();

  // Files the user attached so far: showing those back is no result.
  const attached = new Set<string>();

  // Walk through messages finding user-to-user spans
  let i = 0;
  while (i < messages.length) {
    // Skip to a user message
    if (messages[i].role !== 'user' || isHidden(i)) {
      i++;
      continue;
    }

    // Found a user message at index i.
    for (const file of messages[i].files ?? []) {
      attached.add(file);
    }

    // Scan forward to find the next user message (or end).
    let j = i + 1;
    while (j < messages.length && (messages[j].role !== 'user' || isHidden(j))) {
      j++;
    }

    // messages[i+1..j-1] are the non-user messages in this turn.
    // Collect visible (non-hidden) indices in this range.
    const visibleIndices: number[] = [];
    for (let k = i + 1; k < j; k++) {
      // The answer to a slash command is no step of the assistant's work.
      if (!isHidden(k) && !messages[k].metadata?.command_output) {
        visibleIndices.push(k);
      }
    }

    // A request error that ends the turn is its outcome, not a step: leave it out of
    // the group, or a reloaded job that failed looks like one that finished. An error
    // right after the prompt has no work before it; the prompt shows that one itself.
    // The server marks each tool result with metadata.tool_call, so next to a marked result an
    // unmarked error is the request's. Without a mark on the last reply's own results (older
    // conversations) the two cannot be told apart, and the error stays a step as before.
    const lastReply = visibleIndices.map((idx) => messages[idx].role).lastIndexOf('assistant');
    const marked =
      lastReply >= 0 &&
      visibleIndices.slice(lastReply + 1).some((idx) => messages[idx].metadata?.tool_call != null);
    // A reply that broke off is saved without its tool calls, so the error is not a tool's.
    const brokeOff =
      lastReply >= 0 && messages[visibleIndices[lastReply]].content.endsWith(' [INTERRUPTED]');
    while (
      (marked || brokeOff) &&
      isRequestError(messages[visibleIndices[visibleIndices.length - 1]])
    ) {
      visibleIndices.pop();
    }
    // So is a command that a restart ended.
    while (isEndedCommand(messages[visibleIndices[visibleIndices.length - 1]])) {
      visibleIndices.pop();
    }

    // Find the last assistant message that is NOT immediately followed by a tool result.
    // An assistant message is a "tool-use step" only when the very next visible message
    // is a system message that detectTool() recognises as tool output.
    // This correctly keeps post-hook system messages (e.g. "# Relevant Lessons") from
    // causing the preceding assistant response to be absorbed into the step group.
    let responseIdx = -1;
    for (let k = visibleIndices.length - 1; k >= 0; k--) {
      const idx = visibleIndices[k];
      if (messages[idx].role !== 'assistant') {
        continue;
      }

      const nextVisIdx = k < visibleIndices.length - 1 ? visibleIndices[k + 1] : -1;
      const nextMsg = nextVisIdx >= 0 ? messages[nextVisIdx] : null;
      const isFollowedByToolResult =
        nextMsg !== null && nextMsg.role === 'system' && detectTool(nextMsg.content) !== null;
      if (isFollowedByToolResult) {
        continue;
      }

      responseIdx = idx;
      break;
    }

    // Intermediate steps: everything except the response
    const stepIndices = visibleIndices.filter((idx) => idx !== responseIdx);

    // Group when:
    // - 2+ intermediate steps (the common multi-tool-call case), OR
    // - exactly 1 intermediate step that is a system message (hook/context injection
    //   like "# Relevant Lessons" or agent_awareness, which are noise to the user)
    const shouldGroup =
      stepIndices.length >= 2 ||
      (stepIndices.length === 1 && messages[stepIndices[0]].role === 'system');
    if (shouldGroup) {
      // Detect tools used and count tool-call steps (system messages = tool results)
      const toolSet = new Set<string>();
      let toolCallCount = 0;
      const allSteps: ToolStepDetail[] = [];
      const viewed: ViewedImage[] = [];

      for (const idx of stepIndices) {
        const msg = messages[idx];
        if (msg.role === 'system') {
          toolCallCount++;
          viewed.push(...viewedImages(msg));
          const tool = detectTool(msg.content);
          if (tool) toolSet.add(tool);
        } else if (msg.role === 'assistant' && msg.content) {
          // Extract rich tool-call detail from assistant messages
          const extracted = extractToolSteps(msg.content, followingToolCallIds(messages, idx + 1));
          allSteps.push(...extracted);
        }
      }

      // Use absolute index of first step as stable group ID.
      // (incrementing counters shift when messages change, breaking expanded state)
      const firstIdx = stepIndices[0];
      const absFirstIdx = logOffset + firstIdx;
      const stableGroupId = absFirstIdx; // absolute for stable identity across prepends

      // count = tool-call steps (not raw messages); fall back to message count if no system msgs
      const groupStart: Extract<StepRole, { type: 'group-start' }> = {
        type: 'group-start',
        groupId: stableGroupId,
        count: toolCallCount || stepIndices.length,
        tools: Array.from(toolSet),
        ...(responseIdx >= 0 ? { responseIndex: logOffset + responseIdx } : {}),
      };

      // Only include steps when we have useful detail (don't bloat the object)
      if (allSteps.length > 0) {
        groupStart.steps = allSteps;
      }
      if (viewed.length > 0) {
        groupStart.viewed = viewed;
      }

      // When the first step is itself a tool-output system message (no leading
      // assistant step), mark it so the expanded view can indent it consistently.
      const firstStepMsg = messages[firstIdx];
      if (firstStepMsg?.role === 'system' && detectTool(firstStepMsg.content) !== null) {
        groupStart.isToolOutput = true;
      }

      roles.set(absFirstIdx, groupStart);

      // Mark the rest as grouped (hidden when collapsed).
      // System messages that are direct tool results get 'tool-result' so the
      // expanded view can indent them under the step that called them.
      for (let k = 1; k < stepIndices.length; k++) {
        const idx = stepIndices[k];
        const msg = messages[idx];
        const isToolOutput = msg.role === 'system' && detectTool(msg.content) !== null;
        roles.set(
          logOffset + idx,
          isToolOutput
            ? { type: 'tool-result', groupId: stableGroupId }
            : { type: 'grouped', groupId: stableGroupId }
        );
      }

      // Mark response
      if (responseIdx >= 0) {
        const results = stepIndices
          .filter((idx) => idx < responseIdx)
          .flatMap((idx) => viewedImages(messages[idx]))
          .filter(
            (image) => !attached.has(image.path) && !isUpload(image, attached, logOffset > 0)
          );
        roles.set(logOffset + responseIdx, {
          type: 'response',
          ...(results.length > 0 ? { viewed: results } : {}),
        });
      }
    }

    i = j;
  }

  return roles;
}

/**
 * Invert a step-role map into `groupId -> absolute message indices` (ascending).
 * Lets the side panel render exactly the messages a collapsed group hides,
 * without re-deriving visibility rules from settings.
 */
export function groupMemberIndices(
  roles: Iterable<[number, StepRole]> | Record<number, StepRole>
): Record<number, number[]> {
  const entries: [number, StepRole][] =
    Symbol.iterator in roles
      ? Array.from(roles as Iterable<[number, StepRole]>)
      : Object.entries(roles).map(([k, v]) => [Number(k), v]);
  const groups: Record<number, number[]> = {};
  for (const [idx, role] of entries) {
    if (role.type === 'response') continue;
    (groups[role.groupId] ??= []).push(idx);
  }
  for (const members of Object.values(groups)) members.sort((a, b) => a - b);
  return groups;
}
