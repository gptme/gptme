type LegacyGenerationProgressEvent = {
  type: 'generation_progress';
  data?: { content?: string };
  token?: string;
};

type GenerationCompleteEvent = {
  type: 'generation_complete';
  message?: { content?: string };
};

type ErrorEvent = {
  type: 'error';
  error?: string;
};

type ConnectedEvent = {
  type: 'connected';
  session_id?: string;
  generating?: boolean;
  pending_tools?: Omit<ToolPendingEvent, 'type'>[];
  executing_tools?: string[];
};

type ToolPendingEvent = {
  type: 'tool_pending';
  tool_id?: string;
  auto_confirm?: boolean;
  tooluse?: {
    tool?: string;
    args?: string[] | null;
    content?: string | null;
    kwargs?: Record<string, string> | null;
    confirmation_header?: string | null;
    guardrail_warning?: string | null;
  };
};

type ToolExecutingEvent = { type: 'tool_executing'; tool_id?: string };

type ToolCompleteEvent = { type: 'tool_complete'; tool_id?: string };

/** The server's authoritative snapshot, published when another client changes the batch. */
type ToolStateEvent = {
  type: 'tool_state';
  generating?: boolean;
  pending_tools?: Omit<ToolPendingEvent, 'type'>[];
  executing_tools?: string[];
};

type ToolOutputEvent = { type: 'tool_output'; output?: string };

type BareEvent = {
  type: 'generation_started' | 'generation_retry' | 'step_complete' | 'ping';
};

type StreamEvent =
  | LegacyGenerationProgressEvent
  | GenerationCompleteEvent
  | ErrorEvent
  | ConnectedEvent
  | ToolPendingEvent
  | ToolExecutingEvent
  | ToolCompleteEvent
  | ToolStateEvent
  | ToolOutputEvent
  | BareEvent;

/** A tool call the server is holding until the user decides. */
export interface PendingToolCall {
  toolId: string;
  /** Tool name and arguments. */
  title: string;
  /** Exactly what would run: native-call arguments, or the block content. */
  body: string;
  /** What the server needs shown before approval, e.g. what an MCP load will launch. */
  header?: string;
  /** Why the server's guardrails call this risky, e.g. it reads a secret. */
  warning?: string;
}

export type ParsedExtensionStreamEvent =
  | {
      type: 'connected';
      sessionId: string;
      pendingTools: PendingToolCall[];
      generating: boolean;
      executingTools: string[];
    }
  | { type: 'started' }
  /** The provider dropped the reply: the text streamed so far is void. */
  | { type: 'retry' }
  | { type: 'token'; token: string }
  | { type: 'complete'; content?: string }
  | { type: 'tool_pending'; tool: PendingToolCall }
  /** The call needs no decision and is queued or running. */
  | { type: 'tool_running'; toolId: string }
  | { type: 'tool_complete'; toolId: string }
  | {
      type: 'tool_state';
      pendingTools: PendingToolCall[];
      executingTools: string[];
      generating: boolean;
    }
  | { type: 'tool_output'; output: string }
  | { type: 'step_complete' }
  | { type: 'ping' }
  | { type: 'error'; error: string };

function describeToolCall(
  toolId: string,
  event: Pick<ToolPendingEvent, 'tooluse'>
): PendingToolCall {
  const {
    tool = 'tool',
    args,
    content,
    kwargs,
    confirmation_header,
    guardrail_warning,
  } = event.tooluse ?? {};
  const header = args?.join(' ') ?? '';
  return {
    toolId,
    title: header === tool || header.startsWith(`${tool} `) ? header : `${tool} ${header}`.trim(),
    // Tools read kwargs before content, so show whichever will actually be used.
    body: kwargs ? JSON.stringify(kwargs, null, 2) : (content ?? ''),
    ...(confirmation_header ? { header: confirmation_header } : {}),
    ...(guardrail_warning ? { warning: guardrail_warning } : {}),
  };
}

function parsePendingTools(list: Omit<ToolPendingEvent, 'type'>[] | undefined): PendingToolCall[] {
  // Calls still waiting for a decision; auto-approved ones never need one.
  return (list ?? []).flatMap((t) =>
    t.tool_id && !t.auto_confirm ? [describeToolCall(t.tool_id, t)] : []
  );
}

function parseToolIds(ids: string[] | undefined): string[] {
  return Array.isArray(ids) ? ids.filter((id): id is string => typeof id === 'string') : [];
}

export function parseExtensionStreamLine(line: string): ParsedExtensionStreamEvent | null {
  if (!line.startsWith('data: ')) return null;

  try {
    const event = JSON.parse(line.slice(6)) as StreamEvent;

    if (event.type === 'generation_progress') {
      const token =
        typeof event.token === 'string'
          ? event.token
          : typeof event.data?.content === 'string'
            ? event.data.content
            : null;
      return token ? { type: 'token', token } : null;
    }

    if (event.type === 'generation_complete') {
      // The saved reply: authoritative, and the only text when a model does not stream.
      const content = event.message?.content;
      return content ? { type: 'complete', content } : { type: 'complete' };
    }

    if (event.type === 'generation_started') {
      return { type: 'started' };
    }

    if (event.type === 'generation_retry') {
      return { type: 'retry' };
    }

    if (event.type === 'step_complete' || event.type === 'ping') {
      return { type: event.type };
    }

    if (event.type === 'connected') {
      if (!event.session_id) return null;
      return {
        type: 'connected',
        sessionId: event.session_id,
        generating: Boolean(event.generating),
        executingTools: parseToolIds(event.executing_tools),
        // Calls still waiting from before this stream opened.
        pendingTools: parsePendingTools(event.pending_tools),
      };
    }

    if (event.type === 'tool_state') {
      return {
        type: 'tool_state',
        generating: Boolean(event.generating),
        executingTools: parseToolIds(event.executing_tools),
        pendingTools: parsePendingTools(event.pending_tools),
      };
    }

    if (event.type === 'tool_pending') {
      if (!event.tool_id) return null;
      // An auto-approved call needs no decision; it may also withdraw an earlier prompt.
      return event.auto_confirm
        ? { type: 'tool_running', toolId: event.tool_id }
        : { type: 'tool_pending', tool: describeToolCall(event.tool_id, event) };
    }

    if (event.type === 'tool_executing') {
      return event.tool_id ? { type: 'tool_running', toolId: event.tool_id } : null;
    }

    if (event.type === 'tool_complete') {
      return event.tool_id ? { type: 'tool_complete', toolId: event.tool_id } : null;
    }

    if (event.type === 'tool_output') {
      return event.output ? { type: 'tool_output', output: event.output } : null;
    }

    if (event.type === 'error') {
      return {
        type: 'error',
        error: typeof event.error === 'string' ? event.error : 'SSE connection lost',
      };
    }

    return null;
  } catch {
    return null;
  }
}
