import { parseExtensionStreamLine } from '../extensionStreamEvents';

describe('parseExtensionStreamLine', () => {
  it('reads generation_progress tokens from the current server payload', () => {
    expect(
      parseExtensionStreamLine('data: {"type":"generation_progress","token":"hello"}')
    ).toEqual({ type: 'token', token: 'hello' });
  });

  it('accepts the older nested content payload shape', () => {
    expect(
      parseExtensionStreamLine('data: {"type":"generation_progress","data":{"content":"hello"}}')
    ).toEqual({ type: 'token', token: 'hello' });
  });

  it('maps completion and error events', () => {
    expect(parseExtensionStreamLine('data: {"type":"generation_complete"}')).toEqual({
      type: 'complete',
    });
    expect(parseExtensionStreamLine('data: {"type":"error","error":"boom"}')).toEqual({
      type: 'error',
      error: 'boom',
    });
  });

  it('reports the session and tool requests', () => {
    const line = (event: object) => parseExtensionStreamLine(`data: ${JSON.stringify(event)}`);
    expect(
      line({
        type: 'connected',
        session_id: 's1',
        pending_tools: [{ tool_id: 't0', tooluse: { tool: 'save', content: 'x' } }],
      })
    ).toEqual({
      type: 'connected',
      sessionId: 's1',
      generating: false,
      executingTools: [],
      pendingTools: [{ toolId: 't0', title: 'save', body: 'x' }],
    });
    expect(
      line({
        type: 'connected',
        session_id: 's1',
        generating: true,
        executing_tools: ['t9'],
      })
    ).toEqual({
      type: 'connected',
      sessionId: 's1',
      generating: true,
      executingTools: ['t9'],
      pendingTools: [],
    });
    // Native calls carry their arguments in kwargs, which take precedence over content.
    expect(
      line({
        type: 'tool_pending',
        tool_id: 't1',
        tooluse: { tool: 'shell', content: 'ignored', kwargs: { command: 'ls' } },
      })
    ).toEqual({
      type: 'tool_pending',
      tool: { toolId: 't1', title: 'shell', body: JSON.stringify({ command: 'ls' }, null, 2) },
    });
    // What the server needs shown with the approval, e.g. what an MCP load will launch.
    const header = "Load MCP server 'files'?\nCommand: npx files-server";
    const load = { tool: 'mcp', content: 'load files', confirmation_header: header };
    const tool = { toolId: 't1', title: 'mcp', body: 'load files', header };
    expect(line({ type: 'tool_pending', tool_id: 't1', tooluse: load })).toEqual({
      type: 'tool_pending',
      tool,
    });
    expect(
      line({
        type: 'connected',
        session_id: 's1',
        pending_tools: [{ tool_id: 't1', tooluse: load }],
      })
    ).toMatchObject({ pendingTools: [tool] });
    // Why the guardrails call it risky.
    const read = { tool: 'shell', content: 'cat ~/.ssh/id_rsa', guardrail_warning: 'Secret path' };
    expect(line({ type: 'tool_pending', tool_id: 't1', tooluse: read })).toMatchObject({
      tool: { body: 'cat ~/.ssh/id_rsa', warning: 'Secret path' },
    });
    expect(line({ type: 'tool_pending', tool_id: 't1', auto_confirm: true })).toEqual({
      type: 'tool_running',
      toolId: 't1',
    });
    expect(line({ type: 'tool_complete', tool_id: 't1' })).toEqual({
      type: 'tool_complete',
      toolId: 't1',
    });
    // The server's snapshot replaces the panel's cards, including calls skipped elsewhere.
    expect(
      line({
        type: 'tool_state',
        generating: false,
        pending_tools: [
          { tool_id: 'p1', tooluse: { tool: 'save', args: ['save a'], content: 'x' } },
          { tool_id: 'auto', auto_confirm: true },
        ],
        executing_tools: ['e1'],
      })
    ).toEqual({
      type: 'tool_state',
      generating: false,
      executingTools: ['e1'],
      pendingTools: [{ toolId: 'p1', title: 'save a', body: 'x' }],
    });
  });

  it('reads a dropped reply being asked again as a retry', () => {
    expect(
      parseExtensionStreamLine(
        'data: {"type":"generation_retry","attempt":2,"max_attempts":11,"delay":1,"reason":"The reply broke off"}'
      )
    ).toEqual({ type: 'retry' });
  });

  it('ignores non-data and malformed lines', () => {
    expect(parseExtensionStreamLine('event: ping')).toBeNull();
    expect(parseExtensionStreamLine('data: not-json')).toBeNull();
  });
});
