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
    expect(line({ type: 'tool_pending', tool_id: 't1', auto_confirm: true })).toEqual({
      type: 'tool_resolved',
      toolId: 't1',
    });
  });

  it('ignores non-data and malformed lines', () => {
    expect(parseExtensionStreamLine('event: ping')).toBeNull();
    expect(parseExtensionStreamLine('data: not-json')).toBeNull();
  });
});
