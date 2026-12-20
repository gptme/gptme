import {
  followingToolCallIds,
  followingToolCallIdsKey,
  nativeToolCalls,
  renderNativeToolCalls,
} from '../nativeToolCalls';
import { parseToolCalls, getToolSummary } from '../toolCallParser';

describe('native tool transcripts', () => {
  it('parses escaped JSON and multiple calls, including MCP tools', () => {
    const text =
      '@shell(call_1): {"command":"echo \\"}\\""}\n@goldfish.search_memory(call_2): {"query":"gptme"}';
    const calls = nativeToolCalls(text);
    expect(calls).toHaveLength(2);
    expect(calls.every((call) => call.complete)).toBe(true);
    const parsed = parseToolCalls(text);
    expect(parsed.map((call) => call.tool)).toEqual(['shell', 'goldfish.search_memory']);
    expect(getToolSummary(parsed[1])).toBe('gptme');
  });

  it('holds partial headers while streaming, but not ordinary annotations', () => {
    expect(renderNativeToolCalls('Reply.\n@shell(call_123456', true)).toBe('Reply.\n');
    expect(renderNativeToolCalls('Reply.\n@docs/team.search(call_1', true)).toBe('Reply.\n');
    expect(renderNativeToolCalls('@note: {"important":true}', true)).toBe(
      '@note: {"important":true}'
    );
    expect(renderNativeToolCalls('Thanks.\n@alice please look', true)).toBe(
      'Thanks.\n@alice please look'
    );
  });

  it('leaves unknown bare @name(id) JSON as prose, not a tool call', () => {
    const text = 'Hello @mention(bob): {"text":"hi"} there';
    expect(nativeToolCalls(text)).toEqual([]);
    expect(renderNativeToolCalls(text)).toBe(text);
    expect(parseToolCalls(text)).toEqual([]);
  });

  it('recognizes core tools beyond the fence allowlist, even with unrepaired JSON', () => {
    // A model wrote unescaped inner quotes; the server repairs and runs it.
    const text =
      'Sending.\n@feedback(call_01a28fec): {"category":"bug","summary":"said "nearly exhausted" here"}';
    const calls = nativeToolCalls(text);
    expect(calls.map((call) => call.tool)).toEqual(['feedback']);
    expect(renderNativeToolCalls(text)).toContain('```tool-call feedback');
    expect(renderNativeToolCalls(text)).not.toContain('@feedback(call_01a28fec)');
    for (const tool of ['todo', 'complete', 'chats', 'yield']) {
      expect(nativeToolCalls(`@${tool}(call_1): {}`).map((call) => call.tool)).toEqual([tool]);
    }
  });

  it('parses MCP names with slashes, spaces, colons, and parentheses', () => {
    const names = ['docs/team.search', 'docs team.search', 'docs:team.search', 'docs(team).search'];
    for (const name of names) {
      const text = `@${name}(call_1): {"query":"hello"}`;
      const calls = nativeToolCalls(text);
      expect(calls).toHaveLength(1);
      expect(calls[0]).toMatchObject({ tool: name, complete: true });
      expect(parseToolCalls(text).map((call) => call.tool)).toEqual([name]);
      expect(renderNativeToolCalls(text)).toContain(`\`\`\`tool-call ${name}`);
      expect(renderNativeToolCalls(text)).not.toContain(`@${name}(call_1)`);
    }
  });

  it('keeps held streaming output an append-only extension at every split', () => {
    // A non-prefix change makes ChatMessage rebuild the parser mid-stream,
    // which re-parses (and briefly drops) the painted reply tail (#5023).
    const full = 'Reply ends here.\n@mcp.search_memory(toolu_01HzVq8PkW3):  {"query":"a \\"b\\""}';
    const prose = 'Reply ends here.\n';
    const brace = full.indexOf('{');
    let previous = '';
    for (let i = 0; i <= full.length; i++) {
      const rendered = renderNativeToolCalls(full.slice(0, i), true);
      expect(rendered.startsWith(previous)).toBe(true);
      // Check the entire output, including the lone '@' and partial call ID:
      // a narrow marker regex could miss either leak (or a blank rendering).
      const expected =
        i <= prose.length
          ? full.slice(0, i)
          : i <= brace
            ? prose
            : `${prose}\`\`\`tool-call mcp.search_memory\n${full.slice(brace, i)}${i === full.length ? '\n```\n' : ''}`;
      expect(rendered).toBe(expected);
      previous = rendered;
    }
  });

  it('ignores examples in markdown fences', () => {
    const example = '```text\n@shell(call_1): {"command":"not executed"}\n```';
    expect(nativeToolCalls(example)).toEqual([]);
    expect(renderNativeToolCalls(example)).toBe(example);
  });

  it('wraps incomplete calls without a closing fence so arguments can stream', () => {
    const prefix = 'Inspecting.\n@shell(call_1): {"command":"echo';
    expect(renderNativeToolCalls(prefix)).toBe('Inspecting.\n```tool-call shell\n{"command":"echo');
    expect(parseToolCalls(prefix)).toEqual([]);
    const complete = renderNativeToolCalls(prefix + ' hello"}');
    expect(complete).toContain('```tool-call shell\n{"command":"echo hello"}\n```');
  });

  it('uses a safe fence for backticks inside file payloads', () => {
    const text = '@save(call_1): {"path":"/tmp/x","content":"```python\\nx=1\\n```"}';
    expect(renderNativeToolCalls(text)).toContain('````tool-call save');
    expect(parseToolCalls(text)[0].kwargs?.path).toBe('/tmp/x');
  });

  it('collects following call ids from a start offset without copying the tail', () => {
    const messages = [
      { role: 'assistant' as const, call_id: 'call_1' },
      { role: 'system' as const, call_id: 'call_2' },
      { role: 'system' as const, call_id: 'call_3' },
      { role: 'assistant' as const, call_id: 'call_4' },
    ];
    // Starting at index 1 collects the consecutive system results only.
    expect(followingToolCallIds(messages, 1)).toEqual(new Set(['call_2', 'call_3']));
    // Starting at 0 stops at the first non-system message.
    expect(followingToolCallIds(messages, 0)).toEqual(new Set());
    // Starting past the end is empty.
    expect(followingToolCallIds(messages, messages.length)).toEqual(new Set());
  });

  it('serializes following call ids to a value-stable key for memoized rows', () => {
    const messages = [
      { role: 'assistant' as const },
      { role: 'system' as const, call_id: 'call_b' },
      { role: 'system' as const, call_id: 'call_a' },
      { role: 'assistant' as const },
    ];
    // Sorted, so result order does not change the key.
    expect(followingToolCallIdsKey(messages, 1)).toBe('["call_a","call_b"]');
    expect(followingToolCallIdsKey(messages, 1)).toBe(followingToolCallIdsKey(messages, 1));
    // No following results is the empty key, not a fresh Set identity.
    expect(followingToolCallIdsKey(messages, 0)).toBe('');
    expect(followingToolCallIdsKey(messages, messages.length)).toBe('');
  });

  it('recognizes plugin tool names without a dot or slash when call_id matches a tool result', () => {
    const pluginCall = '@feedback-extra(call_plugin_1): {"rating":5}';
    const proseMention = '@mention(bob): {"text":"hi"}';
    const callIds = followingToolCallIds([
      { role: 'system', call_id: 'call_plugin_1' },
      { role: 'assistant', call_id: 'bob' },
    ]);
    expect(callIds).toEqual(new Set(['call_plugin_1']));

    // Without matching call_id, unknown bare names stay prose.
    expect(nativeToolCalls(pluginCall)).toEqual([]);
    // With matching call_id, the plugin tool renders as a tool-call block.
    expect(nativeToolCalls(pluginCall, callIds).map((c) => c.tool)).toEqual(['feedback-extra']);
    expect(renderNativeToolCalls(pluginCall, false, callIds)).toContain(
      '```tool-call feedback-extra\n{"rating":5}\n```'
    );
    // Prose mentions remain untouched even when callIds is provided.
    expect(nativeToolCalls(proseMention, callIds)).toEqual([]);
    expect(renderNativeToolCalls(proseMention, false, callIds)).toBe(proseMention);
  });
});
