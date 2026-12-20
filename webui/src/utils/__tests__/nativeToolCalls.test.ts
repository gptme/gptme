import { nativeToolCalls, renderNativeToolCalls } from '../nativeToolCalls';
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

  it.each(['{"items": ["fix "null" check"]}', '{"items": ["wait "5" s"]}'])(
    'keeps ambiguous inner quotes as raw native JSON: %s',
    (json) => {
      const text = `@feedback(call_1): ${json}`;
      expect(nativeToolCalls(text)[0]).toMatchObject({ complete: true, json });
      expect(parseToolCalls(text)).toEqual([]);
      expect(renderNativeToolCalls(text)).toContain(json);
    }
  );

  it.each([
    '{"items": ["line1\nline2" "next"]}',
    '{"items": [{"value": 1} {"value": 2}]}',
    '{"items": [1 true]}',
    '{"items": [1-2]}',
    '{"items": [1.2.3]}',
    '{"items": [1e+]}',
    '{"items":[,]}',
    '{"items":[,1]}',
    '{"items":[1,,]}',
  ])('does not invent array boundaries or numeric values: %s', (json) => {
    const text = `@feedback(call_1): ${json}`;
    expect(nativeToolCalls(text)[0]).toMatchObject({ complete: true, json });
    expect(parseToolCalls(text)).toEqual([]);
    expect(renderNativeToolCalls(text)).toContain(json);
  });

  it.each([
    ['{"command":"echo hi""background":true}', { command: 'echo hi', background: true }],
    ['{"a":true"b":1}', { a: true, b: 1 }],
    ['{"a":1"b":null}', { a: 1, b: null }],
  ])('repairs adjacent object keys without whitespace: %s', (json, expected) => {
    expect(parseToolCalls(`@feedback(call_1): ${json}`)[0]?.kwargs).toEqual(expected);
  });

  it('repairs nested object members without changing array elements or escapes', () => {
    const text =
      '@feedback(call_1): {"items": [{"message": "line1\nline2" "count": -1.5e+2}, {"text": "echo ,}\\\\end\\"" "ok": true,}], "done": null}';
    expect(parseToolCalls(text)[0].kwargs).toEqual({
      items: [
        { message: 'line1\nline2', count: -150 },
        { text: 'echo ,}\\end"', ok: true },
      ],
      done: null,
    });
  });

  it('repairs brace-complete native JSON the way the server does', () => {
    const missingComma = '@shell(call_1): {"command": "echo hi" "background": true}';
    expect(parseToolCalls(missingComma)[0].kwargs).toEqual({
      command: 'echo hi',
      background: true,
    });
    const trailingComma = '@todo(call_1): {"item": "x",}';
    expect(parseToolCalls(trailingComma)[0].kwargs).toEqual({ item: 'x' });
    const commaInString = '@shell(call_1): {"command": "echo ,}" "background": true}';
    expect(() => JSON.parse(nativeToolCalls(commaInString)[0].json)).toThrow();
    expect(parseToolCalls(commaInString)[0].kwargs).toEqual({
      command: 'echo ,}',
      background: true,
    });
    // Literal newline inside a JSON string, matching gptme/tools/base.py.
    const rawNewline = '@feedback(call_1): {"message": "line1\nline2"}';
    expect(parseToolCalls(rawNewline)[0].kwargs).toEqual({ message: 'line1\nline2' });
  });
});
