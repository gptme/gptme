import type { Message } from '@/types/conversation';
import { describeToolResult, segmentToolRuns } from '../toolResultRows';

const user: Message = { role: 'user', content: 'go' };
const assistant = (content: string): Message => ({ role: 'assistant', content });
const result = (content: string, extra: Partial<Message> = {}): Message => ({
  role: 'system',
  content,
  ...extra,
});

describe('describeToolResult', () => {
  it('pairs each native result with its own call by call_id, not by position', () => {
    const log = [
      user,
      assistant(
        'Listing.\n\n@shell(call_a): {"command": "ls -la"}\n\nthen\n\n@shell(call_b): {"command": "pwd"}'
      ),
      // Results arrive out of call order.
      result('Ran command: `pwd`\n\n```stdout\n/tmp\n```', { call_id: 'call_b' }),
      result('Ran command: `ls -la`\n\n```stdout\na\nb\nc\n```', { call_id: 'call_a' }),
    ];
    expect(describeToolResult(log, 2)).toEqual({
      tool: 'shell',
      summary: 'pwd',
      lines: 1,
      failed: false,
    });
    expect(describeToolResult(log, 3)).toEqual({
      tool: 'shell',
      summary: 'ls -la',
      lines: 3,
      failed: false,
    });
  });

  it('pairs tool-tagged results with the k-th call of that tool', () => {
    const log = [
      user,
      assistant('```shell\necho one\n```\n\n```save a.txt\nx\n```\n\n```shell\necho two\n```'),
      result('out one', { metadata: { tool: 'shell' } }),
      result('Saved', { metadata: { tool: 'save' } }),
      result('out two', { metadata: { tool: 'shell', tool_status: 'failed' } }),
    ];
    expect(describeToolResult(log, 2)?.summary).toBe('echo one');
    expect(describeToolResult(log, 3)?.tool).toBe('save');
    expect(describeToolResult(log, 4)).toMatchObject({
      tool: 'shell',
      summary: 'echo two',
      failed: true,
    });
  });

  it('pairs a second tagged message from one call by tool_call, not by rank', () => {
    const log = [
      user,
      assistant('@shell(a): {"command": "echo a"}\n\n@shell(b): {"command": "echo b"}'),
      result('Ran command: `echo a`\n\n```stdout\na\n```', {
        metadata: { tool: 'shell', tool_call: 0 },
      }),
      // execute_with_confirmation's edit notice is tagged output of the same call.
      result('(content was edited by user)', { metadata: { tool: 'shell', tool_call: 0 } }),
      result('Ran command: `echo b`\n\n```stdout\nb\n```', {
        metadata: { tool: 'shell', tool_call: 1 },
      }),
    ];
    expect(describeToolResult(log, 2)?.summary).toBe('echo a');
    expect(describeToolResult(log, 3)?.summary).toBe('echo a');
    expect(describeToolResult(log, 4)?.summary).toBe('echo b');
  });

  it('does not read tool_call as an index into the calls this parser recognizes', () => {
    // The server counted a call to a tool the webui does not parse, so the
    // shell calls carry tool_call 1 and 2 while the parser sees only two calls.
    const log = [
      user,
      assistant(
        '```plugintool\nx\n```\n\n@shell(a): {"command": "echo a"}\n\n@shell(b): {"command": "echo b"}'
      ),
      result('ok', { metadata: { tool: 'plugintool', tool_call: 0 } }),
      result('Ran command: `echo a`\n\n```stdout\na\n```', {
        metadata: { tool: 'shell', tool_call: 1 },
      }),
      result('Ran command: `echo b`\n\n```stdout\nb\n```', {
        metadata: { tool: 'shell', tool_call: 2 },
      }),
    ];
    expect(describeToolResult(log, 3)?.summary).toBe('echo a');
    expect(describeToolResult(log, 4)?.summary).toBe('echo b');
  });

  it.each([false, true])(
    'leaves a denied read unpaired after untagged output (plugin: %s)',
    (plugin) => {
      // Markdown read output gets tool_call from ToolUse.execute, but no tool
      // tag. A pre-execution denial does carry tool and tool_status.
      const offset = plugin ? 1 : 0;
      const log = [
        user,
        assistant(
          (plugin ? '```plugintool\nx\n```\n\n' : '') +
            '```read first.txt\n```\n\n```read second.txt\n```'
        ),
        ...(plugin ? [result('ok', { metadata: { tool: 'plugintool', tool_call: 0 } })] : []),
        result('```first.txt\ncontents\n```', { metadata: { tool_call: offset } }),
        result('[tool denied] second.txt', {
          metadata: { tool: 'read', tool_call: offset + 1, tool_status: 'denied' },
        }),
      ];
      expect(describeToolResult(log, log.length - 1)).toBeNull();
    }
  );

  it('leaves a result unpaired when tool_call names a different tool', () => {
    const log = [
      user,
      assistant('@shell(a): {"command": "echo a"}'),
      result('x', { metadata: { tool: 'read', tool_call: 0 } }),
    ];
    expect(describeToolResult(log, 2)).toBeNull();
  });

  it('marks a refused call as denied, not failed', () => {
    const native = assistant('@shell(call_a): {"command": "rm -rf /"}');
    const blocked = result('[policy-block] Command denied: `rm -rf /`', {
      call_id: 'call_a',
      metadata: { tool: 'shell', tool_status: 'denied' },
    });
    expect(describeToolResult([user, native, blocked], 2)).toMatchObject({
      tool: 'shell',
      summary: 'rm -rf /',
      failed: false,
      denied: true,
    });
  });

  it('counts the whole output block when the output itself contains fences', () => {
    const native = assistant('@shell(call_a): {"command": "cat README.md"}');
    const readme = ['# Title', '', '```bash', 'make', '```', 'after', 'the end'].join('\n');
    const log = [
      user,
      native,
      result(`Ran command: \`cat README.md\`\n\n\`\`\`\`stdout\n${readme}\n\`\`\`\``, {
        call_id: 'call_a',
      }),
    ];
    expect(describeToolResult(log, 2)?.lines).toBe(7);
  });

  it('keeps unpaired results as they are', () => {
    const native = assistant('@shell(call_a): {"command": "ls"}');
    // Legacy result: no call_id or tool metadata to pair on.
    expect(describeToolResult([user, native, result('Ran command: ls')], 2)).toBeNull();
    // A call_id that matches no call in the preceding assistant message.
    expect(describeToolResult([user, native, result('x', { call_id: 'call_zzz' })], 2)).toBeNull();
    // A call_id naming no call stays unpaired even when the result carries a tool
    // name: tool order must not relabel it with another call's command.
    expect(
      describeToolResult(
        [user, native, result('x', { call_id: 'call_missing', metadata: { tool: 'shell' } })],
        2
      )
    ).toBeNull();
    // No assistant message before the result.
    expect(describeToolResult([user, result('x', { call_id: 'call_a' })], 1)).toBeNull();
    // Not a system message.
    expect(describeToolResult([user, native], 1)).toBeNull();
  });

  it('does not pair across a second assistant message', () => {
    const log = [
      user,
      assistant('@shell(call_a): {"command": "ls"}'),
      result('a', { call_id: 'call_a' }),
      assistant('prose only'),
      result('late', { call_id: 'call_a' }),
    ];
    expect(describeToolResult(log, 4)).toBeNull();
  });

  it('does not rewrite the stored call or result', () => {
    const call = assistant('@shell(call_a): {"command": "ls  -la  "}');
    const res = result('Ran command: x\n\n```stdout\nl1\n```', { call_id: 'call_a' });
    const before = JSON.stringify([call, res]);
    describeToolResult([user, call, res], 2);
    expect(JSON.stringify([call, res])).toBe(before);
  });

  it('counts output lines of every output block, or of the whole result', () => {
    const call = assistant('@shell(call_a): {"command": "x"}');
    const fenced = result('Ran command: x\n\n```stdout\n\n```', { call_id: 'call_a' });
    expect(describeToolResult([user, call, fenced], 2)?.lines).toBe(0);
    const bare = result('one\ntwo\n', { call_id: 'call_a' });
    expect(describeToolResult([user, call, bare], 2)?.lines).toBe(2);
  });

  it('counts stdout and stderr, not the echoed multi-line command', () => {
    const call = assistant('@shell(call_a): {"command": "run"}');
    const content = [
      'Ran command:',
      '```bash',
      'set -e',
      'make test',
      '```',
      '',
      '```stdout',
      'ok 1',
      'ok 2',
      '```',
      '',
      '```stderr',
      'Traceback:',
      'boom',
      '```',
    ].join('\n');
    expect(describeToolResult([user, call, result(content, { call_id: 'call_a' })], 2)?.lines).toBe(
      4
    );
  });

  it('counts a tagged block that is the whole output', () => {
    const call = assistant('@read(call_a): {"path": "a.txt"}');
    const content = '```a.txt\nline one\nline two\nline three\n```';
    expect(describeToolResult([user, call, result(content, { call_id: 'call_a' })], 2)?.lines).toBe(
      3
    );
  });
});

describe('segmentToolRuns', () => {
  const call = (tool: string, id: string, arg = 'x') =>
    assistant(`@${tool}(${id}): {"command": "${arg}"}`);
  const done = (id: string, tool: string, extra: Partial<Message> = {}) =>
    result('out', { call_id: id, metadata: { tool }, ...extra });
  const all = (log: Message[]) => log.map((_, i) => i).slice(1);

  // A single-call message still mounts in its unit and shows its files, so it
  // keeps folding; a multi-call one does not, so it stays its own row.
  it('folds a single-call message with files but not a multi-call one', () => {
    const files = ['shot.png'];
    const single = [
      user,
      call('shell', 'a'),
      done('a', 'shell'),
      { ...call('shell', 'b'), files },
      done('b', 'shell'),
      call('shell', 'c'),
      done('c', 'shell'),
    ];
    expect(segmentToolRuns(single, all(single))).toEqual([
      expect.objectContaining({ type: 'run', calls: 3, indices: [1, 2, 3, 4, 5, 6] }),
    ]);
    const multi = [
      user,
      {
        ...assistant('@shell(a): {"command": "ls"}\n\n@shell(b): {"command": "pwd"}'),
        files,
      },
      done('a', 'shell'),
      done('b', 'shell'),
    ];
    expect(segmentToolRuns(multi, all(multi))).toEqual([
      { type: 'message', index: 1 },
      { type: 'message', index: 2 },
      { type: 'message', index: 3 },
    ]);
  });

  it('folds consecutive same-tool units into one run', () => {
    const log = [
      user,
      call('shell', 'a'),
      done('a', 'shell'),
      call('shell', 'b'),
      done('b', 'shell'),
      call('shell', 'c'),
      done('c', 'shell'),
    ];
    expect(segmentToolRuns(log, all(log))).toEqual([
      {
        type: 'run',
        tool: 'shell',
        indices: [1, 2, 3, 4, 5, 6],
        calls: 3,
        failed: false,
        denied: false,
        units: [
          expect.objectContaining({ indices: [1, 2], calls: 1 }),
          expect.objectContaining({ indices: [3, 4], calls: 1 }),
          expect.objectContaining({ indices: [5, 6], calls: 1 }),
        ],
      },
    ]);
  });

  it('turns a lone call and its paired result into one unit with a summary', () => {
    const log = [
      user,
      call('shell', 'a', 'ls -la'),
      result('Ran command: `ls -la`\n\n```stdout\na\nb\n```', {
        call_id: 'a',
        metadata: { tool: 'shell' },
      }),
    ];
    expect(segmentToolRuns(log, all(log))).toEqual([
      expect.objectContaining({
        type: 'unit',
        tool: 'shell',
        summary: 'ls -la',
        lines: 2,
        indices: [1, 2],
        calls: 1,
      }),
    ]);
  });

  it('keeps a call whose result has not arrived as a plain message', () => {
    const log = [user, call('shell', 'a')];
    expect(segmentToolRuns(log, all(log))).toEqual([{ type: 'message', index: 1 }]);
  });

  it('makes a unit of each lone call, and leaves prose and a tool change outside any run', () => {
    const log = [
      user,
      call('shell', 'a'),
      done('a', 'shell'),
      call('read', 'b'),
      done('b', 'read'),
      assistant('Thinking.\n\n@shell(c): {"command": "x"}'),
      done('c', 'shell'),
    ];
    expect(segmentToolRuns(log, all(log)).map((s) => s.type)).toEqual([
      'unit',
      'unit',
      'message',
      'message',
    ]);
  });

  it('keeps a unit with an unpaired result out of the run', () => {
    const log = [
      user,
      call('shell', 'a'),
      done('a', 'shell'),
      call('shell', 'b'),
      result('legacy, nothing to pair on'),
    ];
    expect(segmentToolRuns(log, all(log)).map((s) => s.type)).toEqual([
      'unit',
      'message',
      'message',
    ]);
  });

  it('pairs each multi-call row by call_id even when results arrive out of order', () => {
    const log = [
      user,
      assistant('@shell(a): {"command":"echo FIRST"}\n\n@shell(b): {"command":"echo SECOND"}'),
      done('b', 'shell', { content: 'SECOND', metadata: { tool: 'shell', tool_status: 'failed' } }),
      done('a', 'shell', { content: 'FIRST' }),
    ];
    const [run] = segmentToolRuns(log, all(log));
    expect(run.type).toBe('run');
    if (run.type !== 'run') throw new Error('Expected a tool run');
    expect(run.units[0].entries).toEqual([
      expect.objectContaining({
        summary: 'echo SECOND',
        resultIndex: 2,
        failed: true,
        call: expect.objectContaining({ kwargs: { command: 'echo SECOND' } }),
      }),
      expect.objectContaining({
        summary: 'echo FIRST',
        resultIndex: 3,
        failed: false,
        call: expect.objectContaining({ kwargs: { command: 'echo FIRST' } }),
      }),
    ]);
  });

  it('does not fold a call that emits a second tagged result', () => {
    // `a` produces its output plus an edit notice (both tagged tool_call 0), then
    // `b` produces its own output (tool_call 1). Pairing the notice with `b` by
    // position would show a row naming `a` but previewing `b`, and leave `b`'s
    // real output outside the unit — so nothing folds.
    const log = [
      user,
      assistant('@shell(a): {"command":"echo A"}\n\n@shell(b): {"command":"echo B"}'),
      done('a', 'shell', { content: 'A', metadata: { tool: 'shell', tool_call: 0 } }),
      result('(content was edited by user)', { metadata: { tool: 'shell', tool_call: 0 } }),
      done('b', 'shell', { content: 'B', metadata: { tool: 'shell', tool_call: 1 } }),
    ];
    expect(segmentToolRuns(log, all(log)).map((s) => s.type)).toEqual([
      'message',
      'message',
      'message',
      'message',
    ]);
  });

  it('does not fold a call that emits a second tagged result when both calls share a summary', () => {
    // Both calls run `echo x`, so the summaries cannot tell them apart and the
    // notice would pass as `b`. Its repeated `tool_call` must be what decides.
    const log = [
      user,
      assistant('@shell(a): {"command":"echo x"}\n\n@shell(b): {"command":"echo x"}'),
      result('Ran command: `echo x`\n\n```stdout\nx\n```', {
        metadata: { tool: 'shell', tool_call: 0 },
      }),
      result('(content was edited by user)', { metadata: { tool: 'shell', tool_call: 0 } }),
      result('Ran command: `echo x`\n\n```stdout\nx\n```', {
        metadata: { tool: 'shell', tool_call: 1 },
      }),
    ];
    expect(segmentToolRuns(log, all(log)).map((s) => s.type)).toEqual([
      'message',
      'message',
      'message',
      'message',
    ]);
  });

  it('counts calls per message and flags a failure', () => {
    const log = [
      user,
      assistant('@shell(a): {"command": "1"}\n\n@shell(b): {"command": "2"}'),
      done('a', 'shell'),
      done('b', 'shell', { metadata: { tool: 'shell', tool_status: 'failed' } }),
      call('shell', 'c'),
      done('c', 'shell'),
    ];
    expect(segmentToolRuns(log, all(log))).toEqual([
      {
        type: 'run',
        tool: 'shell',
        indices: [1, 2, 3, 4, 5],
        calls: 3,
        failed: true,
        denied: false,
        units: [
          expect.objectContaining({ indices: [1, 2, 3], calls: 2 }),
          expect.objectContaining({ indices: [4, 5], calls: 1 }),
        ],
      },
    ]);
  });
});
