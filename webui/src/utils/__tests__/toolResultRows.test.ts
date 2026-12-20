import type { Message } from '@/types/conversation';
import { describeToolResult } from '../toolResultRows';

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

  it('keeps unpaired results as they are', () => {
    const native = assistant('@shell(call_a): {"command": "ls"}');
    // Legacy result: no call_id or tool metadata to pair on.
    expect(describeToolResult([user, native, result('Ran command: ls')], 2)).toBeNull();
    // A call_id that matches no call in the preceding assistant message.
    expect(describeToolResult([user, native, result('x', { call_id: 'call_zzz' })], 2)).toBeNull();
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

  it('counts output lines of the first fenced block, or of the whole result', () => {
    const call = assistant('@shell(call_a): {"command": "x"}');
    const fenced = result('Ran command: x\n\n```stdout\n\n```', { call_id: 'call_a' });
    expect(describeToolResult([user, call, fenced], 2)?.lines).toBe(0);
    const bare = result('one\ntwo\n', { call_id: 'call_a' });
    expect(describeToolResult([user, call, bare], 2)?.lines).toBe(2);
  });
});
