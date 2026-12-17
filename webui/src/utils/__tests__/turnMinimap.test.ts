import type { Message } from '@/types/conversation';
import { deriveTurnTicks, previewText, turnPreview } from '../turnMinimap';

const msg = (role: Message['role'], content: string): Message => ({ role, content });

describe('deriveTurnTicks', () => {
  const log = [
    msg('system', 'sys'),
    msg('user', 'q1'),
    msg('assistant', 'a1 '.repeat(5000)),
    msg('system', 'tool result'),
    msg('assistant', 'progress'),
    msg('user', 'q2'),
  ];
  const isUser = (i: number) => log[i]?.role === 'user';

  it('emits one tick per user row, never for replies, tools or progress', () => {
    expect(deriveTurnTicks([0, 1, 2, 3, 4, 5], isUser)).toEqual([
      { virtualIndex: 1, logIndex: 1 },
      { virtualIndex: 5, logIndex: 5 },
    ]);
  });

  it('maps ticks to virtual rows when rows skip log entries', () => {
    expect(deriveTurnTicks([1, 2, 5], isUser)).toEqual([
      { virtualIndex: 0, logIndex: 1 },
      { virtualIndex: 2, logIndex: 5 },
    ]);
  });

  it('handles zero and one user turns', () => {
    expect(deriveTurnTicks([], isUser)).toEqual([]);
    expect(deriveTurnTicks([0, 1, 2], isUser)).toHaveLength(1);
  });
});

describe('previewText', () => {
  it('drops thinking and code, collapses whitespace', () => {
    expect(previewText('<think>hmm</think>Hello\n\n```py\nx=1\n```\n  world')).toBe('Hello world');
  });

  it('drops an unterminated thinking block (still streaming)', () => {
    expect(previewText('Answer <thinking>partial')).toBe('Answer');
  });

  it('drops tilde-fenced code', () => {
    expect(previewText('Before\n~~~python\nx = 1\n~~~\nAfter')).toBe('Before After');
  });

  it('drops nested fences without hiding the prose after them', () => {
    // A tagged opener inside an outer block is literal; the outer bare closer ends it.
    expect(previewText('Intro\n````md\n```py\nx=1\n```\n````\nOutro')).toBe('Intro Outro');
  });

  it('does not swallow prose after an unterminated fence in thinking', () => {
    expect(previewText('Hi <thinking>```py\nx=1')).toBe('Hi');
  });

  it('truncates long text with an ellipsis', () => {
    const out = previewText('word '.repeat(200), 20);
    expect(out.length).toBeLessThanOrEqual(20);
    expect(out.endsWith('…')).toBe(true);
  });
});

describe('turnPreview', () => {
  it('joins a merged user run and takes the first assistant text after it', () => {
    const log = [
      msg('user', 'part one'),
      msg('user', 'part two'),
      msg('assistant', '<think>plan</think>'),
      msg('system', 'tool output'),
      msg('assistant', 'The answer.'),
      msg('user', 'next'),
    ];
    expect(turnPreview(log, [0, 1])).toEqual({
      user: 'part one part two',
      reply: 'The answer.',
    });
  });

  it('has no reply when the next user message comes first', () => {
    const log = [msg('user', 'q1'), msg('system', 'x'), msg('user', 'q2'), msg('assistant', 'a2')];
    expect(turnPreview(log, [0])).toEqual({ user: 'q1' });
  });

  it('has no reply for the last turn before the answer arrives', () => {
    expect(turnPreview([msg('user', 'q')], [0])).toEqual({ user: 'q' });
  });

  it('tolerates a non-string payload instead of crashing the render', () => {
    const malformed = { role: 'user', content: { text: 'not a string' } } as unknown as Message;
    expect(turnPreview([malformed], [0])).toEqual({ user: '' });
  });

  it('strips each message of a merged run on its own', () => {
    const log = [msg('user', 'this fails:\n```python\nimport foo'), msg('user', 'why?')];
    expect(turnPreview(log, [0, 1]).user).toBe('this fails: why?');
  });

  it('labels a code-only message instead of calling it empty', () => {
    const log = [msg('user', '```py\nraise ValueError()\n```')];
    expect(turnPreview(log, [0]).user).toBe('(code)');
  });

  it('skips hidden replies unless hidden messages are shown', () => {
    const log = [
      msg('user', 'q'),
      { ...msg('assistant', 'Hidden draft'), hide: true },
      msg('assistant', 'Final answer'),
    ];
    expect(turnPreview(log, [0])).toEqual({ user: 'q', reply: 'Final answer' });
    expect(turnPreview(log, [0], true)).toEqual({ user: 'q', reply: 'Hidden draft' });
  });
});
