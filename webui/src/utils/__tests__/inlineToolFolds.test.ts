import type { Message } from '@/types/conversation';
import { buildInlineToolFolds, resolveToolFolds } from '../inlineToolFolds';

const user: Message = { role: 'user', content: 'go' };
const assistant = (content: string): Message => ({ role: 'assistant', content });
const call = (tool: string, id: string, arg = 'x') =>
  assistant(`@${tool}(${id}): {"command": "${arg}"}`);
const done = (id: string, tool: string, extra: Partial<Message> = {}): Message => ({
  role: 'system',
  content: 'out',
  call_id: id,
  metadata: { tool },
  ...extra,
});
const members = (log: Message[]) => log.map((_, i) => i).slice(1);
const none = new Map<string, boolean>();

describe('inline tool folds', () => {
  const log = [
    user,
    call('shell', 'a', 'echo a'), // 1-2: run of two shell calls
    done('a', 'shell'),
    call('shell', 'b', 'echo b'), // 3-4
    done('b', 'shell'),
    assistant('Some prose.'), // 5: stays in place and breaks the run
    call('read', 'c', 'f.txt'), // 6-7: a lone failed call
    done('c', 'read', { metadata: { tool: 'read', tool_status: 'failed' } }),
    { role: 'system', content: 'unpaired output' } as Message, // 8: nothing pairs with it
  ];
  const folds = buildInlineToolFolds(log, [members(log)], 0);

  it('emits a run before its units and a lone call as one unit', () => {
    expect(folds.map((f) => [f.kind, f.key, f.indices])).toEqual([
      ['run', 'run:1', [1, 2, 3, 4]],
      ['unit', 'unit:1', [1, 2]],
      ['unit', 'unit:3', [3, 4]],
      ['unit', 'unit:6', [6, 7]],
    ]);
    expect(folds[0]).toMatchObject({ tool: 'shell', calls: 2, summary: 'echo a' });
  });

  it('keys by absolute index so a window shift keeps the reader’s choice', () => {
    expect(buildInlineToolFolds(log, [members(log)], 40)[0].key).toBe('run:41');
  });

  it('folds closed: one row at the start, the rest dropped, failed calls open', () => {
    const view = resolveToolFolds(folds, none);
    expect([...view.dropped].sort()).toEqual([2, 3, 4]);
    // The run is closed, so its first unit has no row of its own at the same start.
    expect(view.rowsAt.get(1)?.map((f) => f.kind)).toEqual(['run']);
    expect(view.replaced.has(1)).toBe(true);
    // The failed call is open: its messages stay, with a row above them.
    expect(view.rowsAt.get(6)?.map((f) => f.key)).toEqual(['unit:6']);
    expect(view.replaced.has(6)).toBe(false);
    // A unit's row names its call, so its results render in full, never behind a second row.
    expect([...view.unitResults].sort()).toEqual([2, 4, 7]);
    // Prose and the unpaired result are never folded away.
    expect(view.dropped.has(5)).toBe(false);
    expect(view.dropped.has(8)).toBe(false);
  });

  it('opening the run reveals one closed row per call', () => {
    const view = resolveToolFolds(folds, new Map([['run:1', true]]));
    expect(view.rowsAt.get(1)?.map((f) => f.key)).toEqual(['run:1', 'unit:1']);
    expect(view.replaced.has(1)).toBe(true); // the first unit is still closed
    expect(view.rowsAt.get(3)?.map((f) => f.key)).toEqual(['unit:3']);
    expect([...view.dropped].sort()).toEqual([2, 4]);
  });

  it('lets the reader close a failed call and open a completed one', () => {
    const choice = new Map([
      ['unit:6', false],
      ['run:1', true],
      ['unit:1', true],
    ]);
    const view = resolveToolFolds(folds, choice);
    expect(view.open.get('unit:6')).toBe(false);
    expect(view.dropped.has(7)).toBe(true);
    expect(view.dropped.has(2)).toBe(false);
    expect(view.replaced.has(1)).toBe(false);
    expect(view.rowsAt.get(1)?.map((f) => f.key)).toEqual(['run:1', 'unit:1']);
  });

  it('folds nothing for a call that has no paired result yet', () => {
    const pending = [user, call('shell', 'a')];
    expect(buildInlineToolFolds(pending, [members(pending)], 0)).toEqual([]);
  });

  it('keeps a run open when it forms around a call the reader has open', () => {
    const lone = log.slice(0, 3);
    const two = log.slice(0, 5);
    const choice = new Map([['unit:1', true]]);
    // One call: the unit is open and there is no run.
    const [loneUnit] = buildInlineToolFolds(lone, [members(lone)], 0);
    expect(resolveToolFolds([loneUnit], choice).open.get('unit:1')).toBe(true);
    // A second call joins: the new run must not fold the open call away.
    const view = resolveToolFolds(buildInlineToolFolds(two, [members(two)], 0), choice);
    expect(view.open.get('run:1')).toBe(true);
    expect(view.dropped.size).toBe(1); // only the second call's closed unit hides its result
    expect(view.replaced.has(1)).toBe(false);
  });

  it('skips a fold that covers a fork point, so its branch switch keeps rendering', () => {
    const atResult = buildInlineToolFolds(log, [members(log)], 0, (i) => i === 2);
    // The fork sits on the first call's result: that unit and the run are not folded.
    expect(atResult.map((f) => f.key)).toEqual(['unit:3', 'unit:6']);
    expect(buildInlineToolFolds(log, [members(log)], 0, () => true)).toEqual([]);
  });
});
