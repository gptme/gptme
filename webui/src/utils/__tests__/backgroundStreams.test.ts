import {
  conversations$,
  initConversation,
  setConnected,
  setGenerating,
  setPendingTool,
} from '@/stores/conversations';
import { makeRoomForStream, showOnScreen } from '../backgroundStreams';

const closeEventStream = jest.fn();
const client = { closeEventStream };
const leave: (() => void)[] = [];

function show(id: string) {
  if (!conversations$.get(id)?.peek()) initConversation(id);
  setConnected(id, true);
  const hide = showOnScreen(id, client);
  leave.push(hide);
  return hide;
}
const connected = (id: string) => conversations$.get(id)!.isConnected.peek();

describe('backgroundStreams', () => {
  beforeEach(() => {
    jest.useFakeTimers();
    conversations$.set(new Map());
    closeEventStream.mockClear();
  });

  afterEach(() => {
    // The module's state outlives a test: empty it through its own timer.
    conversations$.set(new Map());
    leave.splice(0).forEach((hide) => hide());
    jest.advanceTimersByTime(10_000);
    jest.useRealTimers();
  });

  it('closes the stream of an idle chat that left the screen', () => {
    const hide = show('a');
    jest.advanceTimersByTime(60_000);
    expect(connected('a')).toBe(true);

    hide();
    leave.length = 0;
    jest.advanceTimersByTime(5_000);
    expect(closeEventStream).toHaveBeenCalledTimes(1);
    expect(closeEventStream).toHaveBeenCalledWith('a');
    expect(connected('a')).toBe(false);
    expect(jest.getTimerCount()).toBe(0);
  });

  it('keeps a running chat connected, also between two steps, until it is done', () => {
    const hide = show('a');
    setGenerating('a', true);
    hide();
    leave.length = 0;
    for (let step = 0; step < 5; step++) {
      jest.advanceTimersByTime(5_000);
      setGenerating('a', false);
      jest.advanceTimersByTime(1_500);
      setGenerating('a', true);
    }
    expect(connected('a')).toBe(true);

    setGenerating('a', false);
    jest.advanceTimersByTime(5_000);
    expect(connected('a')).toBe(false);
  });

  it('keeps a chat connected while an approval waits', () => {
    const hide = show('a');
    setPendingTool('a', 'tool', { tool: 'shell', args: [], content: 'ls' });
    hide();
    leave.length = 0;
    jest.advanceTimersByTime(60_000);
    expect(connected('a')).toBe(true);
  });

  it('keeps a chat that is still in another pane, or came back in time', () => {
    const hideLeft = show('a');
    show('a');
    hideLeft();
    const hideB = show('b');
    hideB();
    jest.advanceTimersByTime(1_500);
    show('b');
    leave.splice(leave.indexOf(hideLeft), 1);
    leave.splice(leave.indexOf(hideB), 1);
    jest.advanceTimersByTime(60_000);
    expect(closeEventStream).not.toHaveBeenCalled();
  });

  it('closes the oldest busy background chat over the limit, never one on screen', () => {
    for (const id of ['shown', 'old', 'new']) {
      const hide = show(id);
      setGenerating(id, true);
      if (id === 'shown') continue;
      hide();
      leave.pop();
    }
    makeRoomForStream();
    expect(closeEventStream.mock.calls).toEqual([['old']]);
    expect(connected('shown')).toBe(true);
    expect(connected('new')).toBe(true);
  });
});
