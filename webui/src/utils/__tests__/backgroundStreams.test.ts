import {
  conversations$,
  initConversation,
  setConnected,
  setConnectionStatus,
  setGenerating,
  setPendingTool,
} from '@/stores/conversations';
import { makeRoomForStream, showOnScreen } from '../backgroundStreams';

const closeEventStream = jest.fn();
const pauseEventStream = jest.fn();
const client = { closeEventStream, pauseEventStream };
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
    pauseEventStream.mockClear();
  });

  afterEach(async () => {
    // The module's state outlives a test: empty it through its own timer.
    conversations$.set(new Map());
    leave.splice(0).forEach((hide) => hide());
    await jest.advanceTimersByTimeAsync(10_000);
    jest.useRealTimers();
  });

  it('closes the stream of an idle chat that left the screen', async () => {
    const hide = show('a');
    await jest.advanceTimersByTimeAsync(60_000);
    expect(connected('a')).toBe(true);

    hide();
    leave.length = 0;
    await jest.advanceTimersByTimeAsync(5_000);
    expect(closeEventStream).toHaveBeenCalledTimes(1);
    expect(closeEventStream).toHaveBeenCalledWith('a');
    expect(connected('a')).toBe(false);
    expect(jest.getTimerCount()).toBe(0);
  });

  it('keeps a running chat connected, also between two steps, until it is done', async () => {
    const hide = show('a');
    setGenerating('a', true);
    hide();
    leave.length = 0;
    for (let step = 0; step < 5; step++) {
      await jest.advanceTimersByTimeAsync(5_000);
      setGenerating('a', false);
      await jest.advanceTimersByTimeAsync(1_500);
      setGenerating('a', true);
    }
    expect(connected('a')).toBe(true);

    setGenerating('a', false);
    await jest.advanceTimersByTimeAsync(5_000);
    expect(connected('a')).toBe(false);
  });

  it('keeps a chat connected while an approval waits', async () => {
    const hide = show('a');
    setPendingTool('a', 'tool', { tool: 'shell', args: [], content: 'ls' });
    hide();
    leave.length = 0;
    await jest.advanceTimersByTimeAsync(60_000);
    expect(connected('a')).toBe(true);
  });

  it('keeps a chat whose connection dropped during its turn', async () => {
    const hide = show('a');
    hide();
    leave.length = 0;
    setConnectionStatus('a', 'reconnecting');
    await jest.advanceTimersByTimeAsync(60_000);
    // Reconnecting gave up for now; api.ts retries it slowly.
    conversations$.get('a')!.disconnectedGenerationPrompt.set('prompt');
    setConnectionStatus('a', 'disconnected');
    await jest.advanceTimersByTimeAsync(60_000);
    expect(closeEventStream).not.toHaveBeenCalled();

    conversations$.get('a')!.disconnectedGenerationPrompt.set(undefined);
    setConnected('a', true);
    await jest.advanceTimersByTimeAsync(5_000);
    expect(closeEventStream).toHaveBeenCalledTimes(1);
  });

  it('keeps a chat that is still in another pane, or came back in time', async () => {
    const hideLeft = show('a');
    show('a');
    hideLeft();
    const hideB = show('b');
    hideB();
    await jest.advanceTimersByTimeAsync(1_500);
    show('b');
    leave.splice(leave.indexOf(hideLeft), 1);
    leave.splice(leave.indexOf(hideB), 1);
    await jest.advanceTimersByTimeAsync(60_000);
    expect(closeEventStream).not.toHaveBeenCalled();
  });

  it('keeps idle chats connected until the tabs together hold too many streams', async () => {
    // Another tab's streams, next to the locks this tab takes.
    let elsewhere = 1;
    const held = new Set<object>();
    const locks = {
      request: async (_name: string, _options: object, callback: () => Promise<void>) => {
        const lock = {};
        held.add(lock);
        await callback();
        held.delete(lock);
      },
      query: async () => ({
        held: Array.from({ length: held.size + elsewhere }, () => ({ name: 'gptme-event-stream' })),
      }),
    };
    Object.defineProperty(navigator, 'locks', { value: locks, configurable: true });
    try {
      show('a')();
      show('b')();
      show('c');
      leave.splice(0, 2);
      await jest.advanceTimersByTimeAsync(60_000);
      expect(closeEventStream).not.toHaveBeenCalled();

      elsewhere = 2;
      await jest.advanceTimersByTimeAsync(5_000);
      expect(closeEventStream.mock.calls).toEqual([['a']]);
      elsewhere = 5;
      await jest.advanceTimersByTimeAsync(5_000);
      expect(closeEventStream.mock.calls).toEqual([['a'], ['b']]);
      expect(connected('c')).toBe(true);
    } finally {
      Reflect.deleteProperty(navigator, 'locks');
    }
  });

  it('pauses the idle chat of a hidden tab, and starts over when the tab is shown', async () => {
    let hidden = true;
    const spy = jest.spyOn(document, 'hidden', 'get').mockImplementation(() => hidden);
    const toggle = (value: boolean) => {
      hidden = value;
      document.dispatchEvent(new Event('visibilitychange'));
    };
    try {
      show('a');
      setGenerating('a', true);
      toggle(true);
      await jest.advanceTimersByTimeAsync(60_000);
      expect(pauseEventStream).not.toHaveBeenCalled();

      setGenerating('a', false);
      await jest.advanceTimersByTimeAsync(60_000);
      expect(pauseEventStream.mock.calls).toEqual([['a']]);
      expect(jest.getTimerCount()).toBe(0);

      toggle(false);
      await jest.advanceTimersByTimeAsync(60_000);
      toggle(true);
      await jest.advanceTimersByTimeAsync(1_500);
      expect(pauseEventStream).toHaveBeenCalledTimes(1);
      await jest.advanceTimersByTimeAsync(5_000);
      expect(pauseEventStream).toHaveBeenCalledTimes(2);
      expect(closeEventStream).not.toHaveBeenCalled();
    } finally {
      spy.mockRestore();
    }
  });

  it('closes the oldest busy background chat over the limit, never one on screen', async () => {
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
