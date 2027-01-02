import { observable } from '@legendapp/state';
import { act, renderHook, waitFor } from '@testing-library/react';
import { useApi } from '@/contexts/ApiContext';
import { conversations$, initConversation, setCurrentBranch } from '@/stores/conversations';
import { useConversation } from '@/hooks/useConversation';
import type { GenerationRetry, Message } from '@/types/conversation';
import { ApiClientError } from '@/utils/api';

jest.mock('@/contexts/ApiContext', () => ({ useApi: jest.fn() }));
jest.mock('@/stores/serverClients', () => ({ getClientForServer: jest.fn(() => null) }));

const mockToast = jest.fn();
jest.mock('@/components/ui/use-toast', () => ({ useToast: () => ({ toast: mockToast }) }));
jest.mock('@/utils/audio', () => ({ playChime: jest.fn().mockResolvedValue(undefined) }));
jest.mock('@/utils/notifications', () => ({
  notifyGenerationComplete: jest.fn().mockResolvedValue(undefined),
  notifyToolConfirmation: jest.fn().mockResolvedValue(undefined),
}));

const m = (role: Message['role'], content: string, ts: string): Message => ({
  role,
  content,
  timestamp: ts,
});

interface StreamCallbacks {
  onMessageStart: () => void;
  onToken: (token: string) => void;
  onMessageComplete: (message: Message) => void;
  onStepComplete: () => void;
  onMessageAdded: (message: Message) => void;
  onGenerationRetry: (info: GenerationRetry) => void;
  onInterrupted: (message?: Message) => void;
  onError: (error: string) => void;
  onConversationDeleted: () => void;
}

// gptme/gptme#6800: live writers target data.log, i.e. whichever branch is
// shown. Leaving main mid-stream froze the in-flight row in the main snapshot
// and sent the rest of the stream to the backup branch's view.
describe('live events while switching branches (gptme#6800)', () => {
  const A = m('user', 'A: prompt', '2026-01-01T00:00:00Z');
  const B = m('assistant', 'B: main reply', '2026-01-01T00:00:02Z');
  const X = m('assistant', 'X: backup reply', '2026-01-01T00:00:01Z');

  let client: Record<string, jest.Mock>;

  beforeEach(() => {
    mockToast.mockClear();
    client = {
      subscribeToEvents: jest.fn().mockResolvedValue(undefined),
      getChatConfig: jest.fn().mockResolvedValue(null),
      getConversation: jest.fn(),
      closeEventStream: jest.fn(),
      retryConversationCreation: jest.fn(() => false),
      waitForConversationCreation: jest.fn().mockResolvedValue(undefined),
      resyncLogAfterReconnect: jest.fn().mockResolvedValue(undefined),
      reconcileLateUploadOrder: jest.fn().mockResolvedValue(undefined),
    };
    (useApi as jest.Mock).mockReturnValue({
      getClient: () => client,
      isConnected$: observable(true),
    });
    conversations$.set(new Map());
    initConversation('c1', {
      id: 'c1',
      name: 'c1',
      log: [A, B],
      logfile: 'c1',
      branches: { main: [A, B], backup: [A, X] },
      workspace: '.',
    });
  });

  const conv = () => conversations$.get('c1')!;
  const contents = () =>
    conv()
      .data.log.get()
      .map((x) => x.content);

  const render = async () => {
    const hook = renderHook(() => useConversation('c1'));
    await waitFor(() => expect(client.subscribeToEvents).toHaveBeenCalled());
    const events = client.subscribeToEvents.mock.calls[0][1] as StreamCallbacks;
    return { hook, events };
  };

  it('says that another device deleted the conversation and keeps the text on screen', async () => {
    const { events } = await render();
    act(() => events.onMessageStart());
    act(() => events.onConversationDeleted());
    expect(mockToast).toHaveBeenCalledWith(
      expect.objectContaining({ title: 'This conversation was deleted' })
    );
    expect(conv().isGenerating.get()).toBe(false);
    expect(contents()).toContain(A.content);
  });

  it('refuses to leave main mid-stream and keeps the whole reply in main', async () => {
    const { hook, events } = await render();
    act(() => {
      events.onMessageStart();
      events.onToken('Hel');
    });
    act(() => hook.result.current.switchBranch('backup'));
    expect(conv().currentBranch.get()).toBe('main');
    expect(mockToast).toHaveBeenCalledWith(
      expect.objectContaining({ title: 'Response in progress' })
    );
    act(() => {
      events.onToken('lo');
      events.onMessageComplete(m('assistant', 'Hello', '2026-01-01T00:00:05Z'));
      events.onStepComplete();
    });
    expect(contents()).toEqual([A.content, B.content, 'Hello']);
    expect(conv().data.branches.get()!.backup).toEqual([A, X]);

    // Once the turn settled, switching works again.
    mockToast.mockClear();
    act(() => hook.result.current.switchBranch('backup'));
    expect(conv().currentBranch.get()).toBe('backup');
    expect(mockToast).not.toHaveBeenCalled();
  });

  it('refuses to leave main while a sent prompt is still pending', async () => {
    const { hook } = await render();
    act(() => {
      conv().data.log.push({ ...m('user', 'pending', '2026-01-01T00:00:04Z'), _status: 'pending' });
    });
    act(() => hook.result.current.switchBranch('backup'));
    expect(conv().currentBranch.get()).toBe('main');

    // A settled failure is not in flight: the user may still look around.
    act(() => {
      conv().data.log[2]._status.set('failed');
    });
    act(() => hook.result.current.switchBranch('backup'));
    expect(conv().currentBranch.get()).toBe('backup');
  });

  it('a stream that starts while a backup branch is shown lands in main', async () => {
    const { hook, events } = await render();
    act(() => hook.result.current.switchBranch('backup'));
    expect(contents()).toEqual([A.content, X.content]);
    act(() => {
      events.onMessageStart();
      events.onToken('streamed');
    });
    expect(conv().currentBranch.get()).toBe('main');
    expect(contents()).toEqual([A.content, B.content, 'streamed']);
    expect(conv().data.branches.get()!.backup).toEqual([A, X]);
  });

  it('a message added while a backup branch is shown lands in main', async () => {
    const { hook, events } = await render();
    act(() => hook.result.current.switchBranch('backup'));
    // Same role and content as the backup's last row: must not be deduped
    // against the backup view.
    act(() => events.onMessageAdded({ ...X, timestamp: '2026-01-01T00:00:06Z' }));
    expect(conv().currentBranch.get()).toBe('main');
    expect(contents()).toEqual([A.content, B.content, X.content]);
    expect(conv().data.branches.get()!.backup).toEqual([A, X]);
  });

  it('a reply that settled before browsing survives a later live event', async () => {
    const { hook, events } = await render();
    act(() => {
      events.onMessageStart();
      events.onToken('Hello');
      events.onMessageComplete(m('assistant', 'Hello', '2026-01-01T00:00:05Z'));
      events.onStepComplete();
    });
    act(() => hook.result.current.switchBranch('backup'));
    act(() => events.onMessageAdded(m('user', 'from another tab', '2026-01-01T00:00:07Z')));
    expect(conv().currentBranch.get()).toBe('main');
    expect(contents()).toEqual([A.content, B.content, 'Hello', 'from another tab']);
  });

  it('shows the saved copy of a stopped reply', async () => {
    const { events } = await render();
    const saved = m('assistant', 'Look: [INTERRUPTED]', '2026-01-01T00:00:05Z');
    act(() => {
      events.onMessageStart();
      events.onToken('Look:\n```shell\nrm');
      events.onInterrupted(saved);
    });
    expect(contents()).toEqual([A.content, B.content, saved.content]);
    // The saved identity: a reload must not add the row a second time.
    expect(conv().data.log[2].timestamp.get()).toBe(saved.timestamp);
    act(() => events.onMessageAdded(saved));
    expect(contents()).toHaveLength(3);
  });

  it('brings back the text of a broken-off attempt when Stop ends the wait', async () => {
    const { events } = await render();
    const saved = m('assistant', 'Once upon [INTERRUPTED]', '2026-01-01T00:00:05Z');
    act(() => {
      events.onMessageStart();
      events.onToken('Once upon');
      events.onGenerationRetry({ attempt: 1, maxAttempts: 11, delay: 5, reason: 'broke off' });
    });
    expect(contents()).toEqual([A.content, B.content, '']);
    act(() => events.onInterrupted(saved));
    act(() => events.onMessageAdded(saved));
    expect(contents()).toEqual([A.content, B.content, saved.content]);
    expect(conv().generationRetry.get()).toBeNull();
  });

  it('an interrupt while a backup branch is shown marks main, not the backup row', async () => {
    const { hook, events } = await render();
    // A turn paused at a manual tool approval is not generating, so browsing is allowed.
    act(() => hook.result.current.switchBranch('backup'));
    expect(conv().currentBranch.get()).toBe('backup');
    act(() => events.onInterrupted());
    expect(conv().currentBranch.get()).toBe('main');
    expect(contents()).toEqual([A.content, `${B.content} [INTERRUPTED]`]);
    expect(conv().data.branches.get()!.backup).toEqual([A, X]);
  });

  it('a transport error on an idle conversation leaves the shown backup branch alone', async () => {
    const { hook, events } = await render();
    act(() => hook.result.current.switchBranch('backup'));
    act(() => events.onError('Connection lost'));
    expect(conv().currentBranch.get()).toBe('backup');
    expect(contents()).toEqual([A.content, X.content]);
  });

  it('refuses to leave main while a sent prompt awaits its step response', async () => {
    const { hook } = await render();
    client.sendMessage = jest.fn().mockResolvedValue(undefined);
    let resolveStep!: () => void;
    client.step = jest.fn(
      () =>
        new Promise<void>((resolve) => {
          resolveStep = resolve;
        })
    );
    let send!: Promise<void>;
    act(() => {
      send = hook.result.current.sendMessage({ message: 'hi' });
    });
    // The prompt is `sent` and `isGenerating` is still false: only the
    // outstanding step request shows a write is still in flight.
    await waitFor(() => expect(conv().pendingGenerationPrompt.get()).toBeDefined());
    expect(conv().data.log.get().at(-1)?._status).toBe('sent');
    expect(conv().isGenerating.get()).toBe(false);

    act(() => hook.result.current.switchBranch('backup'));
    expect(conv().currentBranch.get()).toBe('main');
    expect(mockToast).toHaveBeenCalledWith(
      expect.objectContaining({ title: 'Response in progress' })
    );

    await act(async () => {
      resolveStep();
      await send;
    });
  });

  it('a parked step that fails later marks main, not the shown backup', async () => {
    const { hook, events } = await render();
    const busy = () => new ApiClientError('busy', 409);
    const refused = () => new ApiClientError('payment required', 402);
    client.sendMessage = jest.fn().mockResolvedValue(undefined);
    client.step = jest
      .fn()
      .mockRejectedValueOnce(busy())
      .mockRejectedValueOnce(busy())
      .mockRejectedValueOnce(busy())
      .mockRejectedValueOnce(busy())
      .mockRejectedValueOnce(busy())
      .mockRejectedValueOnce(refused());
    jest.useFakeTimers();
    try {
      let send!: Promise<void>;
      act(() => {
        send = hook.result.current.sendMessage({ message: 'hi' });
      });
      // Burn the 409 retry window; the step is then parked until onStepComplete.
      await act(async () => {
        await jest.advanceTimersByTimeAsync(4000);
      });
      await act(async () => {
        await send;
      });
      expect(conv().pendingGenerationPrompt.get()).toBeUndefined();
      act(() => hook.result.current.switchBranch('backup'));
      expect(conv().currentBranch.get()).toBe('backup');

      await act(async () => {
        events.onStepComplete();
        await jest.advanceTimersByTimeAsync(0);
      });
      expect(conv().currentBranch.get()).toBe('main');
      expect(conv().data.log.get().at(-1)?._status).toBe('failed');
      expect(conv().data.log.get().at(-1)?._error).toBe('payment required');
      expect(conv().data.branches.get()!.backup).toEqual([A, X]);
    } finally {
      jest.useRealTimers();
    }
  });

  it('a step that fails after Stop and a backup switch marks main, not the shown backup', async () => {
    const { hook, events } = await render();
    client.sendMessage = jest.fn().mockResolvedValue(undefined);
    let rejectStep!: (error: Error) => void;
    client.step = jest.fn(
      () =>
        new Promise<void>((_resolve, reject) => {
          rejectStep = reject;
        })
    );
    let send!: Promise<void>;
    act(() => {
      send = hook.result.current.sendMessage({ message: 'hi' });
    });
    await waitFor(() => expect(conv().pendingGenerationPrompt.get()).toBeDefined());
    // Stop clears the live-write markers but does not abort the step request.
    act(() => events.onInterrupted());
    act(() => hook.result.current.switchBranch('backup'));
    expect(conv().currentBranch.get()).toBe('backup');

    await act(async () => {
      rejectStep(new ApiClientError('upstream exploded', 500));
      await send;
    });
    expect(conv().currentBranch.get()).toBe('main');
    expect(conv().data.log.get().at(-1)?._status).toBe('failed');
    expect(conv().data.log.get().at(-1)?._error).toBe('upstream exploded');
    expect(conv().data.branches.get()!.backup).toEqual([A, X]);
  });

  // The 409 backoff sleep and a parked step have no live-write marker, so the
  // user may browse a backup branch there. The Retry turn check must then read
  // main's log, not the backup's (which would throw "Conversation has moved on").
  describe('Retry of a saved prompt while a backup branch is browsed', () => {
    // The store mutates messages in place, so every test gets a fresh copy.
    const makeFailedPrompt = (): Message => ({
      ...m('user', 'retry me', '2026-01-01T00:00:08Z'),
      _status: 'failed',
      _retry: { persistence: 'saved', options: {} },
    });
    let U: Message;
    const busy = () => new ApiClientError('busy', 409);

    beforeEach(() => {
      U = makeFailedPrompt();
      initConversation('c1', {
        id: 'c1',
        name: 'c1',
        log: [A, B, U],
        logfile: 'c1',
        branches: { main: [A, B, U], backup: [A, X] },
        workspace: '.',
      });
    });

    it('retries the saved main prompt when Retry fires while a backup is shown', async () => {
      const { hook } = await render();
      client.step = jest.fn().mockResolvedValue(undefined);
      // A settled failure is not in flight, so browsing a backup is allowed.
      act(() => hook.result.current.switchBranch('backup'));
      expect(conv().currentBranch.get()).toBe('backup');

      await act(async () => {
        await hook.result.current.retryMessage(U);
      });
      expect(client.step).toHaveBeenCalledTimes(1);
      expect(conv().currentBranch.get()).toBe('main');
      expect(
        conv()
          .data.log.get()
          .find((x) => x.timestamp === U.timestamp)?._status
      ).toBe('sent');
      expect(conv().data.branches.get()!.backup).toEqual([A, X]);
    });

    it('retries after the 409 backoff instead of withholding the Retry', async () => {
      const { hook } = await render();
      client.step = jest.fn().mockRejectedValueOnce(busy()).mockResolvedValue(undefined);
      jest.useFakeTimers();
      try {
        let retry!: Promise<void>;
        act(() => {
          retry = hook.result.current.retryMessage(U);
        });
        await act(async () => {
          await jest.advanceTimersByTimeAsync(0);
        });
        expect(client.step).toHaveBeenCalledTimes(1);
        // Mid-backoff: nothing is in flight, so browsing is allowed.
        act(() => hook.result.current.switchBranch('backup'));
        expect(conv().currentBranch.get()).toBe('backup');

        await act(async () => {
          await jest.advanceTimersByTimeAsync(300);
          await retry;
        });
        expect(client.step).toHaveBeenCalledTimes(2);
        expect(conv().currentBranch.get()).toBe('main');
        expect(
          conv()
            .data.log.get()
            .find((x) => x.timestamp === U.timestamp)?._status
        ).toBe('sent');
        expect(mockToast).not.toHaveBeenCalledWith(
          expect.objectContaining({ title: 'Retry withheld' })
        );
      } finally {
        jest.useRealTimers();
      }
    });

    it('fires a parked Retry step from step_complete instead of withholding it', async () => {
      const { hook, events } = await render();
      client.step = jest.fn();
      for (let i = 0; i < 5; i++) client.step.mockRejectedValueOnce(busy());
      client.step.mockResolvedValue(undefined);
      jest.useFakeTimers();
      try {
        let retry!: Promise<void>;
        act(() => {
          retry = hook.result.current.retryMessage(U);
        });
        await act(async () => {
          await jest.advanceTimersByTimeAsync(4000);
          await retry;
        });
        expect(client.step).toHaveBeenCalledTimes(5);
        act(() => hook.result.current.switchBranch('backup'));
        expect(conv().currentBranch.get()).toBe('backup');

        await act(async () => {
          events.onStepComplete();
          await jest.advanceTimersByTimeAsync(0);
        });
        expect(client.step).toHaveBeenCalledTimes(6);
        expect(conv().currentBranch.get()).toBe('main');
        expect(mockToast).not.toHaveBeenCalledWith(
          expect.objectContaining({ title: 'Retry withheld' })
        );
      } finally {
        jest.useRealTimers();
      }
    });
  });

  it('switching back to main is always allowed while live writes are in flight', async () => {
    await render();
    setCurrentBranch('c1', 'backup');
    act(() => {
      conv().isGenerating.set(true);
    });
    setCurrentBranch('c1', 'main');
    expect(conv().currentBranch.get()).toBe('main');
    setCurrentBranch('c1', 'backup');
    expect(conv().currentBranch.get()).toBe('main');
  });
});
