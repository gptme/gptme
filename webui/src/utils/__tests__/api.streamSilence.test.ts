import { ApiClient } from '../api';

class MockEventSource {
  static instances: MockEventSource[] = [];
  onmessage: ((event: { data: string }) => void) | null = null;
  onerror: (() => void) | null = null;
  close = jest.fn();

  constructor(public url: string) {
    MockEventSource.instances.push(this);
  }

  emit(data: unknown) {
    this.onmessage?.({ data: JSON.stringify(data) });
  }
}

describe('ApiClient silent event stream', () => {
  const originalEventSource = global.EventSource;
  const originalCrypto = global.crypto;

  beforeEach(() => {
    jest.useFakeTimers();
    jest.spyOn(console, 'log').mockImplementation(() => {});
    jest.spyOn(console, 'warn').mockImplementation(() => {});
    jest.spyOn(console, 'error').mockImplementation(() => {});
    MockEventSource.instances = [];
    Object.defineProperty(global, 'EventSource', { value: MockEventSource, configurable: true });
    Object.defineProperty(global, 'crypto', {
      value: { randomUUID: () => 'test-uuid' },
      configurable: true,
    });
  });

  afterEach(() => {
    jest.useRealTimers();
    Object.defineProperty(global, 'EventSource', {
      value: originalEventSource,
      configurable: true,
    });
    Object.defineProperty(global, 'crypto', { value: originalCrypto, configurable: true });
    jest.restoreAllMocks();
  });

  const subscribe = async () => {
    const client = new ApiClient('http://127.0.0.1:5700');
    const callbacks = new Proxy({} as Record<string, jest.Mock>, {
      get: (target, key: string) => (target[key] ??= jest.fn()),
    });
    await client.subscribeToEvents('conv-1', callbacks as never);
    MockEventSource.instances[0].emit({
      type: 'connected',
      session_id: 'session-1',
      event_cursor: 'session-1:3',
    });
    return client;
  };

  it('stays connected while pings arrive, then resumes after they stop', async () => {
    await subscribe();
    for (let i = 0; i < 5; i++) {
      await jest.advanceTimersByTimeAsync(15_000);
      MockEventSource.instances[0].emit({ type: 'ping' });
    }
    expect(MockEventSource.instances).toHaveLength(1);

    await jest.advanceTimersByTimeAsync(50_000);
    expect(MockEventSource.instances[0].close).toHaveBeenCalled();
    expect(MockEventSource.instances).toHaveLength(2);
    expect(MockEventSource.instances[1].url).toContain('cursor=session-1%3A3');
  });

  it.each(['sendMessage', 'step', 'steerConversation'] as const)(
    'gives up a %s that hangs on the dead connection, but not a slow one',
    async (request) => {
      const originalFetch = global.fetch;
      global.fetch = jest.fn(
        (_url: string, init?: RequestInit) =>
          new Promise((_, reject) => {
            init?.signal?.addEventListener('abort', () => reject(init.signal!.reason));
          })
      ) as never;
      try {
        const client = await subscribe();
        client.setConnected(true);
        const settled = jest.fn();
        const sending =
          request === 'step'
            ? client.step('conv-1')
            : request === 'steerConversation'
              ? client.steerConversation('conv-1', 'hi')
              : client.sendMessage('conv-1', { role: 'user', content: 'hi' });
        sending.then(() => settled('done'), settled);
        for (let i = 0; i < 8; i++) {
          await jest.advanceTimersByTimeAsync(15_000);
          MockEventSource.instances[0].emit({ type: 'ping' });
        }
        expect(settled).not.toHaveBeenCalled();
        await jest.advanceTimersByTimeAsync(45_000);
        expect(settled).toHaveBeenCalledWith(
          expect.objectContaining({ name: 'ApiClientError', message: 'The connection was lost' })
        );

        // The next message must not inherit the given-up request's abort.
        client.sendMessage('conv-1', { role: 'user', content: 'again' }).catch(() => {});
        const [, init] = jest.mocked(global.fetch).mock.lastCall!;
        expect(init!.body).toContain('again');
        expect(init!.signal!.aborted).toBe(false);
      } finally {
        global.fetch = originalFetch;
      }
    }
  );

  it.each([
    [true, false],
    [false, false],
    [false, true],
  ])(
    'gives up a message sent while the stream was down once it is back (answered: %s, sent after the new stream was created: %s)',
    async (answered, afterCreated) => {
      const originalFetch = global.fetch;
      let signal: AbortSignal | undefined;
      let answer: (response: unknown) => void = () => {};
      global.fetch = jest.fn(
        (_url: string, init?: RequestInit) =>
          new Promise((resolve, reject) => {
            answer = resolve;
            signal = init?.signal ?? undefined;
            signal?.addEventListener('abort', () => reject(signal!.reason));
          })
      ) as never;
      try {
        const client = await subscribe();
        client.setConnected(true);
        MockEventSource.instances[0].onerror!();
        const settled = jest.fn();
        const send = () =>
          client
            .sendMessage('conv-1', { role: 'user', content: 'hi' })
            .then(() => settled('done'), settled);
        if (!afterCreated) send();
        await jest.advanceTimersByTimeAsync(2_000);
        expect(MockEventSource.instances).toHaveLength(2);
        if (afterCreated) send();
        const stream = MockEventSource.instances[1];
        stream.emit({ type: 'connected', session_id: 'session-1', event_cursor: 'session-1:3' });
        await jest.advanceTimersByTimeAsync(5_000);
        expect(settled).not.toHaveBeenCalled();
        if (answered) {
          answer({
            ok: true,
            status: 200,
            headers: new Headers({ 'content-type': 'application/json' }),
            json: async () => ({ status: 'ok' }),
            text: async () => '{"status":"ok"}',
          });
        }
        await jest.advanceTimersByTimeAsync(6_000);
        expect(settled).toHaveBeenCalledWith(
          answered ? 'done' : expect.objectContaining({ message: 'The connection was lost' })
        );
        expect(signal!.aborted).toBe(!answered);
      } finally {
        global.fetch = originalFetch;
      }
    }
  );

  it('tries again when a reconnect hangs on a dead connection', async () => {
    await subscribe();
    MockEventSource.instances[0].onerror!();
    await jest.advanceTimersByTimeAsync(1_500);
    expect(MockEventSource.instances).toHaveLength(2); // never answers, and reports no error
    await jest.advanceTimersByTimeAsync(10_000);
    expect(MockEventSource.instances[1].close).toHaveBeenCalled();
    expect(MockEventSource.instances).toHaveLength(3);
    expect(MockEventSource.instances[2].url).toContain('cursor=session-1%3A3');
  });

  it('does not reopen a stream the app closed', async () => {
    const client = await subscribe();
    client.closeEventStream('conv-1');
    await jest.advanceTimersByTimeAsync(120_000);
    expect(MockEventSource.instances).toHaveLength(1);
  });
});
