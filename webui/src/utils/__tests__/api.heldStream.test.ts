import { ApiClient } from '../api';

class MockEventSource {
  static instances: MockEventSource[] = [];
  onmessage: ((event: { data: string }) => void) | null = null;
  close = jest.fn();

  constructor() {
    MockEventSource.instances.push(this);
  }

  emitMessage(data: unknown) {
    this.onmessage?.({ data: JSON.stringify(data) });
  }
}

const createSseCallbacks = () => ({
  onMessageStart: jest.fn(),
  onToken: jest.fn(),
  onMessageComplete: jest.fn(),
  onMessageAdded: jest.fn(),
  onToolPending: jest.fn(),
  onToolExecuting: jest.fn(),
  onInterrupted: jest.fn(),
  onError: jest.fn(),
  onConnectionState: jest.fn(),
});

describe('a stream whose greeting never comes', () => {
  const originalFetch = global.fetch;
  const originalEventSource = global.EventSource;

  beforeEach(() => {
    jest.useFakeTimers();
    MockEventSource.instances = [];
    global.EventSource = MockEventSource as unknown as typeof EventSource;
  });

  afterEach(() => {
    jest.useRealTimers();
    global.fetch = originalFetch;
    global.EventSource = originalEventSource;
  });

  const held = expect.stringContaining('A proxy in front of the server');
  const settle = async () => {
    for (let i = 0; i < 10; i++) await Promise.resolve();
  };
  const setup = async (answer: () => Promise<unknown>) => {
    global.fetch = jest.fn().mockImplementation(answer);
    const client = new ApiClient('http://127.0.0.1:5700');
    const callbacks = createSseCallbacks();
    await client.subscribeToEvents('conv-1', callbacks);
    return { client, callbacks };
  };
  const wait = async (ms: number) => {
    jest.advanceTimersByTime(ms);
    await settle();
  };
  const answers = async () => ({ ok: true, status: 200, json: async () => ({}) });

  it('names a proxy as the cause when a normal request is answered', async () => {
    const { client, callbacks } = await setup(answers);
    await wait(5000); // Once can be a slow server.
    expect(callbacks.onConnectionState).not.toHaveBeenCalledWith(
      expect.objectContaining({ message: held })
    );
    await wait(10_000);
    expect(callbacks.onConnectionState).toHaveBeenLastCalledWith(
      expect.objectContaining({ status: 'reconnecting', attempt: 2, message: held })
    );
    for (const seconds of [15, 20, 25, 30]) await wait(seconds * 1000);
    expect(callbacks.onConnectionState).toHaveBeenLastCalledWith({
      status: 'disconnected',
      message: held,
    });
    client.dispose();
  });

  it('gives that cause with a message that could not be answered', async () => {
    const { client } = await setup(answers);
    client.setConnected(true);
    const step = client.step('conv-1').catch((error: Error) => error);
    for (let i = 0; i < 160; i++) await wait(100);
    expect(await step).toMatchObject({ message: held });
    client.dispose();
  });

  it('does not blame a proxy when the server answers nothing', async () => {
    const { client, callbacks } = await setup(() => Promise.reject(new TypeError('failed')));
    for (const seconds of [5, 10, 15, 20, 25, 30]) await wait(seconds * 1000);
    expect(callbacks.onConnectionState).toHaveBeenLastCalledWith({
      status: 'disconnected',
      message: 'Timed out waiting for event stream session',
    });
    client.dispose();
  });

  it('stops blaming a proxy when a previously answering server stops answering', async () => {
    const { client, callbacks } = await setup(answers);
    await wait(5000);
    await wait(10_000);
    expect(callbacks.onConnectionState).toHaveBeenLastCalledWith(
      expect.objectContaining({ message: held })
    );

    (global.fetch as jest.Mock).mockRejectedValue(new TypeError('failed'));
    await wait(15_000);
    expect(callbacks.onConnectionState).toHaveBeenLastCalledWith({
      status: 'reconnecting',
      attempt: 3,
      maxAttempts: 5,
      retryInMs: 0,
    });
    client.dispose();
  });

  it('does not retry a timed-out probe and blame a proxy on a late answer', async () => {
    const { client, callbacks } = await setup(answers);
    const fetch = global.fetch as jest.Mock;
    fetch.mockImplementationOnce(
      (_url: string, { signal }: RequestInit) =>
        new Promise((_resolve, reject) => {
          signal!.addEventListener('abort', () => reject(signal!.reason));
        })
    );
    await wait(5000); // First silent stream: start the normal-request probe.
    expect(fetch).toHaveBeenCalledTimes(1);
    await wait(3000); // The probe's own deadline, not another stream timeout.
    await wait(500); // Previously started a retry that would answer successfully.
    expect(fetch).toHaveBeenCalledTimes(1);
    expect(callbacks.onConnectionState).not.toHaveBeenCalledWith(
      expect.objectContaining({ message: held })
    );

    // A later stream timeout may make its own fresh, promptly answered probe.
    await wait(6500);
    expect(fetch).toHaveBeenCalledTimes(2);
    expect(callbacks.onConnectionState).toHaveBeenLastCalledWith(
      expect.objectContaining({ status: 'reconnecting', attempt: 2, message: held })
    );
    client.dispose();
  });

  it.each(['pause', 'replace'])(
    'discards a diagnostic answer after %s of its subscription',
    async (action) => {
      let answer!: (value: unknown) => void;
      const { client, callbacks } = await setup(() => new Promise((resolve) => (answer = resolve)));
      await wait(5000);
      const replacement = createSseCallbacks();
      if (action === 'pause') client.pauseEventStream('conv-1');
      else await client.subscribeToEvents('conv-1', replacement);
      callbacks.onConnectionState.mockClear();
      replacement.onConnectionState.mockClear();
      answer(await answers());
      await settle();
      expect(callbacks.onConnectionState).not.toHaveBeenCalled();
      expect(replacement.onConnectionState).not.toHaveBeenCalled();
      client.dispose();
    }
  );

  it('does not blame a proxy once the greeting came while it asked', async () => {
    let answer!: (value: unknown) => void;
    const { client, callbacks } = await setup(() => new Promise((r) => (answer = r)));
    await wait(5000);
    MockEventSource.instances.at(-1)!.emitMessage({ type: 'connected', session_id: 's' });
    answer(await answers());
    await settle();
    expect(callbacks.onConnectionState).toHaveBeenLastCalledWith({ status: 'connected' });
    client.dispose();
  });
});
