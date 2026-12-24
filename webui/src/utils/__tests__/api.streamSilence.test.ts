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

  it('does not reopen a stream the app closed', async () => {
    const client = await subscribe();
    client.closeEventStream('conv-1');
    await jest.advanceTimersByTimeAsync(120_000);
    expect(MockEventSource.instances).toHaveLength(1);
  });
});
