import { ApiClient } from '../api';

class MockEventSource {
  static instances: MockEventSource[] = [];
  onmessage: ((event: { data: string }) => void) | null = null;
  close = jest.fn();
  constructor(public url: string) {
    MockEventSource.instances.push(this);
  }
}

describe('pauseEventStream', () => {
  const originalEventSource = global.EventSource;

  beforeEach(() => {
    jest.useFakeTimers();
    Object.defineProperty(global, 'EventSource', { value: MockEventSource, configurable: true });
  });

  afterEach(() => {
    jest.useRealTimers();
    Object.defineProperty(global, 'EventSource', {
      value: originalEventSource,
      configurable: true,
    });
  });

  it('closes the stream and resumes from its cursor when the page is shown again', async () => {
    const client = new ApiClient('http://127.0.0.1:5700');
    const callbacks = {} as Parameters<ApiClient['subscribeToEvents']>[1];
    await client.subscribeToEvents('conv-1', callbacks);
    const [first] = MockEventSource.instances;
    const connected = { type: 'connected', session_id: 's', event_cursor: 's:3' };
    first.onmessage?.({ data: JSON.stringify(connected) });

    client.pauseEventStream('conv-1');
    expect(first.close).toHaveBeenCalled();
    await jest.advanceTimersByTimeAsync(600_000);
    expect(MockEventSource.instances).toHaveLength(1);

    document.dispatchEvent(new Event('visibilitychange'));
    await jest.advanceTimersByTimeAsync(0);
    expect(MockEventSource.instances).toHaveLength(2);
    expect(new URL(MockEventSource.instances[1].url).searchParams.get('cursor')).toBe('s:3');
    client.closeEventStream('conv-1');
  });
});
