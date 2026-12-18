// Mock modules that use import.meta (not available in jest)
jest.mock('@/utils/connectionConfig', () => ({
  getApiBaseUrl: jest.fn(() => 'http://127.0.0.1:5700'),
  CLOUD_BASE_URL: 'https://gptme.ai',
}));
jest.mock('@/stores/conversations', () => ({
  initConversation: jest.fn(),
  setGenerating: jest.fn(),
  setMaxTokens: jest.fn(),
  setTemperature: jest.fn(),
  setTopP: jest.fn(),
  clearInitialStepState: jest.fn(),
  replaceLog: jest.fn(),
  removeMessage: jest.fn(),
  addMessage: jest.fn(),
  conversations$: { get: jest.fn() },
}));
jest.mock('@/stores/servers', () => ({
  serverRegistry$: { get: jest.fn(() => ({ servers: [], activeServerId: null })) },
  getActiveServer: jest.fn(),
  getPrimaryClient: jest.fn(),
}));

import { ApiClient } from '../api';

class MockEventSource {
  static instances: MockEventSource[] = [];

  onopen: (() => void) | null = null;
  onmessage: ((event: { data: string }) => void) | null = null;
  onerror: ((event: Event) => void) | null = null;
  readyState = 0;
  close = jest.fn(() => {
    this.readyState = 2;
  });

  constructor(
    public url: string,
    public init?: EventSourceInit
  ) {
    MockEventSource.instances.push(this);
  }

  emitOpen() {
    this.onopen?.();
  }

  emitMessage(data: unknown) {
    this.onmessage?.({ data: JSON.stringify(data) });
  }

  emitError() {
    this.onerror?.(new Event('error'));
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

describe('ApiClient truncating edits', () => {
  const originalFetch = global.fetch;

  afterEach(() => {
    global.fetch = originalFetch;
    jest.restoreAllMocks();
  });

  it('refuses to truncate history before any event stream has subscribed', async () => {
    global.fetch = jest.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ log: [], branches: {} }),
    });
    const client = new ApiClient('http://127.0.0.1:5700');
    client.setConnected(true);

    await expect(client.editMessage('conv-1', 0, undefined, true)).rejects.toMatchObject({
      message: 'Conversation is still connecting — retry when connected',
    });
    expect(global.fetch).not.toHaveBeenCalled();
  });

  it('allows ordinary edits without a generation session', async () => {
    global.fetch = jest.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ log: [], branches: {} }),
    });
    const client = new ApiClient('http://127.0.0.1:5700');
    client.setConnected(true);

    await client.editMessage('conv-1', 0, 'Edited text');
    expect(global.fetch).toHaveBeenCalledWith(
      'http://127.0.0.1:5700/api/v2/conversations/conv-1/messages/0',
      expect.objectContaining({ method: 'PATCH' })
    );
  });
});

describe('ApiClient truncating edit handshake', () => {
  const originalEventSource = global.EventSource;

  beforeEach(() => {
    jest.useFakeTimers();
    MockEventSource.instances = [];
    Object.defineProperty(global, 'EventSource', { value: MockEventSource, configurable: true });
  });

  afterEach(() => {
    jest.useRealTimers();
    Object.defineProperty(global, 'EventSource', {
      value: originalEventSource,
      configurable: true,
    });
    jest.restoreAllMocks();
  });

  it('refuses truncation after navigation closes a previously connected stream', async () => {
    const originalFetch = global.fetch;
    global.fetch = jest.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ log: [], branches: {} }),
    });
    const client = new ApiClient('http://127.0.0.1:5700');
    client.setConnected(true);
    try {
      await client.subscribeToEvents('conv-1', createSseCallbacks());
      MockEventSource.instances[0].emitMessage({
        type: 'connected',
        session_id: 'session-1',
      });
      client.closeEventStream('conv-1');
      // Session ids are cached for reuse, but cannot revive an unwanted stream.
      expect(client.sessions$.get('conv-1').get()).toBe('session-1');
      await expect(client.editMessage('conv-1', 0, undefined, true)).rejects.toMatchObject({
        status: 503,
      });
      expect(global.fetch).not.toHaveBeenCalled();

      await client.subscribeToEvents('conv-1', createSseCallbacks());
      MockEventSource.instances[1].emitMessage({
        type: 'connected',
        session_id: 'session-2',
      });
      await jest.advanceTimersByTimeAsync(500);
      expect(global.fetch).not.toHaveBeenCalled();
      await client.editMessage('conv-1', 0, undefined, true);
      expect(global.fetch).toHaveBeenCalledWith(
        'http://127.0.0.1:5700/api/v2/conversations/conv-1/messages/0?truncate=1',
        expect.objectContaining({ method: 'PATCH' })
      );
    } finally {
      client.closeEventStream('conv-1');
      global.fetch = originalFetch;
    }
  });

  it('refuses truncation during the handshake and permits retry once connected', async () => {
    const originalFetch = global.fetch;
    global.fetch = jest.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ log: [], branches: {} }),
    });
    const client = new ApiClient('http://127.0.0.1:5700');
    client.setConnected(true);
    try {
      await client.subscribeToEvents('conv-1', createSseCallbacks());
      await expect(client.editMessage('conv-1', 0, 'Revised prompt', true)).rejects.toMatchObject({
        status: 503,
      });
      expect(global.fetch).not.toHaveBeenCalled();
      MockEventSource.instances[0].emitMessage({
        type: 'connected',
        session_id: 'session-1',
      });
      // Connection must not replay the refused action; only an explicit retry edits.
      await jest.advanceTimersByTimeAsync(500);
      expect(global.fetch).not.toHaveBeenCalled();
      await client.editMessage('conv-1', 0, 'Revised prompt', true);
      expect(global.fetch).toHaveBeenCalledWith(
        'http://127.0.0.1:5700/api/v2/conversations/conv-1/messages/0?truncate=1',
        expect.objectContaining({ method: 'PATCH' })
      );
    } finally {
      client.closeEventStream('conv-1');
      global.fetch = originalFetch;
    }
  });
});
