// Hooks the API client exposes for host analytics (see src/lib/hostAnalytics.ts).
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
  close = jest.fn();

  constructor(public url: string) {
    MockEventSource.instances.push(this);
  }

  emitMessage(data: unknown) {
    this.onmessage?.({ data: JSON.stringify(data) });
  }
}

const originalFetch = global.fetch;
const originalCrypto = global.crypto;
const originalEventSource = global.EventSource;

beforeEach(() => {
  MockEventSource.instances = [];
  Object.defineProperty(global, 'EventSource', { value: MockEventSource, configurable: true });
  Object.defineProperty(global, 'crypto', {
    value: { ...originalCrypto, randomUUID: jest.fn(() => 'test-client-id') },
    configurable: true,
  });
});

afterEach(() => {
  global.fetch = originalFetch;
  Object.defineProperty(global, 'EventSource', { value: originalEventSource, configurable: true });
  Object.defineProperty(global, 'crypto', { value: originalCrypto, configurable: true });
  jest.restoreAllMocks();
});

describe('createConversationWithPlaceholder onMessageSaved', () => {
  it('reports the saved initial message once the server creates the conversation', async () => {
    global.fetch = jest.fn().mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => ({ status: 'ok', session_id: 'session-1' }),
    } as Response);
    const client = new ApiClient('http://127.0.0.1:5700');
    client.setConnected(true);
    const onMessageSaved = jest.fn();

    const conversationId = await client.createConversationWithPlaceholder('hello', {
      onMessageSaved,
    });
    await client.waitForConversationCreation(conversationId);

    expect(onMessageSaved).toHaveBeenCalledTimes(1);
    expect(onMessageSaved).toHaveBeenCalledWith(conversationId);
  });

  it('does not report an initial message the server failed to save', async () => {
    global.fetch = jest.fn().mockResolvedValue({
      ok: false,
      status: 500,
      statusText: 'Internal Server Error',
      json: async () => ({ error: 'boom' }),
      text: async () => 'boom',
    } as Response);
    jest.spyOn(console, 'warn').mockImplementation(() => {});
    jest.spyOn(console, 'error').mockImplementation(() => {});
    const client = new ApiClient('http://127.0.0.1:5700');
    client.setConnected(true);
    const onMessageSaved = jest.fn();

    const conversationId = await client.createConversationWithPlaceholder('hello', {
      onMessageSaved,
    });
    await expect(client.waitForConversationCreation(conversationId)).rejects.toThrow();

    expect(onMessageSaved).not.toHaveBeenCalled();
  });
});

describe('tool_pending approval source', () => {
  it('reports server auto-approvals by their source, once per tool', async () => {
    const analytics: Array<{ event: string; properties: Record<string, unknown> }> = [];
    const listener = (e: Event) => analytics.push((e as CustomEvent).detail);
    window.addEventListener('gptme:analytics', listener);
    try {
      const client = new ApiClient('http://127.0.0.1:5700');
      client.setConnected(true);
      const onToolPending = jest.fn();
      await client.subscribeToEvents('conv-approvals', {
        onMessageStart: jest.fn(),
        onToken: jest.fn(),
        onMessageComplete: jest.fn(),
        onMessageAdded: jest.fn(),
        onToolPending,
        onToolExecuting: jest.fn(),
        onInterrupted: jest.fn(),
        onError: jest.fn(),
      });
      const stream = MockEventSource.instances[0];
      stream.emitMessage({ type: 'connected', session_id: 's1' });
      const pending = (tool_id: string, tool: string, auto_confirm: boolean, source?: string) =>
        stream.emitMessage({
          type: 'tool_pending',
          tool_id,
          tooluse: { tool, content: 'secret' },
          auto_confirm,
          approval_source: source,
        });
      pending('turn-1', 'shell', true, 'turn');
      pending('policy-1', 'save', true, 'session_policy');
      // A replay after reconnect redelivers the same event.
      pending('turn-1', 'shell', true, 'turn');
      // Untagged (older server) and manual approvals are not auto-approvals.
      pending('untagged', 'shell', true);
      pending('manual', 'shell', false);
      expect(analytics.map((a) => a.properties)).toEqual([
        {
          conversation_id: 'conv-approvals',
          tool: 'shell',
          decision: 'accept_turn',
          approval_source: 'turn',
        },
        {
          conversation_id: 'conv-approvals',
          tool: 'save',
          decision: 'accept_session',
          approval_source: 'session_policy',
        },
      ]);
      expect(JSON.stringify(analytics)).not.toContain('secret');
      // The hook callback keeps its original arguments.
      expect(onToolPending).toHaveBeenCalledTimes(5);
      expect(onToolPending).toHaveBeenNthCalledWith(
        1,
        'turn-1',
        { tool: 'shell', content: 'secret' },
        true
      );
    } finally {
      window.removeEventListener('gptme:analytics', listener);
    }
  });
});
