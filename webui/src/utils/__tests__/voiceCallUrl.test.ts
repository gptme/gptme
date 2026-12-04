// Mock modules that use import.meta (not available in jest)
jest.mock('@/utils/connectionConfig', () => ({
  getApiBaseUrl: jest.fn(() => 'http://127.0.0.1:5700'),
  CLOUD_BASE_URL: 'https://gptme.ai',
}));
jest.mock('@/stores/servers', () => ({
  serverRegistry$: { get: jest.fn(() => ({ servers: [], activeServerId: null })) },
  getActiveServer: jest.fn(),
  getPrimaryClient: jest.fn(),
}));

import { ApiClient } from '../api';

describe('voice call URL', () => {
  const originalFetch = global.fetch;
  afterEach(() => {
    global.fetch = originalFetch;
  });

  const gateway = {
    mode: 'gateway' as const,
    provider: 'openai',
    ticket_url: 'https://fleet.example/voice-ticket',
  };

  const mockIssuer = (body: unknown, ok = true, status = 200) => {
    const fetchMock = jest.fn(async () => ({ ok, status, json: async () => body }));
    global.fetch = fetchMock as unknown as typeof fetch;
    return fetchMock;
  };

  const client = () => new ApiClient('https://instance.example.com', 'Bearer server-token');

  it('redeems a gateway session with the server token', async () => {
    const fetchMock = mockIssuer({ url: 'wss://voice.example/v1/call', ticket: 'a b' });

    await expect(client().voiceWebSocketUrl(gateway, 'conv-1')).resolves.toBe(
      'wss://voice.example/v1/call?ticket=a+b&resumable=1'
    );
    expect(fetchMock).toHaveBeenCalledWith('https://fleet.example/voice-ticket', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer server-token' },
      body: JSON.stringify({ conversationId: 'conv-1', provider: 'openai' }),
      signal: expect.any(AbortSignal),
    });
  });

  it('gives up on a ticket issuer that never answers', async () => {
    jest.useFakeTimers();
    try {
      global.fetch = jest.fn(
        (_url: string, init: RequestInit) =>
          new Promise((_resolve, reject) => {
            init.signal?.addEventListener('abort', () => reject(new Error('aborted')));
          })
      ) as unknown as typeof fetch;

      const rejected = expect(client().voiceWebSocketUrl(gateway, 'c')).rejects.toThrow(
        'did not respond in time'
      );
      await jest.advanceTimersByTimeAsync(15_000);
      await rejected;
    } finally {
      jest.useRealTimers();
    }
  });

  it('never sends the server token to a plaintext issuer from an https server', async () => {
    const fetchMock = mockIssuer({ url: 'wss://voice.example/v1/call', ticket: 't' });

    await expect(
      client().voiceWebSocketUrl({ ...gateway, ticket_url: 'http://fleet.example/t' }, 'c')
    ).rejects.toThrow('must use https');
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('rejects a plaintext gateway socket from an https server', async () => {
    mockIssuer({ url: 'ws://voice.example/v1/call', ticket: 't' });

    await expect(client().voiceWebSocketUrl(gateway, 'c')).rejects.toThrow('must use wss');
  });

  it("surfaces the issuer's refusal", async () => {
    mockIssuer({ error: 'Not enough credits' }, false, 402);

    await expect(client().voiceWebSocketUrl(gateway, 'c')).rejects.toThrow('Not enough credits');
  });
});
