jest.mock('@/utils/connectionConfig', () => ({
  getApiBaseUrl: jest.fn(() => 'http://127.0.0.1:5700'),
  CLOUD_BASE_URL: 'https://gptme.ai',
}));
jest.mock('@/stores/conversations', () => ({
  initConversation: jest.fn(),
  setGenerating: jest.fn(),
  conversations$: { get: jest.fn() },
}));
jest.mock('@/stores/servers', () => ({
  serverRegistry$: { get: jest.fn(() => ({ servers: [], activeServerId: null })) },
  getActiveServer: jest.fn(),
  getPrimaryClient: jest.fn(),
}));
import { ApiClient } from '../api';

describe('conversation ids with URL-reserved characters', () => {
  const originalFetch = global.fetch;
  afterEach(() => {
    global.fetch = originalFetch;
  });
  const setup = () => {
    const fetchMock = jest.fn().mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => ({ status: 'ok' }),
      text: async () => '{}',
      headers: new Headers(),
    } as unknown as Response);
    global.fetch = fetchMock;
    const client = new ApiClient('http://127.0.0.1:5700');
    client.isConnected$.set(true);
    return { client, fetchMock };
  };
  const urlOf = (m: jest.Mock) => String(m.mock.calls[0][0]);

  it('deleteConversation encodes "#" in the id', async () => {
    const { client, fetchMock } = setup();
    await client.deleteConversation('notes#2');
    expect(urlOf(fetchMock)).toBe('http://127.0.0.1:5700/api/v2/conversations/notes%232');
  });

  it('getChatConfig encodes "#" in the id', async () => {
    const { client, fetchMock } = setup();
    await client.getChatConfig('Fix #12');
    expect(urlOf(fetchMock)).toBe('http://127.0.0.1:5700/api/v2/conversations/Fix%20%2312/config');
  });
});
