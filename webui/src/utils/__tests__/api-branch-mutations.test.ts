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

describe('ApiClient branch-targeted message mutations', () => {
  const originalFetch = global.fetch;
  const basePath = 'http://127.0.0.1:5700/api/v2/conversations/conv%231';

  function setup() {
    const fetchMock = jest.fn().mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => ({ log: [], branches: {}, status: 'ok', tool_ids: [] }),
    } as Response);
    global.fetch = fetchMock;
    const client = new ApiClient('http://127.0.0.1:5700');
    client.setConnected(true);
    client.sessions$.set('conv#1', 'session-1');
    return { client, fetchMock };
  }

  afterEach(() => {
    global.fetch = originalFetch;
  });

  it('edits and deletes using an encoded conversation ID and the selected branch', async () => {
    const { client, fetchMock } = setup();
    await client.editMessage('conv#1', 3, 'revised', false, undefined, 'backup');
    await client.deleteMessage('conv#1', 3, 'backup');

    expect(fetchMock).toHaveBeenNthCalledWith(
      1,
      `${basePath}/messages/3?branch=backup`,
      expect.objectContaining({ method: 'PATCH' })
    );
    expect(fetchMock).toHaveBeenNthCalledWith(
      2,
      `${basePath}/messages/3?branch=backup`,
      expect.objectContaining({ method: 'DELETE' })
    );
  });

  it('sends the selected branch in the rerun request body', async () => {
    const { client, fetchMock } = setup();
    await client.rerunTools('conv#1', 'backup');

    expect(fetchMock).toHaveBeenCalledWith(
      `${basePath}/rerun`,
      expect.objectContaining({
        method: 'POST',
        body: JSON.stringify({ session_id: 'session-1', branch: 'backup' }),
      })
    );
  });

  it.each([undefined, 'main'])('omits the branch from main requests (%s)', async (branch) => {
    const { client, fetchMock } = setup();
    await client.editMessage('conv#1', 3, 'revised', false, undefined, branch);
    await client.deleteMessage('conv#1', 3, branch);
    await client.rerunTools('conv#1', branch);

    expect(fetchMock).toHaveBeenNthCalledWith(
      1,
      `${basePath}/messages/3`,
      expect.objectContaining({ method: 'PATCH' })
    );
    expect(fetchMock).toHaveBeenNthCalledWith(
      2,
      `${basePath}/messages/3`,
      expect.objectContaining({ method: 'DELETE' })
    );
    expect(fetchMock).toHaveBeenNthCalledWith(
      3,
      `${basePath}/rerun`,
      expect.objectContaining({
        method: 'POST',
        body: JSON.stringify({ session_id: 'session-1' }),
      })
    );
  });
});
