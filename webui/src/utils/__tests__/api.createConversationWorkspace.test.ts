jest.mock('@/utils/connectionConfig', () => ({
  getApiBaseUrl: jest.fn(() => 'http://127.0.0.1:5700'),
  CLOUD_BASE_URL: 'https://gptme.ai',
}));
jest.mock('@/stores/conversations', () => ({
  conversations$: { get: jest.fn() },
  initConversation: jest.fn(),
  setGenerating: jest.fn(),
  clearInitialStepState: jest.fn(),
  replaceLog: jest.fn(),
  removeMessage: jest.fn(),
  addMessage: jest.fn(),
}));
jest.mock('@/stores/servers', () => ({
  serverRegistry$: { get: jest.fn(() => ({ servers: [], activeServerId: null })) },
  getActiveServer: jest.fn(),
  getPrimaryClient: jest.fn(),
}));

import { ApiClient } from '../api';

describe('createConversation workspace', () => {
  const originalFetch = global.fetch;

  afterEach(() => {
    global.fetch = originalFetch;
    jest.restoreAllMocks();
  });

  async function sentWorkspace(workspace: string): Promise<unknown> {
    global.fetch = jest.fn().mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => ({ status: 'ok', session_id: 'session-1' }),
    } as Response);
    const client = new ApiClient('http://127.0.0.1:5700');
    client.setConnected(true);
    // The new-chat voice call creates its conversation through this path.
    await client.createConversation('voice-1', [], { chat: { model: 'm', workspace } });
    const request = (global.fetch as jest.Mock).mock.calls[0][1] as RequestInit;
    const body = JSON.parse(request.body as string);
    expect(body.config.chat.model).toBe('m');
    return body.config.chat.workspace;
  }

  it('omits "." so the server default workspace applies', async () => {
    expect(await sentWorkspace('.')).toBeUndefined();
  });

  it('keeps an explicit workspace, including @log', async () => {
    expect(await sentWorkspace('/srv/project')).toBe('/srv/project');
    expect(await sentWorkspace('@log')).toBe('@log');
  });
});
