import { ApiClient } from '../api';
import * as conversationsStore from '@/stores/conversations';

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

describe('createConversationWithPlaceholder with a slash command and a file', () => {
  it('drops the initial step when the command leaves nothing to answer', async () => {
    const client = new ApiClient('http://127.0.0.1:5700');
    client.setConnected(true);
    jest.spyOn(client, 'createConversation').mockResolvedValue(undefined as never);
    jest.spyOn(client, 'uploadFiles').mockResolvedValue({ files: [{ path: 'a.txt' }] } as never);
    jest.spyOn(client, 'sendMessage').mockResolvedValue({ awaiting_reply: false });

    const conversationId = await client.createConversationWithPlaceholder('/skills list', {
      pendingFiles: [new File(['x'], 'a.txt')],
    });
    await client.waitForConversationCreation(conversationId);

    expect(conversationsStore.clearInitialStepState).toHaveBeenCalledWith(conversationId);
  });
});
