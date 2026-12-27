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

import * as conversationsStore from '@/stores/conversations';
import { ApiClient } from '../api';

describe('conversation ID collision at creation', () => {
  const originalFetch = global.fetch;

  afterEach(() => {
    global.fetch = originalFetch;
    jest.useRealTimers();
    jest.restoreAllMocks();
  });

  it('creates a new chat when another client took the same words after the last refresh', async () => {
    jest.useFakeTimers().setSystemTime(new Date('2026-12-17T12:00:00Z'));
    jest.spyOn(Math, 'random').mockReturnValue(0);
    Object.defineProperty(global.crypto, 'randomUUID', {
      value: jest.fn(() => '01234567-89ab-4cde-8f01-23456789abcd'),
      configurable: true,
    });
    // The other client's ID was never listed by this tab.
    const occupiedId = '2026-12-17-running-funny-cat';
    const onMessageSaved = jest.fn();
    global.fetch = jest.fn().mockImplementation(async (url: string) => {
      const collision = url.endsWith(`/${occupiedId}`);
      return {
        ok: !collision,
        status: collision ? 409 : 200,
        json: async () =>
          collision
            ? { error: 'Conversation already exists' }
            : { status: 'ok', session_id: 'session-new' },
        text: async () => 'Conversation already exists',
      } as Response;
    });
    jest.spyOn(console, 'error').mockImplementation(() => {});
    jest.spyOn(console, 'warn').mockImplementation(() => {});
    const client = new ApiClient('http://127.0.0.1:5700');
    client.setConnected(true);
    const id = await client.createConversationWithPlaceholder('hello', { onMessageSaved });
    await client.waitForConversationCreation(id);
    expect(id).not.toBe(occupiedId);
    expect(onMessageSaved).toHaveBeenCalledWith(id);
    expect(conversationsStore.initConversation).toHaveBeenCalledWith(
      id,
      expect.objectContaining({ name: 'Running Funny Cat' }),
      expect.anything()
    );
  });
});
