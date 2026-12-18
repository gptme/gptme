import { observable } from '@legendapp/state';
import { act, renderHook, waitFor } from '@testing-library/react';
import { useApi } from '@/contexts/ApiContext';
import { conversations$ } from '@/stores/conversations';
import { useConversationSettings } from '../useConversationSettings';
import type { ChatConfig } from '@/types/api';

jest.mock('@/contexts/ApiContext', () => ({
  useApi: jest.fn(),
}));

jest.mock('sonner', () => ({
  toast: { success: jest.fn(), error: jest.fn() },
}));

const makeConfig = (name: string): ChatConfig => ({
  chat: {
    name,
    model: 'openrouter/test/model',
    tools: ['shell'],
    tool_format: null,
    stream: true,
    interactive: false,
    workspace: '/tmp/workspace',
    system_prompt: 'be helpful',
  },
  env: {},
  mcp: { enabled: false, auto_start: false, servers: [] },
});

describe('useConversationSettings config loading', () => {
  const mockedUseApi = useApi as jest.MockedFunction<typeof useApi>;

  it('loads conversation B after an in-flight load for A fails', async () => {
    let rejectA!: (error: Error) => void;
    const getChatConfig = jest.fn((id: string) =>
      id === 'A'
        ? new Promise<ChatConfig>((_resolve, reject) => {
            rejectA = reject;
          })
        : Promise.resolve(makeConfig('B config'))
    );
    mockedUseApi.mockReturnValue({ api: { getChatConfig } as never } as never);
    conversations$.set(
      new Map([
        ['A', observable({ id: 'A', data: { id: 'A', log: [] } })],
        ['B', observable({ id: 'B', data: { id: 'B', log: [] } })],
      ]) as never
    );

    const { result, rerender } = renderHook(
      ({ conversationId }: { conversationId: string }) => useConversationSettings(conversationId),
      { initialProps: { conversationId: 'A' } }
    );

    await waitFor(() => expect(getChatConfig).toHaveBeenCalledWith('A'));

    rerender({ conversationId: 'B' });

    await waitFor(() => expect(getChatConfig).toHaveBeenCalledWith('B'));
    await waitFor(() => expect(result.current.chatConfig?.chat.name).toBe('B config'));

    await act(async () => {
      rejectA(new Error('A failed to load'));
    });

    expect(result.current.configError).toBeNull();
    expect(result.current.chatConfig?.chat.name).toBe('B config');
    expect(conversations$.get('B')?.chatConfig.peek()?.chat.name).toBe('B config');
  });
});
