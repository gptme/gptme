import { observable } from '@legendapp/state';
import { act, renderHook, waitFor } from '@testing-library/react';
import { useApi } from '@/contexts/ApiContext';
import { conversations$ } from '@/stores/conversations';
import { useConversationSettings } from '../useConversationSettings';
import type { ChatConfig } from '@/types/api';

jest.mock('@/contexts/ApiContext', () => ({ useApi: jest.fn() }));
jest.mock('sonner', () => ({ toast: { success: jest.fn(), error: jest.fn() } }));

const config = (): ChatConfig =>
  ({
    chat: {
      name: 'secondary chat',
      model: 'openai/gpt-4o',
      tools: null,
      tool_format: null,
      stream: true,
      interactive: false,
      workspace: '/w',
      system_prompt: null,
    },
    env: {},
    mcp: null,
  }) as never;

const makeClient = (baseUrl: string, chatConfig?: ChatConfig) => ({
  baseUrl,
  updateChatConfig: jest.fn().mockResolvedValue(undefined),
  getChatConfig: chatConfig
    ? jest.fn().mockResolvedValue(chatConfig)
    : jest.fn().mockRejectedValue(new Error('404')),
  getConversation: jest.fn().mockResolvedValue({ log: [] }),
});

const storeConversation = (serverId: string | undefined, chatConfig: ChatConfig | null) => {
  conversations$.set(
    new Map([
      [
        'c1',
        observable({
          id: 'c1',
          serverId,
          data: { id: 'c1', log: [] },
          chatConfig,
        }),
      ],
    ]) as never
  );
};

// #6149: Chat Settings for a conversation on a non-primary server loaded and
// saved through the primary server's client.
describe('useConversationSettings owning server', () => {
  const mockedUseApi = useApi as jest.MockedFunction<typeof useApi>;
  let primary: ReturnType<typeof makeClient>;
  let secondary: ReturnType<typeof makeClient>;

  beforeEach(() => {
    primary = makeClient('http://primary');
    secondary = makeClient('http://secondary', config());
    const getClient = (id?: string) => (id === 'srv-secondary' ? secondary : primary);
    mockedUseApi.mockReturnValue({ api: primary, getClient } as never);
  });

  it('saves through the stored owner client, not the primary', async () => {
    storeConversation('srv-secondary', config());
    const { result } = renderHook(() => useConversationSettings('c1'));
    act(() => result.current.form.setValue('chat.name', 'renamed', { shouldDirty: true }));
    await act(async () => {
      await result.current.onSubmit(result.current.form.getValues());
    });

    expect(primary.updateChatConfig).not.toHaveBeenCalled();
    expect(secondary.updateChatConfig).toHaveBeenCalledWith(
      'c1',
      expect.objectContaining({ chat: expect.objectContaining({ name: 'renamed' }) })
    );
  });

  it('loads a missing config from the owner passed by the component', async () => {
    storeConversation(undefined, null);
    renderHook(() => useConversationSettings('c1', 'srv-secondary'));

    await waitFor(() => expect(secondary.getChatConfig).toHaveBeenCalledWith('c1'));
    expect(primary.getChatConfig).not.toHaveBeenCalled();
  });

  it('keeps using the primary client when no owner is known', async () => {
    storeConversation(undefined, config());
    const { result } = renderHook(() => useConversationSettings('c1'));
    await act(async () => {
      await result.current.onSubmit(result.current.form.getValues());
    });

    expect(primary.updateChatConfig).toHaveBeenCalledWith('c1', expect.anything());
    expect(secondary.updateChatConfig).not.toHaveBeenCalled();
  });
});
