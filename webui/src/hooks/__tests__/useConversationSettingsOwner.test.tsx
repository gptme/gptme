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
    mockedUseApi.mockReturnValue({
      api: primary,
      getClient,
      isConnected$: observable(true),
    } as never);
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

  // Review finding on #6747: the ID-keyed cache can hold another server's config.
  it('does not use a cached config that another server wrote for the same id', async () => {
    const foreign = config();
    foreign.chat.name = 'from-server-A';
    storeConversation('srv-primary-a', foreign);
    const { result } = renderHook(() => useConversationSettings('c1', 'srv-secondary'));

    await waitFor(() => expect(secondary.getChatConfig).toHaveBeenCalledWith('c1'));
    await waitFor(() => expect(result.current.chatConfig?.chat.name).toBe('secondary chat'));
    expect(result.current.form.getValues('chat.name')).toBe('secondary chat');
    // The other server's cached entry is left alone.
    expect(conversations$.get('c1')?.chatConfig.peek()?.chat.name).toBe('from-server-A');

    await act(async () => {
      await result.current.onSubmit(result.current.form.getValues());
    });
    expect(secondary.updateChatConfig).toHaveBeenCalledWith(
      'c1',
      expect.objectContaining({ chat: expect.objectContaining({ name: 'secondary chat' }) })
    );
    expect(primary.updateChatConfig).not.toHaveBeenCalled();

    // A save that changes tools refreshes B's transcript, which must not be
    // written into the other server's cache entry either.
    act(() => result.current.form.setValue('chat.system_prompt', 'new prompt'));
    secondary.getConversation.mockResolvedValue({ id: 'c1', log: [{ role: 'user' }] });
    await act(async () => {
      await result.current.onSubmit(result.current.form.getValues());
    });
    expect(secondary.getConversation).toHaveBeenCalledWith('c1');
    expect(conversations$.get('c1')?.data.peek()?.log).toEqual([]);
  });

  it('does not trust an owner-less cached config for a requested owner', async () => {
    const legacy = config();
    legacy.chat.name = 'primary-legacy';
    storeConversation(undefined, legacy);
    const { result } = renderHook(() => useConversationSettings('c1', 'srv-secondary'));

    await waitFor(() => expect(secondary.getChatConfig).toHaveBeenCalledWith('c1'));
    await waitFor(() => expect(result.current.chatConfig?.chat.name).toBe('secondary chat'));
  });

  it("reports a failed load instead of retrying forever behind another server's cached config", async () => {
    const foreign = config();
    foreign.chat.name = 'from-server-A';
    storeConversation('srv-primary-a', foreign);
    const failing = makeClient('http://secondary');
    mockedUseApi.mockReturnValue({
      api: primary,
      getClient: (id?: string) => (id === 'srv-secondary' ? failing : primary),
      isConnected$: observable(true),
    } as never);
    const errorSpy = jest.spyOn(console, 'error').mockImplementation(() => {});

    const { result } = renderHook(() => useConversationSettings('c1', 'srv-secondary'));

    await waitFor(() => expect(result.current.configError).toBe('404'));
    expect(result.current.isLoadingConfig).toBe(false);
    expect(result.current.chatConfig).toBeUndefined();
    // One request, not a loop.
    expect(failing.getChatConfig).toHaveBeenCalledTimes(1);
    errorSpy.mockRestore();
  });

  it('drops a pending load when the owning server changes', async () => {
    storeConversation(undefined, null);
    let resolveFirst!: (c: ChatConfig) => void;
    secondary.getChatConfig = jest.fn().mockReturnValue(
      new Promise<ChatConfig>((resolve) => {
        resolveFirst = resolve;
      })
    );
    const other = makeClient('http://other', config());
    const staleConfig = config();
    staleConfig.chat.name = 'stale-from-secondary';
    const other2 = { ...other, getChatConfig: jest.fn().mockResolvedValue(config()) };
    mockedUseApi.mockReturnValue({
      api: primary,
      isConnected$: observable(true),
      getClient: (id?: string) =>
        id === 'srv-secondary' ? secondary : id === 'srv-other' ? other2 : primary,
    } as never);

    const { result, rerender } = renderHook(
      ({ owner }: { owner: string }) => useConversationSettings('c1', owner),
      { initialProps: { owner: 'srv-secondary' } }
    );
    await waitFor(() => expect(secondary.getChatConfig).toHaveBeenCalled());
    rerender({ owner: 'srv-other' });
    await waitFor(() => expect(other2.getChatConfig).toHaveBeenCalledWith('c1'));
    await act(async () => {
      resolveFirst(staleConfig);
    });

    expect(result.current.chatConfig?.chat.name).not.toBe('stale-from-secondary');
    expect(conversations$.get('c1')?.chatConfig.peek()?.chat.name).not.toBe('stale-from-secondary');
  });
});
