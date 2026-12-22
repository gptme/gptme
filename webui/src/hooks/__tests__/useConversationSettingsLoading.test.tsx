import { observable } from '@legendapp/state';
import { act, renderHook, waitFor } from '@testing-library/react';
import { useApi } from '@/contexts/ApiContext';
import { conversations$, updateConversation } from '@/stores/conversations';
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
    mockedUseApi.mockReturnValue({
      api: { getChatConfig } as never,
      isConnected$: observable(true),
    } as never);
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

  it('waits for the API connection instead of latching a not-connected error', async () => {
    const getChatConfig = jest.fn(() => Promise.resolve(makeConfig('C config')));
    const isConnected$ = observable(false);
    mockedUseApi.mockReturnValue({ api: { getChatConfig } as never, isConnected$ } as never);
    conversations$.set(
      new Map([['C', observable({ id: 'C', data: { id: 'C', log: [] } })]]) as never
    );

    const { result } = renderHook(() => useConversationSettings('C'));

    expect(getChatConfig).not.toHaveBeenCalled();
    expect(result.current.configError).toBeNull();

    act(() => {
      isConnected$.set(true);
    });

    await waitFor(() => expect(result.current.chatConfig?.chat.name).toBe('C config'));
    expect(getChatConfig).toHaveBeenCalledTimes(1);
    expect(result.current.configError).toBeNull();
  });

  it('does not latch a late settings failure over a config another hook supplied', async () => {
    let rejectSettings!: (error: Error) => void;
    const getChatConfig = jest.fn(
      () =>
        new Promise<ChatConfig>((_resolve, reject) => {
          rejectSettings = reject;
        })
    );
    mockedUseApi.mockReturnValue({
      api: { getChatConfig } as never,
      isConnected$: observable(true),
    } as never);
    conversations$.set(
      new Map([['D', observable({ id: 'D', data: { id: 'D', log: [] } })]]) as never
    );

    const { result } = renderHook(() => useConversationSettings('D'));

    await waitFor(() => expect(getChatConfig).toHaveBeenCalledWith('D'));

    // useConversation supplies the config first, while the settings request is
    // still in flight.
    act(() => {
      updateConversation('D', { chatConfig: makeConfig('D config') });
    });
    expect(result.current.chatConfig?.chat.name).toBe('D config');

    // The settings request then fails: it must not hide the loaded settings.
    await act(async () => {
      rejectSettings(new Error('Not connected to API'));
    });

    expect(result.current.configError).toBeNull();
    expect(result.current.chatConfig?.chat.name).toBe('D config');
  });

  it('retries the load after a reconnect instead of keeping a failure from a dropped connection', async () => {
    const getChatConfig = jest
      .fn<Promise<ChatConfig>, [string]>()
      .mockRejectedValueOnce(new Error('Failed to fetch'))
      .mockResolvedValueOnce(makeConfig('E config'));
    const isConnected$ = observable(true);
    mockedUseApi.mockReturnValue({ api: { getChatConfig } as never, isConnected$ } as never);
    conversations$.set(
      new Map([['E', observable({ id: 'E', data: { id: 'E', log: [] } })]]) as never
    );

    const { result } = renderHook(() => useConversationSettings('E'));

    // The request fails while the connection drops; the error is shown, not retried
    // in a loop while still connected.
    await waitFor(() => expect(result.current.configError).toBe('Failed to fetch'));
    expect(getChatConfig).toHaveBeenCalledTimes(1);

    act(() => {
      isConnected$.set(false);
    });
    act(() => {
      isConnected$.set(true);
    });

    await waitFor(() => expect(result.current.chatConfig?.chat.name).toBe('E config'));
    expect(getChatConfig).toHaveBeenCalledTimes(2);
    expect(result.current.configError).toBeNull();
  });

  it('ignores a failure from a request issued before a reconnect', async () => {
    let rejectFirst!: (error: Error) => void;
    const getChatConfig = jest
      .fn<Promise<ChatConfig>, [string]>()
      .mockImplementationOnce(
        () =>
          new Promise<ChatConfig>((_resolve, reject) => {
            rejectFirst = reject;
          })
      )
      .mockResolvedValueOnce(makeConfig('F config'));
    const isConnected$ = observable(true);
    mockedUseApi.mockReturnValue({ api: { getChatConfig } as never, isConnected$ } as never);
    conversations$.set(
      new Map([['F', observable({ id: 'F', data: { id: 'F', log: [] } })]]) as never
    );

    const { result } = renderHook(() => useConversationSettings('F'));
    await waitFor(() => expect(getChatConfig).toHaveBeenCalledTimes(1));

    // The connection drops and comes back while the first request is pending.
    act(() => {
      isConnected$.set(false);
    });
    act(() => {
      isConnected$.set(true);
    });
    await waitFor(() => expect(result.current.chatConfig?.chat.name).toBe('F config'));

    // The stale request then fails: it must not clobber the loaded config.
    await act(async () => {
      rejectFirst(new Error('Failed to fetch'));
    });
    expect(result.current.configError).toBeNull();
    expect(result.current.chatConfig?.chat.name).toBe('F config');
    expect(getChatConfig).toHaveBeenCalledTimes(2);
  });
});
