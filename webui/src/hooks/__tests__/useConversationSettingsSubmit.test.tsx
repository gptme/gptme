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

const makeConfig = (): ChatConfig => ({
  chat: {
    name: 'test',
    model: 'openrouter/test/model',
    tools: ['shell'],
    tool_format: null,
    stream: true,
    interactive: false,
    workspace: '/tmp/workspace',
    system_prompt: 'be helpful',
  },
  env: {},
  mcp: {
    enabled: true,
    auto_start: false,
    servers: [
      {
        name: 'filesystem',
        enabled: true,
        command: 'npx',
        args: ['server.js', '--config={"a":1,"b":2}', ' padded ', ''],
        env: {},
      },
    ],
  },
});

describe('useConversationSettings submit', () => {
  const mockedUseApi = useApi as jest.MockedFunction<typeof useApi>;
  const updateChatConfig = jest.fn().mockResolvedValue(undefined);
  const getConversation = jest.fn().mockResolvedValue({ id: 'c1', name: 'test', log: [] });
  const getClient = jest.fn();

  beforeEach(() => {
    updateChatConfig.mockClear();
    getConversation.mockClear();
    getClient.mockReset();
    const primaryClient = { updateChatConfig, getConversation };
    getClient.mockReturnValue(primaryClient);
    mockedUseApi.mockReturnValue({
      api: primaryClient as never,
      getClient,
    } as never);
  });

  it('loads settings through the owning server instead of the primary', async () => {
    const config = makeConfig();
    const primaryGetChatConfig = jest.fn().mockResolvedValue(config);
    const secondaryGetChatConfig = jest.fn().mockResolvedValue(config);
    const primaryClient = {
      getChatConfig: primaryGetChatConfig,
      updateChatConfig,
      getConversation,
    };
    const secondaryClient = {
      getChatConfig: secondaryGetChatConfig,
      updateChatConfig,
      getConversation,
    };
    getClient.mockImplementation((id?: string) =>
      id === 'server-2' ? secondaryClient : primaryClient
    );
    mockedUseApi.mockReturnValue({
      api: primaryClient as never,
      getClient,
    } as never);
    conversations$.set(
      new Map([['c1', observable({ id: 'c1', data: { id: 'c1', log: [] } })]]) as never
    );

    const { result } = renderHook(() => useConversationSettings('c1', 'server-2'));
    await waitFor(() => expect(result.current.chatConfig).toBeTruthy());

    expect(secondaryGetChatConfig).toHaveBeenCalledWith('c1');
    expect(primaryGetChatConfig).not.toHaveBeenCalled();
  });

  it('saves settings through the owning server instead of the primary', async () => {
    const config = makeConfig();
    const primaryUpdateChatConfig = jest.fn().mockResolvedValue(undefined);
    const secondaryUpdateChatConfig = jest.fn().mockResolvedValue(undefined);
    const primaryClient = {
      updateChatConfig: primaryUpdateChatConfig,
      getConversation,
    };
    const secondaryClient = {
      updateChatConfig: secondaryUpdateChatConfig,
      getConversation,
    };
    getClient.mockImplementation((id?: string) =>
      id === 'server-2' ? secondaryClient : primaryClient
    );
    mockedUseApi.mockReturnValue({
      api: primaryClient as never,
      getClient,
    } as never);
    conversations$.set(
      new Map([
        ['c1', observable({ id: 'c1', data: { id: 'c1', log: [] }, chatConfig: config })],
      ]) as never
    );

    const { result } = renderHook(() => useConversationSettings('c1', 'server-2'));
    await waitFor(() => expect(result.current.chatConfig).toBeTruthy());

    act(() => {
      result.current.form.setValue('chat.name', 'renamed');
    });
    await act(async () => {
      await result.current.form.handleSubmit(result.current.onSubmit)();
    });

    expect(secondaryUpdateChatConfig).toHaveBeenCalledWith('c1', expect.anything());
    expect(primaryUpdateChatConfig).not.toHaveBeenCalled();
  });

  it('preserves remote MCP settings through a mounted form on an unrelated save', async () => {
    const config = makeConfig();
    const remoteServer = {
      ...config.mcp.servers[0],
      command: '',
      url: 'https://mcp.example.com/events',
      headers: { Authorization: 'Bearer test-token' },
      transport: 'sse',
    };
    config.mcp.servers = [remoteServer];
    conversations$.set(
      new Map([
        ['c1', observable({ id: 'c1', data: { id: 'c1', log: [] }, chatConfig: config })],
      ]) as never
    );

    const { result } = renderHook(() => useConversationSettings('c1'));
    await waitFor(() => expect(result.current.chatConfig).toBeTruthy());

    act(() => {
      result.current.form.setValue('chat.name', 'renamed');
    });

    const onValid = jest.fn(result.current.onSubmit);
    await act(async () => {
      await result.current.form.handleSubmit(onValid)();
    });

    expect(onValid).toHaveBeenCalledTimes(1);
    expect(updateChatConfig).toHaveBeenCalledTimes(1);
    const submitted = updateChatConfig.mock.calls[0][1] as ChatConfig;
    expect(submitted.chat.name).toBe('renamed');
    expect(submitted.mcp.servers).toEqual([remoteServer]);
  });

  it('submits explicitly cleared remote fields from a mounted form', async () => {
    const config = makeConfig();
    const remoteServer = {
      ...config.mcp.servers[0],
      url: 'https://mcp.example.com/events',
      headers: { Authorization: 'Bearer test-token' },
    };
    config.mcp.servers = [remoteServer];
    conversations$.set(
      new Map([
        ['c1', observable({ id: 'c1', data: { id: 'c1', log: [] }, chatConfig: config })],
      ]) as never
    );
    const { result } = renderHook(() => useConversationSettings('c1'));
    await waitFor(() => expect(result.current.chatConfig).toBeTruthy());

    act(() => {
      result.current.form.setValue('mcp.servers.0.url', '');
      result.current.form.setValue('mcp.servers.0.headers', {});
    });
    await act(async () => {
      await result.current.form.handleSubmit(result.current.onSubmit)();
    });

    expect(updateChatConfig).toHaveBeenCalledTimes(1);
    const submitted = updateChatConfig.mock.calls[0][1] as ChatConfig;
    expect(submitted.mcp.servers[0]).toEqual({
      ...config.mcp.servers[0],
      url: '',
      headers: {},
    });
  });

  it('submits unchanged MCP argv and null tool format from a mounted form', async () => {
    const config = makeConfig();
    conversations$.set(
      new Map([
        ['c1', observable({ id: 'c1', data: { id: 'c1', log: [] }, chatConfig: config })],
      ]) as never
    );

    const { result } = renderHook(() => useConversationSettings('c1'));
    await waitFor(() => expect(result.current.chatConfig).toBeTruthy());

    act(() => {
      result.current.form.setValue('chat.name', 'renamed');
      result.current.form.setValue('mcp.servers.0.command', '');
      result.current.form.setValue('mcp.servers.0.url', 'https://mcp.example.com/events');
      result.current.form.setValue('mcp.servers.0.headers', { Authorization: 'test-token' });
    });

    const onValid = jest.fn(result.current.onSubmit);
    await act(async () => {
      await result.current.form.handleSubmit(onValid)();
    });

    expect(onValid).toHaveBeenCalledTimes(1);
    expect(onValid.mock.calls[0][0].mcp.servers?.[0].headers).toEqual({
      Authorization: 'test-token',
    });
    expect(updateChatConfig).toHaveBeenCalledTimes(1);
    const submitted = updateChatConfig.mock.calls[0][1] as ChatConfig;
    expect(submitted.chat.name).toBe('renamed');
    expect(submitted.chat.tool_format).toBeNull();
    expect(submitted.mcp.servers[0]).toMatchObject({
      command: '',
      url: 'https://mcp.example.com/events',
      headers: { Authorization: 'test-token' },
    });
    expect(submitted.mcp.servers[0].args).toEqual([
      'server.js',
      '--config={"a":1,"b":2}',
      ' padded ',
      '',
    ]);
  });

  it('rejects non-string MCP headers before submitting a mounted form', async () => {
    const config = makeConfig();
    conversations$.set(
      new Map([
        ['c1', observable({ id: 'c1', data: { id: 'c1', log: [] }, chatConfig: config })],
      ]) as never
    );

    const { result } = renderHook(() => useConversationSettings('c1'));
    await waitFor(() => expect(result.current.chatConfig).toBeTruthy());

    act(() => {
      result.current.form.setValue('mcp.servers.0.headers', {
        Authorization: 123,
      } as unknown as Record<string, string>);
    });

    const onInvalid = jest.fn();
    await act(async () => {
      await result.current.form.handleSubmit(result.current.onSubmit, onInvalid)();
    });

    expect(onInvalid).toHaveBeenCalledTimes(1);
    expect(onInvalid.mock.calls[0][0].mcp.servers[0].headers.Authorization).toMatchObject({
      type: 'invalid_type',
    });
    expect(updateChatConfig).not.toHaveBeenCalled();
  });

  describe('when inheriting global MCP', () => {
    const inherited_mcp = {
      enabled: true,
      auto_start: false,
      servers: [{ name: 'search', enabled: true }],
    };
    const mount = async () => {
      const { mcp: _mcp, ...rest } = makeConfig();
      const config = { ...rest, inherited_mcp } as ChatConfig;
      conversations$.set(
        new Map([
          ['c1', observable({ id: 'c1', data: { id: 'c1', log: [] }, chatConfig: config })],
        ]) as never
      );
      const { result } = renderHook(() => useConversationSettings('c1'));
      await waitFor(() => expect(result.current.form.getValues('mcp.enabled')).toBe(true));
      return result;
    };

    it('submits an explicit disable when the switch is turned off', async () => {
      const result = await mount();
      act(() => result.current.form.setValue('mcp.enabled', false));
      await act(async () => {
        await result.current.form.handleSubmit(result.current.onSubmit)();
      });

      expect(updateChatConfig.mock.calls[0][1].mcp).toEqual({
        enabled: false,
        auto_start: false,
        servers: [],
      });
      const saved = conversations$.get('c1')?.chatConfig.peek();
      expect(saved?.mcp.enabled).toBe(false);
      expect(saved).not.toHaveProperty('inherited_mcp');
    });

    it('omits mcp after the switch is toggled back', async () => {
      const result = await mount();
      act(() => result.current.form.setValue('mcp.enabled', false));
      act(() => result.current.form.setValue('mcp.enabled', true));
      await act(async () => {
        await result.current.form.handleSubmit(result.current.onSubmit)();
      });

      expect(updateChatConfig.mock.calls[0][1]).not.toHaveProperty('mcp');
    });

    it('reloads the inherited state after a workspace change', async () => {
      const reloaded = {
        ...makeConfig(),
        mcp: undefined,
        inherited_mcp: { ...inherited_mcp, enabled: false },
      };
      const getChatConfig = jest.fn().mockResolvedValue(reloaded);
      const client = { updateChatConfig, getConversation, getChatConfig };
      getClient.mockReturnValue(client);
      mockedUseApi.mockReturnValue({
        api: client as never,
        getClient,
      } as never);
      const result = await mount();
      act(() => result.current.form.setValue('chat.workspace', '/tmp/other'));
      await act(async () => {
        await result.current.form.handleSubmit(result.current.onSubmit)();
      });

      expect(getChatConfig).toHaveBeenCalledWith('c1');
      await waitFor(() => expect(result.current.form.getValues('mcp.enabled')).toBe(false));
    });
  });
});
