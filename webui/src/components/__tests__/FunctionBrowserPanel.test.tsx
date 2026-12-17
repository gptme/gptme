import { act, fireEvent, render, renderHook, screen, waitFor } from '@testing-library/react';
import { FunctionBrowserPanel } from '../FunctionBrowserPanel';
import { PanelActiveContext } from '@/contexts/PanelActiveContext';
import { useToolsApi } from '@/utils/toolsApi';
import { serverRegistry$ } from '@/stores/servers';
import type { ConversationToolsResponse, Tool } from '@/types/tool';

const mockGetClient = jest.fn();
jest.mock('@/contexts/ApiContext', () => ({
  useApi: () => ({ getClient: mockGetClient }),
}));

const tool: Tool = {
  name: 'docs.search',
  desc: 'Search documentation',
  instructions: 'Search the docs server',
  block_types: [],
  is_mcp: true,
  is_available: false,
  disabled_by_default: false,
  parameters: [],
  enabled: true,
  model_exposed: true,
  native_name: 'docs__search',
};

function snapshot(overrides: Partial<ConversationToolsResponse> = {}): ConversationToolsResponse {
  return {
    conversation_id: 'conv-1',
    tools: [tool],
    state: 'last_generation',
    observed_at: '2026-12-01T10:00:00Z',
    model: 'test-model',
    tool_format: 'tool',
    ...overrides,
  };
}

function response(data: ConversationToolsResponse): Response {
  return { ok: true, json: async () => data } as Response;
}

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason: Error) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

const mockFetch = jest.fn();
const originalFetch = global.fetch;

beforeEach(() => {
  jest.clearAllMocks();
  global.fetch = mockFetch;
  serverRegistry$.servers.set(
    ['primary', 'other', 'one', 'two'].map((id) => ({
      id,
      name: id,
      baseUrl: id === 'other' ? 'https://other.example' : 'http://localhost:5700',
      authToken: 'first',
      useAuthToken: true,
      createdAt: 0,
      lastUsedAt: 0,
    }))
  );
  mockGetClient.mockImplementation((serverId?: string) => ({
    baseUrl: serverId === 'other' ? 'https://other.example' : 'http://localhost:5700',
    authHeader: 'Bearer first',
  }));
  mockFetch.mockResolvedValue(response(snapshot()));
});

afterEach(() => {
  global.fetch = originalFetch;
  jest.useRealTimers();
});

it('explains unavailable ACP observations without attributing old tools or asking for another generation', async () => {
  mockFetch.mockResolvedValue(
    response(
      snapshot({
        state: 'unavailable',
        reason: 'Tool observations are unavailable for ACP-backed conversations.',
        tools: [],
        observed_at: null,
        model: null,
        tool_format: null,
      })
    )
  );
  render(<FunctionBrowserPanel conversationId="conv-1" />);
  expect(
    await screen.findAllByText('Tool observations are unavailable for ACP-backed conversations.')
  ).not.toHaveLength(0);
  expect(screen.queryByText(/Run a generation/)).not.toBeInTheDocument();
  expect(screen.queryByText('docs.search')).not.toBeInTheDocument();
  expect(screen.queryByText('Model: test-model')).not.toBeInTheDocument();
});

it('returns the full response and scopes requests to conversation, server and auth', async () => {
  const controller = new AbortController();
  const { result, rerender } = renderHook(
    ({ conversationId, serverId }) => useToolsApi(conversationId, serverId),
    { initialProps: { conversationId: 'conv/one', serverId: 'other' } }
  );
  expect(await result.current.listTools(controller.signal)).toEqual(snapshot());
  expect(mockGetClient).toHaveBeenLastCalledWith('other');
  expect(mockFetch).toHaveBeenLastCalledWith(
    'https://other.example/api/v2/conversations/conv%2Fone/tools',
    expect.objectContaining({
      headers: { Authorization: 'Bearer first' },
      signal: controller.signal,
    })
  );
  const previous = result.current.listTools;
  mockGetClient.mockReturnValue({ baseUrl: 'https://other.example', authHeader: 'Bearer second' });
  rerender({ conversationId: 'conv-two', serverId: 'other' });
  expect(result.current.listTools).not.toBe(previous);
  await result.current.listTools();
  expect(mockFetch).toHaveBeenLastCalledWith(
    'https://other.example/api/v2/conversations/conv-two/tools',
    expect.objectContaining({ headers: { Authorization: 'Bearer second' } })
  );
});

it('shows verified native MCP exposure, aliases and generation metadata, not registered availability', async () => {
  render(<FunctionBrowserPanel conversationId="conv-1" serverId="other" />);
  expect(await screen.findByText('1 registered in last generation')).toBeInTheDocument();
  expect(await screen.findByText('docs__search')).toBeInTheDocument();
  expect(screen.getAllByText('enabled')).toHaveLength(2);
  expect(screen.getAllByText('model exposed')).toHaveLength(2);
  expect(screen.queryByText('unavailable')).not.toBeInTheDocument();
  expect(screen.getByText('Model: test-model')).toBeInTheDocument();
  expect(screen.getByText('Tool format: tool')).toBeInTheDocument();
  expect(screen.getByText('Observed: 2026-12-01T10:00:00Z')).toBeInTheDocument();
  fireEvent.change(screen.getByPlaceholderText('Search tools…'), { target: { value: 'docs__' } });
  expect(screen.getByRole('button', { name: /docs.search/ })).toBeInTheDocument();
});

it('shows disabled reasons, distinguishes function-only enabled tools and unknown exposure', async () => {
  mockFetch.mockResolvedValue(
    response(
      snapshot({
        tools: [
          {
            ...tool,
            enabled: false,
            model_exposed: false,
            unavailable_reason: 'Not loaded by configuration',
          },
          { ...tool, name: 'function-only', model_exposed: false },
          { ...tool, name: 'unknown', enabled: null, model_exposed: null },
        ],
      })
    )
  );
  render(<FunctionBrowserPanel conversationId="conv-1" />);
  expect(await screen.findByText('Not loaded by configuration')).toBeInTheDocument();
  expect(screen.getAllByText('disabled')).toHaveLength(2);
  fireEvent.click(screen.getByRole('button', { name: /function-only/ }));
  expect(screen.getAllByText('enabled')).toHaveLength(2);
  expect(screen.getAllByText('not model exposed')).toHaveLength(3);
  fireEvent.click(screen.getByRole('button', { name: /unknown/ }));
  expect(screen.getAllByText('model exposure unknown')).toHaveLength(2);
  expect(screen.getAllByText('enabled unknown')).toHaveLength(2);
  expect(screen.getAllByText('disabled')).toHaveLength(1);
});

it.each(['markdown', 'xml'])('does not call %s tools unexposed to the model', async (format) => {
  mockFetch.mockResolvedValue(
    response(snapshot({ tool_format: format, tools: [{ ...tool, model_exposed: false }] }))
  );
  render(<FunctionBrowserPanel conversationId="conv-1" />);
  await waitFor(() => expect(screen.getAllByText('no native schema')).toHaveLength(2));
  expect(screen.queryByText('not model exposed')).not.toBeInTheDocument();
});

it('explains no verified palette before initialization and never falls back to the global catalog', async () => {
  mockFetch.mockResolvedValue(
    response(
      snapshot({
        state: 'not_initialized',
        tools: [],
        observed_at: null,
        model: null,
        tool_format: null,
      })
    )
  );
  render(<FunctionBrowserPanel conversationId="new" />);
  expect(await screen.findByText(/Run a generation to observe/)).toBeInTheDocument();
  expect(screen.queryByText(/registered in last generation/)).not.toBeInTheDocument();
  expect(screen.queryByText('docs.search')).not.toBeInTheDocument();
  expect(mockFetch).toHaveBeenCalledTimes(1);
  expect(mockFetch.mock.calls[0][0]).toBe('http://localhost:5700/api/v2/conversations/new/tools');
});

it('labels stale snapshots as predating saved configuration changes', async () => {
  mockFetch.mockResolvedValue(response(snapshot({ state: 'stale' })));
  render(<FunctionBrowserPanel conversationId="conv-1" />);
  expect(
    await screen.findByText(/Stale snapshot: last generation predates saved configuration/)
  ).toBeInTheDocument();
  expect(screen.getByText('1 registered in last generation')).toBeInTheDocument();
});

it('refreshes manually, on focus/online and every 10 seconds, and cleans up on unmount', async () => {
  jest.useFakeTimers();
  mockFetch.mockResolvedValueOnce(response(snapshot({ state: 'not_initialized', tools: [] })));
  const { unmount } = render(<FunctionBrowserPanel conversationId="conv-1" />);
  await act(async () => {});
  expect(screen.getByText(/Run a generation to observe/)).toBeInTheDocument();
  await act(async () => {
    jest.advanceTimersByTime(10_000);
  });
  expect(screen.getByText('1 registered in last generation')).toBeInTheDocument();
  await act(async () => {
    fireEvent.click(screen.getByRole('button', { name: 'Refresh' }));
  });
  await act(async () => {
    window.dispatchEvent(new Event('focus'));
  });
  await act(async () => {
    window.dispatchEvent(new Event('online'));
  });
  expect(mockFetch).toHaveBeenCalledTimes(5);
  unmount();
  await act(async () => {
    jest.advanceTimersByTime(20_000);
    window.dispatchEvent(new Event('focus'));
    window.dispatchEvent(new Event('online'));
  });
  expect(mockFetch).toHaveBeenCalledTimes(5);
});

it('clears prior details on conversation, server and auth changes and aborts on unmount', async () => {
  const { rerender, unmount } = render(<FunctionBrowserPanel conversationId="conv-1" />);
  await screen.findByText('docs__search');
  const pending = deferred<Response>();
  mockFetch.mockReturnValue(pending.promise);
  rerender(<FunctionBrowserPanel conversationId="conv-2" />);
  expect(screen.queryByText('docs__search')).not.toBeInTheDocument();
  const conversationSignal = mockFetch.mock.calls[1][1].signal as AbortSignal;
  rerender(<FunctionBrowserPanel conversationId="conv-2" serverId="other" />);
  expect(conversationSignal.aborted).toBe(true);
  const serverSignal = mockFetch.mock.calls[2][1].signal as AbortSignal;
  expect(mockFetch.mock.calls[2][0]).toBe(
    'https://other.example/api/v2/conversations/conv-2/tools'
  );
  await act(async () => {
    pending.resolve(response(snapshot()));
  });
  await screen.findByText('docs__search');
  mockFetch.mockReturnValue(new Promise(() => {}));
  mockGetClient.mockReturnValue({ baseUrl: 'https://other.example', authHeader: 'Bearer changed' });
  rerender(<FunctionBrowserPanel conversationId="conv-2" serverId="other" />);
  expect(screen.queryByText('docs__search')).not.toBeInTheDocument();
  expect(serverSignal.aborted).toBe(false); // Completed requests need no cancellation.
  const authSignal = mockFetch.mock.calls[3][1].signal as AbortSignal;
  expect(mockFetch.mock.calls[3][1].headers).toEqual({ Authorization: 'Bearer changed' });
  unmount();
  expect(authSignal.aborted).toBe(true);
});

it.each(['resolve', 'reject'] as const)(
  'ignores out-of-order %s from an aborted request',
  async (settle) => {
    const old = deferred<Response>();
    mockFetch.mockReturnValueOnce(old.promise);
    const { rerender } = render(<FunctionBrowserPanel conversationId="old" />);
    const signal = mockFetch.mock.calls[0][1].signal as AbortSignal;
    rerender(<FunctionBrowserPanel conversationId="new" serverId="other" />);
    await screen.findByText('docs__search');
    expect(signal.aborted).toBe(true);
    await act(async () => {
      if (settle === 'resolve')
        old.resolve(response(snapshot({ tools: [{ ...tool, name: 'obsolete' }] })));
      else old.reject(new Error('obsolete failure'));
    });
    expect(screen.queryByText('obsolete')).not.toBeInTheDocument();
    expect(screen.queryByText('obsolete failure')).not.toBeInTheDocument();
    expect(screen.getByText('docs__search')).toBeInTheDocument();
  }
);

it('aborts superseded refresh requests and surfaces current request errors', async () => {
  const pending = deferred<Response>();
  mockFetch.mockReturnValueOnce(pending.promise);
  render(<FunctionBrowserPanel conversationId="conv-1" />);
  const signal = mockFetch.mock.calls[0][1].signal as AbortSignal;
  mockFetch.mockResolvedValueOnce({ ok: false, status: 403 });
  fireEvent.click(screen.getByRole('button', { name: 'Refresh' }));
  expect(signal.aborted).toBe(true);
  expect(await screen.findByText('Failed to load tools (403)')).toBeInTheDocument();
  await act(async () => {
    pending.reject(new Error('old network failure'));
  });
  expect(screen.queryByText('old network failure')).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole('button', { name: 'Refresh' }));
  await waitFor(() => expect(screen.getByText('docs__search')).toBeInTheDocument());
});

it('invalidates server identity even when URL and credentials are identical', async () => {
  mockGetClient.mockReturnValue({ baseUrl: 'https://shared.example', authHeader: 'Bearer same' });
  const { rerender } = render(<FunctionBrowserPanel conversationId="conv-1" serverId="one" />);
  await screen.findByText('docs__search');
  mockFetch.mockReturnValue(new Promise(() => {}));
  rerender(<FunctionBrowserPanel conversationId="conv-1" serverId="two" />);
  expect(screen.queryByText('docs__search')).not.toBeInTheDocument();
  expect(mockFetch).toHaveBeenCalledTimes(2);
});

it('clears the palette and never reads the primary server after its owner is removed', async () => {
  render(<FunctionBrowserPanel conversationId="conv-1" serverId="other" />);
  await screen.findByText('docs__search');
  mockGetClient.mockReturnValue({ baseUrl: 'http://localhost:5700', authHeader: 'Bearer primary' });
  const configured = serverRegistry$.servers.peek();
  act(() => serverRegistry$.servers.set(configured.filter((server) => server.id !== 'other')));
  expect(
    await screen.findByText('The server for this conversation is missing.')
  ).toBeInTheDocument();
  expect(screen.queryByText('docs__search')).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole('button', { name: 'Refresh' }));
  expect(mockFetch).toHaveBeenCalledTimes(1);
});

it('bounds polling to one in-flight request instead of continually aborting slow responses', async () => {
  jest.useFakeTimers();
  mockFetch.mockReturnValue(new Promise(() => {}));
  const { unmount } = render(<FunctionBrowserPanel conversationId="conv-1" />);
  const signal = mockFetch.mock.calls[0][1].signal as AbortSignal;
  await act(async () => {
    jest.advanceTimersByTime(30_000);
  });
  expect(mockFetch).toHaveBeenCalledTimes(1);
  expect(signal.aborted).toBe(false);
  unmount();
  expect(signal.aborted).toBe(true);
});

it('does not refetch on window focus or online while the panel is hidden, and reloads on return', async () => {
  const view = (active: boolean) => (
    <PanelActiveContext.Provider value={active}>
      <FunctionBrowserPanel conversationId="conv-1" />
    </PanelActiveContext.Provider>
  );
  const { rerender } = render(view(true));
  await act(async () => {});
  expect(mockFetch).toHaveBeenCalledTimes(1);

  rerender(view(false));
  await act(async () => {
    window.dispatchEvent(new Event('focus'));
    window.dispatchEvent(new Event('online'));
  });
  expect(mockFetch).toHaveBeenCalledTimes(1);

  rerender(view(true));
  await act(async () => {});
  expect(mockFetch).toHaveBeenCalledTimes(2);
});

it('does not abort a slow in-flight request when the panel is reactivated', async () => {
  const slow = deferred<Response>();
  mockFetch.mockReset();
  mockFetch.mockReturnValueOnce(slow.promise);
  const view = (active: boolean) => (
    <PanelActiveContext.Provider value={active}>
      <FunctionBrowserPanel conversationId="conv-1" />
    </PanelActiveContext.Provider>
  );
  const { rerender } = render(view(true));
  await act(async () => {});
  expect(mockFetch).toHaveBeenCalledTimes(1);

  rerender(view(false));
  rerender(view(true));
  await act(async () => {});
  expect(mockFetch).toHaveBeenCalledTimes(1);
  expect((mockFetch.mock.calls[0][1] as RequestInit).signal?.aborted).toBe(false);

  await act(async () => slow.resolve(response(snapshot())));
});
