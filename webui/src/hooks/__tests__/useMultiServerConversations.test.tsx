import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { renderHook, waitFor } from '@testing-library/react';
import type { ReactNode } from 'react';
import { serverRegistry$ } from '@/stores/servers';
import { DEFAULT_SERVER_CONFIG } from '@/types/servers';
import { getClientForServer } from '@/stores/serverClients';
import { useSecondaryServerConversations } from '../useMultiServerConversations';

jest.mock('@/stores/serverClients', () => ({
  getClientForServer: jest.fn(),
}));

let mockIsEmbeddedMode = false;
jest.mock('@/utils/viteEnv', () => ({
  isViteDev: false,
  get isEmbeddedMode() {
    return mockIsEmbeddedMode;
  },
}));

const mockGetClientForServer = getClientForServer as jest.MockedFunction<typeof getClientForServer>;

/** A pooled client that, like the real ApiClient, refuses to list until probed. */
function makeClient(reachable: boolean) {
  let connected = false;
  return {
    isConnected$: { get: () => connected },
    checkConnection: jest.fn(async () => {
      connected = reachable;
      return reachable;
    }),
    getConversationsPaginated: jest.fn(async () => {
      if (!connected) throw new Error('Not connected to API');
      return { conversations: [{ id: 'shared-id', name: 'Secondary chat' }], next_cursor: null };
    }),
  };
}

function wrapperFor(queryClient: QueryClient) {
  return ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
  );
}

function persistSecondaryAsConnected() {
  // Registry as rehydrated from localStorage after a reload: the secondary is
  // still listed as connected, but its pooled client has never been probed.
  serverRegistry$.set({
    servers: [
      { ...DEFAULT_SERVER_CONFIG, id: 'primary', createdAt: 0, lastUsedAt: 0 },
      {
        ...DEFAULT_SERVER_CONFIG,
        id: 'secondary',
        name: 'Secondary',
        baseUrl: 'http://127.0.0.1:5901',
        createdAt: 1,
        lastUsedAt: 1,
      },
    ],
    activeServerId: 'primary',
    connectedServerIds: ['primary', 'secondary'],
  });
}

describe('useSecondaryServerConversations', () => {
  beforeEach(() => {
    serverRegistry$.set({
      servers: [
        {
          ...DEFAULT_SERVER_CONFIG,
          id: 'primary',
          createdAt: 0,
          lastUsedAt: 0,
        },
      ],
      activeServerId: 'primary',
      connectedServerIds: ['primary'],
    });
  });

  it('keeps unchanged combined query results referentially stable', () => {
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    const wrapper = ({ children }: { children: ReactNode }) => (
      <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
    );

    const { result, rerender } = renderHook(() => useSecondaryServerConversations(), {
      wrapper,
    });
    const initialConversations = result.current.secondaryConversations;

    rerender();

    expect(result.current.secondaryConversations).toBe(initialConversations);
  });

  it('probes a persisted secondary client before listing its conversations', async () => {
    persistSecondaryAsConnected();
    const client = makeClient(true);
    mockGetClientForServer.mockReturnValue(client as never);
    const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });

    const { result } = renderHook(() => useSecondaryServerConversations(), {
      wrapper: wrapperFor(queryClient),
    });

    await waitFor(() => expect(result.current.secondaryConversations).toHaveLength(1));
    expect(client.checkConnection).toHaveBeenCalledTimes(1);
    expect(result.current.secondaryConversations[0]).toMatchObject({
      id: 'shared-id',
      serverId: 'secondary',
      serverName: 'Secondary',
    });
  });

  it('lists nothing when the connection probe throws', async () => {
    persistSecondaryAsConnected();
    const client = makeClient(false);
    client.checkConnection.mockRejectedValueOnce(new Error('network down'));
    mockGetClientForServer.mockReturnValue(client as never);
    const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });

    const { result } = renderHook(() => useSecondaryServerConversations(), {
      wrapper: wrapperFor(queryClient),
    });

    await waitFor(() => expect(result.current.isLoading).toBe(false));
    expect(client.getConversationsPaginated).not.toHaveBeenCalled();
    expect(result.current.secondaryConversations).toEqual([]);
  });

  it('lists nothing for an unreachable persisted secondary without fetching', async () => {
    persistSecondaryAsConnected();
    const client = makeClient(false);
    mockGetClientForServer.mockReturnValue(client as never);
    const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });

    const { result } = renderHook(() => useSecondaryServerConversations(), {
      wrapper: wrapperFor(queryClient),
    });

    await waitFor(() => expect(result.current.isLoading).toBe(false));
    expect(client.checkConnection).toHaveBeenCalledTimes(1);
    expect(client.getConversationsPaginated).not.toHaveBeenCalled();
    expect(result.current.secondaryConversations).toEqual([]);
  });

  describe('implicit Local preset after another server becomes primary', () => {
    function setRegistry(authToken: string | null = null) {
      serverRegistry$.set({
        servers: [
          { ...DEFAULT_SERVER_CONFIG, authToken, id: 'local', createdAt: 0, lastUsedAt: 0 },
          {
            id: 'cloud',
            name: 'Cloud',
            baseUrl: 'https://fleet.example.com',
            authToken: 'token',
            useAuthToken: true,
            createdAt: 1,
            lastUsedAt: 1,
          },
        ],
        activeServerId: 'cloud',
        connectedServerIds: ['local', 'cloud'],
      });
    }

    function renderSecondary() {
      const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
      return renderHook(() => useSecondaryServerConversations(), {
        wrapper: wrapperFor(queryClient),
      });
    }

    beforeEach(() => mockGetClientForServer.mockReset());
    afterEach(() => {
      mockIsEmbeddedMode = false;
    });

    it('is neither probed nor counted in a hosted embed', async () => {
      mockIsEmbeddedMode = true;
      setRegistry();

      const { result } = renderSecondary();

      await waitFor(() => expect(result.current.isLoading).toBe(false));
      expect(mockGetClientForServer).not.toHaveBeenCalled();
      expect(result.current.connectedServerCount).toBe(1);
    });

    it.each([
      ['outside embedded mode', false, null],
      ['in a hosted embed once the user gave it a token', true, 'secret'],
    ])('is still listed %s', async (_label, embedded, authToken) => {
      mockIsEmbeddedMode = embedded;
      setRegistry(authToken);
      const client = makeClient(true);
      mockGetClientForServer.mockReturnValue(
        client as unknown as ReturnType<typeof getClientForServer>
      );

      const { result } = renderSecondary();

      await waitFor(() => expect(result.current.secondaryConversations).toHaveLength(1));
      expect(client.checkConnection).toHaveBeenCalled();
      expect(result.current.connectedServerCount).toBe(2);
    });
  });
});
