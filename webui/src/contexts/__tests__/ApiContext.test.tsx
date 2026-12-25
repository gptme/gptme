import '@testing-library/jest-dom';
import { act, render, waitFor } from '@testing-library/react';
import { observable } from '@legendapp/state';
import { QueryClient } from '@tanstack/react-query';
import {
  ApiProvider,
  resetAutoConnectStateForTests,
  shouldSkipHostedLoopbackAutoConnect,
  useApi,
} from '../ApiContext';
import type { ConnectionProbeResult } from '@/utils/api';

const mockCheckConnection = jest.fn();
const mockSetConnected = jest.fn();
const mockGetConnectionConfigFromSources = jest.fn();
const mockProcessConnectionFromHash = jest.fn();
const mockGetClientForServer = jest.fn();
const mockGetClientForServerConfig = jest.fn();
const mockGetPrimaryClient = jest.fn();
const mockGetActiveServer = jest.fn();
const mockUpdateServer = jest.fn();
const mockSetActiveServer = jest.fn();
const mockAddServer = jest.fn();
const mockConnectServer = jest.fn();
const mockUseTauriServerStatus = jest.fn();
const mockIsTauriEnvironment = jest.fn();
const mockToastSuccess = jest.fn();
const mockToastError = jest.fn();

const isConnected$ = observable(false);
const lastConnectionResult$ = observable<ConnectionProbeResult | null>(null);

const mockClient = {
  isConnected$,
  lastConnectionResult$,
  checkConnection: (...args: unknown[]) => mockCheckConnection(...args),
  setConnected: (...args: [boolean]) => mockSetConnected(...args),
};

jest.mock('@/utils/connectionConfig', () => ({
  getConnectionConfigFromSources: (...args: unknown[]) =>
    mockGetConnectionConfigFromSources(...args),
  processConnectionFromHash: (...args: unknown[]) => mockProcessConnectionFromHash(...args),
}));

jest.mock('@/stores/servers', () => ({
  serverRegistry$: jest.requireActual('@legendapp/state').observable({
    activeServerId: 'server-1',
    connectedServerIds: [],
    servers: [
      {
        id: 'server-1',
        name: 'Local',
        baseUrl: 'http://127.0.0.1:5700',
        authToken: null,
        useAuthToken: false,
        createdAt: 0,
        lastUsedAt: 0,
      },
    ],
  }),
  getActiveServer: () => mockGetActiveServer(),
  updateServer: (...args: unknown[]) => mockUpdateServer(...args),
  addServer: (...args: unknown[]) => mockAddServer(...args),
  setActiveServer: (...args: unknown[]) => mockSetActiveServer(...args),
  connectServer: (...args: unknown[]) => mockConnectServer(...args),
}));

jest.mock('@/stores/serverClients', () => ({
  getClientForServer: (...args: unknown[]) => mockGetClientForServer(...args),
  getClientForServerConfig: (...args: unknown[]) => mockGetClientForServerConfig(...args),
  getPrimaryClient: () => mockGetPrimaryClient(),
}));

jest.mock('@/hooks/useTauriServerStatus', () => ({
  useTauriServerStatus: () => mockUseTauriServerStatus(),
}));

jest.mock('@/utils/tauri', () => ({
  isTauriEnvironment: () => mockIsTauriEnvironment(),
}));

jest.mock('@legendapp/state/react', () => ({
  use$: (obs: { get: () => unknown }) => obs.get(),
}));

jest.mock('sonner', () => ({
  toast: {
    success: (...args: unknown[]) => mockToastSuccess(...args),
    error: (...args: unknown[]) => mockToastError(...args),
  },
}));

function setActiveServerBaseUrl(baseUrl: string) {
  const { serverRegistry$ } = jest.requireMock('@/stores/servers') as {
    serverRegistry$: { set: (value: unknown) => void };
  };

  serverRegistry$.set({
    activeServerId: 'server-1',
    connectedServerIds: [],
    servers: [
      {
        id: 'server-1',
        name: 'Server',
        baseUrl,
        authToken: null,
        useAuthToken: false,
        createdAt: 0,
        lastUsedAt: 0,
      },
    ],
  });
}

function applyMockServerUpdate(id: string, updates: Record<string, unknown>) {
  const { serverRegistry$ } = jest.requireMock('@/stores/servers') as {
    serverRegistry$: {
      get: () => {
        servers: Array<Record<string, unknown>>;
      };
      set: (value: unknown) => void;
    };
  };
  const registry = serverRegistry$.get();
  serverRegistry$.set({
    ...registry,
    servers: registry.servers.map((server) =>
      server.id === id ? { ...server, ...updates } : server
    ),
  });
}

function getActiveServerBaseUrl() {
  const { serverRegistry$ } = jest.requireMock('@/stores/servers') as {
    serverRegistry$: { get: () => { servers: Array<{ baseUrl: string }> } };
  };

  return serverRegistry$.get().servers[0].baseUrl;
}

function renderProvider() {
  const queryClient = new QueryClient();
  return render(
    <ApiProvider queryClient={queryClient}>
      <div>child</div>
    </ApiProvider>
  );
}

describe('ApiProvider mobile auto-connect', () => {
  beforeEach(() => {
    window.history.replaceState(null, '', '/');
    jest.clearAllMocks();
    // The auto-connect loop keeps its timer, budget and in-flight probe in module
    // scope (one loop per app). Reset it so a test never inherits a previous
    // render's attempt count or an unsettled probe.
    resetAutoConnectStateForTests();
    isConnected$.set(false);
    lastConnectionResult$.set(null);
    setActiveServerBaseUrl('http://127.0.0.1:5700');

    mockSetConnected.mockImplementation((connected: boolean) => {
      isConnected$.set(connected);
    });
    mockCheckConnection.mockResolvedValue(true);
    mockGetPrimaryClient.mockReturnValue(mockClient);
    mockGetClientForServer.mockReturnValue(mockClient);
    mockGetClientForServerConfig.mockReturnValue(mockClient);
    mockUpdateServer.mockImplementation(applyMockServerUpdate);
    mockGetActiveServer.mockImplementation(() => {
      const { serverRegistry$ } = jest.requireMock('@/stores/servers') as {
        serverRegistry$: { get: () => { servers: unknown[] } };
      };

      return serverRegistry$.get().servers[0] ?? null;
    });
    // Dynamic mock that reads from current registry state
    mockGetConnectionConfigFromSources.mockImplementation(() => {
      const currentUrl = getActiveServerBaseUrl();
      return {
        baseUrl: currentUrl,
        authToken: null,
        useAuthToken: false,
      };
    });
    mockProcessConnectionFromHash.mockResolvedValue({
      baseUrl: getActiveServerBaseUrl(),
      authToken: null,
      useAuthToken: false,
    });
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: false,
      managesLocalServer: false,
      serverStatus: {
        running: false,
        port: 5700,
        port_available: false,
        manages_local_server: false,
      },
    });
    mockIsTauriEnvironment.mockReturnValue(true);
  });

  it('auto-connects when a mobile client already has a remote server configured', async () => {
    setActiveServerBaseUrl('https://bob.example.com');

    renderProvider();

    await waitFor(() => {
      expect(mockCheckConnection).toHaveBeenCalledTimes(1);
    });
  });

  it('skips the initial auto-connect when mobile is still pointed at the default local URL', async () => {
    renderProvider();

    await waitFor(() => {
      expect(mockGetPrimaryClient).toHaveBeenCalled();
    });

    expect(mockCheckConnection).not.toHaveBeenCalled();
  });

  it('syncs the default local URL to the Tauri-managed server port before auto-connect', async () => {
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: false,
      managesLocalServer: true,
      serverStatus: {
        running: true,
        port: 5712,
        port_available: false,
        manages_local_server: true,
      },
    });

    renderProvider();

    // Verify: the sync effect triggers updateServer with the Tauri-managed port
    await waitFor(() => {
      expect(mockUpdateServer).toHaveBeenCalledWith('server-1', {
        baseUrl: 'http://127.0.0.1:5712',
        sidecarManaged: true,
      });
    });

    // Verify: auto-connect is skipped during the sync (needsTauriServerUrlSync is true)
    expect(mockCheckConnection).not.toHaveBeenCalled();

    // After the sync completes (registry updates), the next render should proceed
    // with auto-connect. This is tested in integration/e2e scenarios where the
    // full reactive chain (update → registry change → component re-render) works.
  });

  it('syncs the rotated sidecar token into a server already on the sidecar port', async () => {
    // A previous launch rewrote the default URL to the sidecar's non-default
    // port and stored that launch's token. This launch's sidecar has a new token.
    const { serverRegistry$ } = jest.requireMock('@/stores/servers') as {
      serverRegistry$: { set: (value: unknown) => void };
    };
    serverRegistry$.set({
      activeServerId: 'server-1',
      connectedServerIds: [],
      servers: [
        {
          id: 'server-1',
          name: 'Local',
          baseUrl: 'http://127.0.0.1:5712',
          authToken: 'previous-launch-token',
          useAuthToken: true,
          createdAt: 0,
          lastUsedAt: 0,
        },
      ],
    });
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: false,
      managesLocalServer: true,
      serverStatus: {
        running: true,
        port: 5712,
        port_available: false,
        manages_local_server: true,
        existing_server_detected: false,
        auth_token: 'sidecar-token',
      },
    });

    renderProvider();

    await waitFor(() => {
      // The marker lets the entry follow the sidecar when the next launch has to
      // use another port; without it the token would look like the user's own.
      expect(mockUpdateServer).toHaveBeenCalledWith('server-1', {
        authToken: 'sidecar-token',
        useAuthToken: true,
        sidecarManaged: true,
      });
    });
  });

  it('follows the sidecar to a new port when the last launch had to use another one', async () => {
    // Last launch the default port was taken, so the app pointed this entry at 5703.
    // This launch the sidecar got 5712, and the old URL must not be left behind.
    const { serverRegistry$ } = jest.requireMock('@/stores/servers') as {
      serverRegistry$: { set: (value: unknown) => void };
    };
    serverRegistry$.set({
      activeServerId: 'server-1',
      connectedServerIds: [],
      servers: [
        {
          id: 'server-1',
          name: 'Local',
          baseUrl: 'http://127.0.0.1:5703',
          authToken: 'previous-launch-token',
          useAuthToken: true,
          sidecarManaged: true,
          createdAt: 0,
          lastUsedAt: 0,
        },
      ],
    });
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: false,
      managesLocalServer: true,
      serverStatus: {
        running: true,
        port: 5712,
        port_available: false,
        manages_local_server: true,
        existing_server_detected: false,
        auth_token: 'sidecar-token',
      },
    });

    renderProvider();

    await waitFor(() => {
      expect(mockUpdateServer).toHaveBeenCalledWith('server-1', {
        baseUrl: 'http://127.0.0.1:5712',
        sidecarManaged: true,
        authToken: 'sidecar-token',
        useAuthToken: true,
      });
    });
  });

  it('switches to the saved entry that already has the sidecar URL', async () => {
    // Moving this entry there would make `updateServer` throw on the duplicate.
    const { serverRegistry$ } = jest.requireMock('@/stores/servers') as {
      serverRegistry$: { set: (value: unknown) => void };
    };
    const entry = { authToken: null, useAuthToken: false, createdAt: 0, lastUsedAt: 0 };
    serverRegistry$.set({
      activeServerId: 'server-1',
      connectedServerIds: [],
      servers: [
        {
          ...entry,
          id: 'server-1',
          name: 'Local',
          baseUrl: 'http://127.0.0.1:5703',
          sidecarManaged: true,
        },
        { ...entry, id: 'server-2', name: 'Mine', baseUrl: 'http://127.0.0.1:5700' },
      ],
    });
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: false,
      managesLocalServer: true,
      serverStatus: {
        running: true,
        port: 5700,
        port_available: false,
        manages_local_server: true,
        existing_server_detected: false,
        auth_token: 'sidecar-token',
      },
    });

    renderProvider();

    await waitFor(() => {
      expect(mockSetActiveServer).toHaveBeenCalledWith('server-2');
    });
    expect(mockConnectServer).toHaveBeenCalledWith('server-2');
    expect(mockUpdateServer).toHaveBeenCalledWith('server-1', { sidecarManaged: false });
    expect(mockUpdateServer).toHaveBeenCalledWith('server-2', { sidecarManaged: true });
    expect(mockUpdateServer).not.toHaveBeenCalledWith(
      'server-1',
      expect.objectContaining({ baseUrl: expect.anything() })
    );
  });

  it('switches to its sidecar entry with the port and token of this launch', async () => {
    // `switchServer` hands `connect` the stored values from the last launch.
    const { serverRegistry$ } = jest.requireMock('@/stores/servers') as {
      serverRegistry$: { set: (value: unknown) => void };
    };
    const entry = { createdAt: 0, lastUsedAt: 0, useAuthToken: true };
    serverRegistry$.set({
      activeServerId: 'server-2',
      connectedServerIds: ['server-2'],
      servers: [
        {
          ...entry,
          id: 'server-1',
          name: 'Local',
          baseUrl: 'http://127.0.0.1:5703',
          authToken: 'previous-launch-token',
          sidecarManaged: true,
        },
        {
          ...entry,
          id: 'server-2',
          name: 'Remote',
          baseUrl: 'https://bob.example.com',
          authToken: 'remote-token',
        },
      ],
    });
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: true,
      managesLocalServer: true,
      serverStatus: {
        running: true,
        port: 5712,
        port_available: false,
        manages_local_server: true,
        existing_server_detected: false,
        auth_token: 'sidecar-token',
      },
    });

    let switchFromProbe!: (serverId: string) => Promise<void>;
    function SwitchProbe() {
      switchFromProbe = useApi().switchServer;
      return null;
    }
    render(
      <ApiProvider queryClient={new QueryClient()}>
        <SwitchProbe />
      </ApiProvider>
    );

    await switchFromProbe('server-1');

    expect(mockGetClientForServerConfig).toHaveBeenCalledWith('server-1', {
      baseUrl: 'http://127.0.0.1:5712',
      authToken: 'sidecar-token',
      useAuthToken: true,
    });
  });

  it('leaves a loopback server alone that the app did not point at its sidecar', async () => {
    setActiveServerBaseUrl('http://127.0.0.1:5703');
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: false,
      managesLocalServer: true,
      serverStatus: {
        running: true,
        port: 5712,
        port_available: false,
        manages_local_server: true,
        existing_server_detected: false,
        auth_token: 'sidecar-token',
      },
    });

    renderProvider();

    await waitFor(() => {
      expect(mockCheckConnection).toHaveBeenCalled();
    });
    expect(mockUpdateServer).not.toHaveBeenCalled();
  });

  it('leaves a 5700 entry the user gave a token alone when the sidecar runs elsewhere', async () => {
    // The sidecar could not take 5700 because the user's own token-protected
    // server holds it. Following the sidecar there would drop their URL and token.
    const { serverRegistry$ } = jest.requireMock('@/stores/servers') as {
      serverRegistry$: { set: (value: unknown) => void };
    };
    serverRegistry$.set({
      activeServerId: 'server-1',
      connectedServerIds: [],
      servers: [
        {
          id: 'server-1',
          name: 'Mine',
          baseUrl: 'http://127.0.0.1:5700',
          authToken: 'user-token',
          useAuthToken: true,
          createdAt: 0,
          lastUsedAt: 0,
        },
      ],
    });
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: false,
      managesLocalServer: true,
      serverStatus: {
        running: true,
        port: 5712,
        port_available: false,
        manages_local_server: true,
        existing_server_detected: false,
        auth_token: 'sidecar-token',
      },
    });

    renderProvider();

    await waitFor(() => {
      expect(mockCheckConnection).toHaveBeenCalled();
    });
    expect(mockUpdateServer).not.toHaveBeenCalled();
  });

  it('takes a port on which the user saved a server with its own token', async () => {
    const { serverRegistry$ } = jest.requireMock('@/stores/servers') as {
      serverRegistry$: { set: (value: unknown) => void };
    };
    const entry = { createdAt: 0, lastUsedAt: 0, useAuthToken: true };
    serverRegistry$.set({
      activeServerId: 'server-1',
      connectedServerIds: [],
      servers: [
        {
          ...entry,
          id: 'server-1',
          name: 'Local',
          baseUrl: 'http://127.0.0.1:5712',
          authToken: 'previous-launch-token',
          sidecarManaged: true,
        },
        {
          ...entry,
          id: 'server-2',
          name: 'Mine',
          baseUrl: 'http://127.0.0.1:5700',
          authToken: 'user-token',
        },
      ],
    });
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: false,
      managesLocalServer: true,
      serverStatus: {
        running: true,
        port: 5700,
        port_available: false,
        manages_local_server: true,
        existing_server_detected: false,
        auth_token: 'sidecar-token',
      },
    });

    renderProvider();

    await waitFor(() => {
      expect(mockUpdateServer).toHaveBeenCalledWith('server-1', {
        baseUrl: 'http://127.0.0.1:5700',
        sidecarManaged: true,
        authToken: 'sidecar-token',
        useAuthToken: true,
      });
    });
    expect(mockUpdateServer).not.toHaveBeenCalledWith('server-2', expect.anything());
  });

  it('keeps the sidecar marker when the caller passes this launch sidecar URL', async () => {
    // The setup wizard reads the sidecar URL and hands it to `connect`. Without
    // the marker, servers.ts clears it on the URL change and the entry stops
    // following the sidecar to next launch's port.
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: true,
      managesLocalServer: true,
      serverStatus: {
        running: true,
        port: 5712,
        port_available: false,
        manages_local_server: true,
        existing_server_detected: false,
        auth_token: 'sidecar-token',
      },
    });

    let connectFromProbe!: (config?: { baseUrl: string }) => Promise<void>;
    function ConnectProbe() {
      connectFromProbe = useApi().connect;
      return null;
    }
    render(
      <ApiProvider queryClient={new QueryClient()}>
        <ConnectProbe />
      </ApiProvider>
    );

    await connectFromProbe({ baseUrl: 'http://127.0.0.1:5712' });

    expect(mockUpdateServer).toHaveBeenCalledWith(
      'server-1',
      expect.objectContaining({ sidecarManaged: true })
    );
  });

  it('selects the entry that already has the URL instead of throwing on a switch', async () => {
    // Switching back to a saved sidecar entry rewrites its URL to the sidecar's
    // current port. If another entry already has that URL, updateServer rejects
    // the duplicate and the switch used to fail silently.
    const { serverRegistry$ } = jest.requireMock('@/stores/servers') as {
      serverRegistry$: { set: (value: unknown) => void };
    };
    const entry = { createdAt: 0, lastUsedAt: 0, useAuthToken: true };
    serverRegistry$.set({
      activeServerId: 'server-1',
      connectedServerIds: [],
      servers: [
        {
          ...entry,
          id: 'server-1',
          name: 'Local',
          baseUrl: 'http://127.0.0.1:5703',
          sidecarManaged: true,
        },
        {
          ...entry,
          id: 'server-2',
          name: 'Local current',
          baseUrl: 'http://127.0.0.1:5712',
          sidecarManaged: true,
        },
      ],
    });
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: true,
      managesLocalServer: true,
      serverStatus: {
        running: true,
        port: 5712,
        port_available: false,
        manages_local_server: true,
        existing_server_detected: false,
        auth_token: 'sidecar-token',
      },
    });
    // Emulate servers.ts: a URL change onto an existing entry's URL is rejected.
    mockUpdateServer.mockImplementation((id: string, updates: { baseUrl?: string }) => {
      if (id !== 'server-2' && updates.baseUrl) {
        throw new Error(`A server with URL "${updates.baseUrl}" already exists`);
      }
    });

    let connectFromProbe!: (config?: { baseUrl: string }) => Promise<void>;
    function ConnectProbe() {
      connectFromProbe = useApi().connect;
      return null;
    }
    render(
      <ApiProvider queryClient={new QueryClient()}>
        <ConnectProbe />
      </ApiProvider>
    );

    mockCheckConnection.mockResolvedValueOnce(false);
    await expect(connectFromProbe({ baseUrl: 'http://127.0.0.1:5712' })).rejects.toThrow(
      'Failed to connect to API'
    );
    await connectFromProbe({ baseUrl: 'http://127.0.0.1:5712' });

    expect(mockSetActiveServer).toHaveBeenCalledWith('server-2');
    expect(mockConnectServer).toHaveBeenCalledWith('server-2');
    // Resolving means that entry answered, with this launch's token.
    expect(mockGetClientForServerConfig).toHaveBeenCalledWith(
      'server-2',
      expect.objectContaining({ baseUrl: 'http://127.0.0.1:5712', authToken: 'sidecar-token' })
    );
    expect(mockCheckConnection).toHaveBeenCalledTimes(2);
  });

  it('connects with the Tauri-managed URL and token even before the sync effect settles', async () => {
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: true,
      managesLocalServer: true,
      serverStatus: {
        running: true,
        port: 5712,
        port_available: false,
        manages_local_server: true,
        existing_server_detected: false,
        auth_token: 'sidecar-token',
      },
    });

    let connectFromProbe!: () => Promise<void>;
    function ConnectProbe() {
      connectFromProbe = useApi().connect;
      return null;
    }
    const queryClient = new QueryClient();
    render(
      <ApiProvider queryClient={queryClient}>
        <ConnectProbe />
      </ApiProvider>
    );

    await connectFromProbe();

    expect(mockUpdateServer).toHaveBeenCalledWith('server-1', {
      baseUrl: 'http://127.0.0.1:5712',
      sidecarManaged: true,
      authToken: 'sidecar-token',
      useAuthToken: true,
    });
    expect(mockGetClientForServerConfig).toHaveBeenCalledWith('server-1', {
      baseUrl: 'http://127.0.0.1:5712',
      authToken: 'sidecar-token',
      useAuthToken: true,
    });
    expect(mockCheckConnection).toHaveBeenCalledTimes(1);
  });

  it('does not overwrite an independent server credential on manual connect', async () => {
    setActiveServerBaseUrl('http://127.0.0.1:5712');
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: false,
      managesLocalServer: true,
      serverStatus: {
        running: false,
        port: 5712,
        port_available: false,
        manages_local_server: true,
        existing_server_detected: true,
        auth_token: 'sidecar-token',
      },
    });

    let connectFromProbe!: () => Promise<void>;
    function ConnectProbe() {
      connectFromProbe = useApi().connect;
      return null;
    }
    render(
      <ApiProvider queryClient={new QueryClient()}>
        <ConnectProbe />
      </ApiProvider>
    );

    await connectFromProbe();

    expect(mockUpdateServer).not.toHaveBeenCalledWith(
      'server-1',
      expect.objectContaining({ authToken: 'sidecar-token' })
    );
  });

  describe('a 5700 entry with a token when the sidecar runs on another port', () => {
    function saveTokenOn5700(authToken: string) {
      const { serverRegistry$ } = jest.requireMock('@/stores/servers') as {
        serverRegistry$: { get: () => { servers: Record<string, unknown>[] } };
      };
      serverRegistry$.get().servers[0].authToken = authToken;
      serverRegistry$.get().servers[0].useAuthToken = true;
      mockUseTauriServerStatus.mockReturnValue({
        isLoading: false,
        managesLocalServer: true,
        serverStatus: {
          running: true,
          port: 5712,
          port_available: false,
          manages_local_server: true,
          existing_server_detected: false,
          auth_token: 'sidecar-token',
        },
      });
    }

    async function connectWith(config?: { baseUrl: string; authToken: string }) {
      let connect!: ReturnType<typeof useApi>['connect'];
      function ConnectProbe() {
        connect = useApi().connect;
        return null;
      }
      render(
        <ApiProvider queryClient={new QueryClient()}>
          <ConnectProbe />
        </ApiProvider>
      );
      await act(async () => {
        await connect(config);
      });
    }

    it('keeps the user token and URL when connect() is called without a config', async () => {
      saveTokenOn5700('user-token');
      await connectWith();
      expect(mockUpdateServer).not.toHaveBeenCalled();
    });

    it('still follows the sidecar with a token an earlier build of the app saved', async () => {
      saveTokenOn5700('0f'.repeat(32));
      await connectWith();
      expect(mockUpdateServer).toHaveBeenCalledWith(
        'server-1',
        expect.objectContaining({ baseUrl: 'http://127.0.0.1:5712', sidecarManaged: true })
      );
    });

    it('gives the sidecar its own entry instead of writing over the user server', async () => {
      saveTokenOn5700('user-token');
      mockAddServer.mockReturnValue({ id: 'server-app' });
      await connectWith({ baseUrl: 'http://127.0.0.1:5712', authToken: 'sidecar-token' });
      expect(mockAddServer).toHaveBeenCalledWith(
        expect.objectContaining({
          baseUrl: 'http://127.0.0.1:5712',
          authToken: 'sidecar-token',
          sidecarManaged: true,
        })
      );
      expect(mockSetActiveServer).toHaveBeenCalledWith('server-app');
      expect(mockUpdateServer).not.toHaveBeenCalledWith('server-1', expect.anything());
    });
  });

  it('reports a duplicate remote URL instead of switching and dropping the new token', async () => {
    setActiveServerBaseUrl('http://127.0.0.1:5700');
    const { serverRegistry$ } = jest.requireMock('@/stores/servers') as {
      serverRegistry$: { get: () => { servers: Record<string, unknown>[] } };
    };
    serverRegistry$.get().servers.push({
      id: 'server-2',
      name: 'Remote',
      baseUrl: 'https://remote.example.com',
      authToken: 'stale-token',
      useAuthToken: true,
      createdAt: 0,
      lastUsedAt: 0,
    });
    mockUpdateServer.mockImplementation(() => {
      throw new Error('A server with URL "https://remote.example.com" already exists');
    });

    let connect!: ReturnType<typeof useApi>['connect'];
    function ConnectProbe() {
      connect = useApi().connect;
      return null;
    }
    render(
      <ApiProvider queryClient={new QueryClient()}>
        <ConnectProbe />
      </ApiProvider>
    );

    await expect(
      connect({ baseUrl: 'https://remote.example.com', authToken: 'new-token' })
    ).rejects.toThrow(/already exists/);
    expect(mockSetActiveServer).not.toHaveBeenCalledWith('server-2');
  });

  it('does not inject sidecar token when connecting to a remote server from a sidecar-port base', async () => {
    // Active server is on the sidecar port; user calls connect({ baseUrl: remote })
    // The sidecar token must NOT leak into the remote connection.
    setActiveServerBaseUrl('http://127.0.0.1:5712');
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: false,
      managesLocalServer: true,
      serverStatus: {
        running: true,
        port: 5712,
        port_available: false,
        manages_local_server: true,
        existing_server_detected: false,
        auth_token: 'sidecar-token',
      },
    });

    let connectFromProbe!: (config: { baseUrl: string }) => Promise<void>;
    function ConnectProbe() {
      connectFromProbe = useApi().connect;
      return null;
    }
    render(
      <ApiProvider queryClient={new QueryClient()}>
        <ConnectProbe />
      </ApiProvider>
    );

    // The mount effect may have synced the token to the sidecar URL (correct behaviour).
    // Clear the mock so we only assert on what connect() does for the remote URL.
    mockUpdateServer.mockClear();
    mockGetClientForServerConfig.mockClear();

    await connectFromProbe({ baseUrl: 'https://remote.example.com' });

    expect(mockUpdateServer).not.toHaveBeenCalledWith(
      'server-1',
      expect.objectContaining({ authToken: 'sidecar-token' })
    );
    expect(mockGetClientForServerConfig).not.toHaveBeenCalledWith(
      'server-1',
      expect.objectContaining({ authToken: 'sidecar-token' })
    );
  });

  it('drops a stored sidecar token when connecting to a remote server', async () => {
    // The registry already holds the sidecar token (synced earlier); connect()
    // to a remote URL without credentials must not let the client inherit it.
    setActiveServerBaseUrl('http://127.0.0.1:5712');
    const { serverRegistry$ } = jest.requireMock('@/stores/servers') as {
      serverRegistry$: { get: () => { servers: Record<string, unknown>[] } };
    };
    serverRegistry$.get().servers[0].authToken = 'sidecar-token';
    serverRegistry$.get().servers[0].useAuthToken = true;
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: false,
      managesLocalServer: true,
      serverStatus: {
        running: true,
        port: 5712,
        port_available: false,
        manages_local_server: true,
        existing_server_detected: false,
        auth_token: 'sidecar-token',
      },
    });

    let connectFromProbe!: (config: { baseUrl: string }) => Promise<void>;
    function ConnectProbe() {
      connectFromProbe = useApi().connect;
      return null;
    }
    render(
      <ApiProvider queryClient={new QueryClient()}>
        <ConnectProbe />
      </ApiProvider>
    );

    mockUpdateServer.mockClear();
    mockGetClientForServerConfig.mockClear();

    await connectFromProbe({ baseUrl: 'https://remote.example.com' });

    expect(mockUpdateServer).toHaveBeenCalledWith(
      'server-1',
      expect.objectContaining({
        baseUrl: 'https://remote.example.com',
        authToken: null,
        useAuthToken: false,
      })
    );
    expect(mockGetClientForServerConfig).toHaveBeenCalledWith(
      'server-1',
      expect.objectContaining({ baseUrl: 'https://remote.example.com', authToken: null })
    );
    expect(mockGetClientForServerConfig).not.toHaveBeenCalledWith(
      'server-1',
      expect.objectContaining({ authToken: 'sidecar-token' })
    );
  });

  it('uses the latest rendered server snapshot when an imperative store read lags', async () => {
    setActiveServerBaseUrl('http://127.0.0.1:5712');
    mockGetActiveServer.mockReturnValue({
      id: 'server-1',
      name: 'Local',
      baseUrl: 'http://127.0.0.1:5700',
      authToken: null,
      useAuthToken: false,
      createdAt: 0,
      lastUsedAt: 0,
    });
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: false,
      managesLocalServer: true,
      serverStatus: {
        running: true,
        port: 5712,
        port_available: false,
        manages_local_server: true,
        existing_server_detected: false,
        auth_token: 'sidecar-token',
      },
    });

    let connectFromProbe!: (config: {
      baseUrl: string;
      authToken: string;
      useAuthToken: true;
    }) => Promise<void>;
    function ConnectProbe() {
      connectFromProbe = useApi().connect;
      return null;
    }
    const queryClient = new QueryClient();
    render(
      <ApiProvider queryClient={queryClient}>
        <ConnectProbe />
      </ApiProvider>
    );

    await connectFromProbe({
      baseUrl: 'http://127.0.0.1:5712',
      authToken: 'sidecar-token',
      useAuthToken: true,
    });

    expect(mockGetClientForServerConfig).toHaveBeenCalledWith('server-1', {
      baseUrl: 'http://127.0.0.1:5712',
      authToken: 'sidecar-token',
      useAuthToken: true,
    });
  });

  it('preserves an explicit request to clear authentication', async () => {
    setActiveServerBaseUrl('https://bob.example.com');

    let connectFromProbe!: (config: { authToken: null; useAuthToken: false }) => Promise<void>;
    function ConnectProbe() {
      connectFromProbe = useApi().connect;
      return null;
    }
    const queryClient = new QueryClient();
    render(
      <ApiProvider queryClient={queryClient}>
        <ConnectProbe />
      </ApiProvider>
    );

    await connectFromProbe({ authToken: null, useAuthToken: false });

    expect(mockGetClientForServerConfig).toHaveBeenCalledWith('server-1', {
      baseUrl: 'https://bob.example.com',
      authToken: null,
      useAuthToken: false,
    });
  });

  it('connects a newly selected server instead of the previous render snapshot', async () => {
    const selectedServer = {
      id: 'server-2',
      name: 'Remote',
      baseUrl: 'https://remote.example.com',
      authToken: 'remote-token',
      useAuthToken: true,
      createdAt: 1,
      lastUsedAt: 1,
    };
    const { serverRegistry$ } = jest.requireMock('@/stores/servers') as {
      serverRegistry$: {
        get: () => {
          activeServerId: string;
          connectedServerIds: string[];
          servers: Array<Record<string, unknown>>;
        };
        set: (value: unknown) => void;
      };
    };
    const registry = serverRegistry$.get();
    serverRegistry$.set({
      ...registry,
      servers: [...registry.servers, selectedServer],
    });
    mockSetActiveServer.mockImplementation((serverId: string) => {
      serverRegistry$.set({ ...serverRegistry$.get(), activeServerId: serverId });
    });

    let switchServerFromProbe!: (serverId: string) => Promise<void>;
    function SwitchServerProbe() {
      switchServerFromProbe = useApi().switchServer;
      return null;
    }
    const queryClient = new QueryClient();
    render(
      <ApiProvider queryClient={queryClient}>
        <SwitchServerProbe />
      </ApiProvider>
    );

    await switchServerFromProbe(selectedServer.id);

    expect(mockUpdateServer).toHaveBeenCalledWith(selectedServer.id, {
      baseUrl: selectedServer.baseUrl,
      authToken: selectedServer.authToken,
      useAuthToken: selectedServer.useAuthToken,
    });
    expect(mockGetClientForServerConfig).toHaveBeenCalledWith(selectedServer.id, {
      baseUrl: selectedServer.baseUrl,
      authToken: selectedServer.authToken,
      useAuthToken: selectedServer.useAuthToken,
    });
    expect(mockUpdateServer).not.toHaveBeenCalledWith(
      'server-1',
      expect.objectContaining({ baseUrl: selectedServer.baseUrl })
    );
  });

  it('stops retrying after a 401 (token required, not transient)', async () => {
    setActiveServerBaseUrl('http://127.0.0.1:5799');

    mockCheckConnection.mockImplementation(async () => {
      lastConnectionResult$.set({
        ok: false,
        url: 'http://127.0.0.1:5799/api/v2/conversations?limit=1',
        reason: 'http_error',
        status: 401,
        message:
          'Server is running but requires a bearer token. Paste the token printed by gptme-server.',
      });
      return false;
    });

    renderProvider();

    await waitFor(() => {
      expect(mockCheckConnection).toHaveBeenCalledTimes(1);
    });

    await new Promise((resolve) => setTimeout(resolve, 1500));

    expect(mockCheckConnection).toHaveBeenCalledTimes(1);
  });

  it('stops retrying after a CORS failure (permanent, not transient)', async () => {
    setActiveServerBaseUrl('https://bob.example.com');

    // Simulate Chrome's Private Network Access / CORS rejection — a hosted webapp
    // trying to reach a localhost server, or a misconfigured server CORS policy.
    // These do not recover by retrying within the session.
    mockCheckConnection.mockImplementation(async () => {
      lastConnectionResult$.set({
        ok: false,
        url: 'https://bob.example.com',
        reason: 'cors',
        message: 'CORS/PNA error',
      });
      return false;
    });

    renderProvider();

    await waitFor(() => {
      expect(mockCheckConnection).toHaveBeenCalledTimes(1);
    });

    // Wait past the would-be first retry (INITIAL_RETRY_DELAY = 1000ms)
    await new Promise((resolve) => setTimeout(resolve, 1500));

    expect(mockCheckConnection).toHaveBeenCalledTimes(1);
  });

  it('CORS stop toast names the tried URL and the browser origin', async () => {
    setActiveServerBaseUrl('https://bob.example.com');

    mockCheckConnection.mockImplementation(async () => {
      lastConnectionResult$.set({
        ok: false,
        url: 'https://bob.example.com/api/v2/conversations?limit=1',
        reason: 'cors',
        message: 'CORS/PNA error',
      });
      return false;
    });

    renderProvider();

    await waitFor(() => {
      expect(mockToastError).toHaveBeenCalledTimes(1);
    });
    const toastText = String(mockToastError.mock.calls[0][0]);
    expect(toastText).toContain('https://bob.example.com/api/v2/conversations?limit=1');
    expect(toastText).toContain(window.location.origin);
  });

  it('keeps retrying on transient network failures', async () => {
    setActiveServerBaseUrl('https://bob.example.com');

    // Generic network failure (server starting up, transient connectivity)
    // should still retry — the user shouldn't have to manually reconnect.
    mockCheckConnection.mockImplementation(async () => {
      lastConnectionResult$.set({
        ok: false,
        url: 'https://bob.example.com',
        reason: 'network',
        message: 'Could not reach server',
      });
      return false;
    });

    renderProvider();

    await waitFor(() => {
      expect(mockCheckConnection).toHaveBeenCalledTimes(1);
    });

    // Wait past the first retry delay (1000ms)
    await waitFor(
      () => {
        expect(mockCheckConnection).toHaveBeenCalledTimes(2);
      },
      { timeout: 2000 }
    );
  });

  it('manual retry during auto-connect probes now and keeps the remaining retries', async () => {
    setActiveServerBaseUrl('https://bob.example.com');
    mockCheckConnection.mockImplementation(async () => {
      lastConnectionResult$.set({
        ok: false,
        url: 'https://bob.example.com',
        reason: 'network',
        message: 'Could not reach server',
      });
      return false;
    });

    let retryFromProbe!: () => Promise<void>;
    let autoConnecting$!: { get: () => boolean };
    function RetryProbe() {
      const ctx = useApi();
      retryFromProbe = ctx.retryConnection;
      autoConnecting$ = ctx.isAutoConnecting$;
      return null;
    }
    render(
      <ApiProvider queryClient={new QueryClient()}>
        <RetryProbe />
      </ApiProvider>
    );

    await waitFor(() => expect(mockCheckConnection).toHaveBeenCalledTimes(1));

    // The user clicks "Retry connection" while the server is still starting.
    await act(async () => {
      await retryFromProbe();
    });
    expect(mockCheckConnection).toHaveBeenCalledTimes(2);
    // That probe failed too, but the loop must still be alive...
    expect(autoConnecting$.get()).toBe(true);

    // ...so the server is picked up once it comes up.
    mockCheckConnection.mockResolvedValue(true);
    await waitFor(() => expect(isConnected$.get()).toBe(true), { timeout: 4000 });
    expect(autoConnecting$.get()).toBe(false);
  });

  it.each([
    { attempt: 'initial', connected: true },
    { attempt: 'initial', connected: false },
    { attempt: 'tenth', connected: true },
  ] as const)(
    'manual retry joins the $attempt probe in flight (connected: $connected)',
    async ({ attempt, connected }) => {
      jest.useFakeTimers();
      setActiveServerBaseUrl('https://bob.example.com');
      const failProbe = async () => {
        lastConnectionResult$.set({
          ok: false,
          url: 'https://bob.example.com',
          reason: 'network',
          message: 'Could not reach server',
        });
        return false;
      };
      let resolveProbe!: (value: boolean) => void;
      const holdProbe = () =>
        new Promise<boolean>((resolve) => {
          resolveProbe = resolve;
        });
      mockCheckConnection.mockImplementation(attempt === 'initial' ? holdProbe : failProbe);

      let retryFromProbe!: () => Promise<void>;
      let autoConnecting$!: { get: () => boolean };
      function RetryProbe() {
        const ctx = useApi();
        retryFromProbe = ctx.retryConnection;
        autoConnecting$ = ctx.isAutoConnecting$;
        return null;
      }
      render(
        <ApiProvider queryClient={new QueryClient()}>
          <RetryProbe />
        </ApiProvider>
      );
      await waitFor(() => expect(mockCheckConnection).toHaveBeenCalledTimes(1));

      if (attempt === 'tenth') {
        for (let i = 0; i < 8; i++) {
          await act(async () => {
            await retryFromProbe();
          });
        }
        mockCheckConnection.mockImplementation(holdProbe);
        await act(async () => {
          await jest.advanceTimersByTimeAsync(30000);
        });
        mockToastError.mockClear();
      }
      const probes = attempt === 'initial' ? 1 : 10;
      expect(mockCheckConnection).toHaveBeenCalledTimes(probes);

      let retried = false;
      let retry!: Promise<void>;
      await act(async () => {
        retry = retryFromProbe().then(() => {
          retried = true;
        });
      });
      expect(mockCheckConnection).toHaveBeenCalledTimes(probes);
      expect(retried).toBe(false);

      await act(async () => {
        if (!connected) await failProbe();
        resolveProbe(connected);
        await retry;
      });
      if (connected) {
        expect(mockSetConnected).toHaveBeenCalledWith(true);
        expect(mockToastSuccess).toHaveBeenCalledTimes(1);
        expect(mockToastError).not.toHaveBeenCalled();
        expect(autoConnecting$.get()).toBe(false);
      } else {
        expect(mockToastError).toHaveBeenCalledTimes(1);
        expect(mockToastError).toHaveBeenCalledWith(
          expect.stringContaining('Could not reach server')
        );
        // The loop carries on with its normal first back-off.
        mockCheckConnection.mockImplementation(failProbe);
        await act(async () => {
          await jest.advanceTimersByTimeAsync(1000);
        });
        expect(mockCheckConnection).toHaveBeenCalledTimes(probes + 1);
        expect(mockToastError).toHaveBeenCalledTimes(1);
      }
    }
  );

  it.each(['initial', 'tenth'] as const)(
    'a server restart replaces the %s probe in flight and restarts the budget',
    async (attempt) => {
      jest.useFakeTimers();
      setActiveServerBaseUrl('https://bob.example.com');
      const failProbe = async () => {
        lastConnectionResult$.set({
          ok: false,
          url: 'https://bob.example.com',
          reason: 'network',
          message: 'Could not reach server',
        });
        return false;
      };
      let resolveStaleProbe!: (value: boolean) => void;
      const holdProbe = () =>
        new Promise<boolean>((resolve) => {
          resolveStaleProbe = resolve;
        });
      mockCheckConnection.mockImplementation(attempt === 'initial' ? holdProbe : failProbe);

      let ctx!: ReturnType<typeof useApi>;
      function RetryProbe() {
        ctx = useApi();
        return null;
      }
      render(
        <ApiProvider queryClient={new QueryClient()}>
          <RetryProbe />
        </ApiProvider>
      );
      await waitFor(() => expect(mockCheckConnection).toHaveBeenCalledTimes(1));

      if (attempt === 'tenth') {
        for (let i = 0; i < 8; i++) {
          await act(async () => {
            await ctx.retryConnection();
          });
        }
        mockCheckConnection.mockImplementation(holdProbe);
        await act(async () => {
          await jest.advanceTimersByTimeAsync(30000);
        });
      }
      const probes = attempt === 'initial' ? 1 : 10;
      expect(mockCheckConnection).toHaveBeenCalledTimes(probes);

      // The server was just launched and is not accepting requests yet.
      mockCheckConnection.mockImplementation(failProbe);
      const toastErrorsBeforeRestart = mockToastError.mock.calls.length;
      await act(async () => {
        await ctx.restartAutoConnect();
      });
      expect(mockCheckConnection).toHaveBeenCalledTimes(probes + 1);
      // A failed probe during the server's boot window is expected, not a
      // user-visible failure: the restart path must stay silent and let the
      // loop keep retrying.
      expect(mockToastError).toHaveBeenCalledTimes(toastErrorsBeforeRestart);

      // The pre-launch probe failing late must not end the new loop.
      await act(async () => {
        resolveStaleProbe(false);
      });
      expect(ctx.isAutoConnecting$.get()).toBe(true);

      mockCheckConnection.mockResolvedValue(true);
      await act(async () => {
        await jest.advanceTimersByTimeAsync(1000);
      });
      expect(mockCheckConnection).toHaveBeenCalledTimes(probes + 2);
      expect(mockSetConnected).toHaveBeenCalledWith(true);
    }
  );

  it('a manual retry joins the new probe, never a superseded one', async () => {
    setActiveServerBaseUrl('https://old.example.com');
    let resolveOldProbe!: (value: boolean) => void;
    const holdOldProbe = () =>
      new Promise<boolean>((resolve) => {
        resolveOldProbe = resolve;
      });
    mockCheckConnection.mockImplementation(holdOldProbe);

    let ctx!: ReturnType<typeof useApi>;
    function RetryProbe() {
      ctx = useApi();
      return null;
    }
    const queryClient = new QueryClient();
    const tree = () => (
      <ApiProvider queryClient={queryClient}>
        <RetryProbe />
      </ApiProvider>
    );
    const view = render(tree());
    await waitFor(() => expect(mockCheckConnection).toHaveBeenCalledTimes(1));

    // The target changes while the first probe is in flight: the old iteration is
    // superseded and a new probe starts for the new client.
    let resolveNewProbe!: (value: boolean) => void;
    const holdNewProbe = () =>
      new Promise<boolean>((resolve) => {
        resolveNewProbe = resolve;
      });
    mockCheckConnection.mockImplementation(holdNewProbe);
    act(() => setActiveServerBaseUrl('https://new.example.com'));
    view.rerender(tree());
    await waitFor(() => expect(mockCheckConnection).toHaveBeenCalledTimes(2));

    // A retry now must wait on the new probe, not the superseded one.
    let retried = false;
    let retry!: Promise<void>;
    await act(async () => {
      retry = ctx.retryConnection().then(() => {
        retried = true;
      });
    });

    await act(async () => {
      resolveOldProbe(true);
    });
    expect(retried).toBe(false);
    expect(mockSetConnected).not.toHaveBeenCalledWith(true);

    await act(async () => {
      resolveNewProbe(true);
      await retry;
    });
    expect(mockSetConnected).toHaveBeenCalledWith(true);
    // The joined probe was a manual retry, so the user gets one success toast.
    expect(mockToastSuccess).toHaveBeenCalledTimes(1);
  });

  it('drops the old probe when switching to a server that skips auto-connect', async () => {
    setActiveServerBaseUrl('https://bob.example.com');
    let resolveOldProbe!: (value: boolean) => void;
    mockCheckConnection.mockImplementation(
      () =>
        new Promise<boolean>((resolve) => {
          resolveOldProbe = resolve;
        })
    );
    let ctx!: ReturnType<typeof useApi>;
    function RetryProbe() {
      ctx = useApi();
      return null;
    }
    const queryClient = new QueryClient();
    const tree = () => (
      <ApiProvider queryClient={queryClient}>
        <RetryProbe />
      </ApiProvider>
    );
    const view = render(tree());
    await waitFor(() => expect(mockCheckConnection).toHaveBeenCalledTimes(1));

    // Remote-only mobile pointed at the default local URL: no new loop starts.
    act(() => setActiveServerBaseUrl('http://127.0.0.1:5700'));
    view.rerender(tree());
    expect(ctx.isAutoConnecting$.get()).toBe(false);

    mockCheckConnection.mockResolvedValue(false);
    await act(async () => {
      await ctx.retryConnection().catch(() => {});
    });
    expect(mockCheckConnection).toHaveBeenCalledTimes(2);

    await act(async () => {
      resolveOldProbe(true);
    });
    expect(mockSetConnected).not.toHaveBeenCalledWith(true);
  });

  it.each([
    { reason: 'network', message: 'Could not reach server' },
    { reason: 'timeout', message: 'Connection timed out' },
    { reason: 'http_error', status: 403, message: '403 Forbidden' },
    { reason: 'parse_error', message: 'Invalid JSON response' },
    { reason: 'cors', message: 'CORS/PNA error' },
    { reason: 'http_error', status: 401, message: 'Bearer token required' },
  ] as const)('reports a manual retry failure once: $message', async (failure) => {
    setActiveServerBaseUrl('https://bob.example.com');
    // Start a transient auto-connect loop silently, then fail the user's retry
    // with each structured failure. Permanent failures must not double-toast.
    mockCheckConnection.mockImplementation(async () => {
      lastConnectionResult$.set({
        ok: false,
        url: 'https://bob.example.com/api/v2/conversations?limit=1',
        reason: 'network',
        message: 'Could not reach server',
      });
      return false;
    });
    let retryFromProbe!: () => Promise<void>;
    function RetryProbe() {
      retryFromProbe = useApi().retryConnection;
      return null;
    }
    render(
      <ApiProvider queryClient={new QueryClient()}>
        <RetryProbe />
      </ApiProvider>
    );
    await waitFor(() => expect(mockCheckConnection).toHaveBeenCalledTimes(1));
    expect(mockToastError).not.toHaveBeenCalled();

    mockCheckConnection.mockImplementation(async () => {
      lastConnectionResult$.set({
        ok: false,
        url: 'https://bob.example.com/api/v2/conversations?limit=1',
        ...failure,
      });
      return false;
    });
    await act(async () => {
      await retryFromProbe();
    });
    expect(mockCheckConnection).toHaveBeenCalledTimes(2);
    expect(mockToastError).toHaveBeenCalledTimes(1);
    expect(mockToastError).toHaveBeenCalledWith(
      expect.stringContaining('https://bob.example.com/api/v2/conversations?limit=1')
    );
    expect(mockToastError).toHaveBeenCalledWith(expect.stringContaining(failure.message));
    if (failure.reason === 'http_error' && failure.status === 403) {
      expect(mockToastError).toHaveBeenCalledWith(
        expect.stringContaining('check auth token / permissions')
      );
    }
  });

  it.each([true, false])(
    'ends the exhausted budget immediately (last retry manual: %s)',
    async (manual) => {
      jest.useFakeTimers();
      setActiveServerBaseUrl('https://bob.example.com');
      mockCheckConnection.mockImplementation(async () => {
        lastConnectionResult$.set({
          ok: false,
          url: 'https://bob.example.com',
          reason: 'network',
          message: 'Could not reach server',
        });
        return false;
      });

      let retryFromProbe!: () => Promise<void>;
      let autoConnecting$!: { get: () => boolean };
      function RetryProbe() {
        const ctx = useApi();
        retryFromProbe = ctx.retryConnection;
        autoConnecting$ = ctx.isAutoConnecting$;
        return null;
      }
      render(
        <ApiProvider queryClient={new QueryClient()}>
          <RetryProbe />
        </ApiProvider>
      );

      await waitFor(() => expect(mockCheckConnection).toHaveBeenCalledTimes(1));
      // Reach attempt nine, then exhaust the budget with either kind of retry.
      for (let i = 0; i < 8; i++) {
        await act(async () => {
          await retryFromProbe();
        });
      }
      await act(async () => {
        if (manual) await retryFromProbe();
        else await jest.advanceTimersByTimeAsync(30000);
      });
      expect(mockCheckConnection).toHaveBeenCalledTimes(10);
      expect(mockToastError).toHaveBeenCalledTimes(9);
      expect(mockToastError).toHaveBeenLastCalledWith(
        manual
          ? expect.stringContaining('Could not reach server')
          : 'Unable to connect to gptme server after multiple attempts'
      );
      expect(autoConnecting$.get()).toBe(false);
      await act(async () => {
        await jest.advanceTimersByTimeAsync(31000);
      });
      expect(mockToastError).toHaveBeenCalledTimes(9);
      expect(mockCheckConnection).toHaveBeenCalledTimes(10);
      expect(autoConnecting$.get()).toBe(false);

      // The server is back; one more click must reach it.
      mockCheckConnection.mockResolvedValue(true);
      await act(async () => {
        await retryFromProbe();
      });
      expect(mockCheckConnection).toHaveBeenCalledTimes(11);
    }
  );
});

describe('ApiProvider auth code exchange', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    isConnected$.set(false);
    lastConnectionResult$.set(null);
    setActiveServerBaseUrl('http://127.0.0.1:5700');
    mockGetPrimaryClient.mockReturnValue(mockClient);
    mockGetClientForServer.mockReturnValue(mockClient);
    mockGetActiveServer.mockReturnValue(null);
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: false,
      managesLocalServer: false,
      serverStatus: null,
    });
    mockIsTauriEnvironment.mockReturnValue(false);
  });

  function GateProbe() {
    const { isExchangingAuthCode } = useApi();
    return <div data-testid="gate">{String(isExchangingAuthCode)}</div>;
  }

  it('drops the bootstrap gate after the exchange, before the connection probe finishes', async () => {
    window.history.replaceState(null, '', '/#code=test-code');

    // Connection probe that never resolves on its own — simulates the slow
    // round-trips to a (possibly waking) instance.
    let resolveConnection!: (value: boolean) => void;
    mockCheckConnection.mockImplementation(
      () =>
        new Promise<boolean>((resolve) => {
          resolveConnection = resolve;
        })
    );
    mockProcessConnectionFromHash.mockImplementation(async () => {
      // Real implementation cleans the code fragment from the URL.
      window.history.replaceState(null, '', '/');
      return {
        baseUrl: 'https://instance.example.com',
        authToken: 'user-token',
        useAuthToken: true,
      };
    });

    const queryClient = new QueryClient();
    const { getByTestId } = render(
      <ApiProvider queryClient={queryClient}>
        <GateProbe />
      </ApiProvider>
    );

    // Once connect() starts probing, the gate must already be down: the chat
    // shell renders while the probe runs in the background.
    await waitFor(() => {
      expect(mockCheckConnection).toHaveBeenCalled();
    });
    expect(getByTestId('gate')).toHaveTextContent('false');

    // Let connect() run to completion before teardown so its state updates
    // (setConnected, invalidateQueries, toast) don't fire after unmount.
    resolveConnection(true);
    await waitFor(() => {
      expect(mockSetConnected).toHaveBeenCalledWith(true);
    });
    window.history.replaceState(null, '', '/');
  });
});

describe('shouldSkipHostedLoopbackAutoConnect', () => {
  it('skips loopback auto-connect on hosted browser origins', () => {
    expect(
      shouldSkipHostedLoopbackAutoConnect('http://127.0.0.1:5700', 'https://chat.gptme.org', false)
    ).toBe(true);
  });

  it('keeps loopback auto-connect for localhost dev origins', () => {
    expect(
      shouldSkipHostedLoopbackAutoConnect('http://127.0.0.1:5700', 'http://localhost:4173', false)
    ).toBe(false);
  });

  it('does not skip non-loopback targets', () => {
    expect(
      shouldSkipHostedLoopbackAutoConnect(
        'https://bob.example.com',
        'https://chat.gptme.org',
        false
      )
    ).toBe(false);
  });

  it('does not skip when running in Tauri (isTauri=true)', () => {
    expect(
      shouldSkipHostedLoopbackAutoConnect('http://127.0.0.1:5700', 'https://chat.gptme.org', true)
    ).toBe(false);
  });
});

// Restore the clock even when a fake-timer regression assertion fails.
afterEach(() => {
  jest.useRealTimers();
});
