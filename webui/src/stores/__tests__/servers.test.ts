import { describe, it, expect } from '@jest/globals';
import {
  DEFAULT_SERVER_CONFIG,
  serverIdForUrl,
  type ServerConfig,
  type ServerRegistry,
} from '@/types/servers';
import {
  deriveServerName,
  probeSameOriginServer,
  adoptSameOriginServer,
  getBundledLoopbackOrigin,
  getBundledServerUrl,
  migrateCloudPreset,
  migrateTauriOriginPreset,
  retargetPresetLocalToBundledOrigin,
  addServer,
  findOrCreateServerByUrl,
  getConnectedServers,
  disconnectServer,
  removeServer,
  keepServerCopy,
  updateServer,
  serverRegistry$,
  sameOriginServer$,
} from '../servers';

let mockIsEmbeddedMode = false;
jest.mock('@/utils/viteEnv', () => ({
  isViteDev: false,
  get isEmbeddedMode() {
    return mockIsEmbeddedMode;
  },
}));

describe('same-origin discovery', () => {
  const mockFetch = jest.fn();
  beforeEach(() => mockFetch.mockReset());

  it('probes and returns the mount point when served under a sub-path', async () => {
    mockFetch.mockResolvedValue({
      ok: true,
      json: async () => ({ api_version: 2, message: 'gptme v2 API' }),
    });
    expect(await probeSameOriginServer('https://agent.example', mockFetch, '/chat/')).toBe(
      'https://agent.example/chat'
    );
    expect(mockFetch).toHaveBeenCalledWith('https://agent.example/chat/api/v2', expect.anything());
  });

  it('treats a relative base (extension build) as the root', async () => {
    mockFetch.mockResolvedValue({
      ok: true,
      json: async () => ({ api_version: 2, message: 'gptme v2 API' }),
    });
    expect(await probeSameOriginServer('http://myhost:5700', mockFetch, './')).toBe(
      'http://myhost:5700'
    );
  });

  it('recognizes a non-loopback gptme API without sending stored credentials', async () => {
    mockFetch.mockResolvedValue({
      ok: true,
      json: async () => ({ api_version: 2, message: 'gptme v2 API' }),
    });
    expect(await probeSameOriginServer('http://myhost:5700', mockFetch)).toBe('http://myhost:5700');
    expect(mockFetch).toHaveBeenCalledWith(
      'http://myhost:5700/api/v2',
      expect.objectContaining({
        redirect: 'error',
        credentials: 'same-origin',
      })
    );
  });

  it.each([
    {
      ok: true,
      json: async () => {
        throw new SyntaxError('index.html');
      },
    },
    { ok: true, json: async () => ({ api_version: 2, message: 'another API' }) },
    { ok: true, json: async () => null },
    { ok: false, json: async () => ({ api_version: 2, message: 'gptme v2 API' }) },
  ])('rejects non-gptme responses', async (response) => {
    mockFetch.mockResolvedValue(response);
    expect(await probeSameOriginServer('https://chat.gptme.org', mockFetch)).toBeNull();
  });

  it('falls back on network failure', async () => {
    mockFetch.mockRejectedValue(new TypeError('offline'));
    expect(await probeSameOriginServer('https://example.com', mockFetch)).toBeNull();
  });

  it.each(['tauri://localhost', 'file://localhost', 'null', ''])(
    'never fetches a non-HTTP origin %s',
    async (origin) => {
      expect(await probeSameOriginServer(origin, mockFetch)).toBeNull();
      expect(mockFetch).not.toHaveBeenCalled();
    }
  );

  const makeRegistry = (): ServerRegistry => ({
    activeServerId: 'local',
    connectedServerIds: ['local'],
    servers: [
      {
        id: 'local',
        name: 'Local',
        baseUrl: 'http://127.0.0.1:5700',
        authToken: 'loopback-secret',
        useAuthToken: true,
        sseToken: 'loopback-sse',
        isPreset: true,
        createdAt: 1,
        lastUsedAt: 1,
      },
    ],
  });

  it('replaces Local with the serving host without leaking a different server token', () => {
    const registry = makeRegistry();
    adoptSameOriginServer(registry, 'http://myhost:5700');
    expect(registry.servers).toHaveLength(1);
    expect(registry.servers[0]).toMatchObject({
      name: 'myhost:5700',
      baseUrl: 'http://myhost:5700',
      authToken: null,
      useAuthToken: false,
      sseToken: null,
    });
    expect(registry.activeServerId).toBe('local');
  });

  it('reuses a registered same-origin server and its token instead of creating a duplicate', () => {
    const registry = makeRegistry();
    registry.servers.push({
      ...registry.servers[0],
      id: 'lan',
      name: 'Production',
      isPreset: false,
      baseUrl: 'http://myhost:5700',
      authToken: 'lan-token',
    });
    adoptSameOriginServer(registry, 'http://myhost:5700');
    expect(registry.servers).toHaveLength(1);
    expect(registry.servers[0]).toMatchObject({
      id: 'lan',
      name: 'Production',
      authToken: 'lan-token',
      isPreset: false,
    });
    expect(registry.activeServerId).toBe('lan');
    expect(registry.connectedServerIds).toEqual(['lan']);
  });

  it('moves the default along but keeps the root entry when remounted at a sub-path', async () => {
    const fetcher = jest.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ api_version: 2, message: 'gptme v2 API' }),
    });
    const registry = makeRegistry();
    for (const base of ['/', '/chat/']) {
      const origin = await probeSameOriginServer('https://host.example', fetcher, base);
      adoptSameOriginServer(registry, origin!, '');
      if (base === '/') registry.servers[0].authToken = 'root-secret';
    }
    // A separate server may still run at the root, so it must not be retargeted or dropped.
    expect(registry.servers.map((s) => s.baseUrl)).toEqual([
      'https://host.example',
      'https://host.example/chat',
    ]);
    expect(registry.servers[0]).toMatchObject({ id: 'local', authToken: 'root-secret' });
    expect(registry.activeServerId).toBe(registry.servers[1].id);
    expect(registry.connectedServerIds).toContain(registry.servers[1].id);
  });

  it('keeps both servers when a root and a sub-path deployment share one registry', async () => {
    const fetcher = jest.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ api_version: 2, message: 'gptme v2 API' }),
    });
    const registry = makeRegistry();
    // Each visit must connect to the deployment serving the page, in both directions.
    for (const base of ['/', '/chat/', '/chat/', '/', '/chat/']) {
      const origin = await probeSameOriginServer('https://host.example', fetcher, base);
      adoptSameOriginServer(registry, origin!, '');
      const active = registry.servers.find((s) => s.id === registry.activeServerId);
      expect(active?.baseUrl).toBe(origin);
      expect(registry.connectedServerIds).toContain(registry.activeServerId);
    }
    expect(registry.servers.map((s) => s.baseUrl).sort()).toEqual([
      'https://host.example',
      'https://host.example/chat',
    ]);
  });

  it('hands the default back from a user-added entry that the page adopted', () => {
    const registry = makeRegistry();
    registry.servers[0].baseUrl = 'https://host.example';
    registry.servers.push({
      ...registry.servers[0],
      id: 'added',
      baseUrl: 'https://host.example/chat',
      isPreset: false,
    });
    adoptSameOriginServer(registry, 'https://host.example/chat', '');
    expect(registry.activeServerId).toBe('added');
    adoptSameOriginServer(registry, 'https://host.example', '');
    expect(registry.activeServerId).toBe('local');
    expect(registry.servers.map((s) => s.id)).toEqual(['local', 'added']);
  });

  it.each([
    ['another deployment adopting the default', 'root', 'chat', 'chat', ['chat']],
    ['a choice of a server outside this origin', 'remote', 'chat', 'remote', ['chat', 'remote']],
    [
      'any change after this tab chose another server',
      'root',
      'remote',
      'root',
      ['remote', 'root'],
    ],
  ])('syncing from another tab handles %s', (_, incoming, current, expected, connected) => {
    const entry = (id: string, baseUrl: string, isPreset: boolean) => ({
      ...makeRegistry().servers[0],
      id,
      baseUrl,
      isPreset,
    });
    const registry = (activeServerId: string): ServerRegistry => ({
      activeServerId,
      connectedServerIds: [activeServerId],
      servers: [
        entry('root', 'https://host.example', true),
        entry('chat', 'https://host.example/chat', true),
        entry('remote', 'https://other.example.com', false),
      ],
    });
    const previous = serverRegistry$.peek();
    sameOriginServer$.set('https://host.example/chat');
    serverRegistry$.set(registry(current));
    window.dispatchEvent(
      new StorageEvent('storage', {
        key: 'gptme_servers',
        newValue: JSON.stringify({
          ...registry(incoming),
          connectedServerIds: [current, incoming],
        }),
      })
    );
    expect(serverRegistry$.peek().activeServerId).toBe(expected);
    expect(serverRegistry$.peek().connectedServerIds).toEqual(connected);
    sameOriginServer$.set(null);
    serverRegistry$.set(previous);
  });

  it.each([[['/', '/chat/', '/']], [['/chat/', '/', '/chat/']]])(
    'keeps both loopback deployments and their tokens across visits %j',
    (bases) => {
      const registry = makeRegistry();
      const tokens = new Map<string, string>();
      for (const base of [...bases, ...bases]) {
        const origin = `http://localhost${base.replace(/\/$/, '')}`;
        retargetPresetLocalToBundledOrigin(registry, 'http://localhost', base);
        adoptSameOriginServer(registry, origin, '');
        const active = registry.servers.find((s) => s.id === registry.activeServerId)!;
        expect(active.baseUrl).toBe(origin);
        if (tokens.has(origin)) expect(active.authToken).toBe(tokens.get(origin));
        active.authToken = `token for ${base}`;
        tokens.set(origin, active.authToken);
      }
      expect(registry.servers).toHaveLength(2);
    }
  );

  it('forgets that an entry served the page once its URL is edited', () => {
    const previous = serverRegistry$.peek();
    const registry = makeRegistry();
    registry.servers[0].isPageServer = true;
    serverRegistry$.set(registry);
    updateServer('local', { name: 'Renamed' });
    expect(serverRegistry$.peek().servers[0].isPageServer).toBe(true);
    updateServer('local', { baseUrl: 'http://127.0.0.1:5700/other' });
    expect(serverRegistry$.peek().servers[0].isPageServer).toBeFalsy();
    serverRegistry$.set(previous);
  });

  it.each([
    ['a user-added server on the same origin', 'https://host.example/other', false],
    ['a preset on a different origin', 'https://other.example.com/chat', true],
  ])('keeps %s selected', (_, baseUrl, isPreset) => {
    const registry = makeRegistry();
    registry.servers[0].baseUrl = 'https://host.example';
    registry.servers.push({ ...registry.servers[0], id: 'selected', baseUrl, isPreset });
    registry.activeServerId = 'selected';
    registry.connectedServerIds = ['selected'];
    adoptSameOriginServer(registry, 'https://host.example', '');
    expect(registry.activeServerId).toBe('selected');
    expect(registry.connectedServerIds).toEqual(['selected']);
  });

  it('keeps a stored same-origin token and supports repeated discovery', () => {
    const registry = makeRegistry();
    registry.servers[0].baseUrl = 'http://myhost:5700';
    adoptSameOriginServer(registry, 'http://myhost:5700');
    adoptSameOriginServer(registry, 'http://myhost:5700');
    expect(registry.servers[0].authToken).toBe('loopback-secret');
    expect(registry.servers[0].name).toBe('myhost:5700');
  });

  it('preserves a legacy remote URL marked as a preset', () => {
    const registry = makeRegistry();
    registry.servers[0].baseUrl = 'https://legacy.example.com';
    adoptSameOriginServer(registry, 'http://myhost:5700');
    expect(registry.servers[0]).toMatchObject({
      baseUrl: 'https://legacy.example.com',
      authToken: 'loopback-secret',
    });
    expect(registry.activeServerId).toBe('local');
    expect(registry.servers).toContainEqual(
      expect.objectContaining({ baseUrl: 'http://myhost:5700', authToken: null })
    );
  });

  it.each(['http://myhost:5700', 'http://127.0.0.1:5700'])(
    'keeps an existing serving or retargeted preset %s disconnected when another server is selected',
    (baseUrl) => {
      const registry = makeRegistry();
      registry.servers[0].baseUrl = baseUrl;
      registry.servers.push({
        ...registry.servers[0],
        id: 'custom',
        isPreset: false,
        baseUrl: 'https://other.example.com',
      });
      registry.activeServerId = 'custom';
      registry.connectedServerIds = ['custom'];
      adoptSameOriginServer(registry, 'http://myhost:5700');
      expect(registry.activeServerId).toBe('custom');
      expect(registry.connectedServerIds).toEqual(['custom']);
    }
  );

  it('does not override an explicitly selected remote server', () => {
    const registry = makeRegistry();
    registry.servers.push({
      ...registry.servers[0],
      id: 'custom',
      isPreset: false,
      baseUrl: 'https://other.example.com',
    });
    registry.activeServerId = 'custom';
    adoptSameOriginServer(registry, 'http://myhost:5700');
    expect(registry.activeServerId).toBe('custom');
    expect(registry.servers[1].baseUrl).toBe('https://other.example.com');
  });
});

describe('deriveServerName', () => {
  it('returns "Local" for default-port localhost URLs', () => {
    expect(deriveServerName('http://127.0.0.1')).toBe('Local');
    expect(deriveServerName('http://localhost')).toBe('Local');
    expect(deriveServerName('http://127.0.0.1:80')).toBe('Local');
    expect(deriveServerName('https://localhost:443')).toBe('Local');
  });

  it('disambiguates non-default-port localhost URLs by appending port', () => {
    // Without this, two servers added via #baseUrl= fragments both become "Local",
    // producing duplicate-named entries in the registry. See chat.gptme.org repro
    // in the bug report.
    expect(deriveServerName('http://127.0.0.1:5700')).toBe('Local:5700');
    expect(deriveServerName('http://127.0.0.1:9999')).toBe('Local:9999');
    expect(deriveServerName('http://localhost:8080')).toBe('Local:8080');
  });

  it('uses hostname for default-port remote URLs', () => {
    expect(deriveServerName('https://example.com')).toBe('example.com');
    expect(deriveServerName('http://example.com:80')).toBe('example.com');
    expect(deriveServerName('https://api.example.com:443')).toBe('api.example.com');
  });

  it('appends port for non-default-port remote URLs', () => {
    expect(deriveServerName('https://example.com:8443')).toBe('example.com:8443');
    expect(deriveServerName('http://api.example.com:8080')).toBe('api.example.com:8080');
  });

  it('returns "Server" for malformed URLs', () => {
    expect(deriveServerName('not-a-url')).toBe('Server');
    expect(deriveServerName('')).toBe('Server');
  });
});

describe('retargetPresetLocalToBundledOrigin under a sub-path', () => {
  it('leaves a saved mounted preset and its token alone', () => {
    const registry = {
      servers: [
        {
          id: 'local',
          name: 'Local',
          baseUrl: 'http://localhost/chat',
          authToken: 'secret',
          useAuthToken: true,
          isPreset: true,
          createdAt: 1,
          lastUsedAt: 1,
        },
      ],
      activeServerId: 'local',
      connectedServerIds: ['local'],
    } as unknown as Parameters<typeof retargetPresetLocalToBundledOrigin>[0];
    retargetPresetLocalToBundledOrigin(registry, 'http://localhost', '/chat/');
    expect(registry.servers[0]).toMatchObject({
      baseUrl: 'http://localhost/chat',
      authToken: 'secret',
    });
  });
});

describe('getBundledServerUrl', () => {
  it('appends the mount point, and stays null where there is no bundled server', () => {
    expect(getBundledServerUrl('http://127.0.0.1:5799', '/chat/')).toBe(
      'http://127.0.0.1:5799/chat'
    );
    expect(getBundledServerUrl('http://localhost:5700', '/')).toBe('http://localhost:5700');
    expect(getBundledServerUrl('https://chat.gptme.org', '/chat/')).toBeNull();
  });
});

describe('getBundledLoopbackOrigin', () => {
  it('returns the page origin for a bundled gptme-server loopback port', () => {
    expect(getBundledLoopbackOrigin('http://127.0.0.1:5799')).toBe('http://127.0.0.1:5799');
    expect(getBundledLoopbackOrigin('http://localhost:5700')).toBe('http://localhost:5700');
  });

  it('returns the page origin for default-port loopback (gptme-server on port 80)', () => {
    expect(getBundledLoopbackOrigin('http://localhost')).toBe('http://localhost');
    expect(getBundledLoopbackOrigin('http://127.0.0.1')).toBe('http://127.0.0.1');
  });

  it('ignores hosted pages and Vite/Playwright dev-server ports', () => {
    expect(getBundledLoopbackOrigin('https://chat.gptme.org')).toBeNull();
    expect(getBundledLoopbackOrigin('http://127.0.0.1:5173')).toBeNull();
    expect(getBundledLoopbackOrigin('http://127.0.0.1:4173')).toBeNull();
    expect(getBundledLoopbackOrigin('http://127.0.0.1:5701')).toBeNull();
  });

  it('ignores the Tauri webview origin, which is not a gptme-server', () => {
    // Linux/macOS desktop app; Windows uses http://tauri.localhost (non-loopback host).
    expect(getBundledLoopbackOrigin('tauri://localhost')).toBeNull();
    expect(getBundledLoopbackOrigin('http://tauri.localhost')).toBeNull();
    expect(getBundledLoopbackOrigin('file://localhost')).toBeNull();
  });
});

describe('retargetPresetLocalToBundledOrigin', () => {
  it('rewrites the stock 5700 Local preset to the bundled origin', () => {
    const registry: ServerRegistry = {
      activeServerId: 'local',
      connectedServerIds: ['local'],
      servers: [
        {
          id: 'local',
          name: 'Local',
          baseUrl: 'http://127.0.0.1:5700',
          authToken: null,
          useAuthToken: false,
          isPreset: true,
          createdAt: 1,
          lastUsedAt: 1,
        },
      ],
    };

    retargetPresetLocalToBundledOrigin(registry, 'http://127.0.0.1:5799');
    expect(registry.servers[0].baseUrl).toBe('http://127.0.0.1:5799');
  });

  it('leaves a non-preset or already-matching server alone', () => {
    const registry: ServerRegistry = {
      activeServerId: 'custom',
      connectedServerIds: ['custom'],
      servers: [
        {
          id: 'custom',
          name: 'Local:5700',
          baseUrl: 'http://127.0.0.1:5700',
          authToken: null,
          useAuthToken: false,
          createdAt: 1,
          lastUsedAt: 1,
        },
      ],
    };

    retargetPresetLocalToBundledOrigin(registry, 'http://127.0.0.1:5799');
    expect(registry.servers[0].baseUrl).toBe('http://127.0.0.1:5700');
  });

  it('keeps the Local preset on the sidecar when running inside the Tauri webview', () => {
    const registry: ServerRegistry = {
      activeServerId: 'local',
      connectedServerIds: ['local'],
      servers: [
        {
          id: 'local',
          name: 'Local',
          baseUrl: 'http://127.0.0.1:5700',
          authToken: null,
          useAuthToken: false,
          isPreset: true,
          createdAt: 1,
          lastUsedAt: 1,
        },
      ],
    };

    retargetPresetLocalToBundledOrigin(registry, 'tauri://localhost');
    expect(registry.servers[0].baseUrl).toBe('http://127.0.0.1:5700');
  });
});

describe('migrateCloudPreset', () => {
  it('removes the retired api.gptme.ai cloud preset by URL alone', () => {
    const registry: ServerRegistry = {
      activeServerId: 'stale',
      connectedServerIds: ['stale', 'local'],
      servers: [
        {
          id: 'stale',
          name: 'Cloud',
          baseUrl: 'https://API.GPTME.AI/',
          authToken: 'token',
          useAuthToken: true,
          createdAt: 1,
          lastUsedAt: 1,
        },
        {
          id: 'local',
          name: 'Local',
          baseUrl: 'http://127.0.0.1:5700',
          authToken: null,
          useAuthToken: false,
          createdAt: 2,
          lastUsedAt: 2,
          isPreset: true,
        },
      ],
    };

    migrateCloudPreset(registry);

    expect(registry.servers).toEqual([
      expect.objectContaining({
        id: 'local',
        baseUrl: 'http://127.0.0.1:5700',
      }),
    ]);
  });
});

describe('migrateTauriOriginPreset', () => {
  const makeServer = (over: Partial<ServerRegistry['servers'][number]>) => ({
    id: 'local',
    name: 'Local',
    baseUrl: 'http://127.0.0.1:5700',
    authToken: null,
    useAuthToken: false,
    createdAt: 1,
    lastUsedAt: 1,
    ...over,
  });
  const makeRegistry = (servers: ServerRegistry['servers']): ServerRegistry => ({
    activeServerId: 'local',
    connectedServerIds: ['local'],
    servers,
  });

  it('repairs a Local preset persisted as the Tauri asset origin by an affected release', () => {
    const registry = makeRegistry([
      makeServer({ baseUrl: 'tauri://localhost', isPreset: true, authToken: 'keep-me' }),
    ]);

    migrateTauriOriginPreset(registry);
    expect(registry.servers[0].baseUrl).toBe('http://127.0.0.1:5700');
    expect(registry.servers[0].authToken).toBe('keep-me');
  });

  it('leaves healthy presets and user-defined servers alone', () => {
    const registry = makeRegistry([
      makeServer({ baseUrl: 'http://127.0.0.1:5799', isPreset: true }),
      makeServer({ id: 'custom', baseUrl: 'tauri://localhost' }),
    ]);

    migrateTauriOriginPreset(registry);
    expect(registry.servers[0].baseUrl).toBe('http://127.0.0.1:5799');
    expect(registry.servers[1].baseUrl).toBe('tauri://localhost');
  });
});

describe('implicit Local preset', () => {
  const explicit = {
    name: 'My laptop',
    baseUrl: 'http://127.0.0.1:5700',
    authToken: null,
    useAuthToken: false,
  };

  beforeEach(() => {
    serverRegistry$.set({
      servers: [{ ...DEFAULT_SERVER_CONFIG, id: 'local', createdAt: 0, lastUsedAt: 0 }],
      activeServerId: 'local',
      connectedServerIds: ['local'],
    });
  });
  afterEach(() => {
    mockIsEmbeddedMode = false;
  });

  it('is claimed when a hosted user adds its URL explicitly', () => {
    mockIsEmbeddedMode = true;
    expect(getConnectedServers()).toEqual([]);

    const server = addServer(explicit);

    expect(server).toMatchObject({ id: 'local', name: 'My laptop', isPreset: false });
    expect(serverRegistry$.get().servers).toEqual([server]);
    expect(getConnectedServers()).toEqual([server]);
  });

  it('keeps an explicitly registered Local visible when its old token is cleared', () => {
    mockIsEmbeddedMode = true;
    serverRegistry$.servers[0].authToken.set('old');

    const server = findOrCreateServerByUrl(explicit.baseUrl, {
      authToken: null,
      useAuthToken: false,
    });

    expect(server).toMatchObject({ id: 'local', authToken: null, isPreset: false });
    expect(getConnectedServers()).toEqual([server]);
  });

  it('keeps a token-bearing Local visible when Settings clears its token', () => {
    mockIsEmbeddedMode = true;
    serverRegistry$.servers[0].authToken.set('secret');
    serverRegistry$.servers[0].useAuthToken.set(true);
    expect(getConnectedServers()).toHaveLength(1);

    updateServer('local', { authToken: null, useAuthToken: false });

    expect(serverRegistry$.get().servers[0]).toMatchObject({ authToken: null, isPreset: false });
    expect(getConnectedServers()).toHaveLength(1);
  });

  it('leaves a still-implicit Local untouched by unrelated updates', () => {
    mockIsEmbeddedMode = true;

    updateServer('local', { lastUsedAt: 5 });

    expect(serverRegistry$.get().servers[0].isPreset).toBe(true);
    expect(getConnectedServers()).toEqual([]);
  });

  it.each([undefined, { authToken: null, useAuthToken: false }])(
    'is claimed when explicitly registered by URL (defaults=%p)',
    (defaults) => {
      mockIsEmbeddedMode = true;

      const server = findOrCreateServerByUrl(explicit.baseUrl, defaults);
      const cloud = addServer({ ...explicit, name: 'Cloud', baseUrl: 'https://a.example.com' });
      serverRegistry$.activeServerId.set(cloud.id);
      serverRegistry$.connectedServerIds.set(['local', cloud.id]);

      expect(server).toMatchObject({ id: 'local', isPreset: false });
      expect(getConnectedServers()).toEqual([server, cloud]);
    }
  );

  it.each([
    ['disconnecting', disconnectServer],
    ['removing', removeServer],
  ])('is passed over when %s the primary', (_label, drop) => {
    mockIsEmbeddedMode = true;
    const cloud = addServer({ ...explicit, name: 'Cloud', baseUrl: 'https://a.example.com' });
    const other = addServer({ ...explicit, name: 'Other', baseUrl: 'https://b.example.com' });
    serverRegistry$.connectedServerIds.set(['local', cloud.id, other.id]);
    serverRegistry$.activeServerId.set(cloud.id);

    drop(cloud.id);

    expect(serverRegistry$.get().activeServerId).toBe(other.id);
  });

  it('refuses to remove the last listed server in an embed', () => {
    mockIsEmbeddedMode = true;
    const cloud = addServer({ ...explicit, name: 'Cloud', baseUrl: 'https://a.example.com' });
    serverRegistry$.activeServerId.set(cloud.id);
    serverRegistry$.connectedServerIds.set(['local', cloud.id]);
    const before = structuredClone(serverRegistry$.get());

    expect(() => removeServer(cloud.id)).toThrow('Cannot remove the last server');
    expect(serverRegistry$.get()).toEqual(before);
  });

  it.each([false, true])(
    'allows removing a server with a listed Local fallback (embedded=%s)',
    (embedded) => {
      mockIsEmbeddedMode = embedded;
      if (embedded) addServer(explicit);
      const cloud = addServer({ ...explicit, name: 'Cloud', baseUrl: 'https://a.example.com' });
      serverRegistry$.activeServerId.set(cloud.id);
      serverRegistry$.connectedServerIds.set(['local', cloud.id]);

      removeServer(cloud.id);

      expect(serverRegistry$.get().activeServerId).toBe('local');
      expect(serverRegistry$.get().connectedServerIds).toEqual(['local']);
      expect(serverRegistry$.get().servers).toHaveLength(1);
    }
  );

  it('stays a duplicate outside embedded mode', () => {
    expect(getConnectedServers()).toHaveLength(1);
    expect(() => addServer(explicit)).toThrow('already exists');
  });
});

describe('server ids', () => {
  const instance = {
    name: 'Cloud',
    baseUrl: 'https://fleet.example.com/api/v1/instances/abc',
    authToken: 'token',
    useAuthToken: true,
  };

  beforeEach(() => {
    serverRegistry$.set({
      servers: [{ ...DEFAULT_SERVER_CONFIG, id: 'preset', createdAt: 0, lastUsedAt: 0 }],
      activeServerId: 'preset',
      connectedServerIds: ['preset'],
    });
  });

  it('gives a re-added URL its old id, so conversation links keep working', () => {
    const first = findOrCreateServerByUrl(instance.baseUrl, instance);
    removeServer(first.id);
    const again = findOrCreateServerByUrl(`${instance.baseUrl}/`, instance);
    expect(again.id).toBe(first.id);
    expect(addServer({ ...instance, baseUrl: `${instance.baseUrl}d` }).id).not.toBe(first.id);
  });

  it('gives the page its own server the same id in every new browser', () => {
    const freshPresetId = () => {
      localStorage.clear();
      let id = '';
      jest.isolateModules(() => {
        // eslint-disable-next-line @typescript-eslint/no-require-imports
        id = require('../servers').serverRegistry$.get().activeServerId;
      });
      return id;
    };
    expect(freshPresetId()).toBe(freshPresetId());
  });

  it('gives two deployments on one origin the same ids whichever is visited first', () => {
    const root = 'https://host.example';
    const chat = 'https://host.example/chat';
    const idsAfterVisiting = (...urls: string[]) => {
      const id = serverIdForUrl(DEFAULT_SERVER_CONFIG.baseUrl);
      const registry: ServerRegistry = {
        servers: [{ ...DEFAULT_SERVER_CONFIG, id, createdAt: 0, lastUsedAt: 0 }],
        activeServerId: id,
        connectedServerIds: [id],
      };
      for (const url of urls) {
        adoptSameOriginServer(registry, url, '');
        const active = registry.servers.find((s) => s.id === registry.activeServerId);
        expect(active?.baseUrl).toBe(url);
        const ids = registry.servers.map((s) => s.id);
        expect(ids).toEqual(expect.arrayContaining(registry.connectedServerIds));
      }
      return Object.fromEntries(registry.servers.map((s) => [s.baseUrl, s.id]));
    };
    const ids = idsAfterVisiting(root, chat);
    expect(Object.keys(ids)).toEqual([root, chat]);
    expect(ids[root]).not.toBe(ids[chat]);
    expect(idsAfterVisiting(chat, root)).toEqual(ids);
  });

  it('does not reuse the id of an entry whose URL was edited', () => {
    const first = addServer(instance);
    updateServer(first.id, { baseUrl: 'https://moved.example.com' });
    const second = addServer(instance);
    expect(second.id).not.toBe(first.id);
    expect(serverRegistry$.get().servers.map((s) => s.id)).toEqual(['preset', first.id, second.id]);
  });
});

describe('the desktop app’s own server (sidecarManaged)', () => {
  const entry = (id: string, baseUrl: string, extra: Partial<ServerConfig> = {}): ServerConfig => ({
    id,
    name: id,
    baseUrl,
    authToken: null,
    useAuthToken: false,
    createdAt: 0,
    lastUsedAt: 0,
    ...extra,
  });
  let previous: ServerRegistry;
  beforeEach(() => {
    previous = serverRegistry$.peek();
  });
  afterEach(() => {
    serverRegistry$.set(previous);
  });
  const setServers = (servers: ServerConfig[]) =>
    serverRegistry$.set({ servers, activeServerId: servers[0].id, connectedServerIds: [] });
  const get = (id: string) => serverRegistry$.peek().servers.find((s) => s.id === id)!;

  it('stops following the app’s server once a token is pasted in by hand', () => {
    // Local was marked on 5700; the user then runs their own token-gated server
    // there and pastes its token into Local. The URL does not change.
    setServers([
      entry('local', 'http://127.0.0.1:5700', {
        sidecarManaged: true,
        authToken: 'sidecar-token',
        useAuthToken: true,
      }),
    ]);
    updateServer('local', { authToken: 'users-own_token', useAuthToken: true });
    expect(get('local').sidecarManaged).toBe(false);
    expect(get('local').authToken).toBe('users-own_token');
  });

  it('keeps following the app’s server when the app rotates its own token', () => {
    setServers([
      entry('local', 'http://127.0.0.1:5703', {
        sidecarManaged: true,
        authToken: 'previous-launch-token',
        useAuthToken: true,
      }),
    ]);
    updateServer('local', { authToken: 'sidecar-token', useAuthToken: true, sidecarManaged: true });
    expect(get('local').sidecarManaged).toBe(true);
  });

  it('keeps the user’s URL and token in a copy when the app takes over the entry', () => {
    setServers([
      entry('local', 'http://127.0.0.1:5700', {
        name: 'Local',
        isPreset: true,
        authToken: 'users-own_token',
        useAuthToken: true,
      }),
    ]);

    const appId = keepServerCopy('local')!;
    updateServer(appId, { sidecarManaged: true });
    updateServer(appId, {
      baseUrl: 'http://127.0.0.1:5712',
      authToken: 'sidecar-token',
      sidecarManaged: true,
    });

    const { servers, activeServerId } = serverRegistry$.peek();
    expect(servers).toHaveLength(2);
    expect(activeServerId).toBe(appId);
    expect(get(appId).baseUrl).toBe('http://127.0.0.1:5712');
    expect(get('local')).toMatchObject({
      name: 'Local (previous)',
      baseUrl: 'http://127.0.0.1:5700',
      authToken: 'users-own_token',
      useAuthToken: true,
      isPreset: false,
      sidecarManaged: false,
    });
    expect(appId).not.toBe('local');
  });

  it.each(['local', serverIdForUrl('http://127.0.0.1:5700')])(
    'keeps conversation links and connected state on the user’s server (%s)',
    (id) => {
      setServers([
        entry(id, 'http://127.0.0.1:5700', {
          name: 'Local',
          isPreset: true,
          authToken: 'users-own_token',
          useAuthToken: true,
        }),
      ]);
      serverRegistry$.connectedServerIds.set([id]);

      // The unreadable-probe branch, then the active-sidecar sync effect.
      const appId = keepServerCopy(id) ?? id;
      updateServer(appId, { sidecarManaged: true });
      updateServer(appId, {
        baseUrl: 'http://127.0.0.1:5712',
        authToken: 'sidecar-token',
        useAuthToken: true,
        sidecarManaged: true,
      });

      expect(get(id)).toMatchObject({
        baseUrl: 'http://127.0.0.1:5700',
        authToken: 'users-own_token',
        sidecarManaged: false,
      });
      expect(get(appId)).toMatchObject({
        baseUrl: 'http://127.0.0.1:5712',
        authToken: 'sidecar-token',
        sidecarManaged: true,
      });
      expect(serverRegistry$.peek().activeServerId).toBe(appId);
      expect(serverRegistry$.peek().connectedServerIds).toEqual([id, appId]);
      expect(appId).not.toBe(serverIdForUrl('http://127.0.0.1:5700'));
      expect(new Set(serverRegistry$.peek().servers.map((s) => s.id)).size).toBe(2);
    }
  );

  it('moves onto a port the user saved a server on, and both stay editable', () => {
    setServers([
      entry('local', 'http://127.0.0.1:5703', { sidecarManaged: true }),
      entry('mine', 'http://127.0.0.1:5712', { authToken: 'own', useAuthToken: true }),
    ]);

    updateServer('local', { baseUrl: 'http://127.0.0.1:5712', sidecarManaged: true });
    expect(get('local').baseUrl).toBe('http://127.0.0.1:5712');

    // The settings dialog always submits the URL, also for a rename or a new token.
    updateServer('mine', { name: 'Renamed', baseUrl: 'http://127.0.0.1:5712', authToken: 'x' });
    updateServer('local', { name: 'Local', baseUrl: 'http://127.0.0.1:5712' });
    expect(get('mine')).toMatchObject({ name: 'Renamed', authToken: 'x' });
    expect(get('local')).toMatchObject({ name: 'Local', sidecarManaged: true });
  });

  it('still refuses a duplicate URL between two of the user’s own servers', () => {
    setServers([entry('a', 'http://127.0.0.1:5703'), entry('b', 'https://b.example')]);
    expect(() => updateServer('b', { baseUrl: 'http://127.0.0.1:5703' })).toThrow('already exists');
  });

  it('stops following the app’s server once the URL is edited by hand', () => {
    setServers([entry('local', 'http://127.0.0.1:5703', { sidecarManaged: true })]);
    updateServer('local', { baseUrl: 'http://127.0.0.1:5703', name: 'Same URL' });
    expect(get('local').sidecarManaged).toBe(true);
    updateServer('local', { baseUrl: 'http://127.0.0.1:8080' });
    expect(get('local').sidecarManaged).toBe(false);
  });
});
