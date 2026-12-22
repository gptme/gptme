import { afterEach, beforeEach, describe, expect, it, jest } from '@jest/globals';
import {
  addServer,
  adoptSameOriginServer,
  getActiveServer,
  serverRegistry$,
  sameOriginServer$,
  setActiveServer,
} from '@/stores/servers';
import { setLocation } from '@/test-utils/location';
import * as tauri from '@/utils/tauri';
import * as viteEnv from '@/utils/viteEnv';
import { getConnectionConfigFromSources } from '../connectionConfig';

// Uses the real server registry: the bug lives in how the two modules interact.
describe('getConnectionConfigFromSources #baseUrl= fragment (#5223)', () => {
  beforeEach(() => {
    serverRegistry$.set({ servers: [], activeServerId: '', connectedServerIds: [] });
    sameOriginServer$.set(null);
  });

  afterEach(() => {
    jest.restoreAllMocks();
  });

  it('preserves a known preset credential when discovery precedes an explicit baseUrl link', () => {
    setLocation('http://myhost:5700/#baseUrl=http://127.0.0.1:5700');
    const local = addServer({
      name: 'Local',
      baseUrl: 'http://127.0.0.1:5700',
      authToken: 'saved-local-token',
      useAuthToken: true,
      isPreset: true,
    });
    setActiveServer(local.id);
    const hash = 'baseUrl=http://127.0.0.1:5700';
    const registry = structuredClone(serverRegistry$.peek());
    adoptSameOriginServer(registry, window.location.origin);
    serverRegistry$.set(registry);
    sameOriginServer$.set(window.location.origin);

    expect(getConnectionConfigFromSources(hash)).toMatchObject({
      baseUrl: 'http://127.0.0.1:5700',
      authToken: 'saved-local-token',
      useAuthToken: true,
    });
    expect(getActiveServer()?.id).toBe(local.id);
    expect(
      registry.servers.find((s) => s.baseUrl === window.location.origin)?.authToken
    ).toBeNull();
  });

  it('preserves selected-server token links on a custom static frontend after failed discovery', () => {
    setLocation('https://serving.example/');
    const remote = addServer({
      name: 'Remote',
      baseUrl: 'https://remote.example',
      authToken: 'remote-token',
      useAuthToken: true,
    });
    setActiveServer(remote.id);
    const config = getConnectionConfigFromSources('userToken=serving-secret');
    expect(config).toMatchObject({
      baseUrl: 'https://remote.example',
      authToken: 'serving-secret',
    });
    expect(serverRegistry$.peek().servers).toHaveLength(1);
    expect(getActiveServer()?.id).toBe(remote.id);
  });

  it.each([
    'https://chat.gptme.org/',
    'http://localhost:5173/',
    'http://127.0.0.1:4173/',
    'http://localhost:5701/',
  ])('keeps token-only links on the selected API server for static frontend %s', (origin) => {
    setLocation(origin);
    const server = addServer({
      name: 'Selected API',
      baseUrl: 'https://api.example',
      authToken: null,
      useAuthToken: false,
    });
    setActiveServer(server.id);

    expect(getConnectionConfigFromSources('userToken=api-token')).toMatchObject({
      baseUrl: 'https://api.example',
      authToken: 'api-token',
    });
    expect(serverRegistry$.peek().servers).toHaveLength(1);
    expect(getActiveServer()?.id).toBe(server.id);
  });

  it('binds a token-only link to the mounted server when discovery failed under a sub-path', () => {
    setLocation('http://localhost/chat/');
    const base = jest.replaceProperty(viteEnv, 'viteBase', '/chat/');
    try {
      const rootServer = addServer({
        name: 'Root deployment',
        baseUrl: 'http://localhost',
        authToken: 'root-token',
        useAuthToken: true,
      });
      setActiveServer(rootServer.id);
      expect(getConnectionConfigFromSources('userToken=chat-token')).toMatchObject({
        baseUrl: 'http://localhost/chat',
        authToken: 'chat-token',
      });
      expect(serverRegistry$.peek().servers.find((s) => s.id === rootServer.id)?.authToken).toBe(
        'root-token'
      );
    } finally {
      base.restore();
    }
  });

  it('keeps a non-loopback Vite dev client on its selected API server', () => {
    setLocation('http://dev.example:5173/');
    const dev = jest.replaceProperty(viteEnv, 'isViteDev', true);
    try {
      const server = addServer({
        name: 'Selected API',
        baseUrl: 'https://api.example',
        authToken: null,
        useAuthToken: false,
      });
      setActiveServer(server.id);
      expect(getConnectionConfigFromSources('userToken=dev-token')).toMatchObject({
        baseUrl: 'https://api.example',
        authToken: 'dev-token',
      });
    } finally {
      dev.restore();
    }
  });

  it('keeps native token-only links on the API server, not the HTTP Tauri asset origin', () => {
    setLocation('http://tauri.localhost/');
    const native = jest.spyOn(tauri, 'isTauriEnvironment').mockReturnValue(true);
    try {
      const server = addServer({
        name: 'Local',
        baseUrl: 'http://127.0.0.1:5700',
        authToken: null,
        useAuthToken: false,
      });
      setActiveServer(server.id);
      expect(getConnectionConfigFromSources('userToken=native-token')).toMatchObject({
        baseUrl: 'http://127.0.0.1:5700',
        authToken: 'native-token',
      });
    } finally {
      native.mockRestore();
    }
  });

  it('keeps the stored token of a known server when the link has no userToken', () => {
    const known = addServer({
      name: 'Known',
      baseUrl: 'https://known.example.com',
      authToken: 'stored-token',
      useAuthToken: true,
    });

    const result = getConnectionConfigFromSources('baseUrl=https://known.example.com');

    const stored = serverRegistry$.get().servers.find((s) => s.id === known.id);
    expect(stored?.authToken).toBe('stored-token');
    expect(stored?.useAuthToken).toBe(true);
    expect(result).toEqual({
      baseUrl: 'https://known.example.com',
      authToken: 'stored-token',
      useAuthToken: true,
    });
  });

  it('replaces the stored token when the link carries a userToken', () => {
    const known = addServer({
      name: 'Known',
      baseUrl: 'https://known.example.com',
      authToken: 'stored-token',
      useAuthToken: true,
    });

    getConnectionConfigFromSources('baseUrl=https://known.example.com&userToken=new-token');

    const stored = serverRegistry$.get().servers.find((s) => s.id === known.id);
    expect(stored?.authToken).toBe('new-token');
    expect(getActiveServer()?.id).toBe(known.id);
  });

  it('registers an unknown server without auth when the link has no userToken', () => {
    jest.spyOn(window, 'confirm').mockReturnValue(true);
    getConnectionConfigFromSources('baseUrl=https://new.example.com');

    const created = serverRegistry$
      .get()
      .servers.find((s) => s.baseUrl === 'https://new.example.com/');
    expect(created).toBeDefined();
    expect(getActiveServer()?.id).toBe(created?.id);
    expect(created?.authToken).toBeNull();
    expect(created?.useAuthToken).toBe(false);
  });

  it('asks before switching to a server that is not registered, and stays put if declined', () => {
    const current = addServer({
      name: 'Current',
      baseUrl: 'https://current.example.com',
      authToken: 'current-token',
      useAuthToken: true,
    });
    setActiveServer(current.id);
    const confirm = jest.spyOn(window, 'confirm').mockReturnValue(false);

    const config = getConnectionConfigFromSources(
      'baseUrl=https://attacker.example&userToken=attacker-token'
    );

    expect(confirm).toHaveBeenCalledTimes(1);
    expect(confirm.mock.calls[0][0]).toContain('https://attacker.example');
    expect(getActiveServer()?.id).toBe(current.id);
    expect(
      serverRegistry$.get().servers.some((s) => s.baseUrl === 'https://attacker.example')
    ).toBe(false);
    expect(config.baseUrl).toBe('https://current.example.com');
  });

  it('shows only the parsed URL in the confirm dialog, never injected lines', () => {
    const confirm = jest.spyOn(window, 'confirm').mockReturnValue(false);

    getConnectionConfigFromSources('baseUrl=https://evil.example/%0A%0A(verified)');

    expect(confirm).toHaveBeenCalledTimes(1);
    const message = confirm.mock.calls[0][0] as string;
    // The URL parser strips the decoded newlines, so no forged line survives.
    expect(message).toContain('\n\nhttps://evil.example/(verified)\n\n');
    expect(message).not.toContain('\n(verified)');
  });

  it('stores the approved parsed URL and reuses it on a clean subsequent link', () => {
    const confirm = jest.spyOn(window, 'confirm').mockReturnValue(true);
    const config = getConnectionConfigFromSources('baseUrl=https://evil.example/%0A%0A(verified)');
    expect(config.baseUrl).toBe('https://evil.example/(verified)');
    expect(getActiveServer()?.baseUrl).toBe(config.baseUrl);
    getConnectionConfigFromSources('baseUrl=https://evil.example/(verified)');
    expect(confirm).toHaveBeenCalledTimes(1);
    expect(serverRegistry$.get().servers).toHaveLength(1);
  });

  it.each(['javascript:alert(1)', 'ftp://new.example.com', 'not a url'])(
    'rejects a non-http(s) baseUrl %s without asking or registering it',
    (value) => {
      const confirm = jest.spyOn(window, 'confirm').mockReturnValue(true);

      getConnectionConfigFromSources(`baseUrl=${encodeURIComponent(value)}`);

      expect(confirm).not.toHaveBeenCalled();
      expect(serverRegistry$.get().servers.some((s) => s.baseUrl === value)).toBe(false);
    }
  );

  it('switches to an unregistered server once the user confirms', () => {
    jest.spyOn(window, 'confirm').mockReturnValue(true);

    getConnectionConfigFromSources('baseUrl=https://new.example.com');

    expect(getActiveServer()?.baseUrl).toBe('https://new.example.com/');
  });

  it('does not ask for a server that is already registered', () => {
    addServer({
      name: 'Known',
      baseUrl: 'https://known.example.com',
      authToken: null,
      useAuthToken: false,
    });
    const confirm = jest.spyOn(window, 'confirm');

    getConnectionConfigFromSources('baseUrl=https://known.example.com');

    expect(confirm).not.toHaveBeenCalled();
    expect(getActiveServer()?.baseUrl).toBe('https://known.example.com');
  });
});
