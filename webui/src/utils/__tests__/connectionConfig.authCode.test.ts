import { afterEach, beforeEach, describe, expect, it, jest } from '@jest/globals';
import {
  addServer,
  getActiveServer,
  sameOriginServer$,
  serverRegistry$,
  setActiveServer,
} from '@/stores/servers';
import { setLocation } from '@/test-utils/location';
import { markCloudSignInStarted } from '@/utils/cloudSignIn';
import * as tauri from '@/utils/tauri';
import { processConnectionFromHash } from '../connectionConfig';

const INSTANCE = 'https://inst-1.fleet.gptme.ai';

function addCurrent(options: { isPreset?: boolean; baseUrl?: string } = {}) {
  const server = addServer({
    name: 'Current',
    baseUrl: options.baseUrl ?? 'https://current.example.com',
    authToken: 'current-token',
    useAuthToken: true,
    isPreset: options.isPreset,
  });
  setActiveServer(server.id);
  return server;
}

// Uses the real server registry.
describe('processConnectionFromHash #code= confirmation', () => {
  const originalFetch = global.fetch;
  let confirm: ReturnType<typeof jest.spyOn>;

  beforeEach(() => {
    localStorage.clear();
    serverRegistry$.set({ servers: [], activeServerId: '', connectedServerIds: [] });
    sameOriginServer$.set(null);
    setLocation('https://chat.example/chat#code=abc');
    confirm = jest.spyOn(window, 'confirm').mockReturnValue(false);
    global.fetch = jest.fn(async () => ({
      ok: true,
      json: async () => ({ userToken: 'new-token', instanceUrl: INSTANCE, instanceId: 'inst-1' }),
    })) as unknown as typeof fetch;
  });

  afterEach(() => {
    jest.restoreAllMocks();
    jest.useRealTimers();
    global.fetch = originalFetch;
  });

  it('keeps the current server when the user declines', async () => {
    const current = addCurrent();

    const config = await processConnectionFromHash('code=abc');

    expect(confirm).toHaveBeenCalledTimes(1);
    expect(confirm).toHaveBeenCalledWith(expect.stringContaining(INSTANCE));
    expect(config).toMatchObject({ baseUrl: current.baseUrl, authToken: 'current-token' });
    expect(getActiveServer()?.id).toBe(current.id);
    expect(serverRegistry$.peek().servers).toHaveLength(1);
    expect(window.location.hash).toBe('');
  });

  it('switches when the user accepts', async () => {
    addCurrent();
    confirm.mockReturnValue(true);

    const config = await processConnectionFromHash('code=abc');

    expect(config).toMatchObject({ baseUrl: INSTANCE, authToken: 'new-token' });
    expect(getActiveServer()?.baseUrl).toBe(INSTANCE);
  });

  it('stores the account the server names, bound to the pass it came with', async () => {
    addCurrent({ isPreset: true, baseUrl: 'http://127.0.0.1:5700' });
    global.fetch = jest.fn(async () => ({
      ok: true,
      json: async () => ({
        userToken: 'gptme_pat_one',
        instanceUrl: INSTANCE,
        instanceId: 'inst-1',
        userId: 'account-1',
      }),
    })) as unknown as typeof fetch;

    await processConnectionFromHash('code=abc');
    expect(getActiveServer()?.passAccount).toEqual({ token: 'gptme_pat_one', id: 'account-1' });

    // Signing in again, as a server that does not name the account, drops it.
    global.fetch = jest.fn(async () => ({
      ok: true,
      json: async () => ({
        userToken: 'gptme_pat_two',
        instanceUrl: INSTANCE,
        instanceId: 'inst-1',
      }),
    })) as unknown as typeof fetch;
    setLocation('https://chat.example/chat#code=def');
    await processConnectionFromHash('code=def');
    expect(getActiveServer()?.authToken).toBe('gptme_pat_two');
    expect(getActiveServer()?.passAccount ?? null).toBeNull();
  });

  it('does not ask on a first visit to the hosted app', async () => {
    addCurrent({ isPreset: true, baseUrl: 'http://127.0.0.1:5700' });

    await processConnectionFromHash('code=abc');

    expect(confirm).not.toHaveBeenCalled();
    expect(getActiveServer()?.baseUrl).toBe(INSTANCE);
  });

  it('does not ask for an instance that is already registered', async () => {
    addServer({ name: 'Mine', baseUrl: INSTANCE, authToken: 'old', useAuthToken: true });
    addCurrent();

    await processConnectionFromHash('code=abc');

    expect(confirm).not.toHaveBeenCalled();
    expect(getActiveServer()).toMatchObject({ baseUrl: INSTANCE, authToken: 'new-token' });
  });

  it('asks in the desktop app and on a page served by a gptme server', async () => {
    addCurrent({ isPreset: true, baseUrl: 'http://127.0.0.1:5700' });
    const isTauri = jest.spyOn(tauri, 'isTauriEnvironment').mockReturnValue(true);
    await processConnectionFromHash('code=abc');
    expect(confirm).toHaveBeenCalledTimes(1);

    isTauri.mockReturnValue(false);
    sameOriginServer$.set('https://chat.example');
    await processConnectionFromHash('code=abc');
    expect(confirm).toHaveBeenCalledTimes(2);
  });

  it('does not ask once for a sign-in started here, then asks again', async () => {
    const current = addCurrent();
    markCloudSignInStarted();

    await processConnectionFromHash('code=abc');
    expect(confirm).not.toHaveBeenCalled();
    expect(getActiveServer()?.baseUrl).toBe(INSTANCE);

    serverRegistry$.set({ servers: [current], activeServerId: current.id, connectedServerIds: [] });
    await processConnectionFromHash('code=def');
    expect(confirm).toHaveBeenCalledTimes(1);
  });

  it('asks about the next code after one that failed', async () => {
    addCurrent();
    markCloudSignInStarted();
    const exchange = global.fetch;
    global.fetch = jest.fn(async () => {
      throw new Error('offline');
    }) as unknown as typeof fetch;
    await expect(processConnectionFromHash('code=abc')).rejects.toThrow();

    global.fetch = exchange;
    await processConnectionFromHash('code=def');
    expect(confirm).toHaveBeenCalledTimes(1);
  });

  it('asks when the sign-in was started too long ago', async () => {
    addCurrent();
    const now = Date.now();
    const clock = jest.spyOn(Date, 'now').mockReturnValue(now - 11 * 60 * 1000);
    markCloudSignInStarted();
    clock.mockReturnValue(now);

    await processConnectionFromHash('code=abc');

    expect(confirm).toHaveBeenCalledTimes(1);
  });
});
