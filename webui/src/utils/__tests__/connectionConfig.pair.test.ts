import { afterEach, beforeEach, describe, expect, it, jest } from '@jest/globals';
import { addServer, getActiveServer, sameOriginServer$, serverRegistry$ } from '@/stores/servers';
import { setLocation } from '@/test-utils/location';
import { processConnectionFromHash } from '../connectionConfig';

const SERVER = 'http://192.168.1.20:5700';

// Uses the real server registry.
describe('processConnectionFromHash #pair=', () => {
  const originalFetch = global.fetch;
  let confirm: ReturnType<typeof jest.spyOn>;
  let fetchMock: jest.Mock;

  beforeEach(() => {
    localStorage.clear();
    serverRegistry$.set({ servers: [], activeServerId: '', connectedServerIds: [] });
    sameOriginServer$.set(null);
    setLocation('https://chat.example/chat#pair=ABCD-EFGH');
    confirm = jest.spyOn(window, 'confirm').mockReturnValue(true);
    fetchMock = jest.fn(async () => ({ ok: true, json: async () => ({ key: 'device-key' }) }));
    global.fetch = fetchMock as unknown as typeof fetch;
  });

  afterEach(() => {
    jest.restoreAllMocks();
    global.fetch = originalFetch;
  });

  it('trades the code for a key, keeps the key, and clears the address bar', async () => {
    const config = await processConnectionFromHash(
      `pair=ABCD-EFGH&baseUrl=${encodeURIComponent(SERVER)}`
    );

    expect(fetchMock).toHaveBeenCalledWith(
      `${SERVER}/api/v2/auth/pair`,
      expect.objectContaining({ method: 'POST' })
    );
    expect(JSON.parse((fetchMock.mock.calls[0][1] as RequestInit).body as string).code).toBe(
      'ABCD-EFGH'
    );
    expect(config).toMatchObject({ baseUrl: SERVER, authToken: 'device-key', useAuthToken: true });
    expect(getActiveServer()).toMatchObject({ baseUrl: SERVER, authToken: 'device-key' });
    expect(window.location.hash).toBe('');
  });

  it('pairs with the page itself when it is served by the server', async () => {
    sameOriginServer$.set('https://chat.example');

    await processConnectionFromHash('pair=ABCD-EFGH');

    expect(confirm).not.toHaveBeenCalled();
    expect(fetchMock).toHaveBeenCalledWith(
      'https://chat.example/api/v2/auth/pair',
      expect.anything()
    );
  });

  it('does not send the code to a server the user declines', async () => {
    addServer({
      name: 'Mine',
      baseUrl: 'https://mine.example',
      authToken: 't',
      useAuthToken: true,
    });
    confirm.mockReturnValue(false);

    await processConnectionFromHash(`pair=ABCD-EFGH&baseUrl=${encodeURIComponent(SERVER)}`);

    expect(fetchMock).not.toHaveBeenCalled();
    expect(window.location.hash).toBe('');
  });

  it('says what the server said when the code is refused', async () => {
    fetchMock.mockImplementation(async () => ({
      ok: false,
      status: 401,
      json: async () => ({ error: 'That code is wrong or has expired.' }),
    }));
    sameOriginServer$.set('https://chat.example');

    await expect(processConnectionFromHash('pair=ABCD-EFGH')).rejects.toThrow(
      /wrong or has expired/
    );
    expect(window.location.hash).toBe('');
  });
});
