/**
 * @jest-environment-options {"url": "https://chat.gptme.org/"}
 */
import { ApiClient } from '@/utils/api';

const SERVER = 'http://127.0.0.1:5700';
const CHROME_UA = 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/142.0 Safari/537.36';
const ANDROID_UA =
  'Mozilla/5.0 (Linux; Android 14; wv) AppleWebKit/537.36 Version/4.0 Chrome/133.0 Mobile Safari/537.36';
const SAFARI_UA = 'Mozilla/5.0 (Macintosh) AppleWebKit/605.1.15 Version/18.0 Safari/605.1.15';

describe('why a hosted page cannot reach a local server', () => {
  const originalFetch = global.fetch;

  afterEach(() => {
    global.fetch = originalFetch;
    jest.restoreAllMocks();
  });

  async function probe(
    ua: string,
    permission: PermissionState,
    serverAnswers: boolean,
    server = SERVER
  ) {
    jest.spyOn(window.navigator, 'userAgent', 'get').mockReturnValue(ua);
    Object.defineProperty(window.navigator, 'permissions', {
      configurable: true,
      value: { query: jest.fn().mockResolvedValue({ state: permission }) },
    });
    global.fetch = jest.fn((_url, init?: RequestInit) =>
      init?.mode === 'no-cors' && serverAnswers
        ? Promise.resolve({} as Response)
        : Promise.reject(new TypeError('Failed to fetch'))
    ) as typeof fetch;
    const client = new ApiClient(server);
    await client.checkConnection();
    return client.lastConnectionResult$.get();
  }

  it('says the server is down when Chrome access is granted and nothing answers', async () => {
    expect(await probe(CHROME_UA, 'granted', false)).toMatchObject({ reason: 'network' });
  });

  it('says CORS when Chrome access is granted and something answers', async () => {
    expect(await probe(CHROME_UA, 'granted', true)).toMatchObject({
      reason: 'cors',
      blocker: 'cross_origin',
    });
  });

  it('keeps the Local Network Access guess while the permission is not granted', async () => {
    const result = await probe(CHROME_UA, 'prompt', false);
    expect(result).toMatchObject({ reason: 'cors' });
    expect(result).not.toHaveProperty('blocker', 'cross_origin');
  });

  it('tells Safari users to open the server page instead', async () => {
    const result = await probe(SAFARI_UA, 'prompt', false);
    expect(result).toMatchObject({ reason: 'cors', blocker: 'insecure_content' });
    expect(result && 'message' in result && result.message).toContain(`Open ${SERVER}`);
  });

  describe('in the Android app', () => {
    beforeEach(() => {
      window.__TAURI_INTERNALS__ = {} as typeof window.__TAURI_INTERNALS__;
    });
    afterEach(() => {
      delete window.__TAURI_INTERNALS__;
    });

    it('says https is needed for an http server, on any address', async () => {
      for (const server of [SERVER, 'http://192.168.1.20:5700', 'http://gptme.example.com']) {
        const result = await probe(ANDROID_UA, 'prompt', false, server);
        expect(result).toMatchObject({ reason: 'cors', blocker: 'insecure_content' });
        expect(result && 'message' in result && result.message).toContain(
          'only connects over https'
        );
      }
    });

    it('tells a missing --cors-origin from a server that is down', async () => {
      const server = 'https://gptme.example.com';
      expect(await probe(ANDROID_UA, 'prompt', true, server)).toMatchObject({
        reason: 'cors',
        blocker: 'cross_origin',
      });
      expect(await probe(ANDROID_UA, 'prompt', false, server)).toMatchObject({ reason: 'network' });
    });

    it('does not blame --cors-origin alone when a proxy may answer for a stopped server', async () => {
      // A proxy's 502 without CORS headers looks like gptme-server without --cors-origin.
      const result = await probe(ANDROID_UA, 'prompt', true, 'https://gptme.example.com');
      const message = result && 'message' in result ? result.message : '';
      expect(message).toContain('Something answers at https://gptme.example.com');
      expect(message).toContain("If that is gptme-server, restart it with --cors-origin='");
      expect(message).toMatch(/proxy.*check that gptme-server is running/);
    });
  });
});
