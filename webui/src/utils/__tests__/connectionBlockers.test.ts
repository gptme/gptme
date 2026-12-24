/**
 * @jest-environment-options {"url": "https://chat.gptme.org/"}
 */
import { ApiClient } from '@/utils/api';

const SERVER = 'http://127.0.0.1:5700';
const CHROME_UA = 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/142.0 Safari/537.36';
const SAFARI_UA = 'Mozilla/5.0 (Macintosh) AppleWebKit/605.1.15 Version/18.0 Safari/605.1.15';

describe('why a hosted page cannot reach a local server', () => {
  const originalFetch = global.fetch;

  afterEach(() => {
    global.fetch = originalFetch;
    jest.restoreAllMocks();
  });

  async function probe(ua: string, permission: PermissionState, serverAnswers: boolean) {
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
    const client = new ApiClient(SERVER);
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
});
