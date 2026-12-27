import { jest } from '@jest/globals';
import { observable } from '@legendapp/state';

const mockSameOriginServer$ = observable<string | null>(null);

const mockFindOrCreateServerByUrl = jest.fn((baseUrl: string, config: Record<string, unknown>) => ({
  id: 'server-1',
  baseUrl,
  authToken: config.authToken,
  useAuthToken: config.useAuthToken,
}));
const mockGetActiveServer = jest.fn(() => null);
const mockSetActiveServer = jest.fn();
const mockConnectServer = jest.fn();
const mockUpdateServer = jest.fn();

jest.mock('@/stores/servers', () => ({
  findOrCreateServerByUrl: mockFindOrCreateServerByUrl,
  // Every fragment server in these tests is unregistered; the prompt is covered
  // with the real registry in connectionConfig.fragment.test.ts.
  findServerByUrl: jest.fn(() => undefined),
  connectServer: mockConnectServer,
  getActiveServer: mockGetActiveServer,
  setActiveServer: mockSetActiveServer,
  updateServer: mockUpdateServer,
  sameOriginServer$: mockSameOriginServer$,
  serverRegistry$: { peek: () => ({ servers: [] }) },
  getBundledServerUrl: jest.fn(() => null),
}));

import {
  describeError,
  getConnectionConfigFromSources,
  isCloudApiBaseUrl,
  isDemoMode,
  processConnectionFromHash,
  resetDemoModeForTests,
  resolveCloudExchangeBaseUrl,
  shouldShowDemoContent,
} from '../connectionConfig';

const runtimeEnvWindow = window as typeof window & {
  __GPTME_WEBUI_ENV__?: Record<string, string | undefined>;
};

describe('resolveCloudExchangeBaseUrl', () => {
  it('routes the managed app default through fleet for auth-code exchange', () => {
    expect(resolveCloudExchangeBaseUrl('https://gptme.ai')).toBe('https://fleet.gptme.ai');
    expect(resolveCloudExchangeBaseUrl('https://gptme.ai/')).toBe('https://fleet.gptme.ai');
  });

  it('keeps custom single-origin deployments on their own origin by default', () => {
    expect(resolveCloudExchangeBaseUrl('https://cloud.example.com')).toBe(
      'https://cloud.example.com'
    );
  });

  it('prefers an explicit fleet override when provided', () => {
    expect(
      resolveCloudExchangeBaseUrl('https://cloud.example.com', 'https://fleet.example.com/')
    ).toBe('https://fleet.example.com');
  });
});

describe('isCloudApiBaseUrl', () => {
  const fleet = 'https://fleet.gptme.ai';
  const app = 'https://gptme.ai';

  it('matches the app origin and the fleet instance host', () => {
    expect(isCloudApiBaseUrl('https://gptme.ai', app, fleet)).toBe(true);
    expect(isCloudApiBaseUrl('https://fleet.gptme.ai/api/v1/instances/test', app, fleet)).toBe(
      true
    );
  });

  it('matches the per-instance fleet subdomain returned by the auth exchange', () => {
    // The exchange returns an instance URL like https://instance-123.fleet.gptme.ai,
    // not the bare fleet host — an exact-host check would miss it.
    expect(isCloudApiBaseUrl('https://instance-123.fleet.gptme.ai', app, fleet)).toBe(true);
    expect(isCloudApiBaseUrl('https://instance-123.fleet.gptme.ai/api/v1', app, fleet)).toBe(true);
  });

  it('does not match local or LAN servers', () => {
    expect(isCloudApiBaseUrl('http://127.0.0.1:5700', app, fleet)).toBe(false);
    expect(isCloudApiBaseUrl('http://192.168.1.20:5700', app, fleet)).toBe(false);
  });

  it('does not match an unrelated host with a similar name', () => {
    expect(isCloudApiBaseUrl('https://fleet.gptme.ai.evil.example', app, fleet)).toBe(false);
  });

  it('returns false for an unparseable URL instead of throwing', () => {
    expect(isCloudApiBaseUrl('not a url', app, fleet)).toBe(false);
  });
});

describe('processConnectionFromHash', () => {
  const originalFetch = global.fetch;
  const mockFetch = jest.fn<typeof fetch>();

  beforeEach(() => {
    mockSameOriginServer$.set(null);
    mockFindOrCreateServerByUrl.mockClear();
    mockConnectServer.mockClear();
    mockGetActiveServer.mockClear();
    mockSetActiveServer.mockClear();
    mockUpdateServer.mockClear();

    mockFetch.mockReset();
    mockFetch.mockImplementation(
      async (_input, _init) =>
        ({
          ok: true,
          json: async () => ({
            userToken: 'token-123',
            instanceUrl: 'https://instance-123.fleet.gptme.ai',
            instanceId: 'instance-123',
          }),
        }) as Response
    );
    global.fetch = mockFetch;
    jest.spyOn(window, 'confirm').mockReturnValue(true);
  });

  afterEach(() => {
    jest.restoreAllMocks();
    global.fetch = originalFetch;
    delete runtimeEnvWindow.__GPTME_WEBUI_ENV__;
  });

  it('exchanges a Tauri-injected OAuth code including base64url and +/= chars', async () => {
    // Mirrors tauri/src-tauri/src/lib.rs::auth_code_injection_js:
    //   window.location.hash = '#code=' + encodeURIComponent(code)
    // ApiContext then passes hash.substring(1) into processConnectionFromHash.
    // encodeURIComponent is required: a raw '+' in the hash is a space to
    // URLSearchParams, which is how the old alphanumeric filter + raw
    // interpolation silently corrupted gptme:// callbacks (#3906 / #3926).
    const code = 'abc-def_ghi=jkl+/';
    const hash = `code=${encodeURIComponent(code)}`;

    await processConnectionFromHash(hash);

    expect(mockFetch).toHaveBeenCalledWith(
      'https://fleet.gptme.ai/api/v1/operator/auth/exchange',
      expect.objectContaining({
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ code }),
      })
    );
  });

  it('posts auth-code exchange to fleet.gptme.ai by default', async () => {
    const result = await processConnectionFromHash('code=deadBEEF42');

    expect(global.fetch).toHaveBeenCalledWith(
      'https://fleet.gptme.ai/api/v1/operator/auth/exchange',
      expect.objectContaining({
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ code: 'deadBEEF42' }),
      })
    );
    expect(mockFindOrCreateServerByUrl).toHaveBeenCalledWith(
      'https://instance-123.fleet.gptme.ai',
      {
        authToken: 'token-123',
        useAuthToken: true,
        sseToken: null,
      }
    );
    expect(mockSetActiveServer).toHaveBeenCalledWith('server-1');
    expect(mockConnectServer).toHaveBeenCalledWith('server-1');
    expect(result).toEqual({
      baseUrl: 'https://instance-123.fleet.gptme.ai',
      authToken: 'token-123',
      useAuthToken: true,
      sseToken: null,
    });
  });

  it('returns the exchanged sseToken so connect() can apply it to the client', async () => {
    mockFetch.mockResolvedValue({
      ok: true,
      json: async () => ({
        userToken: 'token-123',
        instanceUrl: 'https://instance-123.fleet.gptme.ai',
        instanceId: 'instance-123',
        sseToken: 'sse-abc',
      }),
    } as Response);

    const result = await processConnectionFromHash('code=has-sse');

    expect(result.sseToken).toBe('sse-abc');
    expect(mockFindOrCreateServerByUrl).toHaveBeenCalledWith(
      'https://instance-123.fleet.gptme.ai',
      {
        authToken: 'token-123',
        useAuthToken: true,
        sseToken: 'sse-abc',
      }
    );
  });

  it('posts auth-code exchange to explicit browser runtime fleet URL', async () => {
    runtimeEnvWindow.__GPTME_WEBUI_ENV__ = {
      VITE_GPTME_FLEET_BASE_URL: 'http://fleet.gptme.local:8080',
    };

    const result = await processConnectionFromHash('code=local-ci-code');

    expect(global.fetch).toHaveBeenCalledWith(
      'http://fleet.gptme.local:8080/api/v1/operator/auth/exchange',
      expect.objectContaining({
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ code: 'local-ci-code' }),
      })
    );
    expect(mockFindOrCreateServerByUrl).toHaveBeenCalledWith(
      'https://instance-123.fleet.gptme.ai',
      {
        authToken: 'token-123',
        useAuthToken: true,
        sseToken: null,
      }
    );
    expect(mockConnectServer).toHaveBeenCalledWith('server-1');
    expect(mockSetActiveServer).toHaveBeenCalledWith('server-1');
    expect(result).toEqual({
      baseUrl: 'https://instance-123.fleet.gptme.ai',
      authToken: 'token-123',
      useAuthToken: true,
      sseToken: null,
    });
  });

  it('connects the registered server from legacy fragment URL config', () => {
    const result = getConnectionConfigFromSources(
      'baseUrl=https://legacy.example.com&userToken=legacy-token'
    );

    expect(global.fetch).not.toHaveBeenCalled();
    expect(mockFindOrCreateServerByUrl).toHaveBeenCalledWith('https://legacy.example.com/', {
      authToken: 'legacy-token',
      useAuthToken: true,
    });
    expect(mockConnectServer).toHaveBeenCalledWith('server-1');
    expect(mockSetActiveServer).toHaveBeenCalledWith('server-1');
    expect(result).toEqual({
      baseUrl: 'https://legacy.example.com/',
      authToken: 'legacy-token',
      useAuthToken: true,
    });
  });

  it('binds a token-only link to the discovered serving origin, not the selected remote', () => {
    mockSameOriginServer$.set('http://serving.example:5700');
    const result = getConnectionConfigFromSources('userToken=serving-token');

    expect(mockFindOrCreateServerByUrl).toHaveBeenCalledWith('http://serving.example:5700', {
      authToken: 'serving-token',
      useAuthToken: true,
    });
    expect(mockSetActiveServer).toHaveBeenCalledWith('server-1');
    expect(mockConnectServer).toHaveBeenCalledWith('server-1');
    expect(mockUpdateServer).not.toHaveBeenCalled();
    expect(result).toEqual({
      baseUrl: 'http://serving.example:5700',
      authToken: 'serving-token',
      useAuthToken: true,
    });
  });

  it('an explicit fragment destination takes precedence over the serving origin', () => {
    mockSameOriginServer$.set('http://serving.example:5700');
    getConnectionConfigFromSources('baseUrl=https://chosen.example&userToken=chosen-token');
    expect(mockFindOrCreateServerByUrl).toHaveBeenCalledWith('https://chosen.example/', {
      authToken: 'chosen-token',
      useAuthToken: true,
    });
  });

  it('rejects with error when exchange fails (non-2xx response)', async () => {
    mockFetch.mockResolvedValue({
      ok: false,
      status: 405,
      text: async () => '',
    } as Response);

    await expect(processConnectionFromHash('code=expired-token')).rejects.toThrow(
      'Auth code exchange failed: HTTP 405'
    );

    // Registry should not be mutated on failed exchange
    expect(mockFindOrCreateServerByUrl).not.toHaveBeenCalled();
    expect(mockConnectServer).not.toHaveBeenCalled();
    expect(mockSetActiveServer).not.toHaveBeenCalled();
  });

  it('logs a readable cause when the exchange fetch itself rejects', async () => {
    const consoleError = jest.spyOn(console, 'error').mockImplementation(() => {});
    try {
      // Android logcat serializes a TypeError as `{}`; the message is what matters.
      const networkError = new TypeError('Failed to fetch');
      mockFetch.mockRejectedValue(networkError);

      await expect(processConnectionFromHash('code=net-fail')).rejects.toThrow('Failed to fetch');

      expect(consoleError).toHaveBeenCalledWith(
        '[ConnectionConfig] Auth code exchange failed: Failed to fetch',
        networkError
      );
    } finally {
      consoleError.mockRestore();
    }
  });
});

describe('describeError', () => {
  it('surfaces the message for errors that WebView consoles serialize as {}', () => {
    expect(describeError(new TypeError('Failed to fetch'))).toBe('Failed to fetch');
  });

  it('falls back to the name for message-less errors', () => {
    expect(describeError(new Error(''))).toBe('Error');
  });

  it('handles non-Error thrown values', () => {
    expect(describeError('boom')).toBe('boom');
    expect(describeError({ status: 403 })).toBe('{"status":403}');
    expect(describeError(undefined)).toBe('undefined');
  });
});

describe('isDemoMode', () => {
  beforeEach(() => {
    resetDemoModeForTests();
  });

  afterEach(() => {
    window.history.replaceState(null, '', '/');
    resetDemoModeForTests();
  });

  it('latches true on first call and survives SPA URL rewrites that drop ?demo=1', () => {
    window.history.replaceState(null, '', '/?demo=1');
    expect(isDemoMode()).toBe(true);

    // SPA navigation rewrites the URL without the demo param (regression:
    // guards went false while the demo ApiClient stayed active, firing live
    // fetches against demo://offline).
    window.history.replaceState(null, '', '/agents');
    expect(isDemoMode()).toBe(true);
  });

  it('latches false on first call; adding ?demo=1 without a reload does not enable demo', () => {
    window.history.replaceState(null, '', '/');
    expect(isDemoMode()).toBe(false);

    window.history.replaceState(null, '', '/?demo=1');
    expect(isDemoMode()).toBe(false);
  });
});

describe('shouldShowDemoContent', () => {
  beforeEach(() => {
    resetDemoModeForTests();
  });

  afterEach(() => {
    window.history.replaceState(null, '', '/');
    resetDemoModeForTests();
  });

  // A normal signed-in user is neither in demo mode nor on the Vite dev
  // server. Jest maps `viteEnv.ts` to a production-like mock (isViteDev=false).
  // Demo fixtures must not surface for them — this is the flash-on-connect fix.
  it('is false for a normal user (no ?demo=1, not the dev server)', () => {
    window.history.replaceState(null, '', '/');
    expect(shouldShowDemoContent()).toBe(false);
  });

  it('is true when the explicit ?demo=1 flag is set', () => {
    window.history.replaceState(null, '', '/?demo=1');
    expect(shouldShowDemoContent()).toBe(true);
  });
});
