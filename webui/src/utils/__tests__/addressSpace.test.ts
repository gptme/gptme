import { isLocalUrl, withLocalAddressSpace } from '../addressSpace';
import { isLikelyChromeCorsPna } from '../api';
import { setLocation } from '@/test-utils/location';

describe('isLocalUrl', () => {
  it.each([
    'http://localhost:5700',
    'http://127.0.0.1:5700',
    'http://[::1]:5700',
    'http://10.0.0.5:5700',
    'http://192.168.1.100:5700',
    'http://172.16.0.1:5700',
    'http://172.31.255.255:5700',
    'http://tauri.localhost', // Windows desktop app origin
    'http://app.dev.localhost:5700',
  ])('returns true for local/private address %s', (url) => {
    expect(isLocalUrl(url)).toBe(true);
  });

  it.each([
    'https://gptme.ai',
    'https://chat.gptme.org',
    'https://api.example.com:8080',
    'http://172.15.0.1:5700', // 172.15 is public (outside 172.16-31)
    'http://172.32.0.1:5700', // 172.32 is public
    'https://notlocalhost.com',
    'https://localhost.example.com',
  ])('returns false for remote/public address %s', (url) => {
    expect(isLocalUrl(url)).toBe(false);
  });

  it('returns false for an invalid URL', () => {
    expect(isLocalUrl('not-a-url')).toBe(false);
  });
});

describe('withLocalAddressSpace', () => {
  it("adds targetAddressSpace:'loopback' for a loopback URL", () => {
    const init = withLocalAddressSpace('http://127.0.0.1:5700', { method: 'GET' });
    expect((init as RequestInit & { targetAddressSpace?: string }).targetAddressSpace).toBe(
      'loopback'
    );
    expect(init.method).toBe('GET');
  });

  it("adds targetAddressSpace:'loopback' for an IPv6 loopback URL", () => {
    const init = withLocalAddressSpace('http://[::1]:5700', { method: 'GET' });
    expect((init as RequestInit & { targetAddressSpace?: string }).targetAddressSpace).toBe(
      'loopback'
    );
  });

  it("adds targetAddressSpace:'local' for an RFC1918 private URL", () => {
    const init = withLocalAddressSpace('http://192.168.1.100:5700', { method: 'GET' });
    expect((init as RequestInit & { targetAddressSpace?: string }).targetAddressSpace).toBe(
      'local'
    );
    expect(init.method).toBe('GET');
  });

  it('does NOT add targetAddressSpace for a remote URL', () => {
    const init = withLocalAddressSpace('https://gptme.ai', { method: 'POST' });
    expect(
      (init as RequestInit & { targetAddressSpace?: string }).targetAddressSpace
    ).toBeUndefined();
    expect(init.method).toBe('POST');
  });

  it('preserves existing init fields (headers, signal)', () => {
    const controller = new AbortController();
    const headers = { Authorization: 'Bearer x' };
    const init = withLocalAddressSpace('http://localhost:5700', {
      headers,
      signal: controller.signal,
    });
    expect(init.headers).toEqual(headers);
    expect(init.signal).toBe(controller.signal);
  });

  it('does not mutate the input init object', () => {
    const original: RequestInit = { method: 'GET' };
    withLocalAddressSpace('http://localhost:5700', original);
    expect(
      (original as RequestInit & { targetAddressSpace?: string }).targetAddressSpace
    ).toBeUndefined();
  });

  it('defaults to an empty init when none is provided', () => {
    const init = withLocalAddressSpace('http://localhost:5700');
    expect((init as RequestInit & { targetAddressSpace?: string }).targetAddressSpace).toBe(
      'loopback'
    );
  });
});

describe('withLocalAddressSpace in a browser that rejects the value', () => {
  const originalRequest = globalThis.Request;

  afterEach(() => {
    globalThis.Request = originalRequest;
    jest.resetModules();
  });

  it("leaves out 'loopback' on Safari 26.2, which only knows 'local' and 'public'", async () => {
    globalThis.Request = class {
      constructor(_url: string, init: { targetAddressSpace?: string } = {}) {
        if (!['local', 'public', undefined].includes(init.targetAddressSpace)) {
          throw new TypeError('Type error');
        }
      }
    } as unknown as typeof Request;
    jest.resetModules();
    const { withLocalAddressSpace: tag } = await import('../addressSpace');

    const init: RequestInit = { method: 'POST' };
    expect(tag('http://127.0.0.1:5700', init)).toEqual({ method: 'POST' });
    expect(tag('http://192.168.1.100:5700', init)).toEqual({
      method: 'POST',
      targetAddressSpace: 'local',
    });
  });
});

describe('isLikelyChromeCorsPna from the Windows desktop origin', () => {
  it('does not treat http://tauri.localhost as a public origin', () => {
    // A refused fetch there is a server still starting, not a PNA block:
    // classifying it as CORS stopped auto-connect on every Windows first run.
    setLocation('http://tauri.localhost/');
    expect(isLikelyChromeCorsPna('http://127.0.0.1:5700')).toBe(false);
  });
});
