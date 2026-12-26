import { ApiClient, type EventStreamConnectionState } from '../api';

const CLOUD = 'https://i1.fleet.gptme.ai';
const now = () => Math.floor(Date.now() / 1000);
const b64 = (value: object) => btoa(JSON.stringify(value)).replace(/=+$/, '');
const jwt = (ttl: number) => `h.${b64({ exp: now() + ttl })}.s`;
const sse = (ttl: number) => `${b64({ i: 'i1', e: now() + ttl })}.s`;

class MockEventSource {
  static instances: MockEventSource[] = [];
  onerror: (() => void) | null = null;
  close = jest.fn();
  constructor(public url: string) {
    MockEventSource.instances.push(this);
  }
}

describe('a gptme.ai sign-in that ran out', () => {
  const originalEventSource = global.EventSource;
  const originalFetch = global.fetch;

  beforeEach(() => {
    MockEventSource.instances = [];
    jest.useFakeTimers();
    window.__TAURI_INTERNALS__ = {} as typeof window.__TAURI_INTERNALS__;
    Object.defineProperty(global, 'EventSource', { value: MockEventSource, configurable: true });
  });

  afterEach(() => {
    jest.useRealTimers();
    delete window.__TAURI_INTERNALS__;
    global.fetch = originalFetch;
    Object.defineProperty(global, 'EventSource', {
      value: originalEventSource,
      configurable: true,
    });
  });

  async function failStream(client: ApiClient) {
    const states: EventStreamConnectionState[] = [];
    const onError = jest.fn();
    await client.subscribeToEvents('c', {
      onConnectionState: (state: EventStreamConnectionState) => states.push(state),
      onError,
    } as unknown as Parameters<ApiClient['subscribeToEvents']>[1]);
    MockEventSource.instances[0].onerror?.();
    await jest.advanceTimersByTimeAsync(5_000);
    return { last: states[states.length - 1], onError };
  }

  it.each([
    ['both tokens', jwt(-60), sse(-60)],
    ['the user token', jwt(-60), sse(3600)],
    ['the stream token', jwt(3600), sse(-60)],
  ])('stops the stream for good when %s ran out', async (_name, token, streamToken) => {
    const client = new ApiClient(CLOUD, `Bearer ${token}`, streamToken);
    const { last, onError } = await failStream(client);
    expect(client.signInEnded$.get()).toBe(true);
    expect(last).toEqual({ status: 'disconnected', message: 'Your gptme.ai sign-in has ended.' });
    expect(onError).not.toHaveBeenCalled();

    window.dispatchEvent(new Event('online'));
    await jest.advanceTimersByTimeAsync(3_600_000);
    expect(MockEventSource.instances).toHaveLength(1);
  });

  it.each([
    ['the sign-in is still good', CLOUD, 3600, true],
    ['the server is the own one', 'http://192.168.1.5:5700', -60, true],
    ['the page is gptme.ai, which renews the tokens', CLOUD, -60, false],
  ])('keeps retrying when %s', async (_name, url, ttl, inApp) => {
    if (!inApp) delete window.__TAURI_INTERNALS__;
    const client = new ApiClient(url, `Bearer ${jwt(ttl)}`, sse(ttl));
    await failStream(client);
    expect(client.signInEnded$.get()).toBe(false);
    expect(MockEventSource.instances.length).toBeGreaterThan(1);
  });

  it.each([
    [403, -60, true],
    [500, -60, false],
    [403, 3600, false],
  ])('reads a %i answer with a token of %i s as ended: %s', async (status, ttl, ended) => {
    global.fetch = jest.fn().mockResolvedValue({ ok: false, status, json: async () => ({}) });
    const client = new ApiClient(CLOUD, `Bearer ${jwt(ttl)}`, sse(ttl));
    await expect(client.getVoiceStatus()).rejects.toThrow();
    expect(client.signInEnded$.get()).toBe(ended);
  });

  it('opens no stream once another request was refused', async () => {
    global.fetch = jest.fn().mockResolvedValue({ ok: false, status: 401, json: async () => ({}) });
    const client = new ApiClient(CLOUD, `Bearer ${jwt(-60)}`, sse(3600));
    await expect(client.getVoiceStatus()).rejects.toThrow();
    const states: EventStreamConnectionState[] = [];
    await client.subscribeToEvents('c', {
      onConnectionState: (state: EventStreamConnectionState) => states.push(state),
    } as unknown as Parameters<ApiClient['subscribeToEvents']>[1]);
    expect(states).toEqual([
      { status: 'disconnected', message: 'Your gptme.ai sign-in has ended.' },
    ]);
    expect(MockEventSource.instances).toHaveLength(0);
  });
});
