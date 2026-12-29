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

  const answer = (status: number) =>
    (global.fetch = jest
      .fn()
      .mockResolvedValue({ ok: status === 200, status, json: async () => ({}) }));

  it('stops the stream for good once the server refuses the old token', async () => {
    answer(401);
    const client = new ApiClient(CLOUD, `Bearer ${jwt(-60)}`, sse(3600));
    const { last, onError } = await failStream(client);
    expect(client.signInEnded$.get()).toBe(true);
    expect(last).toEqual({ status: 'disconnected', message: 'Your gptme.ai sign-in has ended.' });
    expect(onError).not.toHaveBeenCalled();

    window.dispatchEvent(new Event('online'));
    await jest.advanceTimersByTimeAsync(3_600_000);
    expect(MockEventSource.instances).toHaveLength(1);
  });

  it.each([
    ['the server still accepts the token: the clock here is fast', () => answer(200)],
    [
      'the network is down',
      () => (global.fetch = jest.fn().mockRejectedValue(new TypeError('offline'))),
    ],
  ])('keeps retrying when %s', async (_name, mockServer) => {
    mockServer();
    const client = new ApiClient(CLOUD, `Bearer ${jwt(-60)}`, sse(-60));
    await failStream(client);
    expect(global.fetch).toHaveBeenCalled();
    expect(client.signInEnded$.get()).toBe(false);
    expect(MockEventSource.instances.length).toBeGreaterThan(1);
  });

  // What gptme.ai's gateway sends for an expired token.
  it('reads the HTML 403 of the gateway as ended', async () => {
    global.fetch = jest.fn().mockResolvedValue({
      ok: false,
      status: 403,
      headers: new Headers({ 'Content-Type': 'text/html' }),
    });
    const client = new ApiClient(CLOUD, `Bearer ${jwt(-60)}`, sse(3600));
    await expect(client.getVoiceStatus()).rejects.toThrow('Your gptme.ai sign-in has ended.');
    expect(client.signInEnded$.get()).toBe(true);
  });

  it('stays signed in, and shows the reason, when a fast clock meets a permission refusal', async () => {
    global.fetch = jest.fn().mockResolvedValue({
      ok: false,
      status: 403,
      headers: new Headers({ 'Content-Type': 'application/json' }),
      json: async () => ({ error: 'Path is outside the workspace' }),
    });
    const client = new ApiClient(CLOUD, `Bearer ${jwt(-60)}`, sse(3600));
    await expect(client.getVoiceStatus()).rejects.toThrow('Path is outside the workspace');
    await failStream(client);
    expect(client.signInEnded$.get()).toBe(false);
    expect(MockEventSource.instances.length).toBeGreaterThan(1);
  });

  it('fails a send at once, with the reason, instead of waiting for the stream', async () => {
    answer(401);
    const client = new ApiClient(CLOUD, `Bearer ${jwt(-60)}`, sse(3600));
    client.isConnected$.set(true);
    await failStream(client);
    const sent = client.step('c').catch((error: Error) => error.message);
    await jest.advanceTimersByTimeAsync(200);
    expect(await Promise.race([sent, Promise.resolve('still waiting')])).toBe(
      'Your gptme.ai sign-in has ended.'
    );
  });

  it('fails a send with the reason when the chat had connected before the sign-in ended', async () => {
    answer(401);
    const client = new ApiClient(CLOUD, `Bearer ${jwt(-60)}`, sse(3600));
    client.isConnected$.set(true);
    await failStream(client);
    client.sessions$.get('c').set('s1'); // the id the server gave while the stream was up
    const post = jest.fn();
    global.fetch = post;
    await expect(client.step('c')).rejects.toThrow('Your gptme.ai sign-in has ended.');
    expect(post).not.toHaveBeenCalled();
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
    const failure = client.getVoiceStatus();
    await expect(failure).rejects.toThrow(ended ? 'Your gptme.ai sign-in has ended.' : undefined);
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
