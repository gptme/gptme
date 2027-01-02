import { getClientForServer } from '@/stores/serverClients';
import { addServer, connectServer, serverRegistry$ } from '@/stores/servers';
import { ApiClient, type EventStreamConnectionState } from '../api';

const INSTANCE = 'https://fleet.gptme.ai/api/v1/instances/i1';
const STATUS = 'https://fleet.gptme.ai/api/v1/operator/instances/i1';
const ENDED = 'Your gptme.ai sign-in has ended.';
const PASS = 'gptme_pat_abc';
const sse = (ttl: number, id = 's') =>
  `${btoa(JSON.stringify({ i: 'i1', e: Math.floor(Date.now() / 1000) + ttl })).replace(/=+$/, '')}.${id}`;

class MockEventSource {
  static instances: MockEventSource[] = [];
  onopen: (() => void) | null = null;
  onerror: (() => void) | null = null;
  close = jest.fn();
  constructor(public url: string) {
    MockEventSource.instances.push(this);
  }
  get token() {
    return new URL(this.url).searchParams.get('token');
  }
}

/** The pass that the app gets for itself: gptme/gptme-cloud#1898. */
describe('the pass of the app for gptme.ai', () => {
  const originalEventSource = global.EventSource;
  const originalFetch = global.fetch;
  let fetchMock: jest.Mock;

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

  const answer = (status: number, body: object) =>
    (global.fetch = fetchMock =
      jest.fn().mockResolvedValue({ ok: status === 200, status, json: async () => body }));

  async function subscribe(client: Pick<ApiClient, 'subscribeToEvents'>) {
    const states: EventStreamConnectionState[] = [];
    await client.subscribeToEvents('c', {
      onConnectionState: (state: EventStreamConnectionState) => states.push(state),
      onError: jest.fn(),
    } as unknown as Parameters<ApiClient['subscribeToEvents']>[1]);
    return states;
  }
  const streams = () => MockEventSource.instances;
  const newClient = (token: string | null, url = INSTANCE, pass = PASS) =>
    new ApiClient(url, `Bearer ${pass}`, token);

  it('opens a stream without asking while its token is good', async () => {
    answer(200, {});
    const good = sse(3600);
    await subscribe(newClient(good));
    expect(fetchMock).not.toHaveBeenCalled();
    expect(streams()[0].token).toBe(good);
  });

  it.each([
    ['is about to end', () => sse(30)],
    ['is missing', () => null],
  ])('gets a new token first when the old one %s', async (_name, old) => {
    const fresh = sse(7200, 'fresh');
    answer(200, { status: 'ready', sseToken: fresh });
    await subscribe(newClient(old()));
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(fetchMock.mock.calls[0][0]).toBe(STATUS);
    expect(fetchMock.mock.calls[0][1].headers).toMatchObject({ Authorization: `Bearer ${PASS}` });
    // Only a person may wake a sleeping instance (gptme/gptme-cloud#1368).
    expect(fetchMock.mock.calls[0][1].headers).not.toHaveProperty('x-wake-request');
    expect(streams().map((s) => s.token)).toEqual([fresh]);
  });

  it('gets a new token when a stream was refused although the clock here says it is good', async () => {
    const fresh = sse(7200, 'fresh');
    answer(200, { status: 'ready', sseToken: fresh });
    await subscribe(newClient(sse(3600)));
    streams()[0].onerror?.();
    await jest.advanceTimersByTimeAsync(1_500);
    expect(streams()[1].token).toBe(fresh);
  });

  it('keeps the token when an open stream only dropped', async () => {
    answer(200, { status: 'ready', sseToken: sse(7200, 'fresh') });
    await subscribe(newClient(sse(3600)));
    streams()[0].onopen?.();
    streams()[0].onerror?.();
    await jest.advanceTimersByTimeAsync(1_500);
    expect(streams()).toHaveLength(2);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('goes on with the old token when the network is down, and asks again later', async () => {
    global.fetch = fetchMock = jest.fn().mockRejectedValue(new TypeError('offline'));
    const old = sse(30);
    const client = newClient(old);
    await subscribe(client);
    expect(streams()[0].token).toBe(old);
    expect(client.signInEnded$.get()).toBe(false);

    const fresh = sse(7200, 'fresh');
    answer(200, { status: 'ready', sseToken: fresh });
    streams()[0].onerror?.();
    await jest.advanceTimersByTimeAsync(1_500);
    expect(streams()[1].token).toBe(fresh);
  });

  it('reports a failing gateway without waiting for the rest of its answer', async () => {
    const json = () => new Promise(() => {});
    global.fetch = fetchMock = jest.fn().mockResolvedValue({ ok: false, status: 502, json });
    const client = newClient(sse(3600));
    let result: boolean | undefined;
    void client.checkConnection().then((ok) => (result = ok));
    await jest.advanceTimersByTimeAsync(5_000);
    expect(result).toBe(false);
  });

  it.each(['root', 'user', 'legacy conversations'])(
    'settles a refused %s probe even if its JSON body never finishes',
    async (route) => {
      fetchMock = jest.fn(async (url: string) => {
        if (route !== 'root' && url.endsWith('/api/v2'))
          return { ok: true, status: 200, json: async () => ({}) };
        if (route === 'legacy conversations' && url.endsWith('/user'))
          return { ok: false, status: 404 };
        return { ok: false, status: 401, json: () => new Promise(() => {}) };
      });
      global.fetch = fetchMock;
      const client = newClient(sse(3600));
      let result: boolean | undefined;
      void client.checkConnection().then((ok) => (result = ok));
      await jest.advanceTimersByTimeAsync(5_000);
      expect(result).toBe(false);
      expect(client.lastConnectionResult$.get()).toMatchObject({ ok: false, status: 401 });
      expect(client.signInEnded$.get()).toBe(false); // no evidence of revocation
    }
  );

  it.each(['root', 'user', 'legacy conversations'])(
    'does not publish a delayed %s refusal after a newer probe authenticated',
    async (route) => {
      let finish!: (body: object) => void;
      const body = new Promise((resolve) => (finish = resolve));
      let parsing = false;
      fetchMock = jest.fn(async (url: string) => {
        if (route !== 'root' && url.endsWith('/api/v2'))
          return { ok: true, status: 200, json: async () => ({}) };
        if (route === 'legacy conversations' && url.endsWith('/user'))
          return { ok: false, status: 404 };
        return {
          ok: false,
          status: 401,
          json: () => {
            parsing = true;
            return body;
          },
        };
      });
      global.fetch = fetchMock;
      const client = newClient(sse(3600));
      const old = client.checkConnection();
      await jest.advanceTimersByTimeAsync(0);
      expect(parsing).toBe(true);
      answer(200, {});
      await expect(client.checkConnection()).resolves.toBe(true);
      finish({ error: 'token_revoked' });
      await expect(old).resolves.toBe(true);
      expect(client.isConnected$.get()).toBe(true);
      expect(client.signInEnded$.get()).toBe(false);
      expect(client.lastConnectionResult$.get()).toMatchObject({ ok: true });
      await subscribe(client);
      expect(streams()).toHaveLength(1);
    }
  );

  it.each([401, 403])(
    'recognises an expired JWT at HTTP %i without reading its body',
    async (status) => {
      const json = jest.fn(() => new Promise(() => {}));
      global.fetch = jest.fn().mockResolvedValue({ ok: false, status, json });
      const jwt = `header.${btoa(JSON.stringify({ exp: Date.now() / 1000 - 1 }))}.sig`;
      const client = newClient(sse(3600), INSTANCE, jwt);
      let error: Error | undefined;
      void client.getVoiceStatus().catch((err: Error) => (error = err));
      await jest.advanceTimersByTimeAsync(0);
      expect(error?.message).toBe(ENDED);
      expect(client.signInEnded$.get()).toBe(true);
      expect(json).not.toHaveBeenCalled();
    }
  );

  it.each(['user', 'legacy conversations'])(
    'recognises an expired JWT refused with 403 at the %s probe',
    async (route) => {
      fetchMock = jest.fn(async (url: string) => {
        if (url.endsWith('/api/v2')) return { ok: true, status: 200, json: async () => ({}) };
        if (route === 'legacy conversations' && url.endsWith('/user'))
          return { ok: false, status: 404 };
        return { ok: false, status: 403, json: () => new Promise(() => {}) };
      });
      global.fetch = fetchMock;
      const jwt = `header.${btoa(JSON.stringify({ exp: Date.now() / 1000 - 1 }))}.sig`;
      const client = newClient(sse(3600), INSTANCE, jwt);
      await expect(client.checkConnection()).resolves.toBe(false);
      expect(client.signInEnded$.get()).toBe(true);
      expect(client.lastConnectionResult$.get()).toMatchObject({ status: 403, message: ENDED });
    }
  );

  it('never puts the pass itself into an address', async () => {
    answer(500, {});
    await subscribe(newClient(null));
    expect(streams()[0].url).not.toContain(PASS);
  });

  it.each(['token_revoked', 'token_expired', 'invalid_token'])(
    'says that the sign-in has ended after %s, and asks nothing more',
    async (error) => {
      answer(401, { error });
      const client = newClient(sse(3600));
      const states = await subscribe(client);
      streams()[0].onerror?.();
      await jest.advanceTimersByTimeAsync(1_500);
      expect(client.signInEnded$.get()).toBe(true);
      expect(states[states.length - 1]).toEqual({ status: 'disconnected', message: ENDED });
      expect(streams()).toHaveLength(1);
      expect(fetchMock).toHaveBeenCalledTimes(1);
    }
  );

  it('says that the sign-in has ended when the gateway refuses in HTML, as production does', async () => {
    global.fetch = fetchMock = jest.fn().mockResolvedValue({
      ok: false,
      status: 401,
      headers: new Headers({ 'Content-Type': 'text/html' }),
      json: async () => {
        throw new SyntaxError('Unexpected token <');
      },
    });
    const client = newClient(sse(3600));
    await expect(client.checkConnection()).resolves.toBe(false);
    expect(client.signInEnded$.get()).toBe(true);
    expect(client.lastConnectionResult$.get()).toMatchObject({ ok: false, message: ENDED });
  });

  it('does not take a 401 in JSON or plain text without a reason for the end, and not an HTML 403', async () => {
    for (const [status, type] of [
      [401, 'application/json'],
      [401, 'text/plain'],
      [403, 'text/html'],
    ] as const) {
      global.fetch = fetchMock = jest.fn().mockResolvedValue({
        ok: false,
        status,
        headers: new Headers({ 'Content-Type': type }),
        json: async () => ({}),
      });
      const client = newClient(sse(3600));
      await expect(client.getVoiceStatus()).rejects.toThrow();
      expect(client.signInEnded$.get()).toBe(false);
    }
  });

  it('ends the slow retries too, when the sign-in ended during an outage', async () => {
    global.fetch = fetchMock = jest.fn().mockRejectedValue(new TypeError('offline'));
    const client = newClient(sse(3600));
    const states = await subscribe(client);
    for (let i = 0; i < 6; i++) {
      streams()[i].onerror?.();
      await jest.advanceTimersByTimeAsync(20_000);
    }
    expect(streams()).toHaveLength(6); // the fast retries are used up
    expect(states[states.length - 1].status).toBe('disconnected');

    answer(401, { error: 'token_revoked' });
    for (let i = 0; i < 3; i++) {
      window.dispatchEvent(new Event('online'));
      await jest.advanceTimersByTimeAsync(3_600_000);
    }
    expect(client.signInEnded$.get()).toBe(true);
    expect(streams()).toHaveLength(6);
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it('gives a stream its full time to answer after a slow renewal', async () => {
    global.fetch = fetchMock = jest.fn(
      (_url: string, init: RequestInit) =>
        new Promise((_resolve, reject) => {
          init.signal?.addEventListener('abort', () => reject(new DOMException('', 'AbortError')));
        })
    ) as jest.Mock;
    const opening = subscribe(newClient(sse(30)));
    await jest.advanceTimersByTimeAsync(8_500);
    await opening;
    expect(streams()).toHaveLength(1);
    expect(streams()[0].close).not.toHaveBeenCalled();
  });

  it.each([
    ['another refusal', 403, { error: 'insufficient_scope' }],
    ['a failed lookup', 503, { error: 'token_resolution_unavailable' }],
    ['an answer that names no reason', 401, {}],
  ])('does not take %s for the end', async (_name, status, body) => {
    answer(status, body);
    const client = newClient(sse(3600));
    await expect(client.getVoiceStatus()).rejects.toThrow();
    expect(client.signInEnded$.get()).toBe(false);
  });

  it('says so when the app starts with a pass that was revoked', async () => {
    answer(401, { error: 'token_revoked' });
    const client = newClient(sse(3600));
    await expect(client.checkConnection()).resolves.toBe(false);
    expect(client.signInEnded$.get()).toBe(true);
    expect(client.lastConnectionResult$.get()).toMatchObject({ ok: false, message: ENDED });
  });

  it.each([
    ['on the website, which renews them itself', INSTANCE, PASS, false],
    ['for a server of your own', 'https://my.server/api/v1/instances/i1', PASS, true],
    ['with the sign-in of a browser', INSTANCE, 'h.e.s', true],
  ])('leaves tokens alone %s', async (_name, url, pass, inApp) => {
    if (!inApp) delete window.__TAURI_INTERNALS__;
    answer(200, { status: 'ready', sseToken: sse(7200) });
    await subscribe(newClient(sse(30), url, pass));
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('keeps the client, and stores the new token for the next start', async () => {
    const fresh = sse(7200, 'fresh');
    answer(200, { status: 'ready', sseToken: fresh });
    const { id } = addServer({
      name: 'gptme.ai',
      baseUrl: INSTANCE,
      authToken: PASS,
      useAuthToken: true,
      sseToken: sse(30),
    });
    connectServer(id);
    const client = getClientForServer(id)!;
    await subscribe(client as ApiClient);
    expect(serverRegistry$.get().servers.find((s) => s.id === id)?.sseToken).toBe(fresh);
    expect(getClientForServer(id)).toBe(client); // a new one would interrupt the open chats
  });
});
