import '@testing-library/jest-dom';
import type { ReactNode } from 'react';
import { act, fireEvent, render, screen } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { CloudInstanceNotice } from '@/components/CloudInstanceNotice';
import { ApiClient, type IApiClient } from '@/utils/api';
import { useCloudInstance } from '../useCloudInstance';

const INSTANCE = 'https://fleet.gptme.ai/api/v1/instances/i1';

function View({ client, trouble }: { client: IApiClient; trouble: string | null }) {
  const { state, wake } = useCloudInstance(client, trouble);
  return state ? <CloudInstanceNotice state={state} onWake={wake} /> : <p>nothing to say</p>;
}

describe('an instance that gptme.ai has put to sleep', () => {
  const originalFetch = global.fetch;
  let status: string;
  let wakes: number;
  let looks: number;
  let answersWake: string;
  let wakeAnswer: Promise<void> | undefined;

  beforeEach(() => {
    jest.useFakeTimers();
    window.__TAURI_INTERNALS__ = {} as typeof window.__TAURI_INTERNALS__;
    [status, answersWake, wakes, looks] = ['sleeping', 'creating', 0, 0];
    wakeAnswer = undefined;
    global.fetch = jest.fn(async (url: string, init: RequestInit) => {
      if (url.includes('/operator/')) {
        const wake = 'x-wake-request' in (init.headers as Record<string, string>);
        if (wake) wakes++;
        else looks++;
        if (wake && status === 'sleeping') status = answersWake;
        const answer = { status, sseToken: 'new.sig' }; // the server sends one in every state
        if (wake) await wakeAnswer;
        return { ok: true, status: 200, json: async () => answer };
      }
      if (status !== 'ready') throw new TypeError('Failed to fetch');
      return { ok: true, status: 200, json: async () => ({}) };
    }) as unknown as typeof fetch;
  });

  afterEach(() => {
    jest.useRealTimers();
    delete window.__TAURI_INTERNALS__;
    global.fetch = originalFetch;
  });

  const newClient = (pass = 'gptme_pat_abc') => new ApiClient(INSTANCE, `Bearer ${pass}`);
  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={new QueryClient()}>{children}</QueryClientProvider>
  );
  const pass = (ms: number) => act(async () => void (await jest.advanceTimersByTimeAsync(ms)));
  const show = async (client: IApiClient, trouble: string | null = 'unreachable') => {
    render(<View client={client} trouble={trouble} />, { wrapper });
    await pass(0);
  };

  it('says so, leaves it asleep until asked, then wakes it and connects', async () => {
    const client = newClient();
    const revive = jest.spyOn(client, 'reviveDeadStreams');
    await show(client);
    await pass(60_000);
    expect(screen.getByRole('status')).toHaveTextContent('Your gptme.ai instance is asleep.');
    expect([wakes, looks]).toEqual([0, 1]);

    fireEvent.click(screen.getByRole('button', { name: 'Wake it up' }));
    await pass(7_000);
    expect(screen.getByRole('status')).toHaveTextContent('waking up');
    expect(client.isConnected$.get()).toBe(false);

    status = 'ready';
    await pass(3_000);
    expect(client.isConnected$.get()).toBe(true);
    expect(revive).toHaveBeenCalledTimes(1);
    expect(screen.getByText('nothing to say')).toBeInTheDocument();
    expect(wakes).toBe(1);
  });

  it('stays connected when the answer to the wake-up fails after that', async () => {
    let refuse!: (reason: Error) => void;
    wakeAnswer = new Promise((_, reject) => (refuse = reject));
    const client = newClient();
    await show(client);
    fireEvent.click(screen.getByRole('button', { name: 'Wake it up' }));
    status = 'ready';
    await pass(3_000);
    expect(client.isConnected$.get()).toBe(true);
    refuse(new TypeError('Failed to fetch'));
    await pass(0);
    expect(screen.getByText('nothing to say')).toBeInTheDocument();
  });

  it('keeps looking when the wake-up was not answered in time', async () => {
    let giveUp!: (reason: Error) => void;
    wakeAnswer = new Promise((_, reject) => (giveUp = reject));
    const client = newClient();
    await show(client);
    fireEvent.click(screen.getByRole('button', { name: 'Wake it up' }));
    await pass(15_000);
    giveUp(new DOMException('aborted', 'AbortError'));
    await pass(3_000);
    expect(screen.getByRole('status')).toHaveTextContent('waking up');
    status = 'ready';
    await pass(3_000);
    expect(screen.getByText('nothing to say')).toBeInTheDocument();
    expect(wakes).toBe(1);
  });

  it('forgets that one instance slept when the app changes to another', async () => {
    const { rerender } = render(<View client={newClient()} trouble="unreachable" />, { wrapper });
    await pass(0);
    expect(screen.getByRole('status')).toHaveTextContent('asleep');
    status = 'ready';
    rerender(<View client={newClient('gptme_pat_def')} trouble="unreachable" />);
    await pass(0);
    expect(screen.getByText('nothing to say')).toBeInTheDocument();
  });

  it.each(['sleeping', 'error', 'network failure'])(
    'ignores an old wake request returning %s after changing servers',
    async (answer) => {
      let finish!: () => void;
      let refuse!: (reason: Error) => void;
      answersWake = answer;
      wakeAnswer = new Promise((resolve, reject) => {
        finish = resolve;
        refuse = reject;
      });
      const first = newClient();
      const { rerender } = render(<View client={first} trouble="unreachable" />, { wrapper });
      await pass(0);
      fireEvent.click(screen.getByRole('button', { name: 'Wake it up' }));

      status = 'sleeping';
      answersWake = 'creating';
      wakeAnswer = undefined;
      const second = newClient('gptme_pat_def');
      rerender(<View client={second} trouble="unreachable" />);
      await pass(0);
      fireEvent.click(screen.getByRole('button', { name: 'Wake it up' }));
      await pass(0);
      if (answer === 'network failure') refuse(new TypeError('Failed to fetch'));
      else finish();
      await pass(0);
      expect(screen.getByRole('status')).toHaveTextContent('waking up');
      status = 'ready';
      await pass(3_000);
      expect(second.isConnected$.get()).toBe(true);
      expect(screen.getByText('nothing to say')).toBeInTheDocument();
    }
  );

  it.each(['sleeping', 'error', 'network failure'])(
    'ignores the first wake returning %s after retrying on the same server',
    async (answer) => {
      let finish!: () => void;
      let refuse!: (reason: Error) => void;
      answersWake = answer;
      wakeAnswer = new Promise((resolve, reject) => {
        finish = resolve;
        refuse = reject;
      });
      const client = newClient();
      await show(client);
      fireEvent.click(screen.getByRole('button', { name: 'Wake it up' }));
      status = 'error';
      await pass(3_000);
      expect(screen.getByRole('status')).toHaveTextContent('did not wake up');

      status = 'sleeping';
      answersWake = 'creating';
      wakeAnswer = undefined;
      fireEvent.click(screen.getByRole('button', { name: 'Try again' }));
      await pass(0);
      if (answer === 'network failure') refuse(new TypeError('Failed to fetch'));
      else finish();
      await pass(0);
      expect(screen.getByRole('status')).toHaveTextContent('waking up');
      status = 'ready';
      await pass(3_000);
      expect(client.isConnected$.get()).toBe(true);
      expect(screen.getByText('nothing to say')).toBeInTheDocument();
    }
  );

  it('finds a sleeping instance after an offline lookup, without a change of trouble', async () => {
    const online = global.fetch;
    global.fetch = jest
      .fn()
      .mockRejectedValueOnce(new TypeError('Failed to fetch'))
      .mockImplementation(online);
    await show(newClient());
    expect(screen.getByText('nothing to say')).toBeInTheDocument();
    await pass(3_000);
    expect(screen.getByRole('button', { name: 'Wake it up' })).toBeInTheDocument();
    expect(wakes).toBe(0);
  });

  it.each([400, 401, 403, 404])(
    'does not repeat a status lookup refused with HTTP %s',
    async (httpStatus) => {
      const fetch = jest.fn().mockResolvedValue({
        ok: false,
        status: httpStatus,
        json: async () => ({ error: httpStatus === 403 ? 'insufficient_scope' : 'not_found' }),
      });
      global.fetch = fetch;
      const client = newClient();
      await show(client);
      expect(client.signInEnded$.get()).toBe(false);
      await pass(30_000);
      expect(fetch).toHaveBeenCalledTimes(1);
      expect(screen.getByText('nothing to say')).toBeInTheDocument();
    }
  );

  it.each([408, 429, 503])(
    'retries a transient HTTP %s status lookup without waking',
    async (httpStatus) => {
      const online = global.fetch;
      global.fetch = jest
        .fn()
        .mockResolvedValueOnce({
          ok: false,
          status: httpStatus,
          json: async () => ({ error: 'temporarily_unavailable' }),
        })
        .mockImplementation(online);
      await show(newClient());
      await pass(3_000);
      expect(screen.getByRole('button', { name: 'Wake it up' })).toBeInTheDocument();
      expect(wakes).toBe(0);
    }
  );

  it.each([400, 401, 403, 404])(
    'retains a refused HTTP %s lookup when its error body stalls',
    async (httpStatus) => {
      const fetch = jest.fn(async (_url, init: RequestInit) => ({
        ok: false,
        status: httpStatus,
        json: () =>
          new Promise((_, reject) => {
            init.signal!.addEventListener('abort', () =>
              reject(new DOMException('aborted', 'AbortError'))
            );
          }),
      }));
      global.fetch = fetch as unknown as typeof global.fetch;
      await show(newClient());
      await pass(30_000);
      expect(fetch).toHaveBeenCalledTimes(1);
      expect(screen.getByText('nothing to say')).toBeInTheDocument();
    }
  );

  it.each([false, true])(
    'preserves refused status with a stalled body for wake=%s',
    async (wake) => {
      global.fetch = jest.fn(async (_url, init: RequestInit) => ({
        ok: false,
        status: 403,
        json: () =>
          new Promise((_, reject) => {
            init.signal!.addEventListener('abort', () =>
              reject(new DOMException('aborted', 'AbortError'))
            );
          }),
      })) as unknown as typeof global.fetch;
      const result = newClient()
        .getCloudInstanceStatus({ wake })
        .catch((err) => err);
      await pass(0);
      await pass(wake ? 15_000 : 4_000);
      expect(await result).toMatchObject({ status: 403 });
    }
  );

  it.each([403, 404])('stops waking polls immediately on HTTP %s', async (httpStatus) => {
    await show(newClient());
    fireEvent.click(screen.getByRole('button', { name: 'Wake it up' }));
    await pass(0);
    expect(screen.getByRole('status')).toHaveTextContent('waking up');
    const fetch = jest.fn().mockResolvedValue({
      ok: false,
      status: httpStatus,
      json: async () => ({ error: 'insufficient_scope' }),
    });
    global.fetch = fetch;
    await pass(3_000);
    expect(screen.getByRole('button', { name: 'Try again' })).toBeInTheDocument();
    await pass(30_000);
    expect(fetch).toHaveBeenCalledTimes(1);
    expect(wakes).toBe(1);
  });

  it('does not retry the lookup once its sign-in has ended', async () => {
    const fetch = jest.fn().mockResolvedValue({
      ok: false,
      status: 401,
      json: async () => ({ error: 'token_revoked' }),
    });
    global.fetch = fetch;
    const client = newClient();
    await show(client);
    expect(client.signInEnded$.get()).toBe(true);
    await pass(30_000);
    expect(fetch).toHaveBeenCalledTimes(1);
  });

  it('cancels the failed-lookup retry when the notice unmounts', async () => {
    const fetch = jest.fn().mockRejectedValue(new TypeError('Failed to fetch'));
    global.fetch = fetch;
    const { unmount } = render(<View client={newClient()} trouble="unreachable" />, { wrapper });
    await pass(0);
    unmount();
    await pass(30_000);
    expect(fetch).toHaveBeenCalledTimes(1);
  });

  it.each(['unmount', 'change servers', 'clear trouble'])(
    'does not revive streams or invalidate queries after %s during a connection probe',
    async (change) => {
      const client = newClient();
      const revive = jest.spyOn(client, 'reviveDeadStreams');
      const queryClient = new QueryClient();
      const invalidate = jest.spyOn(queryClient, 'invalidateQueries');
      const { rerender, unmount } = render(<View client={client} trouble="unreachable" />, {
        wrapper: ({ children }) => (
          <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
        ),
      });
      await pass(0);
      fireEvent.click(screen.getByRole('button', { name: 'Wake it up' }));
      await pass(0);

      const online = global.fetch;
      let finish!: (response: unknown) => void;
      const probe = new Promise((resolve) => (finish = resolve));
      global.fetch = jest.fn((url, init) =>
        String(url) === `${INSTANCE}/api/v2` ? probe : online(url, init)
      ) as typeof fetch;
      status = 'ready';
      await pass(3_000);
      expect(global.fetch).toHaveBeenCalledWith(
        `${INSTANCE}/api/v2`,
        expect.objectContaining({ signal: expect.any(AbortSignal) })
      );
      expect(client.isConnected$.get()).toBe(false);

      if (change === 'unmount') unmount();
      else
        rerender(
          <View
            client={change === 'change servers' ? newClient('gptme_pat_def') : client}
            trouble={change === 'clear trouble' ? null : 'unreachable'}
          />
        );
      await pass(0);
      finish({ ok: true, status: 200, json: async () => ({}) });
      await pass(0);
      expect(client.isConnected$.get()).toBe(true);
      expect(revive).not.toHaveBeenCalled();
      expect(invalidate).not.toHaveBeenCalled();
    }
  );

  it('gives up while a ready instance stalls its probe body, and ignores a late answer', async () => {
    const client = newClient();
    const revive = jest.spyOn(client, 'reviveDeadStreams');
    const queryClient = new QueryClient();
    const invalidate = jest.spyOn(queryClient, 'invalidateQueries');
    render(<View client={client} trouble="unreachable" />, {
      wrapper: ({ children }) => (
        <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
      ),
    });
    await pass(0);
    fireEvent.click(screen.getByRole('button', { name: 'Wake it up' }));
    await pass(0);
    const online = global.fetch;
    let finish!: (body: unknown) => void;
    const body = new Promise((resolve) => (finish = resolve));
    const readBody = jest.fn(() => body);
    global.fetch = jest.fn((url, init) =>
      String(url) === `${INSTANCE}/api/v2`
        ? Promise.resolve({ ok: true, status: 200, json: readBody })
        : online(url, init)
    ) as typeof fetch;
    status = 'ready';
    await pass(3_000);
    expect(readBody).toHaveBeenCalledTimes(1);
    expect(client.isConnected$.get()).toBe(false);
    await pass(177_000);
    expect(screen.getByRole('button', { name: 'Try again' })).toBeInTheDocument();
    finish({});
    await pass(0);
    expect(revive).not.toHaveBeenCalled();
    expect(invalidate).not.toHaveBeenCalled();
    expect(screen.getByRole('button', { name: 'Try again' })).toBeInTheDocument();
  });

  it('connects to an instance that boots after it was given up on', async () => {
    const client = newClient();
    await show(client);
    fireEvent.click(screen.getByRole('button', { name: 'Wake it up' }));
    await pass(180_000);
    expect(screen.getByRole('status')).toHaveTextContent('did not wake up');
    await pass(60_000);
    expect(screen.getByRole('button', { name: 'Try again' })).toBeInTheDocument();

    status = 'ready';
    await pass(30_000);
    expect(client.isConnected$.get()).toBe(true);
    expect(screen.getByText('nothing to say')).toBeInTheDocument();
    expect(wakes).toBe(1);
  });

  it('connects to an instance that was woken from another tab', async () => {
    const client = newClient();
    const { rerender } = render(<View client={client} trouble="reconnecting" />, { wrapper });
    await pass(0);
    expect(screen.getByRole('status')).toHaveTextContent('asleep');

    status = 'ready';
    rerender(<View client={client} trouble="disconnected" />);
    await pass(0);
    expect(screen.getByRole('status')).toHaveTextContent('waking up');
    await pass(3_000);
    expect(client.isConnected$.get()).toBe(true);
    expect(screen.getByText('nothing to say')).toBeInTheDocument();
    expect(wakes).toBe(0);
  });

  it('leaves the entry of the server alone while it only looks', async () => {
    const client = newClient();
    await show(client);
    fireEvent.click(screen.getByRole('button', { name: 'Wake it up' }));
    await pass(7_000);
    expect(looks).toBeGreaterThan(1);
    expect(client.sseToken).toBeNull(); // a changed one makes the app connect anew
  });

  it.each([
    ['the person may not wake it', () => (answersWake = 'sleeping'), 0],
    ['it never gets ready', () => {}, 190_000],
  ])('offers to try again when %s', async (_name, prepare, wait) => {
    prepare();
    await show(newClient());
    fireEvent.click(screen.getByRole('button', { name: 'Wake it up' }));
    await pass(wait);
    expect(screen.getByRole('status')).toHaveTextContent('did not wake up');
    expect(screen.getByRole('button', { name: 'Try again' })).toBeInTheDocument();
  });

  it.each([
    ['nothing is wrong', 'gptme_pat_abc', 'sleeping', null, 0],
    ['the instance is up', 'gptme_pat_abc', 'ready', 'unreachable', 1],
    ['the app has the sign-in of a browser', 'h.e.s', 'sleeping', 'unreachable', 0],
  ])('says nothing when %s', async (_name, token, now, trouble, asked) => {
    status = now;
    await show(newClient(token), trouble);
    expect(screen.getByText('nothing to say')).toBeInTheDocument();
    expect(looks).toBe(asked);
  });
});
