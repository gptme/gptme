import { act, renderHook, waitFor } from '@testing-library/react';
import { observable } from '@legendapp/state';
import { useConversation } from '@/hooks/useConversation';
import { ApiClient } from '@/utils/api';
import { conversations$ } from '@/stores/conversations';
import type { Message } from '@/types/conversation';

// The real client against a small server whose history answer waits for `deliver()`.
let client: ApiClient;
jest.mock('@/contexts/ApiContext', () => ({
  useApi: () => ({
    api: client,
    getClient: () => client,
    isConnected$: observable(true),
    connectionConfig: { baseUrl: 'http://localhost:5700', authToken: null, useAuthToken: false },
  }),
}));
const mockToast = jest.fn();
jest.mock('@/components/ui/use-toast', () => ({ useToast: () => ({ toast: mockToast }) }));
jest.mock('@/contexts/SettingsContext', () => ({
  useSettings: () => ({ settings: {}, updateSettings: jest.fn() }),
}));

const EARLIER: Message = {
  role: 'user',
  content: 'Earlier question',
  timestamp: '2026-12-01T00:00:00Z',
};
const originalFetch = global.fetch;
const originalEventSource = global.EventSource;
let saved: Message[];
let steps: string[];
let deliver: (() => void) | undefined;
let historyFails: boolean;
let id: string;
let count = 0;

const answer = (body: unknown, status = 200) =>
  ({ ok: status < 400, status, headers: new Headers(), json: async () => body }) as Response;

class GreetingEventSource {
  readyState = 0;
  onopen?: () => void;
  onmessage?: (event: { data: string }) => void;
  constructor() {
    setTimeout(() => {
      if (this.readyState === 2) return;
      this.readyState = 1;
      this.onopen?.();
      this.onmessage?.({ data: JSON.stringify({ type: 'connected', session_id: 's1' }) });
    }, 20);
  }
  addEventListener() {}
  close() {
    this.readyState = 2;
  }
}

beforeEach(() => {
  id = `chat-${count++}`;
  conversations$.set(new Map());
  saved = [EARLIER];
  steps = [];
  historyFails = false;
  deliver = undefined;
  jest.spyOn(console, 'log').mockImplementation(() => {});
  jest.spyOn(console, 'warn').mockImplementation(() => {});
  jest.spyOn(console, 'error').mockImplementation(() => {});
  global.EventSource = GreetingEventSource as unknown as typeof EventSource;
  global.fetch = jest.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    if (!String(input).includes(`/conversations/${id}`)) return answer({});
    const [, path = ''] = String(input).split(`/conversations/${id}`);
    if (path === '/step') {
      steps.push(JSON.parse(String(init!.body)).session_id);
      return answer({ status: 'ok' });
    }
    if (path === '/config') return answer({});
    if (path !== '' && !path.startsWith('?')) return answer({});
    if (init?.method === 'POST') {
      const { role, content, client_id } = JSON.parse(String(init.body));
      saved.push({
        role,
        content,
        timestamp: new Date().toISOString().replace('Z', '123Z'),
        ...(client_id && { metadata: { client_id } }),
      });
      return answer({ status: 'ok' });
    }
    const read = [...saved];
    return new Promise<Response>((resolve, reject) => {
      init?.signal?.addEventListener('abort', () =>
        reject(new DOMException('Aborted', 'AbortError'))
      );
      deliver = () =>
        resolve(
          historyFails
            ? answer({ error: 'Broken' }, 500)
            : answer({ id, name: 'Chat', log: read, logfile: id, branches: {}, workspace: '.' })
        );
    });
  }) as typeof fetch;
  client = new ApiClient('http://localhost:5700');
  client.setConnected(true);
});
afterEach(() => {
  client.closeEventStream(id);
  global.fetch = originalFetch;
  global.EventSource = originalEventSource;
  jest.restoreAllMocks();
});

const shown = () => conversations$.get(id)!.data.log.get();

async function openAndSend() {
  const hook = renderHook(() => useConversation(id));
  await waitFor(() => expect(deliver).toBeDefined());
  act(() => void hook.result.current.sendMessage({ message: 'New question' }));
  await waitFor(() => expect(saved).toHaveLength(2));
  return hook;
}

it('keeps and answers a message sent before the history is there', async () => {
  await openAndSend();
  await act(async () => deliver!());

  await waitFor(() => expect(steps).toEqual(['s1']));
  expect(shown().map(({ content }) => content)).toEqual(['Earlier question', 'New question']);
  expect(shown()[1]._status).toBe('sent');
});

it('answers it when an earlier step of this tab is long over', async () => {
  // Its controller stays behind, and the next step aborts whatever still uses it.
  client.sessions$.set('another-chat', 's0');
  await client.step('another-chat');
  await openAndSend();
  await act(async () => deliver!());

  await waitFor(() => expect(steps).toEqual(['s1']));
  expect(shown()).toHaveLength(2);
});

it('answers it when the chat is left before the history is there', async () => {
  const { unmount } = await openAndSend();
  unmount();
  await act(async () => deliver!());

  await waitFor(() => expect(steps).toEqual(['s1']));
});

it('answers it when a message in another chat is sent meanwhile', async () => {
  await openAndSend();
  client.sessions$.set('another-chat', 's0');
  await client.step('another-chat');
  await act(async () => deliver!());

  await waitFor(() => expect(steps).toEqual(['s1']));
});

it('does not start a turn that was stopped while the chat was opening', async () => {
  const { result } = await openAndSend();
  await act(async () => result.current.interruptGeneration());
  await act(async () => deliver!());
  await waitFor(() => expect(conversations$.get(id)!.isConnected.get()).toBe(true));
  await act(async () => new Promise((resolve) => setTimeout(resolve, 150)));

  expect(steps).toEqual([]);
  expect(shown()).toHaveLength(2);
});

it('leaves a replaced client alone when a message is sent afterwards', async () => {
  const subscribe = jest.spyOn(ApiClient.prototype, 'subscribeToEvents');
  const old = client;
  const { rerender, result, unmount } = renderHook(() => useConversation(id));
  await waitFor(() => expect(deliver).toBeDefined());
  const deliverOld = deliver!;
  deliver = undefined;
  client = new ApiClient('http://localhost:5700');
  client.setConnected(true);
  rerender();
  await waitFor(() => expect(deliver).toBeDefined());
  act(() => void result.current.sendMessage({ message: 'New question' }));
  await waitFor(() => expect(saved).toHaveLength(2));

  await act(async () => deliverOld());
  expect(subscribe).not.toHaveBeenCalled();
  await act(async () => deliver!());
  await waitFor(() => expect(steps).toEqual(['s1']));
  expect(subscribe.mock.contexts).not.toContain(old);
  unmount();
});

it('does not open a chat that was left without sending', async () => {
  const subscribe = jest.spyOn(ApiClient.prototype, 'subscribeToEvents');
  const { unmount } = renderHook(() => useConversation(id));
  await waitFor(() => expect(deliver).toBeDefined());
  unmount();
  await act(async () => deliver!());

  expect(subscribe).not.toHaveBeenCalled();
});

it('does not bring back a chat that was deleted while it was opening', async () => {
  const subscribe = jest.spyOn(ApiClient.prototype, 'subscribeToEvents');
  const { unmount } = await openAndSend();
  unmount();
  conversations$.delete(id);
  await act(async () => deliver!());

  expect(subscribe).not.toHaveBeenCalled();
  expect(conversations$.get().has(id)).toBe(false);
});

it('offers Retry when the history cannot be loaded', async () => {
  await openAndSend();
  historyFails = true;
  await act(async () => deliver!());

  await waitFor(() => expect(shown()[0]?._status).toBe('failed'));
  expect(shown()[0]).toMatchObject({
    content: 'New question',
    _retry: { persistence: 'saved' },
  });
  expect(steps).toEqual([]);
});
