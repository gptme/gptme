/** @jest-environment node */

// The extension service worker against a fake server: what it sends, and what
// it forwards to the side panel.

type Listener = (...args: unknown[]) => unknown;

function hook() {
  const listeners: Listener[] = [];
  return { listeners, addListener: (fn: Listener) => listeners.push(fn) };
}

const onConnect = hook();
const onMessage = hook();
const area = { get: async () => ({}), set: async () => {}, remove: async () => {} };

const requests: { url: string; body?: unknown }[] = [];
let events: ReadableStreamDefaultController<Uint8Array>;

const emit = (event: Record<string, unknown>) =>
  events.enqueue(new TextEncoder().encode(`data: ${JSON.stringify(event)}\n\n`));
const tick = () => new Promise((resolve) => setTimeout(resolve, 10));

beforeAll(async () => {
  Object.assign(globalThis, {
    chrome: {
      runtime: { onConnect, onMessage },
      storage: { sync: area, local: area, session: area },
      action: { onClicked: hook() },
    },
    fetch: jest.fn(async (url: string, init?: RequestInit) => {
      requests.push({ url, body: init?.body ? JSON.parse(String(init.body)) : undefined });
      if (!url.endsWith('/events')) return new Response('{}');
      return new Response(new ReadableStream({ start: (c) => void (events = c) }));
    }),
  });
  await import('../../../extension/background');
});

it('steps with the stream session and keeps streaming past a tool request', async () => {
  const fromPanel = hook();
  const posted: Record<string, unknown>[] = [];
  onConnect.listeners[0]({
    name: 'gptme-stream',
    onDisconnect: hook(),
    onMessage: fromPanel,
    postMessage: (msg: Record<string, unknown>) => posted.push(msg),
  });

  fromPanel.listeners[0]({ type: 'SEND_AND_STEP', convId: 'c1', content: 'hi' });
  await tick();
  expect(requests.some((r) => r.url.endsWith('/step'))).toBe(false);

  emit({ type: 'connected', session_id: 's1' });
  await tick();
  expect(requests.find((r) => r.url.endsWith('/step'))?.body).toEqual({ session_id: 's1' });

  emit({ type: 'generation_complete' });
  emit({
    type: 'tool_pending',
    tool_id: 't1',
    auto_confirm: false,
    tooluse: { tool: 'save', args: ['save a.txt'], content: 'body' },
  });
  emit({ type: 'step_complete' });
  emit({ type: 'tool_output', output: 'Saved to a.txt' });
  await tick();

  expect(posted.map((m) => m.type)).toEqual([
    'STARTED',
    'REPLY',
    'TOOL_PENDING',
    'STEP_COMPLETE',
    'TOOL_OUTPUT',
  ]);
  expect(posted[2].tool).toEqual({ toolId: 't1', title: 'save a.txt', body: 'body' });

  const response = await new Promise((resolve) =>
    onMessage.listeners[0](
      { type: 'CONFIRM_TOOL', convId: 'c1', toolId: 't1', action: 'skip' },
      {},
      resolve
    )
  );
  expect(response).toEqual({ ok: true, alreadyHandled: false });
  expect(requests.at(-1)).toEqual({
    url: 'http://localhost:5700/api/v2/conversations/c1/tool/confirm',
    body: { tool_id: 't1', action: 'skip' },
  });
});
