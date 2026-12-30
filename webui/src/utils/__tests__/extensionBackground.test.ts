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
const disconnects: Listener[] = [];

afterEach(() => {
  disconnects.splice(0).forEach((disconnect) => disconnect());
  requests.length = 0;
});
const area = { get: async () => ({}), set: async () => {}, remove: async () => {} };

const requests: { url: string; body?: unknown }[] = [];
const broadcasts: Record<string, unknown>[] = [];
let events: ReadableStreamDefaultController<Uint8Array>;

const emit = (event: Record<string, unknown>) =>
  events.enqueue(new TextEncoder().encode(`data: ${JSON.stringify(event)}\n\n`));
const tick = () => new Promise((resolve) => setTimeout(resolve, 10));

beforeAll(async () => {
  Object.assign(globalThis, {
    chrome: {
      runtime: {
        onConnect,
        onMessage,
        sendMessage: async (msg: Record<string, unknown>) => void broadcasts.push(msg),
      },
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
  const connect = onConnect.listeners[0];
  onConnect.listeners[0] = (port: unknown) => {
    const typed = port as { onDisconnect: ReturnType<typeof hook> };
    connect(port);
    disconnects.push(...typed.onDisconnect.listeners);
  };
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
    'ACCEPTED',
    'STARTED',
    'REPLY',
    'TOOL_PENDING',
    'STEP_COMPLETE',
    'TOOL_OUTPUT',
  ]);
  expect(posted[3].tool).toEqual({ toolId: 't1', title: 'save a.txt', body: 'body' });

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

async function attachAndEmit(
  fromPanel: ReturnType<typeof hook>,
  posted: Record<string, unknown>[],
  connected: Record<string, unknown>
) {
  posted.length = 0;
  fromPanel.listeners[0]({ type: 'ATTACH', convId: 'c1' });
  await tick();
  emit(connected);
  await tick();
}

it('keeps the attach stream while the server is generating or executing a tool', async () => {
  const fromPanel = hook();
  const posted: Record<string, unknown>[] = [];
  onConnect.listeners[0]({
    name: 'gptme-stream',
    onDisconnect: hook(),
    onMessage: fromPanel,
    postMessage: (msg: Record<string, unknown>) => posted.push(msg),
  });

  await attachAndEmit(fromPanel, posted, {
    type: 'connected',
    session_id: 's1',
    generating: true,
    pending_tools: [],
    executing_tools: [],
  });
  expect(posted).toEqual([
    expect.objectContaining({ type: 'SNAPSHOT', generating: true, pendingTools: [] }),
  ]);

  emit({ type: 'generation_progress', token: 'hi' });
  await tick();
  expect(posted.map((m) => m.type)).toEqual(['SNAPSHOT', 'TOKEN']);
  expect(posted.at(-1)).toMatchObject({ token: 'hi' });

  await attachAndEmit(fromPanel, posted, {
    type: 'connected',
    session_id: 's1',
    generating: false,
    pending_tools: [],
    executing_tools: ['t-run'],
  });
  // The server is not generating; the running tool is reported on its own.
  expect(posted).toEqual([
    expect.objectContaining({
      type: 'SNAPSHOT',
      generating: false,
      runningTools: ['t-run'],
      pendingTools: [],
    }),
  ]);
  emit({ type: 'tool_output', output: 'done' });
  await tick();
  expect(posted.map((m) => m.type)).toEqual(['SNAPSHOT', 'TOOL_OUTPUT']);
});

it('closes an idle attach stream so later tokens are dropped', async () => {
  const fromPanel = hook();
  const posted: Record<string, unknown>[] = [];
  onConnect.listeners[0]({
    name: 'gptme-stream',
    onDisconnect: hook(),
    onMessage: fromPanel,
    postMessage: (msg: Record<string, unknown>) => posted.push(msg),
  });

  await attachAndEmit(fromPanel, posted, {
    type: 'connected',
    session_id: 's1',
    generating: false,
    pending_tools: [],
    executing_tools: [],
  });
  expect(posted).toEqual([
    expect.objectContaining({ type: 'SNAPSHOT', generating: false, pendingTools: [] }),
  ]);
  emit({ type: 'generation_progress', token: 'late' });
  await tick();
  expect(posted.map((m) => m.type)).toEqual(['SNAPSHOT']);
});

it('posts the attach snapshot before events that arrive in the same read', async () => {
  const fromPanel = hook();
  const posted: Record<string, unknown>[] = [];
  onConnect.listeners[0]({
    name: 'gptme-stream',
    onDisconnect: hook(),
    onMessage: fromPanel,
    postMessage: (msg: Record<string, unknown>) => posted.push(msg),
  });

  posted.length = 0;
  fromPanel.listeners[0]({ type: 'ATTACH', convId: 'c1' });
  await tick();
  // One network read: `connected` followed by the completion that ends the turn.
  const frame = (e: Record<string, unknown>) => `data: ${JSON.stringify(e)}\n\n`;
  events.enqueue(
    new TextEncoder().encode(
      frame({ type: 'connected', session_id: 's1', generating: true }) +
        frame({ type: 'generation_complete', message: { content: 'done' } }) +
        frame({ type: 'step_complete' })
    )
  );
  await tick();
  expect(posted.map((m) => m.type)).toEqual(['SNAPSHOT', 'REPLY', 'STEP_COMPLETE']);
});

it('keeps a generating attach through an idle snapshot until its completion events', async () => {
  const a = panel();
  a.send({ type: 'ATTACH', convId: 'c1' });
  await tick();
  emit({ type: 'connected', session_id: 's1', generating: true });
  emit({ type: 'generation_progress', token: 'partial' });
  // An authoritative refresh can report idle before the completion frames arrive.
  emit({ type: 'tool_state', generating: false, pending_tools: [], executing_tools: [] });
  emit({ type: 'generation_complete', message: { content: 'complete reply' } });
  emit({ type: 'step_complete' });
  await tick();
  expect(a.posted.map((m) => m.type)).toEqual([
    'SNAPSHOT',
    'TOKEN',
    'TOOL_STATE',
    'REPLY',
    'STEP_COMPLETE',
  ]);
  expect(a.posted.at(-2)).toMatchObject({ content: 'complete reply' });

  const b = panel();
  b.send({ type: 'ATTACH', convId: 'c1' });
  await tick();
  expect(b.posted).toEqual([]);
  expect(requests.filter((r) => r.url.endsWith('/events'))).toHaveLength(2);
});

it('keeps ownership through tool completion until the server continuation finishes', async () => {
  const a = panel();
  a.send({ type: 'SEND_AND_STEP', convId: 'c1', content: 'run it' });
  await tick();
  emit({ type: 'connected', session_id: 's1' });
  emit({ type: 'tool_pending', tool_id: 'auto1', auto_confirm: true });
  emit({ type: 'step_complete' });
  emit({ type: 'tool_complete', tool_id: 'auto1' });
  await tick();
  // session_step.py emits tool_complete before electing and starting the reply.
  const b = panel();
  b.send({ type: 'ATTACH', convId: 'c1' });
  await tick();
  expect(b.posted).toEqual([expect.objectContaining({ type: 'ERROR', terminal: true })]);
  emit({ type: 'generation_started' });
  emit({ type: 'generation_progress', token: 'follow-up' });
  emit({ type: 'generation_complete', message: { content: 'follow-up reply' } });
  emit({ type: 'step_complete' });
  await tick();
  expect(a.posted).toContainEqual({ type: 'TOKEN', convId: 'c1', token: 'follow-up' });
  expect(a.posted.at(-1)).toMatchObject({ type: 'STEP_COMPLETE' });
  b.send({ type: 'ATTACH', convId: 'c1' });
  await tick();
  expect(requests.filter((r) => r.url.endsWith('/events'))).toHaveLength(2);
});

it('tells the panel to empty the half reply when the server asks the provider again', async () => {
  const fromPanel = hook();
  const posted: Record<string, unknown>[] = [];
  onConnect.listeners[0]({
    name: 'gptme-stream',
    onDisconnect: hook(),
    onMessage: fromPanel,
    postMessage: (msg: Record<string, unknown>) => posted.push(msg),
  });

  await attachAndEmit(fromPanel, posted, {
    type: 'connected',
    session_id: 's1',
    generating: true,
  });
  emit({ type: 'generation_progress', token: 'Day 1:' });
  emit({ type: 'generation_retry', attempt: 2, max_attempts: 11, delay: 1, reason: 'x' });
  emit({ type: 'generation_progress', token: 'Day 1: Alfama' });
  await tick();
  const types = posted.map((m) => m.type);
  expect(types.slice(-3)).toEqual(['TOKEN', 'GENERATING', 'TOKEN']);
});

it('forwards tool state, running calls and their completion', async () => {
  const fromPanel = hook();
  const posted: Record<string, unknown>[] = [];
  onConnect.listeners[0]({
    name: 'gptme-stream',
    onDisconnect: hook(),
    onMessage: fromPanel,
    postMessage: (msg: Record<string, unknown>) => posted.push(msg),
  });

  await attachAndEmit(fromPanel, posted, {
    type: 'connected',
    session_id: 's1',
    generating: true,
  });
  emit({ type: 'tool_pending', tool_id: 'auto', auto_confirm: true });
  emit({ type: 'tool_state', generating: true, pending_tools: [], executing_tools: ['auto'] });
  emit({ type: 'tool_complete', tool_id: 'auto' });
  await tick();
  expect(posted.slice(1)).toEqual([
    { type: 'TOOL_RUNNING', toolId: 'auto', convId: 'c1' },
    {
      type: 'TOOL_STATE',
      pendingTools: [],
      runningTools: ['auto'],
      generating: true,
      convId: 'c1',
    },
    { type: 'TOOL_COMPLETE', toolId: 'auto', convId: 'c1' },
  ]);
});

it('does not open a stream for an attach whose panel port already closed', async () => {
  const fromPanel = hook();
  const closePanel = hook();
  onConnect.listeners[0]({
    name: 'gptme-stream',
    onDisconnect: closePanel,
    onMessage: fromPanel,
    postMessage: () => {},
  });
  const before = requests.filter((r) => r.url.endsWith('/events')).length;

  // The panel replaced this port (a send) before the worker finished starting the attach.
  fromPanel.listeners[0]({ type: 'ATTACH', convId: 'c-closed' });
  closePanel.listeners[0]();
  await tick();

  expect(requests.filter((r) => r.url.endsWith('/events')).length).toBe(before);
});

function panel() {
  const fromPanel = hook();
  const closePanel = hook();
  const posted: Record<string, unknown>[] = [];
  onConnect.listeners[0]({
    name: 'gptme-stream',
    onDisconnect: closePanel,
    onMessage: fromPanel,
    postMessage: (msg: Record<string, unknown>) => posted.push(msg),
  });
  return { posted, send: fromPanel.listeners[0], close: closePanel.listeners[0] };
}

it('sends a terminal notice on send takeover and keeps the new stream after the old owner disconnects', async () => {
  const a = panel();
  a.send({ type: 'SEND_AND_STEP', convId: 'c1', content: 'first' });
  await tick();
  emit({ type: 'connected', session_id: 's1' });
  await tick();
  const b = panel();
  b.send({ type: 'SEND_AND_STEP', convId: 'c1', content: 'second' });
  await tick();
  expect(a.posted.at(-1)).toEqual({
    type: 'ERROR',
    convId: 'c1',
    terminal: true,
    error: 'Another panel took over this conversation stream',
  });
  a.close();
  emit({ type: 'connected', session_id: 's2' });
  emit({ type: 'generation_progress', token: 'second reply' });
  await tick();
  expect(b.posted).toContainEqual({ type: 'TOKEN', convId: 'c1', token: 'second reply' });
  expect(requests.filter((r) => r.url.endsWith('/step')).map((r) => r.body)).toEqual([
    { session_id: 's1' },
    { session_id: 's2' },
  ]);
});

it('does not let a passive attach take over another panel, including before connected', async () => {
  const a = panel();
  a.send({ type: 'SEND_AND_STEP', convId: 'c1', content: 'first' });
  await tick();
  const b = panel();
  b.send({ type: 'ATTACH', convId: 'c1' });
  await tick();
  expect(requests.filter((r) => r.url.endsWith('/events'))).toHaveLength(1);
  expect(a.posted.filter((m) => m.type !== 'ACCEPTED')).toEqual([]);
  emit({ type: 'connected', session_id: 's1' });
  emit({ type: 'generation_progress', token: 'still here' });
  await tick();
  expect(a.posted).toContainEqual({ type: 'TOKEN', convId: 'c1', token: 'still here' });
  expect(b.posted).toEqual([
    {
      type: 'ERROR',
      convId: 'c1',
      terminal: true,
      error: 'Another panel already owns this conversation stream',
    },
  ]);
});

it('does not notify the owner when its own send replaces the stream or it cancels', async () => {
  const a = panel();
  a.send({ type: 'SEND_AND_STEP', convId: 'c1', content: 'first' });
  await tick();
  a.send({ type: 'SEND_AND_STEP', convId: 'c1', content: 'second' });
  await tick();
  a.send({ type: 'CANCEL' });
  await tick();
  expect(a.posted.filter((m) => m.type !== 'ACCEPTED')).toEqual([]);
});

it.each(['displaced', 'passive attach'])('ignores CANCEL from a %s non-owner', async (kind) => {
  const a = panel();
  const b = panel();
  if (kind === 'displaced') {
    a.send({ type: 'SEND_AND_STEP', convId: 'c1', content: 'first' });
    await tick();
  }
  b.send({ type: 'SEND_AND_STEP', convId: 'c1', content: 'second' });
  await tick();
  if (kind === 'passive attach') {
    a.send({ type: 'ATTACH', convId: 'c1' });
    await tick();
  }
  a.send({ type: 'CANCEL' });
  await tick();
  emit({ type: 'connected', session_id: 's2' });
  emit({ type: 'generation_progress', token: 'new owner' });
  await tick();
  expect(b.posted).toContainEqual({ type: 'TOKEN', convId: 'c1', token: 'new owner' });
  expect(requests).toContainEqual(
    expect.objectContaining({ url: expect.stringMatching(/\/step$/), body: { session_id: 's2' } })
  );
});

it('lets another panel attach after a send finishes idle', async () => {
  const a = panel();
  a.send({ type: 'SEND_AND_STEP', convId: 'c1', content: 'first' });
  await tick();
  emit({ type: 'connected', session_id: 's1' });
  emit({ type: 'generation_complete', message: { content: 'done' } });
  emit({ type: 'step_complete' });
  await tick();
  const b = panel();
  b.send({ type: 'ATTACH', convId: 'c1' });
  await tick();
  expect(requests.filter((r) => r.url.endsWith('/events'))).toHaveLength(2);
  emit({ type: 'connected', session_id: 's2', generating: false, pending_tools: [] });
  await tick();
  expect(b.posted).toEqual([
    expect.objectContaining({ type: 'SNAPSHOT', generating: false, pendingTools: [] }),
  ]);
  expect(a.posted.some((m) => m.type === 'ERROR')).toBe(false);
  expect(requests.filter((r) => r.url.endsWith('/step'))).toHaveLength(1);
});

it.each(['pending', 'executing'])(
  'keeps the owner across step_complete with a %s tool',
  async (kind) => {
    const a = panel();
    a.send({ type: 'SEND_AND_STEP', convId: 'c1', content: 'run it' });
    await tick();
    emit({ type: 'connected', session_id: 's1' });
    emit({ type: 'tool_pending', tool_id: 't1', auto_confirm: kind === 'executing' });
    emit({ type: 'step_complete' });
    await tick();
    const b = panel();
    b.send({ type: 'ATTACH', convId: 'c1' });
    await tick();
    expect(b.posted).toEqual([expect.objectContaining({ type: 'ERROR', terminal: true })]);
    emit({ type: 'tool_state', generating: false, pending_tools: [], executing_tools: [] });
    await tick();
    b.send({ type: 'ATTACH', convId: 'c1' });
    await tick();
    expect(requests.filter((r) => r.url.endsWith('/events'))).toHaveLength(2);
    emit({
      type: 'connected',
      session_id: 's2',
      pending_tools: [{ tool_id: 'left', tooluse: { tool: 'save' } }],
    });
    await tick();
    expect(b.posted.at(-1)).toMatchObject({
      type: 'SNAPSHOT',
      pendingTools: [{ toolId: 'left', title: 'save', body: '' }],
    });
  }
);

it('releases ownership after the last pending call is skipped and the reply finishes', async () => {
  const a = panel();
  a.send({ type: 'SEND_AND_STEP', convId: 'c1', content: 'run it' });
  await tick();
  emit({ type: 'connected', session_id: 's1' });
  emit({ type: 'generation_started' });
  emit({ type: 'tool_pending', tool_id: 't1', auto_confirm: false });
  emit({ type: 'step_complete' });
  await tick();
  await new Promise((resolve) =>
    onMessage.listeners[0](
      { type: 'CONFIRM_TOOL', convId: 'c1', toolId: 't1', action: 'skip' },
      {},
      resolve
    )
  );
  // Skipping the last call starts the next reply with no tool_running or tool_state.
  emit({ type: 'generation_started' });
  emit({ type: 'generation_complete', message: { content: 'ok, skipped' } });
  emit({ type: 'step_complete' });
  await tick();
  const b = panel();
  b.send({ type: 'ATTACH', convId: 'c1' });
  await tick();
  expect(b.posted).toEqual([]);
  expect(requests.filter((r) => r.url.endsWith('/events'))).toHaveLength(2);
});

it('sends the panel prompt where the server reads it', async () => {
  await new Promise((resolve) =>
    onMessage.listeners[0](
      { type: 'CREATE_CONV', convId: 'c9', systemMsg: 'Be brief' },
      {},
      resolve
    )
  );
  expect(requests.find((r) => r.url.endsWith('/conversations/c9'))?.body).toEqual({
    config: { chat: { system_prompt: 'Be brief' } },
  });
});

it('says when the server has the question, and uses up the selection it carried', async () => {
  const fromPanel = hook();
  const posted: Record<string, unknown>[] = [];
  const set = jest.spyOn(area, 'set');
  area.get = async () => ({ lastSelection: 'eat fish' });
  try {
    onConnect.listeners[0]({
      name: 'gptme-stream',
      onDisconnect: hook(),
      onMessage: fromPanel,
      postMessage: (msg: Record<string, unknown>) => posted.push(msg),
    });
    fromPanel.listeners[0]({
      type: 'SEND_AND_STEP',
      convId: 'c1',
      content: 'q',
      selection: 'eat fish',
    });
    await tick();
    // Before the stream connects: the panel may be closed by then.
    expect(posted.map((m) => m.type)).toEqual(['ACCEPTED']);
    expect(set).toHaveBeenCalledWith({ lastSelection: '' });
    // Other open panels stop offering it too.
    expect(broadcasts).toContainEqual({
      type: 'SELECTION_UPDATE',
      selection: '',
      used: 'eat fish',
    });

    // A selection made since stays.
    set.mockClear();
    broadcasts.length = 0;
    area.get = async () => ({ lastSelection: 'newer' });
    fromPanel.listeners[0]({
      type: 'SEND_AND_STEP',
      convId: 'c2',
      content: 'q',
      selection: 'eat fish',
    });
    await tick();
    expect(set).not.toHaveBeenCalledWith({ lastSelection: '' });
    expect(broadcasts).toEqual([]);
  } finally {
    area.get = async () => ({});
    set.mockRestore();
  }
});
