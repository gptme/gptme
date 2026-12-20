import '@testing-library/jest-dom';
import { act, fireEvent, render, screen } from '@testing-library/react';
import ExtensionChat from '../ExtensionChat';

type Listener = (msg: Record<string, unknown>) => void;

const sent: Record<string, unknown>[] = [];
const portPosted: Record<string, unknown>[] = [];
let fromWorker: Listener;
let fromDisconnect: () => void;
let confirmResp: Record<string, unknown> | Promise<Record<string, unknown>> = { ok: true };

beforeEach(() => {
  sent.length = 0;
  portPosted.length = 0;
  confirmResp = { ok: true };
  fromDisconnect = () => {};
  Element.prototype.scrollIntoView = jest.fn();
  Object.assign(globalThis, {
    chrome: {
      runtime: {
        onMessage: { addListener: jest.fn(), removeListener: jest.fn() },
        sendMessage: async (msg: Record<string, unknown>) => {
          sent.push(msg);
          if (msg.type === 'LIST_CONVS') return { ok: true, conversations: [] };
          if (msg.type === 'CONFIRM_TOOL') return confirmResp;
          return { ok: true };
        },
        connect: () => ({
          onMessage: {
            addListener: (fn: Listener) => void (fromWorker = fn),
            removeListener: jest.fn(),
          },
          onDisconnect: {
            addListener: (fn: () => void) => void (fromDisconnect = fn),
            removeListener: jest.fn(),
          },
          postMessage: (msg: Record<string, unknown>) => portPosted.push(msg),
          disconnect: jest.fn(),
        }),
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
  await worker({ type: 'TOKEN', token: 'lo' });
  expect(screen.getByText(/Hello/)).toBeInTheDocument();
  expect(screen.getByRole('textbox')).toBeDisabled();

  await act(async () => fromDisconnect());
  expect(screen.getByText(/Hello/)).toBeInTheDocument();
  expect(screen.getByRole('textbox')).toBeDisabled();
  expect(portPosted.some((m) => m.type === 'ATTACH')).toBe(true);

  await worker({ type: 'SNAPSHOT', pendingTools: [], generating: true });
  expect(screen.getByRole('textbox')).toBeDisabled();

  await worker({ type: 'SNAPSHOT', pendingTools: [], generating: false });
  expect(screen.getByText('Hello')).toBeInTheDocument();
  expect(screen.getByRole('textbox')).toBeEnabled();
});
