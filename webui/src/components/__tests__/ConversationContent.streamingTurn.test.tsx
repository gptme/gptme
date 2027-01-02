/**
 * Streams a whole tool turn through the real store, hook and conversation view
 * and records DOM churn: text blocks added to the DOM and removed again during
 * the turn (gptme/gptme#5736, "text popping in and out").
 */
import '@testing-library/jest-dom';
import { act, fireEvent, render, waitFor, within } from '@testing-library/react';
import { observable } from '@legendapp/state';
import type { Message } from '@/types/conversation';
import { conversations$, initConversation, removeMessage } from '@/stores/conversations';
import { ConversationContent } from '../ConversationContent';
import { EXECUTING_CARD_DELAY_MS } from '../InlineToolExecution';
import * as AvatarMod from '../MessageAvatar';

jest.mock('@tanstack/react-virtual', () => ({
  // Render every row with the keys the component asks for, like the real one.
  useVirtualizer: (opts: { count: number; getItemKey?: (index: number) => string | number }) => {
    const items = Array.from({ length: opts.count }, (_, i) => ({
      index: i,
      key: opts.getItemKey ? opts.getItemKey(i) : i,
      start: i * 150,
      size: 150,
      end: (i + 1) * 150,
      lane: 0,
    }));
    return {
      getTotalSize: () => opts.count * 150,
      getVirtualItems: () => items,
      scrollToIndex: jest.fn(),
      scrollToEnd: jest.fn(),
      measureElement: () => {},
    };
  },
}));

type Handlers = {
  onMessageStart: () => void;
  onToken: (token: string) => void;
  onMessageComplete: (message: Message) => void;
  onMessageAdded: (message: Message) => void;
  onStepComplete: () => void;
  onError: (error: string, message?: Message) => void;
  onToolPending: (id: string, tooluse: { tool: string; content: string }, auto: boolean) => void;
  onToolExecuting: (id: string) => void;
  onToolOutput: (id: string, content: string) => void;
  onToolComplete: (id: string, durationMs: number, success: boolean) => void;
  onReconnectState: (state: {
    generating: boolean;
    pendingTools: [];
    executingTools: string[];
    resumed?: boolean;
    reconnectAttempt?: number;
  }) => void;
};
let handlers: Handlers | undefined;

const isConnected$ = observable(true);
const client = {
  isConnected$,
  lastConnectionResult$: observable(null),
  sessions$: observable(new Map<string, string>()),
  userInfo$: observable(null),
  baseUrl: 'http://localhost:5700',
  authHeader: null,
  getUserInfo: jest.fn().mockResolvedValue({}),
  checkConnection: jest.fn().mockResolvedValue(true),
  subscribeToEvents: jest.fn((_id: string, h: Handlers) => {
    handlers = h;
    return Promise.resolve();
  }),
  closeEventStream: jest.fn(),
  retryConversationCreation: jest.fn(() => false),
  step: jest.fn().mockResolvedValue(undefined),
  getChatConfig: jest.fn().mockResolvedValue(null),
  getConversation: jest.fn(),
  refreshEventState: jest.fn(),
  reconcileLateUploadOrder: jest.fn().mockResolvedValue(undefined),
  resyncLogAfterReconnect: jest.fn().mockResolvedValue(undefined),
  waitForConversationCreation: jest.fn().mockResolvedValue(undefined),
};

jest.mock('@/contexts/ApiContext', () => ({
  useApi: () => ({
    api: client,
    isConnected$,
    connect: jest.fn(),
    getClient: () => client,
    connectionConfig: { baseUrl: 'http://localhost:5700', authToken: null, useAuthToken: false },
  }),
}));
jest.mock('@/stores/serverClients', () => ({ getClientForServer: () => null }));
const mockSettings: Record<string, unknown> = {
  showHiddenMessages: false,
  showInitialSystem: false,
  blocksDefaultOpen: true,
};
jest.mock('@/contexts/SettingsContext', () => ({
  useSettings: () => ({ settings: mockSettings, updateSettings: jest.fn() }),
}));
// Set to replace the computed step roles.
let mockStepRoles: Map<number, unknown> | null = null;
jest.mock('@/utils/stepGrouping', () => {
  const actual = jest.requireActual('@/utils/stepGrouping');
  return {
    ...actual,
    buildStepRoles: (...args: unknown[]) => mockStepRoles ?? actual.buildStepRoles(...args),
  };
});
jest.mock('@/hooks/useModels', () => ({ useModels: () => ({ defaultModel: undefined }) }));
// Same object on every render, like the real hooks.
const mockQueryClient = { cancelQueries: jest.fn(), invalidateQueries: jest.fn() };
const mockNavigate = jest.fn();
jest.mock('@tanstack/react-query', () => ({ useQueryClient: () => mockQueryClient }));
jest.mock('react-router-dom', () => ({
  ...jest.requireActual('react-router-dom'),
  useNavigate: () => mockNavigate,
  useLocation: () => ({ pathname: '/', search: '', hash: '', state: null, key: 'test' }),
  useSearchParams: () => [new URLSearchParams(), jest.fn()],
}));
jest.mock('../ChatInput', () => ({
  ChatInput: ({ pickedModelRef }: { pickedModelRef: { current: unknown } }) => (
    <button
      data-testid="chat-input"
      onClick={() => (pickedModelRef.current = { model: 'mock/picked' })}
    />
  ),
}));
jest.mock('../OpenConversationPathButton', () => ({ OpenConversationPathButton: () => null }));
jest.mock('../BranchIndicator', () => ({ BranchIndicator: () => null }));
jest.mock('@/components/ui/use-toast', () => ({ useToast: () => ({ toast: jest.fn() }) }));
jest.mock('@/utils/audio', () => ({ playChime: jest.fn().mockResolvedValue(undefined) }));
jest.mock('@/utils/tts', () => ({ ...jest.requireActual('@/utils/tts'), speakText: jest.fn() }));
jest.mock('@/utils/notifications', () => ({
  notifyGenerationComplete: jest.fn().mockResolvedValue(undefined),
  notifyToolConfirmation: jest.fn().mockResolvedValue(undefined),
}));

const ID = 'stream-turn';
const FRAME_MS = 16;

type Transient = { text: string; frames: number };

/**
 * Measures DOM churn the way the session-replay analysis did: a node (element
 * or text) added during the turn and removed again, carrying 20+ characters
 * of text when it goes. `frames` is its lifetime in simulated frames.
 */
function trackChurn(root: Node) {
  let frame = 0;
  const addedAt = new Map<Node, number>();
  const transient: Transient[] = [];
  const process = (records: MutationRecord[]) => {
    for (const record of records) {
      record.addedNodes.forEach((node) => {
        // A subtree counts as added with its root, as in a replay recording.
        const walker = document.createTreeWalker(node);
        for (let n: Node | null = node; n; n = walker.nextNode()) {
          if (!addedAt.has(n)) addedAt.set(n, frame);
        }
      });
      record.removedNodes.forEach((node) => {
        const start = addedAt.get(node);
        if (start === undefined) return;
        addedAt.delete(node);
        const text = (node.textContent ?? '').trim();
        if (text.length >= 20) transient.push({ text, frames: frame - start });
      });
    }
  };
  const observer = new MutationObserver(process);
  observer.observe(root, { childList: true, subtree: true });
  return {
    tick: () => {
      process(observer.takeRecords());
      frame++;
    },
    transient: () => {
      process(observer.takeRecords());
      return transient;
    },
    disconnect: () => observer.disconnect(),
  };
}

/** Elements carrying data-message-index, by index, as first rendered. */
function trackRows(root: HTMLElement) {
  const first = new Map<string, Element>();
  const remounted = new Set<string>();
  return {
    tick: () => {
      root.querySelectorAll('[data-message-index]').forEach((element) => {
        const index = element.getAttribute('data-message-index')!;
        const seen = first.get(index);
        if (!seen) first.set(index, element);
        else if (seen !== element) remounted.add(index);
      });
    },
    remounted: () => [...remounted],
  };
}

type Tool = { id: string; tool: string; content: string; output: string; runMs: number };

async function streamToolTurn(
  container: HTMLElement,
  tools: Tool[],
  onRunning: (tool: Tool) => void = () => {}
) {
  const h = handlers!;
  const churn = trackChurn(container);
  const rows = trackRows(container);
  const at = (ms: number) => {
    act(() => {
      jest.advanceTimersByTime(ms);
    });
    churn.tick();
    rows.tick();
  };
  const emit = (fn: () => void) => {
    act(fn);
    at(FRAME_MS);
  };
  const streamReply = (content: string, timestamp: string) => {
    emit(() => h.onMessageStart());
    for (const token of content.match(/.{1,8}/gs)!) emit(() => h.onToken(token));
    const message: Message = { role: 'assistant', content, timestamp };
    // The server persists (message_added) before it acknowledges completion.
    emit(() => h.onMessageAdded(message));
    emit(() => h.onMessageComplete(message));
  };

  const calls = tools.map((tool) => '```' + tool.tool + '\n' + tool.content + '\n```').join('\n');
  streamReply('Let me look at the workspace before answering.\n\n' + calls, '2026-12-07T10:00:01Z');
  for (const tool of tools) {
    emit(() => h.onToolPending(tool.id, { tool: tool.tool, content: tool.content }, true));
  }
  // Auto-confirmed tools run serially, without any approval from the client.
  tools.forEach((tool, i) => {
    emit(() => h.onToolExecuting(tool.id));
    at(Math.max(0, tool.runMs - FRAME_MS));
    onRunning(tool);
    emit(() => h.onToolOutput(tool.id, tool.output));
    emit(() =>
      h.onMessageAdded({
        role: 'system',
        content: tool.output,
        timestamp: `2026-12-07T10:00:0${2 + i}Z`,
      })
    );
    emit(() => h.onToolComplete(tool.id, tool.runMs, true));
  });
  streamReply(
    'The workspace holds a single README.md file and nothing else.',
    '2026-12-07T10:00:09Z'
  );
  emit(() => h.onStepComplete());
  at(5000); // let completion badges and timers settle
  const result = { transient: churn.transient(), remounted: rows.remounted() };
  churn.disconnect();
  return result;
}

const shell = (id: string, command: string, runMs: number): Tool => ({
  id,
  tool: 'shell',
  content: command,
  output: `Ran command: \`${command}\`\n\n\`\`\`stdout\ntotal 0\nREADME.md\n\`\`\``,
  runMs,
});

describe('streaming a tool turn (gptme/gptme#5736)', () => {
  let warn: jest.SpyInstance;

  beforeEach(() => {
    jest.useFakeTimers();
    handlers = undefined;
    conversations$.set(new Map());
    initConversation(ID, {
      id: ID,
      name: 'Streaming',
      log: [{ role: 'user', content: 'List the files', timestamp: '2026-12-07T10:00:00Z' }],
      logfile: ID,
      branches: {},
      workspace: '.',
    });
    conversations$.get(ID)!.isWindowHydrated.set(true);
    warn = jest.spyOn(console, 'warn');
  });

  afterEach(() => {
    warn.mockRestore();
    jest.useRealTimers();
  });

  const renderView = async () => {
    const view = render(<ConversationContent conversationId={ID} />);
    await waitFor(() => expect(handlers).toBeDefined());
    return view;
  };

  const staleToolWarnings = () =>
    warn.mock.calls.filter((call) =>
      /No matching pending tool|ignoring stale event/.test(String(call[0]))
    );
  // Step grouping folds the first reply into the "N steps" summary once its
  // tool result arrives. That is the one expected removal; it keeps its row.
  const stepCollapse = expect.stringContaining('Let me look at the workspace');

  it.each(['content growth', 'user scroll'] as const)(
    'distinguishes %s between bottom-scroll frames across the next agent step',
    async (change) => {
      const view = await renderView();
      const state = conversations$.get(ID)!;
      act(() =>
        handlers!.onMessageAdded({
          role: 'assistant',
          content: 'world',
          timestamp: '2026-12-07T10:00:01Z',
        })
      );
      act(() => jest.advanceTimersByTime(50));
      const viewport = view.getByTestId('message-scroll-viewport');
      let height = 600;
      let top = 200;
      let changed = false;
      Object.defineProperties(viewport, {
        scrollHeight: { configurable: true, get: () => height },
        clientHeight: { configurable: true, get: () => 400 },
        scrollTop: {
          configurable: true,
          get: () => top,
          set: (value: number) => {
            top = value;
            if (!changed) {
              changed = true;
              // A token's layout grows the tail after rAF1 pins the viewport,
              // or the reader moves up while onScroll is locked out.
              if (change === 'content growth') height = 680;
              else top = 50;
            }
          },
        },
      });
      act(() => {
        handlers!.onToolPending('scroll-tool', { tool: 'shell', content: 'pwd' }, true);
        handlers!.onToolExecuting('scroll-tool');
      });
      act(() => jest.advanceTimersByTime(50));
      expect(changed).toBe(true);
      if (change === 'user scroll')
        expect(view.getByRole('button', { name: 'Scroll to bottom' })).toBeVisible();

      // The real event handlers toggle generation and append streamed tokens.
      act(() => handlers!.onMessageStart());
      act(() => handlers!.onToken('next step'));
      act(() => jest.advanceTimersByTime(50));
      expect(state.isGenerating.peek()).toBe(true);
      expect(top).toBe(change === 'content growth' ? 280 : 50);
    }
  );

  // Scrolling and row measurements re-render the whole view many times a second.
  it('does not render message rows again when only the view re-renders', async () => {
    const view = await renderView();
    const avatar = jest.spyOn(AvatarMod, 'MessageAvatar');

    view.rerender(<ConversationContent conversationId={ID} />);
    expect(avatar).not.toHaveBeenCalled();

    // Rows still take changed props.
    view.rerender(<ConversationContent conversationId={ID} isReadOnly />);
    expect(avatar).toHaveBeenCalled();
    avatar.mockRestore();
  });

  it('unfolds a saved broken-off reply without replacing the log window', async () => {
    const view = await renderView();
    const state = conversations$.get(ID)!;
    const revision = state.logRevision.peek();
    act(() => handlers!.onMessageStart());
    act(() => handlers!.onToken('Once upon a time'));
    const saved: Message = {
      role: 'assistant',
      content: 'Once upon a time [INTERRUPTED]',
      timestamp: '2026-12-07T10:00:01Z',
    };
    // The error row arrives before the event that replaces the streamed text.
    act(() =>
      handlers!.onMessageAdded({
        role: 'system',
        content: 'Error: Error code: 402 - Payment required',
        timestamp: '2026-12-07T10:00:02Z',
      })
    );
    act(() => handlers!.onError('Error code: 402 - Payment required', saved));
    expect(view.getByText(saved.content)).toBeVisible();
    expect(state.logRevision.peek()).toBe(revision);
  });

  it('shows no flashing tool UI for a fast auto-confirmed tool', async () => {
    const view = await renderView();
    const { transient, remounted } = await streamToolTurn(view.container, [
      shell('t1', 'ls -la', 40),
    ]);

    // Before the fix an approval card ("Run shell? … Execute") mounted for one
    // frame and the executing card, with "Ran command" output, for four.
    expect(transient.map((node) => node.text)).toEqual([stepCollapse]);
    expect(remounted).toEqual([]);
    expect(staleToolWarnings()).toEqual([]);
  });

  it('InlineToolExecution renders when executingTool$ is set', async () => {
    conversations$.get(ID)!.executingTool.set({
      id: 'tool-1',
      tooluse: { tool: 'shell', args: [], content: 'ls -la' },
      startedAt: Date.now() - EXECUTING_CARD_DELAY_MS,
      partialOutput: '',
    });
    const view = await renderView();
    // The card header text appears when executingTool is set
    expect(view.getByText(/running/i)).toBeInTheDocument();
    expect(view.getByText(/shell/i)).toBeInTheDocument();
  });

  it('only the ticks capture pointer events, so the rest of the strip scrolls and selects', async () => {
    // The nav spans the pane's left edge and is not a descendant of the scroll
    // viewport; if it took pointer events, wheel and clicks over the empty rail
    // would never reach the conversation (AI-review P2 on gptme#6428).
    conversations$
      .get(ID)!
      .data.log.push(
        { role: 'assistant', content: 'first answer', timestamp: '2026-12-07T10:00:01Z' },
        { role: 'user', content: 'second question', timestamp: '2026-12-07T10:00:02Z' },
        { role: 'assistant', content: 'second answer', timestamp: '2026-12-07T10:00:03Z' }
      );
    const view = await renderView();
    const nav = view.getByTestId('conversation-minimap');
    expect(nav.className).toContain('pointer-events-none');
    expect(within(nav).getByRole('toolbar').className).toContain('pointer-events-auto');
  });

  it('follows a changed list of images for a reply already on screen', async () => {
    const viewed = (name: string) => [{ path: name, source: `/ws/${name}`, name }];
    const state = conversations$.get(ID)!;
    const add = (role: 'user' | 'assistant', content: string, second: number) =>
      act(() => {
        state.data.log.push({ role, content, timestamp: `2026-12-07T10:00:0${second}Z` });
      });
    mockStepRoles = new Map([[1, { type: 'response', viewed: viewed('a.png') }]]);
    const view = await renderView();
    add('assistant', 'Saved a.png and b.png', 1);
    expect(view.getByAltText('a.png')).toBeInTheDocument();
    act(() => state.pendingElicitation.set({} as never));
    expect(view.queryByAltText('a.png')).not.toBeInTheDocument();

    mockStepRoles = new Map([[1, { type: 'response', viewed: viewed('b.png') }]]);
    add('user', 'Thanks', 2);
    expect(view.getByAltText('b.png')).toBeInTheDocument();
    expect(view.queryByAltText('a.png')).not.toBeInTheDocument();
    // The flat view (grouping off) still gets the image.
    mockSettings.groupTurns = false;
    act(() => view.rerender(<ConversationContent conversationId={ID} />));
    expect(view.getByAltText('b.png')).toBeInTheDocument();
    delete mockSettings.groupTurns;
    mockStepRoles = null;
  });

  it('runs every tool of an auto-confirmed batch through executing state', async () => {
    const view = await renderView();
    const executed: string[] = [];
    const stop = conversations$.get(ID)!.executingTool.onChange(({ value }) => {
      // tool_output updates the same entry; count each tool once.
      if (value && executed.at(-1) !== value.id) executed.push(value.id);
    });
    const { transient, remounted } = await streamToolTurn(view.container, [
      shell('t1', 'ls -la', 40),
      shell('t2', 'git status --short', 40),
    ]);
    stop();

    // Before the fix t2's tool_pending replaced t1's card, so t1 never became
    // executing and both of its events were dropped as stale.
    expect(executed).toEqual(['t1', 't2']);
    expect(staleToolWarnings()).toEqual([]);
    expect(transient.map((node) => node.text)).toEqual([stepCollapse]);
    expect(remounted).toEqual([]);
  });

  it('shows the executing card for a slow auto-confirmed tool, and no approval card', async () => {
    const view = await renderView();
    const running: string[] = [];
    const { transient, remounted } = await streamToolTurn(
      view.container,
      [shell('t1', 'make test', 2000)],
      () => running.push(view.container.textContent ?? '')
    );

    expect(running).toHaveLength(1);
    expect(running[0]).toContain('Running shell');
    expect(running[0]).not.toContain('Run shell?');
    expect(transient.some((node) => node.text.includes('Run shell?'))).toBe(false);
    // The card was up from the tool's run to the end of the turn, not a flash.
    const card = transient.find((node) => node.text.startsWith('shell completed'));
    expect(card?.frames).toBeGreaterThanOrEqual(2);
    expect(remounted).toEqual([]);
    expect(staleToolWarnings()).toEqual([]);
  });

  it('survives removing a queued send above a reply that still shows Thinking', async () => {
    // Another tab's reply starts while this tab's send is in flight; the send
    // then gets a 409, which takes the optimistic message out again.
    const view = await renderView();
    const queued = '2026-12-07T10:05:00Z';
    act(() =>
      handlers!.onMessageAdded({
        role: 'assistant',
        content: 'Here they are.',
        timestamp: '2026-12-07T10:00:01Z',
      })
    );
    act(() => {
      conversations$.get(ID)!.data.log.push({
        role: 'user',
        content: 'my racing message',
        timestamp: queued,
      });
    });
    act(() => handlers!.onMessageStart());
    expect(view.container).toHaveTextContent('Thinking...');

    act(() => removeMessage(ID, queued));
    // The reply takes over the removed message's row, without its text.
    expect(view.container).toHaveTextContent('Thinking...');
    expect(view.container).not.toHaveTextContent('my racing message');

    act(() => handlers!.onToken('Reply from the '));
    act(() => handlers!.onToken('other tab.\n\n'));
    expect(view.container).toHaveTextContent('Reply from the other tab.');
    expect(view.container).not.toHaveTextContent('Thinking...');
  });

  /** A turn of several steps, each with one tool slow enough to show its card. */
  function multiStepTurn(container: HTMLElement) {
    const h = handlers!;
    const churn = trackChurn(container);
    const cards = new Set<Element>();
    let gaps = 0;
    let second = 1;
    const timestamp = () => `2026-12-07T10:00:${String(second++).padStart(2, '0')}Z`;
    const card = () => container.querySelector('[data-testid="tool-execution-card"]');
    const step = (fn: () => void, ms = FRAME_MS) => {
      act(fn);
      act(() => jest.advanceTimersByTime(ms));
      churn.tick();
      const shown = card();
      if (shown) cards.add(shown);
      else if (cards.size > 0) gaps++;
    };
    const reply = (content: string) => {
      const message: Message = { role: 'assistant', content, timestamp: timestamp() };
      step(() => h.onMessageStart());
      step(() => h.onToken(content));
      step(() => h.onMessageAdded(message));
      step(() => h.onMessageComplete(message));
    };
    const start = (id: string) => {
      reply(`Step ${id}.\n\n\`\`\`shell\necho ${id}\n\`\`\``);
      step(() => h.onToolPending(id, { tool: 'shell', content: `echo ${id}` }, true));
      // The server ends every step, also one that goes on with a tool. The wait
      // outlasts the fallback that drops isGenerating.
      step(() => h.onStepComplete(), 200);
      step(() => h.onToolExecuting(id), 500);
    };
    const finish = (id: string) => {
      const output = `Ran command: \`echo ${id}\` and it printed ${id}`;
      step(() => h.onToolOutput(id, output));
      step(() => h.onMessageAdded({ role: 'system', content: output, timestamp: timestamp() }));
      step(() => h.onToolComplete(id, 500, true), 200);
    };
    return { h, step, reply, start, finish, card, cards, timestamp, churn, gaps: () => gaps };
  }

  // No prompt was sent from here: the tab came back to a turn that already runs.
  it('keeps one card through steps, a queued message and a reconnect', async () => {
    const view = await renderView();
    const turn = multiStepTurn(view.container);
    turn.start('t1');
    turn.finish('t1');
    turn.start('t2');
    turn.step(() =>
      turn.h.onMessageAdded({
        role: 'user',
        content: 'Also check the tests',
        timestamp: turn.timestamp(),
      })
    );
    turn.finish('t2');
    turn.start('t3');
    turn.step(() =>
      turn.h.onReconnectState({
        generating: false,
        pendingTools: [],
        executingTools: ['t3'],
        resumed: true,
        reconnectAttempt: 1,
      })
    );
    turn.finish('t3');

    expect(turn.cards.size).toBe(1);
    expect(turn.gaps()).toBe(0);
    expect(turn.card()).toHaveTextContent('shell completed');

    turn.reply('Everything is in order.');
    turn.step(() => turn.h.onStepComplete());
    expect(turn.card()).toBeNull();
    const toolUi = turn.churn
      .transient()
      .filter(({ text }) => /Running|completed in|Ran command/.test(text));
    // The card's own removal at the end of the turn.
    expect(toolUi).toHaveLength(1);
    turn.churn.disconnect();
  });

  it('claims no result for a tool that ended during a disconnect, and leaves with the turn', async () => {
    const view = await renderView();
    const turn = multiStepTurn(view.container);
    const reconnect = (generating: boolean) =>
      turn.step(() =>
        turn.h.onReconnectState({
          generating,
          pendingTools: [],
          executingTools: [],
          resumed: false,
          reconnectAttempt: 1,
        })
      );
    // This tab sent the prompt, and will miss the step that ends its turn.
    act(() => conversations$.get(ID)!.generationPrompt.set('2026-12-07T10:00:00Z'));
    turn.start('t1');
    reconnect(true);
    expect(turn.card()).toHaveTextContent('shell ended');
    expect(turn.card()).not.toHaveTextContent('completed');

    reconnect(false);
    expect(turn.card()).toBeNull();
    turn.churn.disconnect();
  });

  it('asks the server when nothing follows a tool, so the turn cannot stay open', async () => {
    const view = await renderView();
    const turn = multiStepTurn(view.container);
    client.refreshEventState.mockClear().mockResolvedValue(undefined);
    turn.start('t1');
    turn.finish('t1');
    turn.reply('Next.');
    turn.start('t2');
    turn.finish('t2');
    // A turn that goes on asks nothing.
    expect(client.refreshEventState).not.toHaveBeenCalled();
    turn.step(() => {}, 6000);
    expect(client.refreshEventState).toHaveBeenCalledTimes(1);
    turn.churn.disconnect();
  });

  it("does not carry one conversation's card into another", async () => {
    const other = 'other-running';
    initConversation(other);
    conversations$.get(other)!.isWindowHydrated.set(true);
    const view = await renderView();
    const turn = multiStepTurn(view.container);
    turn.start('t1');
    turn.finish('t1');
    expect(turn.card()).toHaveTextContent('echo t1');

    act(() => conversations$.get(other)!.assign({ isGenerating: true, toolTurnOpen: true }));
    view.rerender(<ConversationContent conversationId={other} />);
    act(() => jest.advanceTimersByTime(FRAME_MS));
    expect(turn.card()).toBeNull();
    turn.churn.disconnect();
  });
});

describe('a phone keyboard resizing the message viewport', () => {
  // jsdom has no ResizeObserver: record each one so the test can fire it the way the
  // browser does when the keyboard shrinks the viewport.
  let observers: Array<{ callback: ResizeObserverCallback; targets: Element[] }> = [];
  const originalResizeObserver = globalThis.ResizeObserver;

  beforeEach(() => {
    jest.useFakeTimers();
    handlers = undefined;
    observers = [];
    globalThis.ResizeObserver = class {
      private entry: { callback: ResizeObserverCallback; targets: Element[] };
      constructor(callback: ResizeObserverCallback) {
        this.entry = { callback, targets: [] };
        observers.push(this.entry);
      }
      observe(target: Element) {
        this.entry.targets.push(target);
      }
      unobserve() {}
      disconnect() {
        this.entry.targets = [];
      }
    } as unknown as typeof ResizeObserver;
    conversations$.set(new Map());
    initConversation(ID, {
      id: ID,
      name: 'Keyboard',
      log: [
        { role: 'user', content: 'hello', timestamp: '2026-12-25T10:00:00Z' },
        { role: 'assistant', content: 'world', timestamp: '2026-12-25T10:00:01Z' },
      ],
      logfile: ID,
      branches: {},
      workspace: '.',
    });
    conversations$.get(ID)!.isWindowHydrated.set(true);
  });

  afterEach(() => {
    globalThis.ResizeObserver = originalResizeObserver;
    jest.useRealTimers();
  });

  async function openChat(scrollTop: number) {
    const view = render(<ConversationContent conversationId={ID} />);
    await waitFor(() => expect(handlers).toBeDefined());
    act(() => jest.advanceTimersByTime(50));
    const viewport = view.getByTestId('message-scroll-viewport');
    const state = { scrollTop, clientHeight: 400 };
    Object.defineProperties(viewport, {
      scrollHeight: { configurable: true, get: () => 600 },
      clientHeight: { configurable: true, get: () => state.clientHeight },
      scrollTop: {
        configurable: true,
        get: () => state.scrollTop,
        set: (value: number) => {
          state.scrollTop = value;
        },
      },
    });
    const resizeViewport = (clientHeight: number) => {
      state.clientHeight = clientHeight;
      act(() => {
        const entries = [{ target: viewport } as unknown as ResizeObserverEntry];
        for (const o of observers) {
          if (o.targets.includes(viewport)) o.callback(entries, {} as ResizeObserver);
        }
      });
    };
    resizeViewport(400); // the first measurement is the baseline
    return { viewport, state, resizeViewport };
  }

  it('keeps the newest message above the keyboard for a reader following the chat', async () => {
    // At the bottom (600 - 400 = 200); the keyboard halves the viewport.
    const { state, resizeViewport } = await openChat(200);
    resizeViewport(200);
    expect(state.scrollTop).toBe(400); // 600 - 200: the new bottom
  });

  it('does not pull a reader who scrolled up to the bottom when the keyboard opens', async () => {
    const { viewport, state, resizeViewport } = await openChat(200);
    // The reader scrolls up; the scroll event aborts auto-scroll.
    state.scrollTop = 50;
    fireEvent.scroll(viewport);
    resizeViewport(200);
    expect(state.scrollTop).toBe(50);
  });
});

it("retries with the model picked in its own pane, not the other pane's", async () => {
  const id = 'retry-in-two-panes';
  const failed = (): Message => ({
    role: 'user',
    content: 'Hello',
    timestamp: '2026-12-07T10:00:00Z',
    _status: 'failed',
    _retry: { persistence: 'saved', options: { model: 'mock/refused' } },
  });
  initConversation(id, {
    id,
    name: id,
    log: [failed()],
    logfile: id,
    branches: {},
    workspace: '/',
  });
  const panes = [0, 1].map(() => render(<ConversationContent conversationId={id} />));
  fireEvent.click(within(panes[0].container).getByTestId('chat-input'));
  for (const [pane, model] of [
    [panes[1], 'mock/refused'],
    [panes[0], 'mock/picked'],
  ] as const) {
    act(() => conversations$.get(id)!.data.log.set([failed()]));
    client.step.mockClear();
    fireEvent.click(await within(pane.container).findByRole('button', { name: /retry/i }));
    await waitFor(() => expect(client.step).toHaveBeenCalledTimes(1));
    expect(client.step.mock.calls[0]).toContain(model);
  }
});
