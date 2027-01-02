import '@testing-library/jest-dom';
import { act, render, waitFor } from '@testing-library/react';
import { observable } from '@legendapp/state';
import type { Message } from '@/types/conversation';
import { conversations$, initConversation } from '@/stores/conversations';
import { ConversationContent } from '../ConversationContent';
import * as MetaMod from '../MessageMetaLabel';
import * as AvatarMod from '../MessageAvatar';

jest.mock('@tanstack/react-virtual', () => ({
  measureElement: () => 150,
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
  onStepComplete: () => void;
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
jest.mock('@/contexts/SettingsContext', () => ({
  useSettings: () => ({
    settings: {
      showHiddenMessages: false,
      showInitialSystem: false,
      blocksDefaultOpen: true,
      groupTurns: true,
    },
    updateSettings: jest.fn(),
  }),
}));
jest.mock('@/hooks/useModels', () => ({ useModels: () => ({ defaultModel: undefined }) }));
jest.mock('@tanstack/react-query', () => ({
  useQueryClient: () => ({ cancelQueries: jest.fn(), invalidateQueries: jest.fn() }),
}));
jest.mock('react-router-dom', () => ({
  ...jest.requireActual('react-router-dom'),
  useNavigate: () => jest.fn(),
  useLocation: () => ({ pathname: '/', search: '', hash: '', state: null, key: 'test' }),
  useSearchParams: () => [new URLSearchParams(), jest.fn()],
}));
let inputFocus$: { get: () => boolean };
jest.mock('../ChatInput', () => ({
  ChatInput: ({ autoFocus$ }: { autoFocus$: typeof inputFocus$ }) => {
    inputFocus$ = autoFocus$;
    return <div data-testid="chat-input" />;
  },
}));
const pathButtonCalls: Array<{ activeModel?: string; activeResolvedModel?: string }> = [];
jest.mock('../OpenConversationPathButton', () => ({
  OpenConversationPathButton: (props: { activeModel?: string; activeResolvedModel?: string }) => {
    pathButtonCalls.push({
      activeModel: props.activeModel,
      activeResolvedModel: props.activeResolvedModel,
    });
    return null;
  },
}));
jest.mock('../BranchIndicator', () => ({ BranchIndicator: () => null }));
jest.mock('@/components/ui/use-toast', () => ({ useToast: () => ({ toast: jest.fn() }) }));
jest.mock('@/utils/audio', () => ({ playChime: jest.fn().mockResolvedValue(undefined) }));
jest.mock('@/utils/tts', () => ({ ...jest.requireActual('@/utils/tts'), speakText: jest.fn() }));
jest.mock('@/utils/notifications', () => ({
  notifyGenerationComplete: jest.fn().mockResolvedValue(undefined),
  notifyToolConfirmation: jest.fn().mockResolvedValue(undefined),
}));

describe('putting the cursor in the input of an opened conversation', () => {
  const original = window.matchMedia;
  afterEach(() => {
    window.matchMedia = original;
  });

  it.each([
    ['a mouse', false],
    // There the focus opens the keyboard over half of the chat.
    ['a touch screen', true],
  ])('with %s', (_, touch) => {
    window.matchMedia = ((query: string) => ({
      matches: query === '(pointer: coarse), (hover: none)' && touch,
    })) as typeof window.matchMedia;
    initConversation('opened', {
      id: 'opened',
      name: 'Opened',
      log: [],
      logfile: 'opened',
      branches: {},
      workspace: '/tmp',
    });
    render(<ConversationContent conversationId="opened" />);
    expect(inputFocus$.get()).toBe(!touch);
  });
});

describe('streaming reply subscription scoping', () => {
  const ID = 'stream-renders';

  beforeEach(() => {
    handlers = undefined;
    pathButtonCalls.length = 0;
    conversations$.set(new Map());
    initConversation(ID, {
      id: ID,
      name: 'Streaming Renders',
      log: [
        { role: 'user', content: 'Explain caching', timestamp: '2026-12-20T09:00:00Z' },
        {
          role: 'assistant',
          content: 'Initial answer.',
          timestamp: '2026-12-20T09:00:01Z',
          metadata: { model: 'model-old' },
        },
        { role: 'user', content: 'Now write a long reply', timestamp: '2026-12-20T09:00:02Z' },
      ],
      logfile: ID,
      branches: {},
      workspace: '/tmp',
    });
  });

  afterEach(() => {
    jest.restoreAllMocks();
  });

  it('streams tokens without per-token re-renders and updates metadata on completion', async () => {
    const metaSpy = jest.spyOn(MetaMod, 'MessageMetaLabel');
    const avatarSpy = jest.spyOn(AvatarMod, 'MessageAvatar');

    const view = render(<ConversationContent conversationId={ID} />);
    await waitFor(() => expect(handlers).toBeDefined());
    expect(pathButtonCalls.at(-1)).toEqual({
      activeModel: 'model-old',
      activeResolvedModel: undefined,
    });

    // Start streaming an empty assistant message
    act(() => handlers!.onMessageStart());
    expect(view.container).toHaveTextContent('Thinking...');

    // Reset counters after message start, then stream 40 tokens
    metaSpy.mockClear();
    avatarSpy.mockClear();
    pathButtonCalls.length = 0;

    const reply =
      'Here is a **streamed** explanation with code:\n\n```python\ndef add(a, b):\n    return a + b\n```\n\nDone.';
    const tokens = reply.match(/.{1,3}/gs)!;
    expect(tokens.length).toBeGreaterThan(30);

    act(() => handlers!.onToken(tokens[0]));
    expect(view.container).not.toHaveTextContent('Thinking...');

    for (let i = 1; i < tokens.length; i++) {
      act(() => handlers!.onToken(tokens[i]));
    }

    // None of the metadata/avatar/header components should re-render per token
    expect(metaSpy).not.toHaveBeenCalled();
    expect(avatarSpy).not.toHaveBeenCalled();
    expect(pathButtonCalls).toHaveLength(0);

    // Completing the message with new metadata updates MessageMetaLabel and header
    act(() => {
      handlers!.onMessageComplete({
        role: 'assistant',
        content: reply,
        timestamp: '2026-12-20T09:00:10Z',
        metadata: { model: 'model-new', resolved_model: 'provider/model-new' },
      });
      handlers!.onStepComplete();
    });

    expect(view.container).toHaveTextContent('Here is a streamed explanation with code:');
    expect(view.container).toHaveTextContent('def add(a, b):');
    expect(view.container).toHaveTextContent('Done.');
    expect(view.container).toHaveTextContent('provider/model-new');
    expect(pathButtonCalls.at(-1)).toEqual({
      activeModel: 'model-new',
      activeResolvedModel: 'provider/model-new',
    });
    expect(metaSpy.mock.calls.length).toBeLessThanOrEqual(2);
  });
});
