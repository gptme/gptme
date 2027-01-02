import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';
import { observable } from '@legendapp/state';
import { MemoryRouter, useLocation, useNavigate } from 'react-router-dom';
import { ChatNavigationProvider, useChatReturnPath } from '@/contexts/ChatNavigationContext';
import MainLayout from '../MainLayout';
import { serverRegistry$ } from '@/stores/servers';
import { openHit } from '@/utils/openAtMessage';
import {
  closeAllRightSidebarTabs,
  leftSidebarVisible$,
  openRightSidebarTab,
  openToolBlockInPanel,
  rightSidebarActiveTab$,
  rightSidebarOpenTabs$,
  rightSidebarVisible$,
  setRightSidebarSheetOpen,
} from '@/stores/sidebar';
import { SettingsProvider } from '@/contexts/SettingsContext';
import {
  conversations$,
  initConversation,
  updateConversation,
  updateConversationName,
} from '@/stores/conversations';

const mockStep = jest.fn().mockResolvedValue(undefined);
const mockApi = { step: mockStep };
const mockConnected$ = observable(true);
jest.mock('@/contexts/ApiContext', () => ({
  useApi: () => ({ api: mockApi, isConnected$: mockConnected$ }),
}));

jest.mock('@/stores/serverClients', () => ({
  ...jest.requireActual('@/stores/serverClients'),
  getPrimaryClient: () => mockApi,
}));
jest.mock('@/hooks/useConnectionStatus', () => ({
  useConnectionStatus: () => 'connected',
}));

let mockPrimaryLoading = false;
let mockPrimaryError = false;
let mockPrimaryHasNextPage = false;
const mockRefetchConversations = jest.fn();
jest.mock('@/hooks/useConversationsInfiniteQuery', () => ({
  useConversationsInfiniteQuery: () => ({
    data: {
      pages: [
        {
          conversations: [{ id: 'conv-1', name: 'Same ID chat', modified: 1, messages: 2 }],
          nextCursor: undefined,
        },
      ],
    },
    isError: mockPrimaryError,
    error: mockPrimaryError ? new Error('Primary unavailable') : null,
    isLoading: mockPrimaryLoading,
    isFetching: false,
    fetchNextPage: jest.fn(),
    hasNextPage: mockPrimaryHasNextPage,
    refetch: mockRefetchConversations,
  }),
}));

let mockSecondaryConversations: { id: string; name: string; serverId: string }[] = [];
jest.mock('@/hooks/useMultiServerConversations', () => ({
  useSecondaryServerConversations: () => ({
    secondaryConversations: mockSecondaryConversations,
    connectedServerCount: 1,
  }),
}));

const mockCreateTask = jest.fn();
let mockTasks: { id: string }[] = [];
let mockTasksError: Error | null = null;
jest.mock('@/stores/tasks', () => {
  // eslint-disable-next-line @typescript-eslint/no-require-imports
  const { observable } = require('@legendapp/state');
  return {
    selectedTask$: observable(null),
    useTasksQuery: () => ({
      data: mockTasks,
      isLoading: false,
      error: mockTasksError,
      refetch: jest.fn(),
    }),
    useTaskQuery: () => ({ data: undefined }),
    useCreateTaskMutation: () => ({ mutateAsync: mockCreateTask }),
  };
});

jest.mock('@tanstack/react-query', () => ({
  useQueryClient: () => ({ invalidateQueries: jest.fn(), cancelQueries: jest.fn() }),
}));

jest.mock('@/democonversations', () => ({
  DEMO_AGENT: undefined,
  demoConversations: [],
  getDemoMessages: () => [],
}));

jest.mock('@/utils/connectionConfig', () => ({
  ...jest.requireActual('@/utils/connectionConfig'),
  shouldShowDemoContent: () => false,
}));

const mockExpandPanel = jest.fn();
jest.mock('@/components/ui/resizable', () => {
  // eslint-disable-next-line @typescript-eslint/no-require-imports
  const React = require('react');
  return {
    ResizablePanelGroup: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
    ResizablePanel: React.forwardRef(
      ({ children }: { children: React.ReactNode }, ref: React.Ref<unknown>) => {
        React.useImperativeHandle(ref, () => ({
          expand: mockExpandPanel,
          collapse: jest.fn(),
          resize: jest.fn(),
          isCollapsed: () => false,
        }));
        return <div>{children}</div>;
      }
    ),
    ResizableHandle: () => null,
  };
});

jest.mock('@/components/ui/sheet', () => ({
  Sheet: ({ children, open }: { children: React.ReactNode; open?: boolean }) => (
    <div data-open={String(!!open)}>{children}</div>
  ),
  SheetContent: ({ children, side }: { children: React.ReactNode; side?: string }) => (
    <div data-side={side}>{children}</div>
  ),
  SheetHeader: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
  SheetTitle: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
}));

jest.mock('@/components/ConversationContent', () => ({
  ConversationContent: () => <div data-testid="conversation-content" />,
}));
jest.mock('@/components/UnifiedSidebar', () => ({
  UnifiedSidebar: ({ onCreateTask }: { onCreateTask: () => void }) => (
    <button onClick={onCreateTask}>New task</button>
  ),
}));
jest.mock('@/components/SidebarIcons', () => ({ SidebarIcons: () => null }));
jest.mock('@/components/RightSidebar', () => ({ RightSidebar: () => null }));
jest.mock('@/components/SettingsModal', () => ({ SettingsModal: () => null }));
jest.mock('@/components/MobileBottomNav', () => ({ MobileBottomNav: () => null }));
// Holds its draft in local state, like the real dialog.
jest.mock('@/components/TaskCreationDialog', () => {
  // eslint-disable-next-line @typescript-eslint/no-require-imports
  const React = require('react');
  return {
    TaskCreationDialog: ({
      open,
      onOpenChange,
      onTaskCreated,
    }: {
      open: boolean;
      onOpenChange: (open: boolean) => void;
      onTaskCreated: (task: { content: string }) => Promise<void>;
    }) => {
      const [draft, setDraft] = React.useState('');
      return open ? (
        <>
          <input
            aria-label="Task draft"
            value={draft}
            onChange={(e: React.ChangeEvent<HTMLInputElement>) => setDraft(e.target.value)}
          />
          <button onClick={() => onOpenChange(false)}>Close draft</button>
          <button onClick={() => void onTaskCreated({ content: draft })}>Create task</button>
        </>
      ) : null;
    },
  };
});
jest.mock('@/components/WelcomeView', () => ({
  WelcomeView: () => <div data-testid="new-chat-composer" />,
}));
// Detail responses keyed by opaque catalog ID; the hook records what it was asked for.
const mockExternalDetails: Record<string, unknown> = {};
const mockExternalDetailRequests: (string | null | undefined)[] = [];
let mockExternalDetailError: Error | null = null;
let mockExternalViewFails = false;
let mockSettingsPanelFails = false;
jest.mock('@/components/ExternalSessionDetail', () => ({
  ...jest.requireActual('@/components/ExternalSessionDetail'),
  ExternalSessionDetail: () => {
    if (mockExternalViewFails) throw new Error('bad transcript');
    return <div data-testid="external-transcript" />;
  },
  useExternalSessionDetail: (sessionId: string | null | undefined) => {
    mockExternalDetailRequests.push(sessionId);
    return {
      data: sessionId ? mockExternalDetails[sessionId] : undefined,
      error: mockExternalDetailError,
      isLoading: false,
    };
  },
}));
jest.mock('@/components/SplitConversationView', () => ({ SplitConversationView: () => null }));
jest.mock('@/components/TaskDetails', () => ({ TaskDetails: () => null }));
let mockTasksOverviewFails = false;
jest.mock('@/components/GptodoTasksView', () => ({
  GptodoTasksView: (props: { onCreateTask: () => void; onShowTasks?: () => void }) => {
    if (mockTasksOverviewFails) {
      throw new Error('Failed to fetch dynamically imported module');
    }
    return (
      <div data-testid="gptodo-overview">
        <button onClick={props.onCreateTask}>Create from page</button>
        {props.onShowTasks && <button onClick={props.onShowTasks}>Show your tasks</button>}
      </div>
    );
  },
}));
jest.mock('@/components/AgentsView', () => ({ AgentsView: () => null }));
jest.mock('@/components/WorkspacesView', () => ({ WorkspacesView: () => null }));
jest.mock('../ConversationSettings', () => ({
  ConversationSettings: ({
    conversationId,
    serverId,
  }: {
    conversationId: string;
    serverId?: string;
  }) => {
    if (mockSettingsPanelFails) throw new Error('bad settings');
    return (
      <div data-testid="settings-panel">
        {conversationId}:{serverId ?? 'primary'}
      </div>
    );
  },
}));

const SERVER_ID = 'server-1';
const SECONDARY_SERVER_ID = 'server-2';

function Location() {
  const location = useLocation();
  const navigate = useNavigate();
  const returnPath = useChatReturnPath();
  return (
    <>
      <output data-testid="location">
        {location.pathname}
        {location.search}
      </output>
      <button onClick={() => navigate('/external-sessions')}>External</button>
      <button onClick={() => navigate(returnPath)}>Chat</button>
      <button onClick={() => navigate('/agents')}>Agents</button>
      <button onClick={() => navigate('/chat?external=ext-2')}>Other transcript</button>
    </>
  );
}

function RoutedLayout({ conversationId }: { conversationId?: string }) {
  const location = useLocation();
  return location.pathname === '/external-sessions' ? null : (
    <MainLayout conversationId={conversationId} />
  );
}

function renderLayout(path: string, conversationId: string | undefined = 'conv-1') {
  return render(
    <SettingsProvider>
      <MemoryRouter initialEntries={[path]}>
        <ChatNavigationProvider>
          <RoutedLayout conversationId={conversationId || undefined} />
          <Location />
        </ChatNavigationProvider>
      </MemoryRouter>
    </SettingsProvider>
  );
}

describe('MainLayout right sidebar owner threading', () => {
  let consoleError: jest.SpyInstance | undefined;
  // Here and not in the tests, so one that fails midway can't break the rest.
  afterEach(() => {
    mockTasks = [];
    mockTasksError = null;
    mockTasksOverviewFails = false;
    mockExternalViewFails = false;
    mockSettingsPanelFails = false;
    consoleError?.mockRestore();
    consoleError = undefined;
  });

  beforeEach(() => {
    mockSecondaryConversations = [];
    mockPrimaryLoading = false;
    mockPrimaryError = false;
    mockPrimaryHasNextPage = false;
    rightSidebarVisible$.set(true);
    rightSidebarActiveTab$.set('settings');
    serverRegistry$.set({
      servers: [
        {
          id: SERVER_ID,
          name: 'Local',
          baseUrl: 'http://localhost:5700',
          authToken: null,
          useAuthToken: false,
          isPreset: true,
          createdAt: 0,
          lastUsedAt: 0,
        },
        {
          id: SECONDARY_SERVER_ID,
          name: 'Secondary',
          baseUrl: 'http://localhost:5701',
          authToken: null,
          useAuthToken: false,
          isPreset: false,
          createdAt: 0,
          lastUsedAt: 0,
        },
      ],
      activeServerId: SERVER_ID,
      connectedServerIds: [SERVER_ID, SECONDARY_SERVER_ID],
    });
  });

  it.each([SERVER_ID, SECONDARY_SERVER_ID, 'unknown'])(
    'keeps deep-linked agent history off the new-chat composer on %s',
    (serverId) => {
      renderLayout(`/chat?agentPath=%2Fagents%2Fbuilder&server=${serverId}`, '');

      expect(screen.getByRole('heading', { name: 'Agent conversation history' })).toBeVisible();
      expect(screen.queryByTestId('new-chat-composer')).not.toBeInTheDocument();
      expect(screen.getByRole('link', { name: 'Back to agent overview' })).toHaveAttribute(
        'href',
        `/agents/overview?path=%2Fagents%2Fbuilder&server=${serverId}`
      );
    }
  );

  it('shows the read-only workspace task overview on the Tasks landing page', async () => {
    renderLayout('/tasks', '');
    expect(await screen.findByTestId('gptodo-overview')).toBeVisible();
    expect(screen.queryByText('No task selected')).not.toBeInTheDocument();
  });

  it('creates a task from the Tasks page itself', async () => {
    renderLayout('/tasks', '');
    fireEvent.click(await screen.findByRole('button', { name: 'Create from page' }));
    expect(await screen.findByLabelText('Task draft')).toBeInTheDocument();
    // There is no list to lead to yet
    expect(screen.queryByRole('button', { name: 'Show your tasks' })).not.toBeInTheDocument();
  });

  it('opens a collapsed list of tasks from the Tasks page', async () => {
    mockTasks = [{ id: 'task-1' }];
    leftSidebarVisible$.set(false);
    renderLayout('/tasks', '');
    mockExpandPanel.mockClear();
    fireEvent.click(await screen.findByRole('button', { name: 'Show your tasks' }));
    expect(leftSidebarVisible$.get()).toBe(true);
    expect(mockExpandPanel).toHaveBeenCalledTimes(1);
    // On a desktop the list is now beside the page
    expect(screen.queryByRole('button', { name: 'Show your tasks' })).not.toBeInTheDocument();
  });

  it('leads to the list when the tasks could not be loaded, where Retry is', async () => {
    mockTasksError = new Error('offline');
    leftSidebarVisible$.set(false);
    renderLayout('/tasks', '');
    expect(await screen.findByRole('button', { name: 'Show your tasks' })).toBeInTheDocument();
  });

  it('keeps a pane that fails to load from replacing the page', async () => {
    mockTasksOverviewFails = true;
    consoleError = jest.spyOn(console, 'error').mockImplementation(() => {});
    renderLayout('/tasks', '');

    expect(await screen.findByText('Failed to load page')).toBeVisible();
    // The sidebar outside the pane survives.
    expect(screen.getAllByRole('button', { name: 'New task' })[0]).toBeInTheDocument();

    // Navigating away clears the error without a reload.
    mockTasksOverviewFails = false;
    fireEvent.click(screen.getByRole('button', { name: 'Agents' }));
    await waitFor(() => expect(screen.queryByText('Failed to load page')).not.toBeInTheDocument());
  });

  it('recovers a failed view when only the query string changes', async () => {
    mockExternalViewFails = true;
    consoleError = jest.spyOn(console, 'error').mockImplementation(() => {});
    renderLayout('/chat?external=ext-1', '');
    expect(await screen.findByText('Something went wrong')).toBeVisible();

    mockExternalViewFails = false;
    fireEvent.click(screen.getByRole('button', { name: 'Other transcript' }));
    expect(await screen.findByTestId('external-transcript')).toBeVisible();
    expect(screen.queryByText('Something went wrong')).not.toBeInTheDocument();
  });

  it('recovers a failed right-sidebar panel when the tab changes', async () => {
    mockSettingsPanelFails = true;
    consoleError = jest.spyOn(console, 'error').mockImplementation(() => {});
    renderLayout('/chat/conv-1');
    // The first lazy load of the panel can take several seconds on a busy machine.
    expect(
      await screen.findByText('Something went wrong', undefined, { timeout: 15000 })
    ).toBeVisible();

    mockSettingsPanelFails = false;
    act(() => rightSidebarActiveTab$.set('step'));
    act(() => rightSidebarActiveTab$.set('settings'));
    expect(await screen.findByTestId('settings-panel')).toBeVisible();
  }, 20000);

  it('keeps the task draft after the creation dialog is closed', async () => {
    renderLayout('/tasks', '');
    const newTask = () => fireEvent.click(screen.getAllByRole('button', { name: 'New task' })[0]);

    newTask();
    fireEvent.change(await screen.findByLabelText('Task draft'), { target: { value: 'ship it' } });
    fireEvent.click(screen.getByRole('button', { name: 'Close draft' }));
    expect(screen.queryByLabelText('Task draft')).not.toBeInTheDocument();
    newTask();

    expect(screen.getByLabelText('Task draft')).toHaveValue('ship it');
  });

  it('opens the conversation of a new task and marks it to start', async () => {
    mockCreateTask.mockResolvedValue({ id: 'task-7', conversation_ids: ['task-7-0'] });
    renderLayout('/tasks', '');

    fireEvent.click(screen.getAllByRole('button', { name: 'New task' })[0]);
    fireEvent.change(await screen.findByLabelText('Task draft'), { target: { value: 'ship it' } });
    fireEvent.click(screen.getByRole('button', { name: 'Create task' }));

    await waitFor(() => expect(screen.getByTestId('location')).toHaveTextContent('/chat/task-7-0'));
    expect(mockCreateTask).toHaveBeenCalledWith({ content: 'ship it' });
    expect(conversations$.get('task-7-0')?.needsInitialStep.get()).toBe(true);
    // Stop is there before the events connect
    expect(conversations$.get('task-7-0')?.isGenerating.get()).toBe(true);
    expect(mockRefetchConversations).toHaveBeenCalledTimes(1);
  });

  it('retains the ordinary new-chat composer without an agent history filter', () => {
    renderLayout('/chat', '');
    expect(screen.getByTestId('new-chat-composer')).toBeInTheDocument();
  });

  it('opens an existing conversation instead of the history landing page', async () => {
    renderLayout(`/chat/conv-1?agentPath=%2Fagents%2Fbuilder&server=${SECONDARY_SERVER_ID}`);
    await waitFor(() => expect(screen.getByTestId('conversation-content')).toBeInTheDocument(), {
      timeout: 5000,
    });
    expect(screen.queryByRole('heading', { name: 'Agent conversation history' })).toBeNull();
    expect(screen.queryByTestId('new-chat-composer')).toBeNull();
  });

  it('passes the conversation owner to the right sidebar', async () => {
    renderLayout('/chat/conv-1');

    await waitFor(() =>
      expect(screen.getByTestId('settings-panel')).toHaveTextContent(`conv-1:${SERVER_ID}`)
    );
  });

  it('pins a bare secondary conversation URL to its resolved owner for Chat return navigation', async () => {
    mockSecondaryConversations = [
      { id: 'remote-only', name: 'Remote chat', serverId: SECONDARY_SERVER_ID },
    ];
    renderLayout('/chat/remote-only?demo=1&step=false', 'remote-only');

    await waitFor(() =>
      expect(screen.getByTestId('location')).toHaveTextContent(
        `/chat/remote-only?demo=1&step=false&server=${SECONDARY_SERVER_ID}`
      )
    );
    expect(screen.getByTestId('settings-panel')).toHaveTextContent(
      `remote-only:${SECONDARY_SERVER_ID}`
    );
    fireEvent.click(screen.getByRole('button', { name: 'External' }));
    fireEvent.click(screen.getByRole('button', { name: 'Chat' }));
    expect(screen.getByTestId('location')).toHaveTextContent(
      `/chat/remote-only?demo=1&server=${SECONDARY_SERVER_ID}`
    );
  });

  it('opens an older text hit on its source server despite a loaded secondary duplicate', async () => {
    mockPrimaryHasNextPage = true;
    mockSecondaryConversations = [
      { id: 'letter', name: 'Unrelated secondary letter', serverId: SECONDARY_SERVER_ID },
    ];
    const navigate = jest.fn();
    openHit(
      navigate,
      {
        id: 'letter',
        name: 'Letter to the landlord',
        modified: 1,
        serverId: SERVER_ID,
        message_index: 42,
        role: 'user',
        before: 'The ',
        match: 'boiler',
        after: ' is broken',
      },
      'boiler'
    );
    renderLayout(navigate.mock.calls[0][0], 'letter');
    await waitFor(() =>
      expect(screen.getByTestId('settings-panel')).toHaveTextContent(`letter:${SERVER_ID}`)
    );
    expect(screen.getByTestId('location')).toHaveTextContent(`/chat/letter?server=${SERVER_ID}`);
  });

  it('does not pin a provisional secondary match before the primary list finishes loading', () => {
    mockPrimaryLoading = true;
    mockSecondaryConversations = [
      { id: 'remote-only', name: 'Remote chat', serverId: SECONDARY_SERVER_ID },
    ];
    renderLayout('/chat/remote-only', 'remote-only');
    expect(screen.getByTestId('location').textContent).toBe('/chat/remote-only');
  });

  it('does not pin a secondary owner while unfetched primary pages may contain the same id', () => {
    mockPrimaryHasNextPage = true;
    mockSecondaryConversations = [
      { id: 'remote-only', name: 'Remote chat', serverId: SECONDARY_SERVER_ID },
    ];
    renderLayout('/chat/remote-only', 'remote-only');
    expect(screen.getByTestId('location').textContent).toBe('/chat/remote-only');
    expect(screen.getByTestId('settings-panel')).toHaveTextContent(
      `remote-only:${SECONDARY_SERVER_ID}`
    );
  });

  it.each(['loading', 'error', 'paginated'])(
    'does not invent a primary owner on Chat return while the primary list is %s',
    async (state) => {
      mockPrimaryLoading = state === 'loading';
      mockPrimaryError = state === 'error';
      mockPrimaryHasNextPage = state === 'paginated';
      mockSecondaryConversations = [
        { id: 'remote-only', name: 'Remote chat', serverId: SECONDARY_SERVER_ID },
      ];
      renderLayout('/chat/remote-only', 'remote-only');
      await waitFor(() =>
        expect(screen.getByTestId('settings-panel')).toHaveTextContent(
          `remote-only:${SECONDARY_SERVER_ID}`
        )
      );
      fireEvent.click(screen.getByRole('button', { name: 'External' }));
      fireEvent.click(screen.getByRole('button', { name: 'Chat' }));
      expect(screen.getByTestId('location').textContent).toBe('/chat/remote-only');
      expect(screen.getByTestId('settings-panel')).toHaveTextContent(
        `remote-only:${SECONDARY_SERVER_ID}`
      );
    }
  );

  it('does not fire an LLM step from a bare ?step=true link (no user gesture)', () => {
    jest.useFakeTimers();
    mockStep.mockClear();
    initConversation('conv-1');
    const view = renderLayout(`/chat/conv-1?step=true&server=${SECONDARY_SERVER_ID}`);
    act(() => conversations$.get('conv-1')!.isConnected.set(true));
    act(() => jest.advanceTimersByTime(200));
    expect(mockStep).not.toHaveBeenCalled();
    view.unmount();
    jest.useRealTimers();
  });

  it('pins the conversation owner without starting a step for a legacy ?step=true link', async () => {
    mockStep.mockClear();
    initConversation('conv-1');
    conversations$.get('conv-1')!.isConnected.set(true);
    const view = renderLayout('/chat/conv-1?step=true&demo=1');

    await waitFor(() =>
      expect(screen.getByTestId('location').textContent).toBe(
        `/chat/conv-1?step=true&demo=1&server=${SERVER_ID}`
      )
    );
    expect(mockStep).not.toHaveBeenCalled();
    view.unmount();
  });

  it('puts the name the server gives a new conversation into the window title', async () => {
    renderLayout('/chat/conv-1');
    act(() => {
      updateConversation('conv-1', { serverId: SERVER_ID } as never);
      updateConversationName('conv-1', 'Dancing Sad Rat');
    });
    await waitFor(() => expect(document.title).toContain('Dancing Sad Rat'));
    act(() => updateConversationName('conv-1', 'Simple Sum Question'));
    await waitFor(() => expect(document.title).toContain('Simple Sum Question'));
    act(() => conversations$.delete('conv-1'));
  });

  it('does not title a secondary-server route with the primary server copy of the same id', () => {
    // The primary list holds conv-1 ("Same ID chat"); the secondary list has not
    // loaded yet. The title menu must not read the primary copy's name/starred
    // while it mutates the secondary server.
    mockSecondaryConversations = [];
    renderLayout(`/chat/conv-1?server=${SECONDARY_SERVER_ID}`);

    expect(screen.getByTestId('conversation-title-bar-name')).not.toHaveTextContent('Same ID chat');
  });

  it.each([
    [SERVER_ID, SERVER_ID, true],
    [SERVER_ID, SECONDARY_SERVER_ID, false],
    [SECONDARY_SERVER_ID, SECONDARY_SERVER_ID, true],
    [SECONDARY_SERVER_ID, SERVER_ID, false],
  ])(
    'scopes an ownerless store chat on active %s to route %s (matches: %s)',
    (activeId, routeId, matches) => {
      // initConversation does not assign serverId. A fresh chat has no API
      // list entry yet, but its store name belongs to the active server.
      serverRegistry$.activeServerId.set(activeId);
      initConversation('fresh-ownerless');
      conversations$.get('fresh-ownerless')!.data.name.set('Fresh store chat');
      expect(conversations$.get('fresh-ownerless')!.serverId.peek()).toBeUndefined();
      renderLayout(`/chat/fresh-ownerless?server=${routeId}`, 'fresh-ownerless');

      expect(screen.getByTestId('conversation-title-bar-name')).toHaveTextContent(
        matches ? 'Fresh store chat' : 'Loading...'
      );
      expect(screen.getByTestId('settings-panel')).toHaveTextContent(`fresh-ownerless:${routeId}`);
    }
  );

  it('does not reuse a cached summary for another empty chat on the same server', async () => {
    // Two store-only chats with identical (empty) content, as two fresh chats are.
    localStorage.setItem('gptme-settings', JSON.stringify({ windowTitleMode: 'id' }));
    for (const id of ['empty-a', 'empty-b']) {
      initConversation(id);
      updateConversation(id, { serverId: SERVER_ID });
    }
    const layout = (id: string) => (
      <SettingsProvider>
        <MemoryRouter initialEntries={[`/chat/empty-a?server=${SERVER_ID}`]}>
          <MainLayout conversationId={id} />
        </MemoryRouter>
      </SettingsProvider>
    );
    const view = render(layout('empty-a'));
    await waitFor(() => expect(document.title).toContain('id=empty-a '));

    view.rerender(layout('empty-b'));

    await waitFor(() => expect(document.title).toContain('id=empty-b '));
    expect(screen.getByTestId('settings-panel')).toHaveTextContent(`empty-b:${SERVER_ID}`);
    view.unmount();
    localStorage.clear();
  });

  it('lets the explicit server URL parameter override the summary owner', async () => {
    renderLayout(`/chat/conv-1?server=${SECONDARY_SERVER_ID}`);

    await waitFor(() =>
      expect(screen.getByTestId('settings-panel')).toHaveTextContent(
        `conv-1:${SECONDARY_SERVER_ID}`
      )
    );
  });

  describe('window title', () => {
    afterEach(() => {
      localStorage.clear();
      for (const key of Object.keys(mockExternalDetails)) delete mockExternalDetails[key];
      mockExternalDetailRequests.length = 0;
      mockExternalDetailError = null;
    });

    const EXTERNAL_SOURCE_ID = '0f3c9a2e-5b1d-4e8a-9c7f-2d6b8e1a4c30';
    function setExternalDetail(transcript: Record<string, unknown>) {
      mockExternalDetails['ext-opaque'] = { id: 'ext-opaque', transcript };
    }

    it('attributes an external transcript to its source harness and full source id', async () => {
      localStorage.setItem('gptme-settings', JSON.stringify({ windowTitleMode: 'id' }));
      setExternalDetail({
        harness: 'claude-code',
        session_id: EXTERNAL_SOURCE_ID,
        session_name: 'Fix the parser',
      });
      renderLayout('/chat?external=ext-opaque', '');
      await waitFor(() =>
        expect(document.title).toBe(
          `gptme [gptme-session:v1 harness=claude-code id=${EXTERNAL_SOURCE_ID} server=${SERVER_ID}]`
        )
      );
      // The viewer's opaque catalog ID is never the identity.
      expect(document.title).not.toContain('ext-opaque');
    });

    it('scopes an external transcript to the active server it is loaded from', async () => {
      localStorage.setItem('gptme-settings', JSON.stringify({ windowTitleMode: 'title-id' }));
      serverRegistry$.activeServerId.set(SECONDARY_SERVER_ID);
      setExternalDetail({ harness: 'codex', session_id: 'rollout-1', session_name: 'Codex run' });
      renderLayout('/chat?external=ext-opaque', '');
      await waitFor(() =>
        expect(document.title).toBe(
          `gptme [gptme-session:v1 harness=codex id=rollout-1 server=${SECONDARY_SERVER_ID}] Codex run`
        )
      );
    });

    it('shows no marker while the transcript or its source identity is missing', async () => {
      localStorage.setItem('gptme-settings', JSON.stringify({ windowTitleMode: 'id' }));
      document.title = 'stale';
      renderLayout('/chat?external=ext-opaque', '');
      await waitFor(() => expect(document.title).toBe('gptme'));

      setExternalDetail({ harness: 'claude-code', session_name: 'No id' });
      document.title = 'stale';
      renderLayout('/chat?external=ext-opaque', '');
      await waitFor(() => expect(document.title).toBe('gptme'));
    });

    it('clears the marker when a refetch fails with cached transcript data', async () => {
      localStorage.setItem('gptme-settings', JSON.stringify({ windowTitleMode: 'id' }));
      setExternalDetail({ harness: 'codex', session_id: EXTERNAL_SOURCE_ID });
      const { rerender } = renderLayout('/chat?external=ext-opaque', '');
      await waitFor(() => expect(document.title).toContain('[gptme-session:v1'));
      mockExternalDetailError = new Error('refetch failed');
      rerender(
        <SettingsProvider>
          <MemoryRouter initialEntries={['/chat?external=ext-opaque']}>
            <MainLayout />
          </MemoryRouter>
        </SettingsProvider>
      );
      await waitFor(() => expect(document.title).toBe('gptme'));
    });

    it('attributes the rendered conversation, not an external param it overrides', async () => {
      localStorage.setItem('gptme-settings', JSON.stringify({ windowTitleMode: 'id' }));
      setExternalDetail({ harness: 'claude-code', session_id: EXTERNAL_SOURCE_ID });
      renderLayout(`/chat/conv-1?external=ext-opaque&server=${SERVER_ID}`);
      await waitFor(() =>
        expect(document.title).toBe(
          `gptme [gptme-session:v1 harness=gptme id=conv-1 server=${SERVER_ID}]`
        )
      );
      expect(mockExternalDetailRequests).not.toContain('ext-opaque');
    });

    it('keeps the historical session-title format by default', async () => {
      renderLayout('/chat/conv-1');
      await waitFor(() => expect(document.title).toBe('gptme - Same ID chat'));
    });

    it('marks the viewed session with its full id and owning server in id mode', async () => {
      localStorage.setItem('gptme-settings', JSON.stringify({ windowTitleMode: 'id' }));
      renderLayout(`/chat/conv-1?server=${SERVER_ID}`);
      await waitFor(() =>
        expect(document.title).toBe(
          `gptme [gptme-session:v1 harness=gptme id=conv-1 server=${SERVER_ID}]`
        )
      );
    });

    it('names the server the conversation is loaded from, not the summary owner', async () => {
      localStorage.setItem('gptme-settings', JSON.stringify({ windowTitleMode: 'id' }));
      renderLayout(`/chat/conv-1?server=${SECONDARY_SERVER_ID}`);
      await waitFor(() =>
        expect(document.title).toBe(
          `gptme [gptme-session:v1 harness=gptme id=conv-1 server=${SECONDARY_SERVER_ID}]`
        )
      );
    });

    it('never shows a human-readable label in id mode on non-session views', async () => {
      localStorage.setItem('gptme-settings', JSON.stringify({ windowTitleMode: 'id' }));
      document.title = 'stale';
      renderLayout('/agents', '');
      await waitFor(() => expect(document.title).toBe('gptme'));
    });

    it('drops the session marker on non-session views and on unmount', async () => {
      localStorage.setItem('gptme-settings', JSON.stringify({ windowTitleMode: 'title-id' }));
      const { unmount } = renderLayout('/chat/conv-1');
      await waitFor(() => expect(document.title).toContain('[gptme-session:v1'));
      unmount();
      expect(document.title).toBe('gptme');

      document.title = 'stale';
      renderLayout('/agents', '');
      await waitFor(() => expect(document.title).toBe('gptme'));
    });
  });
});

describe('MainLayout mobile right sheet choice', () => {
  const desktopWidth = window.innerWidth;
  const bottomSheet = () => document.querySelector('[data-open="true"] > [data-side="bottom"]');
  const sideSheet = () => document.querySelector('[data-open="true"] > [data-side="right"]');
  const openToolBlock = () =>
    act(() =>
      openToolBlockInPanel({
        conversationId: 'conv-1',
        messageIndex: 1,
        blockIndex: 0,
        lang: 'stdout',
        text: 'output',
      })
    );

  beforeEach(() => {
    window.innerWidth = 390;
    act(() => closeAllRightSidebarTabs());
  });
  afterEach(() => {
    window.innerWidth = desktopWidth;
  });

  async function renderChat() {
    renderLayout('/chat/conv-1');
    await waitFor(() => expect(screen.getByTestId('conversation-content')).toBeInTheDocument(), {
      timeout: 5000,
    });
  }

  it('opens tool output in the bottom sheet after another tab was dismissed', async () => {
    await renderChat();
    act(() => openRightSidebarTab('settings'));
    expect(sideSheet()).not.toBeNull();
    act(() => setRightSidebarSheetOpen(false));
    expect(sideSheet()).toBeNull();

    openToolBlock();

    expect(rightSidebarOpenTabs$.peek()).toEqual(['settings', 'step']);
    expect(bottomSheet()).not.toBeNull();
    expect(sideSheet()).toBeNull();

    // Dismissing drops the Step tab and activates the leftover one; the closing sheet must keep
    // its bottom tree instead of swapping to a side sheet mid exit animation.
    act(() => setRightSidebarSheetOpen(false));
    expect(rightSidebarOpenTabs$.peek()).toEqual(['settings']);
    expect(document.querySelector('[data-side="bottom"]')).not.toBeNull();
    expect(document.querySelector('[data-side="right"]')).toBeNull();
  });

  it('stays a side sheet while switching tabs, so panels are not remounted', async () => {
    await renderChat();
    openToolBlock();
    expect(bottomSheet()).not.toBeNull();

    act(() => openRightSidebarTab('settings'));
    const settingsPanel = screen.getByTestId('settings-panel');
    act(() => openRightSidebarTab('step'));

    expect(sideSheet()).not.toBeNull();
    expect(screen.getByTestId('settings-panel')).toBe(settingsPanel);

    // Dismissal must not swap trees either, or the side sheet would lose its exit animation.
    act(() => setRightSidebarSheetOpen(false));
    expect(document.querySelector('[data-side="right"]')).not.toBeNull();
    expect(document.querySelector('[data-side="bottom"]')).toBeNull();
  });
});
