import { render, screen, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';
import { observable } from '@legendapp/state';
import { MemoryRouter } from 'react-router-dom';
import MainLayout from '../MainLayout';
import { serverRegistry$ } from '@/stores/servers';
import { rightSidebarActiveTab$, rightSidebarVisible$ } from '@/stores/sidebar';
import { SettingsProvider } from '@/contexts/SettingsContext';

jest.mock('@/contexts/ApiContext', () => ({
  useApi: () => ({ api: {}, isConnected$: observable(true) }),
}));

jest.mock('@/hooks/useConnectionStatus', () => ({
  useConnectionStatus: () => 'connected',
}));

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
    isError: false,
    error: null,
    isLoading: false,
    isFetching: false,
    fetchNextPage: jest.fn(),
    hasNextPage: false,
    refetch: jest.fn(),
  }),
}));

jest.mock('@/hooks/useMultiServerConversations', () => ({
  useSecondaryServerConversations: () => ({
    secondaryConversations: [],
    connectedServerCount: 1,
  }),
}));

jest.mock('@/stores/tasks', () => {
  // eslint-disable-next-line @typescript-eslint/no-require-imports
  const { observable } = require('@legendapp/state');
  return {
    selectedTask$: observable(null),
    useTasksQuery: () => ({ data: [], isLoading: false, error: null, refetch: jest.fn() }),
    useTaskQuery: () => ({ data: undefined }),
    useCreateTaskMutation: () => ({ mutateAsync: jest.fn() }),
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

jest.mock('@/components/ui/resizable', () => {
  // eslint-disable-next-line @typescript-eslint/no-require-imports
  const React = require('react');
  return {
    ResizablePanelGroup: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
    ResizablePanel: React.forwardRef(
      ({ children }: { children: React.ReactNode }, ref: React.Ref<unknown>) => {
        React.useImperativeHandle(ref, () => ({
          expand: jest.fn(),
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
  Sheet: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
  SheetContent: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
  SheetHeader: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
  SheetTitle: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
}));

jest.mock('@/components/ConversationContent', () => ({
  ConversationContent: () => <div data-testid="conversation-content" />,
}));
jest.mock('@/components/UnifiedSidebar', () => ({ UnifiedSidebar: () => null }));
jest.mock('@/components/SidebarIcons', () => ({ SidebarIcons: () => null }));
jest.mock('@/components/RightSidebar', () => ({ RightSidebar: () => null }));
jest.mock('@/components/SettingsModal', () => ({ SettingsModal: () => null }));
jest.mock('@/components/MobileBottomNav', () => ({ MobileBottomNav: () => null }));
jest.mock('@/components/TaskCreationDialog', () => ({ TaskCreationDialog: () => null }));
jest.mock('@/components/WelcomeView', () => ({
  WelcomeView: () => <div data-testid="new-chat-composer" />,
}));
// Detail responses keyed by opaque catalog ID; the hook records what it was asked for.
const mockExternalDetails: Record<string, unknown> = {};
const mockExternalDetailRequests: (string | null | undefined)[] = [];
let mockExternalDetailError: Error | null = null;
jest.mock('@/components/ExternalSessionDetail', () => ({
  ...jest.requireActual('@/components/ExternalSessionDetail'),
  ExternalSessionDetail: () => null,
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
jest.mock('@/components/AgentsView', () => ({ AgentsView: () => null }));
jest.mock('@/components/WorkspacesView', () => ({ WorkspacesView: () => null }));
jest.mock('../ConversationSettings', () => ({
  ConversationSettings: ({
    conversationId,
    serverId,
  }: {
    conversationId: string;
    serverId?: string;
  }) => (
    <div data-testid="settings-panel">
      {conversationId}:{serverId ?? 'primary'}
    </div>
  ),
}));

const SERVER_ID = 'server-1';
const SECONDARY_SERVER_ID = 'server-2';

function renderLayout(path: string, conversationId: string | undefined = 'conv-1') {
  return render(
    <SettingsProvider>
      <MemoryRouter initialEntries={[path]}>
        <MainLayout conversationId={conversationId || undefined} />
      </MemoryRouter>
    </SettingsProvider>
  );
}

describe('MainLayout right sidebar owner threading', () => {
  beforeEach(() => {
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

  it('retains the ordinary new-chat composer without an agent history filter', () => {
    renderLayout('/chat', '');
    expect(screen.getByTestId('new-chat-composer')).toBeInTheDocument();
  });

  it('opens an existing conversation instead of the history landing page', async () => {
    renderLayout(`/chat/conv-1?agentPath=%2Fagents%2Fbuilder&server=${SECONDARY_SERVER_ID}`);
    await waitFor(() => expect(screen.getByTestId('conversation-content')).toBeInTheDocument());
    expect(screen.queryByRole('heading', { name: 'Agent conversation history' })).toBeNull();
    expect(screen.queryByTestId('new-chat-composer')).toBeNull();
  });

  it('passes the conversation owner to the right sidebar', async () => {
    renderLayout('/chat/conv-1');

    await waitFor(() =>
      expect(screen.getByTestId('settings-panel')).toHaveTextContent(`conv-1:${SERVER_ID}`)
    );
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
