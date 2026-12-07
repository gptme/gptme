import '@testing-library/jest-dom';
import { act, render, screen } from '@testing-library/react';
import { BrowserRouter } from 'react-router-dom';
import { AgentsView } from '../AgentsView';
import { clearAgentAvatarCacheForTests } from '@/hooks/useAgentAvatar';
import type { ConversationSummary } from '@/types/conversation';
import { serverRegistry$ } from '@/stores/servers';

const mockIsDemoMode = jest.fn(() => false);
const mockExtractAgents = jest.fn();
jest.mock('@/components/CatalogAgentsInventory', () => ({
  CatalogAgentsInventory: () => <div data-testid="catalog-agents" />,
}));

jest.mock('@/utils/connectionConfig', () => ({
  isDemoMode: () => mockIsDemoMode(),
}));

jest.mock('@/contexts/ApiContext', () => ({
  useApi: () => ({
    api: { createAgent: jest.fn() },
    connectionConfig: { baseUrl: 'demo://offline' },
  }),
}));

jest.mock('../CreateAgentDialog', () => ({
  __esModule: true,
  default: ({ serverId }: { serverId?: string }) => (
    <div data-testid="create-agent-dialog" data-server-id={serverId} />
  ),
}));

jest.mock('@/utils/workspaceUtils', () => {
  const actual = jest.requireActual('@/utils/workspaceUtils');
  return {
    ...actual,
    extractAgentsFromConversations: (...args: unknown[]) => mockExtractAgents(...args),
  };
});

const renderAgentsView = (conversations: ConversationSummary[] = []) =>
  render(
    <BrowserRouter>
      <AgentsView conversations={conversations} />
    </BrowserRouter>
  );

describe('AgentsView', () => {
  beforeEach(() => {
    mockIsDemoMode.mockReturnValue(false);
    mockExtractAgents.mockClear();
    mockExtractAgents.mockReturnValue([]);
  });

  it('offers agent creation with a live server', () => {
    renderAgentsView();

    expect(screen.getAllByRole('button', { name: 'Create Agent' })).toHaveLength(2);
    expect(screen.getByTestId('catalog-agents')).toBeVisible();
  });

  it('passes the active server to agent creation', () => {
    const previousId = serverRegistry$.activeServerId.get();
    serverRegistry$.activeServerId.set('creation-server');
    try {
      renderAgentsView();
      expect(screen.getByTestId('create-agent-dialog')).toHaveAttribute(
        'data-server-id',
        'creation-server'
      );
    } finally {
      act(() => serverRegistry$.activeServerId.set(previousId));
    }
  });

  it('does not offer an unsupported create action in offline demo mode', () => {
    mockIsDemoMode.mockReturnValue(true);
    renderAgentsView();

    expect(screen.queryByRole('button', { name: 'Create Agent' })).not.toBeInTheDocument();
    expect(screen.getByText('Agent creation requires a live gptme server.')).toBeInTheDocument();
  });

  it('links same-named cards to their own server and path without changing chat filters', () => {
    mockExtractAgents.mockReturnValue([
      {
        name: 'Bob',
        path: '/agents/bob',
        serverId: 'one',
        lastUsed: new Date().toISOString(),
        conversationCount: 1,
      },
      {
        name: 'Bob',
        path: '/agents/bob',
        serverId: 'two',
        lastUsed: new Date().toISOString(),
        conversationCount: 1,
      },
    ]);
    renderAgentsView();
    expect(screen.getByRole('link', { name: 'Overview for Bob on one' })).toHaveAttribute(
      'href',
      '/agents/overview?path=%2Fagents%2Fbob&server=one'
    );
    expect(screen.getByRole('link', { name: 'Overview for Bob on two' })).toHaveAttribute(
      'href',
      '/agents/overview?path=%2Fagents%2Fbob&server=two'
    );
  });

  it('renders authenticated agent avatars with Authorization header and revokes on unmount', async () => {
    clearAgentAvatarCacheForTests();
    const previousServers = serverRegistry$.servers.get();
    const originalFetch = global.fetch;
    const originalCreate = URL.createObjectURL;
    const originalRevoke = URL.revokeObjectURL;

    const mockFetch = jest.fn(async (_url: string, init?: RequestInit) => {
      const headers = init?.headers as Record<string, string> | undefined;
      if (headers?.Authorization !== 'Bearer fleet-secret') {
        return { ok: false, status: 401 };
      }
      return {
        ok: true,
        status: 200,
        blob: async () => new Blob(['avatar'], { type: 'image/jpeg' }),
      };
    });
    global.fetch = mockFetch as unknown as typeof fetch;
    URL.createObjectURL = jest.fn(() => 'blob:agents-view-avatar');
    URL.revokeObjectURL = jest.fn();

    serverRegistry$.servers.set([
      {
        id: 'fleet-1',
        name: 'Fleet Agent',
        baseUrl: 'https://fleet.gptme.ai/api/v1/instances/inst-1',
        authToken: 'fleet-secret',
        useAuthToken: true,
        createdAt: 0,
        lastUsedAt: 0,
      },
    ]);
    mockExtractAgents.mockReturnValue([
      {
        name: 'Bob',
        path: '/workspace/bob',
        serverId: 'fleet-1',
        hasAvatar: true,
        lastUsed: new Date().toISOString(),
        conversationCount: 1,
      },
    ]);

    try {
      const { unmount } = renderAgentsView();
      const img = await screen.findByRole('img', { name: 'Bob' });
      expect(img).toHaveAttribute('src', 'blob:agents-view-avatar');
      expect(mockFetch).toHaveBeenCalledWith(
        'https://fleet.gptme.ai/api/v1/instances/inst-1/api/v2/agents/avatar?path=%2Fworkspace%2Fbob',
        expect.objectContaining({
          headers: { Authorization: 'Bearer fleet-secret' },
        })
      );

      unmount();
      expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:agents-view-avatar');
    } finally {
      clearAgentAvatarCacheForTests();
      act(() => serverRegistry$.servers.set(previousServers));
      global.fetch = originalFetch;
      URL.createObjectURL = originalCreate;
      URL.revokeObjectURL = originalRevoke;
    }
  });

  describe('memoization', () => {
    it('does not re-extract agents on re-render with stable conversations reference', () => {
      const conversations: ConversationSummary[] = [];

      const { rerender } = render(
        <BrowserRouter>
          <AgentsView conversations={conversations} />
        </BrowserRouter>
      );
      expect(mockExtractAgents).toHaveBeenCalledTimes(1);

      // Re-render with the same reference — useMemo must skip re-extraction
      rerender(
        <BrowserRouter>
          <AgentsView conversations={conversations} />
        </BrowserRouter>
      );
      expect(mockExtractAgents).toHaveBeenCalledTimes(1);
    });

    it('re-extracts agents when conversations reference changes', () => {
      const { rerender } = render(
        <BrowserRouter>
          <AgentsView conversations={[]} />
        </BrowserRouter>
      );
      expect(mockExtractAgents).toHaveBeenCalledTimes(1);

      // New array reference → useMemo must recompute
      rerender(
        <BrowserRouter>
          <AgentsView conversations={[]} />
        </BrowserRouter>
      );
      expect(mockExtractAgents).toHaveBeenCalledTimes(2);
    });
  });
});
