import '@testing-library/jest-dom';
import { act, render, screen } from '@testing-library/react';
import { BrowserRouter } from 'react-router-dom';
import { AgentsView } from '../AgentsView';
import type { ConversationSummary } from '@/types/conversation';
import { serverRegistry$ } from '@/stores/servers';
import { clearAgentAvatarCache } from '@/hooks/useAgentAvatar';

const mockIsDemoMode = jest.fn(() => false);
const mockExtractAgents = jest.fn();
const mockGetClientForServer = jest.fn();
jest.mock('@/stores/serverClients', () => ({
  getClientForServer: (serverId: string) => mockGetClientForServer(serverId),
}));
jest.mock('@/components/CatalogAgentsInventory', () => ({
  CatalogAgentsInventory: () => <div data-testid="catalog-agents" />,
}));

jest.mock('@/utils/connectionConfig', () => ({
  isDemoMode: () => mockIsDemoMode(),
}));

jest.mock('@/contexts/ApiContext', () => ({
  useApi: () => ({
    api: { createAgent: jest.fn(), baseUrl: 'demo://offline', authHeader: null },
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

  it("fetches each avatar with its owning server's auth instead of a bare <img src>", async () => {
    const originalFetch = global.fetch;
    const originalCreate = URL.createObjectURL;
    const fetchMock = jest.fn(async () => ({
      ok: true,
      status: 200,
      blob: async () => new Blob(['img'], { type: 'image/png' }),
    }));
    global.fetch = fetchMock as unknown as typeof fetch;
    URL.createObjectURL = jest.fn(() => 'blob:bob-avatar');
    mockGetClientForServer.mockImplementation((serverId: string) =>
      serverId === 'fleet'
        ? { baseUrl: 'https://fleet.example.com/api/v1/instances/i1', authHeader: 'Bearer fleet' }
        : null
    );
    mockExtractAgents.mockReturnValue([
      {
        name: 'Bob',
        path: '/workspace/bob',
        serverId: 'fleet',
        hasAvatar: true,
        lastUsed: new Date().toISOString(),
        conversationCount: 1,
      },
    ]);
    try {
      renderAgentsView();
      expect(await screen.findByRole('img', { name: 'Bob' })).toHaveAttribute(
        'src',
        'blob:bob-avatar'
      );
      expect(mockGetClientForServer).toHaveBeenCalledWith('fleet');
      expect(fetchMock).toHaveBeenCalledWith(
        'https://fleet.example.com/api/v1/instances/i1/api/v2/agents/avatar?path=%2Fworkspace%2Fbob',
        expect.objectContaining({ headers: { Authorization: 'Bearer fleet' } })
      );
    } finally {
      clearAgentAvatarCache();
      global.fetch = originalFetch;
      URL.createObjectURL = originalCreate;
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
