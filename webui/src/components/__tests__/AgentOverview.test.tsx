import '@testing-library/jest-dom';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter, Route, Routes, useLocation } from 'react-router-dom';
import { AgentOverview } from '../AgentOverview';
import { clearAgentAvatarCacheForTests } from '@/hooks/useAgentAvatar';
import type { ConversationSummary } from '@/types/conversation';

const conversations: ConversationSummary[] = [
  {
    id: 'shared',
    name: 'Local conversation',
    modified: 100,
    agent_name: 'Bob',
    agent_path: '/agents/bob',
    serverId: 'local',
  },
  {
    id: 'shared',
    name: 'Remote conversation',
    modified: 200,
    agent_name: 'Bob',
    agent_path: '/agents/bob',
    serverId: 'remote',
    serverName: 'Remote',
    agent_urls: { dashboard: 'https://example.com/dashboard', unsafe: 'javascript:alert(1)' },
  },
  {
    id: 'other',
    name: 'Different workspace',
    modified: 300,
    agent_name: 'Bob',
    agent_path: '/other/bob',
    serverId: 'remote',
  },
];

jest.mock('@/stores/servers', () => ({
  serverRegistry$: {
    get: () => ({
      servers: [
        { id: 'local', baseUrl: 'http://localhost:5700' },
        {
          id: 'remote',
          baseUrl: 'https://remote.example.com',
          authToken: 'remote-token',
          useAuthToken: true,
        },
      ],
    }),
  },
}));

function Location() {
  const location = useLocation();
  return (
    <output data-testid="location">
      {location.pathname}
      {location.search}
    </output>
  );
}

function renderOverview(query = 'path=%2Fagents%2Fbob&server=remote') {
  return render(
    <MemoryRouter initialEntries={[`/agents/overview?${query}`]}>
      <Routes>
        <Route path="/agents/overview" element={<AgentOverview conversations={conversations} />} />
        <Route path="*" element={<Location />} />
      </Routes>
    </MemoryRouter>
  );
}

describe('AgentOverview', () => {
  it('resolves a deep link by path and server, not by display name', () => {
    renderOverview();
    expect(screen.getByRole('heading', { name: 'Bob' })).toBeInTheDocument();
    expect(screen.getByRole('link', { name: /Remote conversation/ })).toHaveAttribute(
      'href',
      '/chat/shared?server=remote&agentPath=%2Fagents%2Fbob'
    );
    expect(screen.queryByText('Local conversation')).not.toBeInTheDocument();
    expect(screen.queryByText('Different workspace')).not.toBeInTheDocument();
    expect(screen.getByText(/Runtime status is not available/)).toBeInTheDocument();
    expect(screen.getByRole('link', { name: /dashboard/i })).toHaveAttribute(
      'href',
      'https://example.com/dashboard'
    );
    expect(screen.queryByRole('link', { name: /unsafe/ })).not.toBeInTheDocument();
  });

  it('offers explicit conversation navigation with the same identity', () => {
    renderOverview();
    fireEvent.click(screen.getByRole('link', { name: 'View conversations' }));
    expect(screen.getByTestId('location')).toHaveTextContent(
      '/chat?agentPath=%2Fagents%2Fbob&server=remote'
    );
  });

  it('does not silently fall back to another server for an unknown agent', () => {
    renderOverview('path=%2Fagents%2Fbob&server=missing');
    expect(screen.getByText('Agent not found in loaded conversations')).toBeInTheDocument();
    expect(screen.queryByText('Remote conversation')).not.toBeInTheDocument();
    expect(screen.getByRole('link', { name: /All agents/ })).toHaveAttribute('href', '/agents');
  });

  it('fetches the agent avatar with Authorization header and revokes blob URL on unmount', async () => {
    clearAgentAvatarCacheForTests();
    const originalFetch = global.fetch;
    const originalCreate = URL.createObjectURL;
    const originalRevoke = URL.revokeObjectURL;
    const mockFetch = jest.fn(async (_url: string, init?: RequestInit) => {
      const headers = init?.headers as Record<string, string> | undefined;
      if (headers?.Authorization !== 'Bearer remote-token') {
        return { ok: false, status: 401 };
      }
      return {
        ok: true,
        status: 200,
        blob: async () => new Blob(['avatar'], { type: 'image/png' }),
      };
    });
    global.fetch = mockFetch as unknown as typeof fetch;
    URL.createObjectURL = jest.fn(() => 'blob:overview-avatar');
    URL.revokeObjectURL = jest.fn();

    try {
      const withAvatar = conversations.map((c) =>
        c.serverId === 'remote' && c.agent_path === '/agents/bob'
          ? { ...c, agent_avatar: 'avatar.png' }
          : c
      );
      const { container, unmount } = render(
        <MemoryRouter initialEntries={['/agents/overview?path=%2Fagents%2Fbob&server=remote']}>
          <Routes>
            <Route path="/agents/overview" element={<AgentOverview conversations={withAvatar} />} />
          </Routes>
        </MemoryRouter>
      );

      await waitFor(() => {
        const img = container.querySelector('img');
        expect(img).toHaveAttribute('src', 'blob:overview-avatar');
      });
      expect(mockFetch).toHaveBeenCalledWith(
        'https://remote.example.com/api/v2/agents/avatar?path=%2Fagents%2Fbob',
        expect.objectContaining({
          headers: { Authorization: 'Bearer remote-token' },
        })
      );

      unmount();
      expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:overview-avatar');
    } finally {
      clearAgentAvatarCacheForTests();
      global.fetch = originalFetch;
      URL.createObjectURL = originalCreate;
      URL.revokeObjectURL = originalRevoke;
    }
  });
});
