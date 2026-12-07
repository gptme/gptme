import '@testing-library/jest-dom';
import { render, screen, waitFor } from '@testing-library/react';
import { AgentAvatar } from '../AgentAvatar';
import { clearAgentAvatarCacheForTests } from '@/hooks/useAgentAvatar';

const originalFetch = global.fetch;
const originalCreateObjectURL = URL.createObjectURL;
const originalRevokeObjectURL = URL.revokeObjectURL;

const mockFetch = jest.fn();

beforeEach(() => {
  clearAgentAvatarCacheForTests();
  mockFetch.mockReset();
  global.fetch = mockFetch;
  URL.createObjectURL = jest.fn(() => 'blob:mock-avatar');
  URL.revokeObjectURL = jest.fn();
});

afterEach(() => {
  clearAgentAvatarCacheForTests();
  global.fetch = originalFetch;
  URL.createObjectURL = originalCreateObjectURL;
  URL.revokeObjectURL = originalRevokeObjectURL;
});

describe('AgentAvatar', () => {
  it('sends Authorization header to an authenticated server and renders the blob URL', async () => {
    const requiredToken = 'Bearer fleet-token-123';
    mockFetch.mockImplementation(async (_url: string, init?: RequestInit) => {
      const headers = init?.headers as Record<string, string> | undefined;
      if (headers?.Authorization !== requiredToken) {
        return { ok: false, status: 401 };
      }
      return {
        ok: true,
        status: 200,
        blob: async () => new Blob(['avatar'], { type: 'image/jpeg' }),
      };
    });

    const { unmount } = render(
      <AgentAvatar
        agent={{ name: 'Code Bot', path: '/workspace/code-bot', hasAvatar: true }}
        server={{
          baseUrl: 'https://fleet.gptme.ai/api/v1/instances/123',
          authToken: 'fleet-token-123',
          useAuthToken: true,
        }}
      />
    );

    const img = await screen.findByRole('img', { name: 'Code Bot' });
    expect(img).toHaveAttribute('src', 'blob:mock-avatar');
    expect(mockFetch).toHaveBeenCalledWith(
      'https://fleet.gptme.ai/api/v1/instances/123/api/v2/agents/avatar?path=%2Fworkspace%2Fcode-bot',
      expect.objectContaining({
        headers: { Authorization: requiredToken },
      })
    );

    unmount();
    expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:mock-avatar');
  });

  it('falls back to agent initials when the server returns 401', async () => {
    mockFetch.mockResolvedValue({ ok: false, status: 401 });

    render(
      <AgentAvatar
        agent={{ name: 'Code Bot', path: '/workspace/code-bot', hasAvatar: true }}
        server={{
          baseUrl: 'https://fleet.gptme.ai/api/v1/instances/123',
          authToken: null,
          useAuthToken: false,
        }}
      />
    );

    await waitFor(() => expect(screen.getByLabelText('Code Bot avatar')).toHaveTextContent('CB'));
    expect(screen.queryByRole('img')).not.toBeInTheDocument();
  });
});
