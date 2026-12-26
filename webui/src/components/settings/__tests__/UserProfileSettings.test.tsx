import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { observable } from '@legendapp/state';
import { UserProfileSettings } from '../UserProfileSettings';

const mockUseApi = jest.fn();

jest.mock('@/contexts/ApiContext', () => ({
  useApi: () => mockUseApi(),
}));

jest.mock('sonner', () => ({
  toast: {
    success: jest.fn(),
    error: jest.fn(),
  },
}));

describe('UserProfileSettings', () => {
  const originalFetch = global.fetch;

  beforeEach(() => {
    jest.clearAllMocks();
    mockUseApi.mockReturnValue({
      api: { baseUrl: 'http://localhost:5700', authHeader: 'Bearer test-token' },
      isConnected$: observable(true),
    });
  });

  afterEach(() => {
    global.fetch = originalFetch;
  });

  it('loads and saves user profile and lists/edits/forgets memories', async () => {
    const fetchMock = jest.fn(async (url: string, init?: RequestInit) => {
      if (url.endsWith('/api/v2/user/profile') && (!init?.method || init.method === 'GET')) {
        return {
          ok: true,
          json: async () => ({
            name: 'User',
            about: '',
            response_preference: 'Adapt to how I write.',
          }),
        };
      }
      if (url.endsWith('/api/v2/user/profile') && init?.method === 'PUT') {
        const body = JSON.parse(String(init.body));
        return { ok: true, json: async () => body };
      }
      if (url.endsWith('/api/v2/user/memories') && (!init?.method || init.method === 'GET')) {
        return {
          ok: true,
          json: async () => ({
            memories: [
              {
                name: 'allergic-to-nuts',
                description: 'Allergic to nuts',
                body: 'No tree nuts.',
                type: 'user',
                scope: 'user',
              },
            ],
          }),
        };
      }
      if (url.includes('/api/v2/user/memories/allergic-to-nuts') && init?.method === 'DELETE') {
        return {
          ok: true,
          json: async () => ({ status: 'deleted', name: 'allergic-to-nuts' }),
        };
      }
      return { ok: false, json: async () => ({ error: 'unexpected' }) };
    });
    global.fetch = fetchMock as unknown as typeof fetch;

    render(<UserProfileSettings />);

    const aboutInput = await screen.findByLabelText('What you do');
    fireEvent.change(aboutInput, { target: { value: 'I run a bakery.' } });
    fireEvent.click(screen.getByRole('button', { name: 'Save' }));

    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        'http://localhost:5700/api/v2/user/profile',
        expect.objectContaining({ method: 'PUT' })
      );
    });

    expect(await screen.findByText('Allergic to nuts')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /Forget/i }));

    await waitFor(() => {
      expect(screen.queryByText('Allergic to nuts')).not.toBeInTheDocument();
    });
  });
});
