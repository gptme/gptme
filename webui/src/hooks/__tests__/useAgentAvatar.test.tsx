import '@testing-library/jest-dom';
import { act, render, screen, waitFor } from '@testing-library/react';
import { AgentAvatar } from '@/components/AgentAvatar';
import { AVATAR_RELEASE_DELAY_MS, clearAgentAvatarCache } from '../useAgentAvatar';

const BASE_URL = 'https://fleet.example.com/api/v1/instances/abc';
const AUTH = 'Bearer secret-token';
const avatarUrl = `${BASE_URL}/api/v2/agents/avatar?path=%2Fworkspace%2Fbob`;

const originalFetch = global.fetch;
const originalCreate = URL.createObjectURL;
const originalRevoke = URL.revokeObjectURL;
const mockFetch = jest.fn();
let blobCounter = 0;

/** A server that, like the gptme.ai fleet proxy, rejects requests without the bearer token. */
function authRequiredServer(_input: RequestInfo | URL, init?: RequestInit) {
  const headers = new Headers(init?.headers);
  if (headers.get('Authorization') !== AUTH) {
    return Promise.resolve({ ok: false, status: 401, blob: async () => new Blob() });
  }
  return Promise.resolve({
    ok: true,
    status: 200,
    blob: async () => new Blob(['img'], { type: 'image/jpeg' }),
  });
}

function Avatar({
  client,
  avatarUrl,
}: {
  client: { baseUrl: string; authHeader: string | null } | null;
  avatarUrl?: string;
}) {
  return (
    <AgentAvatar
      agent={{ path: '/workspace/bob', hasAvatar: true, avatarUrl }}
      client={client}
      alt="Bob"
      fallback={<span data-testid="fallback" />}
    />
  );
}

beforeEach(() => {
  blobCounter = 0;
  mockFetch.mockReset();
  mockFetch.mockImplementation(authRequiredServer);
  global.fetch = mockFetch;
  URL.createObjectURL = jest.fn(() => `blob:avatar-${++blobCounter}`);
  URL.revokeObjectURL = jest.fn();
});

afterEach(() => {
  clearAgentAvatarCache();
  jest.useRealTimers();
  global.fetch = originalFetch;
  URL.createObjectURL = originalCreate;
  URL.revokeObjectURL = originalRevoke;
});

describe('AgentAvatar / useAgentAvatar', () => {
  it('fetches the avatar with the Authorization header and renders a blob URL', async () => {
    render(<Avatar client={{ baseUrl: `${BASE_URL}/`, authHeader: AUTH }} />);

    expect(await screen.findByRole('img', { name: 'Bob' })).toHaveAttribute('src', 'blob:avatar-1');
    expect(mockFetch).toHaveBeenCalledTimes(1);
    const [url, init] = mockFetch.mock.calls[0];
    expect(url).toBe(avatarUrl);
    expect(new Headers(init.headers).get('Authorization')).toBe(AUTH);
    // The token must never leak into the URL (logs, history).
    expect(url).not.toContain('secret-token');
  });

  it('falls back to the placeholder when the server rejects the request', async () => {
    render(<Avatar client={{ baseUrl: BASE_URL, authHeader: null }} />);

    await waitFor(() => expect(mockFetch).toHaveBeenCalledTimes(1));
    expect(screen.getByTestId('fallback')).toBeInTheDocument();
    expect(screen.queryByRole('img')).not.toBeInTheDocument();
    expect(URL.createObjectURL).not.toHaveBeenCalled();
  });

  it('does not fetch without a client (agent has no avatar)', () => {
    render(<Avatar client={null} />);

    expect(screen.getByTestId('fallback')).toBeInTheDocument();
    expect(mockFetch).not.toHaveBeenCalled();
  });

  it('shares one request between avatars and revokes the blob URL after the last unmounts', async () => {
    jest.useFakeTimers();
    const client = { baseUrl: BASE_URL, authHeader: AUTH };
    const first = render(<Avatar client={client} />);
    const second = render(<Avatar client={client} />);

    await waitFor(() => expect(screen.getAllByRole('img', { name: 'Bob' })).toHaveLength(2));
    expect(mockFetch).toHaveBeenCalledTimes(1);

    first.unmount();
    second.unmount();
    expect(URL.revokeObjectURL).not.toHaveBeenCalled();

    await act(async () => {
      jest.advanceTimersByTime(AVATAR_RELEASE_DELAY_MS);
    });
    expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:avatar-1');
  });

  it('retries a failed load once the client has a token', async () => {
    const { rerender } = render(<Avatar client={{ baseUrl: BASE_URL, authHeader: null }} />);
    await waitFor(() => expect(mockFetch).toHaveBeenCalledTimes(1));
    expect(screen.getByTestId('fallback')).toBeInTheDocument();

    rerender(<Avatar client={{ baseUrl: BASE_URL, authHeader: AUTH }} />);

    expect(await screen.findByRole('img', { name: 'Bob' })).toHaveAttribute('src', 'blob:avatar-1');
    expect(mockFetch).toHaveBeenCalledTimes(2);
  });

  it('does not join an unauthenticated request still in flight when a token arrives', async () => {
    let rejectFirst: (response: unknown) => void = () => {};
    mockFetch.mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          rejectFirst = resolve;
        })
    );
    const { rerender } = render(<Avatar client={{ baseUrl: BASE_URL, authHeader: null }} />);
    await waitFor(() => expect(mockFetch).toHaveBeenCalledTimes(1));

    // The token arrives before the unauthenticated request settles.
    rerender(<Avatar client={{ baseUrl: BASE_URL, authHeader: AUTH }} />);
    await act(async () => {
      rejectFirst({ ok: false, status: 401, blob: async () => new Blob() });
    });

    expect(await screen.findByRole('img', { name: 'Bob' })).toHaveAttribute('src', 'blob:avatar-1');
    expect(mockFetch).toHaveBeenCalledTimes(2);
    expect(new Headers(mockFetch.mock.calls[1][1].headers).get('Authorization')).toBe(AUTH);
  });

  it('loads an external avatar URL directly instead of fetching it', () => {
    render(
      <Avatar
        client={{ baseUrl: BASE_URL, authHeader: AUTH }}
        avatarUrl="https://images.example.com/bob.png"
      />
    );

    expect(screen.getByRole('img', { name: 'Bob' })).toHaveAttribute(
      'src',
      'https://images.example.com/bob.png'
    );
    expect(mockFetch).not.toHaveBeenCalled();
  });
});
