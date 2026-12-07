import { act, renderHook, waitFor } from '@testing-library/react';
import {
  clearAgentAvatarCacheForTests,
  useAgentAvatar,
  type AgentAvatarServer,
} from '../useAgentAvatar';

const originalFetch = global.fetch;
const originalCreateObjectURL = URL.createObjectURL;
const originalRevokeObjectURL = URL.revokeObjectURL;

const mockFetch = jest.fn();
let objectUrlCounter = 0;

beforeEach(() => {
  clearAgentAvatarCacheForTests();
  mockFetch.mockReset();
  global.fetch = mockFetch;
  objectUrlCounter = 0;
  URL.createObjectURL = jest.fn(() => `blob:avatar-${++objectUrlCounter}`);
  URL.revokeObjectURL = jest.fn();
});

afterEach(() => {
  clearAgentAvatarCacheForTests();
  global.fetch = originalFetch;
  URL.createObjectURL = originalCreateObjectURL;
  URL.revokeObjectURL = originalRevokeObjectURL;
});

const remoteServer: AgentAvatarServer = {
  baseUrl: 'https://fleet.gptme.ai/api/v1/instances/inst-1/',
  authToken: 'secret-bearer-token',
  useAuthToken: true,
};

describe('useAgentAvatar', () => {
  it('fetches the avatar with Authorization header and creates an object URL', async () => {
    const blob = new Blob(['jpeg-bytes'], { type: 'image/jpeg' });
    mockFetch.mockResolvedValue({
      ok: true,
      blob: async () => blob,
    });

    const { result, unmount } = renderHook(() => useAgentAvatar(remoteServer, '/workspace/alice'));

    await waitFor(() => expect(result.current.src).toBe('blob:avatar-1'));
    expect(result.current.isLoading).toBe(false);
    expect(result.current.error).toBe(false);

    expect(mockFetch).toHaveBeenCalledTimes(1);
    const [requestUrl, requestInit] = mockFetch.mock.calls[0] as [string, RequestInit];
    expect(requestUrl).toBe(
      'https://fleet.gptme.ai/api/v1/instances/inst-1/api/v2/agents/avatar?path=%2Fworkspace%2Falice'
    );
    expect(requestUrl).not.toContain('token=');
    expect(requestInit.headers).toEqual({ Authorization: 'Bearer secret-bearer-token' });
    expect(URL.createObjectURL).toHaveBeenCalledWith(blob);

    unmount();
    expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:avatar-1');
  });

  it('caches across concurrent consumers and revokes only after the last unmount', async () => {
    const blob = new Blob(['png-bytes'], { type: 'image/png' });
    mockFetch.mockResolvedValue({
      ok: true,
      blob: async () => blob,
    });

    const first = renderHook(() => useAgentAvatar(remoteServer, '/workspace/alice'));
    const second = renderHook(() => useAgentAvatar(remoteServer, '/workspace/alice'));

    await waitFor(() => expect(first.result.current.src).toBe('blob:avatar-1'));
    expect(second.result.current.src).toBe('blob:avatar-1');
    expect(mockFetch).toHaveBeenCalledTimes(1);
    expect(URL.createObjectURL).toHaveBeenCalledTimes(1);

    first.unmount();
    expect(URL.revokeObjectURL).not.toHaveBeenCalled();

    second.unmount();
    expect(URL.revokeObjectURL).toHaveBeenCalledTimes(1);
    expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:avatar-1');
  });

  it('sets error when the server rejects unauthenticated or failed requests', async () => {
    mockFetch.mockResolvedValue({
      ok: false,
      status: 401,
    });

    const { result } = renderHook(() => useAgentAvatar(remoteServer, '/workspace/alice'));

    await waitFor(() => expect(result.current.error).toBe(true));
    expect(result.current.src).toBeNull();
    expect(result.current.isLoading).toBe(false);
    expect(URL.createObjectURL).not.toHaveBeenCalled();
  });

  it('skips fetching when disabled, missing path, or in demo mode', () => {
    const disabled = renderHook(() => useAgentAvatar(remoteServer, '/workspace/alice', false));
    const noPath = renderHook(() => useAgentAvatar(remoteServer, ''));
    const demo = renderHook(() =>
      useAgentAvatar({ baseUrl: 'demo://offline', authToken: null, useAuthToken: false }, '/a')
    );

    expect(mockFetch).not.toHaveBeenCalled();
    expect(disabled.result.current).toMatchObject({ src: null, isLoading: false, error: false });
    expect(noPath.result.current).toMatchObject({ src: null, isLoading: false, error: false });
    expect(demo.result.current).toMatchObject({ src: null, isLoading: false, error: false });
  });

  it('aborts in-flight fetch on unmount without leaking an object URL', async () => {
    let resolveFetch: (value: { ok: boolean; blob: () => Promise<Blob> }) => void;
    mockFetch.mockImplementation(
      () =>
        new Promise((resolve) => {
          resolveFetch = resolve;
        })
    );

    const { unmount } = renderHook(() => useAgentAvatar(remoteServer, '/workspace/alice'));
    expect(mockFetch).toHaveBeenCalledTimes(1);
    const [, requestInit] = mockFetch.mock.calls[0] as [string, RequestInit];
    expect(requestInit.signal?.aborted).toBe(false);

    unmount();
    expect(requestInit.signal?.aborted).toBe(true);

    await act(async () => {
      resolveFetch!({ ok: true, blob: async () => new Blob(['img']) });
    });
    expect(URL.createObjectURL).not.toHaveBeenCalled();
  });

  it('revokes object URL and sets error when onError is triggered', async () => {
    mockFetch.mockResolvedValue({
      ok: true,
      blob: async () => new Blob(['corrupt']),
    });

    const { result } = renderHook(() => useAgentAvatar(remoteServer, '/workspace/alice'));
    await waitFor(() => expect(result.current.src).toBe('blob:avatar-1'));

    act(() => {
      result.current.onError();
    });

    expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:avatar-1');
    expect(result.current.src).toBeNull();
    expect(result.current.error).toBe(true);
  });
});
