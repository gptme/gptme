import { act, renderHook, waitFor } from '@testing-library/react';
import { observable } from '@legendapp/state';
import { useProviderHealth } from '../useProviderHealth';
import { providerHealth$ } from '@/stores/providerHealth';
import { bumpProviderStatusVersion } from '@/stores/setupWizard';

const mockFetch = jest.fn();
const isConnected$ = observable(true);

jest.mock('@/contexts/ApiContext', () => ({
  useApi: () => ({
    api: { baseUrl: 'http://localhost:5700', authHeader: null },
    isConnected$,
  }),
}));

jest.mock('@/utils/connectionConfig', () => ({ isDemoMode: () => false }));

const answer = (providers: object) => ({
  ok: true,
  status: 200,
  json: async () => ({ providers }),
});

describe('useProviderHealth', () => {
  beforeEach(() => {
    mockFetch.mockReset();
    providerHealth$.set({ data: null, isLoading: false, error: null });
    Object.defineProperty(window, 'fetch', { writable: true, value: mockFetch });
  });

  it('shows a provider as soon as its key is saved, past the cached result', async () => {
    const deepseek = { status: 'ok', latency_ms: 8, error: null };
    // Like the server: the plain request answers from the cache.
    mockFetch.mockImplementation(async (url: string) =>
      answer(url.endsWith('?force=1') ? { deepseek } : {})
    );

    const { result } = renderHook(() => useProviderHealth());
    await waitFor(() => expect(result.current.data).toEqual({ providers: {} }));
    expect(mockFetch).toHaveBeenCalledTimes(1);

    act(() => bumpProviderStatusVersion());

    await waitFor(() => expect(result.current.data).toEqual({ providers: { deepseek } }));
    expect(mockFetch).toHaveBeenCalledTimes(2);
  });

  it('keeps the forced result when a plain request overlaps it', async () => {
    const deepseek = { status: 'ok', latency_ms: 8, error: null };
    const pending: { url: string; resolve: (response: object) => void }[] = [];
    mockFetch.mockImplementation(
      (url: string) => new Promise((resolve) => pending.push({ url, resolve }))
    );

    const { result } = renderHook(() => useProviderHealth());
    act(() => bumpProviderStatusVersion());
    await waitFor(() => expect(pending).toHaveLength(2));
    const [plain, forced] = pending;
    expect(forced.url).toMatch(/\?force=1$/);

    // A poll tick while the forced request is on its way asks nothing.
    await act(async () => result.current.refresh());
    expect(pending).toHaveLength(2);

    // The older request ends first: its result doesn't count, and loading goes on.
    await act(async () => plain.resolve(answer({})));
    expect(result.current.data).toBeNull();
    expect(result.current.isLoading).toBe(true);

    await act(async () => forced.resolve(answer({ deepseek })));
    expect(result.current.data).toEqual({ providers: { deepseek } });
    expect(result.current.isLoading).toBe(false);
  });

  it('drops a plain result that arrives after the forced one', async () => {
    const deepseek = { status: 'ok', latency_ms: 8, error: null };
    const resolvers: ((response: object) => void)[] = [];
    mockFetch.mockImplementation(() => new Promise((resolve) => resolvers.push(resolve)));

    const { result } = renderHook(() => useProviderHealth());
    act(() => bumpProviderStatusVersion());
    await waitFor(() => expect(resolvers).toHaveLength(2));

    await act(async () => resolvers[1](answer({ deepseek })));
    await act(async () => resolvers[0](answer({})));
    expect(result.current.data).toEqual({ providers: { deepseek } });
  });
});
