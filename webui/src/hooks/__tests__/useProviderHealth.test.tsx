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
});
