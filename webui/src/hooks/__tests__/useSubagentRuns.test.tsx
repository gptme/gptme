import type { ReactNode } from 'react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { renderHook, waitFor } from '@testing-library/react';
import { useSubagentRuns } from '../useSubagentRuns';

jest.mock('@/contexts/ApiContext', () => ({
  useApi: () => ({ getClient: () => ({ baseUrl: 'http://host', authHeader: null }) }),
}));

const fetchMock = jest.fn();

beforeEach(() => {
  fetchMock.mockReset();
  fetchMock.mockResolvedValue({ ok: true, json: async () => ({ subagents: [] }) });
  global.fetch = fetchMock as unknown as typeof fetch;
});

// The app disables refetch on mount globally (App.tsx); mirror it here.
const wrapperFor = (client: QueryClient) =>
  function Wrapper({ children }: { children: ReactNode }) {
    return <QueryClientProvider client={client}>{children}</QueryClientProvider>;
  };

it('reads again when the panel is reopened on cached, finished results', async () => {
  const client = new QueryClient({ defaultOptions: { queries: { refetchOnMount: false } } });
  const options = { conversationId: 'c1', isGenerating: false, enabled: true };

  const first = renderHook(() => useSubagentRuns(options), { wrapper: wrapperFor(client) });
  await waitFor(() => expect(first.result.current.isSuccess).toBe(true));
  expect(fetchMock).toHaveBeenCalledTimes(1);
  first.unmount();

  // Another tab was shown meanwhile: the panel unmounted and agents may have run.
  const second = renderHook(() => useSubagentRuns(options), { wrapper: wrapperFor(client) });
  await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(2));
  second.unmount();
});
