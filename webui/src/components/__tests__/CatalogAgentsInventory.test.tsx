import '@testing-library/jest-dom';
import { fireEvent, render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { CatalogAgentsInventory } from '../CatalogAgentsInventory';
const mockQuery = jest.fn();
let mockCapabilities: Record<string, boolean> = { external_session_catalog: true };
let mockServerInfoError: Error | null = null;
let mockServerInfoKeepsData = false;
const mockServerInfoRefetch = jest.fn();
jest.mock('@tanstack/react-query', () => ({
  useQuery: (options: { queryKey: unknown[] }) =>
    options.queryKey[0] === 'server-info'
      ? mockServerInfoError
        ? {
            error: mockServerInfoError,
            // A failed background refetch keeps the earlier data in TanStack Query.
            data: mockServerInfoKeepsData ? { capabilities: mockCapabilities } : undefined,
            isPending: false,
            refetch: mockServerInfoRefetch,
          }
        : { data: { capabilities: mockCapabilities }, isPending: false }
      : mockQuery(options),
}));
jest.mock('@legendapp/state/react', () => ({ use$: () => true }));
jest.mock('@/contexts/ApiContext', () => ({
  useApi: () => ({
    api: { isConnected$: {}, getSessionCatalog: jest.fn(), getServerInfo: jest.fn() },
    connectionConfig: { baseUrl: 'http://server', authToken: null, useAuthToken: false },
  }),
}));
jest.mock('@/hooks/useWorkspaceSelection', () => ({
  useWorkspaceSelection: () => ({ scope: 'server-account' }),
}));

beforeEach(() => {
  mockCapabilities = { external_session_catalog: true };
  mockServerInfoError = null;
  mockServerInfoKeepsData = false;
  mockServerInfoRefetch.mockReset();
  mockQuery.mockReset();
});

it('shows inventory agent counts independently of loaded native conversations', () => {
  mockQuery.mockReturnValue({
    data: { facets: { agent: { '/agents/builder': 140, unknown: 3 } }, providers: [] },
  });
  render(
    <MemoryRouter>
      <CatalogAgentsInventory />
    </MemoryRouter>
  );
  expect(screen.getByRole('link', { name: '/agents/builder (140 sessions)' })).toHaveAttribute(
    'href',
    '/external-sessions?workspace=&agent=%2Fagents%2Fbuilder'
  );
  expect(screen.getByRole('link', { name: 'Unknown agent (3 sessions)' })).toBeVisible();
  expect(mockQuery.mock.calls.at(-1)[0].queryKey).toEqual(['catalog-agents', 'server-account']);
});

it('distinguishes a failed inventory request from no agents', () => {
  mockQuery.mockReturnValue({ error: new Error('provider failed'), refetch: jest.fn() });
  render(
    <MemoryRouter>
      <CatalogAgentsInventory />
    </MemoryRouter>
  );
  expect(screen.getByRole('alert')).toHaveTextContent('provider failed');
});

it('stays silent on servers without the session catalog instead of reporting a failure', () => {
  mockCapabilities = { external_session_catalog: false };
  mockQuery.mockReturnValue({ error: new Error('Not Found'), refetch: jest.fn() });
  const { container } = render(
    <MemoryRouter>
      <CatalogAgentsInventory />
    </MemoryRouter>
  );
  expect(screen.queryByRole('alert')).not.toBeInTheDocument();
  expect(container).toBeEmptyDOMElement();
  expect(mockQuery.mock.calls.at(-1)[0].enabled).toBe(false);
});

it('reports a failed capability probe with a retry instead of silently hiding the panel', () => {
  mockServerInfoError = new Error('Service Unavailable');
  mockQuery.mockReturnValue({ isPending: true });
  const { container } = render(
    <MemoryRouter>
      <CatalogAgentsInventory />
    </MemoryRouter>
  );
  expect(screen.getByRole('alert')).toHaveTextContent('Service Unavailable');
  fireEvent.click(screen.getByRole('button', { name: 'Retry agent inventory' }));
  expect(mockServerInfoRefetch).toHaveBeenCalledTimes(1);
  expect(container).not.toBeEmptyDOMElement();
  expect(mockQuery.mock.calls.at(-1)[0].enabled).toBe(false);
});

it('keeps a known capability answer when a background server-info refetch fails', () => {
  mockServerInfoError = new Error('Service Unavailable');
  mockServerInfoKeepsData = true;
  mockCapabilities = { external_session_catalog: false };
  const { container } = render(
    <MemoryRouter>
      <CatalogAgentsInventory />
    </MemoryRouter>
  );
  expect(screen.queryByRole('alert')).not.toBeInTheDocument();
  expect(container).toBeEmptyDOMElement();
});

it('keeps showing the inventory on a catalog server when a background refetch fails', () => {
  mockServerInfoError = new Error('Service Unavailable');
  mockServerInfoKeepsData = true;
  mockQuery.mockReturnValue({
    data: { facets: { agent: { '/agents/builder': 4 } }, providers: [] },
  });
  render(
    <MemoryRouter>
      <CatalogAgentsInventory />
    </MemoryRouter>
  );
  expect(screen.queryByRole('alert')).not.toBeInTheDocument();
  expect(screen.getByRole('link', { name: '/agents/builder (4 sessions)' })).toBeVisible();
});
