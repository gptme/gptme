import '@testing-library/jest-dom';
import { render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { CatalogAgentsInventory } from '../CatalogAgentsInventory';
const mockQuery = jest.fn();
let mockCapabilities: Record<string, boolean> = { external_session_catalog: true };
jest.mock('@tanstack/react-query', () => ({
  useQuery: (options: { queryKey: unknown[] }) =>
    options.queryKey[0] === 'server-info'
      ? { data: { capabilities: mockCapabilities }, isPending: false }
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
