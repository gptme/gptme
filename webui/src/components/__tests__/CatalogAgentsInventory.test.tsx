import '@testing-library/jest-dom';
import { render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { CatalogAgentsInventory } from '../CatalogAgentsInventory';
const mockQuery = jest.fn();
jest.mock('@tanstack/react-query', () => ({ useQuery: (options: unknown) => mockQuery(options) }));
jest.mock('@legendapp/state/react', () => ({ use$: () => true }));
jest.mock('@/contexts/ApiContext', () => ({
  useApi: () => ({ api: { isConnected$: {}, getSessionCatalog: jest.fn() } }),
}));
jest.mock('@/hooks/useWorkspaceSelection', () => ({
  useWorkspaceSelection: () => ({ scope: 'server-account' }),
}));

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
