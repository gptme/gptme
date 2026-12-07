import '@testing-library/jest-dom';
import { render, screen } from '@testing-library/react';
import { CatalogWorkspaceSelector } from '../CatalogWorkspaceSelector';

jest.mock('@/contexts/ApiContext', () => ({ useApi: () => ({ api: { isConnected$: {} } }) }));
jest.mock('@legendapp/state/react', () => ({ use$: () => true }));
jest.mock('@/hooks/useWorkspaceSelection', () => ({
  useWorkspaceSelection: () => ({ scope: 'server-account' }),
}));
jest.mock('@/utils/gptodoApi', () => ({ getGptodoStatus: jest.fn() }));
jest.mock('@tanstack/react-query', () => ({
  useQuery: () => ({ data: { workspaces: [{ workspace: '/task-only' }] } }),
}));

it('unifies session and task-only workspaces without inventing session counts', () => {
  render(
    <CatalogWorkspaceSelector
      value="/selected-without-rows"
      onChange={jest.fn()}
      workspaces={{ '/sessions': 4 }}
    />
  );
  expect(screen.getByRole('option', { name: '/task-only (0)' })).toBeVisible();
  expect(screen.getByRole('option', { name: '/sessions (4)' })).toBeVisible();
  expect(screen.getByRole('option', { name: '/selected-without-rows (0)' })).toBeVisible();
});
