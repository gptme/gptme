import '@testing-library/jest-dom';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { observable } from '@legendapp/state';
import { ProjectPermissions } from '../ProjectPermissions';

const api = { getProjectPermissions: jest.fn(), removeProjectPermission: jest.fn() };
const isConnected$ = observable(true);
jest.mock('@/contexts/ApiContext', () => ({ useApi: () => ({ api, isConnected$ }) }));

const allowed = [
  {
    project: '/home/a/pages',
    entries: [
      { rule: ['pytest'], label: 'run `pytest`' },
      { rule: null, label: 'change files in this folder' },
    ],
  },
];

beforeEach(() => jest.resetAllMocks());

it('lists what is allowed and removes one of it', async () => {
  api.getProjectPermissions.mockResolvedValueOnce(allowed).mockResolvedValueOnce([]);
  render(<ProjectPermissions />);
  await screen.findByText('/home/a/pages');
  fireEvent.click(screen.getByRole('button', { name: /remove: change files/i }));
  await screen.findByText('Nothing yet.');
  expect(api.removeProjectPermission).toHaveBeenCalledWith('/home/a/pages', null);
});

it('says so when it could not be removed', async () => {
  api.getProjectPermissions.mockResolvedValue(allowed);
  api.removeProjectPermission.mockRejectedValue(new Error('500'));
  render(<ProjectPermissions />);
  fireEvent.click(await screen.findByRole('button', { name: /remove: run/i }));
  await waitFor(() => expect(screen.getByRole('alert')).toHaveTextContent('Could not remove it'));
  expect(screen.getByText('run `pytest`')).toBeInTheDocument();
});
