import '@testing-library/jest-dom';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { observable } from '@legendapp/state';
import { ProjectPermissions } from '../ProjectPermissions';

let api = { getProjectPermissions: jest.fn(), removeProjectPermission: jest.fn() };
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

beforeEach(() => {
  jest.resetAllMocks();
  api = { getProjectPermissions: jest.fn(), removeProjectPermission: jest.fn() };
});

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

it('does not restore a removed entry when concurrent reloads finish out of order', async () => {
  let finishOlder!: (value: typeof allowed) => void;
  api.getProjectPermissions
    .mockResolvedValueOnce(allowed)
    .mockReturnValueOnce(
      new Promise<typeof allowed>((resolve) => {
        finishOlder = resolve;
      })
    )
    .mockResolvedValueOnce([]);
  api.removeProjectPermission.mockResolvedValue(undefined);
  render(<ProjectPermissions />);
  fireEvent.click(await screen.findByRole('button', { name: /remove: run/i }));
  await waitFor(() => expect(api.getProjectPermissions).toHaveBeenCalledTimes(2));
  fireEvent.click(screen.getByRole('button', { name: /remove: change files/i }));
  await screen.findByText('Nothing yet.');
  await act(async () => finishOlder([{ ...allowed[0], entries: [allowed[0].entries[1]] }]));
  expect(screen.getByText('Nothing yet.')).toBeInTheDocument();
  expect(screen.queryByRole('button', { name: /remove/i })).not.toBeInTheDocument();
});

it('ignores a permission response from the previous server', async () => {
  let finish!: (value: typeof allowed) => void;
  api.getProjectPermissions.mockReturnValue(
    new Promise<typeof allowed>((resolve) => {
      finish = resolve;
    })
  );
  const { rerender } = render(<ProjectPermissions />);
  const current = [{ project: '/server-b', entries: [{ rule: ['ruff'], label: 'run ruff' }] }];
  api = {
    getProjectPermissions: jest.fn().mockResolvedValue(current),
    removeProjectPermission: jest.fn().mockResolvedValue(undefined),
  };
  rerender(<ProjectPermissions />);
  await screen.findByText('/server-b');
  await act(async () => finish(allowed));
  expect(screen.queryByText('/home/a/pages')).not.toBeInTheDocument();
  expect(screen.getByText('/server-b')).toBeInTheDocument();
});
