import '@testing-library/jest-dom';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { TaskCreationDialog } from '../TaskCreationDialog';

jest.mock('@/hooks/useWorkspaces', () => ({
  useWorkspaces: () => ({ workspaces: [], addCustomWorkspace: jest.fn() }),
}));
jest.mock('@/components/WorkspaceSelector', () => ({
  WorkspaceSelector: ({ onWorkspaceChange }: { onWorkspaceChange: (path: string) => void }) => (
    <>
      <button onClick={() => onWorkspaceChange('/home/me/shop')}>shop</button>
      <button onClick={() => onWorkspaceChange('.')}>none</button>
    </>
  ),
}));

const setup = (onTaskCreated = jest.fn().mockResolvedValue(undefined)) => {
  render(<TaskCreationDialog open onOpenChange={jest.fn()} onTaskCreated={onTaskCreated} />);
  fireEvent.change(screen.getByLabelText('Task Description *'), {
    target: { value: 'Add a page' },
  });
  return onTaskCreated;
};
const create = () => fireEvent.click(screen.getByRole('button', { name: 'Create Task' }));

it('sends the chosen folder and names it before creating', async () => {
  const onTaskCreated = setup();
  fireEvent.click(screen.getByText('shop'));
  expect(screen.getByText('/home/me/shop')).toBeInTheDocument();
  create();
  await waitFor(() => expect(screen.getByLabelText('Task Description *')).toHaveValue(''));
  expect(onTaskCreated).toHaveBeenCalledWith(
    expect.objectContaining({ content: 'Add a page', workspace: '/home/me/shop' })
  );
});

it('sends no folder when the choice is taken back', async () => {
  const onTaskCreated = setup();
  fireEvent.click(screen.getByText('shop'));
  fireEvent.click(screen.getByText('none'));
  expect(screen.getByText('New folder for this task')).toBeInTheDocument();
  create();
  await waitFor(() =>
    expect(onTaskCreated).toHaveBeenCalledWith(expect.objectContaining({ workspace: '' }))
  );
});

it('says why a task was not created and keeps the input', async () => {
  const consoleError = jest.spyOn(console, 'error').mockImplementation(() => {});
  setup(jest.fn().mockRejectedValue(new Error('workspace is not an existing folder: /nope')));
  create();
  expect(await screen.findByRole('alert')).toHaveTextContent('not an existing folder: /nope');
  expect(screen.getByLabelText('Task Description *')).toHaveValue('Add a page');
  consoleError.mockRestore();
});

it('opens again without the last failure, but with the input', async () => {
  const consoleError = jest.spyOn(console, 'error').mockImplementation(() => {});
  const dialog = (open: boolean) => (
    <TaskCreationDialog
      open={open}
      onOpenChange={jest.fn()}
      onTaskCreated={jest.fn().mockRejectedValue(new Error('no such folder'))}
    />
  );
  const { rerender } = render(dialog(true));
  fireEvent.change(screen.getByLabelText('Task Description *'), {
    target: { value: 'Add a page' },
  });
  create();
  expect(await screen.findByRole('alert')).toBeInTheDocument();

  rerender(dialog(false));
  rerender(dialog(true));

  expect(screen.queryByRole('alert')).not.toBeInTheDocument();
  expect(screen.getByLabelText('Task Description *')).toHaveValue('Add a page');
  consoleError.mockRestore();
});

it('offers no switch without an effect', () => {
  setup();
  expect(screen.getAllByRole('switch')).toHaveLength(1); // list of folders or a path by hand
});
