import '@testing-library/jest-dom';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { NewChatFolder } from '../NewChatFolder';

const serverDirectory = {
  path: '/home/me/proj',
  name: 'proj',
  conversationCount: 0,
  lastUsed: '1970-01-01T00:00:00.000Z',
};

const setup = (props: Partial<Parameters<typeof NewChatFolder>[0]> = {}) => {
  const onChange = jest.fn();
  const view = render(
    <NewChatFolder
      workspace="."
      isExplicit={false}
      serverDirectory={serverDirectory}
      isDisabled={false}
      onChange={onChange}
      {...props}
    />
  );
  return { onChange, ...view };
};

it('says that a new chat works in a new folder, and offers the one the server was started in', async () => {
  const { onChange } = setup();
  await userEvent.click(screen.getByRole('button', { name: 'Folder for this chat: new folder' }));
  expect(screen.getByRole('menuitem', { name: /New folder for this chat/ })).toBeInTheDocument();
  await userEvent.click(screen.getByRole('menuitem', { name: /~\/proj, where gptme-server/ }));
  expect(onChange).toHaveBeenCalledWith('/home/me/proj');
});

it('shows a chosen folder, and goes back to a new one', async () => {
  const { onChange } = setup({ workspace: '/home/me/proj', isExplicit: true });
  expect(screen.getByText('proj')).toBeInTheDocument();
  await userEvent.click(screen.getByRole('button', { name: 'Remove workspace proj' }));
  expect(onChange).toHaveBeenCalledWith('.');
});

it("leaves an agent's folder to the agent badge", () => {
  expect(setup({ workspace: '/home/me/bob' }).container).toBeEmptyDOMElement();
});

it("names the server's default folder instead of a new one, and still offers the start folder", async () => {
  const { onChange } = setup({ serverDefault: { name: 'Bob', path: '/home/me/bob' } });
  await userEvent.click(screen.getByRole('button', { name: 'Folder for this chat: Bob' }));
  expect(screen.queryByText(/new folder/i)).not.toBeInTheDocument();
  expect(screen.getByRole('menuitem', { name: /~\/bob, where this server/ })).toBeInTheDocument();
  await userEvent.click(screen.getByRole('menuitem', { name: /~\/proj, where gptme-server/ }));
  expect(onChange).toHaveBeenCalledWith('/home/me/proj');
});

it('lists the folder once when the server was started in its default one', async () => {
  setup({ serverDefault: { name: 'proj', path: '/home/me/proj' } });
  await userEvent.click(screen.getByRole('button', { name: 'Folder for this chat: proj' }));
  expect(screen.getAllByRole('menuitem')).toHaveLength(1);
});

it('shows nothing when the server names no folder', () => {
  expect(setup({ serverDirectory: undefined }).container).toBeEmptyDOMElement();
});

it('takes a folder from the system dialog in the desktop app, and nothing when it is cancelled', async () => {
  const chooseFolder = jest
    .fn()
    .mockResolvedValueOnce(null)
    .mockResolvedValueOnce('/home/me/bills');
  const { onChange } = setup({ chooseFolder, serverDirectory: undefined });
  const choose = async () => {
    await userEvent.click(screen.getByRole('button', { name: 'Folder for this chat: new folder' }));
    await userEvent.click(screen.getByRole('menuitem', { name: 'Choose a folder…' }));
  };
  await choose();
  expect(onChange).not.toHaveBeenCalled();
  await choose();
  expect(onChange).toHaveBeenCalledWith('/home/me/bills');
});

it('offers no dialog outside the desktop app', async () => {
  setup();
  await userEvent.click(screen.getByRole('button', { name: 'Folder for this chat: new folder' }));
  expect(screen.queryByRole('menuitem', { name: 'Choose a folder…' })).not.toBeInTheDocument();
});

it('shows only the name of a chosen Windows folder', () => {
  setup({ workspace: 'C:\\Users\\me\\bills', isExplicit: true });
  expect(screen.getByText('bills')).toBeInTheDocument();
});
