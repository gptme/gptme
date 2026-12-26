import { render, screen, fireEvent, waitFor, act } from '@testing-library/react';
import { WorkspaceExplorer } from '../workspace/WorkspaceExplorer';
import type { FileType } from '@/types/workspace';
import { workspaceNavigateTo$ } from '@/stores/workspaceExplorer';

const mockListWorkspace = jest.fn();
const mockDownloadFolderZip = jest.fn();
const mockWorkspaceServer = jest.fn();
const mockGetClient = jest.fn();
const mockClient = {
  getChatConfig: async () => ({ chat: { workspace: '/ws' } }),
};

jest.mock('@/utils/workspaceApi', () => ({
  useWorkspaceApi: (serverId?: string) => {
    mockWorkspaceServer(serverId);
    return { listWorkspace: mockListWorkspace, downloadFolderZip: mockDownloadFolderZip };
  },
}));

jest.mock('@/contexts/ApiContext', () => ({
  useApi: () => ({
    getClient: (serverId?: string) => {
      mockGetClient(serverId);
      return mockClient;
    },
  }),
}));

jest.mock('../workspace/FilePreview', () => ({
  FilePreview: ({ file }: { file: FileType }) => (
    <div data-testid="file-preview" data-modified={file.modified}>
      {file.name}
    </div>
  ),
}));

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function file(name: string): FileType {
  return {
    name,
    path: name,
    type: 'file',
    size: 1,
    modified: '2026-10-19T12:00:00Z',
    mime_type: 'text/plain',
  };
}

describe('WorkspaceExplorer request ownership', () => {
  beforeEach(() => {
    mockListWorkspace.mockReset();
  });

  afterEach(() => {
    jest.restoreAllMocks();
  });

  it('browses the server that owns the conversation', async () => {
    mockListWorkspace.mockResolvedValue([file('a.txt')]);
    render(<WorkspaceExplorer conversationId="conv-1" serverId="server-2" />);
    expect(await screen.findByText('a.txt')).toBeInTheDocument();
    expect(mockWorkspaceServer).toHaveBeenLastCalledWith('server-2');
    expect(mockGetClient).toHaveBeenLastCalledWith('server-2');
  });

  function startWorkspaceThenAttachments() {
    const workspace = deferred<FileType[]>();
    const attachments = deferred<FileType[]>();
    mockListWorkspace.mockImplementation(
      (_id: string, _path: string, _hidden: boolean, root: string) =>
        root === 'attachments' ? attachments.promise : workspace.promise
    );
    render(<WorkspaceExplorer conversationId="conv-1" />);
    fireEvent.click(screen.getByRole('button', { name: 'Attachments' }));
    return { workspace, attachments };
  }

  it('ignores an older root response that resolves after the selected root', async () => {
    const { workspace, attachments } = startWorkspaceThenAttachments();

    await act(async () => attachments.resolve([file('attachment.txt')]));
    expect(await screen.findByText('attachment.txt')).toBeInTheDocument();

    await act(async () => workspace.resolve([file('wrong-workspace-file.txt')]));
    expect(screen.getByText('attachment.txt')).toBeInTheDocument();
    expect(screen.queryByText('wrong-workspace-file.txt')).not.toBeInTheDocument();
  });

  it('keeps loading while the selected root is pending after an older response settles', async () => {
    const { workspace, attachments } = startWorkspaceThenAttachments();

    expect(screen.getByRole('status', { name: 'Loading files' })).toBeInTheDocument();

    await act(async () => workspace.resolve([file('wrong-workspace-file.txt')]));
    expect(screen.queryByText('wrong-workspace-file.txt')).not.toBeInTheDocument();
    // The stale response must not clear the loading state of the selected root.
    expect(screen.getByRole('status', { name: 'Loading files' })).toBeInTheDocument();

    await act(async () => attachments.resolve([file('attachment.txt')]));
    expect(await screen.findByText('attachment.txt')).toBeInTheDocument();
    expect(screen.queryByRole('status', { name: 'Loading files' })).not.toBeInTheDocument();
  });

  it('does not show a stale request failure for the selected root', async () => {
    const { workspace, attachments } = startWorkspaceThenAttachments();
    jest.spyOn(console, 'error').mockImplementation(() => {});

    await act(async () => attachments.resolve([file('attachment.txt')]));
    await act(async () => workspace.reject(new Error('stale workspace failure')));

    await waitFor(() => expect(screen.getByText('attachment.txt')).toBeInTheDocument());
    expect(screen.queryByText('stale workspace failure')).not.toBeInTheDocument();
  });
});

describe('WorkspaceExplorer external navigation', () => {
  beforeEach(() => {
    mockListWorkspace.mockReset();
    workspaceNavigateTo$.set(null);
  });

  it('selects the requested file after listing its directory', async () => {
    mockListWorkspace.mockImplementation(async (_id: string, path: string) =>
      path === 'docs' ? [file('other.md'), file('report.md')] : [file('root.txt')]
    );
    render(<WorkspaceExplorer conversationId="conv-1" />);
    expect(await screen.findByText('root.txt')).toBeInTheDocument();

    act(() => {
      workspaceNavigateTo$.set({ path: 'docs', root: 'workspace', selectName: 'report.md' });
    });

    expect(await screen.findByTestId('file-preview')).toHaveTextContent('report.md');
    expect(screen.queryByText('Select a file to preview')).not.toBeInTheDocument();
  });

  it('selects the requested file when its directory is already listed', async () => {
    mockListWorkspace.mockResolvedValue([file('a.md'), file('b.md')]);
    render(<WorkspaceExplorer conversationId="conv-1" />);
    expect(await screen.findByText('b.md')).toBeInTheDocument();

    act(() => {
      workspaceNavigateTo$.set({ path: '', root: 'workspace', selectName: 'b.md' });
    });

    expect(await screen.findByTestId('file-preview')).toHaveTextContent('b.md');
  });

  it('shows no preview when the requested file is not in the listing', async () => {
    mockListWorkspace.mockImplementation(async (_id: string, path: string) =>
      path === 'docs' ? [file('other.md')] : [file('root.txt')]
    );
    render(<WorkspaceExplorer conversationId="conv-1" />);
    expect(await screen.findByText('root.txt')).toBeInTheDocument();

    act(() => {
      workspaceNavigateTo$.set({ path: 'docs', root: 'workspace', selectName: 'gone.md' });
    });

    expect(await screen.findByText('other.md')).toBeInTheDocument();
    expect(screen.queryByTestId('file-preview')).not.toBeInTheDocument();
    expect(screen.getByText('Select a file to preview')).toBeInTheDocument();
  });

  it('does not apply a pending selection after the user navigates elsewhere', async () => {
    const docs = deferred<FileType[]>();
    mockListWorkspace.mockImplementation((_id: string, path: string) =>
      path === 'docs' ? docs.promise : Promise.resolve([file('report.md')])
    );
    render(<WorkspaceExplorer conversationId="conv-1" />);
    expect(await screen.findByText('report.md')).toBeInTheDocument();

    act(() => {
      workspaceNavigateTo$.set({ path: 'docs', root: 'workspace', selectName: 'report.md' });
    });
    fireEvent.click(screen.getByRole('button', { name: 'Attachments' }));

    expect(await screen.findByText('report.md')).toBeInTheDocument();
    await act(async () => docs.resolve([file('report.md')]));
    expect(screen.queryByTestId('file-preview')).not.toBeInTheDocument();
  });

  it('relists an already shown directory to select a file written since', async () => {
    mockListWorkspace
      .mockResolvedValueOnce([file('old.md')])
      .mockResolvedValue([file('old.md'), file('new.md')]);
    render(<WorkspaceExplorer conversationId="conv-1" />);
    expect(await screen.findByText('old.md')).toBeInTheDocument();

    act(() => {
      workspaceNavigateTo$.set({ path: '', root: 'workspace', selectName: 'new.md' });
    });

    expect(await screen.findByTestId('file-preview')).toHaveTextContent('new.md');
  });

  it('retries a failed listing when navigating to the same directory', async () => {
    jest.spyOn(console, 'error').mockImplementation(() => {});
    mockListWorkspace
      .mockRejectedValueOnce(new Error('listing failed'))
      .mockResolvedValue([file('report.md')]);
    render(<WorkspaceExplorer conversationId="conv-1" />);
    expect(await screen.findByText('listing failed')).toBeInTheDocument();

    act(() => {
      workspaceNavigateTo$.set({ path: '', root: 'workspace', selectName: 'report.md' });
    });

    expect(await screen.findByTestId('file-preview')).toHaveTextContent('report.md');
    expect(screen.queryByText('listing failed')).not.toBeInTheDocument();
  });

  it('does not carry a pending selection into another conversation', async () => {
    const docs = deferred<FileType[]>();
    mockListWorkspace.mockImplementation((id: string, path: string) =>
      id === 'conv-1' && path === 'docs' ? docs.promise : Promise.resolve([file('report.md')])
    );
    const { rerender } = render(<WorkspaceExplorer conversationId="conv-1" />);
    expect(await screen.findByText('report.md')).toBeInTheDocument();

    act(() => {
      workspaceNavigateTo$.set({ path: 'docs', root: 'workspace', selectName: 'report.md' });
    });
    rerender(<WorkspaceExplorer conversationId="conv-2" />);

    expect(await screen.findByText('report.md')).toBeInTheDocument();
    expect(screen.queryByTestId('file-preview')).not.toBeInTheDocument();
  });

  it('browses the conversation a file was opened from until the panel moves on', async () => {
    mockListWorkspace.mockImplementation(async (id: string) => [file(`${id}.md`)]);
    act(() => {
      workspaceNavigateTo$.set({
        path: 'docs',
        root: 'workspace',
        selectName: 'conv-2.md',
        source: { conversationId: 'conv-2', serverId: 'server-2' },
      });
    });
    // Split view: the panel belongs to conv-1, the clicked message to conv-2.
    const { rerender } = render(<WorkspaceExplorer conversationId="conv-1" />);

    expect(await screen.findByTestId('file-preview')).toHaveTextContent('conv-2.md');
    expect(mockListWorkspace).toHaveBeenLastCalledWith('conv-2', 'docs', false, 'workspace');
    expect(mockWorkspaceServer).toHaveBeenLastCalledWith('server-2');

    rerender(<WorkspaceExplorer conversationId="conv-3" />);
    expect(await screen.findByText('conv-3.md')).toBeInTheDocument();
    expect(mockWorkspaceServer).toHaveBeenLastCalledWith(undefined);
  });

  it('does not browse the opened-from conversation again when the panel returns to its own', async () => {
    mockListWorkspace.mockImplementation(async (id: string) => [file(`${id}.md`)]);
    act(() => {
      workspaceNavigateTo$.set({
        path: 'docs',
        root: 'workspace',
        selectName: 'conv-2.md',
        source: { conversationId: 'conv-2', serverId: 'server-2' },
      });
    });
    const { rerender } = render(<WorkspaceExplorer conversationId="conv-1" />);
    expect(await screen.findByTestId('file-preview')).toHaveTextContent('conv-2.md');

    rerender(<WorkspaceExplorer conversationId="conv-3" />);
    expect(await screen.findByText('conv-3.md')).toBeInTheDocument();
    rerender(<WorkspaceExplorer conversationId="conv-1" />);

    expect(await screen.findByText('conv-1.md')).toBeInTheDocument();
    expect(screen.queryByText('conv-2.md')).not.toBeInTheDocument();
    expect(mockWorkspaceServer).toHaveBeenLastCalledWith(undefined);
  });

  it('does not keep a source override when only the server changes', async () => {
    mockListWorkspace.mockImplementation(async (id: string) => [file(`${id}.md`)]);
    act(() => {
      workspaceNavigateTo$.set({
        path: 'docs',
        root: 'workspace',
        selectName: 'conv-2.md',
        source: { conversationId: 'conv-2', serverId: 'server-2' },
      });
    });
    const { rerender } = render(<WorkspaceExplorer conversationId="chat" serverId="server-a" />);
    expect(await screen.findByTestId('file-preview')).toHaveTextContent('conv-2.md');

    rerender(<WorkspaceExplorer conversationId="chat" serverId="server-b" />);

    expect(await screen.findByText('chat.md')).toBeInTheDocument();
    expect(mockWorkspaceServer).toHaveBeenLastCalledWith('server-b');
  });

  it('drops a pending selection for good when the panel switches conversation', async () => {
    const docs = deferred<FileType[]>();
    mockListWorkspace.mockImplementation((id: string, path: string) =>
      id === 'conv-1' && path === 'docs' ? docs.promise : Promise.resolve([file('report.md')])
    );
    const { rerender } = render(<WorkspaceExplorer conversationId="conv-1" />);
    expect(await screen.findByText('report.md')).toBeInTheDocument();

    act(() => {
      workspaceNavigateTo$.set({ path: 'docs', root: 'workspace', selectName: 'report.md' });
    });
    rerender(<WorkspaceExplorer conversationId="conv-2" />);
    expect(await screen.findByText('report.md')).toBeInTheDocument();
    // Back on conv-1 while still in `docs`: the old request must not fire unprompted.
    rerender(<WorkspaceExplorer conversationId="conv-1" />);
    await act(async () => {
      docs.resolve([file('report.md')]);
    });

    expect(await screen.findByText('report.md')).toBeInTheDocument();
    expect(screen.queryByTestId('file-preview')).not.toBeInTheDocument();
  });

  it('shows hidden files to select a requested dotfile', async () => {
    mockListWorkspace.mockImplementation(async (_id: string, _path: string, showHidden: boolean) =>
      showHidden ? [file('.env'), file('a.md')] : [file('a.md')]
    );
    render(<WorkspaceExplorer conversationId="conv-1" />);
    expect(await screen.findByText('a.md')).toBeInTheDocument();

    act(() => {
      workspaceNavigateTo$.set({ path: '', root: 'workspace', selectName: '.env' });
    });

    expect(await screen.findByTestId('file-preview')).toHaveTextContent('.env');
  });
});

describe('WorkspaceExplorer follows the folder', () => {
  beforeEach(() => {
    mockListWorkspace.mockReset();
    mockDownloadFolderZip.mockReset();
  });

  afterEach(() => {
    jest.useRealTimers();
  });

  it('shows a file gptme writes while the panel is open', async () => {
    jest.useFakeTimers();
    mockListWorkspace.mockResolvedValueOnce([file('a.txt')]);
    render(<WorkspaceExplorer conversationId="conv-1" />);
    expect(await screen.findByText('a.txt')).toBeInTheDocument();

    mockListWorkspace.mockResolvedValue([file('a.txt'), file('report.pdf')]);
    await act(async () => {
      jest.advanceTimersByTime(5000);
    });
    expect(await screen.findByText('report.pdf')).toBeInTheDocument();
  });

  it('opens the rewritten file again, and keeps the list when a re-read fails', async () => {
    jest.useFakeTimers();
    mockListWorkspace.mockResolvedValueOnce([file('a.txt')]);
    render(<WorkspaceExplorer conversationId="conv-1" />);
    fireEvent.click(await screen.findByText('a.txt'));

    const rewritten = { ...file('a.txt'), modified: '2026-12-25T02:00:00Z', size: 9 };
    mockListWorkspace.mockResolvedValueOnce([rewritten]);
    await act(async () => {
      jest.advanceTimersByTime(5000);
    });
    expect(screen.getByTestId('file-preview')).toHaveAttribute(
      'data-modified',
      '2026-12-25T02:00:00Z'
    );

    mockListWorkspace.mockRejectedValueOnce(new Error('offline'));
    await act(async () => {
      jest.advanceTimersByTime(5000);
    });
    expect(screen.getAllByText('a.txt')).toHaveLength(2); // list and preview
    expect(screen.queryByText('offline')).not.toBeInTheDocument();
  });

  it('waits for a slow re-read instead of starting another', async () => {
    jest.useFakeTimers();
    mockListWorkspace.mockResolvedValueOnce([file('a.txt')]);
    render(<WorkspaceExplorer conversationId="conv-1" />);
    await screen.findByText('a.txt');

    const slow = deferred<FileType[]>();
    mockListWorkspace.mockReturnValue(slow.promise);
    await act(async () => {
      jest.advanceTimersByTime(15000);
    });
    expect(mockListWorkspace).toHaveBeenCalledTimes(2);
    await act(async () => slow.resolve([file('a.txt'), file('late.txt')]));
    expect(screen.getByText('late.txt')).toBeInTheDocument();
  });

  it('keeps following a new folder while a re-read of the old one hangs', async () => {
    jest.useFakeTimers();
    mockListWorkspace.mockResolvedValueOnce([file('a.txt')]);
    render(<WorkspaceExplorer conversationId="conv-1" />);
    await screen.findByText('a.txt');

    mockListWorkspace.mockReturnValueOnce(new Promise(() => {})); // never answers
    await act(async () => {
      jest.advanceTimersByTime(5000);
    });
    mockListWorkspace.mockResolvedValueOnce([file('b.txt')]);
    fireEvent.click(screen.getByRole('button', { name: 'Attachments' }));
    expect(await screen.findByText('b.txt')).toBeInTheDocument();

    mockListWorkspace.mockResolvedValue([file('b.txt'), file('new.txt')]);
    await act(async () => {
      jest.advanceTimersByTime(5000);
    });
    expect(screen.getByText('new.txt')).toBeInTheDocument();
  });

  it('drops a listing error once a re-read succeeds', async () => {
    jest.useFakeTimers();
    mockListWorkspace.mockRejectedValueOnce(new Error('offline'));
    render(<WorkspaceExplorer conversationId="conv-1" />);
    expect(await screen.findByText('offline')).toBeInTheDocument();

    mockListWorkspace.mockResolvedValue([file('a.txt')]);
    await act(async () => {
      jest.advanceTimersByTime(5000);
    });
    expect(screen.getByText('a.txt')).toBeInTheDocument();
    expect(screen.queryByText('offline')).not.toBeInTheDocument();
  });

  it('shows a failed ZIP download only in the folder it was for', async () => {
    mockListWorkspace.mockResolvedValue([file('a.txt')]);
    const zip = deferred<void>();
    mockDownloadFolderZip
      .mockRejectedValueOnce(new Error('This folder has more than 5000 files'))
      .mockReturnValueOnce(zip.promise);
    render(<WorkspaceExplorer conversationId="conv-1" />);
    await screen.findByText('a.txt');
    fireEvent.click(screen.getByRole('button', { name: 'Download all as ZIP' }));
    expect(await screen.findByText(/more than 5000 files/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Attachments' }));
    await screen.findByText('a.txt');
    expect(screen.queryByText(/more than 5000 files/)).not.toBeInTheDocument();

    // A download that fails after its folder was left says nothing here either.
    fireEvent.click(screen.getByRole('button', { name: 'Download all as ZIP' }));
    fireEvent.click(screen.getByRole('button', { name: 'Workspace' }));
    await screen.findByText('a.txt');
    await act(async () => zip.reject(new Error('Too late')));
    expect(screen.queryByText('Too late')).not.toBeInTheDocument();
  });

  it('downloads the open folder as a ZIP and says why it could not', async () => {
    mockListWorkspace.mockResolvedValue([file('a.txt')]);
    mockDownloadFolderZip.mockRejectedValue(new Error('This folder has more than 5000 files'));
    render(<WorkspaceExplorer conversationId="conv-1" />);
    await screen.findByText('a.txt');

    fireEvent.click(screen.getByRole('button', { name: 'Download all as ZIP' }));
    expect(await screen.findByRole('alert')).toHaveTextContent('more than 5000 files');
    expect(mockDownloadFolderZip).toHaveBeenCalledWith('conv-1', '', false, 'workspace');
  });
});
