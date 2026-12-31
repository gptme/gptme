import { render, screen, fireEvent, waitFor, act } from '@testing-library/react';
import { BrowserRouter, MemoryRouter } from 'react-router-dom';
import { CommandPalette } from '../CommandPalette';
import { conversations$, selectedConversation$, updateConversation } from '@/stores/conversations';
import { copyConversationToClipboard } from '@/utils/exportConversation';
import { toast } from 'sonner';
import { serverRegistry$ } from '@/stores/servers';
import { getClientGeneration } from '@/utils/api';

const mockApi = {
  searchConversations: jest.fn().mockResolvedValue([]),
  getConversation: jest.fn(),
};
const mockGetClient = jest.fn();
const mockGetClientForServer = jest.fn();
const mockIsDemoMode = jest.fn(() => false);

// Mock ApiContext with a stable `api` reference to avoid infinite re-render loop.
// useEffect in CommandPalette has [search, api] as deps — if useApi() returns a
// new object on every render, api identity changes every render → effect fires
// every render → setIsSearching(true) triggers re-render → infinite loop / OOM.
jest.mock('@/contexts/ApiContext', () => ({
  useApi: () => ({ api: mockApi, getClient: mockGetClient }),
}));

jest.mock('@/utils/exportConversation', () => {
  const actual = jest.requireActual('@/utils/exportConversation');
  return { ...actual, copyConversationToClipboard: jest.fn().mockResolvedValue(undefined) };
});

jest.mock('@/stores/serverClients', () => ({
  getClientForServer: (serverId: string) => mockGetClientForServer(serverId),
}));

jest.mock('@/utils/connectionConfig', () => ({
  isDemoMode: () => mockIsDemoMode(),
}));

jest.mock('sonner', () => ({
  toast: { success: jest.fn(), error: jest.fn() },
}));

// Mock commandPalette$ store
jest.mock('@/stores/commandPalette', () => ({
  commandPaletteOpen$: {
    get: jest.fn(() => false),
    set: jest.fn(),
    onChange: jest.fn(() => () => {}),
  },
}));

// Mock UI command components
jest.mock('../ui/command', () => ({
  CommandDialog: ({ children, open }: { children: React.ReactNode; open: boolean }) =>
    open ? <div data-testid="command-dialog">{children}</div> : null,
  CommandInput: ({
    placeholder,
    value,
    onValueChange,
  }: {
    placeholder?: string;
    value?: string;
    onValueChange?: (value: string) => void;
  }) => (
    <input
      data-testid="command-input"
      placeholder={placeholder}
      value={value}
      onChange={(e) => onValueChange?.(e.target.value)}
    />
  ),
  CommandList: ({ children }: { children: React.ReactNode }) => (
    <div data-testid="command-list">{children}</div>
  ),
  CommandEmpty: ({ children }: { children: React.ReactNode }) => (
    <div data-testid="command-empty">{children}</div>
  ),
  CommandGroup: ({ children, heading }: { children: React.ReactNode; heading?: string }) => (
    <div data-testid="command-group">
      {heading && <div data-testid="command-group-heading">{heading}</div>}
      {children}
    </div>
  ),
  CommandItem: ({
    children,
    onSelect,
    value,
  }: {
    children: React.ReactNode;
    onSelect?: () => void;
    value?: string;
  }) => (
    <div data-testid="command-item" data-value={value} onClick={() => onSelect?.()}>
      {children}
    </div>
  ),
  CommandSeparator: () => <div data-testid="command-separator" />,
}));

// Mock useNavigate
const mockNavigate = jest.fn();
jest.mock('react-router-dom', () => {
  const actual = jest.requireActual('react-router-dom');
  return {
    ...actual,
    useNavigate: () => mockNavigate,
  };
});

describe('CommandPalette', () => {
  beforeEach(() => {
    mockNavigate.mockClear();
    conversations$.set(new Map());
    selectedConversation$.set('');
    mockApi.getConversation.mockReset();
    mockGetClient.mockReset();
    mockGetClientForServer.mockReset();
    mockIsDemoMode.mockReset().mockReturnValue(false);
    (copyConversationToClipboard as jest.Mock).mockReset().mockResolvedValue(undefined);
    serverRegistry$.activeServerId.set('primary');
  });

  afterEach(() => {
    jest.clearAllMocks();
  });

  const renderCommandPalette = () => {
    return render(
      <BrowserRouter>
        <CommandPalette />
      </BrowserRouter>
    );
  };

  const selectCopyCommand = async (label: string) => {
    fireEvent.keyDown(document, { key: 'k', metaKey: true });
    fireEvent.click(await screen.findByText(label));
  };

  describe('Keyboard Shortcuts', () => {
    it('opens with Cmd+K on Mac', async () => {
      renderCommandPalette();

      // Initially closed
      expect(screen.queryByPlaceholderText(/type a command/i)).not.toBeInTheDocument();

      // Press Cmd+K
      fireEvent.keyDown(document, { key: 'k', metaKey: true });

      // Should open
      await waitFor(() => {
        expect(screen.getByPlaceholderText(/type a command/i)).toBeInTheDocument();
      });
    });

    it('opens with Ctrl+K on Windows/Linux', async () => {
      renderCommandPalette();

      // Press Ctrl+K
      fireEvent.keyDown(document, { key: 'k', ctrlKey: true });

      // Should open
      await waitFor(() => {
        expect(screen.getByPlaceholderText(/type a command/i)).toBeInTheDocument();
      });
    });

    it('toggles on repeated Cmd+K', async () => {
      renderCommandPalette();

      // Open
      fireEvent.keyDown(document, { key: 'k', metaKey: true });
      await waitFor(() => {
        expect(screen.getByPlaceholderText(/type a command/i)).toBeInTheDocument();
      });

      // Close
      fireEvent.keyDown(document, { key: 'k', metaKey: true });
      await waitFor(() => {
        expect(screen.queryByPlaceholderText(/type a command/i)).not.toBeInTheDocument();
      });
    });

    it('prevents default browser behavior', () => {
      renderCommandPalette();

      const event = new KeyboardEvent('keydown', {
        key: 'k',
        metaKey: true,
        cancelable: true,
      });
      const preventDefaultSpy = jest.spyOn(event, 'preventDefault');

      document.dispatchEvent(event);

      expect(preventDefaultSpy).toHaveBeenCalled();
    });

    it('navigates to home with Alt+N', () => {
      renderCommandPalette();
      fireEvent.keyDown(document, { key: 'n', code: 'KeyN', altKey: true });
      expect(mockNavigate).toHaveBeenCalledWith('/');
    });

    it('prevents default browser behavior for Alt+N', () => {
      renderCommandPalette();
      const event = new KeyboardEvent('keydown', {
        key: 'n',
        code: 'KeyN',
        altKey: true,
        cancelable: true,
      });
      const preventDefaultSpy = jest.spyOn(event, 'preventDefault');

      document.dispatchEvent(event);

      expect(preventDefaultSpy).toHaveBeenCalled();
    });

    it('does not navigate with Alt+N when typing in an input', () => {
      render(
        <BrowserRouter>
          <>
            <input data-testid="text-field" />
            <CommandPalette />
          </>
        </BrowserRouter>
      );
      const input = screen.getByTestId('text-field');
      fireEvent.keyDown(input, { key: 'n', code: 'KeyN', altKey: true });
      expect(mockNavigate).not.toHaveBeenCalled();
    });
  });

  describe('Search Functionality', () => {
    it('shows all actions when search is empty', async () => {
      renderCommandPalette();

      fireEvent.keyDown(document, { key: 'k', metaKey: true });

      await waitFor(() => {
        expect(screen.getByText('New Conversation')).toBeInTheDocument();
        expect(screen.getByText('Settings')).toBeInTheDocument();
        expect(screen.getByText('Create Agent')).toBeInTheDocument();
      });
    });

    it('filters actions by label', async () => {
      renderCommandPalette();

      fireEvent.keyDown(document, { key: 'k', metaKey: true });

      const input = await screen.findByPlaceholderText(/type a command/i);
      fireEvent.change(input, { target: { value: 'settings' } });

      await waitFor(() => {
        expect(screen.getByText('Settings')).toBeInTheDocument();
        expect(screen.queryByText('New Conversation')).not.toBeInTheDocument();
      });
    });

    it('filters actions by description', async () => {
      renderCommandPalette();

      fireEvent.keyDown(document, { key: 'k', metaKey: true });

      const input = await screen.findByPlaceholderText(/type a command/i);
      fireEvent.change(input, { target: { value: 'start a new chat' } });

      await waitFor(() => {
        expect(screen.getByText('New Conversation')).toBeInTheDocument();
        expect(screen.queryByText('Settings')).not.toBeInTheDocument();
      });
    });

    it('filters actions by keywords', async () => {
      renderCommandPalette();

      fireEvent.keyDown(document, { key: 'k', metaKey: true });

      const input = await screen.findByPlaceholderText(/type a command/i);
      fireEvent.change(input, { target: { value: 'config' } });

      await waitFor(() => {
        expect(screen.getByText('Settings')).toBeInTheDocument();
        expect(screen.queryByText('New Conversation')).not.toBeInTheDocument();
      });
    });

    it('shows "No results found" for non-matching search', async () => {
      renderCommandPalette();

      fireEvent.keyDown(document, { key: 'k', metaKey: true });

      const input = await screen.findByPlaceholderText(/type a command/i);
      fireEvent.change(input, { target: { value: 'xyz123nonexistent' } });

      await waitFor(() => {
        expect(screen.getByText('No results found.')).toBeInTheDocument();
      });
    });

    it('is case-insensitive', async () => {
      renderCommandPalette();

      fireEvent.keyDown(document, { key: 'k', metaKey: true });

      const input = await screen.findByPlaceholderText(/type a command/i);
      fireEvent.change(input, { target: { value: 'SETTINGS' } });

      await waitFor(() => {
        expect(screen.getByText('Settings')).toBeInTheDocument();
      });
    });
  });

  describe('Action Groups', () => {
    it('displays actions in groups', async () => {
      renderCommandPalette();

      fireEvent.keyDown(document, { key: 'k', metaKey: true });

      await waitFor(() => {
        expect(screen.getByText('Actions')).toBeInTheDocument();
        expect(screen.getByText('Navigation')).toBeInTheDocument();
      });
    });

    it('maintains group structure when filtering', async () => {
      renderCommandPalette();

      fireEvent.keyDown(document, { key: 'k', metaKey: true });

      const input = await screen.findByPlaceholderText(/type a command/i);
      fireEvent.change(input, { target: { value: 'new' } });

      await waitFor(() => {
        // Should only show Actions group (New Conversation, Create Agent)
        expect(screen.getByText('Actions')).toBeInTheDocument();
        expect(screen.queryByText('Navigation')).not.toBeInTheDocument();
      });
    });
  });

  describe('Action Execution', () => {
    it('navigates to home when selecting New Conversation', async () => {
      renderCommandPalette();

      fireEvent.keyDown(document, { key: 'k', metaKey: true });

      const newConversation = await screen.findByText('New Conversation');
      fireEvent.click(newConversation);

      expect(mockNavigate).toHaveBeenCalledWith('/');
    });

    it('navigates to settings when selecting Settings', async () => {
      renderCommandPalette();

      fireEvent.keyDown(document, { key: 'k', metaKey: true });

      const settings = await screen.findByText('Settings');
      fireEvent.click(settings);

      expect(mockNavigate).toHaveBeenCalledWith('/settings');
    });

    it('closes after action execution', async () => {
      renderCommandPalette();

      fireEvent.keyDown(document, { key: 'k', metaKey: true });

      const action = await screen.findByText('Settings');
      fireEvent.click(action);

      await waitFor(() => {
        expect(screen.queryByPlaceholderText(/type a command/i)).not.toBeInTheDocument();
      });
    });

    it('copies an unhydrated trajectory from the server selected in the route', async () => {
      const fullData = {
        id: 'shared-chat',
        name: 'Secondary chat',
        log: [
          { role: 'user' as const, content: 'Hello' },
          { role: 'assistant' as const, content: 'Hi' },
        ],
      };
      conversations$.set(new Map());
      selectedConversation$.set('shared-chat');
      const secondaryClient = { getConversation: jest.fn().mockResolvedValue(fullData) };
      mockGetClientForServer.mockReturnValue(secondaryClient);
      mockGetClient.mockReturnValue(secondaryClient);

      render(
        <MemoryRouter initialEntries={['/chat/shared-chat?server=secondary']}>
          <CommandPalette />
        </MemoryRouter>
      );
      await selectCopyCommand('Copy trajectory as Markdown');

      await waitFor(() => {
        expect(mockGetClient).toHaveBeenCalledWith('secondary');
        expect(secondaryClient.getConversation).toHaveBeenCalledWith('shared-chat');
        expect(copyConversationToClipboard).toHaveBeenCalledWith('Secondary chat', fullData.log, {
          includeThinking: false,
          includeTools: false,
        });
      });
    });

    it('uses the route server when duplicate conversation IDs exist in the local store', async () => {
      const fullData = {
        id: 'shared-chat',
        name: 'Secondary copy',
        log: [{ role: 'user' as const, content: 'From secondary' }],
      };
      updateConversation('shared-chat', {
        data: {
          id: 'shared-chat',
          name: 'Primary copy',
          log: [{ role: 'user' as const, content: 'From primary' }],
          logfile: 'shared-chat',
          branches: {},
          workspace: '.',
        },
      });
      selectedConversation$.set('shared-chat');
      const secondaryClient = { getConversation: jest.fn().mockResolvedValue(fullData) };
      mockGetClientForServer.mockReturnValue(secondaryClient);
      mockGetClient.mockReturnValue(secondaryClient);

      render(
        <MemoryRouter initialEntries={['/chat/shared-chat?server=secondary']}>
          <CommandPalette />
        </MemoryRouter>
      );
      await selectCopyCommand('Copy trajectory as Markdown');

      await waitFor(() => {
        expect(mockGetClient).toHaveBeenCalledWith('secondary');
        expect(secondaryClient.getConversation).toHaveBeenCalledWith('shared-chat');
        expect(mockApi.getConversation).not.toHaveBeenCalled();
        expect(copyConversationToClipboard).toHaveBeenCalledWith('Secondary copy', fullData.log, {
          includeThinking: false,
          includeTools: false,
        });
      });
    });

    it('does not fall back to the primary server for an unknown route server', async () => {
      selectedConversation$.set('shared-chat');
      mockGetClientForServer.mockReturnValue(null);

      render(
        <MemoryRouter initialEntries={['/chat/shared-chat?server=removed-server']}>
          <CommandPalette />
        </MemoryRouter>
      );
      await selectCopyCommand('Copy trajectory as Markdown');

      await waitFor(() => {
        expect(mockGetClientForServer).toHaveBeenCalledWith('removed-server');
        expect(mockGetClient).not.toHaveBeenCalled();
        expect(mockApi.getConversation).not.toHaveBeenCalled();
        expect(copyConversationToClipboard).not.toHaveBeenCalled();
        expect(toast.error).toHaveBeenCalledWith('Server not found');
      });
    });

    it('copies a built-in demo trajectory from the local store', async () => {
      mockIsDemoMode.mockReturnValue(true);
      const log = [{ role: 'user' as const, content: 'Demo message' }];
      updateConversation('introduction', {
        data: {
          id: 'introduction',
          name: 'Introduction to gptme',
          log,
          logfile: 'introduction',
          branches: {},
          workspace: '/demo/workspace',
        },
      });
      selectedConversation$.set('introduction');

      renderCommandPalette();
      await selectCopyCommand('Copy trajectory as Markdown');

      await waitFor(() => {
        expect(mockApi.getConversation).not.toHaveBeenCalled();
        expect(copyConversationToClipboard).toHaveBeenCalledWith('Introduction to gptme', log, {
          includeThinking: false,
          includeTools: false,
        });
      });
    });

    it('fetches a server trajectory whose ID matches a built-in demo', async () => {
      const fullData = {
        id: 'introduction',
        name: 'Server introduction',
        log: [{ role: 'user' as const, content: 'From server' }],
      };
      updateConversation('introduction', {
        data: {
          id: 'introduction',
          name: 'Introduction to gptme',
          log: [{ role: 'user' as const, content: 'From demo' }],
          logfile: 'introduction',
          branches: {},
          workspace: '/demo/workspace',
        },
      });
      selectedConversation$.set('introduction');
      mockApi.getConversation.mockResolvedValue(fullData);

      render(
        <MemoryRouter initialEntries={['/chat/introduction']}>
          <CommandPalette />
        </MemoryRouter>
      );
      await selectCopyCommand('Copy trajectory as Markdown');

      await waitFor(() => {
        expect(mockApi.getConversation).toHaveBeenCalledWith('introduction');
        expect(copyConversationToClipboard).toHaveBeenCalledWith(
          'Server introduction',
          fullData.log,
          {
            includeThinking: false,
            includeTools: false,
          }
        );
      });
    });

    it('copies the full trajectory through the primary server', async () => {
      const fullData = {
        id: 'primary-chat',
        name: 'Primary chat',
        log: [{ role: 'user' as const, content: 'Hello' }],
      };
      selectedConversation$.set('primary-chat');
      mockApi.getConversation.mockResolvedValue(fullData);

      renderCommandPalette();
      await selectCopyCommand('Copy trajectory as Markdown (full)');

      await waitFor(() => {
        expect(mockGetClient).not.toHaveBeenCalled();
        expect(mockApi.getConversation).toHaveBeenCalledWith('primary-chat');
        expect(copyConversationToClipboard).toHaveBeenCalledWith('Primary chat', fullData.log, {
          includeThinking: true,
          includeTools: true,
        });
      });
    });

    it.each(['Copy trajectory as Markdown', 'Copy trajectory as Markdown (full)'])(
      '%s copies the complete selected branch to the clipboard',
      async (label) => {
        const writeText = jest.fn().mockResolvedValue(undefined);
        Object.assign(navigator, { clipboard: { writeText } });
        (copyConversationToClipboard as jest.Mock).mockImplementation(
          jest.requireActual('@/utils/exportConversation').copyConversationToClipboard
        );
        const main = [{ role: 'user' as const, content: 'EDITED-QUESTION' }];
        const old = [
          { role: 'user' as const, content: 'ORIGINAL-QUESTION' },
          { role: 'assistant' as const, content: 'ORIGINAL-ANSWER' },
        ];
        mockApi.getConversation.mockResolvedValue({
          name: 'Chat',
          log: main,
          branches: { main, old },
        });
        updateConversation('chat', {
          serverId: 'primary',
          data: {
            id: 'chat',
            name: 'Chat',
            log: old.slice(-1),
            logfile: 'chat',
            branches: { main, old },
            workspace: '.',
          },
          hasMoreBefore: true,
        });
        conversations$.get('chat').currentBranch.set('old');
        selectedConversation$.set('chat');

        renderCommandPalette();
        await selectCopyCommand(label);

        await waitFor(() => expect(writeText).toHaveBeenCalledTimes(1));
        expect(writeText.mock.calls[0][0]).toContain('ORIGINAL-QUESTION');
        expect(writeText.mock.calls[0][0]).toContain('ORIGINAL-ANSWER');
        expect(writeText.mock.calls[0][0]).not.toContain('EDITED-QUESTION');
      }
    );

    it('snapshots the route owner branch before fetching, even after client replacement', async () => {
      const main = [{ role: 'user' as const, content: 'Main' }];
      const old = [{ role: 'user' as const, content: 'Old branch' }];
      const secondaryClient = {
        getConversation: jest.fn().mockImplementation(async () => {
          conversations$.get('chat').currentBranch.set('main');
          return { name: 'Secondary chat', log: main, branches: { main, old } };
        }),
      };
      updateConversation('chat', {
        serverId: 'secondary',
        streamClientGeneration: getClientGeneration({}),
      });
      conversations$.get('chat').currentBranch.set('old');
      selectedConversation$.set('chat');
      mockGetClientForServer.mockReturnValue(secondaryClient);
      mockGetClient.mockReturnValue(secondaryClient);

      render(
        <MemoryRouter initialEntries={['/chat/chat?server=secondary']}>
          <CommandPalette />
        </MemoryRouter>
      );
      await selectCopyCommand('Copy trajectory as Markdown (full)');

      await waitFor(() =>
        expect(copyConversationToClipboard).toHaveBeenCalledWith('Secondary chat', old, {
          includeThinking: true,
          includeTools: true,
        })
      );
    });

    it('recognizes the selected branch in a legacy cache by client generation', async () => {
      const old = [{ role: 'user' as const, content: 'Old branch' }];
      updateConversation('chat', {
        streamClientGeneration: getClientGeneration(mockApi),
        hasMoreBefore: true,
      });
      conversations$.get('chat').currentBranch.set('old');
      selectedConversation$.set('chat');
      mockApi.getConversation.mockResolvedValue({ name: 'Chat', log: [], branches: { old } });

      renderCommandPalette();
      await selectCopyCommand('Copy trajectory as Markdown (full)');

      await waitFor(() =>
        expect(copyConversationToClipboard).toHaveBeenCalledWith('Chat', old, {
          includeThinking: true,
          includeTools: true,
        })
      );
    });

    it.each([undefined, []])(
      'never substitutes main for a missing or empty selected branch (%s)',
      async (old) => {
        updateConversation('chat', { serverId: 'primary' });
        conversations$.get('chat').currentBranch.set('old');
        selectedConversation$.set('chat');
        mockApi.getConversation.mockResolvedValue({
          name: 'Chat',
          log: [{ role: 'user', content: 'Main' }],
          branches: old === undefined ? {} : { old },
        });

        renderCommandPalette();
        await selectCopyCommand('Copy trajectory as Markdown');

        await waitFor(() =>
          expect(toast.error).toHaveBeenCalledWith(
            old === undefined ? 'Cannot export: branch "old" is unavailable' : 'No messages to copy'
          )
        );
        expect(copyConversationToClipboard).not.toHaveBeenCalled();
      }
    );

    it('ignores a foreign server branch even when its client generation matches', async () => {
      const main = [{ role: 'user' as const, content: 'Primary main' }];
      updateConversation('chat', {
        serverId: 'secondary',
        streamClientGeneration: getClientGeneration(mockApi),
      });
      conversations$.get('chat').currentBranch.set('old');
      selectedConversation$.set('chat');
      mockApi.getConversation.mockResolvedValue({
        name: 'Primary',
        log: main,
        branches: { old: [] },
      });

      renderCommandPalette();
      await selectCopyCommand('Copy trajectory as Markdown');

      await waitFor(() =>
        expect(copyConversationToClipboard).toHaveBeenCalledWith('Primary', main, {
          includeThinking: false,
          includeTools: false,
        })
      );
    });

    it.each(['Copy trajectory as Markdown', 'Copy trajectory as Markdown (full)'])(
      '%s closes the palette while history and clipboard writes are pending',
      async (label) => {
        selectedConversation$.set('slow-chat');
        let resolveHistory!: (value: {
          name: string;
          log: { role: 'user'; content: string }[];
        }) => void;
        mockApi.getConversation.mockReturnValue(
          new Promise((resolve) => {
            resolveHistory = resolve;
          })
        );
        let resolveClipboard!: () => void;
        const writeText = jest.fn().mockReturnValue(
          new Promise<void>((resolve) => {
            resolveClipboard = resolve;
          })
        );
        Object.assign(navigator, { clipboard: { writeText } });
        (copyConversationToClipboard as jest.Mock).mockImplementation(
          jest.requireActual('@/utils/exportConversation').copyConversationToClipboard
        );

        renderCommandPalette();
        await selectCopyCommand(label);
        // Repeat a selection only if the action is still visible during the fetch.
        const repeatItem = screen.queryByText(label);
        if (repeatItem) fireEvent.click(repeatItem);
        const dialogIsClosed = screen.queryByTestId('command-dialog') === null;
        const fetchCount = mockApi.getConversation.mock.calls.length;
        expect(writeText).not.toHaveBeenCalled();
        expect(toast.success).not.toHaveBeenCalled();

        await act(async () => {
          resolveHistory({ name: 'Slow chat', log: [{ role: 'user', content: 'Full history' }] });
        });
        const dialogIsClosedDuringWrite = screen.queryByTestId('command-dialog') === null;
        const writeCount = writeText.mock.calls.length;
        expect(toast.success).not.toHaveBeenCalled();
        await act(async () => resolveClipboard());

        expect(dialogIsClosed).toBe(true);
        expect(dialogIsClosedDuringWrite).toBe(true);
        expect(fetchCount).toBe(1);
        expect(mockApi.getConversation).toHaveBeenCalledWith('slow-chat');
        expect(writeCount).toBe(1);
        expect(writeText.mock.calls[0][0]).toContain('Full history');
        expect(toast.success).toHaveBeenCalledTimes(1);
        expect(toast.error).not.toHaveBeenCalled();
      }
    );

    it('reports a server fetch failure', async () => {
      selectedConversation$.set('primary-chat');
      mockApi.getConversation.mockRejectedValue(new Error('network error'));

      renderCommandPalette();
      await selectCopyCommand('Copy trajectory as Markdown');

      await waitFor(() => {
        expect(toast.error).toHaveBeenCalledWith('Failed to load full conversation history');
        expect(copyConversationToClipboard).not.toHaveBeenCalled();
      });
    });

    it('does not copy an empty server trajectory', async () => {
      selectedConversation$.set('primary-chat');
      mockApi.getConversation.mockResolvedValue({
        id: 'primary-chat',
        name: 'Primary chat',
        log: [],
      });

      renderCommandPalette();
      await selectCopyCommand('Copy trajectory as Markdown');

      await waitFor(() => {
        expect(toast.error).toHaveBeenCalledWith('No messages to copy');
        expect(copyConversationToClipboard).not.toHaveBeenCalled();
      });
    });
  });

  describe('State Management', () => {
    it('shows copy commands when conversation is selected after mount', async () => {
      // Regression test for the useMemo stale-deps bug:
      // selectedConversation$ was not in the actions deps array, so copy commands
      // never appeared when a conversation was selected after the component mounted.
      // Fix: use use$() to track the observable and include it in deps.
      selectedConversation$.set('');
      renderCommandPalette();
      fireEvent.keyDown(document, { key: 'k', metaKey: true });

      // No conversation selected — copy commands must be absent
      await waitFor(() => {
        expect(screen.queryByText('Copy trajectory as Markdown')).not.toBeInTheDocument();
      });

      // Select a conversation post-mount — this is the case the bug missed
      act(() => {
        selectedConversation$.set('test-chat');
      });

      // Copy commands must now appear without remounting
      await waitFor(() => {
        expect(screen.getByText('Copy trajectory as Markdown')).toBeInTheDocument();
      });
    });

    it('resets search when closing', async () => {
      renderCommandPalette();

      // Open and search
      fireEvent.keyDown(document, { key: 'k', metaKey: true });
      const input = await screen.findByPlaceholderText(/type a command/i);
      fireEvent.change(input, { target: { value: 'settings' } });

      // Close
      fireEvent.keyDown(document, { key: 'k', metaKey: true });

      // Reopen
      fireEvent.keyDown(document, { key: 'k', metaKey: true });

      // Search should be reset
      const newInput = await screen.findByPlaceholderText(/type a command/i);
      expect(newInput).toHaveValue('');
    });
  });

  describe('Performance', () => {
    it('memoizes actions array', async () => {
      const { rerender } = renderCommandPalette();

      fireEvent.keyDown(document, { key: 'k', metaKey: true });
      const initialActions = await screen.findByText('New Conversation');

      // Rerender without prop changes
      rerender(
        <BrowserRouter>
          <CommandPalette />
        </BrowserRouter>
      );

      // Actions should still be present (not recreated)
      expect(screen.getByText('New Conversation')).toBe(initialActions);
    });

    it('efficiently filters large result sets', async () => {
      renderCommandPalette();

      fireEvent.keyDown(document, { key: 'k', metaKey: true });

      const input = await screen.findByPlaceholderText(/type a command/i);

      // Rapid search updates should not cause performance issues
      fireEvent.change(input, { target: { value: 's' } });
      fireEvent.change(input, { target: { value: 'se' } });
      fireEvent.change(input, { target: { value: 'set' } });
      fireEvent.change(input, { target: { value: 'sett' } });

      await waitFor(() => {
        expect(screen.getByText('Settings')).toBeInTheDocument();
      });
    });
  });

  describe('Accessibility', () => {
    it('provides descriptive text for screen readers', async () => {
      renderCommandPalette();

      fireEvent.keyDown(document, { key: 'k', metaKey: true });

      const input = await screen.findByPlaceholderText(/type a command/i);
      expect(input).toHaveAttribute('placeholder', expect.stringContaining('command'));
    });

    it('displays action descriptions', async () => {
      renderCommandPalette();

      fireEvent.keyDown(document, { key: 'k', metaKey: true });

      await waitFor(() => {
        expect(screen.getByText('Start a new chat')).toBeInTheDocument();
        expect(screen.getByText('Configure application')).toBeInTheDocument();
      });
    });
  });

  describe('Export full history', () => {
    it.each(['Export as Markdown', 'Export as JSON'])(
      '%s closes the palette before a slow history fetch completes',
      async (label) => {
        selectedConversation$.set('slow-chat');
        let resolveHistory!: (value: {
          name: string;
          log: { role: 'user'; content: string }[];
        }) => void;
        mockApi.getConversation.mockReturnValue(
          new Promise((resolve) => {
            resolveHistory = resolve;
          })
        );
        const createObjectURL = URL.createObjectURL;
        const revokeObjectURL = URL.revokeObjectURL;
        URL.createObjectURL = jest.fn(() => 'blob:slow-export');
        URL.revokeObjectURL = jest.fn();
        const clickDownload = jest.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation();
        try {
          renderCommandPalette();
          fireEvent.keyDown(document, { key: 'k', metaKey: true });
          const item = await screen.findByText(label);
          fireEvent.click(item);
          // A second click must not start another fetch while the first is pending.
          fireEvent.click(item);
          const dialogIsClosed = screen.queryByTestId('command-dialog') === null;
          const fetchCount = mockApi.getConversation.mock.calls.length;
          expect(clickDownload).not.toHaveBeenCalled();
          await act(async () => {
            resolveHistory({ name: 'Slow chat', log: [{ role: 'user', content: 'Full history' }] });
          });
          expect(dialogIsClosed).toBe(true);
          expect(fetchCount).toBe(1);
          expect(clickDownload).toHaveBeenCalledTimes(1);
          expect(toast.success).toHaveBeenCalledTimes(1);
        } finally {
          clickDownload.mockRestore();
          URL.createObjectURL = createObjectURL;
          URL.revokeObjectURL = revokeObjectURL;
        }
      }
    );

    it.each([
      { label: 'Export as Markdown', check: (blob: string) => expect(blob).toContain('MSG-0;') },
      {
        label: 'Export as JSON',
        check: (blob: string) => {
          const parsed = JSON.parse(blob);
          expect(parsed.messages).toHaveLength(120);
          expect(parsed.messages[0].content).toBe('MSG-0;');
        },
      },
    ])('$label of a long conversation includes its first message', async ({ label, check }) => {
      const all = Array.from({ length: 120 }, (_, i) => ({
        role: i % 2 ? ('assistant' as const) : ('user' as const),
        content: `MSG-${i};`,
      }));
      mockApi.getConversation.mockResolvedValue({ name: 'c', log: all, branches: {} });
      updateConversation('c1', {
        data: { id: 'c1', name: 'c', log: all.slice(70), branches: {} } as never,
      });
      conversations$.get('c1').hasMoreBefore.set(true);
      conversations$.get('c1').logOffset.set(70);
      selectedConversation$.set('c1');

      const blobs: string[] = [];
      const RealBlob = global.Blob;
      const origCreateObjectURL = URL.createObjectURL;
      const origRevokeObjectURL = URL.revokeObjectURL;
      global.Blob = class {
        constructor(parts: string[]) {
          blobs.push(parts.join(''));
        }
      } as never;
      URL.createObjectURL = jest.fn(() => 'blob:x');
      URL.revokeObjectURL = jest.fn();

      try {
        renderCommandPalette();
        act(() => {
          fireEvent.keyDown(document, { key: 'k', metaKey: true });
        });
        const item = await screen.findByText(label);
        fireEvent.click(item);
        await waitFor(() => expect(blobs).toHaveLength(1));
        check(blobs[0]);
      } finally {
        global.Blob = RealBlob;
        URL.createObjectURL = origCreateObjectURL;
        URL.revokeObjectURL = origRevokeObjectURL;
      }
    });
  });
});
