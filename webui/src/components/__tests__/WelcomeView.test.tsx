import '@testing-library/jest-dom';
import { act, fireEvent, render, renderHook, screen, waitFor } from '@testing-library/react';
import { observable } from '@legendapp/state';
import { SettingsProvider } from '@/contexts/SettingsContext';
import { EmbeddedContextProvider } from '@/contexts/EmbeddedContext';
import { WelcomeView } from '../WelcomeView';
import { setupWizard$ } from '@/stores/setupWizard';
import { settingsModal$ } from '@/stores/settingsModal';
import { serverRegistry$ } from '@/stores/servers';
import { setLocation } from '@/test-utils/location';
import { useWorkspaceSelection } from '@/hooks/useWorkspaceSelection';

const mockNavigate = jest.fn();
const mockInvalidateQueries = jest.fn();
const mockConnect = jest.fn();
const mockRetryConnection = jest.fn();
const mockRestartAutoConnect = jest.fn();
const mockCreateConversation = jest.fn();
const mockCreateVoiceConversation = jest.fn();
const mockWaitForConversationCreation = jest.fn();
const mockGetChatConfig = jest.fn();
let mockChosenFolder = '';
const mockSendFailure = jest.fn();
const mockFilesUploaded = jest.fn();
const mockFetch = jest.fn();
const mockIsDemoMode = jest.fn(() => false);
const mockIsTauriEnvironment = jest.fn(() => false);
const mockInvokeTauri = jest.fn();
const mockUseTauriServerStatus = jest.fn(() => ({
  isLoading: false,
  managesLocalServer: false as boolean | null,
  serverStatus: null as { port: number } | null,
}));
const isConnected$ = observable(true);
const isAutoConnecting$ = observable(false);
const compatibilityWarning$ = observable<null | {
  kind: 'server_older' | 'api_major_mismatch';
  serverApiVersion: number;
  serverContractRevision: number;
  clientApiVersion: number;
  minimumContractRevision: number;
}>(null);
const lastConnectionResult$ = observable<null | {
  ok: false;
  url: string;
  reason: 'network' | 'http_error' | 'parse_error' | 'timeout' | 'cors';
  message: string;
  blocker?: 'insecure_content' | 'cross_origin';
  status?: number;
}>(null);
const signInEnded$ = observable(false);
let mockBaseUrl = 'http://localhost:5700';
// Controls whether isLikelyChromeCorsPna() classifies the last probe URL as PNA.
const mockIsLikelyChromeCorsPna = jest.fn().mockReturnValue(false);

jest.mock('@/utils/api', () => ({
  isLikelyChromeCorsPna: (...args: unknown[]) => mockIsLikelyChromeCorsPna(...args),
}));

// jsdom does not implement navigation, so observe the demo CTA through the
// navigateTo seam instead of window.location.href.
const mockNavigateTo = jest.fn();
jest.mock('@/utils/navigation', () => ({
  navigateTo: (href: string) => mockNavigateTo(href),
}));

jest.mock('@/utils/connectionConfig', () => ({
  isDemoMode: () => mockIsDemoMode(),
}));

jest.mock('@/utils/tauri', () => ({
  isTauriEnvironment: () => mockIsTauriEnvironment(),
  invokeTauri: (...args: unknown[]) => mockInvokeTauri(...args),
}));

jest.mock('@/hooks/useTauriServerStatus', () => ({
  useTauriServerStatus: () => mockUseTauriServerStatus(),
}));

jest.mock('react-router-dom', () => {
  const actual = jest.requireActual('react-router-dom');
  return {
    ...actual,
    useNavigate: () => mockNavigate,
  };
});

jest.mock('@/contexts/ApiContext', () => {
  return {
    useApi: () => ({
      api: {
        createConversationWithPlaceholder: mockCreateConversation,
        createConversation: mockCreateVoiceConversation,
        waitForConversationCreation: mockWaitForConversationCreation,
        getChatConfig: mockGetChatConfig,
        authHeader: null,
        lastConnectionResult$,
        compatibilityWarning$,
        signInEnded$,
      },
      isConnected$,
      isAutoConnecting$,
      connect: mockConnect,
      retryConnection: mockRetryConnection,
      restartAutoConnect: mockRestartAutoConnect,
      connectionConfig: { baseUrl: mockBaseUrl },
      switchServer: jest.fn(),
    }),
  };
});

// WelcomeView renders from the tri-state connection status. The grace period
// for un-probed clients is covered in hooks/__tests__/useConnectionStatus; here
// "not connected and nothing in flight" counts as disconnected so each test can
// drive the banner directly from the observables above.
jest.mock('@/hooks/useConnectionStatus', () => {
  const actual = jest.requireActual('@/hooks/useConnectionStatus');
  const { use$ } = jest.requireActual('@legendapp/state/react');
  return {
    ...actual,
    useConnectionStatus: () => {
      const ctx = jest.requireMock('@/contexts/ApiContext').useApi();
      return actual.deriveConnectionStatus({
        isConnected: use$(ctx.isConnected$),
        // Mirror the real hook: the auto-connect loop is not an explicit attempt.
        isAttempting: false,
        isAutoConnecting: use$(ctx.isAutoConnecting$),
        lastResult: use$(ctx.api.lastConnectionResult$),
        graceExpired: true,
      });
    },
  };
});

jest.mock('@tanstack/react-query', () => ({
  useQueryClient: () => ({
    invalidateQueries: mockInvalidateQueries,
  }),
}));

jest.mock('@/stores/servers', () => {
  const { observable } = jest.requireActual('@legendapp/state');
  return {
    serverRegistry$: observable({
      servers: [{ id: 'default', name: 'Default' }],
      activeServerId: 'default',
    }),
    getConnectedServers: () => [{ id: 'default', name: 'Default' }],
  };
});

jest.mock('../ChatInput', () => ({
  ChatInput: ({
    onSend,
    onStartVoice,
  }: {
    onSend: (message: string, options: unknown) => Promise<void>;
    onStartVoice: (options: unknown) => Promise<string>;
  }) => (
    <div data-testid="chat-input">
      <button onClick={() => void onStartVoice({ workspace: '.' })}>Voice in a new folder</button>
      <button onClick={() => void onStartVoice({ workspace: '/home/me/proj' })}>
        Voice in the project
      </button>
      <button onClick={() => void onStartVoice({ workspace: mockChosenFolder })}>
        Voice in the chosen folder
      </button>
      <button onClick={() => void onSend('hello', { workspace: mockChosenFolder })}>
        Send in the chosen folder
      </button>
      <button onClick={() => void onSend('text draft', {}).catch(mockSendFailure)}>
        Send text fixture
      </button>
      <button
        onClick={() =>
          void onSend('attachment draft', {
            pendingFiles: [new File(['attachment'], 'welcome.txt')],
            onFilesUploaded: mockFilesUploaded,
          }).catch(mockSendFailure)
        }
      >
        Send attachment fixture
      </button>
    </div>
  ),
}));

jest.mock('../ExamplesSection', () => ({
  ExamplesSection: () => <div data-testid="examples-section" />,
}));

describe('WelcomeView', () => {
  // Returning users (who have completed the setup wizard) see the efficient
  // raw install/settings path; first-time users get the guided "Get started" CTA.
  const seedReturningUser = () => {
    localStorage.setItem('gptme-settings', JSON.stringify({ hasCompletedSetup: true }));
  };

  beforeEach(() => {
    // Default to a first-time user (no stored settings → hasCompletedSetup=false).
    localStorage.clear();
    setLocation('http://localhost/');
    isConnected$.set(true);
    isAutoConnecting$.set(false);
    lastConnectionResult$.set(null);
    signInEnded$.set(false);
    compatibilityWarning$.set(null);
    mockBaseUrl = 'http://localhost:5700';
    serverRegistry$.servers.set([{ id: 'default', name: 'Default' }] as never);
    setupWizard$.step.set('welcome');
    setupWizard$.open.set(false);
    setupWizard$.providerStatusVersion.set(0);
    settingsModal$.set({ open: false, category: 'appearance' });
    mockConnect.mockReset();
    mockRetryConnection.mockReset().mockResolvedValue(undefined);
    mockRestartAutoConnect.mockReset().mockResolvedValue(undefined);
    mockCreateConversation.mockReset();
    mockWaitForConversationCreation.mockReset().mockResolvedValue(undefined);
    mockGetChatConfig.mockReset();
    mockSendFailure.mockReset();
    mockFilesUploaded.mockReset();
    mockNavigate.mockClear();
    mockInvalidateQueries.mockClear();
    mockFetch.mockReset();
    mockIsDemoMode.mockReturnValue(false);
    mockIsLikelyChromeCorsPna.mockReturnValue(false);
    mockIsTauriEnvironment.mockReturnValue(false);
    mockInvokeTauri.mockReset();
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: false,
      managesLocalServer: false,
      serverStatus: null,
    });
    mockFetch.mockImplementation(() => new Promise(() => {}));
    Object.defineProperty(window, 'fetch', {
      writable: true,
      value: mockFetch,
    });
  });

  it('lets the host replace help for the default local preset', () => {
    seedReturningUser();
    setLocation('https://managed.example.test/chat');
    isConnected$.set(false);
    render(
      <EmbeddedContextProvider hideLocalConnectionHelp>
        <SettingsProvider>
          <WelcomeView />
        </SettingsProvider>
      </EmbeddedContextProvider>
    );

    expect(screen.queryByText('No gptme server connected')).not.toBeInTheDocument();
    expect(screen.queryByText('Retry connection')).not.toBeInTheDocument();
    expect(mockFetch).not.toHaveBeenCalled();
  });

  it('keeps connection help for a configured server in an embedded host', () => {
    mockBaseUrl = 'https://remote.example.test';
    isConnected$.set(false);
    render(
      <EmbeddedContextProvider hideLocalConnectionHelp>
        <SettingsProvider>
          <WelcomeView />
        </SettingsProvider>
      </EmbeddedContextProvider>
    );

    expect(screen.getByText(/Cannot reach/i)).toBeInTheDocument();
  });

  it('navigates immediately but refreshes the sidebar only after server creation, even after unmount', async () => {
    let finishCreation!: () => void;
    mockCreateConversation.mockResolvedValue('new-placeholder');
    mockWaitForConversationCreation.mockReturnValue(
      new Promise<void>((resolve) => {
        finishCreation = resolve;
      })
    );
    const { unmount } = render(
      <SettingsProvider>
        <WelcomeView />
      </SettingsProvider>
    );
    fireEvent.click(screen.getByRole('button', { name: 'Send text fixture' }));
    await waitFor(() =>
      expect(mockNavigate).toHaveBeenCalledWith(expect.stringContaining('new-placeholder'))
    );
    expect(mockWaitForConversationCreation).toHaveBeenCalledWith('new-placeholder');
    expect(mockInvalidateQueries).not.toHaveBeenCalled();
    unmount();
    // A later server switch must not redirect this refresh to another server.
    mockBaseUrl = 'http://other-server:5700';
    await act(async () => {
      finishCreation();
    });
    expect(mockInvalidateQueries).toHaveBeenCalledTimes(1);
    expect(mockInvalidateQueries).toHaveBeenCalledWith({
      queryKey: ['conversations', 'http://localhost:5700'],
    });
  });

  it('does not refresh the sidebar when background server creation fails', async () => {
    const failure = new Error('Server creation failed');
    mockCreateConversation.mockResolvedValue('failed-placeholder');
    mockWaitForConversationCreation.mockRejectedValue(failure);
    render(
      <SettingsProvider>
        <WelcomeView />
      </SettingsProvider>
    );
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Send text fixture' }));
    });
    expect(mockSendFailure).toHaveBeenCalledWith(failure);
    expect(mockInvalidateQueries).not.toHaveBeenCalled();
  });

  it.each([
    ['Voice in a new folder', undefined],
    ['Voice in the project', '/home/me/proj'],
  ])('starts a voice chat in the folder the composer names: %s', async (button, workspace) => {
    mockCreateVoiceConversation.mockReset().mockResolvedValue({});
    render(
      <SettingsProvider>
        <WelcomeView />
      </SettingsProvider>
    );
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: button }));
    });
    expect(mockCreateVoiceConversation.mock.calls[0][2].chat.workspace).toBe(workspace);
  });

  describe('the folder that filters the chat list', () => {
    const resolved = '/home/me/Documents/bills';
    // As the server answers: `chat.workspace` is shortened, the list has `workspace_path`.
    const config = { chat: { workspace: '~/Documents/bills' }, workspace_path: resolved };

    const start = async (folder: string, button = 'Send in the chosen folder') => {
      mockChosenFolder = folder;
      mockCreateConversation.mockResolvedValue('in-folder');
      mockCreateVoiceConversation.mockReset().mockResolvedValue({});
      const { result } = renderHook(() => useWorkspaceSelection());
      act(() => result.current.setWorkspace(folder));
      render(
        <SettingsProvider>
          <WelcomeView />
        </SettingsProvider>
      );
      await act(async () => {
        fireEvent.click(screen.getByRole('button', { name: button }));
      });
      return result;
    };

    it.each([
      ['typed with ~', '~/Documents/bills', 'Send in the chosen folder'],
      ['chosen through a symlink', '/home/me/link', 'Send in the chosen folder'],
      ['typed with ~, for a voice chat', '~/Documents/bills', 'Voice in the chosen folder'],
    ])("becomes the server's path when it was %s", async (_, folder, button) => {
      mockGetChatConfig.mockResolvedValue(config);
      const selection = await start(folder, button);
      expect(selection.current.workspace).toBe(resolved);
    });

    it('stays when another one was chosen before the server answered', async () => {
      let answer!: (value: typeof config) => void;
      mockGetChatConfig.mockReturnValue(new Promise((resolve) => (answer = resolve)));
      const selection = await start('~/Documents/bills');
      act(() => selection.current.setWorkspace('/home/me/other'));
      await act(async () => answer(config));
      expect(selection.current.workspace).toBe('/home/me/other');
    });

    it('waits for the refreshed list, which still has the new chat under the typed path', async () => {
      let refreshed!: () => void;
      mockInvalidateQueries.mockReturnValueOnce(new Promise<void>((done) => (refreshed = done)));
      mockGetChatConfig.mockResolvedValue(config);
      const selection = await start('~/Documents/bills');
      expect(selection.current.workspace).toBe('~/Documents/bills');
      await act(async () => refreshed());
      expect(selection.current.workspace).toBe(resolved);
    });

    it('stays @log, which gives every chat a folder of its own', async () => {
      mockGetChatConfig.mockResolvedValue({
        ...config,
        workspace_path: '/logs/in-folder/workspace',
      });
      const selection = await start('@log');
      expect(selection.current.workspace).toBe('@log');
    });

    it('stays when the server does not say its path', async () => {
      mockGetChatConfig.mockRejectedValue(new Error('offline'));
      const selection = await start('~/Documents/bills');
      expect(selection.current.workspace).toBe('~/Documents/bills');
      expect(mockInvalidateQueries).toHaveBeenCalled();
    });
  });

  it('propagates attachment failure without navigating and forwards the upload handoff', async () => {
    const failure = new Error('Upload rejected');
    mockCreateConversation.mockRejectedValueOnce(failure).mockResolvedValueOnce('upload-success');
    render(
      <SettingsProvider>
        <WelcomeView />
      </SettingsProvider>
    );
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Send attachment fixture' }));
    });
    expect(mockSendFailure).toHaveBeenCalledWith(failure);
    expect(mockNavigate).not.toHaveBeenCalled();
    expect(mockCreateConversation).toHaveBeenCalledWith(
      'attachment draft',
      expect.objectContaining({
        onFilesUploaded: expect.any(Function),
        pendingFiles: [expect.any(File)],
      })
    );
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Send attachment fixture' }));
    });
    expect(mockNavigate).toHaveBeenCalledWith(expect.stringContaining('upload-success'));
  });

  it('does not navigate after an attachment submission outlives the welcome view', async () => {
    let finish!: (id: string) => void;
    mockCreateConversation.mockReturnValue(
      new Promise<string>((resolve) => {
        finish = resolve;
      })
    );
    const { unmount } = render(
      <SettingsProvider>
        <WelcomeView />
      </SettingsProvider>
    );
    fireEvent.click(screen.getByRole('button', { name: 'Send attachment fixture' }));
    unmount();
    await act(async () => {
      finish('abandoned-upload');
    });
    expect(mockNavigate).not.toHaveBeenCalled();
    expect(mockInvalidateQueries).toHaveBeenCalled();
  });

  it('ignores a completed attachment submission after the active server changes', async () => {
    let finish!: (id: string) => void;
    mockCreateConversation.mockReturnValue(
      new Promise<string>((resolve) => {
        finish = resolve;
      })
    );
    const { rerender } = render(
      <SettingsProvider>
        <WelcomeView />
      </SettingsProvider>
    );
    fireEvent.click(screen.getByRole('button', { name: 'Send attachment fixture' }));
    const options = mockCreateConversation.mock.calls[0][1];
    mockBaseUrl = 'http://other-server:5700';
    rerender(
      <SettingsProvider>
        <WelcomeView />
      </SettingsProvider>
    );
    await act(async () => {
      options.onFilesUploaded();
      finish('server-a-upload');
    });
    expect(mockFilesUploaded).not.toHaveBeenCalled();
    expect(mockNavigate).not.toHaveBeenCalled();
  });

  it('does not show first-run setup CTA or probe localhost in demo mode', () => {
    setLocation('https://chat.gptme.org/?demo=1');
    isConnected$.set(false);
    mockIsDemoMode.mockReturnValue(true);

    render(
      <SettingsProvider>
        <WelcomeView />
      </SettingsProvider>
    );

    expect(screen.queryByRole('button', { name: /get started/i })).not.toBeInTheDocument();
    expect(screen.queryByText(/The setup guide walks you through/i)).not.toBeInTheDocument();
    expect(mockFetch).not.toHaveBeenCalled();
  });

  it('renders the refreshed new chat copy and quick suggestions', () => {
    render(
      <SettingsProvider>
        <WelcomeView />
      </SettingsProvider>
    );

    expect(screen.getByRole('heading', { name: 'What are you working on?' })).toBeInTheDocument();
    expect(
      screen.getByText(/Start with a real task, question, or rough idea\./)
    ).toBeInTheDocument();
    expect(screen.getByText('Try one of these')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Write a Python script' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Show history' })).toBeInTheDocument();
    expect(screen.queryByText('How can I help you today?')).not.toBeInTheDocument();
  });

  it('shows an actionable disconnected-state banner when no server is connected', () => {
    seedReturningUser();
    isConnected$.set(false);

    render(
      <SettingsProvider>
        <WelcomeView />
      </SettingsProvider>
    );

    expect(screen.getByText('No gptme server connected')).toBeInTheDocument();
    expect(
      screen.getByText(/Start a local gptme server or point the app at another server/i)
    ).toBeInTheDocument();
    // Brand-new users need the install step before the server command (#2479)
    expect(screen.getByText("pipx install --force 'gptme[server]'")).toBeInTheDocument();
    expect(
      screen.getByText(/New to gptme\? Install it, then start a server:/i)
    ).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /retry connection/i })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /copy start command/i })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /server settings/i })).toBeInTheDocument();
    // Cloud alternative completes the two-path onboarding story (#2485)
    expect(screen.getByRole('button', { name: /use gptme\.ai/i })).toBeInTheDocument();
    // Setup-guide link points at the canonical server/CORS docs (#2479, #2478)
    expect(screen.getByRole('link', { name: /server setup guide/i })).toHaveAttribute(
      'href',
      'https://gptme.org/docs/server.html'
    );
  });

  it('opens the setup wizard at the cloud step from the disconnected banner', async () => {
    seedReturningUser();
    isConnected$.set(false);

    render(
      <SettingsProvider>
        <WelcomeView />
      </SettingsProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: /use gptme\.ai/i }));

    await waitFor(() => {
      expect(setupWizard$.get()).toMatchObject({ open: true, step: 'cloud' });
    });
  });

  it('shows a guided "Get started" CTA for first-time users on the default local server', () => {
    // No seeded settings → first-time user (hasCompletedSetup=false).
    isConnected$.set(false);

    render(
      <SettingsProvider>
        <WelcomeView />
      </SettingsProvider>
    );

    expect(screen.getByText('No gptme server connected')).toBeInTheDocument();
    // Guided path: a "Get started" CTA and a wizard-oriented intro line
    expect(screen.getByRole('button', { name: /get started/i })).toBeInTheDocument();
    expect(screen.getByText(/The setup guide walks you through/i)).toBeInTheDocument();
    // Returning-user clutter is hidden for first-timers
    expect(screen.queryByText("pipx install --force 'gptme[server]'")).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /copy start command/i })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /server settings/i })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /use gptme\.ai/i })).not.toBeInTheDocument();
    // Retry connection stays available regardless of onboarding state
    expect(screen.getByRole('button', { name: /retry connection/i })).toBeInTheDocument();
    expect(
      screen.queryByText(/appears to be running, but it is not allowing requests from/i)
    ).not.toBeInTheDocument();
    expect(mockFetch).not.toHaveBeenCalled();
  });

  it('does not probe loopback for first-time visitors on a hosted origin (regression guard)', () => {
    // First-time user (no seedReturningUser) on a hosted origin where the probe
    // would normally fire — only the `isFirstVisit` guard prevents it.
    setLocation('https://chat.gptme.org/');
    isConnected$.set(false);

    render(
      <SettingsProvider>
        <WelcomeView />
      </SettingsProvider>
    );

    // The probe must not fire — the isFirstVisit guard prevents it.
    expect(mockFetch).not.toHaveBeenCalled();
  });

  it('detects a reachable hosted loopback server and shows CORS setup guidance before retry', async () => {
    seedReturningUser();
    setLocation('https://chat.gptme.org/');
    isConnected$.set(false);
    // Simulate: CORS fetch blocked (server running, no --cors-origin), no-cors probe succeeds.
    mockFetch.mockRejectedValueOnce(new TypeError('Failed to fetch')).mockResolvedValueOnce({});

    render(
      <SettingsProvider>
        <WelcomeView />
      </SettingsProvider>
    );

    expect(
      await screen.findByText(/appears to be running, but it is not allowing requests from/i)
    ).toBeInTheDocument();
    expect(screen.getByText('Local gptme server needs browser access')).toBeInTheDocument();
    expect(
      screen.getByText(/gptme-server --cors-origin='https:\/\/chat\.gptme\.org'/i)
    ).toBeInTheDocument();
    expect(screen.queryByText(/Install it, then start a server/i)).not.toBeInTheDocument();
    // First call: CORS probe (no mode: no-cors).
    expect(mockFetch).toHaveBeenNthCalledWith(
      1,
      'http://localhost:5700/api/v2',
      expect.objectContaining({ cache: 'no-store' })
    );
    // Second call: no-cors probe confirms server is running but CORS is blocking.
    expect(mockFetch).toHaveBeenNthCalledWith(
      2,
      'http://localhost:5700/api/v2',
      expect.objectContaining({
        mode: 'no-cors',
        cache: 'no-store',
        targetAddressSpace: 'loopback',
      })
    );
  });

  it('auto-connects when probe confirms CORS is already configured on the loopback server', async () => {
    seedReturningUser();
    setLocation('https://chat.gptme.org/');
    isConnected$.set(false);
    // Simulate: CORS fetch succeeds (server has --cors-origin already set).
    mockFetch.mockResolvedValueOnce({});

    render(
      <SettingsProvider>
        <WelcomeView />
      </SettingsProvider>
    );

    // connect() should be called automatically once the CORS probe resolves.
    await waitFor(() => expect(mockConnect).toHaveBeenCalled());
    // The CORS hint must NOT appear — the server is already configured correctly.
    expect(
      screen.queryByText(/appears to be running, but it is not allowing requests from/i)
    ).not.toBeInTheDocument();
  });

  it('opens the setup wizard at the welcome step from the first-visit "Get started" CTA', async () => {
    isConnected$.set(false);

    render(
      <SettingsProvider>
        <WelcomeView />
      </SettingsProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: /get started/i }));

    await waitFor(() => {
      expect(setupWizard$.get()).toMatchObject({ open: true, step: 'welcome' });
    });
  });

  it('keeps a "Run setup" CTA for returning users so onboarding stays reachable after skip', async () => {
    // Skipping the wizard sets hasCompletedSetup=true; the wizard must remain
    // reachable from the disconnected banner (regression: skip left no way back).
    seedReturningUser();
    isConnected$.set(false);

    render(
      <SettingsProvider>
        <WelcomeView />
      </SettingsProvider>
    );

    expect(screen.queryByRole('button', { name: /get started/i })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /run setup/i }));

    await waitFor(() => {
      expect(setupWizard$.get()).toMatchObject({ open: true, step: 'welcome' });
    });
  });

  it('shows the wizard CTA on remote-only Tauri (mobile) builds', () => {
    // Mobile Tauri builds don't manage a local server; the wizard is the primary
    // way to configure a server URL, so the CTA must not be hidden there.
    mockIsTauriEnvironment.mockReturnValue(true);
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: false,
      managesLocalServer: false,
      serverStatus: null,
    });
    isConnected$.set(false);

    render(
      <SettingsProvider>
        <WelcomeView />
      </SettingsProvider>
    );

    expect(screen.getByRole('button', { name: /get started/i })).toBeInTheDocument();
  });

  it('does not ask remote-only Tauri (mobile) users to start a local server', () => {
    mockIsTauriEnvironment.mockReturnValue(true);
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: false,
      managesLocalServer: false,
      serverStatus: null,
    });
    isConnected$.set(false);

    render(
      <SettingsProvider>
        <WelcomeView />
      </SettingsProvider>
    );

    expect(screen.getByText(/cannot run a gptme server itself/i)).toHaveTextContent(
      'Use "Get started"'
    );
    expect(screen.getByRole('button', { name: 'Get started' })).toBeInTheDocument();
    expect(screen.queryByText(/start a local gptme server/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/installing a local server/i)).not.toBeInTheDocument();
  });

  it('shows the mobile app no command to run when the local address is refused as CORS', () => {
    mockIsTauriEnvironment.mockReturnValue(true);
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: false,
      managesLocalServer: false,
      serverStatus: null,
    });
    isConnected$.set(false);
    lastConnectionResult$.set({
      ok: false,
      url: 'http://127.0.0.1:5700/api/v2',
      reason: 'cors',
      message: 'CORS error',
    });

    render(
      <SettingsProvider>
        <WelcomeView />
      </SettingsProvider>
    );

    expect(screen.getByText('No gptme server connected')).toBeInTheDocument();
    expect(screen.getByText(/cannot run a gptme server itself/i)).toBeInTheDocument();
    expect(document.body.textContent).not.toContain('--cors-origin');
  });

  it('gives no server advice in the app until it knows whether it runs a server', () => {
    mockIsTauriEnvironment.mockReturnValue(true);
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: true,
      managesLocalServer: null,
      serverStatus: null,
    });
    isConnected$.set(false);

    render(
      <SettingsProvider>
        <WelcomeView />
      </SettingsProvider>
    );

    expect(screen.queryByText(/No gptme server connected/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/start a local gptme server/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/installing a local server/i)).not.toBeInTheDocument();
  });

  it('does not say a key was refused when no key is stored', () => {
    mockBaseUrl = 'http://my-server.example.com:5700';
    isConnected$.set(false);
    lastConnectionResult$.set({
      ok: false,
      url: 'http://my-server.example.com:5700/api/v2/conversations',
      reason: 'http_error',
      status: 401,
      message: 'Server is running but requires a bearer token.',
    });

    render(
      <SettingsProvider>
        <WelcomeView />
      </SettingsProvider>
    );

    expect(screen.queryByText(/no longer accepts this device/i)).not.toBeInTheDocument();
    expect(screen.getByText(/Cannot reach/i)).toBeInTheDocument();
  });

  it('says the server refused the key when it answered with 401', () => {
    mockBaseUrl = 'http://my-server.example.com:5700';
    serverRegistry$.servers.set([
      { id: 'default', name: 'Default', authToken: 'old-key' },
    ] as never);
    isConnected$.set(false);
    lastConnectionResult$.set({
      ok: false,
      url: 'http://my-server.example.com:5700/api/v2/conversations',
      reason: 'http_error',
      status: 401,
      message: 'Server is running but requires a bearer token.',
    });

    render(
      <SettingsProvider>
        <WelcomeView />
      </SettingsProvider>
    );

    expect(screen.queryByText(/Cannot reach/i)).not.toBeInTheDocument();
    expect(screen.getByText(/no longer accepts this device/i)).toBeInTheDocument();
    // The page has no code field, so the advice must lead to the link the command prints.
    expect(screen.getByText(/gptme-server pair" and open the link/i)).toBeInTheDocument();
  });

  it('shows docs link (but not install step) when a non-default server is disconnected', () => {
    mockBaseUrl = 'http://my-server.example.com:5700';
    isConnected$.set(false);

    render(
      <SettingsProvider>
        <WelcomeView />
      </SettingsProvider>
    );

    // Non-default path: different title and description
    expect(screen.getByText(/Cannot reach/i)).toBeInTheDocument();
    expect(screen.getByText(/Check the server URL and auth token/i)).toBeInTheDocument();
    // Install step is only for new users on the default local server
    expect(screen.queryByText("pipx install --force 'gptme[server]'")).not.toBeInTheDocument();
    expect(screen.queryByText(/New to gptme\?/i)).not.toBeInTheDocument();
    // Cloud CTA is local-server-only; a custom server user already chose their path
    expect(screen.queryByRole('button', { name: /use gptme\.ai/i })).not.toBeInTheDocument();
    // Docs link is always shown for any disconnected state (CORS/auth help applies too)
    expect(screen.getByRole('link', { name: /server setup guide/i })).toHaveAttribute(
      'href',
      'https://gptme.org/docs/server.html'
    );
  });

  it('hides the disconnected banner while auto-connect is still in progress', () => {
    // Loading /chat directly kicks off an auto-connect that takes ~1s. Rendering
    // "Cannot reach ..." during that window contradicts the server dropdown,
    // which reports "Auto-connecting..." at the same moment.
    mockBaseUrl = 'http://my-server.example.com:5700';
    isConnected$.set(false);
    isAutoConnecting$.set(true);

    render(
      <SettingsProvider>
        <WelcomeView />
      </SettingsProvider>
    );

    expect(screen.queryByText(/Cannot reach/i)).not.toBeInTheDocument();
  });

  it('shows the disconnected banner once auto-connect finishes without connecting', async () => {
    // Mount during the in-flight window, then flip the observable so the
    // banner appears via the live true→false transition — not a pre-settled
    // render that would still pass if WelcomeView stopped reacting.
    mockBaseUrl = 'http://my-server.example.com:5700';
    isConnected$.set(false);
    isAutoConnecting$.set(true);

    render(
      <SettingsProvider>
        <WelcomeView />
      </SettingsProvider>
    );

    expect(screen.queryByText(/Cannot reach/i)).not.toBeInTheDocument();

    act(() => {
      isAutoConnecting$.set(false);
    });

    expect(await screen.findByText(/Cannot reach/i)).toBeInTheDocument();
  });

  it('shows guidance and a retry that keeps auto-connect once a probe fails mid-retry', async () => {
    // The auto-connect loop can retry for minutes against a server that is not
    // running. Once a probe has failed (and the grace period is over) the user
    // gets the guidance and a retry button, and that retry must not cancel the
    // loop: it goes through retryConnection(), not connect().
    mockBaseUrl = 'http://my-server.example.com:5700';
    isConnected$.set(false);
    isAutoConnecting$.set(true);
    lastConnectionResult$.set({
      ok: false,
      url: 'http://my-server.example.com:5700',
      reason: 'network',
      message: 'Failed to fetch',
    });

    render(
      <SettingsProvider>
        <WelcomeView />
      </SettingsProvider>
    );

    expect(await screen.findByText(/Cannot reach/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /retry connection/i }));

    await waitFor(() => expect(mockRetryConnection).toHaveBeenCalledTimes(1));
    expect(mockConnect).not.toHaveBeenCalled();
  });

  // Status alerts appear after first paint; anything rendered after them moves.
  it.each([
    ['disconnected', false, 'No gptme server connected'],
    ['provider-required', true, 'Provider setup required'],
  ])('renders the %s alert below the composer', async (_name, connected, title) => {
    isConnected$.set(connected);
    mockFetch.mockResolvedValue({
      ok: true,
      json: async () => ({ provider_configured: false }),
    });

    render(
      <SettingsProvider>
        <WelcomeView />
      </SettingsProvider>
    );

    const alertTitle = await screen.findByText(title);
    expect(
      screen.getByTestId('chat-input').compareDocumentPosition(alertTitle) &
        Node.DOCUMENT_POSITION_FOLLOWING
    ).toBeTruthy();
    // jsdom has no layout, so guard the top anchor by class: a vertically
    // centred card would move the composer again when the alert appears.
    expect(screen.getByTestId('chat-input').closest('.mb-auto')).not.toBeNull();
    expect(screen.getByTestId('chat-input').closest('.my-auto')).toBeNull();
  });

  it('shows a finish-setup banner when the server has no provider configured', async () => {
    let resolveFetch:
      | ((value: { ok: boolean; json: () => Promise<{ provider_configured: boolean }> }) => void)
      | null = null;
    mockFetch.mockImplementation(
      () =>
        new Promise((resolve) => {
          resolveFetch = resolve;
        })
    );

    render(
      <SettingsProvider>
        <WelcomeView />
      </SettingsProvider>
    );

    await act(async () => {
      resolveFetch?.({
        ok: true,
        json: async () => ({ provider_configured: false }),
      });
      await Promise.resolve();
    });

    expect(await screen.findByText('Provider setup required')).toBeInTheDocument();
    expect(
      screen.getByText(/it does not have an LLM provider configured yet/i)
    ).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /finish setup/i }));

    await waitFor(() => {
      expect(setupWizard$.get()).toMatchObject({ open: true, step: 'provider' });
    });
  });

  it('opens server settings from the provider-required banner', async () => {
    mockFetch.mockResolvedValue({
      ok: true,
      json: async () => ({ provider_configured: false }),
    });

    render(
      <SettingsProvider>
        <WelcomeView />
      </SettingsProvider>
    );

    expect(await screen.findByText('Provider setup required')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /server settings/i }));

    await waitFor(() => {
      expect(settingsModal$.get()).toMatchObject({ open: true, category: 'servers' });
    });
  });

  it('rechecks provider status after setup completion', async () => {
    mockFetch
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({ provider_configured: false }),
      })
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({ provider_configured: true }),
      });

    render(
      <SettingsProvider>
        <WelcomeView />
      </SettingsProvider>
    );

    expect(await screen.findByText('Provider setup required')).toBeInTheDocument();

    act(() => {
      setupWizard$.providerStatusVersion.set(1);
    });

    await waitFor(() => {
      expect(screen.queryByText('Provider setup required')).not.toBeInTheDocument();
    });
  });

  it('warns without disconnecting when the server contract is older', () => {
    compatibilityWarning$.set({
      kind: 'server_older',
      serverApiVersion: 2,
      serverContractRevision: 0,
      clientApiVersion: 2,
      minimumContractRevision: 1,
    });

    render(
      <SettingsProvider>
        <WelcomeView />
      </SettingsProvider>
    );

    expect(screen.getByText('Server update recommended')).toBeInTheDocument();
    expect(
      screen.getByText(/server uses contract revision 0.*needs revision 1/i)
    ).toBeInTheDocument();
    expect(screen.getByText(/some features may be unavailable/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Update server' })).toBeInTheDocument();
  });

  it('warns without disconnecting when the API major differs', () => {
    compatibilityWarning$.set({
      kind: 'api_major_mismatch',
      serverApiVersion: 3,
      serverContractRevision: 1,
      clientApiVersion: 2,
      minimumContractRevision: 1,
    });

    render(
      <SettingsProvider>
        <WelcomeView />
      </SettingsProvider>
    );

    expect(screen.getByText('Server compatibility warning')).toBeInTheDocument();
    expect(screen.getByText(/server uses API v3.*web UI expects API v2/i)).toBeInTheDocument();
  });

  it('shows "server not running" guidance for a network/refused error on the default local server', () => {
    seedReturningUser();
    isConnected$.set(false);
    lastConnectionResult$.set({
      ok: false,
      url: 'http://localhost:5700/api/v2',
      reason: 'network',
      message: 'Could not reach server (connection refused or no DNS)',
    });

    render(
      <SettingsProvider>
        <WelcomeView />
      </SettingsProvider>
    );

    expect(screen.getByText(/The gptme server is not running/i)).toBeInTheDocument();
    expect(
      screen.queryByText(/Start a local gptme server or point the app/i)
    ).not.toBeInTheDocument();
  });

  it('shows "connection refused" guidance for a network error on a custom server', () => {
    mockBaseUrl = 'http://my-server.example.com:5700';
    isConnected$.set(false);
    lastConnectionResult$.set({
      ok: false,
      url: 'http://my-server.example.com:5700/api/v2',
      reason: 'network',
      message: 'Could not reach server',
    });

    render(
      <SettingsProvider>
        <WelcomeView />
      </SettingsProvider>
    );

    expect(screen.getByText(/Connection refused/i)).toBeInTheDocument();
    expect(screen.queryByText(/Check the server URL and auth token/i)).not.toBeInTheDocument();
  });

  it('offers to sign in, not to retry, when the gptme.ai sign-in has ended', () => {
    mockBaseUrl = 'https://fleet.gptme.ai/api/v1/instances/i1';
    isConnected$.set(false);
    signInEnded$.set(true);
    lastConnectionResult$.set({
      ok: false,
      url: `${mockBaseUrl}/api/v2`,
      reason: 'http_error',
      message: 'Your gptme.ai sign-in has ended.',
    });

    render(
      <SettingsProvider>
        <WelcomeView />
      </SettingsProvider>
    );

    expect(screen.getByRole('button', { name: 'Sign in' })).toBeInTheDocument();
    expect(screen.getByText(/sign-in has ended. Sign in again to go on\./)).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Retry connection/ })).not.toBeInTheDocument();
  });

  it('offers sign-in after a request revokes a pass while the API still appears connected', () => {
    mockBaseUrl = 'https://fleet.gptme.ai/api/v1/instances/i1';
    render(
      <SettingsProvider>
        <WelcomeView />
      </SettingsProvider>
    );
    // fetchJson's token_revoked response sets this without changing isConnected$.
    act(() => signInEnded$.set(true));
    expect(isConnected$.get()).toBe(true);
    expect(screen.getByRole('button', { name: 'Sign in' })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Retry connection/ })).not.toBeInTheDocument();
  });

  it('shows CORS guidance and the cors-origin command for a cors error on a custom server', () => {
    mockBaseUrl = 'http://my-server.example.com:5700';
    isConnected$.set(false);
    lastConnectionResult$.set({
      ok: false,
      url: 'http://my-server.example.com:5700/api/v2',
      reason: 'cors',
      message: 'CORS error',
    });

    render(
      <SettingsProvider>
        <WelcomeView />
      </SettingsProvider>
    );

    expect(screen.getByText(/rejected cross-origin requests/i)).toBeInTheDocument();
    // The serverCommand code block contains the full gptme-server invocation
    expect(screen.getByText(/gptme-server --cors-origin/i)).toBeInTheDocument();
  });

  it('says a proxy may answer for a stopped server when something refused cross-origin', () => {
    mockBaseUrl = 'https://gptme.example.com';
    isConnected$.set(false);
    lastConnectionResult$.set({
      ok: false,
      url: 'https://gptme.example.com/api/v2',
      reason: 'cors',
      blocker: 'cross_origin',
      message:
        'Something answers at https://gptme.example.com; if it is a proxy, check gptme-server.',
    });

    render(
      <SettingsProvider>
        <WelcomeView />
      </SettingsProvider>
    );

    expect(screen.getByText(/if it is a proxy, check gptme-server/i)).toBeInTheDocument();
    expect(screen.queryByText(/rejected cross-origin requests/i)).not.toBeInTheDocument();
    // The command stays: it is the fix when gptme-server itself answered.
    expect(screen.getByText(/gptme-server --cors-origin/i)).toBeInTheDocument();
  });

  it('shows PNA guidance when Chrome Local Network Access blocks the connection', () => {
    mockIsLikelyChromeCorsPna.mockReturnValue(true);
    isConnected$.set(false);
    lastConnectionResult$.set({
      ok: false,
      url: 'http://localhost:5700/api/v2',
      reason: 'cors',
      message: 'CORS error',
    });

    render(
      <SettingsProvider>
        <WelcomeView />
      </SettingsProvider>
    );

    expect(
      screen.getByText(/Chrome blocked this connection.*Local Network Access/i)
    ).toBeInTheDocument();
    expect(screen.queryByText(/rejected cross-origin requests/i)).not.toBeInTheDocument();

    mockIsLikelyChromeCorsPna.mockReturnValue(false);
  });

  it('shows timeout guidance for a timeout error', () => {
    seedReturningUser();
    isConnected$.set(false);
    lastConnectionResult$.set({
      ok: false,
      url: 'http://localhost:5700/api/v2',
      reason: 'timeout',
      message: 'Request timed out after 3s',
    });

    render(
      <SettingsProvider>
        <WelcomeView />
      </SettingsProvider>
    );

    expect(screen.getByText(/connection timed out/i)).toBeInTheDocument();
    expect(screen.queryByText(/Start a local gptme server/i)).not.toBeInTheDocument();
  });

  describe('demo CTA', () => {
    beforeEach(() => {
      seedReturningUser();
      isConnected$.set(false);
    });

    it('shows "Try the offline demo" CTA on hosted origin when disconnected', () => {
      setLocation('https://chat.gptme.org/');

      render(
        <SettingsProvider>
          <WelcomeView />
        </SettingsProvider>
      );

      expect(screen.getByText(/just want to see what gptme can do/i)).toBeInTheDocument();
      expect(screen.getByRole('button', { name: /try the offline demo/i })).toBeInTheDocument();
      expect(screen.getByText(/no install or account required/i)).toBeInTheDocument();
    });

    it('suppresses demo CTA when already in demo mode', () => {
      setLocation('https://chat.gptme.org/?demo=1');
      mockIsDemoMode.mockReturnValue(true);

      render(
        <SettingsProvider>
          <WelcomeView />
        </SettingsProvider>
      );

      expect(screen.queryByText(/just want to see what gptme can do/i)).not.toBeInTheDocument();
      expect(
        screen.queryByRole('button', { name: /try the offline demo/i })
      ).not.toBeInTheDocument();
    });

    it('suppresses demo CTA on localhost origin', () => {
      setLocation('http://localhost/');

      render(
        <SettingsProvider>
          <WelcomeView />
        </SettingsProvider>
      );

      expect(screen.queryByText(/just want to see what gptme can do/i)).not.toBeInTheDocument();
      expect(
        screen.queryByRole('button', { name: /try the offline demo/i })
      ).not.toBeInTheDocument();
    });

    it('navigates to ?demo=1 when clicking the demo CTA', () => {
      // A non-chat.gptme.org origin proves the target is derived from the
      // current location, not a hardcoded URL.
      setLocation('https://app.example.com/some/path?tab=servers');

      render(
        <SettingsProvider>
          <WelcomeView />
        </SettingsProvider>
      );

      mockNavigateTo.mockClear();
      const btn = screen.getByRole('button', { name: /try the offline demo/i });
      fireEvent.click(btn);

      expect(mockNavigateTo).toHaveBeenCalledTimes(1);
      const target = new URL(mockNavigateTo.mock.calls[0][0] as string);
      expect(target.origin).toBe('https://app.example.com');
      expect(target.pathname).toBe('/some/path');
      expect(target.searchParams.get('tab')).toBe('servers');
      expect(target.searchParams.get('demo')).toBe('1');
    });
  });

  describe('Tauri desktop app', () => {
    beforeEach(() => {
      mockInvokeTauri.mockResolvedValue({ running: false });
      mockIsTauriEnvironment.mockReturnValue(true);
      mockUseTauriServerStatus.mockReturnValue({
        isLoading: false,
        managesLocalServer: true,
        serverStatus: null,
      });
      isConnected$.set(false);
      lastConnectionResult$.set({
        ok: false,
        url: 'http://localhost:5700/api/v2',
        reason: 'network',
        message: 'Could not reach server (connection refused)',
      });
    });

    it('shows desktop-friendly message instead of CLI command when sidecar fails', () => {
      render(
        <SettingsProvider>
          <WelcomeView />
        </SettingsProvider>
      );

      expect(screen.getByText(/The built-in server failed to start/i)).toBeInTheDocument();
      // CLI-oriented messages must not appear for desktop users
      expect(screen.queryByText(/The gptme server is not running/i)).not.toBeInTheDocument();
      expect(screen.queryByText("pipx install --force 'gptme[server]'")).not.toBeInTheDocument();
      expect(screen.queryByText(/gptme-server --cors-origin/i)).not.toBeInTheDocument();
      expect(screen.queryByRole('button', { name: /copy start command/i })).not.toBeInTheDocument();
    });

    it('says the server is starting while its process runs and auto-connect retries', async () => {
      isAutoConnecting$.set(true);
      mockInvokeTauri.mockResolvedValue({ running: true });

      render(
        <SettingsProvider>
          <WelcomeView />
        </SettingsProvider>
      );

      await waitFor(() => expect(mockInvokeTauri).toHaveBeenCalledWith('get_server_status'));
      expect(screen.getByText(/The built-in server is starting/i)).toBeInTheDocument();
      expect(screen.queryByText(/failed to start/i)).not.toBeInTheDocument();

      // The process dies: the next failed probe must report it.
      mockInvokeTauri.mockResolvedValue({ running: false });
      act(() => {
        lastConnectionResult$.set({
          ok: false,
          url: 'http://localhost:5700/api/v2',
          reason: 'network',
          message: 'Could not reach server (connection refused)',
        });
      });
      expect(
        await screen.findByText(/The built-in server failed to start/i, {}, { timeout: 3000 })
      ).toBeInTheDocument();
    });

    it('reports a failure once auto-connect gives up on a running process', async () => {
      isAutoConnecting$.set(true);
      mockInvokeTauri.mockResolvedValue({ running: true });

      render(
        <SettingsProvider>
          <WelcomeView />
        </SettingsProvider>
      );

      expect(await screen.findByText(/The built-in server is starting/i)).toBeInTheDocument();
      act(() => isAutoConnecting$.set(false));
      expect(screen.getByText(/The built-in server failed to start/i)).toBeInTheDocument();
    });

    it('does not say the server is starting when its status cannot be read', async () => {
      isAutoConnecting$.set(true);
      mockInvokeTauri.mockRejectedValue(new Error('unknown command get_server_status'));

      render(
        <SettingsProvider>
          <WelcomeView />
        </SettingsProvider>
      );

      await waitFor(() => expect(mockInvokeTauri).toHaveBeenCalledWith('get_server_status'));
      expect(await screen.findByText(/The built-in server failed to start/i)).toBeInTheDocument();
      expect(screen.queryByText(/The built-in server is starting/i)).not.toBeInTheDocument();
    });

    it('says the server is starting again after a restart of a dead process', async () => {
      isAutoConnecting$.set(true);
      mockInvokeTauri.mockResolvedValue({ running: false });

      render(
        <SettingsProvider>
          <WelcomeView />
        </SettingsProvider>
      );

      expect(await screen.findByText(/The built-in server failed to start/i)).toBeInTheDocument();
      fireEvent.click(screen.getByRole('button', { name: /restart server/i }));
      expect(await screen.findByText(/The built-in server is starting/i)).toBeInTheDocument();
    });

    it('ignores a status answer requested before a restart', async () => {
      isAutoConnecting$.set(true);
      let answerOldProcess: (status: { running: boolean }) => void = () => {};
      let statusCalls = 0;
      mockInvokeTauri.mockImplementation((cmd: string) => {
        if (cmd !== 'get_server_status') return Promise.resolve(5700);
        statusCalls += 1;
        // Only the first request resolves, and only after the restart: the
        // old process is dead, the new one is not registered yet.
        return statusCalls === 1
          ? new Promise((resolve) => {
              answerOldProcess = resolve;
            })
          : new Promise(() => {});
      });

      render(
        <SettingsProvider>
          <WelcomeView />
        </SettingsProvider>
      );

      await waitFor(() => expect(statusCalls).toBe(1));
      fireEvent.click(screen.getByRole('button', { name: /restart server/i }));
      await waitFor(() => expect(mockInvokeTauri).toHaveBeenCalledWith('start_server'));
      await act(async () => {
        answerOldProcess({ running: false });
      });

      expect(screen.getByText(/The built-in server is starting/i)).toBeInTheDocument();
      expect(screen.queryByText(/The built-in server failed to start/i)).not.toBeInTheDocument();
    });

    it('recognizes the bundled server on a custom port', async () => {
      mockBaseUrl = 'http://127.0.0.1:5999';
      mockUseTauriServerStatus.mockReturnValue({
        isLoading: false,
        managesLocalServer: true,
        serverStatus: { port: 5999 },
      });
      isAutoConnecting$.set(true);
      mockInvokeTauri.mockResolvedValue({ running: true });

      render(
        <SettingsProvider>
          <WelcomeView />
        </SettingsProvider>
      );

      expect(await screen.findByText(/The built-in server is starting/i)).toBeInTheDocument();
    });

    it('shows "Restart server" button in Tauri that invokes start_server then retries', async () => {
      mockInvokeTauri.mockResolvedValue(5700);

      render(
        <SettingsProvider>
          <WelcomeView />
        </SettingsProvider>
      );

      const restartBtn = screen.getByRole('button', { name: /restart server/i });
      expect(restartBtn).toBeInTheDocument();

      fireEvent.click(restartBtn);

      await waitFor(() => {
        expect(mockInvokeTauri).toHaveBeenCalledWith('start_server');
        expect(mockRestartAutoConnect).toHaveBeenCalled();
      });
      // connect() would cancel the auto-connect loop while the server boots.
      expect(mockConnect).not.toHaveBeenCalled();
      // retryConnection() could wait on a probe sent before the server launched.
      expect(mockRetryConnection).not.toHaveBeenCalled();
    });

    it('still shows "Retry connection" button alongside "Restart server"', () => {
      render(
        <SettingsProvider>
          <WelcomeView />
        </SettingsProvider>
      );

      expect(screen.getByRole('button', { name: /restart server/i })).toBeInTheDocument();
      expect(screen.getByRole('button', { name: /retry connection/i })).toBeInTheDocument();
    });

    it('hides "Use gptme.ai" cloud alternative in desktop app', () => {
      seedReturningUser();

      render(
        <SettingsProvider>
          <WelcomeView />
        </SettingsProvider>
      );

      expect(screen.queryByRole('button', { name: /use gptme\.ai/i })).not.toBeInTheDocument();
    });

    it('falls back to retry-only when start_server says already running', async () => {
      mockInvokeTauri.mockRejectedValue('Server is already running');

      render(
        <SettingsProvider>
          <WelcomeView />
        </SettingsProvider>
      );

      fireEvent.click(screen.getByRole('button', { name: /restart server/i }));

      await waitFor(() => {
        expect(mockRestartAutoConnect).toHaveBeenCalled();
      });
      expect(mockConnect).not.toHaveBeenCalled();
    });
  });
});
