import '@testing-library/jest-dom';
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { observable } from '@legendapp/state';
import { takeCloudSignInStarted } from '@/utils/cloudSignIn';
import { SetupWizard } from '../SetupWizard';
import { SettingsProvider } from '@/contexts/SettingsContext';
import { setupWizard$ } from '@/stores/setupWizard';
import { sameOriginServer$ } from '@/stores/servers';
import { toast } from 'sonner';
import { setLocation } from '@/test-utils/location';

const mockConnect = jest.fn();
const mockOpen = jest.fn();
const mockFetch = jest.fn();
const mockInvokeTauri = jest.fn();
const mockProcessConnectionFromHash = jest.fn();
const mockIsDemoMode = jest.fn(() => false);
const isConnected$ = observable(false);
const lastConnectionResult$ = observable<null | {
  ok: boolean;
  url: string;
  reason?: 'network' | 'http_error' | 'parse_error' | 'timeout' | 'cors';
  status?: number;
  message?: string;
}>(null);
const mockIsTauriEnvironment = jest.fn(() => false);
const CLOUD_AUTH_BASE_URL = process.env['VITE_GPTME_CLOUD_BASE_URL'] || 'https://gptme.ai';
const CLOUD_AUTH_URL = `${CLOUD_AUTH_BASE_URL}/authorize`;
const CLOUD_AUTH_ORIGIN = new URL(CLOUD_AUTH_URL).origin;

type MockTauriServerStatus = {
  running: boolean;
  port: number;
  port_available: boolean;
  manages_local_server: boolean;
  auth_token?: string | null;
};

type MockUseTauriServerStatusResult = {
  isLoading: boolean;
  managesLocalServer: boolean | null;
  serverStatus: MockTauriServerStatus | null;
};

const mockUseTauriServerStatus = jest.fn((): MockUseTauriServerStatusResult => ({
  isLoading: false,
  managesLocalServer: false,
  serverStatus: null,
}));

let mockConnectionBaseUrl = 'http://127.0.0.1:5700';
let mockIsExchangingAuthCode = false;
let mockAuthToken: string | null = null;

jest.mock('@/contexts/ApiContext', () => ({
  useApi: () => ({
    api: {
      baseUrl: 'http://127.0.0.1:5700',
      authHeader: null,
      lastConnectionResult$,
    },
    isConnected$,
    isExchangingAuthCode: mockIsExchangingAuthCode,
    connect: mockConnect,
    connectionConfig: {
      get baseUrl() {
        return mockConnectionBaseUrl;
      },
      authToken: mockAuthToken,
      useAuthToken: Boolean(mockAuthToken),
    },
  }),
}));

const mockActiveServer = jest.fn(() => ({ id: 'cloud-server-1' }));

// Partial mock: keep the real store, override only the lookup so tests can
// assert which server connect() targets after the auth-code exchange.
jest.mock('@/stores/servers', () => {
  const actual = jest.requireActual('@/stores/servers');
  return { ...actual, getActiveServer: () => mockActiveServer() };
});

jest.mock('@/utils/tauri', () => ({
  isTauriEnvironment: () => mockIsTauriEnvironment(),
  invokeTauri: (...args: unknown[]) => mockInvokeTauri(...args),
}));

jest.mock('@/hooks/useTauriServerStatus', () => ({
  useTauriServerStatus: () => mockUseTauriServerStatus(),
}));

// Mirrors the real isCloudApiBaseUrl semantics (exact host or subdomain) so the
// mock does not mask an instance-subdomain mismatch. See connectionConfig.ts.
const mockIsCloudApiBaseUrl = jest.fn((url: string) => {
  try {
    const host = new URL(url).hostname;
    return host === 'fleet.gptme.ai' || host.endsWith('.fleet.gptme.ai');
  } catch {
    return false;
  }
});

jest.mock('@/utils/connectionConfig', () => ({
  processConnectionFromHash: (...args: unknown[]) => mockProcessConnectionFromHash(...args),
  isDemoMode: () => mockIsDemoMode(),
  isCloudApiBaseUrl: (url: string) => mockIsCloudApiBaseUrl(url),
}));

jest.mock('@legendapp/state/react', () => ({
  use$: (obs: { get: () => unknown }) => obs.get(),
}));

// Mock the Dialog primitives. The real DialogContent (from `@/components/ui/dialog`)
// renders a Radix `<DialogPrimitive.Close>` X button that calls `onOpenChange(false)`
// when clicked. Mirror that here so tests can exercise the close behavior wired
// through `onOpenChange` (e.g. the welcome step's X close → closeWizard path).
jest.mock('@/components/ui/dialog', () => {
  const DialogContext = (jest.requireActual('react') as typeof import('react')).createContext<
    ((open: boolean) => void) | null
  >(null);
  const useContext = (jest.requireActual('react') as typeof import('react')).useContext;
  return {
    Dialog: ({
      open,
      onOpenChange,
      children,
    }: {
      open: boolean;
      onOpenChange?: (open: boolean) => void;
      children: React.ReactNode;
    }) =>
      open ? (
        <DialogContext.Provider value={onOpenChange ?? null}>
          <div>{children}</div>
        </DialogContext.Provider>
      ) : null,
    DialogContent: ({ children, className }: { children: React.ReactNode; className?: string }) => {
      const onOpenChange = useContext(DialogContext);
      return (
        <div className={className} data-testid="dialog-content">
          {children}
          <button aria-label="Close" onClick={() => onOpenChange?.(false)}>
            <span>X</span>
          </button>
        </div>
      );
    },
    DialogDescription: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
    DialogFooter: ({ children, className }: { children: React.ReactNode; className?: string }) => (
      <div className={className} data-testid="dialog-footer">
        {children}
      </div>
    ),
    DialogHeader: ({ children, ...props }: React.HTMLAttributes<HTMLDivElement>) => (
      <div {...props}>{children}</div>
    ),
    DialogTitle: ({ children }: { children: React.ReactNode }) => <h1>{children}</h1>,
  };
});

jest.mock('@/components/ui/button', () => ({
  Button: ({ children, ...props }: React.ButtonHTMLAttributes<HTMLButtonElement>) => (
    <button {...props}>{children}</button>
  ),
}));

// It sends a request of its own, which would shift the ordered fetch replies below.
jest.mock('@/components/LocalModelSetup', () => ({
  LocalModelSetup: ({ onReady }: { onReady: () => void }) => (
    <button onClick={onReady}>local model saved</button>
  ),
}));

jest.mock('@/components/ui/input', () => ({
  Input: (props: React.InputHTMLAttributes<HTMLInputElement>) => <input {...props} />,
}));

jest.mock('@/components/ui/label', () => ({
  Label: ({
    children,
    ...props
  }: React.LabelHTMLAttributes<HTMLLabelElement> & { children: React.ReactNode }) => (
    <label {...props}>{children}</label>
  ),
}));

jest.mock('lucide-react', () => ({
  Monitor: () => <span>Monitor</span>,
  Cloud: () => <span>Cloud</span>,
  ArrowRight: () => <span>ArrowRight</span>,
  Check: () => <span>Check</span>,
  Terminal: () => <span>Terminal</span>,
  ExternalLink: () => <span>ExternalLink</span>,
  Copy: () => <span>Copy</span>,
  Loader2: () => <span>Loader2</span>,
}));

jest.mock('sonner', () => ({
  toast: { success: jest.fn(), error: jest.fn(), info: jest.fn(), warning: jest.fn() },
}));

describe('SetupWizard', () => {
  beforeEach(() => {
    localStorage.clear();
    setLocation('http://localhost/');
    isConnected$.set(false);
    sameOriginServer$.set(null);
    lastConnectionResult$.set(null);
    setupWizard$.step.set('welcome');
    setupWizard$.open.set(false);
    setupWizard$.providerStatusVersion.set(0);
    mockConnectionBaseUrl = 'http://127.0.0.1:5700';
    mockIsExchangingAuthCode = false;
    mockAuthToken = null;
    mockConnect.mockReset();
    mockOpen.mockReset();
    mockFetch.mockReset();
    mockInvokeTauri.mockReset();
    mockProcessConnectionFromHash.mockReset();
    mockIsDemoMode.mockReturnValue(false);
    mockActiveServer.mockReturnValue({ id: 'cloud-server-1' });
    mockIsCloudApiBaseUrl.mockImplementation((url: string) => {
      try {
        const host = new URL(url).hostname;
        return host === 'fleet.gptme.ai' || host.endsWith('.fleet.gptme.ai');
      } catch {
        return false;
      }
    });
    mockFetch.mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => ({ provider_configured: true }),
    });
    mockProcessConnectionFromHash.mockResolvedValue({
      baseUrl: 'https://fleet.gptme.ai/api/v1/instances/test',
      authToken: 'tok-123',
      useAuthToken: true,
    });
    Object.defineProperty(window, 'fetch', {
      writable: true,
      value: mockFetch,
    });
    mockIsTauriEnvironment.mockReturnValue(false);
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: false,
      managesLocalServer: false,
      serverStatus: null,
    });
    Object.defineProperty(window, 'open', {
      writable: true,
      value: mockOpen,
    });
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: {
        writeText: jest.fn().mockResolvedValue(undefined),
      },
    });
    (toast.success as jest.Mock).mockClear();
    (toast.error as jest.Mock).mockClear();
    (toast.warning as jest.Mock).mockClear();
  });

  it('stays closed in demo mode even for first-time users', () => {
    mockIsDemoMode.mockReturnValue(true);

    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    expect(screen.queryByRole('heading', { name: /welcome to gptme/i })).not.toBeInTheDocument();
    expect(mockFetch).not.toHaveBeenCalled();
  });

  it('does not auto-open on chat.gptme.org for first-time visitors', () => {
    setLocation('https://chat.gptme.org/');

    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    expect(screen.queryByRole('heading', { name: /welcome to gptme/i })).not.toBeInTheDocument();
  });

  it.each(['http://192.168.1.20/', 'https://gptme.internal.example/'])(
    'still auto-opens on self-hosted origin %s',
    (origin) => {
      setLocation(origin);

      render(
        <SettingsProvider>
          <SetupWizard />
        </SettingsProvider>
      );

      expect(screen.getByRole('heading', { name: /welcome to gptme/i })).toBeInTheDocument();
    }
  );

  it('skips welcome while the discovered same-origin server connects, and after connection', () => {
    setLocation('http://myhost:5700/');
    mockConnectionBaseUrl = window.location.origin;
    sameOriginServer$.set(window.location.origin);
    const ui = (
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );
    const { rerender } = render(ui);
    expect(screen.queryByTestId('dialog-content')).not.toBeInTheDocument();
    isConnected$.set(true);
    rerender(ui);
    expect(screen.queryByTestId('dialog-content')).not.toBeInTheDocument();
  });

  it('asks only for a server token on same-origin 401, including after setup was completed', async () => {
    localStorage.setItem('gptme-settings', JSON.stringify({ hasCompletedSetup: true }));
    setLocation('http://myhost:5700/');
    mockConnectionBaseUrl = window.location.origin;
    sameOriginServer$.set(window.location.origin);
    lastConnectionResult$.set({
      ok: false,
      status: 401,
      reason: 'http_error',
      url: `${window.location.origin}/api/v2/user`,
    });
    mockConnect.mockImplementationOnce(async () => {
      lastConnectionResult$.set({
        ok: false,
        status: 503,
        reason: 'http_error',
        url: `${window.location.origin}/api/v2`,
      });
      throw new Error('Temporarily unavailable');
    });
    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );
    expect(screen.queryByText('Welcome to gptme')).not.toBeInTheDocument();
    expect(screen.getByText('gptme-server token')).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText('Server token'), { target: { value: 'test-token' } });
    fireEvent.click(screen.getByRole('button', { name: 'Connect' }));
    await screen.findByText('Temporarily unavailable');
    expect(mockConnect).toHaveBeenCalledWith(
      { baseUrl: 'http://myhost:5700', authToken: 'test-token', useAuthToken: true },
      undefined,
      { suppressErrorToast: true }
    );
    mockConnect.mockImplementationOnce(async () => {
      isConnected$.set(true);
    });
    fireEvent.click(screen.getByRole('button', { name: 'Connect' }));
    await waitFor(() => expect(screen.queryByTestId('dialog-content')).not.toBeInTheDocument());
  });

  it('reopens the token prompt after a successful submission and a later 401', async () => {
    mockConnectionBaseUrl = 'http://myhost:5700';
    sameOriginServer$.set(mockConnectionBaseUrl);
    lastConnectionResult$.set({ ok: false, status: 401, url: `${mockConnectionBaseUrl}/api/v2` });
    mockConnect.mockImplementationOnce(async () => {
      lastConnectionResult$.set({ ok: true, status: 200, url: `${mockConnectionBaseUrl}/api/v2` });
      isConnected$.set(true);
    });
    const { rerender } = render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );
    fireEvent.change(screen.getByLabelText('Server token'), { target: { value: 'old-token' } });
    fireEvent.click(screen.getByRole('button', { name: 'Connect' }));
    await waitFor(() => expect(screen.queryByLabelText('Server token')).not.toBeInTheDocument());
    act(() => {
      isConnected$.set(false);
      lastConnectionResult$.set({ ok: false, status: 401, url: `${mockConnectionBaseUrl}/api/v2` });
    });
    // use$ is a snapshot-only mock in this suite; drive the observable render.
    rerender(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );
    expect(await screen.findByLabelText('Server token')).toHaveValue('');
  });

  it('never prefills another server token after switching to the same-origin server', () => {
    sameOriginServer$.set('http://myhost:5700');
    mockAuthToken = 'other-server-secret';
    const { rerender } = render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );
    mockConnectionBaseUrl = 'http://myhost:5700';
    mockAuthToken = null;
    lastConnectionResult$.set({ ok: false, status: 401, url: 'http://myhost:5700/api/v2' });
    rerender(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );
    expect(screen.getByLabelText('Server token')).toHaveValue('');
    expect(screen.getByRole('button', { name: 'Connect' })).toBeDisabled();
  });

  it.each(['dismiss', 'connect'])(
    'does not reveal welcome after %s on a switched same-origin token prompt',
    async (action) => {
      sameOriginServer$.set('http://myhost:5700');
      const ui = (
        <SettingsProvider>
          <SetupWizard />
        </SettingsProvider>
      );
      const { rerender } = render(ui);
      expect(screen.getByText('Welcome to gptme')).toBeInTheDocument();
      mockConnectionBaseUrl = 'http://myhost:5700';
      lastConnectionResult$.set({ ok: false, status: 401, url: 'http://myhost:5700/api/v2' });
      rerender(
        <SettingsProvider>
          <SetupWizard />
        </SettingsProvider>
      );
      expect(screen.getByLabelText('Server token')).toBeInTheDocument();
      if (action === 'dismiss') {
        fireEvent.click(screen.getByRole('button', { name: 'Close' }));
      } else {
        mockConnect.mockImplementationOnce(async () => {
          isConnected$.set(true);
        });
        fireEvent.change(screen.getByLabelText('Server token'), { target: { value: 'token' } });
        fireEvent.click(screen.getByRole('button', { name: 'Connect' }));
      }
      await waitFor(() => expect(screen.queryByTestId('dialog-content')).not.toBeInTheDocument());
      expect(screen.queryByText('Welcome to gptme')).not.toBeInTheDocument();
    }
  );

  it('does not offer the same-origin token prompt for an explicitly selected different server', () => {
    sameOriginServer$.set('http://myhost:5700');
    lastConnectionResult$.set({ ok: false, status: 401, url: 'http://127.0.0.1:5700/api/v2' });
    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );
    expect(screen.queryByLabelText('Server token')).not.toBeInTheDocument();
    expect(screen.getByText('Welcome to gptme')).toBeInTheDocument();
  });

  it('still auto-opens in Tauri', () => {
    setLocation('http://tauri.localhost/');
    mockIsTauriEnvironment.mockReturnValue(true);

    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    expect(screen.getByRole('heading', { name: /welcome to gptme/i })).toBeInTheDocument();
  });

  it('resumes Cloud setup after a native callback reload and completes on cloud connection', async () => {
    mockIsTauriEnvironment.mockReturnValue(true);
    mockIsExchangingAuthCode = true;

    const { rerender } = render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    expect(screen.getByRole('heading', { name: /cloud setup/i })).toBeInTheDocument();
    expect(screen.queryByRole('heading', { name: /welcome to gptme/i })).not.toBeInTheDocument();
    expect(screen.getByText(/waiting for sign-in to complete/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /sign in to gptme.ai/i })).toBeDisabled();
    expect(mockFetch).not.toHaveBeenCalled();

    mockIsExchangingAuthCode = false;
    mockConnectionBaseUrl = 'https://instance-123.fleet.gptme.ai';
    isConnected$.set(true);
    rerender(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /you're all set/i })).toBeInTheDocument();
    });
    expect(JSON.parse(localStorage.getItem('gptme-settings') || '{}')).toMatchObject({
      hasCompletedSetup: true,
    });
  });

  it.each(['http://127.0.0.1:5700', 'https://old.fleet.gptme.ai'])(
    'does not finish callback onboarding from an existing connection to %s during exchange',
    async (baseUrl) => {
      mockIsTauriEnvironment.mockReturnValue(true);
      mockIsExchangingAuthCode = true;
      mockConnectionBaseUrl = baseUrl;
      isConnected$.set(true);

      render(
        <SettingsProvider>
          <SetupWizard />
        </SettingsProvider>
      );

      await act(async () => {});
      expect(screen.getByRole('heading', { name: /cloud setup/i })).toBeInTheDocument();
      expect(screen.getByText(/waiting for sign-in to complete/i)).toBeInTheDocument();
      expect(mockFetch).not.toHaveBeenCalled();
      expect(JSON.parse(localStorage.getItem('gptme-settings') || '{}').hasCompletedSetup).not.toBe(
        true
      );
    }
  );

  it('keeps callback setup retryable when exchange fails and only the local server is connected', async () => {
    mockIsTauriEnvironment.mockReturnValue(true);
    mockIsExchangingAuthCode = true;
    isConnected$.set(true);

    const { rerender } = render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    // ApiProvider clears its pending flag on failure without selecting a cloud server.
    mockIsExchangingAuthCode = false;
    rerender(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    await act(async () => {});
    expect(screen.getByRole('heading', { name: /cloud setup/i })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /sign in to gptme.ai/i })).toBeEnabled();
    expect(screen.queryByText(/waiting for sign-in to complete/i)).not.toBeInTheDocument();
    expect(mockFetch).not.toHaveBeenCalled();
    expect(JSON.parse(localStorage.getItem('gptme-settings') || '{}').hasCompletedSetup).not.toBe(
      true
    );
  });

  it('still opens on hosted origins when requested explicitly', async () => {
    setLocation('https://chat.gptme.org/');
    setupWizard$.open.set(true);
    setupWizard$.step.set('welcome');

    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    expect(await screen.findByRole('heading', { name: /welcome to gptme/i })).toBeInTheDocument();
  });

  it('closes the wizard via Skip on the welcome step and persists hasCompletedSetup', async () => {
    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    expect(screen.getByRole('heading', { name: /welcome to gptme/i })).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /skip for now/i }));

    await waitFor(() => {
      expect(screen.queryByRole('heading', { name: /welcome to gptme/i })).not.toBeInTheDocument();
    });

    expect(JSON.parse(localStorage.getItem('gptme-settings') || '{}')).toMatchObject({
      hasCompletedSetup: true,
    });
  });

  it('closes the wizard via the X close button and persists hasCompletedSetup', async () => {
    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    expect(screen.getByRole('heading', { name: /welcome to gptme/i })).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /^close$/i }));

    await waitFor(() => {
      expect(screen.queryByRole('heading', { name: /welcome to gptme/i })).not.toBeInTheDocument();
    });

    expect(JSON.parse(localStorage.getItem('gptme-settings') || '{}')).toMatchObject({
      hasCompletedSetup: true,
    });
  });

  it('waits for cloud connection before showing completion', async () => {
    const { rerender } = render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: /get started/i }));
    fireEvent.click(screen.getByRole('button', { name: /cloud/i }));
    fireEvent.click(screen.getByRole('button', { name: /sign in to gptme.ai/i }));

    expect(mockOpen).toHaveBeenCalledWith(CLOUD_AUTH_URL, '_blank');
    expect(screen.getByText(/waiting for sign-in to complete/i)).toBeInTheDocument();
    expect(screen.queryByText(/you're all set/i)).not.toBeInTheDocument();

    // A completed cloud sign-in connects to the cloud server, changing the base URL.
    mockConnectionBaseUrl = 'https://fleet.gptme.ai/api/v1/instances/test';
    isConnected$.set(true);
    rerender(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /you're all set/i })).toBeInTheDocument();
    });
  });

  it('offers cloud sign-in when a local server is already connected', async () => {
    // The Tauri sidecar is connected before the user reaches the mode step; choosing
    // Cloud must not auto-advance to completion on that pre-existing connection.
    isConnected$.set(true);
    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: /get started/i }));
    fireEvent.click(screen.getByRole('button', { name: /cloud/i }));

    await act(async () => {});

    expect(screen.getByRole('button', { name: /sign in to gptme.ai/i })).toBeInTheDocument();
    expect(screen.queryByText(/you're all set/i)).not.toBeInTheDocument();
  });

  it('does not auto-advance when a local server connects after the user chose Cloud', async () => {
    // The sidecar may still be connecting when the user picks Cloud; that late
    // local connection must not be treated as the cloud sign-in completing.
    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: /get started/i }));
    fireEvent.click(screen.getByRole('button', { name: /cloud/i }));
    await act(async () => {});

    expect(screen.getByRole('button', { name: /sign in to gptme.ai/i })).toBeInTheDocument();

    // Local sidecar connects while the user is on the cloud step.
    await act(async () => {
      isConnected$.set(true);
    });

    expect(screen.getByRole('button', { name: /sign in to gptme.ai/i })).toBeInTheDocument();
    expect(screen.queryByText(/you're all set/i)).not.toBeInTheDocument();
  });

  it('does not auto-advance when the local sidecar connects on a different port', async () => {
    // The sidecar port is not fixed; any loopback connection during cloud
    // sign-in must be ignored, not just the URL current at sign-in start.
    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: /get started/i }));
    fireEvent.click(screen.getByRole('button', { name: /cloud/i }));
    fireEvent.click(screen.getByRole('button', { name: /sign in to gptme.ai/i }));
    await act(async () => {});

    await act(async () => {
      mockConnectionBaseUrl = 'http://127.0.0.1:5712';
      isConnected$.set(true);
    });

    expect(screen.getByRole('button', { name: /sign in to gptme.ai/i })).toBeInTheDocument();
    expect(screen.queryByText(/you're all set/i)).not.toBeInTheDocument();
  });

  it('exchanges the cloud auth code while a local server is still connected', async () => {
    // The desktop sidecar is already connected when the user signs in; the
    // auth-code listener must still process the callback, and connect() must
    // target the freshly selected cloud server rather than the local one.
    isConnected$.set(true);
    mockConnect.mockImplementation(async () => {});

    const { rerender } = render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: /get started/i }));
    fireEvent.click(screen.getByRole('button', { name: /cloud/i }));
    fireEvent.click(screen.getByRole('button', { name: /sign in to gptme.ai/i }));

    // The pre-existing local connection must not have advanced the wizard.
    expect(screen.queryByText(/you're all set/i)).not.toBeInTheDocument();

    await act(async () => {
      window.dispatchEvent(
        new MessageEvent('message', {
          origin: CLOUD_AUTH_ORIGIN,
          data: {
            type: 'gptme-cloud-auth-code',
            code: 'deadbeef',
          },
        })
      );
    });

    await waitFor(() => {
      expect(mockProcessConnectionFromHash).toHaveBeenCalledWith('code=deadbeef');
    });
    await waitFor(() => {
      expect(mockConnect).toHaveBeenCalledWith(
        {
          baseUrl: 'https://fleet.gptme.ai/api/v1/instances/test',
          authToken: 'tok-123',
          useAuthToken: true,
        },
        'cloud-server-1'
      );
    });

    // Only the cloud connection completing (base URL changes) finishes setup.
    mockConnectionBaseUrl = 'https://fleet.gptme.ai/api/v1/instances/test';
    rerender(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /you're all set/i })).toBeInTheDocument();
    });
  });

  it('does not auto-advance on a non-loopback server connected before cloud sign-in', async () => {
    // A pre-existing non-loopback connection (LAN/remote server) is still not a
    // completed cloud sign-in: the wizard must wait for the base URL to change.
    mockConnectionBaseUrl = 'http://192.168.1.20:5700';
    isConnected$.set(true);

    const { rerender } = render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: /get started/i }));
    fireEvent.click(screen.getByRole('button', { name: /cloud/i }));
    fireEvent.click(screen.getByRole('button', { name: /sign in to gptme.ai/i }));

    await act(async () => {});

    expect(screen.getByRole('button', { name: /sign in to gptme.ai/i })).toBeInTheDocument();
    expect(screen.queryByText(/you're all set/i)).not.toBeInTheDocument();

    // The cloud sign-in completing changes the base URL → advance.
    mockConnectionBaseUrl = 'https://fleet.gptme.ai/api/v1/instances/test';
    rerender(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /you're all set/i })).toBeInTheDocument();
    });
  });

  it('advances the cloud step when already connected to a cloud server', async () => {
    // Re-entering the wizard while already on the managed cloud must not demand
    // another sign-in — the connection already is what the step is for. Use the
    // real per-instance subdomain the auth exchange returns, not the bare fleet host.
    mockConnectionBaseUrl = 'https://instance-123.fleet.gptme.ai';
    isConnected$.set(true);

    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: /get started/i }));
    fireEvent.click(screen.getByRole('button', { name: /cloud/i }));

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /you're all set/i })).toBeInTheDocument();
    });
  });

  it('never auto-advances the cloud step when sign-in was never started', async () => {
    // Pre-existing non-loopback connection on the cloud step with no sign-in
    // click: the guard must fail closed, not treat the connection as cloud.
    mockConnectionBaseUrl = 'http://192.168.1.20:5700';
    isConnected$.set(true);

    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: /get started/i }));
    fireEvent.click(screen.getByRole('button', { name: /cloud/i }));

    await act(async () => {});

    expect(screen.getByRole('button', { name: /sign in to gptme.ai/i })).toBeInTheDocument();
    expect(screen.queryByText(/you're all set/i)).not.toBeInTheDocument();
  });

  it('processes cloud auth codes posted back from the authorize popup', async () => {
    mockConnect.mockImplementation(async () => {
      isConnected$.set(true);
    });

    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: /get started/i }));
    fireEvent.click(screen.getByRole('button', { name: /cloud/i }));
    fireEvent.click(screen.getByRole('button', { name: /sign in to gptme.ai/i }));

    await act(async () => {
      window.dispatchEvent(
        new MessageEvent('message', {
          origin: CLOUD_AUTH_ORIGIN,
          data: {
            type: 'gptme-cloud-auth-code',
            code: 'deadbeef',
          },
        })
      );
    });

    await waitFor(() => {
      expect(mockProcessConnectionFromHash).toHaveBeenCalledWith('code=deadbeef');
    });

    await waitFor(() => {
      expect(mockConnect).toHaveBeenCalledWith(
        {
          baseUrl: 'https://fleet.gptme.ai/api/v1/instances/test',
          authToken: 'tok-123',
          useAuthToken: true,
        },
        'cloud-server-1'
      );
    });
  });

  it('ignores duplicate cloud auth postMessages (once-guard)', async () => {
    mockConnect.mockImplementation(async () => {
      isConnected$.set(true);
    });

    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: /get started/i }));
    fireEvent.click(screen.getByRole('button', { name: /cloud/i }));
    fireEvent.click(screen.getByRole('button', { name: /sign in to gptme.ai/i }));

    const authMessage = new MessageEvent('message', {
      origin: CLOUD_AUTH_ORIGIN,
      data: { type: 'gptme-cloud-auth-code', code: 'deadbeef' },
    });

    await act(async () => {
      window.dispatchEvent(authMessage);
      window.dispatchEvent(authMessage); // duplicate
    });

    await waitFor(() => {
      expect(mockProcessConnectionFromHash).toHaveBeenCalledTimes(1);
    });

    expect(mockConnect).toHaveBeenCalledTimes(1);
  });

  it('allows retrying cloud auth after a failed code exchange', async () => {
    mockProcessConnectionFromHash
      .mockRejectedValueOnce(new Error('expired code'))
      .mockResolvedValueOnce({
        baseUrl: 'https://fleet.gptme.ai/api/v1/instances/test',
        authToken: 'tok-123',
        useAuthToken: true,
      });
    mockConnect.mockImplementation(async () => {
      isConnected$.set(true);
    });

    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: /get started/i }));
    fireEvent.click(screen.getByRole('button', { name: /cloud/i }));
    fireEvent.click(screen.getByRole('button', { name: /sign in to gptme.ai/i }));

    await act(async () => {
      window.dispatchEvent(
        new MessageEvent('message', {
          origin: CLOUD_AUTH_ORIGIN,
          data: { type: 'gptme-cloud-auth-code', code: 'expired' },
        })
      );
    });

    await waitFor(() => {
      expect(screen.getByText('expired code')).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole('button', { name: /sign in to gptme.ai/i }));

    await act(async () => {
      window.dispatchEvent(
        new MessageEvent('message', {
          origin: CLOUD_AUTH_ORIGIN,
          data: { type: 'gptme-cloud-auth-code', code: 'fresh-code' },
        })
      );
    });

    await waitFor(() => {
      expect(mockProcessConnectionFromHash).toHaveBeenNthCalledWith(2, 'code=fresh-code');
    });

    await waitFor(() => {
      expect(mockConnect).toHaveBeenCalledWith(
        {
          baseUrl: 'https://fleet.gptme.ai/api/v1/instances/test',
          authToken: 'tok-123',
          useAuthToken: true,
        },
        'cloud-server-1'
      );
    });
  });

  it('marks setup complete after local connect succeeds', async () => {
    mockConnect.mockImplementation(async () => {
      isConnected$.set(true);
    });

    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: /get started/i }));
    fireEvent.click(screen.getByRole('button', { name: /monitor local/i }));
    fireEvent.click(screen.getByRole('button', { name: /connect/i }));

    await waitFor(() => {
      expect(mockConnect).toHaveBeenCalled();
    });

    await waitFor(() => {
      expect(mockFetch).toHaveBeenCalledWith(
        'http://127.0.0.1:5700/api/v2',
        expect.objectContaining({
          headers: {},
          targetAddressSpace: 'loopback',
        })
      );
    });

    await waitFor(() => {
      expect(JSON.parse(localStorage.getItem('gptme-settings') || '{}')).toMatchObject({
        hasCompletedSetup: true,
      });
    });
    expect(setupWizard$.providerStatusVersion.get()).toBe(1);
    expect(screen.getByRole('heading', { name: /you're all set/i })).toBeInTheDocument();
  });

  it('shows copyable local server commands for installed and first-time users', async () => {
    const writeText = jest.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: { writeText },
    });
    const serverCommand = `gptme-server --cors-origin='${window.location.origin}'`;
    const pipxRunCommand = `pipx run --spec 'gptme[server]' ${serverCommand}`;

    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: /get started/i }));
    fireEvent.click(screen.getByRole('button', { name: /monitor local/i }));

    expect(screen.getByText(serverCommand)).toBeInTheDocument();
    expect(screen.getByText(pipxRunCommand)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /copy pipx run server command/i }));

    await waitFor(() => {
      expect(writeText).toHaveBeenCalledWith(pipxRunCommand);
    });
    expect(toast.success).toHaveBeenCalledWith('Command copied to clipboard');
  });

  it('shows an error toast when copying the local server command fails', async () => {
    const writeText = jest.fn().mockRejectedValue(new Error('clipboard denied'));
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: { writeText },
    });
    const serverCommand = `gptme-server --cors-origin='${window.location.origin}'`;

    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: /get started/i }));
    fireEvent.click(screen.getByRole('button', { name: /monitor local/i }));
    fireEvent.click(screen.getByRole('button', { name: /copy installed server command/i }));

    await waitFor(() => {
      expect(writeText).toHaveBeenCalledWith(serverCommand);
      expect(toast.error).toHaveBeenCalledWith('Failed to copy command. Please copy it manually.');
    });
  });

  it('shows desktop API key entry when the local server lacks a provider', async () => {
    mockIsTauriEnvironment.mockReturnValue(true);
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: false,
      managesLocalServer: true,
      serverStatus: {
        running: true,
        port: 5700,
        port_available: false,
        manages_local_server: true,
      },
    });
    mockFetch.mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => ({ provider_configured: false }),
    });
    mockConnect.mockImplementation(async () => {
      isConnected$.set(true);
    });

    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: /get started/i }));
    fireEvent.click(screen.getByRole('button', { name: /monitor local/i }));
    fireEvent.click(screen.getByRole('button', { name: /connect/i }));

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /configure a provider/i })).toBeInTheDocument();
    });

    expect(screen.getByRole('button', { name: /use gptme.ai instead/i })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /i configured a provider/i })).toBeInTheDocument();
    expect(screen.getByRole('option', { name: 'OpenRouter' })).toBeInTheDocument();
    expect(screen.getByRole('option', { name: /gemini/i })).toBeInTheDocument();
    expect(screen.getByRole('option', { name: /deepseek/i })).toBeInTheDocument();
    expect(JSON.parse(localStorage.getItem('gptme-settings') || '{}')).not.toMatchObject({
      hasCompletedSetup: true,
    });
  });

  it('finishes setup once a local model is saved', async () => {
    isConnected$.set(true);
    mockFetch.mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => ({ provider_configured: false }),
    });
    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );
    fireEvent.click(screen.getByRole('button', { name: /get started/i }));
    fireEvent.click(screen.getByRole('button', { name: /monitor local/i }));
    fireEvent.click(screen.getByRole('button', { name: /continue/i }));

    fireEvent.click(await screen.findByRole('button', { name: 'local model saved' }));

    expect(
      screen.queryByRole('heading', { name: /configure a provider/i })
    ).not.toBeInTheDocument();
    expect(JSON.parse(localStorage.getItem('gptme-settings') || '{}')).toMatchObject({
      hasCompletedSetup: true,
    });
  });

  it('keeps the provider step scrollable and its selects inside the dialog width', async () => {
    mockIsTauriEnvironment.mockReturnValue(true);
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: false,
      managesLocalServer: true,
      serverStatus: {
        running: true,
        port: 5700,
        port_available: false,
        manages_local_server: true,
      },
    });
    mockFetch.mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => ({ provider_configured: false }),
    });
    mockConnect.mockImplementation(async () => {
      isConnected$.set(true);
    });

    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: /get started/i }));
    fireEvent.click(screen.getByRole('button', { name: /monitor local/i }));
    fireEvent.click(screen.getByRole('button', { name: /connect/i }));

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /configure a provider/i })).toBeInTheDocument();
    });

    // The 800x600 desktop default window is shorter than the provider form, so
    // the dialog must scroll instead of clipping its heading and footer.
    const dialog = screen.getByTestId('dialog-content');
    expect(dialog.className).toContain('max-h-[calc(100vh-2rem)]');
    expect(dialog.className).toContain('overflow-y-auto');

    // Native selects with long model identifiers must not widen the dialog's
    // grid column past its max width. Covers all three selects on this step,
    // including the subscription provider select.
    for (const id of [
      'setup-api-key-provider',
      'setup-api-key-model',
      'setup-subscription-provider',
    ]) {
      const select = document.getElementById(id);
      expect(select).not.toBeNull();
      expect(select?.className).toContain('w-full');
      expect(select?.className).toContain('min-w-0');
    }

    // The footer must be able to wrap without its rows touching: `flex-wrap`
    // plus a row gap from `gap-2`, while the column gap is zeroed at `sm`.
    const footer = screen.getByTestId('dialog-footer');
    expect(footer.className).toContain('flex-wrap');
    expect(footer.className).toContain('gap-2');
    expect(footer.className).toContain('sm:gap-x-0');
  });

  it('reopens directly to provider setup when requested externally', async () => {
    localStorage.setItem('gptme-settings', JSON.stringify({ hasCompletedSetup: true }));

    const { rerender } = render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    expect(
      screen.queryByRole('heading', { name: /configure a provider/i })
    ).not.toBeInTheDocument();

    act(() => {
      setupWizard$.step.set('provider');
      setupWizard$.open.set(true);
    });

    rerender(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /configure a provider/i })).toBeInTheDocument();
    });
  });

  it('keeps the cloud step visible when switching from provider fallback', async () => {
    mockFetch.mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => ({ provider_configured: false }),
    });
    mockConnect.mockImplementation(async () => {
      isConnected$.set(true);
    });

    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: /get started/i }));
    fireEvent.click(screen.getByRole('button', { name: /monitor local/i }));
    fireEvent.click(screen.getByRole('button', { name: /connect/i }));

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /configure a provider/i })).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole('button', { name: /use gptme.ai instead/i }));

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /cloud setup/i })).toBeInTheDocument();
    });
    await new Promise((resolve) => setTimeout(resolve, 0));

    expect(
      screen.queryByRole('heading', { name: /configure a provider/i })
    ).not.toBeInTheDocument();
    const statusChecks = mockFetch.mock.calls.filter(([url]) => String(url).endsWith('/api/v2'));
    expect(statusChecks).toHaveLength(1);
  });

  it('supports cloud setup on remote-only tauri builds', async () => {
    mockIsTauriEnvironment.mockReturnValue(true);
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: false,
      managesLocalServer: false,
      serverStatus: {
        running: false,
        port: 5700,
        port_available: false,
        manages_local_server: false,
      },
    });

    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: /get started/i }));

    const cloudButton = screen.getByRole('button', { name: /cloud/i });
    expect(cloudButton).toBeEnabled();
    expect(screen.queryByText(/not ready on this mobile build yet/i)).not.toBeInTheDocument();

    fireEvent.click(cloudButton);
    mockInvokeTauri.mockResolvedValue(undefined);
    fireEvent.click(screen.getByRole('button', { name: /sign in to gptme.ai/i }));

    // Must go through the opener plugin, not window.open: on Android the
    // in-WebView navigation would unload the SPA that handles the callback.
    await waitFor(() =>
      expect(mockInvokeTauri).toHaveBeenCalledWith('plugin:opener|open_url', {
        url: CLOUD_AUTH_URL,
      })
    );
    expect(mockOpen).not.toHaveBeenCalled();
    expect(screen.getByText(/waiting for sign-in to complete/i)).toBeInTheDocument();
    // Lets the returning auth code connect without a confirmation prompt.
    expect(takeCloudSignInStarted()).toBe(true);

    fireEvent.click(screen.getByRole('button', { name: /sign in to gptme.ai/i }));
    fireEvent.click(screen.getByRole('button', { name: /^back$/i }));
    expect(takeCloudSignInStarted()).toBe(false);
  });

  it('surfaces a recoverable error when the tauri opener plugin fails', async () => {
    mockIsTauriEnvironment.mockReturnValue(true);
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: false,
      managesLocalServer: false,
      serverStatus: {
        running: false,
        port: 5700,
        port_available: false,
        manages_local_server: false,
      },
    });
    mockInvokeTauri.mockRejectedValue(new Error('opener unavailable'));
    const warnSpy = jest.spyOn(console, 'warn').mockImplementation(() => {});

    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: /get started/i }));
    fireEvent.click(screen.getByRole('button', { name: /cloud/i }));
    fireEvent.click(screen.getByRole('button', { name: /sign in to gptme.ai/i }));

    // Falling back to window.open() would re-enter the in-WebView navigation
    // this branch exists to avoid, so the user gets an actionable error instead.
    await waitFor(() =>
      expect(screen.getByText(/could not open the browser automatically/i)).toBeInTheDocument()
    );
    // The error must name the URL so the user can open it manually.
    expect(screen.getByText(/could not open the browser automatically/i)).toHaveTextContent(
      CLOUD_AUTH_URL
    );
    expect(mockOpen).not.toHaveBeenCalled();
    expect(screen.queryByText(/waiting for sign-in to complete/i)).not.toBeInTheDocument();
    warnSpy.mockRestore();
  });

  it('sends the managed sidecar URL and token atomically on Connect', async () => {
    mockIsTauriEnvironment.mockReturnValue(true);
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: false,
      managesLocalServer: true,
      serverStatus: {
        running: true,
        port: 5712,
        port_available: false,
        manages_local_server: true,
        auth_token: 'managed-sidecar-token',
      },
    });
    mockConnect.mockResolvedValue(undefined);

    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: /get started/i }));
    fireEvent.click(screen.getByRole('button', { name: /monitor local/i }));
    fireEvent.click(screen.getByRole('button', { name: /connect/i }));

    await waitFor(() => {
      expect(mockConnect).toHaveBeenCalledWith(
        {
          baseUrl: 'http://127.0.0.1:5712',
          authToken: 'managed-sidecar-token',
          useAuthToken: true,
        },
        undefined,
        { suppressErrorToast: true }
      );
    });
  });

  it('sends the pasted local-server token on Connect', async () => {
    mockConnect.mockResolvedValue(undefined);

    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: /get started/i }));
    fireEvent.click(screen.getByRole('button', { name: /local run gptme-server/i }));
    fireEvent.change(screen.getByPlaceholderText('Server token from gptme-server logs'), {
      target: { value: 'dogfood-65f3-token' },
    });
    fireEvent.click(screen.getByRole('button', { name: /connect/i }));

    await waitFor(() => {
      expect(mockConnect).toHaveBeenCalledWith({
        authToken: 'dogfood-65f3-token',
        useAuthToken: true,
      });
    });
  });

  it('names no particular agent in the remote-only setup copy', () => {
    mockIsTauriEnvironment.mockReturnValue(true);
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: false,
      managesLocalServer: false,
      serverStatus: {
        running: false,
        port: 5700,
        port_available: false,
        manages_local_server: false,
      },
    });

    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: /get started/i }));
    expect(document.body.textContent).not.toMatch(/\bBob\b/);
    fireEvent.click(screen.getByRole('button', { name: /remote server/i }));
    expect(document.body.textContent).not.toMatch(/\bBob\b/);
    expect(screen.getByPlaceholderText('https://gptme.example.com')).toBeInTheDocument();
  });

  it('connects to a remote server during tauri mobile setup', async () => {
    mockIsTauriEnvironment.mockReturnValue(true);
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: false,
      managesLocalServer: false,
      serverStatus: {
        running: false,
        port: 5700,
        port_available: false,
        manages_local_server: false,
      },
    });
    mockConnect.mockResolvedValue(undefined);

    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: /get started/i }));
    fireEvent.click(screen.getByRole('button', { name: /remote server/i }));
    fireEvent.change(screen.getByPlaceholderText('https://gptme.example.com'), {
      target: { value: 'https://gptme.example.com/' },
    });
    fireEvent.change(screen.getByPlaceholderText('API token'), {
      target: { value: 'secret-token' },
    });
    fireEvent.click(screen.getByRole('button', { name: /connect/i }));

    await waitFor(() => {
      expect(mockConnect).toHaveBeenCalledWith({
        baseUrl: 'https://gptme.example.com',
        authToken: 'secret-token',
        useAuthToken: true,
      });
    });
  });

  it('explains a malformed server address instead of showing the browser URL error', async () => {
    mockIsTauriEnvironment.mockReturnValue(true);
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: false,
      managesLocalServer: false,
      serverStatus: {
        running: false,
        port: 5700,
        port_available: false,
        manages_local_server: false,
      },
    });

    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: /get started/i }));
    fireEvent.click(screen.getByRole('button', { name: /remote server/i }));
    // What a phone keyboard left behind in the 0.40.1 walk: the old address with the new one appended.
    fireEvent.change(screen.getByPlaceholderText('https://gptme.example.com'), {
      target: { value: 'http://10.10.10.20:5799https://10.0.2.2:5899' },
    });
    fireEvent.click(screen.getByRole('button', { name: /connect/i }));

    expect(
      await screen.findByText(
        'That is not a server address. It looks like https://gptme.example.com'
      )
    ).toBeInTheDocument();
    expect(document.body.textContent).not.toMatch(/Failed to construct/);
    expect(mockConnect).not.toHaveBeenCalled();
  });

  it('submits remote server form when pressing Enter in the URL field', async () => {
    mockIsTauriEnvironment.mockReturnValue(true);
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: false,
      managesLocalServer: false,
      serverStatus: {
        running: false,
        port: 5700,
        port_available: false,
        manages_local_server: false,
      },
    });
    mockConnect.mockResolvedValue(undefined);

    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: /get started/i }));
    fireEvent.click(screen.getByRole('button', { name: /remote server/i }));
    const urlInput = screen.getByPlaceholderText('https://gptme.example.com');
    fireEvent.change(urlInput, { target: { value: 'https://gptme.example.com/' } });
    fireEvent.keyDown(urlInput, { key: 'Enter' });

    await waitFor(() => {
      expect(mockConnect).toHaveBeenCalledWith({
        baseUrl: 'https://gptme.example.com',
        authToken: null,
        useAuthToken: false,
      });
    });
  });

  it('retries managed sidecar connect on timeout, then succeeds', async () => {
    jest.useFakeTimers();
    mockIsTauriEnvironment.mockReturnValue(true);
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: false,
      managesLocalServer: true,
      serverStatus: {
        running: true,
        port: 5700,
        port_available: false,
        manages_local_server: true,
      },
    });
    mockFetch.mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => ({ provider_configured: true }),
    });
    mockConnect
      .mockImplementationOnce(async () => {
        lastConnectionResult$.set({
          ok: false,
          url: 'http://127.0.0.1:5700/api/v2',
          reason: 'timeout',
          message: 'Request timed out after 3s — server may be slow or unreachable',
        });
        throw new Error('Request timed out after 3s — server may be slow or unreachable');
      })
      .mockImplementationOnce(async (_config, _serverId, options) => {
        expect(options).toEqual({ suppressErrorToast: true });
        lastConnectionResult$.set({ ok: true, url: 'http://127.0.0.1:5700/api/v2' });
        isConnected$.set(true);
      });

    try {
      render(
        <SettingsProvider>
          <SetupWizard />
        </SettingsProvider>
      );

      fireEvent.click(screen.getByRole('button', { name: /get started/i }));
      fireEvent.click(screen.getByRole('button', { name: /monitor local/i }));
      fireEvent.click(screen.getByRole('button', { name: /connect/i }));

      await act(async () => {
        await Promise.resolve();
        jest.runAllTicks();
      });
      expect(mockConnect).toHaveBeenCalledTimes(1);

      await act(async () => {
        jest.advanceTimersByTime(1000);
        await Promise.resolve();
        jest.runAllTicks();
      });
      expect(mockConnect).toHaveBeenCalledTimes(2);
      expect(mockConnect).toHaveBeenLastCalledWith(
        expect.objectContaining({
          baseUrl: 'http://127.0.0.1:5700',
        }),
        undefined,
        { suppressErrorToast: true }
      );
    } finally {
      jest.useRealTimers();
    }
  });

  it('does not retry managed sidecar connect on CORS failure', async () => {
    mockIsTauriEnvironment.mockReturnValue(true);
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: false,
      managesLocalServer: true,
      serverStatus: {
        running: true,
        port: 5700,
        port_available: false,
        manages_local_server: true,
      },
    });
    mockConnect.mockImplementation(async () => {
      lastConnectionResult$.set({
        ok: false,
        url: 'http://127.0.0.1:5700/api/v2',
        reason: 'cors',
        message: 'Network or CORS error — server may not allow requests from this origin',
      });
      throw new Error('Network or CORS error — server may not allow requests from this origin');
    });

    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: /get started/i }));
    fireEvent.click(screen.getByRole('button', { name: /monitor local/i }));
    fireEvent.click(screen.getByRole('button', { name: /connect/i }));

    await waitFor(() => {
      expect(
        screen.getByText(/Network or CORS error — server may not allow requests from this origin/)
      ).toBeInTheDocument();
    });
    expect(mockConnect).toHaveBeenCalledTimes(1);
  });

  it('waits for tauri status before enabling the server mode choice', () => {
    mockIsTauriEnvironment.mockReturnValue(true);
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: true,
      managesLocalServer: null,
      serverStatus: null,
    });

    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: /get started/i }));

    expect(screen.getByRole('button', { name: /monitor checking environment/i })).toBeDisabled();
  });

  it('saves an API key via the server API and advances to complete', async () => {
    mockIsTauriEnvironment.mockReturnValue(true);
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: false,
      managesLocalServer: true,
      serverStatus: {
        running: true,
        port: 5700,
        port_available: false,
        manages_local_server: true,
      },
    });
    mockFetch
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => ({ provider_configured: false }),
      })
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => ({
          models: [
            {
              id: 'anthropic/claude-sonnet-4-7',
              provider: 'anthropic',
              model: 'claude-sonnet-4-7',
            },
          ],
          recommended: ['anthropic/claude-sonnet-4-7'],
        }),
      })
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => ({ status: 'ok', env_var: 'ANTHROPIC_API_KEY' }),
      })
      .mockRejectedValueOnce(new Error('connection refused'))
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => ({ provider_configured: true }),
      });
    mockConnect.mockImplementation(async () => {
      isConnected$.set(true);
    });
    let startAttempts = 0;
    mockInvokeTauri.mockImplementation(async (cmd: string) => {
      if (cmd === 'start_server' && startAttempts++ === 0) {
        throw new Error('Port 5700 is already in use');
      }
    });

    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: /get started/i }));
    fireEvent.click(screen.getByRole('button', { name: /monitor local/i }));
    fireEvent.click(screen.getByRole('button', { name: /connect/i }));

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /configure a provider/i })).toBeInTheDocument();
    });

    fireEvent.change(screen.getByLabelText(/api key/i), { target: { value: 'sk-ant-test-key' } });
    fireEvent.click(screen.getByRole('button', { name: /save and restart server/i }));

    await waitFor(() => {
      expect(mockFetch).toHaveBeenCalledWith('http://127.0.0.1:5700/api/v2/user/api-key', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          provider: 'anthropic',
          api_key: 'sk-ant-test-key',
          model: 'anthropic/claude-sonnet-4-7',
        }),
      });
    });
    expect(mockInvokeTauri).toHaveBeenCalledWith('stop_server');
    expect(mockInvokeTauri).toHaveBeenCalledWith('start_server');

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /you're all set/i })).toBeInTheDocument();
    });
  });

  it.each([
    { name: 'finishes when the server uses the key at once', configured: true, restart: false },
    { name: 'asks for a restart when an older server does not', configured: false, restart: false },
    { name: 'asks for a restart when the server says so', configured: true, restart: true },
  ])('saves an API key from the browser and $name', async ({ configured, restart }) => {
    let saved = false;
    mockFetch.mockImplementation(async (url: string) => {
      if (url.endsWith('/api/v2/user/api-key')) saved = true;
      return {
        ok: true,
        status: 200,
        json: async () =>
          url.endsWith('/api/v2/models')
            ? { models: [], recommended: [] }
            : {
                status: 'ok',
                provider_configured: saved && configured,
                restart_required: restart,
              },
      };
    });
    isConnected$.set(true);
    setupWizard$.step.set('provider');
    setupWizard$.open.set(true);
    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    fireEvent.change(await screen.findByLabelText(/api key/i), {
      target: { value: 'sk-ant-test-key' },
    });
    fireEvent.click(screen.getByRole('button', { name: /^save api key$/i }));

    if (configured && !restart) {
      expect(await screen.findByRole('heading', { name: /you're all set/i })).toBeInTheDocument();
    } else {
      expect(await screen.findByText(/restart gptme-server/i)).toBeInTheDocument();
    }
    expect(saved).toBe(true);
    expect(mockInvokeTauri).not.toHaveBeenCalled();
  });

  it('does not ask for a restart when the check after saving gets no answer', async () => {
    let saved = false;
    let answers = false;
    mockFetch.mockImplementation(async (url: string) => {
      if (url.endsWith('/api/v2/user/api-key')) {
        saved = true;
      } else if (saved && !answers && !url.endsWith('/api/v2/models')) {
        throw new TypeError('Failed to fetch');
      }
      return {
        ok: true,
        status: 200,
        json: async () =>
          url.endsWith('/api/v2/models')
            ? { models: [], recommended: [] }
            : { status: 'ok', provider_configured: saved, restart_required: false },
      };
    });
    isConnected$.set(true);
    setupWizard$.step.set('provider');
    setupWizard$.open.set(true);
    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    fireEvent.change(await screen.findByLabelText(/api key/i), {
      target: { value: 'sk-ant-test-key' },
    });
    fireEvent.click(screen.getByRole('button', { name: /^save api key$/i }));

    expect(await screen.findByText(/did not answer the check/i)).toBeInTheDocument();
    expect(screen.queryByText(/restart gptme-server/i)).not.toBeInTheDocument();

    answers = true;
    fireEvent.click(screen.getByRole('button', { name: /i configured a provider/i }));
    expect(await screen.findByRole('heading', { name: /you're all set/i })).toBeInTheDocument();
  });

  it('saves an API key when pressing Enter in the API key field', async () => {
    mockIsTauriEnvironment.mockReturnValue(true);
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: false,
      managesLocalServer: true,
      serverStatus: {
        running: true,
        port: 5700,
        port_available: false,
        manages_local_server: true,
      },
    });
    mockFetch
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => ({ provider_configured: false }),
      })
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => ({
          models: [
            {
              id: 'anthropic/claude-sonnet-4-7',
              provider: 'anthropic',
              model: 'claude-sonnet-4-7',
            },
          ],
          recommended: ['anthropic/claude-sonnet-4-7'],
        }),
      })
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => ({ status: 'ok', env_var: 'ANTHROPIC_API_KEY' }),
      })
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => ({ provider_configured: true }),
      });
    mockConnect.mockImplementation(async () => {
      isConnected$.set(true);
    });
    mockInvokeTauri.mockResolvedValue(undefined);

    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: /get started/i }));
    fireEvent.click(screen.getByRole('button', { name: /monitor local/i }));
    fireEvent.click(screen.getByRole('button', { name: /connect/i }));

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /configure a provider/i })).toBeInTheDocument();
    });

    const apiKeyInput = screen.getByLabelText(/api key/i);
    fireEvent.change(apiKeyInput, { target: { value: 'sk-ant-test-key' } });
    fireEvent.keyDown(apiKeyInput, { key: 'Enter' });

    await waitFor(() => {
      expect(mockFetch).toHaveBeenCalledWith('http://127.0.0.1:5700/api/v2/user/api-key', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          provider: 'anthropic',
          api_key: 'sk-ant-test-key',
          model: 'anthropic/claude-sonnet-4-7',
        }),
      });
    });
  });

  it('does not submit API key on Enter when the field is empty', async () => {
    mockIsTauriEnvironment.mockReturnValue(true);
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: false,
      managesLocalServer: true,
      serverStatus: {
        running: true,
        port: 5700,
        port_available: false,
        manages_local_server: true,
      },
    });
    mockFetch
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => ({ provider_configured: false }),
      })
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => ({ models: [], recommended: [] }),
      });
    mockConnect.mockImplementation(async () => {
      isConnected$.set(true);
    });

    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: /get started/i }));
    fireEvent.click(screen.getByRole('button', { name: /monitor local/i }));
    fireEvent.click(screen.getByRole('button', { name: /connect/i }));

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /configure a provider/i })).toBeInTheDocument();
    });

    const apiKeyInput = screen.getByLabelText(/api key/i);
    fireEvent.keyDown(apiKeyInput, { key: 'Enter' });

    // No POST to /api/v2/user/api-key should have been made.
    const calls = mockFetch.mock.calls.map((c) => c[0]);
    expect(calls).not.toContain('http://127.0.0.1:5700/api/v2/user/api-key');
  });

  it.each([
    { name: 'slow', readyAfterMs: 3000 },
    { name: 'unavailable', readyAfterMs: Infinity },
  ])('handles a $name sidecar after saving an API key', async ({ readyAfterMs }) => {
    jest.useFakeTimers();
    try {
      let restartedAt: number | null = null;
      mockFetch.mockImplementation(async (url: string) => {
        if (url.endsWith('/api/v2/models')) {
          return {
            ok: true,
            json: async () => ({
              models: [
                {
                  id: 'anthropic/claude-sonnet-4-7',
                  provider: 'anthropic',
                  model: 'claude-sonnet-4-7',
                },
              ],
              recommended: ['anthropic/claude-sonnet-4-7'],
            }),
          };
        }
        if (url.endsWith('/api/v2/user/api-key')) {
          return { ok: true, json: async () => ({ status: 'ok' }) };
        }
        if (restartedAt !== null && Date.now() - restartedAt < readyAfterMs) {
          throw new TypeError('Load failed');
        }
        return {
          ok: true,
          json: async () => ({ provider_configured: restartedAt !== null }),
        };
      });
      mockInvokeTauri.mockImplementation(async (command: string) => {
        if (command === 'start_server') restartedAt = Date.now();
      });
      await reachProviderStep();
      fireEvent.change(screen.getByLabelText(/api key/i), {
        target: { value: 'sk-ant-test-key' },
      });
      fireEvent.click(screen.getByRole('button', { name: /save and restart server/i }));

      await act(async () => {
        await jest.advanceTimersByTimeAsync(2500);
      });
      expect(screen.getByRole('button', { name: /saving/i })).toBeDisabled();

      await act(async () => {
        await jest.advanceTimersByTimeAsync(13500);
      });
      if (Number.isFinite(readyAfterMs)) {
        expect(screen.getByRole('heading', { name: /you're all set/i })).toBeInTheDocument();
      } else {
        expect(screen.getByText(/server did not come back in time/i)).toBeInTheDocument();
        expect(screen.getByRole('button', { name: /i configured a provider/i })).toBeEnabled();
      }
    } finally {
      jest.useRealTimers();
    }
  });

  it.each([
    { name: 'finishes when the restarted server finds the provider', found: true },
    { name: 'says so when it still finds none', found: false },
  ])('"I configured a provider" restarts the server and $name', async ({ found }) => {
    let restarted = false;
    mockFetch.mockImplementation(async (url: string) => ({
      ok: true,
      status: 200,
      json: async () =>
        url.endsWith('/api/v2/models')
          ? { models: [], recommended: [] }
          : { provider_configured: found && restarted },
    }));
    mockInvokeTauri.mockImplementation(async (command: string) => {
      if (command === 'start_server') restarted = true;
    });
    await reachProviderStep();
    fireEvent.click(screen.getByRole('button', { name: /i configured a provider/i }));

    if (found) {
      expect(await screen.findByRole('heading', { name: /you're all set/i })).toBeInTheDocument();
    } else {
      expect(await screen.findByRole('alert')).toHaveTextContent(/still finds no provider/i);
      expect(screen.getByRole('button', { name: /i configured a provider/i })).toBeEnabled();
    }
    expect(mockInvokeTauri).toHaveBeenCalledWith('stop_server');
    expect(restarted).toBe(true);
  });

  it('does not claim a restart when the running server was not started by the app', async () => {
    mockFetch.mockImplementation(async (url: string) => ({
      ok: true,
      status: 200,
      json: async () =>
        url.endsWith('/api/v2/models')
          ? { models: [], recommended: [] }
          : { provider_configured: false },
    }));
    mockInvokeTauri.mockImplementation(async (command: string) => {
      if (command === 'stop_server') throw new Error('No server process running');
    });
    await reachProviderStep();
    fireEvent.click(screen.getByRole('button', { name: /i configured a provider/i }));

    expect(await screen.findByRole('alert')).toHaveTextContent(/quit gptme, start it again/i);
    expect(screen.queryByText(/restarted the server/i)).not.toBeInTheDocument();
  });

  it.each([
    { name: 'finishes when it finds the provider', found: true },
    { name: 'points at the config file when it finds none', found: false },
  ])('"I configured a provider" starts a crashed server again and $name', async ({ found }) => {
    let up = true;
    mockFetch.mockImplementation(async (url: string) => {
      if (!up) throw new TypeError('Failed to fetch');
      return {
        ok: true,
        status: 200,
        json: async () =>
          url.endsWith('/api/v2/models')
            ? { models: [], recommended: [] }
            : { provider_configured: found && started },
      };
    });
    let started = false;
    mockInvokeTauri.mockImplementation(async (command: string) => {
      if (command === 'stop_server') throw new Error('No server process running');
      if (command === 'start_server') up = started = true;
    });
    await reachProviderStep();
    up = false;
    fireEvent.click(screen.getByRole('button', { name: /i configured a provider/i }));

    if (found) {
      expect(await screen.findByRole('heading', { name: /you're all set/i })).toBeInTheDocument();
    } else {
      expect(await screen.findByRole('alert')).toHaveTextContent(/check your gptme config file/i);
    }
    expect(started).toBe(true);
  });

  it('does not start the local server when a remote server does not answer', async () => {
    let up = true;
    mockFetch.mockImplementation(async (url: string) => {
      if (!up) throw new TypeError('Failed to fetch');
      return {
        ok: true,
        status: 200,
        json: async () =>
          url.endsWith('/api/v2/models')
            ? { models: [], recommended: [] }
            : { provider_configured: false },
      };
    });
    mockConnectionBaseUrl = 'http://192.168.1.20:5700';
    await reachProviderStep();
    up = false;
    fireEvent.click(screen.getByRole('button', { name: /i configured a provider/i }));

    expect(await screen.findByRole('alert')).toHaveTextContent(/failed to fetch/i);
    expect(mockInvokeTauri).not.toHaveBeenCalledWith('stop_server');
    expect(mockInvokeTauri).not.toHaveBeenCalledWith('start_server');
  });

  it('blocks saving a key while the provider check restarts the server', async () => {
    mockFetch.mockImplementation(async (url: string) => ({
      ok: true,
      status: 200,
      json: async () =>
        url.endsWith('/api/v2/models')
          ? { models: [], recommended: [] }
          : { provider_configured: false },
    }));
    let finishStop = () => {};
    mockInvokeTauri.mockImplementation((command: string) =>
      command === 'stop_server'
        ? new Promise<void>((resolve) => (finishStop = resolve))
        : Promise.resolve()
    );
    await reachProviderStep();
    fireEvent.change(screen.getByLabelText(/^api key$/i), { target: { value: 'sk-test' } });
    const save = screen.getByRole('button', { name: /save and restart server/i });
    await waitFor(() => expect(save).toBeEnabled());
    fireEvent.click(screen.getByRole('button', { name: /i configured a provider/i }));

    await waitFor(() => expect(mockInvokeTauri).toHaveBeenCalledWith('stop_server'));
    expect(save).toBeDisabled();
    expect(screen.getByRole('button', { name: /use gptme.ai instead/i })).toBeDisabled();
    await act(async () => finishStop());
    expect(await screen.findByRole('alert')).toBeInTheDocument();
    expect(save).toBeEnabled();
  });

  it('says why nothing happens on a server the app does not manage', async () => {
    mockFetch.mockImplementation(async (url: string) => ({
      ok: true,
      status: 200,
      json: async () =>
        url.endsWith('/api/v2/models')
          ? { models: [], recommended: [] }
          : { provider_configured: false },
    }));
    isConnected$.set(true);
    setupWizard$.step.set('provider');
    setupWizard$.open.set(true);
    const { rerender } = render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );
    fireEvent.click(await screen.findByRole('button', { name: /i configured a provider/i }));

    expect(await screen.findByRole('alert')).toHaveTextContent(/restart it and try again/i);
    expect(mockInvokeTauri).not.toHaveBeenCalled();

    // Opened again later, the old answer is gone.
    fireEvent.click(screen.getByRole('button', { name: /skip for now/i }));
    act(() => {
      setupWizard$.step.set('provider');
      setupWizard$.open.set(true);
    });
    rerender(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );
    await screen.findByRole('button', { name: /i configured a provider/i });
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
  });

  it('does not restart the server while a subscription sign-in is waiting', async () => {
    mockFetch.mockImplementation(async (url: string) => ({
      ok: true,
      status: 200,
      json: async () => {
        if (url.endsWith('/api/v2/models')) return { models: [], recommended: [] };
        if (url.includes('/subscription-connect')) return { task_id: 't1', status: 'pending' };
        return { provider_configured: false };
      },
    }));
    await reachProviderStep();
    fireEvent.click(screen.getByRole('button', { name: /connect with subscription/i }));
    expect(await screen.findByText(/waiting for sign-in/i)).toBeInTheDocument();
    mockInvokeTauri.mockClear();
    fireEvent.click(screen.getByRole('button', { name: /i configured a provider/i }));

    expect(await screen.findByRole('alert')).toHaveTextContent(/finish the sign-in first/i);
    expect(mockInvokeTauri).not.toHaveBeenCalledWith('stop_server');
  });

  it('surfaces API key save errors without advancing', async () => {
    mockIsTauriEnvironment.mockReturnValue(true);
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: false,
      managesLocalServer: true,
      serverStatus: {
        running: true,
        port: 5700,
        port_available: false,
        manages_local_server: true,
      },
    });
    mockFetch
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => ({ provider_configured: false }),
      })
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => ({
          models: [
            {
              id: 'anthropic/claude-sonnet-4-7',
              provider: 'anthropic',
              model: 'claude-sonnet-4-7',
            },
          ],
          recommended: ['anthropic/claude-sonnet-4-7'],
        }),
      })
      .mockResolvedValueOnce({
        ok: false,
        status: 500,
        json: async () => ({ error: 'Failed to write config: permission denied' }),
      });
    mockConnect.mockImplementation(async () => {
      isConnected$.set(true);
    });

    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: /get started/i }));
    fireEvent.click(screen.getByRole('button', { name: /monitor local/i }));
    fireEvent.click(screen.getByRole('button', { name: /connect/i }));

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /configure a provider/i })).toBeInTheDocument();
    });

    fireEvent.change(screen.getByLabelText(/api key/i), { target: { value: 'sk-bad' } });
    fireEvent.click(screen.getByRole('button', { name: /save and restart server/i }));

    await waitFor(() => {
      expect(screen.getByText(/permission denied/i)).toBeInTheDocument();
    });
    expect(screen.getByRole('heading', { name: /configure a provider/i })).toBeInTheDocument();
    expect(mockInvokeTauri).not.toHaveBeenCalledWith('stop_server');
    expect(mockInvokeTauri).not.toHaveBeenCalledWith('start_server');
  });

  it('rejects an invalid provider key (422) and stays on provider step without restarting server', async () => {
    // Regression test for https://github.com/gptme/gptme/issues/3545:
    // Before the fix, the server saved any key without validation and the wizard
    // advanced to "You're all set!" even with an invalid key. Now the backend
    // validates the key and returns 422 when the provider rejects it, and the
    // wizard must stay on the provider step without touching the server.
    mockIsTauriEnvironment.mockReturnValue(true);
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: false,
      managesLocalServer: true,
      serverStatus: {
        running: true,
        port: 5700,
        port_available: false,
        manages_local_server: true,
      },
    });
    mockFetch
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => ({ provider_configured: false }),
      })
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => ({
          models: [
            {
              id: 'anthropic/claude-sonnet-4-7',
              provider: 'anthropic',
              model: 'claude-sonnet-4-7',
            },
          ],
          recommended: ['anthropic/claude-sonnet-4-7'],
        }),
      })
      // The /api/v2/user/api-key endpoint validates the key with the provider.
      // An invalid key returns 422 Unprocessable Entity (not a 500).
      .mockResolvedValueOnce({
        ok: false,
        status: 422,
        json: async () => ({ error: 'Invalid API key. Please check your key and try again.' }),
      });
    mockConnect.mockImplementation(async () => {
      isConnected$.set(true);
    });

    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: /get started/i }));
    fireEvent.click(screen.getByRole('button', { name: /monitor local/i }));
    fireEvent.click(screen.getByRole('button', { name: /connect/i }));

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /configure a provider/i })).toBeInTheDocument();
    });

    fireEvent.change(screen.getByLabelText(/api key/i), {
      target: { value: 'sk-ant-invalid-key' },
    });
    fireEvent.click(screen.getByRole('button', { name: /save and restart server/i }));

    // The error from the backend must be shown inline (not just a toast).
    await waitFor(() => {
      expect(screen.getByText(/Invalid API key/i)).toBeInTheDocument();
    });

    // Pin the *inline* requirement: asserting the text is merely "in the document"
    // would also pass if the error were rendered only as a toast, so assert both
    // that no error toast fired and that the message sits in the provider step's
    // form, next to the save button.
    expect(toast.error).not.toHaveBeenCalled();
    const saveButton = screen.getByRole('button', { name: /save and restart server/i });
    expect(saveButton.parentElement).toContainElement(screen.getByText(/Invalid API key/i));

    // The wizard must NOT advance past the provider step.
    expect(screen.queryByRole('heading', { name: /you're all set/i })).not.toBeInTheDocument();
    expect(screen.getByRole('heading', { name: /configure a provider/i })).toBeInTheDocument();

    // The server must NOT be restarted — only valid keys should trigger a restart.
    expect(mockInvokeTauri).not.toHaveBeenCalledWith('stop_server');
    expect(mockInvokeTauri).not.toHaveBeenCalledWith('start_server');
  });

  it('surfaces a non-blocking warning when the provider is unreachable', async () => {
    mockIsTauriEnvironment.mockReturnValue(true);
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: false,
      managesLocalServer: true,
      serverStatus: {
        running: true,
        port: 5700,
        port_available: false,
        manages_local_server: true,
      },
    });
    mockFetch
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => ({ provider_configured: false }),
      })
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => ({
          models: [
            {
              id: 'anthropic/claude-sonnet-4-7',
              provider: 'anthropic',
              model: 'claude-sonnet-4-7',
            },
          ],
          recommended: ['anthropic/claude-sonnet-4-7'],
        }),
      })
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => ({
          status: 'ok',
          env_var: 'ANTHROPIC_API_KEY',
          warning: 'Request timed out. Please check your network connection.',
        }),
      })
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => ({ provider_configured: true }),
      });
    mockConnect.mockImplementation(async () => {
      isConnected$.set(true);
    });
    mockInvokeTauri.mockResolvedValue(undefined);

    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: /get started/i }));
    fireEvent.click(screen.getByRole('button', { name: /monitor local/i }));
    fireEvent.click(screen.getByRole('button', { name: /connect/i }));

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /configure a provider/i })).toBeInTheDocument();
    });

    fireEvent.change(screen.getByLabelText(/api key/i), { target: { value: 'sk-good' } });
    fireEvent.click(screen.getByRole('button', { name: /save and restart server/i }));

    await waitFor(() => {
      expect(toast.warning).toHaveBeenCalledWith(
        'Request timed out. Please check your network connection.'
      );
    });
    expect(mockInvokeTauri).toHaveBeenCalledWith('stop_server');
    expect(mockInvokeTauri).toHaveBeenCalledWith('start_server');
  });

  it('surfaces nested API error objects instead of [object Object]', async () => {
    mockIsTauriEnvironment.mockReturnValue(true);
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: false,
      managesLocalServer: true,
      serverStatus: {
        running: true,
        port: 5700,
        port_available: false,
        manages_local_server: true,
      },
    });
    mockFetch
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => ({ provider_configured: false }),
      })
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => ({
          models: [
            {
              id: 'openrouter/openai/gpt-4.1',
              provider: 'openrouter',
              model: 'openai/gpt-4.1',
            },
          ],
          recommended: ['openrouter/openai/gpt-4.1'],
        }),
      })
      .mockResolvedValueOnce({
        ok: false,
        status: 502,
        json: async () => ({ error: { message: 'Cannot retrieve provider settings' } }),
      });
    mockConnect.mockImplementation(async () => {
      isConnected$.set(true);
    });

    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: /get started/i }));
    fireEvent.click(screen.getByRole('button', { name: /monitor local/i }));
    fireEvent.click(screen.getByRole('button', { name: /connect/i }));

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /configure a provider/i })).toBeInTheDocument();
    });

    fireEvent.change(screen.getByLabelText(/^provider$/i), { target: { value: 'openrouter' } });
    fireEvent.change(screen.getByLabelText(/api key/i), { target: { value: 'sk-or-test-key' } });
    fireEvent.click(screen.getByRole('button', { name: /save and restart server/i }));

    await waitFor(() => {
      expect(screen.getByText('Cannot retrieve provider settings')).toBeInTheDocument();
    });
    expect(screen.queryByText('[object Object]')).not.toBeInTheDocument();
  });

  it('surfaces Tauri invoke object errors instead of [object Object]', async () => {
    mockIsTauriEnvironment.mockReturnValue(true);
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: false,
      managesLocalServer: true,
      serverStatus: {
        running: true,
        port: 5700,
        port_available: false,
        manages_local_server: true,
      },
    });
    mockFetch
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => ({ provider_configured: false }),
      })
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => ({
          models: [
            {
              id: 'openrouter/openai/gpt-4.1',
              provider: 'openrouter',
              model: 'openai/gpt-4.1',
            },
          ],
          recommended: ['openrouter/openai/gpt-4.1'],
        }),
      })
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => ({ status: 'ok', env_var: 'OPENROUTER_API_KEY' }),
      });
    mockConnect.mockImplementation(async () => {
      isConnected$.set(true);
    });
    mockInvokeTauri.mockImplementation(async (cmd: string) => {
      if (cmd === 'start_server') {
        throw { message: 'Sidecar error: Failed to execute script' };
      }
    });

    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: /get started/i }));
    fireEvent.click(screen.getByRole('button', { name: /monitor local/i }));
    fireEvent.click(screen.getByRole('button', { name: /connect/i }));

    await waitFor(() => {
      expect(screen.getByTestId('setup-wizard-provider')).toBeInTheDocument();
      expect(screen.getByRole('heading', { name: /configure a provider/i })).toBeInTheDocument();
    });

    fireEvent.change(screen.getByLabelText(/^provider$/i), { target: { value: 'openrouter' } });
    fireEvent.change(screen.getByLabelText(/api key/i), { target: { value: 'sk-or-test-key' } });
    fireEvent.click(screen.getByRole('button', { name: /save and restart server/i }));

    await waitFor(() => {
      expect(screen.getByText('Sidecar error: Failed to execute script')).toBeInTheDocument();
    });
    expect(screen.queryByText('[object Object]')).not.toBeInTheDocument();
  });

  async function reachProviderStep() {
    mockIsTauriEnvironment.mockReturnValue(true);
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: false,
      managesLocalServer: true,
      serverStatus: {
        running: true,
        port: 5700,
        port_available: false,
        manages_local_server: true,
      },
    });
    mockConnect.mockImplementation(async () => {
      isConnected$.set(true);
    });
    render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );
    fireEvent.click(screen.getByRole('button', { name: /get started/i }));
    fireEvent.click(screen.getByRole('button', { name: /monitor local/i }));
    fireEvent.click(screen.getByRole('button', { name: /connect/i }));
    await waitFor(() => {
      expect(screen.getByTestId('setup-wizard-provider')).toBeInTheDocument();
    });
  }

  it('stops subscription polling on a lost OAuth task (404)', async () => {
    mockFetch.mockImplementation(async (url: string, init?: RequestInit) => {
      const href = String(url);
      const method = init?.method ?? 'GET';
      if (href.includes('/api/v2/user/subscription-connect/') && method === 'GET') {
        return {
          ok: false,
          status: 404,
          json: async () => ({ error: 'Unknown task ID' }),
        };
      }
      if (href.endsWith('/api/v2/user/subscription-connect') && method === 'POST') {
        return {
          ok: true,
          status: 202,
          json: async () => ({ task_id: 'lost-task', status: 'pending' }),
        };
      }
      if (href.endsWith('/api/v2/models')) {
        return { ok: true, status: 200, json: async () => ({ models: [], recommended: [] }) };
      }
      return {
        ok: true,
        status: 200,
        json: async () => ({ provider_configured: false }),
      };
    });

    await reachProviderStep();

    fireEvent.click(screen.getByTestId('setup-wizard-subscription-connect'));

    await waitFor(() => {
      expect(screen.getByText(/sign-in session was lost/i)).toBeInTheDocument();
    });
    expect(screen.getByTestId('setup-wizard-subscription-connect')).not.toBeDisabled();
  });

  it('persists the returned default model after subscription OAuth succeeds', async () => {
    mockFetch.mockImplementation(async (url: string, init?: RequestInit) => {
      const href = String(url);
      const method = init?.method ?? 'GET';
      if (href.endsWith('/api/v2/user/default-model') && method === 'POST') {
        return {
          ok: true,
          status: 200,
          json: async () => ({ status: 'ok', model: 'openai-subscription/gpt-5.2' }),
        };
      }
      if (href.includes('/api/v2/user/subscription-connect/') && method === 'GET') {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            task_id: 'ok-task',
            status: 'connected',
            provider: 'openai-subscription',
            model: 'openai-subscription/gpt-5.2',
            error: null,
          }),
        };
      }
      if (href.endsWith('/api/v2/user/subscription-connect') && method === 'POST') {
        return {
          ok: true,
          status: 202,
          json: async () => ({ task_id: 'ok-task', status: 'pending' }),
        };
      }
      if (href.endsWith('/api/v2/models')) {
        return { ok: true, status: 200, json: async () => ({ models: [], recommended: [] }) };
      }
      return {
        ok: true,
        status: 200,
        json: async () => ({ provider_configured: false }),
      };
    });

    await reachProviderStep();

    fireEvent.click(screen.getByTestId('setup-wizard-subscription-connect'));

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /you're all set/i })).toBeInTheDocument();
    });
    expect(mockFetch).toHaveBeenCalledWith(
      'http://127.0.0.1:5700/api/v2/user/default-model',
      expect.objectContaining({
        method: 'POST',
        body: JSON.stringify({ model: 'openai-subscription/gpt-5.2' }),
      })
    );
  });

  // Every sign-in stays pending; `start` and `cancel` answer POST and DELETE.
  function mockPendingSignIn(
    cancel: () => Promise<unknown> = async () => ({
      ok: true,
      status: 200,
      json: async () => ({ status: 'cancelled' }),
    }),
    start: (n: number) => Promise<void> = async () => {}
  ) {
    let started = 0;
    mockFetch.mockImplementation(async (url: string, init?: RequestInit) => {
      const href = String(url);
      const method = init?.method ?? 'GET';
      if (href.includes('/api/v2/user/subscription-connect')) {
        if (method === 'DELETE') return cancel();
        if (method === 'POST') {
          started += 1;
          const n = started;
          await start(n);
          return { ok: true, status: 202, json: async () => ({ task_id: `task-${n}` }) };
        }
        return { ok: true, status: 200, json: async () => ({ status: 'pending' }) };
      }
      if (href.endsWith('/api/v2/models')) {
        return { ok: true, status: 200, json: async () => ({ models: [], recommended: [] }) };
      }
      return { ok: true, status: 200, json: async () => ({ provider_configured: false }) };
    });
  }
  const signInCalls = (method: string) =>
    mockFetch.mock.calls
      .filter(
        ([url, init]) =>
          String(url).includes('/subscription-connect') && (init?.method ?? 'GET') === method
      )
      .map(([url]) => String(url).split('/subscription-connect')[1]);
  const connectButton = () => screen.getByTestId('setup-wizard-subscription-connect');

  it('cancels the sign-in on the server and lets the user start another', async () => {
    mockPendingSignIn();
    await reachProviderStep();
    fireEvent.click(connectButton());
    await screen.findByText(/sign in with your browser/i);

    fireEvent.click(screen.getByTestId('setup-wizard-subscription-cancel'));
    await waitFor(() => expect(connectButton()).not.toBeDisabled());
    expect(signInCalls('DELETE')).toEqual(['/task-1']);
    expect(screen.queryByText(/sign in with your browser/i)).not.toBeInTheDocument();

    fireEvent.click(connectButton());
    await screen.findByText(/sign in with your browser/i);
    expect(signInCalls('POST')).toHaveLength(2);
    expect(signInCalls('DELETE')).toEqual(['/task-1']);
  });

  it.each([/skip for now/i, /use gptme\.ai instead/i])(
    'cancels the sign-in when the user leaves with %s',
    async (name) => {
      mockPendingSignIn();
      await reachProviderStep();
      fireEvent.click(connectButton());
      await screen.findByText(/sign in with your browser/i);
      fireEvent.click(screen.getByRole('button', { name }));
      await waitFor(() => expect(signInCalls('DELETE')).toEqual(['/task-1']));
    }
  );

  it('cancels the sign-in when the wizard unmounts', async () => {
    mockPendingSignIn();
    await reachProviderStep();
    fireEvent.click(connectButton());
    await screen.findByText(/sign in with your browser/i);
    cleanup();
    await waitFor(() => expect(signInCalls('DELETE')).toEqual(['/task-1']));
  });

  it('cancels a sign-in that was still starting, before another may start', async () => {
    let answer = () => {};
    mockPendingSignIn(undefined, () => new Promise<void>((resolve) => (answer = resolve)));
    await reachProviderStep();
    fireEvent.click(connectButton());
    fireEvent.click(screen.getByTestId('setup-wizard-subscription-cancel'));
    expect(connectButton()).toBeDisabled();
    expect(signInCalls('DELETE')).toEqual([]);

    answer();
    await waitFor(() => expect(connectButton()).not.toBeDisabled());
    expect(signInCalls('DELETE')).toEqual(['/task-1']);
    expect(signInCalls('GET')).toEqual([]);
  });

  it.each([
    ['info', /already gone through/i, async () => ({ ok: false, status: 409 })],
    ['warning', /could not cancel/i, () => Promise.reject(new TypeError('Failed to fetch'))],
  ] as const)('says so when a cancel did not happen (%s)', async (kind, text, cancel) => {
    mockPendingSignIn(cancel);
    await reachProviderStep();
    fireEvent.click(connectButton());
    await screen.findByText(/sign in with your browser/i);
    fireEvent.click(screen.getByTestId('setup-wizard-subscription-cancel'));
    await waitFor(() => expect(toast[kind]).toHaveBeenCalledWith(expect.stringMatching(text)));
    if (kind === 'info') {
      // Connected after all, so there is nothing left to set up.
      await screen.findByRole('heading', { name: /you're all set/i });
    } else {
      expect(connectButton()).not.toBeDisabled();
    }
  });

  it('shows the error when the cancel finds that storing the credentials failed', async () => {
    mockPendingSignIn(async () => ({
      ok: true,
      status: 200,
      json: async () => ({ status: 'error', error: 'Read-only file system' }),
    }));
    await reachProviderStep();
    fireEvent.click(connectButton());
    await screen.findByText(/sign in with your browser/i);
    fireEvent.click(screen.getByTestId('setup-wizard-subscription-cancel'));
    await screen.findByText(/read-only file system/i);
    expect(connectButton()).not.toBeDisabled();
    expect(toast.warning).not.toHaveBeenCalled();
  });

  it('asks again while the server is still storing the credentials', async () => {
    const answers = [
      { ok: false, status: 503 },
      { ok: false, status: 409 },
    ];
    mockPendingSignIn(async () => answers.shift());
    await reachProviderStep();
    fireEvent.click(connectButton());
    await screen.findByText(/sign in with your browser/i);
    fireEvent.click(screen.getByTestId('setup-wizard-subscription-cancel'));
    await screen.findByRole('heading', { name: /you're all set/i });
    expect(signInCalls('DELETE')).toEqual(['/task-1', '/task-1']);
    expect(toast.warning).not.toHaveBeenCalled();
  });

  it('allows no new sign-in after a timeout until the server has ended the old one', async () => {
    let answer = (_: unknown) => {};
    mockPendingSignIn(() => new Promise((resolve) => (answer = resolve)));
    await reachProviderStep();
    const now = jest.spyOn(Date, 'now');
    try {
      const start = Date.now();
      fireEvent.click(connectButton());
      await screen.findByText(/sign in with your browser/i);
      now.mockReturnValue(start + 6 * 60 * 1000);
      await waitFor(() => expect(signInCalls('DELETE')).toEqual(['/task-1']), { timeout: 4000 });
      expect(connectButton()).toBeDisabled();
      answer({ ok: true, status: 200 });
      await screen.findByText(/sign-in timed out/i);
      expect(connectButton()).not.toBeDisabled();
    } finally {
      now.mockRestore();
    }
  });

  it('keeps the storing error when the timeout cancel finds one', async () => {
    let answer = (_: unknown) => {};
    mockPendingSignIn(() => new Promise((resolve) => (answer = resolve)));
    await reachProviderStep();
    const now = jest.spyOn(Date, 'now');
    try {
      const start = Date.now();
      fireEvent.click(connectButton());
      await screen.findByText(/sign in with your browser/i);
      now.mockReturnValue(start + 6 * 60 * 1000);
      await waitFor(() => expect(signInCalls('DELETE')).toEqual(['/task-1']), { timeout: 4000 });
      answer({
        ok: true,
        status: 200,
        json: async () => ({ status: 'error', error: 'Read-only file system' }),
      });
      await screen.findByText(/read-only file system/i);
      expect(screen.queryByText(/sign-in timed out/i)).not.toBeInTheDocument();
    } finally {
      now.mockRestore();
    }
  });

  it('renders a clickable OAuth URL while subscription sign-in is pending', async () => {
    const oauthUrl = 'https://auth.openai.com/oauth/authorize?code_challenge=abc';
    mockFetch.mockImplementation(async (url: string, init?: RequestInit) => {
      const href = String(url);
      const method = init?.method ?? 'GET';
      if (href.includes('/api/v2/user/subscription-connect/') && method === 'GET') {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            task_id: 'headless-task',
            status: 'pending',
            provider: 'openai-subscription',
            oauth_url: oauthUrl,
          }),
        };
      }
      if (href.endsWith('/api/v2/user/subscription-connect') && method === 'POST') {
        return {
          ok: true,
          status: 202,
          json: async () => ({ task_id: 'headless-task', status: 'pending' }),
        };
      }
      if (href.endsWith('/api/v2/models')) {
        return { ok: true, status: 200, json: async () => ({ models: [], recommended: [] }) };
      }
      return {
        ok: true,
        status: 200,
        json: async () => ({ provider_configured: false }),
      };
    });

    await reachProviderStep();

    fireEvent.click(screen.getByTestId('setup-wizard-subscription-connect'));

    const link = await screen.findByTestId('setup-wizard-oauth-url');
    expect(link).toHaveAttribute('href', oauthUrl);
    expect(link).toHaveAttribute('target', '_blank');
    expect(link).toHaveAttribute('rel', expect.stringContaining('noopener'));
  });

  it('aborts the in-flight subscription poll and clears the interval on unmount', async () => {
    jest.useFakeTimers();
    const abortSeen = { current: false };
    let pollGets = 0;

    mockIsTauriEnvironment.mockReturnValue(true);
    mockUseTauriServerStatus.mockReturnValue({
      isLoading: false,
      managesLocalServer: true,
      serverStatus: {
        running: true,
        port: 5700,
        port_available: false,
        manages_local_server: true,
      },
    });
    mockConnect.mockImplementation(async () => {
      isConnected$.set(true);
    });

    const abortError = () => {
      abortSeen.current = true;
      const err = new Error('Aborted');
      err.name = 'AbortError';
      return err;
    };

    // First GET resolves pending so the interval is installed. Later GETs stay
    // pending until their AbortSignal fires — that is the cancellation this
    // change exists to prove.
    mockFetch.mockImplementation(async (url: string, init?: RequestInit) => {
      const href = String(url);
      const method = init?.method ?? 'GET';
      if (href.endsWith('/api/v2/user/subscription-connect') && method === 'POST') {
        return {
          ok: true,
          status: 202,
          json: async () => ({ task_id: 'pending-task', status: 'pending' }),
        };
      }
      if (href.includes('/api/v2/user/subscription-connect/') && method === 'GET') {
        const signal = init?.signal;
        if (signal == null) {
          throw new Error('subscription poll GET must pass an AbortSignal');
        }
        if (signal.aborted) {
          throw abortError();
        }
        pollGets += 1;
        if (pollGets === 1) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ status: 'pending' }),
          };
        }
        return new Promise((_resolve, reject) => {
          signal.addEventListener(
            'abort',
            () => {
              reject(abortError());
            },
            { once: true }
          );
        });
      }
      if (href.endsWith('/api/v2/models')) {
        return { ok: true, status: 200, json: async () => ({ models: [], recommended: [] }) };
      }
      return {
        ok: true,
        status: 200,
        json: async () => ({ provider_configured: false }),
      };
    });

    const { unmount } = render(
      <SettingsProvider>
        <SetupWizard />
      </SettingsProvider>
    );

    try {
      fireEvent.click(screen.getByRole('button', { name: /get started/i }));
      fireEvent.click(screen.getByRole('button', { name: /monitor local/i }));
      fireEvent.click(screen.getByRole('button', { name: /connect/i }));

      await act(async () => {
        await Promise.resolve();
        jest.runAllTicks();
      });

      await waitFor(() => {
        expect(screen.getByTestId('setup-wizard-provider')).toBeInTheDocument();
      });

      fireEvent.click(screen.getByTestId('setup-wizard-subscription-connect'));

      await act(async () => {
        await Promise.resolve();
        jest.runAllTicks();
      });

      // Controller must still be live after the first poll. If stopSubscriptionPoll()
      // ran after assigning the new controller, this GET would already be aborted.
      expect(abortSeen.current).toBe(false);
      expect(pollGets).toBe(1);

      await act(async () => {
        jest.advanceTimersByTime(2000);
        await Promise.resolve();
        jest.runAllTicks();
      });

      expect(pollGets).toBe(2);
      expect(abortSeen.current).toBe(false);

      const fetchCountAfterStart = mockFetch.mock.calls.length;

      unmount();

      await act(async () => {
        await Promise.resolve();
        jest.runAllTicks();
      });

      expect(abortSeen.current).toBe(true);

      await act(async () => {
        jest.advanceTimersByTime(10000);
        await Promise.resolve();
        jest.runAllTicks();
      });

      // No poll any more: the one request left is the cancel.
      const afterUnmount = mockFetch.mock.calls.slice(fetchCountAfterStart);
      expect(afterUnmount.map(([url, init]) => [init?.method, String(url)])).toEqual([
        ['DELETE', expect.stringMatching(/\/subscription-connect\/pending-task$/)],
      ]);
    } finally {
      jest.useRealTimers();
    }
  });
});
