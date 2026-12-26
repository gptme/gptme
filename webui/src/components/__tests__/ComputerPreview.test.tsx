import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { buildVncUrl, ComputerPreview } from '../ComputerPreview';
import { PanelActiveContext } from '@/contexts/PanelActiveContext';

// Mock useApi so we don't need the full ApiContext tree
jest.mock('@/contexts/ApiContext', () => ({
  useApi: () => ({
    api: { authHeader: null },
    connectionConfig: { baseUrl: mockBaseUrl, authToken: 'test-sidecar-token' },
  }),
}));

const mockInvokeTauri = jest.fn();
let mockManagesLocalServer = false;
let mockBaseUrl = 'http://127.0.0.1:5700';
jest.mock('@/hooks/useTauriServerStatus', () => ({
  useTauriServerStatus: () => ({
    serverStatus: {
      manages_local_server: mockManagesLocalServer,
      port: 5700,
      auth_token: 'test-sidecar-token',
    },
  }),
}));
jest.mock('@/utils/tauri', () => ({
  invokeTauri: (...args: unknown[]) => mockInvokeTauri(...args),
}));

// jsdom doesn't implement URL.createObjectURL — stub it
beforeAll(() => {
  global.URL.createObjectURL = jest.fn(() => 'blob:mock-url');
  global.URL.revokeObjectURL = jest.fn();
});

function mockFetch(screenshotStatus: 200 | 503 = 200, backendAvailable = true) {
  const statusPayload = {
    screenshot_available: backendAvailable,
    system: 'Linux',
    display: ':1',
    backends: backendAvailable ? { xdotool: true, scrot: true } : {},
  };

  global.fetch = jest.fn().mockImplementation((url: string) => {
    if (url.includes('/status')) {
      return Promise.resolve({
        ok: true,
        status: 200,
        json: () => Promise.resolve(statusPayload),
      });
    }
    if (screenshotStatus === 503) {
      return Promise.resolve({
        ok: false,
        status: 503,
        json: () => Promise.resolve({ error: 'Screenshot backend unavailable' }),
      });
    }
    if (url.endsWith('/ticket')) {
      return Promise.resolve({ ok: false, status: 404 }); // a server without tickets
    }
    return Promise.resolve({
      ok: true,
      status: 200,
      blob: () => Promise.resolve(new Blob(['png'], { type: 'image/png' })),
    });
  });
}

describe('ComputerPreview', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mockManagesLocalServer = false;
    mockBaseUrl = 'http://127.0.0.1:5700';
  });

  it('shows loading state on mount', () => {
    global.fetch = jest.fn().mockReturnValue(new Promise(() => {})); // never resolves
    render(<ComputerPreview />);
    expect(screen.getByText(/connecting to desktop/i)).toBeInTheDocument();
  });

  it('renders a screenshot image when the API returns 200', async () => {
    mockFetch(200);
    render(<ComputerPreview />);
    await waitFor(() => {
      expect(screen.getByRole('img', { name: /desktop screenshot/i })).toBeInTheDocument();
    });
  });

  it('shows error message when API returns 503', async () => {
    mockFetch(503, false);
    render(<ComputerPreview />);
    await waitFor(() => {
      expect(screen.getByText(/screenshot backend unavailable/i)).toBeInTheDocument();
    });
  });

  it('shows backend chips when status endpoint returns available backends', async () => {
    mockFetch(200, true);
    render(<ComputerPreview />);
    await waitFor(() => {
      expect(screen.getByText('xdotool')).toBeInTheDocument();
      expect(screen.getByText('scrot')).toBeInTheDocument();
    });
  });

  it('shows installed tools separately, requests permission on click, and captures without Accessibility', async () => {
    const user = userEvent.setup();
    mockManagesLocalServer = true;
    const permissions = {
      screen_recording: 'denied',
      accessibility: 'denied',
      app: 'gptme',
    };
    mockInvokeTauri.mockImplementation(async () => {
      permissions.screen_recording = 'allowed';
    });
    const fetch = jest.fn().mockImplementation(async (url: string) => {
      if (url.endsWith('/status')) {
        return {
          ok: true,
          json: async () => ({
            system: 'Darwin',
            screenshot_available: permissions.screen_recording === 'allowed',
            display: null,
            backends: { screencapture: true, osascript: true },
            macos_permissions: { ...permissions },
          }),
        };
      }
      return { ok: true, blob: async () => new Blob(['png']) };
    });
    global.fetch = fetch;
    render(<ComputerPreview />);

    expect(await screen.findByText('Installed tools')).toBeInTheDocument();
    expect(screen.getByText('screencapture')).toBeInTheDocument();
    expect(screen.getAllByText('Permission needed')).toHaveLength(2);
    expect(screen.getByText(/relevant permission for gptme/i)).toBeInTheDocument();
    expect(fetch).toHaveBeenCalledTimes(1);
    expect(screen.queryByRole('button', { name: /start live preview/i })).toBeNull();

    await user.click(screen.getByRole('button', { name: 'Request Screen Recording' }));
    expect(mockInvokeTauri).toHaveBeenCalledWith('request_computer_permission', {
      permission: 'screen_recording',
    });
    const start = await screen.findByRole('button', { name: /start live preview/i });
    expect(screen.getAllByText('Permission needed')).toHaveLength(1);
    expect(fetch.mock.calls.some(([url]) => url.includes('/screenshot'))).toBe(false);
    await user.click(start);
    expect(await screen.findByRole('img', { name: /desktop screenshot/i })).toBeInTheDocument();

    permissions.screen_recording = 'denied';
    fireEvent.focus(window);
    expect(await screen.findByText(/enable screen recording to start/i)).toBeInTheDocument();
    expect(screen.queryByRole('img', { name: /desktop screenshot/i })).toBeNull();
  });

  it.each([
    ['browser', false, 'http://127.0.0.1:5700'],
    ['remote connection in the desktop app', true, 'https://remote.example'],
  ])('only offers permission checks for a %s', async (_description, managed, baseUrl) => {
    mockManagesLocalServer = managed;
    mockBaseUrl = baseUrl;
    global.fetch = jest.fn().mockResolvedValue({
      ok: true,
      json: async () => ({
        system: 'Darwin',
        screenshot_available: false,
        display: null,
        backends: { screencapture: true },
        macos_permissions: { screen_recording: 'denied', accessibility: 'denied', app: 'gptme' },
      }),
    });
    render(<ComputerPreview />);
    expect(await screen.findByRole('button', { name: 'Check permissions' })).toBeVisible();
    expect(screen.queryByRole('button', { name: /request screen recording/i })).toBeNull();
    expect(mockInvokeTauri).not.toHaveBeenCalled();
  });

  it('requires an explicit start with an older macOS server that cannot check permission', async () => {
    const fetch = jest.fn().mockResolvedValue({
      ok: true,
      json: async () => ({
        system: 'Darwin',
        screenshot_available: true,
        display: null,
        backends: { screencapture: true },
      }),
    });
    global.fetch = fetch;
    render(<ComputerPreview />);

    expect(await screen.findByRole('button', { name: /start live preview/i })).toBeInTheDocument();
    expect(screen.getAllByText('Unknown')).toHaveLength(2);
    expect(fetch).toHaveBeenCalledTimes(1);
  });

  it('retries an interrupted manual refresh when the hidden tab becomes active again', async () => {
    mockFetch(200);
    const view = (active: boolean) => (
      <PanelActiveContext.Provider value={active}>
        <ComputerPreview />
      </PanelActiveContext.Provider>
    );
    const { rerender } = render(view(true));
    await screen.findByRole('img', { name: /desktop screenshot/i });
    const screenshotCalls = () =>
      (global.fetch as jest.Mock).mock.calls.filter(([url]) => url.includes('/screenshot')).length;

    fireEvent.click(screen.getByTitle('Pause live view'));
    const before = screenshotCalls();
    // The manual refresh starts and is aborted by hiding the tab before it completes.
    fireEvent.click(screen.getByTitle('Refresh screenshot'));
    rerender(view(false));
    rerender(view(true));

    await waitFor(() => expect(screenshotCalls()).toBeGreaterThan(before + 1));
    await waitFor(() => expect(screen.getByTitle('Refresh screenshot')).toBeEnabled());
  });

  it('switches to VNC iframe when VNC button is clicked', async () => {
    const user = userEvent.setup();
    mockFetch(200);
    render(<ComputerPreview />);

    // The VNC button is always present in the toolbar
    const vncButton = screen.getByTitle(/vnc viewer/i);
    await user.click(vncButton);

    const iframe = await screen.findByTitle('VNC Viewer');
    expect(iframe.tagName).toBe('IFRAME');
    const src = iframe.getAttribute('src') ?? '';
    expect(src).toContain('/preview/6080/vnc.html');
    expect(src).not.toContain('/api/v2/preview/');
    expect(src).toContain('path=');
    expect(src).toContain('autoconnect=1');
    // Unique-origin sandbox: allow-scripts without allow-same-origin so
    // preview JS cannot invoke cookie-authenticated /api/ routes.
    expect(iframe.getAttribute('sandbox')).toContain('allow-scripts');
    expect(iframe.getAttribute('sandbox')).not.toContain('allow-same-origin');
  });

  it('opens noVNC under the ticket that the server gave', async () => {
    const user = userEvent.setup();
    mockBaseUrl = 'https://fleet.gptme.ai/api/v1/instances/abc';
    mockFetch(200);
    const other = global.fetch;
    global.fetch = jest.fn().mockImplementation((url: string, init?: RequestInit) =>
      url === `${mockBaseUrl}/api/v2/preview/6080/ticket` && init?.method === 'POST'
        ? Promise.resolve({
            ok: true,
            json: () => Promise.resolve({ path: '/preview/6080/~ticket/T1/' }),
          })
        : other(url, init)
    );
    render(<ComputerPreview />);
    await user.click(screen.getByTitle(/vnc viewer/i));

    const src = new URL((await screen.findByTitle('VNC Viewer')).getAttribute('src') ?? '');
    expect(src.pathname).toBe('/api/v1/instances/abc/preview/6080/~ticket/T1/vnc.html');
    expect(src.searchParams.get('path')).toBe(
      'api/v1/instances/abc/preview/6080/~ticket/T1/websockify'
    );
  });

  it('says why noVNC cannot open, and tries again', async () => {
    const user = userEvent.setup();
    mockFetch(200);
    const other = global.fetch;
    let status = 401;
    global.fetch = jest.fn().mockImplementation((url: string) =>
      url.endsWith('/ticket')
        ? Promise.resolve({
            ok: status === 200,
            status,
            json: () => Promise.resolve({ path: '/preview/6080/~ticket/T2/' }),
          })
        : other(url)
    );
    render(<ComputerPreview />);
    await user.click(screen.getByTitle(/vnc viewer/i));

    expect(await screen.findByRole('alert')).toHaveTextContent('HTTP 401');
    expect(screen.queryByTitle('VNC Viewer')).not.toBeInTheDocument();

    status = 200;
    await user.click(screen.getByRole('button', { name: 'Try again' }));
    expect((await screen.findByTitle('VNC Viewer')).getAttribute('src')).toContain('~ticket/T2/');
  });

  it('buildVncUrl points noVNC WebSocket at the proxied prefix', () => {
    const local = buildVncUrl('http://127.0.0.1:5700');
    expect(local).toContain('http://127.0.0.1:5700/preview/6080/vnc.html');
    expect(local).toContain(encodeURIComponent('preview/6080/websockify'));
    expect(local).not.toContain('/api/v2/preview/');

    const cloud = buildVncUrl('https://fleet.gptme.ai/api/v1/instances/abc');
    expect(cloud).toContain('https://fleet.gptme.ai/api/v1/instances/abc/preview/6080/vnc.html');
    expect(cloud).toContain(encodeURIComponent('api/v1/instances/abc/preview/6080/websockify'));
  });

  it('returns to screenshot view when back button is clicked in VNC mode', async () => {
    const user = userEvent.setup();
    mockFetch(200);
    render(<ComputerPreview />);

    await user.click(screen.getByTitle(/vnc viewer/i));
    expect((await screen.findByTitle('VNC Viewer')).tagName).toBe('IFRAME');

    await user.click(screen.getByTitle('Back to screenshot view'));
    await waitFor(() => {
      expect(screen.queryByTitle('VNC Viewer')).not.toBeInTheDocument();
    });
  });
});
