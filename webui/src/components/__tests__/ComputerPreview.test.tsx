import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { buildVncUrl, ComputerPreview } from '../ComputerPreview';

// Mock useApi so we don't need the full ApiContext tree
jest.mock('@/contexts/ApiContext', () => ({
  useApi: () => ({
    api: { authHeader: null },
    connectionConfig: { baseUrl: 'http://127.0.0.1:5700' },
  }),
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
    const permissions = {
      screen_recording: 'denied',
      accessibility: 'denied',
      app: 'gptme',
      can_request: true,
    };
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
      if (url.endsWith('/permissions/screen_recording')) {
        permissions.screen_recording = 'allowed';
        return { ok: true, json: async () => ({ state: 'allowed' }) };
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
    expect(fetch).toHaveBeenCalledWith(
      expect.stringMatching(/\/permissions\/screen_recording$/),
      expect.objectContaining({ method: 'POST' })
    );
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

  it('switches to VNC iframe when VNC button is clicked', async () => {
    const user = userEvent.setup();
    mockFetch(200);
    render(<ComputerPreview />);

    // The VNC button is always present in the toolbar
    const vncButton = screen.getByTitle(/vnc viewer/i);
    await user.click(vncButton);

    const iframe = screen.getByTitle('VNC Viewer');
    expect(iframe).toBeInTheDocument();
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
    expect(screen.getByTitle('VNC Viewer').tagName).toBe('IFRAME');

    await user.click(screen.getByTitle('Back to screenshot view'));
    await waitFor(() => {
      expect(screen.queryByTitle('VNC Viewer')).not.toBeInTheDocument();
    });
  });
});
