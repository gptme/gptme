import { render, screen, fireEvent, waitFor, act, cleanup } from '@testing-library/react';
import { UpdateBanner } from '../UpdateBanner';
import * as tauri from '@/utils/tauri';
import * as serverStatus from '@/hooks/useTauriServerStatus';
import { conversations$, type ConversationState } from '@/stores/conversations';
import { serverRegistry$ } from '@/stores/servers';

describe('UpdateBanner', () => {
  const appServer = (managesLocalServer: boolean) =>
    jest.spyOn(serverStatus, 'useTauriServerStatus').mockReturnValue({
      isLoading: false,
      managesLocalServer,
      serverStatus: {
        running: true,
        port: 5701,
        port_available: false,
        manages_local_server: managesLocalServer,
        existing_server_detected: !managesLocalServer,
        auth_token: null,
      },
    });

  beforeEach(() => {
    appServer(true);
  });

  afterEach(() => {
    cleanup();
    jest.restoreAllMocks();
    conversations$.set(new Map());
  });

  it.each([
    ['the server of the app', 'http://127.0.0.1:5701', true, true],
    ['a remote server', 'https://api.example.com', true, false],
    ['a server the app did not start', 'http://127.0.0.1:5701', false, false],
  ])('reports work on %s to the close question', async (_name, baseUrl, manages, running) => {
    appServer(manages);
    jest.spyOn(tauri, 'isTauriEnvironment').mockReturnValue(true);
    jest.spyOn(tauri, 'isTauriAndroid').mockReturnValue(false);
    jest.spyOn(tauri, 'listenTauri').mockResolvedValue(() => {});
    const invokeMock = jest.spyOn(tauri, 'invokeTauri').mockResolvedValue({
      current_version: '0.40.2',
      available: null,
      ready_version: '0.41.0',
    });
    const registry = serverRegistry$.peek();
    serverRegistry$.set({
      ...registry,
      activeServerId: 'other',
      servers: [...registry.servers, { ...registry.servers[0], id: 'work', baseUrl }],
    });
    conversations$.set(
      new Map([['chat', { serverId: 'work', isGenerating: true } as ConversationState]])
    );

    render(<UpdateBanner />);

    expect(await screen.findByRole('button', { name: 'Restart now' })).toBeInTheDocument();
    expect(invokeMock).toHaveBeenCalledWith('set_work_running', { running });
    expect(screen.queryAllByText(/Restarting now stops it/)).toHaveLength(running ? 1 : 0);
    cleanup();
    serverRegistry$.set(registry);
  });

  it('shows release notes, download progress, and Restart now / When I am done', async () => {
    jest.spyOn(tauri, 'isTauriEnvironment').mockReturnValue(true);
    jest.spyOn(tauri, 'isTauriAndroid').mockReturnValue(false);

    const listeners: Record<string, (payload: unknown) => void> = {};
    jest.spyOn(tauri, 'listenTauri').mockImplementation(async (event, cb) => {
      listeners[event] = cb as (payload: unknown) => void;
      return () => {};
    });

    const invokeMock = jest.spyOn(tauri, 'invokeTauri').mockImplementation(async (cmd) => {
      if (cmd === 'get_update_status') {
        return {
          current_version: '0.40.2',
          available: {
            version: '0.41.0',
            current_version: '0.40.2',
            notes: 'Window size is now saved. Updates show progress.',
          },
          ready_version: null,
        };
      }
      if (cmd === 'install_update') {
        act(() => {
          listeners['gptme-update-progress']?.({ downloaded: 50, total: 100 });
          listeners['gptme-update-ready']?.('0.41.0');
        });
      }
      return undefined;
    });

    render(<UpdateBanner />);

    expect(await screen.findByText('gptme v0.41.0 is available')).toBeInTheDocument();
    expect(
      screen.getByText('Window size is now saved. Updates show progress.')
    ).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Update' }));

    await waitFor(() => {
      expect(
        screen.getByText('gptme v0.41.0 is ready. It starts with the next restart.')
      ).toBeInTheDocument();
    });
    expect(screen.getByRole('button', { name: 'Restart now' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: "When I'm done" })).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Restart now' }));
    expect(invokeMock).toHaveBeenCalledWith('restart_app');
  });

  it('comes back when a later check finds the update that is ready', async () => {
    jest.spyOn(tauri, 'isTauriEnvironment').mockReturnValue(true);
    jest.spyOn(tauri, 'isTauriAndroid').mockReturnValue(false);
    const listeners: Record<string, (payload: unknown) => void> = {};
    jest.spyOn(tauri, 'listenTauri').mockImplementation(async (event, cb) => {
      listeners[event] = cb as (payload: unknown) => void;
      return () => {};
    });
    jest.spyOn(tauri, 'invokeTauri').mockResolvedValue({
      current_version: '0.40.2',
      available: null,
      ready_version: '0.41.0',
    });

    render(<UpdateBanner />);

    fireEvent.click(await screen.findByRole('button', { name: "When I'm done" }));
    expect(screen.queryByRole('button', { name: 'Restart now' })).not.toBeInTheDocument();
    act(() => listeners['gptme-update-ready']('0.41.0'));
    expect(screen.getByRole('button', { name: 'Restart now' })).toBeInTheDocument();
  });

  it('reads the status after the listeners are there', async () => {
    jest.spyOn(tauri, 'isTauriEnvironment').mockReturnValue(true);
    jest.spyOn(tauri, 'isTauriAndroid').mockReturnValue(false);
    const calls: string[] = [];
    jest.spyOn(tauri, 'listenTauri').mockImplementation(async (event) => {
      await Promise.resolve();
      calls.push(event);
      return () => {};
    });
    jest.spyOn(tauri, 'invokeTauri').mockImplementation(async (cmd) => {
      if (cmd === 'get_update_status') calls.push(cmd);
      return { current_version: '0.40.2', available: null, ready_version: null };
    });

    render(<UpdateBanner />);

    await waitFor(() => expect(calls).toContain('get_update_status'));
    expect(calls).toHaveLength(4);
    expect(calls[3]).toBe('get_update_status');
  });

  it('offers the restart again after a failed one', async () => {
    jest.spyOn(tauri, 'isTauriEnvironment').mockReturnValue(true);
    jest.spyOn(tauri, 'isTauriAndroid').mockReturnValue(false);
    jest.spyOn(tauri, 'listenTauri').mockResolvedValue(() => {});
    jest.spyOn(tauri, 'invokeTauri').mockImplementation(async (cmd) => {
      if (cmd === 'restart_app') throw new Error('declined');
      return { current_version: '0.40.2', available: null, ready_version: '0.41.0' };
    });

    render(<UpdateBanner />);

    fireEvent.click(await screen.findByRole('button', { name: 'Restart now' }));
    expect(await screen.findByText('declined')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Dismiss' }));
    expect(screen.getByRole('button', { name: 'Restart now' })).toBeInTheDocument();
  });
});
