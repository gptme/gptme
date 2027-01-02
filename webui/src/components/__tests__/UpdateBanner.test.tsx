import { render, screen, fireEvent, waitFor, act, cleanup } from '@testing-library/react';
import { UpdateBanner, type UpdateStatusResponse } from '../UpdateBanner';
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
    expect(calls).toHaveLength(6);
    expect(calls[5]).toBe('get_update_status');
  });

  it('uses the newer snapshot after an offer arrives during listener setup', async () => {
    jest.spyOn(tauri, 'isTauriEnvironment').mockReturnValue(true);
    jest.spyOn(tauri, 'isTauriAndroid').mockReturnValue(false);
    jest.spyOn(tauri, 'listenTauri').mockImplementation(async (event, cb) => {
      if (event === 'gptme-update-available') {
        // This listener is live, but ready is not registered yet. The install
        // completes before that listener is ready, so only the snapshot has it.
        (cb as (payload: unknown) => void)({
          version: '0.41.0',
          current_version: '0.40.2',
          notes: '',
        });
      }
      return () => {};
    });
    jest.spyOn(tauri, 'invokeTauri').mockResolvedValue({
      current_version: '0.40.2',
      available: null,
      ready_version: '0.41.0',
      installing: false,
      progress: null,
    } satisfies UpdateStatusResponse);

    render(<UpdateBanner />);

    expect(await screen.findByRole('button', { name: 'Restart now' })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Update' })).not.toBeInTheDocument();
  });

  it('clears a registration-time failure when the snapshot says a retry is ready', async () => {
    jest.spyOn(tauri, 'isTauriEnvironment').mockReturnValue(true);
    jest.spyOn(tauri, 'isTauriAndroid').mockReturnValue(false);
    jest.spyOn(tauri, 'listenTauri').mockImplementation(async (event, cb) => {
      if (event === 'gptme-update-failed') {
        // Retry finishes before the ready listener is registered.
        (cb as (payload: unknown) => void)('Failed to install update: disk full.');
      }
      return () => {};
    });
    jest.spyOn(tauri, 'invokeTauri').mockResolvedValue({
      current_version: '0.40.2',
      available: null,
      ready_version: '0.41.0',
      installing: false,
      progress: null,
    } satisfies UpdateStatusResponse);

    render(<UpdateBanner />);

    expect(await screen.findByRole('button', { name: 'Restart now' })).toBeInTheDocument();
    expect(screen.queryByText('Update failed')).not.toBeInTheDocument();
  });

  it('keeps a failure received while a ready snapshot is on its way', async () => {
    jest.spyOn(tauri, 'isTauriEnvironment').mockReturnValue(true);
    jest.spyOn(tauri, 'isTauriAndroid').mockReturnValue(false);
    const listeners: Record<string, (payload: unknown) => void> = {};
    jest.spyOn(tauri, 'listenTauri').mockImplementation(async (event, cb) => {
      listeners[event] = cb as (payload: unknown) => void;
      return () => {};
    });
    let sendStatus: (status: UpdateStatusResponse) => void = () => {};
    const invokeMock = jest.spyOn(tauri, 'invokeTauri').mockImplementation((cmd) =>
      cmd === 'get_update_status'
        ? new Promise((resolve) => {
            sendStatus = resolve as typeof sendStatus;
          })
        : Promise.resolve(undefined)
    );
    render(<UpdateBanner />);
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith('get_update_status'));
    act(() => listeners['gptme-update-failed']('A newer install failed.'));
    await act(async () =>
      sendStatus({
        current_version: '0.40.2',
        available: null,
        ready_version: '0.41.0',
        installing: false,
        progress: null,
      })
    );
    expect(screen.getByText('A newer install failed.')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Restart now' })).not.toBeInTheDocument();
  });

  it('clears registration-time progress when the snapshot says the install ended', async () => {
    jest.spyOn(tauri, 'isTauriEnvironment').mockReturnValue(true);
    jest.spyOn(tauri, 'isTauriAndroid').mockReturnValue(false);
    jest.spyOn(tauri, 'listenTauri').mockImplementation(async (event, cb) => {
      if (event === 'gptme-update-progress') {
        // The failure happens before its listener is registered, so it is lost.
        (cb as (payload: unknown) => void)({ downloaded: 50, total: 100 });
      }
      return () => {};
    });
    const invokeMock = jest.spyOn(tauri, 'invokeTauri').mockResolvedValue({
      current_version: '0.40.2',
      available: { version: '0.41.0', current_version: '0.40.2', notes: '' },
      ready_version: null,
      installing: false,
      progress: null,
    } satisfies UpdateStatusResponse);

    render(<UpdateBanner />);

    expect(await screen.findByRole('button', { name: 'Update' })).toBeInTheDocument();
    expect(screen.queryByRole('progressbar')).not.toBeInTheDocument();
    expect(invokeMock).not.toHaveBeenCalledWith('install_update');
  });

  it('clears a registration-time offer when the snapshot says it was withdrawn', async () => {
    jest.spyOn(tauri, 'isTauriEnvironment').mockReturnValue(true);
    jest.spyOn(tauri, 'isTauriAndroid').mockReturnValue(false);
    jest.spyOn(tauri, 'listenTauri').mockImplementation(async (event, cb) => {
      if (event === 'gptme-update-available') {
        // Withdrawal happens before its listener is registered, so it is lost.
        (cb as (payload: unknown) => void)({
          version: '0.41.0',
          current_version: '0.40.2',
          notes: '',
        });
      }
      return () => {};
    });
    const invokeMock = jest.spyOn(tauri, 'invokeTauri').mockResolvedValue({
      current_version: '0.40.2',
      available: null,
      ready_version: null,
      installing: false,
      progress: null,
    } satisfies UpdateStatusResponse);

    render(<UpdateBanner />);

    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith('get_update_status'));
    expect(screen.queryByRole('status')).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Update' })).not.toBeInTheDocument();
  });

  it('keeps a withdrawal that arrives while the status is on its way', async () => {
    jest.spyOn(tauri, 'isTauriEnvironment').mockReturnValue(true);
    jest.spyOn(tauri, 'isTauriAndroid').mockReturnValue(false);
    const listeners: Record<string, (payload: unknown) => void> = {};
    jest.spyOn(tauri, 'listenTauri').mockImplementation(async (event, cb) => {
      listeners[event] = cb as (payload: unknown) => void;
      return () => {};
    });
    let sendStatus: (status: UpdateStatusResponse) => void = () => {};
    const invokeMock = jest.spyOn(tauri, 'invokeTauri').mockImplementation((cmd) =>
      cmd === 'get_update_status'
        ? new Promise((resolve) => {
            sendStatus = resolve as typeof sendStatus;
          })
        : Promise.resolve(undefined)
    );

    render(<UpdateBanner />);
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith('get_update_status'));
    // Rust sampled the offer, then a check withdrew it before the answer came.
    act(() => listeners['gptme-update-withdrawn'](null));
    await act(async () =>
      sendStatus({
        current_version: '0.40.2',
        available: { version: '0.41.0', current_version: '0.40.2', notes: '' },
        ready_version: null,
      })
    );

    expect(screen.queryByText('gptme v0.41.0 is available')).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Update' })).not.toBeInTheDocument();
  });

  it('shows a download that runs when the page is loaded again, and its failure', async () => {
    jest.spyOn(tauri, 'isTauriEnvironment').mockReturnValue(true);
    jest.spyOn(tauri, 'isTauriAndroid').mockReturnValue(false);
    const listeners: Record<string, (payload: unknown) => void> = {};
    jest.spyOn(tauri, 'listenTauri').mockImplementation(async (event, cb) => {
      listeners[event] = cb as (payload: unknown) => void;
      return () => {};
    });
    const invokeMock = jest.spyOn(tauri, 'invokeTauri').mockResolvedValue({
      current_version: '0.40.2',
      available: { version: '0.41.0', current_version: '0.40.2', notes: '' },
      ready_version: null,
      installing: true,
      progress: { downloaded: 50, total: 100 },
    } satisfies UpdateStatusResponse);

    render(<UpdateBanner />);

    expect(await screen.findByText('Downloading gptme v0.41.0 (50%)')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Update' })).not.toBeInTheDocument();
    act(() => listeners['gptme-update-progress']({ downloaded: 80, total: 100 }));
    expect(screen.getByText('Downloading gptme v0.41.0 (80%)')).toBeInTheDocument();

    // The install this page did not start fails.
    act(() => listeners['gptme-update-failed']('Failed to install update v0.41.0: disk full.'));
    expect(screen.getByText('Update failed')).toBeInTheDocument();
    expect(screen.getByText('Failed to install update v0.41.0: disk full.')).toBeInTheDocument();
    expect(invokeMock).not.toHaveBeenCalledWith('install_update');
  });

  it.each([true, false])(
    'keeps newer progress when the in-flight snapshot says installing=%s',
    async (installing) => {
      jest.spyOn(tauri, 'isTauriEnvironment').mockReturnValue(true);
      jest.spyOn(tauri, 'isTauriAndroid').mockReturnValue(false);
      const listeners: Record<string, (payload: unknown) => void> = {};
      jest.spyOn(tauri, 'listenTauri').mockImplementation(async (event, cb) => {
        listeners[event] = cb as (payload: unknown) => void;
        return () => {};
      });
      let sendStatus: (status: UpdateStatusResponse) => void = () => {};
      const invokeMock = jest.spyOn(tauri, 'invokeTauri').mockImplementation((cmd) =>
        cmd === 'get_update_status'
          ? new Promise((resolve) => {
              sendStatus = resolve as typeof sendStatus;
            })
          : Promise.resolve(undefined)
      );

      render(<UpdateBanner />);
      await waitFor(() => expect(invokeMock).toHaveBeenCalledWith('get_update_status'));
      act(() => listeners['gptme-update-progress']({ downloaded: 90, total: 100 }));
      await act(async () =>
        sendStatus({
          current_version: '0.40.2',
          available: { version: '0.41.0', current_version: '0.40.2', notes: '' },
          ready_version: null,
          installing,
          progress: installing ? { downloaded: 40, total: 100 } : null,
        })
      );

      // The event is newer than the status that was sampled before it.
      expect(screen.getByText('Downloading gptme v0.41.0 (90%)')).toBeInTheDocument();
    }
  );

  it('keeps an install started from a registration-time offer while status is pending', async () => {
    jest.spyOn(tauri, 'isTauriEnvironment').mockReturnValue(true);
    jest.spyOn(tauri, 'isTauriAndroid').mockReturnValue(false);
    jest.spyOn(tauri, 'listenTauri').mockImplementation(async (event, cb) => {
      if (event === 'gptme-update-available') {
        (cb as (payload: unknown) => void)({
          version: '0.41.0',
          current_version: '0.40.2',
          notes: '',
        });
      }
      return () => {};
    });
    let sendStatus: (status: UpdateStatusResponse) => void = () => {};
    const invokeMock = jest.spyOn(tauri, 'invokeTauri').mockImplementation((cmd) => {
      if (cmd === 'get_update_status') {
        return new Promise((resolve) => {
          sendStatus = resolve as typeof sendStatus;
        });
      }
      if (cmd === 'install_update') return new Promise(() => {});
      return Promise.resolve(undefined);
    });

    render(<UpdateBanner />);
    await waitFor(() => expect(invokeMock).toHaveBeenCalledWith('get_update_status'));
    fireEvent.click(screen.getByRole('button', { name: 'Update' }));
    expect(screen.getByRole('progressbar')).toBeInTheDocument();
    await act(async () =>
      sendStatus({
        current_version: '0.40.2',
        available: { version: '0.41.0', current_version: '0.40.2', notes: '' },
        ready_version: null,
        installing: false,
        progress: null,
      })
    );
    expect(screen.getByRole('progressbar')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Update' })).not.toBeInTheDocument();
  });

  describe('an event heard while the listeners are being set up', () => {
    const offer = { version: '0.41.0', current_version: '0.40.2', notes: '' };
    const idle: UpdateStatusResponse = {
      current_version: '0.40.2',
      available: null,
      ready_version: null,
      installing: false,
      progress: null,
    };
    const statuses: Record<string, UpdateStatusResponse> = {
      nothing: idle,
      offer: { ...idle, available: offer },
      installing: {
        ...idle,
        available: offer,
        installing: true,
        progress: { downloaded: 40, total: 100 },
      },
      ready: { ...idle, available: offer, ready_version: '0.41.0' },
    };
    const events: Record<string, unknown> = {
      'gptme-update-available': { ...offer, version: '0.40.9' },
      'gptme-update-withdrawn': null,
      'gptme-update-progress': { downloaded: 10, total: 100 },
      'gptme-update-failed': 'the connection was lost',
      'gptme-update-ready': '0.40.9',
    };

    async function show(status: UpdateStatusResponse, heard: string | null) {
      jest.spyOn(tauri, 'isTauriEnvironment').mockReturnValue(true);
      jest.spyOn(tauri, 'isTauriAndroid').mockReturnValue(false);
      const listeners: Record<string, (payload: unknown) => void> = {};
      jest.spyOn(tauri, 'listenTauri').mockImplementation(async (event, cb) => {
        listeners[event] = cb as (payload: unknown) => void;
        if (event === heard) listeners[event](events[event]);
        return () => {};
      });
      jest
        .spyOn(tauri, 'invokeTauri')
        .mockImplementation(async (cmd) => (cmd === 'get_update_status' ? status : undefined));
      const { container, unmount } = render(<UpdateBanner />);
      await act(async () => {
        await new Promise((resolve) => setTimeout(resolve, 0));
      });
      return { container, unmount, listeners };
    }

    for (const [name, status] of Object.entries(statuses)) {
      for (const event of Object.keys(events)) {
        // The status doesn't carry a failure, so one that nothing followed stays.
        const staysFailed =
          event === 'gptme-update-failed' && (name === 'nothing' || name === 'offer');
        it(`${event}, then status "${name}": ${staysFailed ? 'the failure stays' : 'the status wins'}`, async () => {
          const plain = await show(status, null);
          const expected = plain.container.innerHTML;
          plain.unmount();

          const { container } = await show(status, event);
          if (staysFailed) {
            expect(container).toHaveTextContent('Update failed');
          } else {
            expect(container.innerHTML).toBe(expected);
          }
        });
      }
    }

    it('shows a retry that another page starts after a failure', async () => {
      const { container, listeners } = await show(statuses.offer, 'gptme-update-failed');
      expect(container).toHaveTextContent('Update failed');
      act(() => listeners['gptme-update-progress']({ downloaded: 50, total: 100 }));
      expect(container).not.toHaveTextContent('Update failed');
      expect(container).toHaveTextContent('50%');
    });
  });

  it('restarts by itself only when no chat runs, waits for the user or goes on', async () => {
    jest.spyOn(tauri, 'isTauriEnvironment').mockReturnValue(true);
    jest.spyOn(tauri, 'isTauriAndroid').mockReturnValue(false);
    jest.spyOn(tauri, 'listenTauri').mockResolvedValue(() => {});
    const invokeMock = jest.spyOn(tauri, 'invokeTauri').mockResolvedValue({
      current_version: '0.40.2',
      available: null,
      ready_version: '0.41.0',
    });
    const chat = (state: Partial<ConversationState>) =>
      act(() => conversations$.set(new Map([['chat', state as ConversationState]])));
    chat({ isGenerating: true });
    render(<UpdateBanner />);
    fireEvent.click(await screen.findByRole('button', { name: "When I'm done" }));

    jest.useFakeTimers();
    try {
      const waiting = {
        pendingTool: {} as ConversationState['pendingTool'],
        pendingElicitation: {} as ConversationState['pendingElicitation'],
        announcedTools: [{}] as ConversationState['announcedTools'],
      };
      for (const [key, value] of Object.entries(waiting)) {
        chat({ isGenerating: false, [key]: value });
        act(() => jest.advanceTimersByTime(60_000));
        expect(invokeMock).not.toHaveBeenCalledWith('restart_app');
      }
      // A queued message starts the next turn a moment after the last one.
      chat({ isGenerating: false });
      act(() => jest.advanceTimersByTime(500));
      chat({ isGenerating: true });
      act(() => jest.advanceTimersByTime(60_000));
      expect(invokeMock).not.toHaveBeenCalledWith('restart_app');

      chat({ isGenerating: false });
      act(() => jest.advanceTimersByTime(2_000));
      expect(invokeMock).toHaveBeenCalledWith('restart_app');
    } finally {
      jest.useRealTimers();
    }
  });

  it('drops an old error when the update is ready after all', async () => {
    jest.spyOn(tauri, 'isTauriEnvironment').mockReturnValue(true);
    jest.spyOn(tauri, 'isTauriAndroid').mockReturnValue(false);
    const listeners: Record<string, (payload: unknown) => void> = {};
    jest.spyOn(tauri, 'listenTauri').mockImplementation(async (event, cb) => {
      listeners[event] = cb as (payload: unknown) => void;
      return () => {};
    });
    jest.spyOn(tauri, 'invokeTauri').mockImplementation(async (cmd) => {
      if (cmd === 'install_update') throw new Error('An update is already being installed.');
      return {
        current_version: '0.40.2',
        available: { version: '0.41.0', current_version: '0.40.2', notes: '' },
        ready_version: null,
      };
    });

    render(<UpdateBanner />);
    fireEvent.click(await screen.findByRole('button', { name: 'Update' }));
    expect(await screen.findByText('Update failed')).toBeInTheDocument();
    act(() => listeners['gptme-update-ready']('0.41.0'));
    expect(screen.queryByText('Update failed')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Restart now' })).toBeInTheDocument();
  });

  it('takes the offer away when a check finds the release gone', async () => {
    jest.spyOn(tauri, 'isTauriEnvironment').mockReturnValue(true);
    jest.spyOn(tauri, 'isTauriAndroid').mockReturnValue(false);
    const listeners: Record<string, (payload: unknown) => void> = {};
    jest.spyOn(tauri, 'listenTauri').mockImplementation(async (event, cb) => {
      listeners[event] = cb as (payload: unknown) => void;
      return () => {};
    });
    jest.spyOn(tauri, 'invokeTauri').mockResolvedValue({
      current_version: '0.40.2',
      available: { version: '0.41.0', current_version: '0.40.2', notes: '' },
      ready_version: null,
    });

    render(<UpdateBanner />);
    expect(await screen.findByText('gptme v0.41.0 is available')).toBeInTheDocument();
    act(() => listeners['gptme-update-withdrawn'](null));
    expect(screen.queryByText('gptme v0.41.0 is available')).not.toBeInTheDocument();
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
