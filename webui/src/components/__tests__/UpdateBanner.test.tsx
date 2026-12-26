import { render, screen, fireEvent, waitFor, act } from '@testing-library/react';
import { UpdateBanner } from '../UpdateBanner';
import * as tauri from '@/utils/tauri';

describe('UpdateBanner', () => {
  afterEach(() => {
    jest.restoreAllMocks();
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
});
