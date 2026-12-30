import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { AboutSettings } from '../settings/AboutSettings';
import * as tauri from '@/utils/tauri';

describe('AboutSettings', () => {
  afterEach(() => {
    jest.restoreAllMocks();
  });

  it('shows app version and check-for-updates error on desktop Tauri', async () => {
    jest.spyOn(tauri, 'isTauriEnvironment').mockReturnValue(true);
    jest.spyOn(tauri, 'isTauriAndroid').mockReturnValue(false);
    jest.spyOn(tauri, 'invokeTauri').mockImplementation(async (cmd) => {
      if (cmd === 'get_app_version') return '0.40.2';
      if (cmd === 'check_for_update') throw new Error('Update check failed: builder error');
      return undefined;
    });

    render(
      <AboutSettings serverVersion="0.40.2" onRerunSetup={jest.fn()} onResetSettings={jest.fn()} />
    );

    expect(await screen.findByText('App v0.40.2')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /check for updates/i }));
    await waitFor(() => {
      expect(screen.getByText('Update check failed: builder error')).toBeInTheDocument();
    });
  });

  it('says that an update already waits for the restart', async () => {
    jest.spyOn(tauri, 'isTauriEnvironment').mockReturnValue(true);
    jest.spyOn(tauri, 'isTauriAndroid').mockReturnValue(false);
    jest.spyOn(tauri, 'invokeTauri').mockImplementation(async (cmd) => {
      if (cmd === 'check_for_update') {
        return { available: false, ready: true, current_version: '0.40.2', version: '0.41.0' };
      }
      return '0.40.2';
    });

    render(
      <AboutSettings serverVersion="0.40.2" onRerunSetup={jest.fn()} onResetSettings={jest.fn()} />
    );

    fireEvent.click(await screen.findByRole('button', { name: /check for updates/i }));
    expect(
      await screen.findByText('v0.41.0 is ready. It starts with the next restart.')
    ).toBeInTheDocument();
  });

  it('shows release download link on Android Tauri', async () => {
    jest.spyOn(tauri, 'isTauriEnvironment').mockReturnValue(true);
    jest.spyOn(tauri, 'isTauriAndroid').mockReturnValue(true);
    jest.spyOn(tauri, 'invokeTauri').mockResolvedValue('0.40.2');

    render(
      <AboutSettings serverVersion="0.40.2" onRerunSetup={jest.fn()} onResetSettings={jest.fn()} />
    );

    expect(
      await screen.findByText(/Android builds do not update automatically/i)
    ).toBeInTheDocument();
    expect(screen.getByRole('link', { name: /download newer releases/i })).toHaveAttribute(
      'href',
      'https://github.com/gptme/gptme/releases/latest'
    );
  });
});
