import '@testing-library/jest-dom';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { CloudSignInEndedBanner } from '../CloudSignInEndedBanner';
import { takeCloudSignInStarted } from '@/utils/cloudSignIn';
import { invokeTauri } from '@/utils/tauri';

jest.mock('@/utils/tauri', () => ({
  ...jest.requireActual('@/utils/tauri'),
  invokeTauri: jest.fn(),
}));
const invoke = invokeTauri as jest.Mock;

it('opens the sign-in in the browser and remembers that it was asked for', async () => {
  invoke.mockResolvedValue(undefined);
  render(<CloudSignInEndedBanner />);
  expect(screen.getByRole('status')).toHaveTextContent('Your gptme.ai sign-in has ended.');
  fireEvent.click(screen.getByRole('button', { name: 'Sign in' }));
  await waitFor(() =>
    expect(invoke).toHaveBeenCalledWith('plugin:opener|open_url', {
      url: 'https://gptme.ai/authorize',
    })
  );
  expect(takeCloudSignInStarted()).toBe(true);
});

it('gives the address when no browser opens', async () => {
  invoke.mockRejectedValue(new Error('no browser'));
  render(<CloudSignInEndedBanner />);
  fireEvent.click(screen.getByRole('button', { name: 'Sign in' }));
  expect(await screen.findByText(/Open https:\/\/gptme.ai\/authorize to sign in/)).toBeVisible();
});
