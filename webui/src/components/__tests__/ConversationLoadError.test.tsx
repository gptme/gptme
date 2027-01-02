import '@testing-library/jest-dom';
import { fireEvent, render, screen } from '@testing-library/react';
import type { CloudInstanceState } from '@/hooks/useCloudInstance';
import { ConversationLoadError } from '../ConversationLoadError';

describe('a chat that could not be loaded', () => {
  const [onRetry, onNewChat, wake] = [jest.fn(), jest.fn(), jest.fn()];
  const view = (state: CloudInstanceState | null, signInEnded = false) => (
    <ConversationLoadError
      error="Failed to fetch"
      signInEnded={signInEnded}
      cloudInstance={{ state, wake }}
      onRetry={onRetry}
      onNewChat={onNewChat}
    />
  );
  beforeEach(() => jest.clearAllMocks());

  it('offers to wake a sleeping instance, and loads the chat once it is awake', () => {
    const { rerender } = render(view('asleep'));
    expect(screen.queryByText('Failed to load conversation')).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Wake it up' }));
    expect(wake).toHaveBeenCalledTimes(1);
    rerender(view('waking'));
    expect(onRetry).not.toHaveBeenCalled();
    rerender(view(null));
    expect(onRetry).toHaveBeenCalledTimes(1);
  });

  it('asks for a new sign-in when that has ended', () => {
    render(view(null, true));
    expect(screen.getByRole('button', { name: 'Sign in' })).toBeInTheDocument();
  });

  it('offers to retry for every other reason, and does not do it by itself', () => {
    render(view(null));
    expect(screen.getByText('Failed to fetch')).toBeInTheDocument();
    expect(onRetry).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
    fireEvent.click(screen.getByRole('button', { name: 'New chat' }));
    expect([onRetry.mock.calls.length, onNewChat.mock.calls.length]).toEqual([1, 1]);
  });
});
