/**
 * A job with the tab closed stops at the first tool that needs an answer. The
 * page says so: the composer stops spinning, and the approval card says it
 * waits and which choice lets the job go on without the user.
 */
import '@testing-library/jest-dom';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { observable } from '@legendapp/state';
import { SubmitButton } from '../ChatInputControls';
import { InlineToolConfirmation } from '../InlineToolConfirmation';
import type { ExecutingTool, PendingTool } from '@/stores/conversations';

describe('composer while a tool waits for an answer', () => {
  it('shows a still Stop, not a spinning one', () => {
    render(<SubmitButton isBusy="you" isDisabled={false} hasText={false} />);

    const stop = screen.getByRole('button', { name: 'Stop generation' });
    expect(stop).toBeEnabled();
    expect(stop.className).not.toMatch(/animate-/);
    expect(stop.querySelector('.animate-spin')).toBeNull();
  });

  it('still spins while the model works', () => {
    render(<SubmitButton isBusy={true} isDisabled={false} hasText={false} />);

    expect(
      screen.getByRole('button', { name: 'Stop generation' }).querySelector('.animate-spin')
    ).not.toBeNull();
  });

  it('queues typed text, as before', () => {
    render(<SubmitButton isBusy="you" isDisabled={false} hasText={true} />);

    expect(screen.getByRole('button', { name: 'Queue message' })).toBeEnabled();
  });
});

describe('approval card', () => {
  const renderCard = (onAcceptSession?: jest.Mock, onConfirm: jest.Mock = jest.fn()) => {
    const pending: PendingTool = {
      id: 'tool-1',
      tooluse: { tool: 'shell', args: [], content: 'ls' },
    };
    render(
      <InlineToolConfirmation
        pendingTool$={observable<PendingTool | null>(pending)}
        executingTool$={observable<ExecutingTool | null>(null)}
        onConfirm={onConfirm}
        onEdit={jest.fn()}
        onSkip={jest.fn()}
        onAuto={jest.fn()}
        onAcceptSession={onAcceptSession}
      />
    );
  };

  it('says it waits for an answer and which choice lets the job go on', () => {
    renderCard(jest.fn());
    const status = screen.getByRole('status');
    expect(status).toHaveTextContent('Waiting for your answer');
    expect(status).toHaveTextContent('also with the tab closed');
    expect(status).toHaveTextContent('Accept for this session lets the job go on');
  });

  it('does not offer a choice that is not there', () => {
    renderCard(undefined);
    expect(screen.getByRole('status')).toHaveTextContent('Waiting for your answer');
    expect(screen.getByRole('status')).not.toHaveTextContent('Accept for this session');
  });

  it('stops saying it waits once the user has answered', async () => {
    let release: () => void = () => {};
    const onConfirm = jest.fn(() => new Promise<void>((r) => (release = r)));
    renderCard(jest.fn(), onConfirm);
    fireEvent.click(screen.getByRole('button', { name: /execute/i }));
    await waitFor(() => expect(screen.queryByText(/Waiting for your answer/)).toBeNull());
    await act(async () => release());
  });
});
