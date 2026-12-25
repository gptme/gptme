/**
 * A job with the tab closed stops at the first tool that needs an answer. The
 * page says so: the composer names the wait instead of spinning, and the
 * approval card says which choice lets the job go on without the user.
 */
import '@testing-library/jest-dom';
import { render, screen } from '@testing-library/react';
import { observable } from '@legendapp/state';
import { SubmitButton } from '../ChatInputControls';
import { InlineToolConfirmation } from '../InlineToolConfirmation';
import type { ExecutingTool, PendingTool } from '@/stores/conversations';

describe('composer while a tool waits for an answer', () => {
  it('says it waits for the user and does not spin', () => {
    render(<SubmitButton isBusy="you" isDisabled={false} hasText={false} />);

    expect(screen.getByRole('status')).toHaveTextContent('Waiting for your answer');
    const stop = screen.getByRole('button', { name: 'Stop generation' });
    expect(stop).toBeEnabled();
    expect(stop.className).not.toMatch(/animate-/);
    expect(stop.querySelector('.animate-spin')).toBeNull();
  });

  it('still spins while the model works', () => {
    render(<SubmitButton isBusy={true} isDisabled={false} hasText={false} />);

    expect(screen.queryByRole('status')).toBeNull();
    expect(
      screen.getByRole('button', { name: 'Stop generation' }).querySelector('.animate-spin')
    ).not.toBeNull();
  });

  it('queues typed text, as before', () => {
    render(<SubmitButton isBusy="you" isDisabled={false} hasText={true} />);

    expect(screen.queryByRole('status')).toBeNull();
    expect(screen.getByRole('button', { name: 'Queue message' })).toBeEnabled();
  });
});

describe('approval card', () => {
  const renderCard = (onAcceptSession?: jest.Mock) => {
    const pending: PendingTool = {
      id: 'tool-1',
      tooluse: { tool: 'shell', args: [], content: 'ls' },
    };
    render(
      <InlineToolConfirmation
        pendingTool$={observable<PendingTool | null>(pending)}
        executingTool$={observable<ExecutingTool | null>(null)}
        onConfirm={jest.fn()}
        onEdit={jest.fn()}
        onSkip={jest.fn()}
        onAuto={jest.fn()}
        onAcceptSession={onAcceptSession}
      />
    );
  };

  it('says that Accept for this session lets the job go on with the tab closed', () => {
    renderCard(jest.fn());
    expect(screen.getByText(/also with the tab closed/)).toBeVisible();
  });

  it('does not mention it where that choice is not offered', () => {
    renderCard(undefined);
    expect(screen.queryByText(/also with the tab closed/)).toBeNull();
  });
});
