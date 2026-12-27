/**
 * A job with the tab closed stops at the first tool that needs an answer. The
 * approval card says so, and which choice lets the job go on without the user.
 */
import '@testing-library/jest-dom';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { observable } from '@legendapp/state';
import { InlineToolConfirmation } from '../InlineToolConfirmation';
import type { ExecutingTool, PendingTool } from '@/stores/conversations';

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
    const status = screen.getByText(/Waiting for your answer/);
    expect(status).toHaveTextContent('Waiting for your answer');
    expect(status).toHaveTextContent('also with the tab closed');
    expect(status).toHaveTextContent('Accept for this session lets the job go on');
  });

  it('does not offer a choice that is not there', () => {
    renderCard(undefined);
    expect(screen.getByText(/Waiting for your answer/)).toHaveTextContent(
      'Waiting for your answer'
    );
    expect(screen.getByText(/Waiting for your answer/)).not.toHaveTextContent(
      'Accept for this session'
    );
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
