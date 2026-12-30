import '@testing-library/jest-dom';
import { render, screen } from '@testing-library/react';
import { SuggestedActionsTips } from '../SuggestedActionsTips';

it('does not claim that a pending task is running', () => {
  render(
    <SuggestedActionsTips
      task={{
        id: 'task-1',
        content: 'Add a price list',
        created_at: '2026-12-25T00:00:00Z',
        status: 'pending',
        target_type: 'pr',
        conversation_ids: ['task-1-0'],
        metadata: {},
        archived: false,
      }}
    />
  );

  expect(screen.queryByText(/in progress/)).not.toBeInTheDocument();
  expect(screen.getByText(/send a message to go on/)).toBeInTheDocument();
});
