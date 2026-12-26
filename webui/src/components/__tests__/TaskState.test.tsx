import '@testing-library/jest-dom';
import { render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { TaskDetails } from '../TaskDetails';
import { taskState } from '../TaskState';
import type { Task } from '@/types/task';

jest.mock('../SuggestedActionsPanel', () => ({ SuggestedActionsPanel: () => null }));

const task: Task = {
  id: 'task-1',
  content: 'Add a price list',
  created_at: '2026-12-26T00:00:00Z',
  status: 'pending',
  target_type: 'pr',
  conversation_ids: ['task-1-0'],
  metadata: {},
  archived: false,
  workspace: '/home/me/shop',
};

const show = (changes: Partial<Task>) =>
  render(
    <MemoryRouter>
      <TaskDetails task={{ ...task, ...changes }} />
    </MemoryRouter>
  );

it.each([
  ['pending', 'working', 'Working'],
  ['pending', 'waiting', 'Waits for you'],
  ['pending', 'answered', 'Answered'],
  ['pending', 'unanswered', 'No answer yet'],
  ['pending', undefined, 'Pending'], // a server that doesn't send the activity
  ['pending', null, 'Pending'],
  ['completed', 'answered', 'Completed'], // its pull request is merged
  ['completed', 'working', 'Working'],
  ['failed', 'answered', 'Failed'],
] as const)('%s and %s reads "%s"', (status, activity, label) => {
  expect(taskState({ status, activity }).label).toBe(label);
});

it('says on the page that gptme has answered', () => {
  show({ activity: 'answered' });
  expect(screen.getByText('Answered')).toBeInTheDocument();
  expect(screen.getByText(/gptme has answered/)).toBeInTheDocument();
  expect(screen.queryByText(/pending/i)).not.toBeInTheDocument();
});

it('does not count modified files where there is no git', () => {
  const git = { branch: '', clean: false, files: [] };
  const { unmount } = show({ git: { ...git, error: 'Not a git repository' } });
  expect(screen.queryByText(/modified files/)).not.toBeInTheDocument();
  unmount();
  show({ git: { ...git, branch: 'main', files: ['a.txt'] } });
  expect(screen.getByText('1 modified files')).toBeInTheDocument();
});
