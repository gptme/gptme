import type { FC } from 'react';
import {
  CheckCircle,
  Clock,
  Hand,
  MessageSquare,
  RefreshCw,
  XCircle,
  type LucideIcon,
} from 'lucide-react';
import type { Task } from '@/types/task';

interface TaskState {
  label: string;
  Icon: LucideIcon;
  color: string;
  spin?: boolean;
}

const WORKING: TaskState = {
  label: 'Working',
  Icon: RefreshCw,
  color: 'text-blue-600 dark:text-blue-400',
  spin: true,
};

/** What to tell the user about a task: what its conversation does, unless its pull request is over. */
export function taskState({ status, activity }: Pick<Task, 'status' | 'activity'>): TaskState {
  if (activity === 'working') return WORKING;
  if (activity === 'waiting') {
    return { label: 'Waits for you', Icon: Hand, color: 'text-yellow-700 dark:text-yellow-400' };
  }
  switch (status) {
    case 'active':
      return WORKING;
    case 'completed':
      return {
        label: 'Completed',
        Icon: CheckCircle,
        color: 'text-green-700 dark:text-green-400',
      };
    case 'failed':
      return { label: 'Failed', Icon: XCircle, color: 'text-red-600 dark:text-red-400' };
    case 'pending':
      if (activity === 'answered') {
        return {
          label: 'Answered',
          Icon: MessageSquare,
          color: 'text-green-700 dark:text-green-400',
        };
      }
      return {
        label: activity === 'unanswered' ? 'No answer yet' : 'Pending',
        Icon: Clock,
        color: 'text-yellow-700 dark:text-yellow-400',
      };
  }
}

export const TaskStateIcon: FC<{ task: Task; className: string }> = ({ task, className }) => {
  const { label, Icon, color, spin } = taskState(task);
  return (
    <Icon
      role="img"
      aria-label={label}
      className={`shrink-0 ${className} ${color} ${spin ? 'animate-spin' : ''}`}
    />
  );
};
