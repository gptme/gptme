import { conversations$ } from '@/stores/conversations';

export interface MutationBlockReason {
  title: string;
  description: string;
}

/**
 * Why an index-targeted mutation (edit, delete, rerun, regenerate, fork) must
 * not be sent right now, or null when it is safe.
 *
 * Edit, delete, rerun and regenerate send a bare index that the server applies
 * to main. While a backup branch is shown, that index names a message the user
 * never saw (#6147), so those actions are blocked. Fork sends the viewed branch
 * and passes `allowNonMainBranch`.
 */
export function positionalMutationBlockReason(
  conversationId: string,
  allowNonMainBranch = false
): MutationBlockReason | null {
  const conversation = conversations$.get(conversationId);
  const branch = conversation?.currentBranch.get() ?? 'main';
  if (!allowNonMainBranch && branch !== 'main') {
    return {
      title: 'Viewing a backup branch',
      description:
        'Messages on a backup branch are read-only. Switch back to main to edit them, or fork from here.',
    };
  }
  const log = conversation?.data.log.get() ?? [];
  if (
    conversation?.historyOrderUncertain.get() ||
    log.some(
      (message) =>
        message._status === 'pending' || (message._retry && message._retry.persistence !== 'saved')
    )
  ) {
    return {
      title: 'Message history not synchronized',
      description: 'Retry the unsaved message or refresh history before editing messages.',
    };
  }
  return null;
}
