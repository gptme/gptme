import type { ConversationState } from '@/stores/conversations';

/** True from a turn's first reply until its last step, also in the gaps between
 *  its steps, where the server refuses a new message. False while it waits for
 *  the user (approval, question). */
export function isTurnRunning(
  conv: Pick<
    ConversationState,
    'isGenerating' | 'executingTool' | 'toolTurnOpen' | 'pendingTool' | 'pendingElicitation'
  >
): boolean {
  const waitsForUser = !!conv.pendingTool || !!conv.pendingElicitation;
  return conv.isGenerating || !!conv.executingTool || (!!conv.toolTurnOpen && !waitsForUser);
}
