import { conversations$, setExecutingTool } from '@/stores/conversations';
import type { ToolConfirmResult } from '@/utils/api';

// Reconcile the visible execution card with an authoritative executing-ID list.
// Retain the card when its tool is still running; retire it when the tool
// finished while we were away. An id with no visible card is left unavailable
// (no tool name can be derived from an ID alone).
export const reconcileExecutingTool = (conversationId: string, executingTools: string[]) => {
  const visible = conversations$.get(conversationId)?.executingTool.peek();
  if (visible && !executingTools.includes(visible.id)) {
    setExecutingTool(conversationId, null, null);
  }
};

export const toAnnouncedTool = (tool: ToolConfirmResult['pendingTools'][number]) => ({
  id: tool.tool_id,
  tooluse: tool.tooluse,
  auto: tool.auto_confirm,
});
