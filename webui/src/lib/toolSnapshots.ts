import { conversations$, setExecutingTool, updateConversation } from '@/stores/conversations';
import { isTurnRunning } from '@/utils/turnState';
import type { ApiClient, ToolConfirmResult } from '@/utils/api';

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

type StreamCallbacks = Parameters<ApiClient['subscribeToEvents']>[1];
type ToolSnapshot = Pick<
  Parameters<NonNullable<StreamCallbacks['onToolState']>>[0],
  'generating' | 'pendingTools' | 'executingTools'
>;

/**
 * Keep `toolTurnOpen` in step with the event stream, for the tool card that stays
 * up between a turn's tools (gptme/gptme#5736). A turn opens with a reply or a
 * tool and closes with the step that leaves no tool to run. A server snapshot
 * decides on (re)connect, when either end may have been missed, and when nothing
 * follows a reply or a tool: an open turn holds back every queued message.
 */
const TURN_SILENCE_MS = 5000;
export const trackToolTurn = (
  api: Pick<ApiClient, 'subscribeToEvents' | 'refreshEventState'>,
  // True from a local Stop until the server settles it.
  stopUnsettled: { readonly current: boolean }
) => ({
  subscribeToEvents: (id: string, callbacks: StreamCallbacks) => {
    let silence: ReturnType<typeof setTimeout> | undefined;
    const setOpen = (toolTurnOpen: boolean) => {
      clearTimeout(silence);
      updateConversation(id, { toolTurnOpen });
    };
    const expectMore = () => {
      clearTimeout(silence);
      silence = setTimeout(() => {
        const state = conversations$.get(id)?.peek();
        if (!state || state.isGenerating || state.executingTool || !isTurnRunning(state)) return;
        // Best effort: the next handshake settles it too.
        void api.refreshEventState(id)?.catch(() => {});
      }, TURN_SILENCE_MS);
    };
    const fromSnapshot = (state: ToolSnapshot) => {
      const open =
        state.generating || state.pendingTools.length > 0 || !!state.executingTools?.length;
      // It may be older than a Stop, so until that is settled it can only close the turn.
      if (!open || !stopUnsettled.current) setOpen(open);
    };
    return api.subscribeToEvents(id, {
      ...callbacks,
      onMessageStart: () => {
        callbacks.onMessageStart();
        // Stays false when the reply was stopped before it began.
        setOpen(!!conversations$.get(id)?.isGenerating.peek());
      },
      onToolExecuting: (toolId) => {
        callbacks.onToolExecuting(toolId);
        setOpen(true);
      },
      onMessageComplete: (message) => {
        callbacks.onMessageComplete(message);
        expectMore();
      },
      onToolComplete: (toolId, durationMs, success) => {
        callbacks.onToolComplete?.(toolId, durationMs, success);
        expectMore();
      },
      onStepComplete: () => {
        callbacks.onStepComplete?.();
        const state = conversations$.get(id)?.peek();
        if (!state?.pendingTool && !state?.executingTool && !state?.announcedTools?.length) {
          setOpen(false);
        }
      },
      onInterrupted: (message) => {
        callbacks.onInterrupted(message);
        setOpen(false);
      },
      onError: (error, message) => {
        callbacks.onError(error, message);
        setOpen(false);
      },
      onToolState: (state) => {
        callbacks.onToolState?.(state);
        fromSnapshot(state);
      },
      onReconnectState: (state) => {
        callbacks.onReconnectState?.(state);
        fromSnapshot(state);
      },
    });
  },
});
