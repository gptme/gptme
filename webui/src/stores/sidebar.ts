import { type Agent } from '@/utils/workspaceUtils';
import type { ToolUse } from '@/types/conversation';
import type { RightSidebarPanelId } from '@/types/sidebar';
import { observable } from '@legendapp/state';
import type { ImperativePanelHandle } from 'react-resizable-panels';

export const leftSidebarVisible$ = observable(false);
const LEFT_COLLAPSED_KEY = 'gptme-conversations-collapsed';

function readLeftCollapsed(): boolean {
  try {
    return localStorage.getItem(LEFT_COLLAPSED_KEY) === 'true';
  } catch {
    return false;
  }
}

// Desktop preference is separate from the mobile sheet's transient visibility.
export const leftSidebarCollapsed$ = observable(readLeftCollapsed());
leftSidebarCollapsed$.onChange(({ value }) => {
  try {
    localStorage.setItem(LEFT_COLLAPSED_KEY, String(value));
  } catch {
    // Keep the layout usable when storage is unavailable.
  }
});
export const rightSidebarVisible$ = observable(true);
export const rightSidebarCollapsed$ = observable(false);
export const rightSidebarActiveTab$ = observable<RightSidebarPanelId | null>(null);

/** The step group currently shown in the right-hand "step" panel. */
export const selectedStep$ = observable<{ conversationId: string; groupId: number } | null>(null);
/** Per-conversation `groupId -> absolute message indices`, published by ConversationContent. */
export const stepGroupMembers$ = observable<Record<string, Record<number, number[]>>>({});

/**
 * A single tool block (tool-use / tool output) currently shown in the "step" panel.
 * The text is a snapshot taken when the block was opened.
 */
export interface SelectedToolBlock {
  conversationId: string;
  /** Absolute log index of the message containing the block, when known */
  messageIndex?: number;
  /** Position of the block among the tool blocks of that message */
  blockIndex: number;
  /** The fence langtag, e.g. `shell`, `result`, `tool-call read` */
  lang: string;
  text: string;
  /** Completed tool calls reuse the decoded, copy-safe command preview. */
  toolUse?: ToolUse;
}
export const selectedToolBlock$ = observable<SelectedToolBlock | null>(null);

const stepGroupViews = new Map<string, number>();

/** Retain shared membership until the last view of this conversation goes away. */
export const retainStepGroupView = (conversationId: string) => {
  stepGroupViews.set(conversationId, (stepGroupViews.get(conversationId) ?? 0) + 1);
  return () => {
    const remaining = (stepGroupViews.get(conversationId) ?? 1) - 1;
    if (remaining > 0) {
      stepGroupViews.set(conversationId, remaining);
    } else {
      stepGroupViews.delete(conversationId);
      // React can release and re-retain the same conversation in one commit
      // (StrictMode or crossing the mobile breakpoint). Wait for its effects
      // to finish before treating it as navigation away from the conversation.
      queueMicrotask(() => {
        if (stepGroupViews.has(conversationId)) return;
        stepGroupMembers$[conversationId].delete();
        if (selectedToolBlock$.peek()?.conversationId === conversationId) {
          selectedToolBlock$.set(null);
        }
      });
    }
  };
};

/** True while the "step" panel is actually on screen. */
const stepPanelShown = () =>
  rightSidebarVisible$.peek() && rightSidebarActiveTab$.peek() === 'step';

// A snapshot must not outlive the panel: dismissing it (close button, mobile sheet swipe,
// desktop collapse) or switching tab drops the selection, so reopening never shows stale output.
const dropToolBlockWhenHidden = () => {
  if (!stepPanelShown()) selectedToolBlock$.set(null);
};
rightSidebarVisible$.onChange(dropToolBlockWhenHidden);
rightSidebarActiveTab$.onChange(dropToolBlockWhenHidden);

/** Open one tool block in the right panel instead of expanding it inside the transcript. */
export const openToolBlockInPanel = (block: SelectedToolBlock) => {
  selectedStep$.set(null);
  // Show the panel before selecting, so the hidden-panel cleanup above can't drop the selection.
  rightSidebarActiveTab$.set('step');
  rightSidebarVisible$.set(true);
  selectedToolBlock$.set(block);
};

/** Open a step group in the right panel instead of expanding it inside the transcript. */
export const openStepInPanel = (conversationId: string, groupId: number) => {
  selectedToolBlock$.set(null);
  selectedStep$.set({ conversationId, groupId });
  rightSidebarVisible$.set(true);
  rightSidebarActiveTab$.set('step');
};

/** Artifact the Artifacts panel should select next; consumed and cleared by the panel. */
export const artifactFocus$ = observable<{ conversationId: string; artifactId: string } | null>(
  null
);

/** Open the Artifacts panel, optionally selecting one artifact. */
export const openArtifactsPanel = (conversationId: string, artifactId?: string) => {
  artifactFocus$.set(artifactId ? { conversationId, artifactId } : null);
  rightSidebarVisible$.set(true);
  rightSidebarActiveTab$.set('artifacts');
};

/**
 * Open the step that contains a message, so the reader sees the call and its
 * result in the workspace without the chat scrolling. Falls back to the tool
 * activity panel when the message is not part of a collapsed step.
 */
export const openMessageInPanel = (conversationId: string, messageIndex: number | null) => {
  const groups = stepGroupMembers$[conversationId]?.peek() ?? {};
  const groupId =
    messageIndex === null
      ? undefined
      : Object.entries(groups).find(([, members]) => members.includes(messageIndex))?.[0];
  if (groupId !== undefined) {
    openStepInPanel(conversationId, Number(groupId));
  } else {
    rightSidebarVisible$.set(true);
    rightSidebarActiveTab$.set('tools');
  }
};

/** Agent whose runs the Subagents panel shows; null shows the list. */
export const selectedSubagent$ = observable<{ conversationId: string; agentId: string } | null>(
  null
);

/** Open the Subagents panel, optionally drilled into one agent. */
export const openSubagentsPanel = (conversationId: string, agentId?: string) => {
  selectedSubagent$.set(agentId ? { conversationId, agentId } : null);
  rightSidebarVisible$.set(true);
  rightSidebarActiveTab$.set('subagents');
};

// Workspace selection is shared by Tasks/Sessions/chat via useWorkspaceSelection.

// Selected agent for filtering conversations
export const selectedAgent$ = observable<Agent | null>(null);

let leftPanelRef: ImperativePanelHandle | null = null;
let rightPanelRef: ImperativePanelHandle | null = null;

export const setLeftPanelRef = (ref: ImperativePanelHandle | null) => {
  leftPanelRef = ref;
};

export const setRightPanelRef = (ref: ImperativePanelHandle | null) => {
  rightPanelRef = ref;
};

export const toggleLeftSidebar = () => {
  if (leftPanelRef) {
    // Desktop: toggle visibility using panel ref, collapsed state managed separately
    if (leftPanelRef.isCollapsed()) {
      leftPanelRef.expand();
    } else {
      leftPanelRef.collapse();
    }
  } else {
    // Mobile: toggle state directly
    leftSidebarVisible$.set(!leftSidebarVisible$.get());
  }
};

export const toggleLeftSidebarCollapsed = () => {
  const currentlyCollapsed = leftSidebarCollapsed$.get();
  leftSidebarCollapsed$.set(!currentlyCollapsed);

  // Directly control the panel
  if (leftPanelRef) {
    if (!currentlyCollapsed) {
      // Collapsing: set to collapsed size
      leftPanelRef.collapse();
    } else {
      // Expanding: set to normal size
      leftPanelRef.expand();
    }
  }
};

export const toggleRightSidebar = () => {
  if (rightPanelRef) {
    // Desktop: use panel ref
    if (rightPanelRef.isCollapsed()) {
      rightPanelRef.expand();
    } else {
      rightPanelRef.collapse();
    }
  } else {
    // Mobile: toggle state directly
    rightSidebarVisible$.set(!rightSidebarVisible$.get());
  }
};

export const toggleRightSidebarCollapsed = () => {
  rightSidebarCollapsed$.set(!rightSidebarCollapsed$.get());
};
