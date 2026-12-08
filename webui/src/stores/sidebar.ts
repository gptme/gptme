import { type Agent } from '@/utils/workspaceUtils';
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
      stepGroupMembers$[conversationId].delete();
    }
  };
};

/** Open a step group in the right panel instead of expanding it inside the transcript. */
export const openStepInPanel = (conversationId: string, groupId: number) => {
  selectedStep$.set({ conversationId, groupId });
  rightSidebarVisible$.set(true);
  rightSidebarActiveTab$.set('step');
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
