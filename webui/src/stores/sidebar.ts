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
export const rightSidebarOpenTabs$ = observable<RightSidebarPanelId[]>([]);
/** Optional URL requested from the workspace `+` launcher for the Browser tab. */
export const rightSidebarBrowserUrl$ = observable<string | null>(null);

// Keep the open-tabs list in sync when any caller activates a tab directly via rightSidebarActiveTab$.
rightSidebarActiveTab$.onChange(({ value }) => {
  if (value !== null) {
    const current = rightSidebarOpenTabs$.peek();
    if (!current.includes(value)) {
      rightSidebarOpenTabs$.set([...current, value]);
    }
  }
});

/** Open a right-sidebar panel as a tab (or focus it if already open) and show the sidebar. */
export const openRightSidebarTab = (panelId: RightSidebarPanelId) => {
  const current = rightSidebarOpenTabs$.peek();
  if (!current.includes(panelId)) {
    rightSidebarOpenTabs$.set([...current, panelId]);
  }
  rightSidebarActiveTab$.set(panelId);
  rightSidebarVisible$.set(true);
};

/** Close a right-sidebar tab. If it was active, focus an adjacent tab or hide the sidebar. */
export const closeRightSidebarTab = (panelId: RightSidebarPanelId) => {
  const current = rightSidebarOpenTabs$.peek();
  const idx = current.indexOf(panelId);
  const nextTabs = idx >= 0 ? [...current.slice(0, idx), ...current.slice(idx + 1)] : current;

  if (panelId === 'step') {
    selectedStep$.set(null);
    selectedToolBlock$.set(null);
  }

  rightSidebarOpenTabs$.set(nextTabs);

  if (rightSidebarActiveTab$.peek() === panelId) {
    if (nextTabs.length > 0) {
      const nextIndex = idx >= 0 ? Math.min(idx, nextTabs.length - 1) : nextTabs.length - 1;
      rightSidebarActiveTab$.set(nextTabs[nextIndex]);
    } else {
      rightSidebarActiveTab$.set(null);
      rightSidebarVisible$.set(false);
    }
  }
};

/**
 * Mobile right-sheet open/close. Dismissing the Step sheet also drops its tab; otherwise a
 * dead Step tab (empty placeholder) would sit beside the next panel the user opens.
 */
export const setRightSidebarSheetOpen = (open: boolean) => {
  rightSidebarVisible$.set(open);
  // Also when Step is only a background tab: hiding the sheet already dropped its snapshot.
  if (!open && rightSidebarOpenTabs$.peek().includes('step')) {
    closeRightSidebarTab('step');
  }
};

/** Reorder open tabs in the right workspace. */
export const reorderRightSidebarTabs = (fromIndex: number, toIndex: number) => {
  const current = rightSidebarOpenTabs$.peek();
  if (
    fromIndex === toIndex ||
    fromIndex < 0 ||
    toIndex < 0 ||
    fromIndex >= current.length ||
    toIndex >= current.length
  ) {
    return;
  }
  const next = [...current];
  const [moved] = next.splice(fromIndex, 1);
  next.splice(toIndex, 0, moved);
  rightSidebarOpenTabs$.set(next);
};

/** Close all open right-sidebar tabs and hide the sidebar. */
export const closeAllRightSidebarTabs = () => {
  selectedStep$.set(null);
  selectedToolBlock$.set(null);
  rightSidebarOpenTabs$.set([]);
  rightSidebarActiveTab$.set(null);
  rightSidebarVisible$.set(false);
};

/** The step group currently shown in the right-hand "step" panel. */
export const selectedStep$ = observable<{ conversationId: string; groupId: number } | null>(null);
/** Per-conversation `groupId -> absolute message indices`, published by ConversationContent. */
export const stepGroupMembers$ = observable<Record<string, Record<number, number[]>>>({});
/** Final replies for those groups, using the same visibility rules as the transcript. */
export const stepGroupResponses$ = observable<Record<string, Record<number, number>>>({});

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
        stepGroupResponses$[conversationId].delete();
        if (selectedToolBlock$.peek()?.conversationId === conversationId) {
          selectedToolBlock$.set(null);
        }
      });
    }
  };
};

/** True while the "step" tab is open and the sidebar is on screen (it may be a background tab). */
const stepPanelAvailable = () =>
  rightSidebarVisible$.peek() && rightSidebarOpenTabs$.peek().includes('step');

// A snapshot must not outlive the panel: dismissing it (close button, mobile sheet swipe,
// desktop collapse) or closing its tab drops the selection, so reopening never shows stale output.
// Switching to another tab keeps it: the Step tab stays open and mounted in the background.
const dropToolBlockWhenHidden = () => {
  if (!stepPanelAvailable()) selectedToolBlock$.set(null);
};
// Hiding the sidebar (rail icon, desktop collapse, sheet swipe) drops the snapshot, so a Step tab
// that only showed it would reopen as an empty placeholder: close it too. Registered first, so it
// runs before the generic drop below.
rightSidebarVisible$.onChange(({ value }) => {
  if (!value && selectedToolBlock$.peek() && !selectedStep$.peek()) closeRightSidebarTab('step');
});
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
