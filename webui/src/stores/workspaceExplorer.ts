import { observable } from '@legendapp/state';

export type WorkspaceRoot = 'workspace' | 'attachments';

/** Request from another component to navigate the workspace explorer */
export interface WorkspaceNavigateRequest {
  path: string;
  root: WorkspaceRoot;
  /** File name inside `path` to select once the directory is listed */
  selectName?: string;
  /** Conversation that owns the file; in split view the panel may show another one. */
  source?: { conversationId: string; serverId?: string };
}

/**
 * When set, WorkspaceExplorer will navigate to this path on next render.
 * Set by ChatMessage "open in workspace" button; consumed by WorkspaceExplorer.
 * Reset to null after navigation is handled.
 */
export const workspaceNavigateTo$ = observable<WorkspaceNavigateRequest | null>(null);
