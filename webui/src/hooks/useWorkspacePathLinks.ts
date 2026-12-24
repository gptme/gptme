import { useCallback, useEffect, useRef, type RefObject } from 'react';
import type { Observable } from '@legendapp/state';
import { useObserveEffect } from '@legendapp/state/react';
import { useApi } from '@/contexts/ApiContext';
import type { Message, StreamingMessage } from '@/types/conversation';
import type { FileType } from '@/types/workspace';
import { workspaceNavigateTo$ } from '@/stores/workspaceExplorer';
import { rightSidebarActiveTab$, rightSidebarVisible$ } from '@/stores/sidebar';
import { useWorkspaceApi } from '@/utils/workspaceApi';
import { linkWorkspacePaths } from '@/utils/workspacePathLinks';

interface Options {
  message$: Observable<Message | StreamingMessage>;
  /** Changes when native tool calls are recognized, which rebuilds the content. */
  knownCallIds$: Observable<ReadonlySet<string>>;
  contentRef: RefObject<HTMLDivElement | null>;
  conversationId: string;
  serverId?: string;
}

/**
 * Make the workspace file paths in a finished assistant message open in the side
 * panel. Returns a function to call when the content node is mounted again.
 */
export function useWorkspacePathLinks({
  message$,
  knownCallIds$,
  contentRef,
  conversationId,
  serverId,
}: Options): () => void {
  const { getClient } = useApi();
  const client = getClient(serverId);
  const { listWorkspace } = useWorkspaceApi(serverId);
  const run = useRef(0);
  // Lookups for the current content, so rebuilding the same message asks nothing again.
  const lookups = useRef<{
    content: string;
    dirs: Map<string, Promise<FileType[]>>;
    roots?: Promise<string[]>;
  } | null>(null);

  const link = useRef<(isCurrent: () => boolean) => void>(() => {});
  link.current = (isCurrent) => {
    const root = contentRef.current;
    const message = message$.peek();
    // Without a layout that hosts the side panel there is nowhere to open a file.
    if (!root?.closest('[data-tool-panel-host]') || message?.role !== 'assistant') return;
    const content = message.content;
    if (lookups.current?.content !== content) lookups.current = { content, dirs: new Map() };
    const cache = lookups.current;
    void linkWorkspacePaths(root, {
      isCurrent,
      listDirectory: (dir) => {
        let known = cache.dirs.get(dir);
        if (!known) {
          known = listWorkspace(conversationId, dir, true);
          cache.dirs.set(dir, known);
          // Remember only listings that worked: a transient failure must be retried.
          known.catch(() => {
            if (cache.dirs.get(dir) === known) cache.dirs.delete(dir);
          });
        }
        return known;
      },
      getWorkspaceRoots: () => {
        if (!cache.roots) {
          const roots = client
            .getChatConfig(conversationId)
            .then(({ chat, workspace_path }) =>
              [chat.workspace, workspace_path].filter((root) => root !== undefined)
            );
          cache.roots = roots;
          roots.catch(() => {
            if (cache.roots === roots) cache.roots = undefined;
          });
        }
        return cache.roots;
      },
      onOpen: ({ dir, name }) => {
        workspaceNavigateTo$.set({
          path: dir,
          root: 'workspace',
          selectName: name,
          source: { conversationId, serverId },
        });
        rightSidebarVisible$.set(true);
        rightSidebarActiveTab$.set('workspace');
      },
    });
  };

  // Deferred so it runs after the renderer's own effects have written the content.
  const schedule = useCallback(() => {
    const id = ++run.current;
    setTimeout(() => {
      if (id === run.current) link.current(() => id === run.current);
    }, 0);
  }, []);

  useObserveEffect(() => {
    message$.content.get();
    knownCallIds$.get();
    const isComplete = (message$ as Observable<StreamingMessage>).isComplete.get();
    if (isComplete !== false) schedule();
  });
  useEffect(
    () => () => {
      run.current++;
    },
    []
  );

  return useCallback(() => {
    const message = message$.peek();
    if (message && (!('isComplete' in message) || message.isComplete)) schedule();
  }, [message$, schedule]);
}
