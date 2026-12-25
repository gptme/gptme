import { type FC, useState, useRef, useEffect, useCallback } from 'react';
import { createPortal } from 'react-dom';
import { useNavigate } from 'react-router-dom';
import { useQueryClient } from '@tanstack/react-query';
import { toast } from 'sonner';
import { ChevronDown, Columns2, GitFork, Link2, Pencil, Star, Trash2 } from 'lucide-react';
import { Button } from '@/components/ui/button';
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu';
import { useConversationName } from '@/components/ConversationItem';
import { DeleteConversationConfirmationDialog } from '@/components/DeleteConversationConfirmationDialog';
import { useApi } from '@/contexts/ApiContext';
import { useConversationMetadata } from '@/hooks/useConversationMetadata';
import { conversationsQueryKey } from '@/hooks/useConversationsInfiniteQuery';
import { getClientForServer } from '@/stores/serverClients';
import { conversations$, toAbsoluteIndex } from '@/stores/conversations';
import { useMenuBarTitleSlot } from '@/stores/menuBarTitleSlot';
import { serverRegistry$ } from '@/stores/servers';
import { chatRoute } from '@/utils/routes';
import type { ConversationSummary } from '@/types/conversation';

interface Props {
  conversation: ConversationSummary;
  /** Owning server, when it differs from the active one. */
  serverId?: string;
  onOpenInSplitView: () => void;
}

/**
 * Title row above the chat: the conversation name, and a chevron that opens
 * the session actions directly below it. Replaces the split-only strip, so the
 * title is visible above the conversation instead of only in the sidebar.
 */
export const ConversationTitleBar: FC<Props> = ({ conversation, serverId, onOpenInSplitView }) => {
  const { api } = useApi();
  const queryClient = useQueryClient();
  const navigate = useNavigate();
  const { toggleStar } = useConversationMetadata();
  const owned = { ...conversation, serverId: serverId ?? conversation.serverId };
  const name = useConversationName(owned) ?? '';
  const readOnly = Boolean(conversation.readonly);
  const titleSlot = useMenuBarTitleSlot();

  const [renaming, setRenaming] = useState(false);
  const [renameValue, setRenameValue] = useState(name);
  const [starred, setStarred] = useState<boolean>(conversation.starred ?? false);
  const [deleteOpen, setDeleteOpen] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const committedRef = useRef(false);

  useEffect(() => setStarred(conversation.starred ?? false), [conversation.starred]);
  useEffect(() => {
    if (renaming) inputRef.current?.select();
  }, [renaming]);

  // Same ownership rule as the sidebar: a conversation that belongs to a
  // server which has disappeared must not be mutated on the active one.
  const owner = owned.serverId ? getClientForServer(owned.serverId) : api;

  const invalidateList = useCallback(async () => {
    if (!owner) return;
    await queryClient.invalidateQueries({
      queryKey:
        owner === api
          ? conversationsQueryKey(owner.baseUrl)
          : ['secondary-conversations', owned.serverId],
    });
  }, [owner, api, queryClient, owned.serverId]);

  const startRename = () => {
    committedRef.current = false;
    setRenameValue(name);
    setRenaming(true);
  };

  const submitRename = async () => {
    if (committedRef.current) return;
    committedRef.current = true;
    setRenaming(false);
    const trimmed = renameValue.trim();
    if (!trimmed || trimmed === name) return;
    if (!owner) {
      toast.error('Failed to rename conversation: owning server is no longer available');
      return;
    }
    try {
      const config = await owner.getChatConfig(conversation.id);
      await owner.updateChatConfig(conversation.id, {
        ...config,
        chat: { ...config.chat, name: trimmed },
      });
      // The store is keyed by bare ID, so update the loaded name only when the
      // entry was loaded from the owning server. A secondary server's open chat
      // must show its new name too: the loaded name outranks the refreshed list.
      const entry = conversations$.get(conversation.id);
      const activeId = serverRegistry$.activeServerId.peek();
      const entryOwner = entry?.serverId?.peek() ?? activeId;
      if (entry?.data?.peek() && entryOwner === (owned.serverId ?? activeId)) {
        entry.data.name.set(trimmed);
      }
      await invalidateList();
      toast.success('Conversation renamed');
    } catch {
      toast.error('Failed to rename conversation');
    }
  };

  const handleStar = async () => {
    const next = await toggleStar(conversation.id, starred, owned.serverId);
    setStarred(next);
  };

  const handleFork = async () => {
    if (!owner) {
      toast.error('Failed to fork conversation: owning server is no longer available');
      return;
    }
    const state = conversations$.get(conversation.id);
    const log = state?.data?.log?.peek() ?? [];
    if (log.length === 0) {
      toast.error('Nothing to fork yet');
      return;
    }
    // The loaded log can be a window into a longer conversation, so fork at the
    // absolute index of the last message rather than at the window's length.
    // Forking from a non-main branch must also keep that branch.
    const index = toAbsoluteIndex(state?.logOffset.peek() ?? 0, log.length - 1);
    const branch = state?.currentBranch.peek() ?? 'main';
    const forkOwnerId = owned.serverId;
    try {
      const forkedId = await owner.forkConversation(conversation.id, index, branch);
      await invalidateList();
      // The page may have moved to another server while the fork was pending:
      // open the fork on the server that created it, as the message-level fork does.
      const params = new URLSearchParams(window.location.search);
      params.delete('split');
      if (forkOwnerId) {
        params.set('server', forkOwnerId);
      } else {
        params.delete('server');
      }
      navigate(chatRoute(forkedId, params.toString()));
    } catch {
      toast.error('Failed to fork conversation');
    }
  };

  const handleCopyLink = async () => {
    try {
      await navigator.clipboard.writeText(window.location.href);
      toast.success('Link copied');
    } catch {
      toast.error('Could not copy link');
    }
  };

  const title = (
    <>
      {renaming ? (
        <input
          ref={inputRef}
          aria-label="Conversation name"
          className="h-7 min-w-0 max-w-md flex-1 rounded border bg-background px-2 text-[13px] font-medium focus:outline-none focus:ring-2 focus:ring-ring coarse:h-9"
          value={renameValue}
          onChange={(e) => setRenameValue(e.target.value)}
          onBlur={() => void submitRename()}
          onKeyDown={(e) => {
            // Enter that accepts an IME candidate is not a submit. WebKit
            // dispatches that Enter after compositionend with isComposing
            // false and keyCode 229, so the flag alone is not enough.
            if (e.key === 'Enter' && !e.nativeEvent.isComposing && e.nativeEvent.keyCode !== 229)
              void submitRename();
            if (e.key === 'Escape') {
              committedRef.current = true;
              setRenaming(false);
            }
          }}
        />
      ) : (
        <DropdownMenu>
          <DropdownMenuTrigger asChild>
            <Button
              variant="ghost"
              size="sm"
              className="h-7 min-w-0 max-w-full gap-1 px-2 text-[13px] font-medium coarse:h-11"
              aria-label={`Conversation actions for ${name}`}
            >
              <span className="truncate" data-testid="conversation-title-bar-name">
                {name}
              </span>
              <ChevronDown className="h-3.5 w-3.5 flex-shrink-0 text-muted-foreground" />
            </Button>
          </DropdownMenuTrigger>
          <DropdownMenuContent align="start" className="w-56">
            {!readOnly && (
              <DropdownMenuItem onSelect={startRename}>
                <Pencil className="mr-2 h-4 w-4" /> Rename
              </DropdownMenuItem>
            )}
            {!readOnly && (
              <DropdownMenuItem onSelect={() => void handleStar()}>
                <Star className="mr-2 h-4 w-4" fill={starred ? 'currentColor' : 'none'} />
                {starred ? 'Unstar' : 'Star'}
              </DropdownMenuItem>
            )}
            {!readOnly && (
              <DropdownMenuItem onSelect={() => void handleFork()}>
                <GitFork className="mr-2 h-4 w-4" /> Fork
              </DropdownMenuItem>
            )}
            <DropdownMenuItem onSelect={() => void handleCopyLink()}>
              <Link2 className="mr-2 h-4 w-4" /> Copy link
            </DropdownMenuItem>
            <DropdownMenuItem onSelect={onOpenInSplitView}>
              <Columns2 className="mr-2 h-4 w-4" /> Open in split view
            </DropdownMenuItem>
            {!readOnly && (
              <>
                <DropdownMenuSeparator />
                <DropdownMenuItem
                  className="text-destructive focus:text-destructive"
                  onSelect={() => setDeleteOpen(true)}
                >
                  <Trash2 className="mr-2 h-4 w-4" /> Delete
                </DropdownMenuItem>
              </>
            )}
          </DropdownMenuContent>
        </DropdownMenu>
      )}
    </>
  );
  const dialog = (
    <>
      {!readOnly && (
        <DeleteConversationConfirmationDialog
          conversationName={conversation.id}
          displayName={name}
          serverId={owned.serverId}
          open={deleteOpen}
          onOpenChange={setDeleteOpen}
          onDelete={() => setDeleteOpen(false)}
        />
      )}
    </>
  );

  // With a top bar on screen the title lives there (one bar, no second title
  // row); otherwise it falls back to a row above the chat.
  if (titleSlot) {
    return (
      <>
        {createPortal(
          <div className="flex min-w-0 items-center" data-testid="conversation-title-bar">
            {title}
          </div>,
          titleSlot
        )}
        {dialog}
      </>
    );
  }
  return (
    <div
      className="flex min-w-0 flex-shrink-0 items-center gap-1 border-b px-3 py-1"
      data-testid="conversation-title-bar"
    >
      {title}
      {dialog}
    </div>
  );
};
