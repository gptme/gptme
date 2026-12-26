import {
  Clock,
  MessageSquare,
  Lock,
  Loader2,
  Signal,
  Pencil,
  Download,
  FileText,
  FileJson,
  Trash2,
  Columns2,
  Star,
  Wrench,
} from 'lucide-react';
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip';
import {
  ContextMenu,
  ContextMenuContent,
  ContextMenuItem,
  ContextMenuSeparator,
  ContextMenuSub,
  ContextMenuSubContent,
  ContextMenuSubTrigger,
  ContextMenuTrigger,
} from '@/components/ui/context-menu';
import { getRelativeTimeString } from '@/utils/time';
import { computeConversationCost, formatCost, formatTokens } from '@/utils/conversationCost';
import { displayNameFromId } from '@/utils/conversationId';
import { demoConversations } from '@/democonversations';
import type { ConversationSummary } from '@/types/conversation';
import { type FC, memo } from 'react';
import { Computed, use$ } from '@legendapp/state/react';
import { type Observable } from '@legendapp/state';
import { conversations$ } from '@/stores/conversations';
import { isImeKey } from '@/utils/ime';

/** strip leading YYYY-MM-DD from name if present */
export function stripDate(name: string): string {
  const match = name.match(/^\d{4}-\d{2}-\d{2}[- ](.*)/);
  return match ? match[1] : name;
}

/**
 * Scoped identity for a sidebar row.
 *
 * Conversation IDs are only unique per server: the same ID can exist on two
 * registered servers. UI state (rename mode, optimistic stars) must therefore
 * include the owning server; the null slot covers legacy/demo rows without one.
 */
export function getConversationKey(conv: Pick<ConversationSummary, 'id' | 'serverId'>): string {
  // JSON tuple avoids "server:id" ambiguity when either component contains ':'.
  return JSON.stringify([conv.serverId ?? null, conv.id]);
}

/**
 * Whether the shared store entry for this bare ID was loaded by the row's own
 * server. The store keeps a single entry per ID, so a same-ID conversation
 * from another server must not lend it a cached title or live state.
 */
export function storeEntryOwnedByRow(conv: Pick<ConversationSummary, 'id' | 'serverId'>): boolean {
  const entry = conversations$.get(conv.id)?.peek();
  return (entry?.serverId ?? null) === (conv.serverId ?? null);
}

export function getConversationName(conv: ConversationSummary): string {
  const storeConv = storeEntryOwnedByRow(conv) ? conversations$.get(conv.id)?.peek() : undefined;
  return storeConv?.data?.name || conv.name || stripDate(displayNameFromId(conv.id));
}

/** getConversationName that re-renders when the loaded name changes, e.g. when the server names a new chat. */
export function useConversationName(conv: ConversationSummary | undefined): string | undefined {
  return use$(() => {
    if (!conv) return undefined;
    // getConversationName only peeks, so subscribe to what it reads.
    const entry = conversations$.get(conv.id);
    entry?.serverId?.get();
    entry?.data?.name?.get();
    return getConversationName(conv);
  });
}

export function highlightText(text: string, query: string): React.ReactNode {
  if (!query) return text;
  const idx = text.toLowerCase().indexOf(query);
  if (idx === -1) return text;
  return (
    <>
      {text.slice(0, idx)}
      <mark className="rounded-sm bg-yellow-200 px-0 text-yellow-900 dark:bg-yellow-700 dark:text-yellow-100">
        {text.slice(idx, idx + query.length)}
      </mark>
      {text.slice(idx + query.length)}
    </>
  );
}

export interface ConversationItemProps {
  conv: ConversationSummary;
  showLabel?: boolean;
  selectedId$?: Observable<string | null>;
  onSelect: (id: string, serverId?: string) => void;
  renamingId: string | null;
  renameValue: string;
  setRenameValue: (value: string) => void;
  onRenameSubmit: (id: string, serverId?: string, value?: string) => Promise<void>;
  onRenameCancel: () => void;

  setDeleteTarget: (target: { id: string; name: string; serverId?: string } | null) => void;
  getIsStarred: (conv: ConversationSummary) => boolean;
  toggleStar: (id: string, currentlyStarred: boolean, serverId?: string) => Promise<boolean>;
  onExportMarkdown: (conv: ConversationSummary) => void;
  onExportJSON: (conv: ConversationSummary) => void;
  onStartRename: (conv: ConversationSummary) => void;
  demoIds: Set<string>;
  normalizedFilter: string;
  onOpenInSplitView?: (id: string) => void;
  setOptimisticStars: React.Dispatch<React.SetStateAction<Record<string, boolean>>>;
}

const ConversationItemInner: FC<ConversationItemProps> = ({
  conv,
  showLabel,
  selectedId$,
  onSelect,
  renamingId,
  renameValue,
  setRenameValue,
  onRenameSubmit,
  onRenameCancel,
  setDeleteTarget,
  getIsStarred,
  toggleStar,
  onExportMarkdown,
  onExportJSON,
  onStartRename,
  demoIds,
  normalizedFilter,
  onOpenInSplitView,
  setOptimisticStars,
}) => {
  const demoConv = demoConversations.find((dc) => dc.id === conv.id);
  const isDemo = !!demoConv;
  const conversationKey = getConversationKey(conv);
  const isRenaming = renamingId === conversationKey;

  const conversationContent = (
    <Computed>
      {() => {
        // Read live state only from an entry this row's server loaded. A
        // secondary row must still show its own connected/generating/pending
        // indicators, but never the primary's same-ID state (or vice versa).
        const storeConv$ = conversations$.get(conv.id);
        const ownedByRow = (storeConv$?.serverId?.get?.() ?? null) === (conv.serverId ?? null);
        const convObs = ownedByRow ? storeConv$ : undefined;
        // Subscribe to lightweight reactive fields so live-state indicators update
        // without subscribing to data.log (the hot path during AI generation).
        const convIsConnected = convObs?.isConnected?.get?.();
        const convIsGenerating = convObs?.isGenerating?.get?.();
        const convPendingTool = convObs?.pendingTool?.get?.();
        const convName = convObs?.data?.name?.get?.();
        const isSelected = selectedId$?.get() === conv.id;
        return (
          // The whole row takes a click. The title is its button: a button around the row
          // would hide the ones inside it (star) from a screen reader.
          <div
            data-testid="conversation-row"
            className={`group cursor-pointer rounded-md py-1.5 pl-2 transition-colors hover:bg-accent has-[[data-conversation-open]:focus-visible]:ring-1 has-[[data-conversation-open]:focus-visible]:ring-ring ${
              isSelected ? 'bg-accent' : ''
            }`}
            onClick={() => onSelect(conv.id, conv.serverId)}
          >
            <div>
              {isRenaming ? (
                <input
                  data-testid="conversation-rename-input"
                  className="mb-1 w-full rounded border border-input bg-background px-1 text-sm outline-none focus:ring-1 focus:ring-ring"
                  value={renameValue}
                  onChange={(e) => setRenameValue(e.target.value)}
                  onKeyDown={(e) => {
                    if (isImeKey(e)) return;
                    if (e.key === 'Enter') {
                      e.preventDefault();
                      onRenameSubmit(conv.id, conv.serverId, e.currentTarget.value);
                    } else if (e.key === 'Escape') {
                      onRenameCancel();
                    }
                  }}
                  onBlur={(e) => onRenameSubmit(conv.id, conv.serverId, e.currentTarget.value)}
                  onClick={(e) => e.stopPropagation()}
                  autoFocus
                />
              ) : (
                <div className="mb-1 flex items-center gap-2">
                  <button
                    type="button"
                    data-conversation-open
                    data-testid="conversation-title"
                    aria-pressed={isSelected}
                    className="min-w-0 flex-1 overflow-hidden whitespace-nowrap text-left text-[13px] font-medium leading-snug focus-visible:outline-none"
                    style={{
                      maskImage:
                        'linear-gradient(to right, black 0%, black calc(100% - 2rem), transparent 100%)',
                      WebkitMaskImage:
                        'linear-gradient(to right, black 0%, black calc(100% - 2rem), transparent 100%)',
                    }}
                  >
                    {highlightText(
                      convName || conv.name || stripDate(displayNameFromId(conv.id)),
                      normalizedFilter
                    )}
                  </button>
                  {!demoIds.has(conv.id) && (
                    <button
                      className={`shrink-0 rounded p-0.5 transition-colors hover:text-yellow-500 focus:outline-none focus-visible:text-yellow-500 focus-visible:opacity-100 ${
                        getIsStarred(conv)
                          ? 'text-yellow-500 opacity-100'
                          : 'text-muted-foreground opacity-0 focus-visible:opacity-100 group-hover:opacity-100'
                      }`}
                      onClick={async (e) => {
                        e.stopPropagation();
                        const newVal = !getIsStarred(conv);
                        setOptimisticStars((prev) => ({ ...prev, [conversationKey]: newVal }));
                        await toggleStar(conv.id, getIsStarred(conv), conv.serverId);
                        setOptimisticStars((prev) => {
                          const next = { ...prev };
                          delete next[conversationKey];
                          return next;
                        });
                      }}
                      title={getIsStarred(conv) ? 'Unstar conversation' : 'Star conversation'}
                      aria-label={getIsStarred(conv) ? 'Unstar conversation' : 'Star conversation'}
                    >
                      <Star
                        className="h-3 w-3"
                        fill={getIsStarred(conv) ? 'currentColor' : 'none'}
                      />
                    </button>
                  )}
                  {(() => {
                    const count = conv.messages;
                    if (!count) return null;
                    return (
                      <span className="inline-flex shrink-0 items-center whitespace-nowrap rounded-full bg-muted px-2 py-0.5 text-xs font-medium text-muted-foreground">
                        <MessageSquare className="mr-1 h-3 w-3" />
                        {count}
                      </span>
                    );
                  })()}
                </div>
              )}
              {conv.last_message_preview && (
                <div
                  className="mb-1 truncate text-xs text-muted-foreground"
                  title={conv.last_message_preview}
                >
                  {conv.last_message_role === 'user' ? '→ ' : '← '}
                  {conv.last_message_preview}
                </div>
              )}
              <div className="flex items-center space-x-3 text-xs text-muted-foreground">
                <Tooltip>
                  <TooltipTrigger asChild>
                    <time
                      className="flex items-center whitespace-nowrap"
                      dateTime={new Date(conv.modified * 1000).toISOString()}
                    >
                      <Clock className="mr-1 h-3 w-3" />
                      {getRelativeTimeString(new Date(conv.modified * 1000))}
                      {/* The tooltip needs a mouse. */}
                      <span className="sr-only">
                        , {new Date(conv.modified * 1000).toLocaleString()}
                      </span>
                    </time>
                  </TooltipTrigger>
                  <TooltipContent>{new Date(conv.modified * 1000).toLocaleString()}</TooltipContent>
                </Tooltip>
                <Computed>
                  {() => {
                    const entry = conversations$.get(conv.id)?.get();
                    const storeConv =
                      (entry?.serverId ?? null) === (conv.serverId ?? null) ? entry : undefined;
                    const isLoaded = (storeConv?.data?.log?.length ?? 0) > 0;
                    if (isLoaded) {
                      const cost = computeConversationCost(storeConv!.data!.log);
                      if (cost.hasData) return null;
                    }
                    const summaryTokens =
                      (conv.total_input_tokens ?? 0) +
                      (conv.total_output_tokens ?? 0) +
                      (conv.total_cache_read_tokens ?? 0) +
                      (conv.total_cache_creation_tokens ?? 0);
                    if (summaryTokens === 0) return null;
                    return (
                      <Tooltip>
                        <TooltipTrigger asChild>
                          <span className="flex items-center text-muted-foreground">
                            <span className="text-[10px] text-muted-foreground">
                              {formatTokens(summaryTokens)} tok
                            </span>
                          </span>
                        </TooltipTrigger>
                        <TooltipContent>
                          <div className="space-y-1 text-xs">
                            <div className="font-medium">Token estimate</div>
                            {(conv.total_input_tokens ?? 0) > 0 && (
                              <div>Input: {formatTokens(conv.total_input_tokens!)} tokens</div>
                            )}
                            {(conv.total_output_tokens ?? 0) > 0 && (
                              <div>Output: {formatTokens(conv.total_output_tokens!)} tokens</div>
                            )}
                            {(conv.total_cache_read_tokens ?? 0) > 0 && (
                              <div>
                                Cache read: {formatTokens(conv.total_cache_read_tokens!)} tokens
                              </div>
                            )}
                            {(conv.total_cache_creation_tokens ?? 0) > 0 && (
                              <div>
                                Cache create: {formatTokens(conv.total_cache_creation_tokens!)}{' '}
                                tokens
                              </div>
                            )}
                            <div>Total: {formatTokens(summaryTokens)} tokens</div>
                          </div>
                        </TooltipContent>
                      </Tooltip>
                    );
                  }}
                </Computed>
                <Computed>
                  {() => {
                    const entry = conversations$.get(conv.id)?.get();
                    const storeConv =
                      (entry?.serverId ?? null) === (conv.serverId ?? null) ? entry : undefined;
                    const isLoaded = (storeConv?.data?.log?.length ?? 0) > 0;
                    if (!isLoaded) return null;
                    const cost = computeConversationCost(storeConv!.data!.log);
                    if (!cost.hasData) return null;
                    return (
                      <Tooltip>
                        <TooltipTrigger asChild>
                          <span className="flex items-center text-muted-foreground">
                            <span>{formatCost(cost.totalCost)}</span>
                            <span className="ml-0.5 text-[10px] text-muted-foreground">
                              · {formatTokens(cost.totalTokens)}
                            </span>
                          </span>
                        </TooltipTrigger>
                        <TooltipContent>
                          <div className="space-y-1 text-xs">
                            <div className="font-medium">Session cost</div>
                            <div>Input: {formatTokens(cost.inputTokens)} tokens</div>
                            <div>Output: {formatTokens(cost.outputTokens)} tokens</div>
                            {cost.cacheReadTokens > 0 && (
                              <div>Cache read: {formatTokens(cost.cacheReadTokens)} tokens</div>
                            )}
                            {cost.cacheCreationTokens > 0 && (
                              <div>
                                Cache create: {formatTokens(cost.cacheCreationTokens)} tokens
                              </div>
                            )}
                            <div>Total: {formatTokens(cost.totalTokens)} tokens</div>
                          </div>
                        </TooltipContent>
                      </Tooltip>
                    );
                  }}
                </Computed>
                <div className="flex items-center space-x-2">
                  {convIsConnected && (
                    <Tooltip>
                      <TooltipTrigger asChild>
                        <span role="img" aria-label="Connected" className="flex items-center">
                          <Signal className="h-3 w-3 text-primary" />
                        </span>
                      </TooltipTrigger>
                      <TooltipContent>Connected</TooltipContent>
                    </Tooltip>
                  )}
                  {convIsGenerating && (
                    <Tooltip>
                      <TooltipTrigger asChild>
                        <span role="img" aria-label="Generating" className="flex items-center">
                          <Loader2 className="h-3 w-3 animate-spin text-primary" />
                        </span>
                      </TooltipTrigger>
                      <TooltipContent>Generating...</TooltipContent>
                    </Tooltip>
                  )}
                  {convPendingTool && (
                    <Tooltip>
                      <TooltipTrigger asChild>
                        <span
                          role="img"
                          aria-label={`Pending tool: ${convPendingTool.tooluse.tool}`}
                          className="flex items-center"
                        >
                          <Wrench className="h-3 w-3 text-yellow-500" aria-hidden="true" />
                        </span>
                      </TooltipTrigger>
                      <TooltipContent>Pending tool: {convPendingTool.tooluse.tool}</TooltipContent>
                    </Tooltip>
                  )}
                  {conv.readonly && (
                    <Tooltip>
                      <TooltipTrigger asChild>
                        <span role="img" aria-label="Read-only" className="flex items-center">
                          <Lock className="h-3 w-3" />
                        </span>
                      </TooltipTrigger>
                      <TooltipContent>This conversation is read-only</TooltipContent>
                    </Tooltip>
                  )}
                </div>
                {showLabel && conv.serverName && (
                  <span className="ml-auto rounded bg-muted px-1 py-0.5 text-[10px]">
                    {conv.serverName}
                  </span>
                )}
              </div>
            </div>
          </div>
        );
      }}
    </Computed>
  );

  if (isDemo) {
    return conversationContent;
  }

  return (
    <ContextMenu>
      <ContextMenuTrigger>{conversationContent}</ContextMenuTrigger>
      <ContextMenuContent>
        <ContextMenuItem
          onClick={(e) => {
            e.stopPropagation();
            onStartRename(conv);
          }}
        >
          <Pencil className="mr-2 h-4 w-4" /> Rename
        </ContextMenuItem>
        <ContextMenuSub>
          <ContextMenuSubTrigger>
            <Download className="mr-2 h-4 w-4" /> Export
          </ContextMenuSubTrigger>
          <ContextMenuSubContent>
            <ContextMenuItem onClick={() => onExportMarkdown(conv)}>
              <FileText className="mr-2 h-4 w-4" /> Markdown
            </ContextMenuItem>
            <ContextMenuItem onClick={() => onExportJSON(conv)}>
              <FileJson className="mr-2 h-4 w-4" /> JSON
            </ContextMenuItem>
          </ContextMenuSubContent>
        </ContextMenuSub>
        {onOpenInSplitView && (
          <ContextMenuItem
            onClick={(e) => {
              e.stopPropagation();
              onOpenInSplitView(conv.id);
            }}
          >
            <Columns2 className="mr-2 h-4 w-4" /> Open in split view
          </ContextMenuItem>
        )}
        {!demoIds.has(conv.id) && (
          <ContextMenuItem
            onClick={(e) => {
              e.stopPropagation();
              const newVal = !getIsStarred(conv);
              setOptimisticStars((prev) => ({ ...prev, [conversationKey]: newVal }));
              toggleStar(conv.id, getIsStarred(conv), conv.serverId)
                .then(() => {
                  setOptimisticStars((prev) => {
                    const next = { ...prev };
                    delete next[conversationKey];
                    return next;
                  });
                })
                .catch((err) => {
                  console.error('Failed to toggle star from context menu:', err);
                  setOptimisticStars((prev) => {
                    const next = { ...prev };
                    delete next[conversationKey];
                    return next;
                  });
                });
            }}
          >
            <Star className="mr-2 h-4 w-4" fill={getIsStarred(conv) ? 'currentColor' : 'none'} />
            {getIsStarred(conv) ? 'Unstar' : 'Star'}
          </ContextMenuItem>
        )}
        <ContextMenuSeparator />
        <ContextMenuItem
          className="text-destructive focus:text-destructive"
          onClick={(e) => {
            e.stopPropagation();
            const name = getConversationName(conv);
            setDeleteTarget({ id: conv.id, name, serverId: conv.serverId });
          }}
        >
          <Trash2 className="mr-2 h-4 w-4" /> Delete
        </ContextMenuItem>
      </ContextMenuContent>
    </ContextMenu>
  );
};

export const ConversationItem = memo(ConversationItemInner);
