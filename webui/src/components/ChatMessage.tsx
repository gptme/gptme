import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
  memo,
  type FC,
  type ReactNode,
} from 'react';
import type { Message, StreamingMessage } from '@/types/conversation';
import { MessageAvatar } from './MessageAvatar';
import { useMessageChainType } from '@/utils/messageUtils';
import { NO_PROVIDER_ERROR_DESCRIPTION, getApiErrorPresentation } from '@/utils/api';
import { setupWizard$ } from '@/stores/setupWizard';
import { serverRegistry$ } from '@/stores/servers';
import { useApi } from '@/contexts/ApiContext';
import { ViewedImageThumbnails } from './ViewedImageThumbnails';
import { viewedImages } from '@/utils/viewedImages';
import { useSettings } from '@/contexts/SettingsContext';
import { useEmbeddedContext } from '@/contexts/EmbeddedContext';
import { ObservableHint, type Observable } from '@legendapp/state';
import { Computed, Memo, useObservable, useObserveEffect, use$ } from '@legendapp/state/react';
import * as smd from '@/utils/smd';
import { renderTypedText } from '@/utils/typedText';
import { customRenderer, withTextDirection, type CustomRenderer } from '@/utils/markdownRenderer';
import { attachToolBlockPanelOpener } from '@/utils/toolBlockPanel';
import { processNestedCodeBlocks } from '@/utils/markdownUtils';
import { renderNativeToolCalls } from '@/utils/nativeToolCalls';
import {
  Clipboard,
  Check,
  AlertCircle,
  RotateCcw,
  Pencil,
  GitBranch,
  Play,
  RefreshCw,
  Trash2,
  Download,
  ExternalLink,
  FileText,
  FolderOpen,
  Volume2,
  Square,
} from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip';
import { Dialog, DialogContent, DialogTitle } from '@/components/ui/dialog';
import { ChatInput } from '@/components/ChatInput';
import { useWorkspacePathLinks } from '@/hooks/useWorkspacePathLinks';
import { workspaceNavigateTo$ } from '@/stores/workspaceExplorer';
import {
  speakTextNow,
  isSpeechSupported,
  subscribeSpeaking,
  getSpeakingKey,
  stopSpeaking,
} from '@/utils/tts';
import { rightSidebarActiveTab$, rightSidebarVisible$ } from '@/stores/sidebar';
import { MessageMetaLabel } from './MessageMetaLabel';

/**
 * System-message status classification.
 * Keep in sync with gptme/message.py (first-line saved/appended/success vs Error).
 */
export function isSystemErrorContent(content: string | undefined): boolean {
  return (content ?? '').startsWith('Error');
}

/** Tool provenance is independent of the model's native/markdown/XML format. */
function hasToolProvenance(message: Pick<Message, 'call_id' | 'metadata'>): boolean {
  return Boolean(
    message.call_id ||
    message.metadata?.tool_call != null ||
    message.metadata?.tool ||
    message.metadata?.tool_status
  );
}

/**
 * The persisted step error a reloaded prompt failed with, if any.
 *
 * A refused turn (e.g. 402) marks the prompt `failed` only in client state;
 * after a reload the log holds just the user message followed by the server's
 * `Error: ...` system message, which renders behind a collapsed step row.
 * Surface that error on the prompt again. Tool results have a call_id or
 * tool metadata, so they are not mistaken for a provider refusal.
 *
 * `next` is the next message in the *saved log*, not the next *visible* one:
 * step grouping collapses the lone error into a "1 step — error" row, so a
 * visible-neighbour lookup skips it and the reloaded prompt would stay blank.
 *
 * `after` is the log message following `next`. Retry keeps the saved error in
 * history and appends the reply after it, so an assistant message there means
 * the turn was answered and the old refusal is stale, not a current failure.
 *
 * Only the first non-empty line is returned: the persisted message can be a
 * multi-line provider dump or traceback, and the inline indicator is a compact
 * single-line row (the full text stays in the collapsed step). Whitespace in
 * HTML collapses, so the whole dump would render as one run of text.
 */
export function persistedPromptError(
  message: Message | StreamingMessage,
  next: Message | StreamingMessage | undefined,
  after?: Message | StreamingMessage | Array<Message | StreamingMessage> | undefined
): string | undefined {
  if (message.role !== 'user' || !next || next.role !== 'system' || hasToolProvenance(next)) {
    return undefined;
  }
  // `\s*` skips blank lines, `\S` requires a first non-space char, and the
  // negated newline class stops at the end of that line.
  const content = next.content ?? '';
  const match = /^Error:\s*(\S[^\r\n]*)/.exec(content);
  // A provider credit-limit dump is JSON on one line; surface the compact
  // cause in this single-line indicator instead of the raw diagnostic. Use the
  // same error classifier as the step row, including raw `Error code:` dumps;
  // non-error system output containing credit JSON must not flag the prompt.
  const presentation = isSystemErrorContent(content) ? getApiErrorPresentation(content) : undefined;
  const classified =
    presentation?.details || presentation?.description === NO_PROVIDER_ERROR_DESCRIPTION;
  const error = classified ? presentation?.description : match?.[1].trim();
  if (!error) return undefined;
  // A retry that fails again appends another `Error:` system message, so the
  // first message after this one is not necessarily the reply. Skip over
  // consecutive non-tool system errors and stop at the first other
  // message: an assistant reply means the turn was answered; anything else
  // (or running out) leaves the error standing.
  const afterMessages = after === undefined ? [] : Array.isArray(after) ? after : [after];
  for (const candidate of afterMessages) {
    // Skip the consecutive `Error:` rows a retried-but-failed turn appends.
    if (
      candidate.role === 'system' &&
      !hasToolProvenance(candidate) &&
      isSystemErrorContent(candidate.content)
    ) {
      continue;
    }
    // A new user message means this turn ended unanswered; keep the error.
    if (candidate.role === 'user') return error;
    // An assistant reply, or any other step (tool result, notice), means the
    // turn moved past the refusal, so the saved error is stale.
    return undefined;
  }
  return error;
}

export function isSystemSuccessContent(content: string | undefined): boolean {
  const normalized = (content ?? '').toLowerCase();
  const firstThreeWords = normalized.split(/\s+/).slice(0, 3);
  return (
    normalized.startsWith('saved') ||
    normalized.startsWith('appended') ||
    firstThreeWords.some((word) => word.includes('success') || word.includes('successfully'))
  );
}

const EMPTY_KNOWN_CALL_IDS: ReadonlySet<string> = new Set();

interface Props {
  message$: Observable<Message | StreamingMessage>;
  previousMessage$?: Observable<Message | undefined>;
  nextMessage$?: Observable<Message | undefined>;
  /** Next message in the saved log, ignoring step grouping: a collapsed error
   *  row is still the next saved message, though not the next visible one. */
  nextLogMessage$?: Observable<Message | undefined>;
  /** The saved-log messages after `nextLogMessage$`, used to tell whether the
   *  turn has since been answered. A retry that fails again appends another
   *  `Error:` system message, so this is the full tail and the helper skips
   *  consecutive system errors before deciding. */
  messagesAfterNextLog$?: Observable<Array<Message | StreamingMessage> | undefined>;
  /** Serialized `call_id`s of the tool results immediately following this
   *  message in the saved log (see `followingToolCallIdsKey`). A bare plugin
   *  tool name (no `.`/`/`) is only recognized as a native tool call when a
   *  following result carries the same id, so this must be supplied for every
   *  message, not only the hidden-error rows above. A string rather than a Set
   *  keeps the prop value-stable across parent renders so `memo` still works. */
  knownCallIdsKey?: string;
  conversationId: string;
  serverId?: string;
  agentAvatarUrl?: string;
  agentName?: string;
  agentColor?: string | null;
  onRetry?: (message: Message) => void;
  onEdit?: (
    index: number,
    content: string,
    truncate: boolean,
    files?: string[],
    pendingFiles?: File[]
  ) => void | boolean | Promise<void | boolean>;
  onDelete?: (index: number) => void;
  onRerun?: (index: number) => void;
  onRegenerate?: (index: number) => void;
  onFork?: (index: number) => void;
  messageIndex?: number;
  /** Suppress the role avatar — used when a CollapsedStepGroup chip immediately precedes this message */
  hideAvatar?: boolean;
  /** Indent this message under the preceding step (tool result within an expanded turn group) */
  isToolResult?: boolean;
  /**
   * Keep tool blocks expanding inline. Set where the message is already shown in the side
   * panel, so opening a block there doesn't replace the panel's own content.
   */
  inlineToolBlocks?: boolean;
  /** Sidebar layout: no transcript gutters or viewport-based indentation. */
  compact?: boolean;
  /**
   * Set when this is a tool result paired with its call (see `describeToolResult`):
   * the output sits behind one summary row. Flat primitives keep `memo` effective.
   */
  resultTool?: string;
  resultSummary?: string;
  resultLines?: number;
  resultFailed?: boolean;
  resultDenied?: boolean;
  /**
   * Set on a result row so the side panel can carry the reader's open/closed
   * choice across the plain-row → folded-unit transition. The key is a flat
   * primitive, so `memo` stays effective.
   */
  resultOpenKey?: string;
  onResultOpenChange?: (key: string, open: boolean) => void;
}

/**
 * One summary row over a tool result paired with its call. It wraps the content
 * `<Memo>` from outside: `Memo` ignores prop changes, so pairing that arrives
 * after mount (step roles, a later call) must be read out here. The children
 * stay mounted inside the closed `<details>`, so the result renders as before.
 *
 * A result that may pair later (`stable`) keeps the same element tree paired
 * and unpaired: only classes and the summary change, so React keeps the
 * content `<Memo>` (and any expanded inner block) mounted. Unpaired stable
 * rows are open and `display: contents`, laying their children out as before.
 */
const ResultRow: FC<{
  /** The message carries tool provenance, so pairing may still arrive. */
  stable?: boolean;
  tool?: string;
  summary?: string;
  lines?: number;
  failed?: boolean;
  denied?: boolean;
  /** Report the reader's disclosure choice, so a later fold can keep it. */
  openKey?: string;
  onOpenChange?: (key: string, open: boolean) => void;
  children: ReactNode;
}> = ({
  stable = false,
  tool,
  summary,
  lines,
  failed,
  denied,
  openKey,
  onOpenChange,
  children,
}) => {
  if (!stable && tool === undefined) return <>{children}</>;
  const paired = tool !== undefined;
  return (
    <details
      className={paired ? 'group/result min-w-0' : 'contents'}
      data-tool-result-row={tool}
      open={paired ? failed || denied || undefined : true}
      onToggle={
        paired && openKey !== undefined && onOpenChange
          ? (event) => onOpenChange(openKey, event.currentTarget.open)
          : undefined
      }
    >
      {/* Unpaired, the summary stays as an empty hidden element: a `<details>` with
          none makes Chromium paint its default "Details" label even under
          `display: contents`. */}
      <summary
        className={
          paired
            ? 'flex min-w-0 cursor-pointer select-none items-center gap-2 text-xs text-muted-foreground'
            : 'hidden'
        }
      >
        {paired && (
          <>
            <code className="shrink-0 rounded bg-muted px-1.5 py-0.5 font-medium">{tool}</code>
            <span className="truncate">{summary}</span>
            <span className={`shrink-0 ${failed ? 'text-destructive' : ''}`}>
              {failed ? 'failed · ' : denied ? 'not run · ' : '→ '}
              {lines} line{lines === 1 ? '' : 's'}
            </span>
          </>
        )}
      </summary>
      <div className={paired ? 'pt-2' : 'contents'}>{children}</div>
    </details>
  );
};

const ChatMessageComponent: FC<Props> = ({
  message$,
  previousMessage$,
  nextMessage$,
  nextLogMessage$,
  messagesAfterNextLog$,
  knownCallIdsKey,
  conversationId,
  serverId,
  agentAvatarUrl,
  agentName,
  agentColor,
  onRetry,
  onEdit,
  onDelete,
  onRerun,
  onRegenerate,
  onFork,
  messageIndex,
  hideAvatar,
  isToolResult,
  inlineToolBlocks,
  compact = false,
  resultTool,
  resultSummary,
  resultLines,
  resultFailed,
  resultDenied,
  resultOpenKey,
  onResultOpenChange,
}) => {
  const { getClient, connectionConfig } = useApi();
  const { getCreditPurchaseUrl } = useEmbeddedContext();
  const client = getClient(serverId);
  const activeServerId = use$(serverRegistry$.activeServerId);
  const openProviderSetup = () => {
    setupWizard$.step.set('provider');
    setupWizard$.open.set(true);
  };
  const { settings } = useSettings();
  // TTS playback state: which message is currently being spoken (if any).
  const ttsKey = messageIndex !== undefined ? `${conversationId}:${messageIndex}` : null;
  const speakingKey = useSyncExternalStore(subscribeSpeaking, getSpeakingKey);
  const isSpeakingThis = ttsKey !== null && speakingKey === ttsKey;
  // Use observables (not useState) because these are read inside <Memo>
  const isEditing$ = useObservable(false);
  const editSession = useRef(0);
  const editContent$ = useObservable('');
  const editAutoFocus$ = useObservable(true);

  const contentRef = useRef<HTMLDivElement | null>(null);
  // The click listener below is attached once per content node; read current props via a ref.
  const toolBlockCtx = useRef({
    conversationId,
    messageIndex,
    inlineToolBlocks,
    blocksDefaultOpen: settings.blocksDefaultOpen,
  });
  toolBlockCtx.current = {
    conversationId,
    messageIndex,
    inlineToolBlocks,
    blocksDefaultOpen: settings.blocksDefaultOpen,
  };
  const detachToolBlockOpener = useRef<(() => void) | null>(null);
  const renderer$ = useObservable<CustomRenderer | null>(null);
  const parser$ = useObservable<smd.Parser | null>(null);

  // Mirror the `knownCallIdsKey` prop into an observable: the effect body below
  // reads `knownCallIds$.get()`, so it is re-run when a following tool result
  // arrives after mount. The prop is a serialized key (not a Set) so that the
  // fresh identity a parent creates per render does not defeat `memo`.
  const knownCallIds = useMemo<ReadonlySet<string>>(
    () =>
      knownCallIdsKey ? new Set(JSON.parse(knownCallIdsKey) as string[]) : EMPTY_KNOWN_CALL_IDS,
    [knownCallIdsKey]
  );
  const knownCallIds$ = useObservable<ReadonlySet<string>>(knownCallIds);
  useEffect(() => {
    knownCallIds$.set(knownCallIds);
  }, [knownCallIds, knownCallIds$]);

  const linkWorkspacePaths = useWorkspacePathLinks({
    message$,
    knownCallIds$,
    contentRef,
    conversationId,
    serverId,
  });

  // Callback ref: initializes the parser whenever the content div mounts.
  // This fires inside <Memo> when the div appears (e.g. after exiting edit mode),
  // unlike useEffect which only fires on outer component re-render.
  const contentCallbackRef = useCallback(
    (node: HTMLDivElement | null) => {
      contentRef.current = node;
      detachToolBlockOpener.current?.();
      detachToolBlockOpener.current = null;
      if (!node) return;
      detachToolBlockOpener.current = attachToolBlockPanelOpener(node, () => toolBlockCtx.current);

      if (message$.role.peek() === 'user') {
        renderTypedText(node, message$.content.peek() || '', settings.blocksDefaultOpen);
        return;
      }

      const renderer = withTextDirection(
        customRenderer(node, false, true, settings.blocksDefaultOpen)
      );
      renderer$.set(ObservableHint.opaque(renderer));
      const newParser = smd.parser(renderer);
      parser$.set(ObservableHint.opaque(newParser));

      // Write existing content to the new parser (handles re-mount after edit mode)
      const message = message$.peek();
      if (!message) return;
      const existingContent = renderNativeToolCalls(
        message$.content.peek() || '',
        'isComplete' in message && !message.isComplete,
        knownCallIds$.peek()
      );
      if (existingContent) {
        previousContent$.set('');
        previousProcessed$.set('');
        // Preprocess to widen outer fences for nested code blocks (gptme convention)
        // before feeding to smd, which doesn't understand ```lang = opener nesting.
        const { processedContent } = processNestedCodeBlocks(existingContent);
        smd.parser_write(newParser, processedContent);
        if (!('isComplete' in message) || message.isComplete) {
          smd.parser_end(newParser);
          renderer$.set(null);
          parser$.set(null);
        }
        previousSource$.set(message$.content.peek() || '');
        previousContent$.set(existingContent);
        previousProcessed$.set(processedContent);
      }
      linkWorkspacePaths();
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [settings.blocksDefaultOpen]
  );

  // Send any new content to the parser
  const previousSource$ = useObservable(''); // message text behind previousContent$
  const previousContent$ = useObservable('');
  const previousProcessed$ = useObservable('');
  useObserveEffect(() => {
    const value = message$.content.get();
    const message = message$.peek();
    if (!message) return;
    if (message.role === 'user') {
      if (contentRef.current) {
        renderTypedText(contentRef.current, value || '', settings.blocksDefaultOpen);
      }
      return;
    }
    const knownCallIds = knownCallIds$.get();
    const previousContent = previousContent$.peek();
    const content = renderNativeToolCalls(
      value || '',
      'isComplete' in message && !message.isComplete,
      knownCallIds
    );

    // smd sees the nested-fence-widened text (gptme convention). Widening can
    // rewrite an earlier opener line once a nested fence streams in, so the
    // processed text is not always an append of what smd already has.
    const { processedContent } = processNestedCodeBlocks(content);
    const previousProcessed = previousProcessed$.peek();

    // If content was replaced (not appended), or widening rewrote earlier
    // fence lines, reinitialize the parser
    if (
      content &&
      previousContent.length > 0 &&
      (!content.startsWith(previousContent) || !processedContent.startsWith(previousProcessed))
    ) {
      // Appended tokens and parser-only rewrites keep the message text as a
      // prefix; anything else (e.g. a regenerated answer) is a different reply.
      const sameReply = (value || '').startsWith(previousSource$.peek());
      previousContent$.set('');
      previousProcessed$.set('');
      if (contentRef.current) {
        // A widening rebuild changes fence lines only, and a plugin call rewritten
        // once its tool result arrives changes only the tail. Either way everything
        // before the first changed line renders the same blocks again, so keep the
        // user's open/collapsed choices for those instead of resetting to defaults.
        // A replaced reply starts from defaults even if some lines match.
        let stablePrefix = 0;
        let openStates: boolean[] = [];
        {
          const limit = Math.min(previousProcessed.length, processedContent.length);
          let diff = 0;
          while (diff < limit && processedContent[diff] === previousProcessed[diff]) diff++;
          stablePrefix = processedContent.lastIndexOf('\n', diff - 1) + 1;
          if (sameReply && stablePrefix > 0) {
            openStates = Array.from(
              contentRef.current.querySelectorAll('details'),
              (el) => el.open
            );
          }
        }
        contentRef.current.innerHTML = '';
        const renderer = withTextDirection(
          customRenderer(contentRef.current, false, true, settings.blocksDefaultOpen)
        );
        renderer$.set(ObservableHint.opaque(renderer));
        const newParser = smd.parser(renderer);
        parser$.set(ObservableHint.opaque(newParser));
        if (openStates.length > 0) {
          smd.parser_write(newParser, processedContent.slice(0, stablePrefix));
          const stable = contentRef.current.querySelectorAll('details');
          stable.forEach((el, i) => {
            if (i < openStates.length) el.open = openStates[i];
          });
          smd.parser_write(newParser, processedContent.slice(stablePrefix));
          // Restore the blocks after the prefix by offset, not by index: a fence
          // widening replaces an opener line in place (no new block), while a
          // plugin call rewritten when its tool result arrives inserts a block at
          // the change point. Count how many blocks were inserted there and shift
          // the old states past them, so an inserted plugin block keeps its
          // default instead of stealing a later block's open state.
          const all = contentRef.current.querySelectorAll('details');
          const inserted = Math.max(
            0,
            all.length - stable.length - (openStates.length - stable.length)
          );
          for (let i = stable.length; i < openStates.length; i++) {
            const el = all[i + inserted];
            if (el) el.open = openStates[i];
          }
        } else {
          smd.parser_write(newParser, processedContent);
        }
        if (!('isComplete' in message) || message.isComplete) {
          smd.parser_end(newParser);
          renderer$.set(null);
          parser$.set(null);
        }
        previousSource$.set(value || '');
        previousContent$.set(content);
        previousProcessed$.set(processedContent);
      }
      return;
    }

    const newChars = processedContent.slice(previousProcessed.length);
    // Keep the trackers when nothing was appended (e.g. content cleared to ''),
    // so the next non-empty value is detected as a replacement and rebuilt.
    if (!newChars) return;
    previousSource$.set(value || '');
    previousContent$.set(content);
    previousProcessed$.set(processedContent);
    if (!contentRef.current) return;
    const parser = parser$.peek();
    if (!parser) return;
    smd.parser_write(parser, newChars);
  });

  // End the parser when the message is complete
  // Handle content changes
  useObserveEffect(message$.content, () => {
    const message = message$.peek();
    if (!message) return;
    const parser = parser$.peek();
    if (!parser) return;

    // For non-streaming messages, end parser immediately
    if (!('isComplete' in message)) {
      smd.parser_end(parser);
      renderer$.set(null);
      parser$.set(null);
    }
  });

  // Handle streaming message completion separately
  useObserveEffect(
    (message$ as Observable<StreamingMessage>).isComplete,
    ({ value: isComplete }) => {
      if (!isComplete) return;
      const parser = parser$.peek();
      if (!parser) return;

      smd.parser_end(parser);
      renderer$.set(null);
      parser$.set(null);
    }
  );

  const [lightboxUrl, setLightboxUrl] = useState<string | null>(null);
  const [lightboxName, setLightboxName] = useState('');

  const getFileExtension = (filename: string) => {
    const ext = filename.split('.').pop()?.toLowerCase() || '';
    return ext;
  };

  const renderFiles = () => {
    if (!message$.files.get()?.length) return null;

    // An image the agent looked at is tool input, not output: keep it small.
    const viewed = viewedImages(message$.get());
    if (viewed.length > 0) {
      return (
        <ViewedImageThumbnails
          images={viewed}
          conversationId={conversationId}
          serverId={serverId}
        />
      );
    }

    return (
      <div className="mt-2 space-y-2">
        <Memo>
          {() => {
            return message$.files.map((filename$) => {
              // Remove any parent directory references and normalize path
              const filename = filename$.get();
              const sanitizedPath = filename
                .split('/')
                .filter((part) => part !== '..')
                .join('/');
              const encodedPath = sanitizedPath.split('/').map(encodeURIComponent).join('/');
              const fileUrl = `${connectionConfig.baseUrl}/api/v2/conversations/${encodeURIComponent(conversationId)}/files/${encodedPath}`;
              const isImage = /\.(jpg|jpeg|png|gif|webp|svg)$/i.test(filename);

              // Get just the filename without path for display
              const displayName = sanitizedPath.split('/').pop() || sanitizedPath;
              const ext = getFileExtension(filename);

              if (isImage) {
                return (
                  <div key={filename} className="max-w-md">
                    <Tooltip>
                      <TooltipTrigger asChild>
                        <button
                          type="button"
                          className="block cursor-zoom-in text-left"
                          onClick={() => {
                            setLightboxUrl(fileUrl);
                            setLightboxName(displayName);
                          }}
                        >
                          <div className="relative">
                            <img
                              src={fileUrl}
                              alt={displayName}
                              className="rounded-md border border-border transition-opacity hover:opacity-90"
                              onError={(e) => {
                                const img = e.currentTarget;
                                const errorDiv = img.parentElement?.querySelector('.error-message');
                                if (errorDiv) {
                                  if (img.src.includes('..')) {
                                    errorDiv.textContent =
                                      '⚠️ Cannot access files outside the workspace';
                                  } else {
                                    errorDiv.textContent = '⚠️ Failed to load image';
                                  }
                                  errorDiv.classList.remove('hidden');
                                }
                                img.classList.add('hidden');
                              }}
                            />
                            <div className="error-message hidden rounded-md border border-red-200 bg-red-50 p-4 text-sm text-red-600 dark:border-red-800 dark:bg-red-900/20 dark:text-red-400"></div>
                          </div>
                        </button>
                      </TooltipTrigger>
                      <TooltipContent side="top">
                        <p className="font-medium">{displayName}</p>
                        <p className="text-xs text-muted-foreground">
                          {ext.toUpperCase()} image — click to expand
                        </p>
                      </TooltipContent>
                    </Tooltip>
                    <div className="mt-1 text-xs text-muted-foreground">{displayName}</div>
                  </div>
                );
              }

              return (
                <div key={filename}>
                  <Tooltip>
                    <TooltipTrigger asChild>
                      <div className="inline-flex items-center gap-2 rounded-md border border-border bg-muted/50 px-3 py-1.5 text-sm transition-colors hover:bg-muted">
                        <FileText className="h-4 w-4 text-muted-foreground" />
                        <span className="max-w-[200px] truncate">{displayName}</span>
                        <a
                          href={fileUrl}
                          download={displayName}
                          className="text-muted-foreground transition-colors hover:text-foreground"
                          onClick={(e) => e.stopPropagation()}
                          title="Download"
                        >
                          <Download className="h-3.5 w-3.5" />
                        </a>
                        <button
                          className="text-muted-foreground transition-colors hover:text-foreground"
                          onClick={(e) => {
                            e.stopPropagation();
                            const isAttachment = sanitizedPath.startsWith('attachments/');
                            const dir = sanitizedPath.includes('/')
                              ? sanitizedPath.substring(0, sanitizedPath.lastIndexOf('/'))
                              : '';
                            // Strip 'attachments/' prefix: the explorer root is already logdir/attachments/
                            const explorerPath = isAttachment
                              ? dir.replace(/^attachments\/?/, '')
                              : dir;
                            workspaceNavigateTo$.set({
                              path: explorerPath,
                              root: isAttachment ? 'attachments' : 'workspace',
                              selectName: sanitizedPath.substring(
                                sanitizedPath.lastIndexOf('/') + 1
                              ),
                              source: { conversationId, serverId },
                            });
                            rightSidebarVisible$.set(true);
                            rightSidebarActiveTab$.set('workspace');
                          }}
                          title="Open in workspace viewer"
                        >
                          <FolderOpen className="h-3.5 w-3.5" />
                        </button>
                        <a
                          href={fileUrl}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="text-muted-foreground transition-colors hover:text-foreground"
                          onClick={(e) => e.stopPropagation()}
                          title="Open in new tab"
                        >
                          <ExternalLink className="h-3.5 w-3.5" />
                        </a>
                      </div>
                    </TooltipTrigger>
                    <TooltipContent side="top">
                      <p className="font-medium">{displayName}</p>
                      <p className="text-xs text-muted-foreground">
                        {ext ? ext.toUpperCase() + ' file' : 'File'} — {sanitizedPath}
                      </p>
                    </TooltipContent>
                  </Tooltip>
                </div>
              );
            });
          }}
        </Memo>

        {/* Image lightbox dialog */}
        <Dialog open={!!lightboxUrl} onOpenChange={(open) => !open && setLightboxUrl(null)}>
          <DialogContent className="max-h-[90vh] max-w-[90vw] overflow-hidden p-0">
            <div className="flex flex-col">
              <div className="flex items-center justify-between border-b px-4 py-2 pr-12">
                <DialogTitle className="truncate text-sm font-medium">{lightboxName}</DialogTitle>
                <a
                  href={lightboxUrl || ''}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="flex items-center gap-1 text-xs text-muted-foreground hover:text-foreground"
                >
                  <ExternalLink className="h-3 w-3" />
                  Open original
                </a>
              </div>
              <div className="flex items-center justify-center bg-black/5 p-4 dark:bg-white/5">
                {lightboxUrl && (
                  <img
                    src={lightboxUrl}
                    alt={lightboxName}
                    className="max-h-[80vh] max-w-full rounded object-contain"
                  />
                )}
              </div>
            </div>
          </DialogContent>
        </Dialog>
      </div>
    );
  };

  const isUser$ = useObservable(() => message$.role.get() === 'user');
  const isAssistant$ = useObservable(() => message$.role.get() === 'assistant');
  const isSystem$ = useObservable(() => message$.role.get() === 'system');
  const isError$ = useObservable(() => isSystemErrorContent(previousContent$.get()));
  const isSuccess$ = useObservable(() => isSystemSuccessContent(previousContent$.get()));

  // Everything in this row that renders per message rather than per token reads
  // single fields: `message$.get()` would re-render it for each streamed token.
  const isEmptyAssistant$ = useObservable(
    () => message$.role.get() === 'assistant' && !message$.content.get()
  );
  const isFromTool = () =>
    hasToolProvenance({ call_id: message$.call_id.get(), metadata: message$.metadata.get() });

  const copied$ = useObservable(false);

  const handleCopy = async () => {
    const content = message$.content.peek();
    if (content) {
      try {
        await navigator.clipboard.writeText(content);
        copied$.set(true);
        setTimeout(() => copied$.set(false), 2000);
      } catch (err) {
        console.error('Failed to copy to clipboard:', err);
      }
    }
  };

  const chainType$ = useMessageChainType(message$, previousMessage$, nextMessage$);

  // Compute visual chain once: adjusts chain type to avoid border issues next to borderless
  // assistant messages. Used by both messageClasses$ and wrapperClasses$.
  const visualChain$ = useObservable(() => {
    const chain = chainType$.get();
    const prevIsAssistant = previousMessage$?.role?.get() === 'assistant';
    const nextIsAssistant = nextMessage$?.role?.get() === 'assistant';
    let visualChain = chain;
    if (prevIsAssistant && (visualChain === 'middle' || visualChain === 'end')) {
      visualChain = visualChain === 'middle' ? 'start' : 'standalone';
    }
    if (nextIsAssistant && (visualChain === 'middle' || visualChain === 'start')) {
      visualChain = visualChain === 'middle' ? 'end' : 'standalone';
    }
    return visualChain;
  });

  const messageClasses$ = useObservable(() => {
    const isAssistant = isAssistant$.get();

    // Assistant messages: borderless, page-native surface with subtle hover highlight
    if (isAssistant) {
      return 'text-foreground rounded-lg hover:bg-accent/30 transition-colors';
    }

    // Role-specific background + border colors
    const roleClasses = isUser$.get()
      ? 'bg-[#EAF4FF] text-black dark:bg-[#2A3441] dark:text-white ml-auto w-fit max-w-full'
      : isSystem$.get()
        ? 'font-mono border ' +
          (isError$.get()
            ? 'bg-[#FFF2F2] text-red-600 dark:bg-[#440000] dark:text-red-300 border-red-400 dark:border-red-800'
            : isSuccess$.get()
              ? 'bg-[#F0FDF4] text-green-700 dark:bg-[#003300] dark:text-green-200 border-green-400 dark:border-green-800'
              : 'bg-[#DDD] text-[#111] dark:bg-[#111] dark:text-gray-100 border-gray-200 dark:border-gray-800')
        : 'bg-card';

    // Chain rounding + borders for non-assistant messages
    const visualChain = visualChain$.get();
    const chainClasses = [
      (visualChain === 'standalone' && 'rounded-lg') || '',
      (visualChain === 'start' && 'rounded-t-lg') || '',
      (visualChain === 'end' && 'rounded-b-lg') || '',
      (visualChain !== 'start' && visualChain !== 'standalone' && 'border-t-0') || '',
      'border',
    ].join(' ');

    return `${roleClasses} ${chainClasses}`;
  });
  const wrapperClasses$ = useObservable(() => {
    const isAssistant = isAssistant$.get();

    // Assistant messages get consistent spacing (not tight chain spacing)
    if (isAssistant) {
      return 'mt-2 mb-2';
    }

    // Use visual chain to avoid tight overlap with borderless assistant messages
    const visualChain = visualChain$.get();
    return `
        ${visualChain !== 'start' && visualChain !== 'standalone' ? '-mt-[2px]' : 'mt-4'}
        ${visualChain === 'standalone' ? 'mb-4' : 'mb-0'}
      `;
  });

  // `Computed`, not `Memo`: `Memo` ignores prop changes, which would freeze
  // every prop below (step roles and saved-log neighbours arrive after mount).
  return (
    <Computed>
      {() => {
        // The row can leave the log before the parent unmounts this component.
        if (message$.role.get() === undefined) return null;
        return (
          <div className={`role-${message$.role.get()} ${wrapperClasses$.get()}`}>
            <div className={compact ? 'min-w-0' : 'mx-auto max-w-3xl px-4'}>
              <div className="relative">
                {!hideAvatar && (
                  // Render the avatar only on medium+ screens. On small screens, the avatar is hidden to save space.
                  <div className={`hidden md:flex`}>
                    <MessageAvatar
                      role$={message$.role}
                      isError$={isError$}
                      isSuccess$={isSuccess$}
                      chainType$={chainType$}
                      agentAvatarUrl={agentAvatarUrl}
                      agentName={agentName}
                      userColor={client.userInfo$?.color?.get() ?? undefined}
                      userAvatarUrl={
                        client.userInfo$?.avatar?.get() && client.baseUrl
                          ? `${client.baseUrl.replace(/\/+$/, '')}/api/v2/user/avatar`
                          : undefined
                      }
                      userName={client.userInfo$?.name?.get() ?? undefined}
                    />
                  </div>
                )}

                <div
                  className={
                    compact
                      ? 'min-w-0'
                      : `md:px-12 ${isToolResult ? 'md:ml-4 md:border-l-2 md:border-border/40' : ''}`
                  }
                >
                  <div
                    className={`group/message relative flex flex-col ${messageClasses$.get()}`}
                    style={
                      message$.role.get() === 'assistant' && agentColor
                        ? { borderLeft: `3px solid ${agentColor}` }
                        : undefined
                    }
                  >
                    {/* Per-message actions — rendered under the message (order-last),
                        aligned left for assistant/system and right for user. */}
                    <div
                      className={`order-last flex max-h-0 items-center gap-0.5 overflow-hidden px-1 opacity-0 transition-all duration-150 group-hover/message:max-h-9 group-hover/message:opacity-100 coarse:flex-wrap coarse:group-hover/message:max-h-24 ${
                        message$.role.get() === 'user' ? 'flex-row-reverse self-end' : 'self-start'
                      }`}
                    >
                      <Memo>
                        {() => (
                          <MessageMetaLabel
                            timestamp={message$.timestamp.get()}
                            metadata={message$.metadata.get()}
                          />
                        )}
                      </Memo>
                      {onEdit &&
                        messageIndex !== undefined &&
                        message$.role.get() === 'user' &&
                        !isEditing$.get() && (
                          <Button
                            variant="ghost"
                            size="sm"
                            onClick={() => {
                              editSession.current += 1;
                              editContent$.set(message$.content.get());
                              editAutoFocus$.set(true);
                              isEditing$.set(true);
                            }}
                            className="h-7 w-7 p-0 coarse:h-11 coarse:w-10"
                            aria-label="Edit message"
                          >
                            <Pencil size={14} />
                          </Button>
                        )}
                      {messageIndex !== undefined && message$.role.get() === 'assistant' && (
                        <>
                          {onRerun && (
                            <Button
                              variant="ghost"
                              size="sm"
                              onClick={() => onRerun(messageIndex)}
                              className="h-7 w-7 p-0 coarse:h-11 coarse:w-10"
                              aria-label="Re-run tools"
                              title="Re-run tools"
                            >
                              <Play size={14} />
                            </Button>
                          )}
                          {onRegenerate && (
                            <Button
                              variant="ghost"
                              size="sm"
                              onClick={() => onRegenerate(messageIndex)}
                              className="h-7 w-7 p-0 coarse:h-11 coarse:w-10"
                              aria-label="Regenerate"
                              title="Regenerate response"
                            >
                              <RefreshCw size={14} />
                            </Button>
                          )}
                        </>
                      )}
                      {onFork && messageIndex !== undefined && !isEditing$.get() && (
                        <Button
                          variant="ghost"
                          size="sm"
                          onClick={() => onFork(messageIndex)}
                          className="h-7 w-7 p-0 coarse:h-11 coarse:w-10"
                          aria-label="Fork from here"
                          title="Fork from here"
                        >
                          <GitBranch size={14} />
                        </Button>
                      )}
                      {message$.role.get() === 'assistant' && isSpeechSupported() && (
                        <Button
                          variant="ghost"
                          size="sm"
                          onClick={() =>
                            isSpeakingThis
                              ? stopSpeaking()
                              : speakTextNow(message$.content.get() ?? '', ttsKey ?? undefined)
                          }
                          className="h-7 w-7 p-0 coarse:h-11 coarse:w-10"
                          aria-label={isSpeakingThis ? 'Stop reading' : 'Read aloud'}
                          title={isSpeakingThis ? 'Stop reading' : 'Read aloud'}
                        >
                          {isSpeakingThis ? <Square size={14} /> : <Volume2 size={14} />}
                        </Button>
                      )}
                      <Button
                        variant="ghost"
                        size="sm"
                        onClick={handleCopy}
                        className="h-7 w-7 p-0 coarse:h-11 coarse:w-10"
                        aria-label="Copy message"
                      >
                        {copied$.get() ? <Check size={14} /> : <Clipboard size={14} />}
                      </Button>
                      {onDelete &&
                        messageIndex !== undefined &&
                        message$.role.get() !== 'system' && (
                          <Button
                            variant="ghost"
                            size="sm"
                            onClick={() => {
                              if (
                                window.confirm(
                                  'Delete this message? A backup branch will be created.'
                                )
                              ) {
                                onDelete(messageIndex);
                              }
                            }}
                            className="h-7 w-7 p-0 text-destructive hover:text-destructive coarse:h-11 coarse:w-10"
                            aria-label="Delete message"
                            title="Delete message"
                          >
                            <Trash2 size={14} />
                          </Button>
                        )}
                    </div>
                    <div className="px-3 py-1.5">
                      {isEditing$.get() ? (
                        <ChatInput
                          conversationId={conversationId}
                          autoFocus$={editAutoFocus$}
                          value={editContent$.get()}
                          onChange={(next) =>
                            editContent$.set(
                              typeof next === 'function' ? next(editContent$.get()) : next
                            )
                          }
                          editMode
                          editFiles={message$.files?.get()?.map(String)}
                          onEditSave={async (content, files, pendingFiles, truncate) => {
                            const owner = editSession.current;
                            const saved = await onEdit?.(
                              messageIndex!,
                              content,
                              truncate,
                              files,
                              pendingFiles
                            );
                            if (saved !== false && owner === editSession.current) {
                              isEditing$.set(false);
                            }
                          }}
                          onEditCancel={() => {
                            editSession.current += 1;
                            isEditing$.set(false);
                          }}
                        />
                      ) : (
                        <>
                          <ResultRow
                            stable={isFromTool()}
                            tool={resultTool}
                            summary={resultSummary}
                            lines={resultLines}
                            failed={resultFailed}
                            denied={resultDenied}
                            openKey={resultOpenKey}
                            onOpenChange={onResultOpenChange}
                          >
                            <Memo>
                              {() => {
                                const role = message$.role.get();
                                const content =
                                  role === 'system' ? (message$.content.get() ?? '') : '';
                                // Tool results may embed a third-party 402 body;
                                // only a step-level error is a provider refusal.
                                if (
                                  role === 'system' &&
                                  !isFromTool() &&
                                  isSystemErrorContent(content)
                                ) {
                                  const presentation = getApiErrorPresentation(content);
                                  const noProvider =
                                    presentation.description === NO_PROVIDER_ERROR_DESCRIPTION;
                                  if (presentation.details || noProvider) {
                                    return (
                                      <div className="space-y-2 text-sm">
                                        <p>{presentation.description}</p>
                                        {noProvider &&
                                          (!serverId || serverId === activeServerId) && (
                                            <Button
                                              size="sm"
                                              variant="link"
                                              className="h-5 px-0 text-xs"
                                              onClick={openProviderSetup}
                                            >
                                              Set up provider
                                            </Button>
                                          )}
                                        {presentation.details && (
                                          <details className="rounded border border-black/10 dark:border-white/20">
                                            <summary className="cursor-pointer select-none px-2 py-1 text-xs font-medium">
                                              Technical details
                                            </summary>
                                            <pre className="max-h-64 overflow-auto whitespace-pre-wrap break-words border-t border-black/10 bg-black/5 p-2 font-mono text-[11px] leading-relaxed dark:border-white/20 dark:bg-white/10">
                                              {presentation.details}
                                            </pre>
                                          </details>
                                        )}
                                      </div>
                                    );
                                  }
                                }

                                const isEmptyAssistantMessage = isEmptyAssistant$.get();

                                const className =
                                  'chat-message prose prose-sm dark:prose-invert prose-pre:overflow-x-auto prose-pre:max-w-[calc(100vw-16rem)]';
                                // The parser writes to its div and clears it, so React must
                                // not render children there. Separate keys also drop the old
                                // text when this row passes to a reply that is still empty.
                                return isEmptyAssistantMessage ? (
                                  <div key="thinking" className={className}>
                                    <span className="text-muted-foreground">Thinking...</span>
                                  </div>
                                ) : (
                                  <div
                                    key={isUser$.get() ? 'typed' : 'content'}
                                    ref={contentCallbackRef}
                                    className={className}
                                  />
                                );
                              }}
                            </Memo>
                          </ResultRow>
                          {renderFiles()}
                        </>
                      )}
                    </div>
                    {/* Failed message indicator. `Computed`, not `Memo`: the saved-log
                        neighbours arrive as new props after mount (step roles,
                        appended rows), and `Memo` ignores prop changes. */}
                    <Computed>
                      {() => {
                        // Replies only show a failed status; skip their streamed content.
                        if (
                          message$.role.get() === 'assistant' &&
                          message$._status.get() !== 'failed'
                        )
                          return null;
                        const msg = message$.get() as Message | undefined;
                        if (!msg) return null;
                        const failed = msg._status === 'failed';
                        // After a reload only the persisted step error remains.
                        const persistedError = failed
                          ? undefined
                          : persistedPromptError(
                              msg,
                              nextLogMessage$?.get(),
                              messagesAfterNextLog$?.get()
                            );
                        if (!failed && !persistedError) return null;
                        // An ambiguous save cannot be retried without risking a duplicate: say so
                        // here instead of offering a Retry that only toasts the reason. The next
                        // look at the server's log settles it (mergeReconnectSnapshot).
                        const unconfirmed = failed && msg._retry?.persistence === 'unknown';
                        const error = msg._error || persistedError || 'Failed to send';
                        const message = unconfirmed
                          ? `${error.replace(/\.$/, '')}. Not confirmed saved: copy it, then refresh to check before sending again.`
                          : error;
                        // The host matches on the error itself, without the guidance.
                        const purchaseUrl = getCreditPurchaseUrl?.(error, client.baseUrl);
                        return (
                          <div className="flex flex-wrap items-center gap-2 px-3 py-1 text-xs text-destructive dark:text-red-400">
                            <AlertCircle className="h-3 w-3 shrink-0" />
                            <span className="min-w-0 flex-1 basis-48">{message}</span>
                            {purchaseUrl && (
                              <Button
                                asChild
                                size="sm"
                                variant="link"
                                className="h-5 shrink-0 px-1.5 text-xs text-destructive dark:text-red-400"
                              >
                                <a href={purchaseUrl}>Buy credits</a>
                              </Button>
                            )}
                            {/* The wizard configures the active server only. */}
                            {message === NO_PROVIDER_ERROR_DESCRIPTION &&
                              (!serverId || serverId === activeServerId) && (
                                <Button
                                  size="sm"
                                  variant="link"
                                  className="h-5 shrink-0 px-1.5 text-xs text-destructive dark:text-red-400"
                                  onClick={openProviderSetup}
                                >
                                  Set up provider
                                </Button>
                              )}
                            {/* Retry resends a client-side failed prompt only */}
                            {failed && onRetry && !unconfirmed && (
                              <Button
                                variant="ghost"
                                size="sm"
                                className="h-5 gap-1 px-1.5 text-xs text-destructive hover:text-destructive dark:text-red-400 dark:hover:text-red-300"
                                onClick={() => onRetry(msg)}
                              >
                                <RotateCcw className="h-3 w-3" />
                                Retry
                              </Button>
                            )}
                          </div>
                        );
                      }}
                    </Computed>
                  </div>
                </div>
              </div>
            </div>
          </div>
        );
      }}
    </Computed>
  );
};

export const ChatMessage = memo(ChatMessageComponent);
