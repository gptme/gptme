import { observe } from '@legendapp/state';
import type { ToolUse } from '@/types/conversation';
import { conversations$ } from '@/stores/conversations';
import {
  openToolBlockInPanel,
  rightSidebarActiveTab$,
  rightSidebarVisible$,
  selectedToolBlock$,
} from '@/stores/sidebar';

export interface ToolBlockContext {
  conversationId: string;
  messageIndex?: number;
  /** Keep blocks expanding inline (the message already lives in the side panel) */
  inlineToolBlocks?: boolean;
  /** Respect the preference to expand and collapse tool blocks in the transcript. */
  blocksDefaultOpen?: boolean;
}

/** CSS class marking the tool block that is currently shown in the side panel. */
export const TOOL_BLOCK_SELECTED_CLASS = 'tool-block-selected';

/**
 * Full text of tool blocks that were upgraded to a ToolPreview. The renderer drops their
 * `tool-block` class (ToolPreview owns the bounded height), so they are tracked here instead.
 */
const previewText = new WeakMap<Element, { text: string; toolUse?: ToolUse }>();

export function registerToolPreviewBlock(
  details: Element | null | undefined,
  text: string,
  toolUse?: ToolUse
): void {
  if (details?.tagName === 'DETAILS') previewText.set(details, { text, toolUse });
}

const isPanelBlock = (el: Element): el is HTMLDetailsElement =>
  el.tagName === 'DETAILS' && (el.classList.contains('tool-block') || previewText.has(el));

/** The blocks of one message that can open in the panel, in document order. */
const panelBlocks = (root: HTMLElement) =>
  Array.from(root.querySelectorAll('details')).filter(isPanelBlock);

const roots = new Map<HTMLElement, () => ToolBlockContext>();

/**
 * Derive the highlight from the selection (not from a held element), so it survives the
 * virtualized transcript remounting a row and ChatMessage rebuilding its content.
 */
function applyHighlight(root: HTMLElement, ctx: ToolBlockContext): void {
  const sel =
    rightSidebarVisible$.peek() && rightSidebarActiveTab$.peek() === 'step'
      ? selectedToolBlock$.peek()
      : null;
  const mine =
    !!sel &&
    !ctx.inlineToolBlocks &&
    sel.conversationId === ctx.conversationId &&
    sel.messageIndex === ctx.messageIndex;
  const marked = root.querySelectorAll(`.${TOOL_BLOCK_SELECTED_CLASS}`);
  if (!mine && marked.length === 0) return;
  panelBlocks(root).forEach((el, i) =>
    el.classList.toggle(TOOL_BLOCK_SELECTED_CLASS, mine && i === sel!.blockIndex)
  );
}

let subscribed = false;
function subscribeOnce(): void {
  if (subscribed) return;
  subscribed = true;
  const refresh = () => roots.forEach((getCtx, root) => applyHighlight(root, getCtx()));
  let stopWatchingSource: (() => void) | undefined;
  selectedToolBlock$.onChange(() => {
    stopWatchingSource?.();
    stopWatchingSource = undefined;
    const selection = selectedToolBlock$.peek();
    const conversation = selection && conversations$.get(selection.conversationId);
    if (selection && conversation?.peek() && selection.messageIndex !== undefined) {
      const revision = conversation.logRevision.peek();
      const messageIndex = selection.messageIndex;
      const sourceContent = () =>
        conversation.data.log[messageIndex - conversation.logOffset.get()]?.content.get();
      let previousContent = sourceContent();
      // A snapshot can stay frozen while streaming appends to its source, but must
      // not be attributed to a different message after edit, truncate or branch switch.
      stopWatchingSource = observe(() => {
        const currentRevision = conversation.logRevision.get();
        const content = sourceContent();
        if (
          currentRevision !== revision ||
          content === undefined ||
          (previousContent !== undefined && !content.startsWith(previousContent))
        ) {
          selectedToolBlock$.set(null);
        }
        previousContent = content;
      });
    }
    refresh();
  });
  rightSidebarVisible$.onChange(refresh);
  rightSidebarActiveTab$.onChange(refresh);
}

/**
 * The panel context of the message that contains `el`, or undefined when that
 * message cannot open blocks in the side panel: it is not a registered chat
 * message, it already lives in the panel, or no layout hosts the panel.
 */
export function panelContextFor(el: Element | null): ToolBlockContext | undefined {
  if (!el?.closest('[data-tool-panel-host]')) return undefined;
  for (const [root, getContext] of roots) {
    if (!root.contains(el)) continue;
    const ctx = getContext();
    return ctx.inlineToolBlocks ? undefined : ctx;
  }
  return undefined;
}

/**
 * Plain-click on a collapsed tool block's summary opens its content in the right
 * panel, so reviewing a long output doesn't grow the transcript (gptme/gptme#5740).
 * Modifier-click (and an already-open block) keeps the native inline toggle.
 *
 * Tool blocks are plain `<details>` nodes built by the markdown renderer, so this is
 * a delegated listener on the message content node. Returns a disposer.
 */
export function attachToolBlockPanelOpener(
  root: HTMLElement,
  getContext: () => ToolBlockContext
): () => void {
  if (roots.has(root)) return () => {};
  roots.set(root, getContext);
  subscribeOnce();

  const onClick = (e: MouseEvent) => {
    const target = e.target;
    if (!(target instanceof Element)) return;
    const summary = target.closest('summary');
    const details = summary?.parentElement;
    if (!summary || !details || !isPanelBlock(details) || !root.contains(details)) return;
    if (details.hasAttribute('open')) return;
    if (e.shiftKey || e.altKey || e.ctrlKey || e.metaKey) return;
    const ctx = getContext();
    if (ctx.inlineToolBlocks || ctx.blocksDefaultOpen) return;
    // A standalone transcript (or a layout without a selected conversation) has
    // nowhere to display the snapshot. Leave its native disclosure usable.
    if (!root.closest('[data-tool-panel-host]')) return;

    // Cancel the native toggle: the transcript's DOM must not change.
    e.preventDefault();
    const preview = previewText.get(details);
    const text = preview?.text ?? details.querySelector('code')?.textContent ?? '';
    openToolBlockInPanel({
      conversationId: ctx.conversationId,
      messageIndex: ctx.messageIndex,
      blockIndex: panelBlocks(root).indexOf(details),
      lang: (summary as HTMLElement).dataset.langtag || '',
      text: preview?.toolUse ? text : text.replace(/\n$/, ''),
      ...(preview?.toolUse ? { toolUse: preview.toolUse } : {}),
    });
  };
  root.addEventListener('click', onClick);

  // Blocks appear while streaming and when the content is rebuilt: re-apply the highlight.
  const observer =
    typeof MutationObserver === 'undefined'
      ? null
      : new MutationObserver(() => applyHighlight(root, getContext()));
  observer?.observe(root, { childList: true, subtree: true });
  applyHighlight(root, getContext());

  return () => {
    root.removeEventListener('click', onClick);
    observer?.disconnect();
    roots.delete(root);
  };
}
