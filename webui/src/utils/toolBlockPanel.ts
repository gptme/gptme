import { openToolBlockInPanel } from '@/stores/sidebar';

interface ToolBlockContext {
  conversationId: string;
  messageIndex?: number;
  /** Keep blocks expanding inline (the message already lives in the side panel) */
  inlineToolBlocks?: boolean;
}

const attached = new WeakSet<HTMLElement>();

/**
 * Plain-click on a collapsed tool block's summary opens its content in the right
 * panel, so reviewing a long output doesn't grow the transcript (gptme/gptme#5740).
 * Modifier-click (and an already-open block) keeps the native inline toggle.
 *
 * Tool blocks are plain `<details class="tool-block">` nodes built by the markdown
 * renderer, so this is a delegated listener on the message content node.
 */
export function attachToolBlockPanelOpener(
  root: HTMLElement,
  getContext: () => ToolBlockContext
): void {
  if (attached.has(root)) return;
  attached.add(root);
  root.addEventListener('click', (e: MouseEvent) => {
    const target = e.target;
    if (!(target instanceof Element)) return;
    const summary = target.closest('summary');
    const details = summary?.parentElement;
    if (!summary || !details || details.tagName !== 'DETAILS') return;
    if (!details.classList.contains('tool-block') || !root.contains(details)) return;
    if (details.hasAttribute('open')) return;
    if (e.shiftKey || e.altKey || e.ctrlKey || e.metaKey) return;
    const ctx = getContext();
    if (ctx.inlineToolBlocks) return;

    // Cancel the native toggle: the transcript's DOM must not change.
    e.preventDefault();
    const blocks = Array.from(root.querySelectorAll('details.tool-block'));
    openToolBlockInPanel(
      {
        conversationId: ctx.conversationId,
        messageIndex: ctx.messageIndex,
        blockIndex: blocks.indexOf(details),
        lang: (summary as HTMLElement).dataset.langtag || '',
        text: (details.querySelector('code')?.textContent ?? '').replace(/\n$/, ''),
      },
      details
    );
  });
}
