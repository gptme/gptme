import {
  attachToolBlockPanelOpener,
  registerToolPreviewBlock,
  TOOL_BLOCK_SELECTED_CLASS,
} from '../toolBlockPanel';
import {
  conversations$,
  initConversation,
  replaceLog,
  setCurrentBranch,
} from '@/stores/conversations';
import {
  rightSidebarActiveTab$,
  rightSidebarVisible$,
  selectedStep$,
  selectedToolBlock$,
  openStepInPanel,
  retainStepGroupView,
} from '@/stores/sidebar';

function build(open = false) {
  const root = document.createElement('div');
  root.innerHTML = `
    <details class="tool-block"${open ? ' open' : ''}><summary data-langtag="shell">shell</summary><pre><code>line1\nline2\n</code></pre></details>
    <details class="tool-block"><summary data-langtag="result">result</summary><pre><code>output</code></pre></details>
    <details><summary data-langtag="python">python</summary><pre><code>print(1)</code></pre></details>`;
  root.setAttribute('data-tool-panel-host', '');
  document.body.appendChild(root);
  attachToolBlockPanelOpener(root, () => ({ conversationId: 'c1', messageIndex: 7 }));
  return root;
}

const tick = () => new Promise<void>((resolve) => setTimeout(resolve, 0));

const click = (el: Element, init: MouseEventInit = {}) => {
  const ev = new MouseEvent('click', { bubbles: true, cancelable: true, ...init });
  el.dispatchEvent(ev);
  return ev;
};

describe('tool block side panel opener', () => {
  beforeEach(() => {
    document.body.innerHTML = '';
    selectedStep$.set(null);
    selectedToolBlock$.set(null);
    rightSidebarVisible$.set(false);
    rightSidebarActiveTab$.set(null);
  });

  it('opens a collapsed tool block in the panel without toggling it inline', async () => {
    const root = build();
    const [first, second] = Array.from(root.querySelectorAll('details'));
    const ev = click(second.querySelector('summary')!);

    expect(ev.defaultPrevented).toBe(true);
    expect(second.hasAttribute('open')).toBe(false);
    expect(selectedToolBlock$.get()).toEqual({
      conversationId: 'c1',
      messageIndex: 7,
      blockIndex: 1,
      lang: 'result',
      text: 'output',
    });
    await tick();
    expect(rightSidebarVisible$.get()).toBe(true);
    expect(rightSidebarActiveTab$.get()).toBe('step');
    expect(second.classList.contains(TOOL_BLOCK_SELECTED_CLASS)).toBe(true);
    expect(first.classList.contains(TOOL_BLOCK_SELECTED_CLASS)).toBe(false);
  });

  it('moves the highlight when another block is opened and clears it on close', async () => {
    const root = build();
    const [first, second] = Array.from(root.querySelectorAll('details'));
    click(first.querySelector('summary')!);
    expect(selectedToolBlock$.get()?.text).toBe('line1\nline2');
    click(second.querySelector('summary')!);
    await tick();
    expect(first.classList.contains(TOOL_BLOCK_SELECTED_CLASS)).toBe(false);
    expect(second.classList.contains(TOOL_BLOCK_SELECTED_CLASS)).toBe(true);
    rightSidebarVisible$.set(false);
    await tick();
    expect(second.classList.contains(TOOL_BLOCK_SELECTED_CLASS)).toBe(false);
    // Dismissing the panel (sheet swipe, desktop collapse) drops the selection too.
    expect(selectedToolBlock$.get()).toBeNull();
  });

  it('restores the highlight when the row is re-rendered', async () => {
    const root = build();
    click(root.querySelectorAll('summary')[1]);
    await tick();
    const fresh = root.querySelectorAll('details')[1].cloneNode(true) as HTMLElement;
    fresh.classList.remove(TOOL_BLOCK_SELECTED_CLASS);
    root.querySelectorAll('details')[1].replaceWith(fresh);
    await tick();
    expect(fresh.classList.contains(TOOL_BLOCK_SELECTED_CLASS)).toBe(true);
  });

  it.each(['replace', 'truncate', 'branch', 'content'])(
    'drops a snapshot after %s changes its source',
    async (change) => {
      initConversation('c1');
      const log = Array.from({ length: 8 }, () => ({
        role: 'assistant' as const,
        content: 'original',
      }));
      replaceLog('c1', log);
      const root = build();
      click(root.querySelector('summary')!);
      const conv = conversations$.get('c1')!;
      if (change === 'branch') {
        conv.data.branches.set({ other: log });
        setCurrentBranch('c1', 'other');
      } else if (change === 'content') {
        conv.data.log[7].content.set('replacement');
      } else {
        replaceLog('c1', change === 'truncate' ? [] : log);
      }
      await tick();
      expect(selectedToolBlock$.peek()).toBeNull();
      expect(root.querySelector(`.${TOOL_BLOCK_SELECTED_CLASS}`)).toBeNull();
      conversations$.delete('c1');
    }
  );

  it('keeps the click-time snapshot while its source streams append-only content', () => {
    initConversation('c1');
    replaceLog(
      'c1',
      Array.from({ length: 8 }, () => ({ role: 'assistant', content: 'original' }))
    );
    const root = build();
    click(root.querySelector('summary')!);
    const snapshot = selectedToolBlock$.peek();
    conversations$.get('c1')!.data.log[7].content.set('original appended');
    expect(selectedToolBlock$.peek()).toEqual(snapshot);
    rightSidebarVisible$.set(false);
    conversations$.delete('c1');
  });

  it('only highlights the selected message', async () => {
    const a = build();
    const b = document.createElement('div');
    b.innerHTML = a.innerHTML;
    document.body.appendChild(b);
    attachToolBlockPanelOpener(b, () => ({ conversationId: 'c1', messageIndex: 8 }));
    click(a.querySelector('summary')!);
    await tick();
    expect(a.querySelector(`.${TOOL_BLOCK_SELECTED_CLASS}`)).not.toBeNull();
    expect(b.querySelector(`.${TOOL_BLOCK_SELECTED_CLASS}`)).toBeNull();
  });

  it('opens completed tool previews (no tool-block class) with their full text', () => {
    const root = document.createElement('div');
    root.innerHTML =
      '<details><summary data-langtag="shell">shell</summary><div class="p-3">preview</div></details>';
    root.setAttribute('data-tool-panel-host', '');
    registerToolPreviewBlock(root.querySelector('details'), 'ls -la\necho done');
    attachToolBlockPanelOpener(root, () => ({ conversationId: 'c1', messageIndex: 3 }));
    const ev = click(root.querySelector('summary')!);
    expect(ev.defaultPrevented).toBe(true);
    expect(selectedToolBlock$.get()).toMatchObject({
      blockIndex: 0,
      lang: 'shell',
      text: 'ls -la\necho done',
    });
  });

  it('preserves the selection when the same conversation remounts during a layout change', async () => {
    const release = retainStepGroupView('c1');
    const root = build();
    click(root.querySelector('summary')!);
    const selection = selectedToolBlock$.peek();
    release();
    const releaseRemounted = retainStepGroupView('c1');
    await tick();
    expect(selectedToolBlock$.peek()).toEqual(selection);
    releaseRemounted();
    await tick();
    expect(selectedToolBlock$.peek()).toBeNull();
  });

  it('drops the selection when its conversation is no longer displayed', async () => {
    const release = retainStepGroupView('c1');
    const root = build();
    click(root.querySelector('summary')!);
    expect(selectedToolBlock$.get()).not.toBeNull();
    release();
    await tick();
    expect(selectedToolBlock$.get()).toBeNull();
  });

  it('opening a step group replaces the selected tool block', async () => {
    const root = build();
    click(root.querySelector('summary')!);
    openStepInPanel('c1', 2);
    await tick();
    expect(selectedToolBlock$.get()).toBeNull();
    expect(root.querySelector(`.${TOOL_BLOCK_SELECTED_CLASS}`)).toBeNull();
  });

  it.each([['shiftKey'], ['altKey'], ['ctrlKey'], ['metaKey']])(
    'modifier-click (%s) keeps the native inline toggle',
    (mod) => {
      const root = build();
      const ev = click(root.querySelector('summary')!, { [mod]: true });
      expect(ev.defaultPrevented).toBe(false);
      expect(selectedToolBlock$.get()).toBeNull();
    }
  );

  it('leaves already-open blocks and non-tool blocks to the native toggle', () => {
    const root = build(true);
    const [open, , plain] = Array.from(root.querySelectorAll('details'));
    expect(click(open.querySelector('summary')!).defaultPrevented).toBe(false);
    expect(click(plain.querySelector('summary')!).defaultPrevented).toBe(false);
    expect(selectedToolBlock$.get()).toBeNull();
  });

  it('keeps the native toggle when no details-panel host is available', () => {
    const root = build();
    root.removeAttribute('data-tool-panel-host');
    expect(click(root.querySelector('summary')!).defaultPrevented).toBe(false);
    expect(selectedToolBlock$.get()).toBeNull();
    root.setAttribute('data-tool-panel-host', '');
    // The first click performed the native open; collapse before retrying.
    root.querySelector('details')!.removeAttribute('open');
    expect(click(root.querySelector('summary')!).defaultPrevented).toBe(true);
  });

  it('preserves inline reopening with blocks open by default', () => {
    const root = document.createElement('div');
    root.setAttribute('data-tool-panel-host', '');
    root.innerHTML =
      '<details class="tool-block" open><summary>shell</summary><pre><code>x</code></pre></details>';
    attachToolBlockPanelOpener(root, () => ({
      conversationId: 'c1',
      blocksDefaultOpen: true,
    }));
    const block = root.querySelector('details')!;
    expect(click(block.querySelector('summary')!).defaultPrevented).toBe(false);
    block.removeAttribute('open');
    expect(click(block.querySelector('summary')!).defaultPrevented).toBe(false);
    expect(selectedToolBlock$.get()).toBeNull();
  });

  it('highlights both views of the same logical block in a split conversation', async () => {
    const left = build();
    const right = build();
    click(left.querySelector('summary')!);
    await tick();
    for (const root of [left, right]) {
      expect(root.querySelector('details')!.classList.contains(TOOL_BLOCK_SELECTED_CLASS)).toBe(
        true
      );
      expect(root.querySelectorAll(`.${TOOL_BLOCK_SELECTED_CLASS}`)).toHaveLength(1);
    }
    rightSidebarVisible$.set(false);
    await tick();
    expect(left.querySelector(`.${TOOL_BLOCK_SELECTED_CLASS}`)).toBeNull();
    expect(right.querySelector(`.${TOOL_BLOCK_SELECTED_CLASS}`)).toBeNull();
  });

  it('does not attach twice to the same node', () => {
    const root = build();
    attachToolBlockPanelOpener(root, () => ({ conversationId: 'other' }));
    click(root.querySelectorAll('summary')[1]);
    expect(selectedToolBlock$.get()?.conversationId).toBe('c1');
  });

  it('stays inline when the message is already inside the panel', () => {
    // A valid panel host, so the inline-in-panel flag is the only reason the
    // click is not routed (the no-host fallback is covered separately above).
    const makeRoot = (inlineToolBlocks: boolean) => {
      const root = document.createElement('div');
      root.setAttribute('data-tool-panel-host', '');
      root.innerHTML =
        '<details class="tool-block"><summary data-langtag="shell">s</summary><pre><code>x</code></pre></details>';
      document.body.appendChild(root);
      attachToolBlockPanelOpener(root, () => ({ conversationId: 'c1', inlineToolBlocks }));
      return root;
    };
    expect(click(makeRoot(true).querySelector('summary')!).defaultPrevented).toBe(false);
    expect(selectedToolBlock$.get()).toBeNull();
    // Control: the same fixture without the flag is routed to the panel.
    expect(click(makeRoot(false).querySelector('summary')!).defaultPrevented).toBe(true);
  });
});
