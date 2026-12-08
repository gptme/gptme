import { attachToolBlockPanelOpener } from '../toolBlockPanel';
import {
  rightSidebarActiveTab$,
  rightSidebarVisible$,
  selectedStep$,
  selectedToolBlock$,
  openStepInPanel,
  TOOL_BLOCK_SELECTED_CLASS,
} from '@/stores/sidebar';

function build(open = false) {
  const root = document.createElement('div');
  root.innerHTML = `
    <details class="tool-block"${open ? ' open' : ''}><summary data-langtag="shell">shell</summary><pre><code>line1\nline2\n</code></pre></details>
    <details class="tool-block"><summary data-langtag="result">result</summary><pre><code>output</code></pre></details>
    <details><summary data-langtag="python">python</summary><pre><code>print(1)</code></pre></details>`;
  document.body.appendChild(root);
  attachToolBlockPanelOpener(root, () => ({ conversationId: 'c1', messageIndex: 7 }));
  return root;
}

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

  it('opens a collapsed tool block in the panel without toggling it inline', () => {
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
    expect(rightSidebarVisible$.get()).toBe(true);
    expect(rightSidebarActiveTab$.get()).toBe('step');
    expect(second.classList.contains(TOOL_BLOCK_SELECTED_CLASS)).toBe(true);
    expect(first.classList.contains(TOOL_BLOCK_SELECTED_CLASS)).toBe(false);
  });

  it('moves the highlight when another block is opened and clears it on close', () => {
    const root = build();
    const [first, second] = Array.from(root.querySelectorAll('details'));
    click(first.querySelector('summary')!);
    expect(selectedToolBlock$.get()?.text).toBe('line1\nline2');
    click(second.querySelector('summary')!);
    expect(first.classList.contains(TOOL_BLOCK_SELECTED_CLASS)).toBe(false);
    expect(second.classList.contains(TOOL_BLOCK_SELECTED_CLASS)).toBe(true);
    rightSidebarVisible$.set(false);
    expect(second.classList.contains(TOOL_BLOCK_SELECTED_CLASS)).toBe(false);
  });

  it('opening a step group replaces the selected tool block', () => {
    const root = build();
    click(root.querySelector('summary')!);
    openStepInPanel('c1', 2);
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

  it('does not attach twice to the same node', () => {
    const root = build();
    attachToolBlockPanelOpener(root, () => ({ conversationId: 'other' }));
    click(root.querySelectorAll('summary')[1]);
    expect(selectedToolBlock$.get()?.conversationId).toBe('c1');
  });

  it('stays inline when the message is already inside the panel', () => {
    const root = document.createElement('div');
    root.innerHTML =
      '<details class="tool-block"><summary data-langtag="shell">s</summary><pre><code>x</code></pre></details>';
    attachToolBlockPanelOpener(root, () => ({ conversationId: 'c1', inlineToolBlocks: true }));
    expect(click(root.querySelector('summary')!).defaultPrevented).toBe(false);
    expect(selectedToolBlock$.get()).toBeNull();
  });
});
