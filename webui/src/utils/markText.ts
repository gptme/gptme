const NAME = 'message-search';

// One highlight for the page, made of what each pane marked: two conversations
// side by side must not clear each other's words.
const marks = new Map<object, { observer: MutationObserver; ranges: Range[] }>();

const isSupported = () => !!globalThis.CSS?.highlights && typeof Highlight !== 'undefined';

function draw(): void {
  const ranges = [...marks.values()].flatMap((mark) => mark.ranges);
  if (ranges.length) CSS.highlights.set(NAME, new Highlight(...ranges));
  else CSS.highlights.delete(NAME);
}

function findText(root: HTMLElement, needle: string): Range[] {
  const ranges: Range[] = [];
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  const nodes: { node: Text; start: number; end: number }[] = [];
  let text = '';
  while (walker.nextNode()) {
    const node = walker.currentNode as Text;
    const lowered = node.data.toLowerCase();
    // Keep offsets aligned; a length-changing character cannot be highlighted.
    text += lowered.length === node.length ? lowered : '\0'.repeat(node.length);
    nodes.push({ node, start: text.length - node.length, end: text.length });
  }
  for (let at = text.indexOf(needle); at >= 0; at = text.indexOf(needle, at + needle.length)) {
    const first = nodes.find(({ end }) => end > at);
    const last = nodes.find(({ end }) => end >= at + needle.length);
    if (!first || !last) continue;
    const range = document.createRange();
    range.setStart(first.node, at - first.start);
    range.setEnd(last.node, at + needle.length - last.start);
    ranges.push(range);
  }
  return ranges;
}

/** Remove what `owner` marked. */
export function clearMarkedText(owner: object): void {
  const mark = marks.get(owner);
  if (!mark) return;
  mark.observer.disconnect();
  marks.delete(owner);
  draw();
}

/**
 * Mark every occurrence of `query` under `root`, without touching the DOM that
 * React owns, and again when React redraws it. Replaces what `owner` (a pane)
 * marked before. Browsers without the CSS Custom Highlight API show no mark.
 */
export function markText(owner: object, root: HTMLElement, query: string): void {
  clearMarkedText(owner);
  const needle = query.trim().toLowerCase();
  if (!needle || !isSupported()) return;
  const mark = {
    ranges: findText(root, needle),
    observer: new MutationObserver(() => {
      mark.ranges = findText(root, needle);
      draw();
    }),
  };
  mark.observer.observe(root, { childList: true, characterData: true, subtree: true });
  marks.set(owner, mark);
  draw();
}
