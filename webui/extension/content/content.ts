// content.ts — relay the text selection to the background, and read the page when asked

let lastSelection = '';
let settle: ReturnType<typeof setTimeout>;

function relaySelection(sel: string) {
  // An empty selection is sent once: it withdraws the text offered before.
  if (!sel && !lastSelection) return;
  lastSelection = sel;
  chrome.runtime
    .sendMessage({
      type: 'SELECTION',
      // Truncate long selections to stay within reasonable token budgets
      selection: sel.length > 2000 ? sel.slice(0, 2000) + '…' : sel,
      url: location.href,
      title: document.title,
    })
    .catch(() => {
      // Panel may not be open — ignore
    });
}

// Fires for mouse and keyboard, and not for a click that leaves the selection
// alone. A drag fires it many times, so wait until it settles.
document.addEventListener('selectionchange', () => {
  clearTimeout(settle);
  // Only what the user selects: a background tab, or a page script changing the
  // selection while the user is in the panel, must not choose what is sent.
  // Judged now: focus can move to the panel before the pause ends, and the
  // selection made just before that still counts.
  if (!document.hasFocus()) return;
  const sel = window.getSelection()?.toString().trim() ?? '';
  settle = setTimeout(() => relaySelection(sel), 150);
});

/** Longer pages are cut, to stay within a model's context. */
const PAGE_LIMIT = 20_000;

// Only the panel's "Add this page" button asks for this.
chrome.runtime.onMessage.addListener((msg: Record<string, unknown>, _sender, sendResponse) => {
  if (msg.type !== 'GET_PAGE') return;
  const text = document.body?.innerText.trim() ?? '';
  sendResponse({
    title: document.title || location.href,
    url: location.href,
    text: text.slice(0, PAGE_LIMIT),
    cut: text.length > PAGE_LIMIT,
  });
});
