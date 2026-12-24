// content.ts — capture text selection and page context, relay to background

let lastSelection = '';
let settle: ReturnType<typeof setTimeout>;

function relaySelection() {
  const sel = window.getSelection()?.toString().trim() ?? '';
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
  settle = setTimeout(relaySelection, 150);
});
