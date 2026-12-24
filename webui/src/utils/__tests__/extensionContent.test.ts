// The extension's content script: which selections it offers to the side panel.

const sendMessage = jest.fn(async (_msg: Record<string, unknown>) => {});
let selection = '';

const select = async (...steps: string[]) => {
  for (const text of steps) {
    selection = text;
    document.dispatchEvent(new Event('selectionchange'));
  }
  await new Promise((resolve) => setTimeout(resolve, 200));
};
const offered = () => sendMessage.mock.calls.map(([msg]) => msg.selection);

beforeAll(async () => {
  Object.assign(globalThis, { chrome: { runtime: { sendMessage } } });
  window.getSelection = () => ({ toString: () => selection }) as Selection;
  await import('../../../extension/content/content');
});
beforeEach(() => sendMessage.mockClear());

it('offers a selection, withdraws it on deselect, and offers the same text again', async () => {
  await select('her', 'heron', 'herons'); // one drag
  await select('');
  await select(''); // clicks in the page without a selection
  await select('herons');
  await select('', 'herons'); // a triple click on the same line
  expect(offered()).toEqual(['herons', '', 'herons', 'herons']);
});
