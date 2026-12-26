import { clearMarkedText, markText } from '../markText';

const highlights = new Map<string, Range[]>();
const marked = () => (highlights.get('message-search') ?? []).map(String);
const pane = (html: string) => {
  const root = document.createElement('div');
  root.innerHTML = html;
  return root;
};

describe('markText', () => {
  beforeAll(() => {
    Object.assign(globalThis, {
      CSS: { highlights },
      Highlight: function (...ranges: Range[]) {
        return ranges;
      },
    });
  });
  beforeEach(() => highlights.clear());

  it('marks every occurrence, and again after a redraw', async () => {
    const root = pane('<p>The Boiler</p><b>boiler, boiler</b>');
    markText(root, root, 'boiler');
    expect(marked()).toEqual(['Boiler', 'boiler', 'boiler']);
    root.innerHTML = '<p>one BOILER</p>';
    await Promise.resolve();
    expect(marked()).toEqual(['BOILER']);
    clearMarkedText(root);
    expect(highlights.size).toBe(0);
  });

  it('marks a phrase across Markdown inline formatting', () => {
    const root = pane('<p>the <strong>boiler</strong> is broken</p>');
    markText(root, root, 'boiler is');
    expect(marked()).toEqual(['boiler is']);
    clearMarkedText(root);
  });

  it('keeps the words of the other pane', () => {
    const [left, right] = [pane('lantern'), pane('boiler')];
    markText(left, left, 'lantern');
    markText(right, right, 'boiler');
    expect(marked()).toEqual(['lantern', 'boiler']);
    clearMarkedText(right);
    expect(marked()).toEqual(['lantern']);
    clearMarkedText(left);
  });
});
