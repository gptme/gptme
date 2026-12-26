import { renderTypedText } from '../typedText';

const render = (content: string) => {
  const root = document.createElement('div');
  renderTypedText(root, content, true);
  return root;
};

describe('renderTypedText', () => {
  it.each([
    'print(42*2, x*3)',
    '__init__ and *args, **kwargs',
    '# not a heading\n- not a list\n1. nor this',
    'costs $5 to $10, <b>bold</b> ~~no~~ `code` [a](b)',
    '    four spaces\n\n\n\tand a tab',
    'a stray ``` fence\n```\nnever closed',
  ])('shows %j as typed', (content) => {
    const root = render(content);
    expect(root.textContent).toBe(content);
    expect(root.querySelector('em, i, strong, b, code, a, h1, li, s, del')).toBeNull();
  });

  it('makes a code block of a closed fence and keeps the text around it', () => {
    const root = render('run *this*:\n```python\nprint(6*7)\n```\nand *that*');
    expect(root.querySelector('code')?.textContent).toBe('print(6*7)');
    const [first, , last] = [...root.children];
    expect(first.textContent).toBe('run *this*:');
    expect(last.textContent).toBe('and *that*');
  });

  it('links web addresses without the punctuation after them', () => {
    const root = render('see https://a.example/x_y_z(1), or (http://b.example/q).');
    expect([...root.querySelectorAll('a')].map((a) => a.getAttribute('href'))).toEqual([
      'https://a.example/x_y_z(1)',
      'http://b.example/q',
    ]);
    expect(root.textContent).toBe('see https://a.example/x_y_z(1), or (http://b.example/q).');
    expect(render('javascript:alert(1)').querySelector('a')).toBeNull();
  });

  it('lets the text decide its direction, and not an address in it', () => {
    const root = render('https://a.example هو الموقع');
    expect((root.firstElementChild as HTMLElement).dir).toBe('auto');
    expect(root.querySelector('a')?.dir).toBe('ltr');
  });

  it('replaces what was shown before', () => {
    const root = render('first');
    renderTypedText(root, 'second', true);
    expect(root.textContent).toBe('second');
  });
});
