import '@testing-library/jest-dom';
import { customRenderer, withTextDirection } from '../markdownRenderer';
import { act, within } from '@testing-library/react';
import * as smd from '@/utils/smd';
import { parseMarkdownContent } from '../markdownUtils';

function parse(markdown: string, streaming: boolean = false, log: boolean = false) {
  const div = document.createElement('div');
  const renderer = customRenderer(div, log);
  const parser = smd.parser(renderer);

  if (streaming) {
    for (const char of markdown) {
      smd.parser_write(parser, char);
    }
  } else {
    smd.parser_write(parser, markdown);
  }

  smd.parser_end(parser);
  return div;
}

describe('underscore delimiters', () => {
  const cases = [
    ['search_memory', 'search_memory'],
    ['foo_bar_baz', 'foo_bar_baz'],
    [
      'goldfish.search_memory and mcp.server_tool_name',
      'goldfish.search_memory and mcp.server_tool_name',
    ],
    ['foo__bar__baz', 'foo__bar__baz'],
    ['café_mémoire 中文_标识', 'café_mémoire 中文_标识'],
    ['a lone _ and trailing_', 'a lone _ and trailing_'],
    ['_emphasis_', 'emphasis'],
    ['__strong__', 'strong'],
    ['(_emphasis_)', '(emphasis)'],
    ['_search_memory_', 'search_memory'],
    ['__search_memory__', 'search_memory'],
    ['a_b_c_d', 'a_b_c_d'],
    ['foo_bar_ and _real_', 'foo_bar_ and real'],
    ['one _two_ three_', 'one two three_'],
    ['_foo_bar_ tail', 'foo_bar tail'],
    ['_foo__bar__baz_ tail', 'foo__bar__baz tail'],
    ['__foo__bar__', 'foo__bar'],
    ['__bold___ tail', 'bold_ tail'],
    ['_foo__ tail', 'foo_ tail'],
    ['_hi_💡', 'hi💡'],
    ['💡_emphasis_', '💡emphasis'],
    ['__bold _italic_ bold__', 'bold italic bold'],
    ['_italic __bold__ italic_', 'italic bold italic'],
    ['`goldfish.search_memory`', 'goldfish.search_memory'],
    ['*asterisk emphasis*', 'asterisk emphasis'],
    ['_unpaired and more', '_unpaired and more'],
    ['__unpaired and more', '__unpaired and more'],
    ['___unpaired', '___unpaired'],
    ['_a _b_ tail', '_a b tail'],
    ['_a _b_ c_', 'a b c'],
    ['__a _b_', '__a b'],
    ['_a __b__', '_a b'],
    ['___a_', '__a'],
    ['__a _b __c', '__a _b __c'],
    ['_a ___b', '_a ___b'],
    ['fill in _____ here', 'fill in _____ here'],
    ['a ___ b ____ c', 'a ___ b ____ c'],
    ['x ________________ y', 'x ________________ y'],
    ['[_a](https://x.com) tail', '_a tail'],
    ['[docs](https://x.com)_note_', 'docsnote'],
    ['`x`_note_', 'xnote'],
    ['**x**_note_', 'xnote'],
    ['\\._note_', '.note'],
  ];

  it.each(cases)('preserves %s across every chunk boundary', (markdown, text) => {
    const completed = parse(markdown);
    expect(completed.textContent).toBe(text);
    const marked = document.createElement('div');
    marked.innerHTML = parseMarkdownContent(markdown);
    expect(completed.innerHTML).toBe(marked.innerHTML.trim());
    for (let split = 0; split <= markdown.length; split++) {
      const div = document.createElement('div');
      const parser = smd.parser(customRenderer(div));
      smd.parser_write(parser, markdown.slice(0, split));
      smd.parser_write(parser, markdown.slice(split));
      smd.parser_end(parser);
      expect(div.innerHTML).toBe(completed.innerHTML);
    }
    expect(parse(markdown, true).innerHTML).toBe(completed.innerHTML);
  });

  // Compared structurally: marked and smd differ in whitespace between blocks.
  it.each([
    ['see _private\n\nthen _real_', '<p>see _private</p><p>then <em>real</em></p>'],
    ['- _a\n- b', '<ul><li>_a</li><li>b</li></ul>'],
    ['> __a\n\nb', '<blockquote><p>__a</p></blockquote><p>b</p>'],
    ['# _a\n\nb', '<h1>_a</h1><p>b</p>'],
    [
      '| _a | _b_ |\n|---|---|\n| __c | d |',
      '<table><thead><tr><th> _a </th><th> <em>b</em> </th></tr></thead>' +
        '<tbody><tr><td> __c </td><td> d </td></tr></tbody></table>',
    ],
    // A closing-only underscore inside bold must not open italics.
    ['__use class_ here__ ok', '<p><strong>use class_ here</strong> ok</p>'],
  ])('restores unclosed delimiters at block boundaries: %j', (markdown, html) => {
    expect(parse(markdown).innerHTML).toBe(html);
    expect(parse(markdown, true).innerHTML).toBe(html);
  });

  // A trailing underscore closes surrounding emphasis rather than joining the URL.
  it.each([
    ['_see http://x.com/a_b_ now', 'http://x.com/a_b', '<em>'],
    ['__see http://x.com__ now', 'http://x.com', '<strong>'],
    ['see http://x.com/a_ now', 'http://x.com/a_', ''],
    // One underscore cannot close bold, so it stays in the link.
    ['__see http://x.com/a_ now__ now', 'http://x.com/a_', '<strong>'],
    // The URL goes on after the underscores, and the opener is never closed.
    ['_see http://x.com/a__b now', 'http://x.com/a__b', '_'],
    // Non-ASCII whitespace is retained by RAW_URL, but cannot flank a closer.
    ['_see http://x.com/a\u00a0_ now', 'http://x.com/a\u00a0_', '_'],
    // Three underscores cannot close a lone italic token in this parser.
    ['_see http://x.com/a___ now', 'http://x.com/a___', '_'],
    // Too long a run to be a closer.
    ['_see http://x.com/a____ now', 'http://x.com/a____', '_'],
  ])('handles underscores at the end of a raw URL: %j', (markdown, href, wrapper) => {
    for (const div of [parse(markdown), parse(markdown, true)]) {
      expect(div.querySelector('a')?.getAttribute('href')).toBe(href);
      expect(div.querySelector('a')?.textContent).toBe(href);
      expect(div.innerHTML.startsWith(`<p>${wrapper}see `)).toBe(true);
      expect(div.textContent?.endsWith(' now')).toBe(true);
    }
  });

  it('keeps underscores literal past the nesting limit between asterisk openers', () => {
    const div = parse(`${'_a *b '.repeat(40)}\n\nnext _real_`);
    expect(div.firstElementChild?.textContent?.match(/_/g)).toHaveLength(40);
    expect(div.lastElementChild?.innerHTML).toBe('next <em>real</em>');
  });

  it('unwraps an element with more children than a call can take as arguments', () => {
    const root = document.createElement('div');
    const node = root.appendChild(document.createElement('em'));
    for (let i = 0; i < 150_000; i++) node.appendChild(document.createTextNode('a'));
    smd.default_unwrap_token({ nodes: [root, node], index: 1 }, '_');
    expect(root.querySelector('em')).toBeNull();
    expect(root.textContent).toBe(`_${'a'.repeat(150_000)}`);
  });

  it.each(['_x ', '__x ', '__x _y ', '_x __y ', '___x '])(
    'keeps many unmatched %j openers literal',
    (opener) => {
      const markdown = `${opener.repeat(40)}end\n\nnext _real_`;
      const div = parse(markdown);
      expect(div.firstElementChild?.innerHTML).toBe(`${opener.repeat(40)}end`);
      expect(div.lastElementChild?.innerHTML).toBe('next <em>real</em>');
    }
  );
});

describe('long URLs', () => {
  function parseChunked(markdown: string, size: number) {
    const div = document.createElement('div');
    const parser = smd.parser(customRenderer(div));
    for (let i = 0; i < markdown.length; i += size) {
      smd.parser_write(parser, markdown.slice(i, i + size));
    }
    smd.parser_end(parser);
    return div;
  }

  it.each([
    ['raw', (url: string) => `see ${url} end`],
    ['link', (url: string) => `see [a](${url}) end`],
    ['emphasized raw', (url: string) => `_see ${url}_ end`],
  ])('keeps the full %s URL and streams it in linear time', (_kind, wrap) => {
    // Reading a growing pending string on every character copied the URL each
    // time: 300k characters took about 15s before, well under a second now.
    const url = `http://x.com/${'a_'.repeat(150_000)}a`;
    const start = performance.now();
    const div = parseChunked(wrap(url), 64);
    expect(performance.now() - start).toBeLessThan(3000);
    expect(div.querySelector('a')?.getAttribute('href')).toBe(url);
  });

  it('streams a link destination one character at a time', () => {
    const div = parse('[a](http://x.com/a_b) _c_', true);
    expect(div.querySelector('a')?.getAttribute('href')).toBe('http://x.com/a_b');
    expect(div.querySelector('em')?.textContent).toBe('c');
  });
});

function expectInlineCodeBlock(div: HTMLElement, language: string, codeHtml: string) {
  const label = div.querySelector('.inline-codeblock-label');
  expect(label).not.toBeNull();
  expect(label?.querySelector('.codeblock-icon svg')).not.toBeNull();
  expect(label?.querySelector('.codeblock-label-text')).toHaveTextContent(language);

  const code = div.querySelector(`.inline-codeblock code.language-${language}`);
  expect(code).not.toBeNull();
  expect(code?.innerHTML).toBe(codeHtml);
}

function expectThinkingBlocks(div: HTMLElement, contents: string[]) {
  const details = Array.from(div.querySelectorAll('details[type="thinking"]'));
  expect(details).toHaveLength(contents.length);

  details.forEach((block, index) => {
    const summary = block.querySelector('summary');
    expect(summary).not.toBeNull();
    expect(summary).toHaveTextContent('Thinking');
    expect(summary?.querySelector('.codeblock-icon svg.lucide-brain')).not.toBeNull();

    const content = block.querySelector('summary + div');
    expect(content).not.toBeNull();
    expect(content).toHaveTextContent(contents[index]);
    expect(content?.getAttribute('style')).toBe(
      'white-space: pre-wrap; padding-top: 0px; padding-bottom: 0.5rem;'
    );
  });
}

describe('simple text rendering', () => {
  const markdown = 'This is a test';
  it('all at once, should render standard text', () => {
    const div = parse(markdown);

    // Output should be:
    // <div>
    //   <p>
    //     This is a test
    //   </p>
    // </div>
    expect(div.innerHTML).toBe('<p>This is a test</p>');
  });

  it('should render standard text, one character at a time', () => {
    const div = parse(markdown, true);

    // Output should be:
    // <div>
    //   <p>
    //     This is a test
    //   </p>
    // </div>
    expect(div.innerHTML).toBe('<p>This is a test</p>');
  });
});

describe('renderThinkingBlocks', () => {
  it('should handle one thinking block at start of text', () => {
    const markdown = `<thinking>This is a thinking block</thinking> some other text`;

    let div = parse(markdown);
    expectThinkingBlocks(div, ['This is a thinking block']);
    expect(div.innerHTML).toMatch(/^<p><details type="thinking">/);
    expect(div.innerHTML).toMatch(/<\/details> some other text<\/p>$/);

    div = parse(markdown, true);
    expectThinkingBlocks(div, ['This is a thinking block']);
    expect(div.innerHTML).toMatch(/^<p><details type="thinking">/);
    expect(div.innerHTML).toMatch(/<\/details> some other text<\/p>$/);
  });

  it('should handle one thinking block at end of text', () => {
    const markdown = `some other text <thinking>This is a thinking block</thinking>`;

    let div = parse(markdown);
    expectThinkingBlocks(div, ['This is a thinking block']);
    expect(div.innerHTML).toMatch(/^<p>some other text <details type="thinking">/);
    expect(div.innerHTML).toMatch(/<\/details><\/p>$/);

    div = parse(markdown, true);
    expectThinkingBlocks(div, ['This is a thinking block']);
    expect(div.innerHTML).toMatch(/^<p>some other text <details type="thinking">/);
    expect(div.innerHTML).toMatch(/<\/details><\/p>$/);
  });

  it('should handle multiple thinking blocks', () => {
    const markdown = `some other text <thinking>This is a thinking block</thinking> some other text <thinking>This is another thinking block</thinking>`;

    const div = parse(markdown);
    expectThinkingBlocks(div, ['This is a thinking block', 'This is another thinking block']);
    expect(div.innerHTML).toMatch(/^<p>some other text <details type="thinking">/);
    expect(div.innerHTML).toContain('</details> some other text <details type="thinking">');
    expect(div.innerHTML).toMatch(/<\/details><\/p>$/);

    const div2 = parse(markdown, true);
    expectThinkingBlocks(div2, ['This is a thinking block', 'This is another thinking block']);
    expect(div2.innerHTML).toMatch(/^<p>some other text <details type="thinking">/);
    expect(div2.innerHTML).toContain('</details> some other text <details type="thinking">');
    expect(div2.innerHTML).toMatch(/<\/details><\/p>$/);
  });
});

describe('renderCodeBlocks', () => {
  it('should handle one python code block at start of text', () => {
    const markdown = `\`\`\`python\nThis is a code block\n\`\`\`\n\nsome other text`;
    const codeHtml = 'This <span class="hljs-keyword">is</span> a code block';

    let div = parse(markdown);
    expectInlineCodeBlock(div, 'python', codeHtml);
    expect(div.lastElementChild?.outerHTML).toBe('<p>some other text</p>');

    div = parse(markdown, true);
    expectInlineCodeBlock(div, 'python', codeHtml);
    expect(div.lastElementChild?.outerHTML).toBe('<p>some other text</p>');
  });

  it('should handle one python code block at end of text', () => {
    const markdown = `some other text\n\`\`\`python\nThis is a code block\n\`\`\``;
    const codeHtml = 'This <span class="hljs-keyword">is</span> a code block';

    let div = parse(markdown);
    expectInlineCodeBlock(div, 'python', codeHtml);
    expect(div.firstElementChild?.textContent).toContain('some other text');

    div = parse(markdown, true);
    expectInlineCodeBlock(div, 'python', codeHtml);
    expect(div.firstElementChild?.textContent).toContain('some other text');
  });
});

describe('tool-block bounding', () => {
  // Tool output/use blocks get a bounded pane (index.css) so a large output
  // can't grow the conversation by its whole payload (gptme/gptme#5023).
  function parseWith(markdown: string, blocksDefaultOpen: boolean) {
    const div = document.createElement('div');
    const parser = smd.parser(customRenderer(div, false, false, blocksDefaultOpen));
    smd.parser_write(parser, markdown);
    smd.parser_end(parser);
    return div;
  }
  const longBlock = (lang: string) => `\`\`\`${lang}\n${'line\n'.repeat(5)}\`\`\``;

  it.each([true, false])('marks tool output blocks (blocksDefaultOpen=%s)', (defaultOpen) => {
    const details = parseWith(longBlock('stdout'), defaultOpen).querySelector('details');
    expect(details).toHaveClass('tool-block');
    expect(details?.hasAttribute('open')).toBe(defaultOpen);
  });

  it('leaves agent code examples unbounded and open', () => {
    const details = parseWith(longBlock('python'), false).querySelector('details');
    expect(details).not.toHaveClass('tool-block');
    expect(details).toHaveAttribute('open');
  });
});

describe('renderMarkdownBlocks', () => {
  it('should handle one markdown block at start of text', () => {
    const markdown = `\`\`\`markdown\nThis is a markdown block\n\`\`\`\nsome other text`;
    const codeHtml = 'This is a markdown block';

    let div = parse(markdown, false, false);
    expectInlineCodeBlock(div, 'markdown', codeHtml);
    expect(div.lastElementChild?.outerHTML).toBe('<p>some other text</p>');

    div = parse(markdown, true, false);
    expectInlineCodeBlock(div, 'markdown', codeHtml);
    expect(div.lastElementChild?.outerHTML).toBe('<p>some other text</p>');
  });
});

function parseStandard(markdown: string) {
  const div = document.createElement('div');
  const renderer = customRenderer(div, false, false, true, true);
  const parser = smd.parser(renderer);
  smd.parser_write(parser, markdown);
  smd.parser_end(parser);
  return div;
}

describe('streaming performance', () => {
  it('does not rewrite innerHTML on every streaming token inside a code block', () => {
    // Regression test for gptme/gptme#3362 (O(n²) DOM writes during streaming).
    // Before the fix: add_text set data.code.innerHTML = fullEscapedText on every token →
    // O(n) per token, O(n²) total for a code block with n characters.
    // After the fix: add_text appends a text node (O(1) per token); innerHTML is set
    // exactly once in end_token when syntax highlighting runs.
    const div = document.createElement('div');
    const renderer = customRenderer(div);
    const parser = smd.parser(renderer);

    let innerHTMLWriteCount = 0;
    let maxCodeChildNodes = 0;
    let codeAppendChildCount = 0;
    const originalAppendChild = Node.prototype.appendChild;
    const appendChildSpy = jest.spyOn(Node.prototype, 'appendChild').mockImplementation(function <
      T extends Node,
    >(this: Node, node: T): T {
      const result = Reflect.apply(originalAppendChild, this, [node]) as T;
      if (this instanceof HTMLElement && this.tagName === 'CODE') {
        codeAppendChildCount++;
        maxCodeChildNodes = Math.max(maxCodeChildNodes, this.childNodes.length);
      }
      return result;
    });
    const origDescriptor = Object.getOwnPropertyDescriptor(Element.prototype, 'innerHTML');
    Object.defineProperty(Element.prototype, 'innerHTML', {
      set(value: string) {
        if (this.tagName === 'CODE') innerHTMLWriteCount++;
        origDescriptor!.set!.call(this, value);
      },
      get() {
        return origDescriptor!.get!.call(this);
      },
      configurable: true,
    });

    try {
      // Stream a 300-character code block token by token (simulating LLM streaming)
      const codeBlock = '```python\n' + 'x = 1\n'.repeat(50) + '```\n';
      for (const char of codeBlock) {
        smd.parser_write(parser, char);
      }
      smd.parser_end(parser);
    } finally {
      Object.defineProperty(Element.prototype, 'innerHTML', origDescriptor!);
      appendChildSpy.mockRestore();
    }

    // Streaming coalesces all fragments into one text node instead of retaining a
    // child per token. Only the first fragment should append a child to the code node.
    expect(maxCodeChildNodes).toBe(1);
    expect(codeAppendChildCount).toBe(1);

    // With the O(1) fix, innerHTML is written at most twice per code block:
    // once (optionally) for the inline conversion in end_token, and once for highlighting.
    // Pre-fix: it was written once per character (300+ times for this block).
    expect(innerHTMLWriteCount).toBeLessThanOrEqual(3);

    // Verify the final output is still correct
    const code = div.querySelector('code');
    expect(code).not.toBeNull();
    expect(code?.textContent).toContain('x = 1');
  });

  it('produces correct output when streaming HTML-special characters', () => {
    // Text nodes auto-escape HTML entities; verify that < > & in code are preserved
    // correctly as text (not interpreted as HTML tags) after the streaming fix.
    const markdown = '```python\nif x < 10 and y > 5:\n    print(f"x={x} & y={y}")\n```\n';
    const div = parse(markdown, true);
    const code = div.querySelector('code');
    expect(code).not.toBeNull();
    // These should appear as plain text (escaped), not raw HTML
    expect(code?.textContent).toContain('<');
    expect(code?.textContent).toContain('>');
    expect(code?.textContent).toContain('&');
  });
});

describe('standardMarkdown mode', () => {
  it('renders plain text without chrome', () => {
    const div = parseStandard('Hello world');
    expect(div.innerHTML).toBe('<p>Hello world</p>');
  });

  it('renders code blocks as plain pre+code without details/summary', () => {
    const markdown = '```python\nprint("hello")\n```';
    const div = parseStandard(markdown);

    // No <details> or <summary> wrapper
    expect(div.querySelector('details')).toBeNull();
    expect(div.querySelector('summary')).toBeNull();

    // Plain <pre><code> structure
    const pre = div.querySelector('pre');
    expect(pre).not.toBeNull();
    const code = div.querySelector('pre code');
    expect(code).not.toBeNull();
    expect(code?.textContent).toContain('print("hello")');
  });

  it('renders multi-line code blocks without inline-codeblock conversion', () => {
    // Chat mode converts short blocks (≤2 lines) to inline-codeblock; standard mode should not
    const markdown = '```sh\necho hello\n```';
    const div = parseStandard(markdown);

    expect(div.querySelector('.inline-codeblock')).toBeNull();
    expect(div.querySelector('pre')).not.toBeNull();
  });

  it('does not collapse tool-use blocks', () => {
    // In chat mode, 'shell' blocks collapse by default; in standard mode no details exist
    const markdown = '```shell\nls -la\n```';
    const div = parseStandard(markdown);

    expect(div.querySelector('details')).toBeNull();
    expect(div.querySelector('pre')).not.toBeNull();
  });
});

describe('inline code block langtag', () => {
  // The body is a bare `.` so highlight.js auto-detection keeps the fence
  // tag as the class; asserting on it below keeps the test from passing
  // without exercising the hostile tag.
  it.each([
    ['img onerror', 'x"><img/src/onerror=alert(1)>'],
    ['attribute breakout', 'x"/onmouseover="alert(1)'],
  ])('does not turn a hostile langtag into markup (%s)', (_name, langtag) => {
    const div = parse('```' + langtag + '\n.\n```\n');
    const inline = div.querySelector('.inline-codeblock');
    expect(inline).not.toBeNull();
    expect(div.querySelector('img')).toBeNull();
    const code = inline!.querySelector('code');
    expect(code).not.toBeNull();
    expect(code!.getAttribute('onmouseover')).toBeNull();
    expect(code!.textContent).toBe('.');
    expect(code!.className).toContain(`language-${langtag}`);
  });
});

describe('remote images', () => {
  const remote = 'https://attacker.example/p.png?d=conversation-secret';

  it('renders a remote image as a placeholder that carries no src', () => {
    const div = parse(`![chart](${remote})`);

    // No <img> at all: the browser makes no request, so the URL cannot beacon.
    expect(div.querySelector('img')).toBeNull();
    const placeholder = div.querySelector('button.remote-image-placeholder');
    expect(placeholder).not.toBeNull();
    expect(placeholder).toHaveAttribute('data-remote-src', remote);
    expect(placeholder).toHaveTextContent('attacker.example');
  });

  it('loads the remote image only after a click', () => {
    const div = parse(`![chart](${remote})`);
    div.querySelector<HTMLButtonElement>('button.remote-image-placeholder')!.click();

    const img = div.querySelector('img');
    expect(img).not.toBeNull();
    expect(img).toHaveAttribute('src', remote);
    expect(div.querySelector('.remote-image-placeholder')).toBeNull();
  });

  it('treats a backslash scheme-relative URL as remote', () => {
    // Browsers read `\\attacker.example/x.png` as `//attacker.example/x.png`.
    const div = parse('![chart](\\\\attacker.example/p.png?d=secret)');

    expect(div.querySelector('img')).toBeNull();
    expect(div.querySelector('button.remote-image-placeholder')).not.toBeNull();
  });

  it('treats a URL behind a leading control character as remote', () => {
    // The browser strips it and fetches `//attacker.example/...`.
    const div = parse('![chart](\x01//attacker.example/p.png?d=secret)');

    expect(div.querySelector('img')).toBeNull();
    expect(div.querySelector('button.remote-image-placeholder')).not.toBeNull();
  });

  it('does not follow a surrounding link when the placeholder is clicked', () => {
    const div = parse(`[![chart](${remote})](https://other.example/page)`);
    const click = new MouseEvent('click', { bubbles: true, cancelable: true });
    div.querySelector('button.remote-image-placeholder')!.dispatchEvent(click);

    expect(click.defaultPrevented).toBe(true);
    expect(div.querySelector('a img')).toHaveAttribute('src', remote);
  });

  it('renders same-origin images directly', () => {
    const src = '/api/v2/conversations/abc/files/chart.png';
    const div = parse(`![chart](${src})`);

    expect(div.querySelector('button.remote-image-placeholder')).toBeNull();
    expect(div.querySelector('img')).toHaveAttribute('src', src);
  });
});

describe('link and image URL schemes (#5145)', () => {
  it.each([
    'javascript:alert(document.domain',
    'JavaScript:alert(1',
    ' java\tscript:alert(1',
    'vbscript:msgbox(1',
    'data:text/html,<script>alert(1</script>',
  ])('drops unsafe link href %p but keeps the link text', (url) => {
    for (const streaming of [false, true]) {
      const div = parse(`[click](${url})`, streaming);
      const link = div.querySelector('a');
      expect(link).not.toBeNull();
      expect(link).toHaveTextContent('click');
      expect(link?.hasAttribute('href')).toBe(false);
    }
  });

  it('drops javascript: image src', () => {
    const img = parse('![x](javascript:alert(1)').querySelector('img');
    expect(img).not.toBeNull();
    expect(img?.hasAttribute('src')).toBe(false);
  });

  it.each([
    'https://example.com/a',
    'http://example.com',
    '/relative/path',
    '#anchor',
    'mailto:a@b.c',
  ])('keeps safe link href %p', (url) => {
    const link = parse(`[ok](${url})`).querySelector('a');
    expect(link?.getAttribute('href')).toBe(url);
    expect(link?.getAttribute('target')).toBe('_blank');
  });

  it('keeps relative and data: image src', () => {
    expect(parse('![x](/x.png)').querySelector('img')?.getAttribute('src')).toBe('/x.png');
    expect(
      parse('![x](data:image/png;base64,AAAA)').querySelector('img')?.getAttribute('src')
    ).toBe('data:image/png;base64,AAAA');
  });
});

// History uses the streaming markdown renderer, not RichToolCall.
describe('shared historical tool previews', () => {
  it('decodes complete native shell arguments without rewriting heredocs', async () => {
    const command = "cat <<'EOF'\na; b\nEOF\nprintf done";
    const div = document.createElement('div');
    const parser = smd.parser(customRenderer(div, false, true));
    await act(async () => {
      smd.parser_write(
        parser,
        `\`\`\`tool-call shell\n${JSON.stringify({ command, background: true })}\n\`\`\``
      );
      smd.parser_end(parser);
    });
    const preview = div.querySelector('[data-tool-preview="shell"]');
    expect(preview).not.toBeNull();
    expect(preview?.querySelector('pre')?.textContent).toBe(command);
    expect(
      within(preview as HTMLElement).getByRole('button', { name: 'Copy command' })
    ).toBeTruthy();
    expect(within(preview as HTMLElement).getByText('Background')).toBeTruthy();
  });

  it('keeps partial/malformed native JSON visible instead of dropping it', () => {
    const div = document.createElement('div');
    const parser = smd.parser(customRenderer(div, false, true));
    smd.parser_write(parser, '```tool-call shell\n{"command":"echo');
    expect(div.textContent).toContain('{"command":"echo');
    smd.parser_end(parser);
    expect(div.querySelector('[data-tool-preview]')).toBeNull();
    expect(div.textContent).toContain('{"command":"echo');
  });
});

it('preserves a legacy shell command trailing newline in history', async () => {
  const command = 'printf hi \\\n\n';
  const div = document.createElement('div');
  const parser = smd.parser(customRenderer(div, false, true));
  await act(async () => {
    smd.parser_write(parser, `\`\`\`shell\n${command}\n\`\`\``);
    smd.parser_end(parser);
  });
  expect(div.querySelector('[data-tool-preview] pre')?.textContent).toBe(command);
});

describe('brackets that are not links', () => {
  const literal = [
    'x[1] [done] list[int] arr[i] x[a[0]] y',
    "d['k'][0] and ref [1] and [a][b]",
    '[ ] and [x] in a sentence',
    'vec![1, 2] and println![x]',
    'open [abc',
    'open [a](b',
    'open ![a](b',
  ];

  for (const streaming of [false, true]) {
    const how = streaming ? 'streamed' : 'whole';

    it.each(literal)(`keeps %s as written (${how})`, (markdown) => {
      const div = parse(markdown, streaming);
      expect(div.textContent).toBe(markdown);
      expect(div.querySelector('a, img')).toBeNull();
    });

    it(`keeps text before an escaped bracket (${how})`, () => {
      expect(parse('escaped \\[x] and \\[ y', streaming).textContent).toBe('escaped [x] and [ y');
    });

    it(`does not let an unfinished URL swallow the next paragraph (${how})`, () => {
      const div = parse('see [a](b\n\nnext para', streaming);
      const paragraphs = [...div.querySelectorAll('p')].map((p) => p.textContent);
      expect(paragraphs).toEqual(['see [a](b', 'next para']);
    });

    it.each(['[docs](\nhttp://example.com)', '![alt](\ndata:image/png;base64,AAAA)'])(
      `takes a URL on the next line: %j (${how})`,
      (markdown) => {
        const el = parse(markdown, streaming).querySelector('a, img');
        expect(el?.getAttribute('href') ?? el?.getAttribute('src')).toMatch(/^(http|data):/);
      }
    );

    it(`keeps a link with no URL at all (${how})`, () => {
      expect(parse('see [a](', streaming).textContent?.trimEnd()).toBe('see [a](');
    });

    it(`does not let an unfinished image swallow the next paragraph (${how})`, () => {
      const div = parse('see ![a\n\nnext para', streaming);
      const paragraphs = [...div.querySelectorAll('p')].map((p) => p.textContent);
      expect(paragraphs).toEqual(['see ![a', 'next para']);
    });

    it(`ends alt text at a table cell (${how})`, () => {
      const div = parse('| ![a | b |\n|---|---|\n| c | d |\n', streaming);
      const cells = [...div.querySelectorAll('th, td')].map((c) => c.textContent?.trim());
      expect(cells).toEqual(['![a', 'b', 'c', 'd']);
    });

    it.each(['see [a](\n\nnext para', 'see ![a](\n\nnext para'])(
      `keeps the paragraph break after an empty URL: %j (${how})`,
      (markdown) => {
        const paragraphs = [...parse(markdown, streaming).querySelectorAll('p')];
        expect(paragraphs.map((p) => p.textContent?.trimEnd())).toEqual([
          markdown.split('\n')[0],
          'next para',
        ]);
      }
    );

    it(`ends link text at a table cell (${how})`, () => {
      const div = parse('| [a | b |\n|---|---|\n| c[0] | d |\n', streaming);
      const cells = [...div.querySelectorAll('th, td')].map((c) => c.textContent?.trim());
      expect(cells).toEqual(['[a', 'b', 'c[0]', 'd']);
    });

    it(`still renders links and task lists (${how})`, () => {
      const div = parse('- [ ] todo\n- [x] [done](http://example.com)\n', streaming);
      expect(div.querySelectorAll('input[type="checkbox"]')).toHaveLength(2);
      expect(div.querySelector('a')).toHaveAttribute('href', 'http://example.com');
      expect(div.textContent).toBe(' todo done');
    });
  }

  it('shows a link as a link while its URL is still streaming', () => {
    const div = document.createElement('div');
    const parser = smd.parser(customRenderer(div, false));
    smd.parser_write(parser, 'see [docs](http');
    expect(div.querySelector('a')?.textContent).toBe('docs');
    smd.parser_write(parser, '://example.com) now');
    smd.parser_end(parser);
    expect(div.querySelector('a')).toHaveAttribute('href', 'http://example.com');
    expect(div.textContent).toBe('see docs now');
  });
});

describe('characters that are not markdown stay in the text', () => {
  for (const streaming of [false, true]) {
    const how = streaming ? 'streaming' : 'in one write';

    it.each([
      'what is 17*23? and echo $(date) costs $5',
      'one is $5, two are $10',
      'export PATH=$HOME/bin:$PATH',
      '$HOME and nothing else',
      'the area is $a*b$ and **not** $$c$$',
      'the area is \\(a*b\\) here',
      '2*3*4 is 24',
      'ls *.py and more',
      'a **b that never ends',
      'about ~~5 that never ends',
    ])(`shows %j as typed (${how})`, (markdown) => {
      const div = parse(markdown, streaming);
      expect(div.textContent).toBe(markdown.replace('**not**', 'not'));
    });

    it.each([
      ['*note: 2*3 = 6*', 'note: 2*3 = 6', 'em'],
      ['**total 2*3 = 6**', 'total 2*3 = 6', 'strong'],
      ['**Result: 2*3*4**', 'Result: 2*3*4', 'strong'],
    ])(`keeps the * of %j inside emphasis (${how})`, (markdown, text, tag) => {
      const div = parse(markdown, streaming);
      expect(div.textContent).toBe(text);
      expect(div.querySelector(tag)).toHaveTextContent(text);
    });

    it.each([
      ['**a*b**', '<p><strong>a*b</strong></p>'],
      ['**a*b** tail', '<p><strong>a*b</strong> tail</p>'],
      ['**a*b**c*', '<p><strong>a*b</strong>c*</p>'],
      ['**f(*args)** here', '<p><strong>f(*args)</strong> here</p>'],
      ['**see *.py files** ok', '<p><strong>see *.py files</strong> ok</p>'],
      ['***x**y*', '<p><strong><em>x</em></strong><em>y</em></p>'],
    ])(`a * that the closing bold passes over stays a * (%j, ${how})`, (markdown, html) => {
      expect(parse(markdown, streaming).innerHTML).toBe(html);
    });

    it(`keeps a wrapped \\(...\\) equation together (${how})`, () => {
      const div = parse('\\(a\n*b*\\)', streaming);
      expect(div.textContent).toBe('\\(a\n*b*\\)');
      expect(div.querySelector('em')).toBeNull();
    });

    it(`a wrapped \\(...\\) equation is not block markdown (${how})`, () => {
      const div = parse('\\(a\n# b\n- c\\)', streaming);
      expect(div.textContent).toBe('\\(a\n# b\n- c\\)');
      expect(div.querySelector('h1, ul')).toBeNull();
    });

    it(`keeps the ) after a closing $ (${how})`, () => {
      expect(parse('the nodes ($n$) grow and ($x$)', streaming).textContent).toBe(
        'the nodes ($n$) grow and ($x$)'
      );
    });

    it(`an unclosed $ still ends with its line after inline code (${how})`, () => {
      const div = parse('run $HOME `ls`\n*b* next', streaming);
      expect(div.querySelector('em')).toHaveTextContent('b');
    });

    it(`an unclosed * stays in its table cell (${how})`, () => {
      const div = parse('| ls *.py | x |\n|---|---|\n| a | b |', streaming);
      expect(div.querySelectorAll('table')).toHaveLength(1);
      expect([...div.querySelectorAll('th')].map((c) => c.textContent?.trim())).toEqual([
        'ls *.py',
        'x',
      ]);
    });

    it(`an unclosed $ stays in its table cell (${how})`, () => {
      const div = parse('| a | b |\n|---|---|\n| $HOME | x |\n', streaming);
      expect(div.querySelectorAll('table')).toHaveLength(1);
      expect([...div.querySelectorAll('td')].map((c) => c.textContent?.trim())).toEqual([
        '$HOME',
        'x',
      ]);
    });

    it(`an unclosed $$ stays in its table cell (${how})`, () => {
      const div = parse('| pid | x |\n|---|---|\n| $$ | y |\n| c | d |\n\nafter', streaming);
      expect([...div.querySelectorAll('td')].map((c) => c.textContent?.trim())).toEqual([
        '$$',
        'y',
        'c',
        'd',
      ]);
      expect(div.querySelector('p')).toHaveTextContent('after');
    });

    it(`an escaped pipe stays inside a $ equation in a table cell (${how})`, () => {
      const div = parse('| a | b |\n|---|---|\n| $x \\| y$ | z |\n', streaming);
      expect([...div.querySelectorAll('td')].map((c) => c.textContent?.trim())).toEqual([
        '$x \\| y$',
        'z',
      ]);
    });

    it(`an unpaired _ after a closing __ stays in the text (${how})`, () => {
      expect(parse('__a _b__ c', streaming).textContent).toBe('a b_ c');
    });

    it(`text after " h" inside a $ equation or strikethrough is kept (${how})`, () => {
      expect(parse('echo $HOME has it ok', streaming).textContent).toBe('echo $HOME has it ok');
      expect(parse('~~strike has it ok~~', streaming).textContent).toBe('strike has it ok');
    });

    it(`an unclosed $$ or \\( ends at a blank line (${how})`, () => {
      for (const open of ['$$', '\\(']) {
        const div = parse(`echo ${open} is not math\n\n# Next\n\nthen **bold**`, streaming);
        expect(div.textContent).toBe(`echo ${open} is not math` + 'Next' + 'then bold');
        expect(div.querySelector('h1')).toHaveTextContent('Next');
        expect(div.querySelector('strong')).toHaveTextContent('bold');
      }
    });

    it(`a blank line stays inside display math alone on its line (${how})`, () => {
      for (const [open, close] of [
        ['$$', '$$'],
        ['\\[', '\\]'],
      ]) {
        const div = parse(`${open}\na\n\nb\n${close}\nAfter **bold**`, streaming);
        expect(div.querySelector('equation-block')?.textContent).toBe(`${open}\na\n\nb\n${close}`);
        expect(div.querySelector('strong')).toHaveTextContent('bold');
        expect(div.textContent).not.toContain('**');
      }
    });

    it(`a $$ after a list marker, heading marker or table pipe is not display math (${how})`, () => {
      for (const input of [
        '- $$ is the pid\n\nafter **bold**',
        '# $$ pid\n\nafter **bold**',
        '| a |\n|---|\n| $$\n\nafter **bold**',
      ]) {
        const div = parse(input, streaming);
        expect(div.querySelector('strong')).toHaveTextContent('bold');
        expect(div.textContent).not.toContain('**');
      }
    });

    it(`trailing whitespace after the opening $$ keeps it display math (${how})`, () => {
      const div = parse('$$ \t\na\n\nb\n$$\nAfter **bold**', streaming);
      expect(div.querySelectorAll('equation-block')).toHaveLength(1);
      expect(div.querySelector('strong')).toHaveTextContent('bold');
    });

    it(`a $ inside display math does not end the block early (${how})`, () => {
      const div = parse('$$\nP = \\$q\n\nb\n$$\nAfter **bold**', streaming);
      expect(div.querySelectorAll('equation-block')).toHaveLength(1);
      expect(div.querySelector('equation-block')?.textContent).toBe('$$\nP = \\$q\n\nb\n$$');
      expect(div.querySelector('strong')).toHaveTextContent('bold');
    });

    it(`display math with a blank line ends at its closing delimiter, not the next equation (${how})`, () => {
      const div = parse('$$\na\n\nb\n$$\n\nthen $$c$$ and **bold**', streaming);
      expect(div.querySelectorAll('equation-block')).toHaveLength(2);
      expect(div.querySelector('strong')).toHaveTextContent('bold');
    });

    it(`a * after a space cannot close an emphasis (${how})`, () => {
      expect(parse('match *.py and *.js files', streaming).textContent).toBe(
        'match *.py and *.js files'
      );
      // Every glob stays literal: no emphasis nests, however many there are.
      const globs = 'ls ' + Array.from({ length: 40 }, (_, i) => `*.x${i}`).join(' ') + ' end';
      const div = parse(globs, streaming);
      expect(div.textContent).toBe(globs);
      expect(div.querySelector('em')).toBeNull();
    });

    it(`an unclosed delimiter ends with its paragraph (${how})`, () => {
      const div = parse('rm *.log and $HOME\n\nthen **bold** and *italic*', streaming);
      expect([...div.querySelectorAll('p')].map((p) => p.textContent)).toEqual([
        'rm *.log and $HOME',
        'then bold and italic',
      ]);
      expect(div.querySelector('strong')).toHaveTextContent('bold');
      expect(div.querySelectorAll('em')).toHaveLength(1);
    });

    it(`still renders closed emphasis (${how})`, () => {
      const div = parse('***both*** **b *i* b** ~~gone~~ *2 x 3*', streaming);
      expect(div.textContent).toBe('both b i b gone 2 x 3');
      expect(div.querySelectorAll('strong')).toHaveLength(2);
      expect(div.querySelectorAll('em')).toHaveLength(3);
      expect(div.querySelector('s')).toHaveTextContent('gone');
    });
  }
});

describe('a ** after a space cannot close a bold', () => {
  for (const streaming of [false, true]) {
    it(`keeps **kwargs inside a bold (${streaming ? 'streamed' : 'one write'})`, () => {
      const div = parse('**Usage: f(*args, **kwargs)**', streaming);
      expect(div.textContent).toBe('Usage: f(*args, **kwargs)');
      expect(div.querySelector('strong')).toHaveTextContent('Usage: f(*args, **kwargs)');
    });
  }
});

describe('unwrapped emphasis resets parser depth markers', () => {
  it('a mid-bold italic unwrapped at a link end does not leak into the next link', () => {
    const html = parse('[**a *b] and [***x**y*](u)').innerHTML;
    expect(html).toContain('<strong><em>x</em></strong><em>y</em>');
  });
});

describe('an unclosed equation before a block marker', () => {
  for (const streaming of [false, true]) {
    const how = streaming ? 'streamed' : 'at once';
    const items = (div: HTMLElement) => [...div.querySelectorAll('li')].map((li) => li.textContent);

    it(`ends at the next list item (${how})`, () => {
      const div = parse('- pid: $$\n- ppid: 42', streaming);
      expect(items(div)).toEqual(['pid: $$', 'ppid: 42']);
      expect(div.querySelector('equation-block')).toBeNull();
    });

    it(`ends at the next numbered or starred item (${how})`, () => {
      expect(items(parse('* a $$\n* b', streaming))).toEqual(['a $$', 'b']);
      const div = parse('a $$\n12. b', streaming);
      expect(div.querySelector('p')?.textContent).toBe('a $$');
      expect(div.querySelector('ol li')?.textContent).toBe('b');
      expect(div.querySelector('equation-block')).toBeNull();
    });

    it(`ends a display equation opened with a bracket at the next list item (${how})`, () => {
      const div = parse('- a \\[\n- b', streaming);
      expect(items(div)).toEqual(['a \\[', 'b']);
      expect(div.querySelector('equation-block')).toBeNull();
    });

    it(`keeps an equation line that starts with a number and a parenthesis (${how})`, () => {
      const div = parse('so $$\n1) x + y\n$$\n\nnext', streaming);
      expect(div.querySelector('equation-block')?.textContent).toBe('$$\n1) x + y\n$$');
    });

    it(`ends at an indented or tab-indented sub-item (${how})`, () => {
      for (const sub of ['    - child', '\t- child']) {
        const div = parse(`- pid: $$\n${sub}`, streaming);
        expect(div.querySelector('equation-block')).toBeNull();
        expect(div.querySelectorAll('li')).toHaveLength(2);
      }
    });

    it(`reads a very long run of spaces in linear time (${how})`, () => {
      const start = performance.now();
      const div = parse(`a $$\n${' '.repeat(200_000)}x\n$$\n\nnext`, streaming);
      expect(performance.now() - start).toBeLessThan(5_000);
      expect(div.querySelector('equation-block')?.textContent?.replace(/\s+/g, ' ')).toBe(
        '$$ x $$'
      );
      expect(div.textContent?.endsWith('next')).toBe(true);
    });

    it(`ends at the next quote line (${how})`, () => {
      for (const next of ['> more', '>more']) {
        const div = parse(`> echo $$\n${next}`, streaming);
        expect(div.querySelectorAll('blockquote')).toHaveLength(1);
        expect(div.querySelector('blockquote')?.textContent).toBe('echo $$more');
        expect(div.querySelector('equation-block')).toBeNull();
      }
    });

    it(`ends at a heading (${how})`, () => {
      const div = parse('a $$\n## Title', streaming);
      expect(div.querySelector('h2')?.textContent).toBe('Title');
      expect(div.querySelector('equation-block')).toBeNull();
    });

    it(`keeps a wrapped \\(...\\) equation that continues with an operator (${how})`, () => {
      const div = parse('the sum \\(x\n+ y\\) is', streaming);
      expect(div.querySelector('equation-inline')?.textContent).toBe('\\(x\n+ y\\)');
      expect(div.querySelector('li')).toBeNull();
    });

    it(`keeps a multi-line equation whose lines are not block markers (${how})`, () => {
      const div = parse('so $$\nx = 1\n-2 + y\n1.5 z\n$$\n\nnext', streaming);
      expect(div.querySelector('equation-block')?.textContent).toBe('$$\nx = 1\n-2 + y\n1.5 z\n$$');
      expect(div.textContent?.endsWith('next')).toBe(true);
    });

    it(`keeps a later line that looks like a list item inside a closed equation (${how})`, () => {
      const div = parse('so $$\nE = a\n+ b\n- c\n$$\n\nnext', streaming);
      expect(div.querySelector('equation-block')?.textContent).toBe('$$\nE = a\n+ b\n- c\n$$');
      expect(div.querySelector('li')).toBeNull();
      expect(div.textContent?.endsWith('next')).toBe(true);
    });

    it(`still ends after a blank line before the next list item (${how})`, () => {
      const div = parse('- a $$\n\n- b', streaming);
      expect(items(div)).toEqual(['a $$', 'b']);
      // A held `-` before the blank line is kept.
      expect(parse('a $$\n-\n\nb', streaming).textContent).toBe('a $$\n-b');
    });

    it(`ends at the next list item with a $ equation inside the $$ (${how})`, () => {
      const div = parse('- pid: $$ $PPID\n- ppid: 42', streaming);
      expect(div.querySelector('equation-block, equation-inline')).toBeNull();
      expect(items(div)).toEqual(['pid: $$ $PPID', 'ppid: 42']);
    });

    it(`ends a nested $ equation before a non-marker continuation (${how})`, () => {
      for (const next of ['next *b*', '-2 + *b*', '1.5 *b*', '  next *b*']) {
        const div = parse(`- pid: $$ and $PPID\n${next}`, streaming);
        expect(div.querySelector('equation-inline')?.textContent).toBe('$PPID');
        expect(div.querySelector('equation-inline + br')).not.toBeNull();
        expect(div.textContent).toBe(`pid: $$ and $PPID${next.trimStart()}`);
      }
    });

    it(`ends at the next list item after a code span in the equation (${how})`, () => {
      const div = parse('- pid: $$ (see `ps`)\n- ppid: 42', streaming);
      expect(div.querySelector('equation-block')).toBeNull();
      expect(items(div)).toHaveLength(2);
    });

    it(`keeps a display equation that starts its own line (${how})`, () => {
      const div = parse('- $$\n- x\n$$\n', streaming);
      expect(div.querySelector('equation-block')?.textContent).toBe('$$\n- x\n$$');
      expect(items(div)).toHaveLength(1);
    });

    it(`keeps a closed equation next to a list (${how})`, () => {
      const div = parse('- $$x$$ here\n- b', streaming);
      expect(div.querySelector('equation-block')?.textContent).toBe('$$x$$');
      expect(items(div)).toEqual(['$$x$$ here', 'b']);
    });
  }
});

describe('withTextDirection', () => {
  function directions(markdown: string) {
    const div = document.createElement('div');
    const parser = smd.parser(withTextDirection(customRenderer(div)));
    smd.parser_write(parser, markdown);
    smd.parser_end(parser);
    return Array.from(div.querySelectorAll<HTMLElement>('[dir]'), (el) =>
      [el.tagName, el.dir].join(' ')
    );
  }

  // A nested `dir` would hide the text from the outer block's direction.
  it.each([
    ['one\n\n# two', ['P auto', 'H1 auto']],
    ['- a\n  - b\n- c', ['UL auto']],
    ['> quote', ['BLOCKQUOTE auto']],
    ['| a |\n|---|\n| b |', ['TABLE auto']],
    ['`a.txt` text', ['P auto', 'CODE ltr']],
    ['```sh\nls\n```', []],
    ['https://example.com text', ['P auto', 'A ltr']],
    ['$x$ text', ['P auto', 'EQUATION-INLINE ltr']],
    ['<thinking>why</thinking> text', ['P auto', 'DETAILS ltr', 'DIV auto']],
  ])('marks only the outermost text block of %j', (markdown, expected) => {
    expect(directions(markdown)).toEqual(expected);
  });
});

describe.each([false, true])('text around links and code (streaming: %s)', (streaming) => {
  const show = (markdown: string) => parse(markdown, streaming);

  it.each([
    ['It runs at http://localhost:8000.', 'http://localhost:8000'],
    ['(see https://gptme.org/docs) too', 'https://gptme.org/docs'],
    ['Did you open https://gptme.org/?', 'https://gptme.org/'],
    ['See https://en.wikipedia.org/wiki/A_(b).', 'https://en.wikipedia.org/wiki/A_(b)'],
    ['It is https://a.example/x?q=1,2&r=(3)), ok', 'https://a.example/x?q=1,2&r=(3)'],
    ['_It runs at http://localhost:8000._', 'http://localhost:8000'],
  ])('leaves the punctuation after a raw URL out of the link: %j', (markdown, href) => {
    const el = show(markdown);
    const link = el.querySelector('a');
    expect(link?.getAttribute('href')).toBe(href);
    expect(link?.textContent).toBe(href);
    expect(el.textContent?.trim()).toBe(markdown.replace(/^_|_$/g, ''));
  });

  // A block of one or two lines is shown inline, without its <pre>
  const code = (el: HTMLElement) =>
    Array.from(
      el.querySelectorAll('pre code, .inline-codeblock code'),
      (block) => block.textContent
    );

  it('closes a fence with Windows line endings', () => {
    const el = show('```js\r\nx\r\n```\r\n\r\n**after**');
    expect(el.querySelector('strong')?.textContent).toBe('after');
  });

  it('leaves both the list and quote when the fence loses its marker', () => {
    const el = show('> - x\n>   ```\n>   a\nfoo');
    expect(el.querySelector('blockquote li')?.textContent).toContain('a');
    expect(el.querySelector('blockquote')?.textContent).not.toContain('foo');
    expect(el.querySelector('p:last-child')?.textContent).toBe('foo');
  });

  it('ends a fence inside a quote and continues outside it', () => {
    const el = show('> Run:\n> ```sh\n> make\n>\n>   install\n> ```\n> then\n\nThat is **all**.');
    expect(code(el)).toEqual(['make\n\n  install']);
    expect(el.querySelector('blockquote')?.textContent).toContain('then');
    expect(el.querySelector('blockquote')?.textContent).not.toContain('That is');
    expect(el.querySelector('strong')?.textContent).toBe('all');
  });

  it.each(['x -> y', 'x >> y', 'cmd > out'])('keeps %j outside a quoted fence', (line) => {
    const el = show('> ```\n> a\n' + line + '\n\n**after**');
    expect(el.querySelector('blockquote')?.textContent).not.toContain(line);
    expect(el.querySelector('p')?.textContent).toBe(line);
    expect(el.querySelector('strong')?.textContent).toBe('after');
  });

  it('ends a fence with its quote when a line has no marker', () => {
    const el = show('> > ```\n> > a\n> > > b\n> > e\n> c\n\n**d**');
    expect(code(el)).toEqual(['a\n> b\ne']);
    expect(el.querySelector('blockquote blockquote')?.textContent).not.toContain('c');
    expect(el.querySelector('blockquote > p')?.textContent).toBe('c');
    expect(el.querySelectorAll('blockquote')).toHaveLength(2);
    expect(el.querySelector('blockquote strong')).toBeNull();
    expect(el.querySelector('strong')?.textContent).toBe('d');
  });

  it.each(['> ```\n> a\nfoo', '> ```\nfoo', '> > ```\n> > a\nfoo'])(
    'leaves text without a marker after a fence out of the quote: %j',
    (markdown) => {
      const el = show(markdown);
      expect(el.querySelector('blockquote')?.textContent).not.toContain('foo');
      expect(el.textContent).toContain('foo');
    }
  );

  it('removes the indentation of the opening fence, and no more', () => {
    const el = show('- Add this:\n  ```yaml\n  a:\n    b: 1\n c: 2\n  ```\n- Done');
    expect(code(el)).toEqual(['a:\n  b: 1\nc: 2']);
    expect(el.querySelectorAll('li')).toHaveLength(2);
  });

  it.each([
    ['>```sh\n> make\n>  -j2\n> ```', 'make\n -j2'],
    ['> ```sh\n>make\n>   -j2\n>```', 'make\n  -j2'],
    ['>   ```\n>   a\n>     b\n>   ```', 'a\n  b'],
    ['> > ```\n> > a\n>>  b\n> > ```', 'a\n b'],
  ])('takes one space after a quote marker as part of it: %j', (markdown, expected) => {
    expect(code(show(markdown))).toEqual([expected]);
  });

  it.each([
    ['```md\n```js\nx\n```\n\nafter', '```js\nx'],
    ['```\n```js not a closer\n```\n\nafter', '```js not a closer'],
    ['```\na\n``` after\n```\n\nafter', 'a\n``` after'],
    ['```md\n``` python\nx = 1\n```\n\nafter', '``` python\nx = 1'],
    ['````\n```\n````\n\nafter', '```'],
    ['```\na\n`````\n\nafter', 'a'],
    ['```\na\n```  \n\nafter', 'a'],
    ['> ```md\n> ```js\n> x\n> ```\n\nafter', '```js\nx'],
  ])('closes a fence only where its backticks end: %j', (markdown, expected) => {
    const el = show(markdown);
    expect(code(el)).toEqual([expected]);
    expect(el.querySelector('p')?.textContent).toBe('after');
  });

  it('closes a fence at the end of the text', () => {
    expect(code(show('```\na\n```'))).toEqual(['a']);
  });

  it.each(['', '> '])('keeps a long run of spaces or backticks in a line after %j', (marker) => {
    const long = `${' '.repeat(20_000)}x`;
    const ticks = '`'.repeat(20_000) + 'x';
    const text = ['```', long, ticks, '```'].map((line) => marker + line).join('\n');
    const start = performance.now();
    expect(code(show(text))).toEqual([`${long}\n${ticks}`]);
    expect(performance.now() - start).toBeLessThan(1000);
  });

  it('keeps backticks in a line of code', () => {
    expect(code(show('```sh\n> a ```` b\nc\nd\n```'))).toEqual(['> a ```` b\nc\nd']);
  });
});
