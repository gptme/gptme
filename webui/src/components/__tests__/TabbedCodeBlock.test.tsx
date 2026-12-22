import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';
import { TabbedCodeBlock } from '../TabbedCodeBlock';
import * as smd from '@/utils/smd';
import { customRenderer } from '@/utils/markdownRenderer';
import { processNestedCodeBlocks } from '@/utils/markdownUtils';
import { attachToolBlockPanelOpener } from '@/utils/toolBlockPanel';
import { rightSidebarActiveTab$, selectedToolBlock$ } from '@/stores/sidebar';

const HTML = '<script>fetch("https://attacker.example/")</script><h1>Hi</h1>';

// gptme nested-fence convention: ```lang opens, a bare ``` closes. Standard
// smd closes a fence on any matching backtick count, so an inner ```python
// would otherwise split the outer markdown block (gptme/gptme#6578 follow-up).
const nestedMarkdown = [
  'Report below.',
  '```markdown',
  '# Bug report',
  '',
  '```python',
  'print("inner")',
  '```',
  '',
  'Text after the inner block.',
  '```',
  '',
  'After the report.',
].join('\n');

const block = (codeText: string) => (
  <TabbedCodeBlock language="html" codeText={codeText} code={document.createElement('code')} />
);

const frame = () => screen.getByTitle('HTML Preview');
const runButton = () => screen.queryByRole('button', { name: /run scripts/i });

describe('TabbedCodeBlock HTML preview', () => {
  it('mounts no iframe until the Preview tab is opened', () => {
    render(block(HTML));

    expect(screen.queryByTitle('HTML Preview')).not.toBeInTheDocument();
  });

  it('opens as a static preview with an empty sandbox', () => {
    render(block(HTML));
    fireEvent.click(screen.getByRole('tab', { name: /preview/i }));

    expect(frame().getAttribute('sandbox')).toBe('');
    expect(frame().getAttribute('srcdoc')).toContain('Content-Security-Policy');
  });

  it('runs scripts only after the explicit click, and asks again for new content', () => {
    const { rerender } = render(block(HTML));
    fireEvent.click(screen.getByRole('tab', { name: /preview/i }));
    fireEvent.click(runButton()!);

    expect(frame().getAttribute('sandbox')).toBe('allow-scripts');
    expect(frame().getAttribute('srcdoc')).toBe(HTML);
    expect(runButton()).not.toBeInTheDocument();

    rerender(block(`${HTML}<p>changed</p>`));

    expect(frame().getAttribute('sandbox')).toBe('');
    expect(runButton()).toBeInTheDocument();
  });
});

describe('TabbedCodeBlock markdown preview nested fences', () => {
  it('also handles raw document content before chat preprocessing', async () => {
    const { container } = render(
      <TabbedCodeBlock
        language="markdown"
        codeText={nestedMarkdown}
        code={document.createElement('code')}
      />
    );
    fireEvent.click(screen.getByRole('tab', { name: /preview/i }));
    const preview = container.querySelector('.preview-content');
    await waitFor(() => expect(preview).toHaveTextContent('After the report.'));
    expect(preview!.querySelectorAll('pre')).toHaveLength(1);
    expect(preview!.querySelector('pre > code')?.textContent).toBe(
      '# Bug report\n\n```python\nprint("inner")\n```\n\nText after the inner block.'
    );
    expect(preview!.querySelector('pre')).not.toHaveTextContent('After the report.');
  });

  it.each(['md', 'markdown'])(
    'previews the document extracted by the chat renderer from a %s fence',
    async (language) => {
      const { container } = render(<div />);
      // ChatMessage preprocesses the full message, then the renderer extracts
      // codeText and mounts TabbedCodeBlock. Do not pass synthetic props directly.
      const message = `\`\`\`${language}\n${nestedMarkdown}\n\`\`\``;
      await act(async () => {
        const parser = smd.parser(
          customRenderer(container.firstElementChild as HTMLElement, false, true)
        );
        smd.parser_write(parser, processNestedCodeBlocks(message).processedContent);
        smd.parser_end(parser);
      });
      fireEvent.click(screen.getByRole('tab', { name: /preview/i }));

      const preview = container.querySelector('.preview-content');
      await waitFor(() => expect(preview).toHaveTextContent('After the report.'));
      // One plain pre > code, not sibling/nested blocks or parsed headings.
      expect(preview!.querySelectorAll('pre')).toHaveLength(1);
      const outer = preview!.querySelector('pre')!;
      expect(outer.children).toHaveLength(1);
      expect(outer.firstElementChild?.tagName).toBe('CODE');
      expect(outer.querySelector('code')?.textContent).toBe(
        '# Bug report\n\n```python\nprint("inner")\n```\n\nText after the inner block.'
      );
      expect(preview!.querySelector('h1')).toBeNull();
      const after = [...preview!.querySelectorAll('p')].find(
        (p) => p.textContent === 'After the report.'
      );
      expect(after).toBeDefined();
      expect(after!.closest('pre')).toBeNull();
    }
  );
});

describe('TabbedCodeBlock preview height cap', () => {
  const markdown = (lines: number) =>
    Array.from({ length: lines }, (_, i) => `Line ${i + 1}`).join('\n\n');
  const mdBlock = (codeText: string) => (
    <TabbedCodeBlock
      language="markdown"
      codeText={codeText}
      code={document.createElement('code')}
    />
  );
  const openPreview = () => fireEvent.click(screen.getByRole('tab', { name: /preview/i }));

  it('gives a short markdown preview no toggle, fade or bottom padding', () => {
    const { container } = render(mdBlock(markdown(3)));
    openPreview();

    const preview = container.querySelector('.preview-content')!;
    expect(preview).not.toHaveClass('pb-12');
    expect(container.querySelector('[aria-hidden="true"].bg-gradient-to-t')).toBeNull();
    expect(screen.queryByRole('button', { name: /expand/i })).not.toBeInTheDocument();
  });

  it('caps a preview that renders tall from a short source, and offers Expand', () => {
    // Few characters and lines, but the rendered height overflows the cap.
    // jsdom has no layout, so report the overflow it would measure.
    const scrollHeight = jest
      .spyOn(HTMLElement.prototype, 'scrollHeight', 'get')
      .mockReturnValue(2000);
    try {
      const { container } = render(mdBlock(markdown(3)));
      openPreview();

      const preview = container.querySelector('.preview-content')!;
      expect(preview).toHaveClass('inline-preview-capped');
      fireEvent.click(screen.getByRole('button', { name: 'Expand' }));
      expect(preview).toHaveClass('inline-preview-expanded');
    } finally {
      scrollHeight.mockRestore();
    }
  });

  // jsdom has no ResizeObserver or layout: stand in for both, and report sizes
  // the way a browser would when they change.
  const fakeLayout = () => {
    const observers = new Set<{ callback: () => void; targets: Element[] }>();
    const original = globalThis.ResizeObserver;
    globalThis.ResizeObserver = class {
      private entry: { callback: () => void; targets: Element[] };
      constructor(callback: () => void) {
        this.entry = { callback, targets: [] };
      }
      observe(target: Element) {
        this.entry.targets.push(target);
        observers.add(this.entry);
      }
      unobserve() {}
      disconnect() {
        observers.delete(this.entry);
      }
    } as unknown as typeof ResizeObserver;
    const size = { scroll: 100, client: 200 };
    const scrollHeight = jest
      .spyOn(HTMLElement.prototype, 'scrollHeight', 'get')
      .mockImplementation(() => size.scroll);
    const clientHeight = jest
      .spyOn(HTMLElement.prototype, 'clientHeight', 'get')
      .mockImplementation(() => size.client);
    return {
      observed: () => [...observers].flatMap((o) => o.targets),
      resize: (scroll: number, client: number) => {
        Object.assign(size, { scroll, client });
        act(() => observers.forEach((o) => o.callback()));
      },
      restore: () => {
        scrollHeight.mockRestore();
        clientHeight.mockRestore();
        globalThis.ResizeObserver = original;
      },
    };
  };
  const expandButton = () => screen.queryByRole('button', { name: 'Expand' });

  it('re-measures when the document or the capped box changes size', () => {
    const layout = fakeLayout();
    try {
      const { container } = render(mdBlock(markdown(3)));
      openPreview();
      const preview = container.querySelector('.preview-content')!;
      // The box stops growing at the cap, so the document inside is watched too.
      expect(layout.observed()).toEqual([preview, preview.firstElementChild]);
      expect(expandButton()).not.toBeInTheDocument();

      layout.resize(900, 200);
      expect(expandButton()).toBeInTheDocument();

      layout.resize(150, 150);
      expect(expandButton()).not.toBeInTheDocument();
    } finally {
      layout.restore();
    }
  });

  it('keeps the last measurement while the preview is not laid out', () => {
    const layout = fakeLayout();
    try {
      render(mdBlock(markdown(3)));
      openPreview();
      layout.resize(900, 200);

      layout.resize(0, 0);

      expect(expandButton()).toBeInTheDocument();
    } finally {
      layout.restore();
    }
  });

  it('does not count the room under the fade as content', () => {
    const layout = fakeLayout();
    const { getComputedStyle } = window;
    const style = jest.spyOn(window, 'getComputedStyle').mockImplementation((el, pseudo) => {
      const computed = getComputedStyle(el, pseudo);
      if (el.classList.contains('pb-12')) computed.paddingBottom = '48px';
      return computed;
    });
    try {
      render(mdBlock(markdown(3)));
      openPreview();
      layout.resize(900, 200);

      // The document shrank to 180px; the 48px below it is only padding.
      layout.resize(228, 200);

      expect(expandButton()).not.toBeInTheDocument();
    } finally {
      style.mockRestore();
      layout.restore();
    }
  });

  it('stops observing while expanded, on the Code tab and after unmount', () => {
    const layout = fakeLayout();
    try {
      const { unmount } = render(mdBlock(markdown(40)));
      openPreview();
      fireEvent.click(screen.getByRole('button', { name: 'Expand' }));
      expect(layout.observed()).toEqual([]);

      fireEvent.click(screen.getByRole('button', { name: 'Collapse' }));
      expect(layout.observed()).toHaveLength(2);

      fireEvent.click(screen.getByRole('tab', { name: /code/i }));
      expect(layout.observed()).toEqual([]);

      openPreview();
      unmount();
      expect(layout.observed()).toEqual([]);
    } finally {
      layout.restore();
    }
  });

  it('leaves room under the fade so the last lines can scroll clear of it', () => {
    const { container } = render(mdBlock(markdown(40)));
    openPreview();

    expect(container.querySelector('.preview-content')).toHaveClass('pb-12');
    expect(container.querySelector('[aria-hidden="true"].bg-gradient-to-t')).not.toBeNull();
  });

  it('caps a long markdown preview until Expand, and caps it again on Collapse', () => {
    const { container } = render(mdBlock(markdown(40)));
    openPreview();

    const preview = container.querySelector('.preview-content')!;
    const expand = screen.getByRole('button', { name: 'Expand' });
    expect(preview).toHaveClass('inline-preview-capped');
    expect(expand).toHaveAttribute('aria-expanded', 'false');
    expect(expand).toHaveAttribute('aria-controls', preview.id);

    fireEvent.click(expand);
    // The tool-block rule caps .preview-content on its own; the expanded class
    // is what outranks it, so the class must be set, not just the cap removed.
    expect(preview).not.toHaveClass('inline-preview-capped');
    expect(preview).toHaveClass('inline-preview-expanded');
    const collapse = screen.getByRole('button', { name: 'Collapse' });
    expect(collapse).toHaveAttribute('aria-expanded', 'true');

    fireEvent.click(collapse);
    expect(preview).toHaveClass('inline-preview-capped');
  });

  it('hides the toggle on the Code tab', () => {
    render(mdBlock(markdown(40)));

    expect(screen.queryByRole('button', { name: 'Expand' })).not.toBeInTheDocument();
  });

  it('gives the HTML iframe the capped height', () => {
    render(block(HTML));
    openPreview();

    expect(frame()).toHaveClass('inline-preview-frame');
    expect(frame()).not.toHaveClass('min-h-[450px]');
  });
});

describe('TabbedCodeBlock open in side panel (gptme/gptme#6581)', () => {
  const mount = (ctx: { inlineToolBlocks?: boolean }, host = true) => {
    const outer = document.createElement('div');
    if (host) outer.setAttribute('data-tool-panel-host', '');
    const root = document.createElement('div');
    outer.appendChild(root);
    document.body.appendChild(outer);
    const detach = attachToolBlockPanelOpener(root, () => ({
      conversationId: 'c1',
      messageIndex: 3,
      ...ctx,
    }));
    const utils = render(
      <TabbedCodeBlock
        language="markdown"
        codeText={'# Report'}
        code={document.createElement('code')}
      />,
      { container: root }
    );
    return { ...utils, cleanup: () => (detach(), outer.remove()) };
  };

  afterEach(() => selectedToolBlock$.set(null));

  it('opens the block in the panel with its source and message', () => {
    const { cleanup } = mount({});
    fireEvent.click(screen.getByRole('button', { name: 'Open in side panel' }));

    expect(selectedToolBlock$.get()).toEqual({
      conversationId: 'c1',
      messageIndex: 3,
      blockIndex: -1,
      lang: 'markdown',
      text: '# Report',
    });
    expect(rightSidebarActiveTab$.get()).toBe('step');
    cleanup();
  });

  it('has no button where the message already lives in the panel', () => {
    const { cleanup } = mount({ inlineToolBlocks: true });
    expect(screen.queryByRole('button', { name: 'Open in side panel' })).not.toBeInTheDocument();
    cleanup();
  });

  it('has no button outside a layout that hosts the panel', () => {
    const { cleanup } = mount({}, false);
    expect(screen.queryByRole('button', { name: 'Open in side panel' })).not.toBeInTheDocument();
    cleanup();
  });

  it('has no button outside a chat message', () => {
    render(block(HTML));
    expect(screen.queryByRole('button', { name: 'Open in side panel' })).not.toBeInTheDocument();
  });
});
