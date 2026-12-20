import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';
import { TabbedCodeBlock } from '../TabbedCodeBlock';
import * as smd from '@/utils/smd';
import { customRenderer } from '@/utils/markdownRenderer';
import { processNestedCodeBlocks } from '@/utils/markdownUtils';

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
    fireEvent.click(screen.getByRole('button', { name: /preview/i }));

    expect(frame().getAttribute('sandbox')).toBe('');
    expect(frame().getAttribute('srcdoc')).toContain('Content-Security-Policy');
  });

  it('runs scripts only after the explicit click, and asks again for new content', () => {
    const { rerender } = render(block(HTML));
    fireEvent.click(screen.getByRole('button', { name: /preview/i }));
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
    fireEvent.click(screen.getByRole('button', { name: /preview/i }));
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
      fireEvent.click(screen.getByRole('button', { name: /preview/i }));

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
  const openPreview = () => fireEvent.click(screen.getByRole('button', { name: /preview/i }));

  it('leaves a short markdown preview uncapped, with no toggle', () => {
    const { container } = render(mdBlock(markdown(3)));
    openPreview();

    const preview = container.querySelector('.preview-content')!;
    expect(preview).not.toHaveClass('inline-preview-capped');
    expect(screen.queryByRole('button', { name: /expand/i })).not.toBeInTheDocument();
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
    expect(preview).not.toHaveClass('inline-preview-capped');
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
