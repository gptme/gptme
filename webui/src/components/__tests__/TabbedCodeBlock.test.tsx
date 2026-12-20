import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';
import { TabbedCodeBlock } from '../TabbedCodeBlock';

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
  it('keeps nested fences inside the outer markdown block', async () => {
    render(
      <TabbedCodeBlock
        language="markdown"
        codeText={nestedMarkdown}
        code={document.createElement('code')}
      />
    );
    fireEvent.click(screen.getByRole('button', { name: /preview/i }));

    const preview = document.querySelector('.preview-content');
    expect(preview).toBeTruthy();
    await waitFor(() => expect(preview).toHaveTextContent('After the report.'));
    const codeBlocks = [...preview!.querySelectorAll('pre')].filter(
      (pre) => !pre.parentElement?.closest('pre')
    );
    const outer = codeBlocks.find((pre) => pre.textContent?.includes('# Bug report'));
    expect(outer).toBeDefined();
    expect(outer!.textContent).toContain('print("inner")');
    expect(outer!.textContent).toContain('Text after the inner block.');
    expect(outer!.textContent).not.toContain('After the report.');
  });
});
