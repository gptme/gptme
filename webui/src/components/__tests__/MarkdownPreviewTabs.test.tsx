import { render, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';
import { MarkdownPreviewTabs } from '../workspace/MarkdownPreviewTabs';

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

describe('MarkdownPreviewTabs nested fences', () => {
  it('keeps nested fences inside the outer markdown block', async () => {
    const { container } = render(
      <MarkdownPreviewTabs content={nestedMarkdown} language="markdown" />
    );

    await waitFor(() => expect(container).toHaveTextContent('After the report.'));
    const preview = container.querySelector('.prose');
    expect(preview).toBeTruthy();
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
