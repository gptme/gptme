import { render, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';
import { PreviewTabs } from '../PreviewTabs';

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

describe('PreviewTabs nested fences', () => {
  it('keeps nested fences inside the outer markdown block', async () => {
    const { container } = render(
      <PreviewTabs variant="panel" content={nestedMarkdown} language="markdown" />
    );

    await waitFor(() => expect(container).toHaveTextContent('After the report.'));
    const preview = container.querySelector('.prose');
    expect(preview).toBeTruthy();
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
  });
});

describe('PreviewTabs panel styling', () => {
  it('renders prose as direct children of .chat-message, which the chat styles require', async () => {
    const { container } = render(
      <PreviewTabs variant="panel" content={'A paragraph.\n\n- item'} language="markdown" />
    );

    await waitFor(() => expect(container).toHaveTextContent('item'));
    expect(container.querySelector('.chat-message > p')).toHaveTextContent('A paragraph.');
    expect(container.querySelector('.chat-message > ul')).toHaveTextContent('item');
  });
});
