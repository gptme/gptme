import '@testing-library/jest-dom';
import fs from 'fs';
import path from 'path';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { ToolPreview } from '../ToolPreview';
import type { ToolUse } from '@/types/conversation';

const command = "cat <<'EOF'\na; b\n<script>alert(1)</script>\nEOF\nprintf '%s' done";
const native = (kwargs: Record<string, unknown>): ToolUse => ({
  tool: 'shell',
  args: null,
  content: null,
  kwargs,
});

it('renders multiline and heredoc commands verbatim, highlighted and safely escaped', () => {
  const { container } = render(
    <ToolPreview toolUse={native({ command, background: false, timeout: 30 })} />
  );
  expect(container.querySelector('pre')?.textContent).toBe(command);
  expect(container.querySelector('script')).toBeNull();
  expect(container.querySelector('code .hljs-string')).not.toBeNull();
  expect(screen.queryByText('Background')).not.toBeInTheDocument();
  // No nested <details>: the enclosing tool block must stay the only disclosure.
  expect(container.querySelector('details')).toBeNull();
  const raw = screen.getByRole('button', { name: 'Raw arguments' });
  expect(raw).toHaveAttribute('aria-expanded', 'false');
  expect(container.querySelector('[data-raw-arguments]')).not.toBeVisible();
  fireEvent.click(raw);
  expect(raw).toHaveAttribute('aria-expanded', 'true');
  expect(container.querySelector('[data-raw-arguments]')).toBeVisible();
  expect(container.querySelector('[data-raw-arguments] pre')?.textContent).toContain('"timeout"');
});

// gptme/gptme#6582 item 4: Raw arguments repeated a shell call's only argument.
it.each([
  ['command only', { command: 'ls -la' }],
  ['command and background: false', { command: 'ls -la', background: false }],
  ['command and background: true', { command: 'ls -la', background: true }],
])('omits Raw arguments when the preview already shows them (%s)', (_label, kwargs) => {
  const { container } = render(<ToolPreview toolUse={native(kwargs)} />);
  expect(container.querySelector('pre')?.textContent).toBe('ls -la');
  expect(screen.queryByRole('button', { name: 'Raw arguments' })).not.toBeInTheDocument();
  expect(container.querySelector('[data-raw-arguments]')).toBeNull();
});

it.each([
  ['an extra argument', { command: 'ls', cwd: '/tmp' }],
  ['a non-boolean background', { command: 'ls', background: 'yes' }],
])('keeps Raw arguments for %s', (_label, kwargs) => {
  render(<ToolPreview toolUse={native(kwargs)} />);
  expect(screen.getByRole('button', { name: 'Raw arguments' })).toBeInTheDocument();
});

it('omits Raw arguments when the preview is the arguments JSON', () => {
  const { container } = render(
    <ToolPreview toolUse={{ ...native({ path: '/tmp/test' }), tool: 'read' }} />
  );
  // The preview really is the arguments JSON; otherwise the hidden button would
  // not prove redundancy, it would just prove the preview went missing.
  expect(container.querySelector('pre')?.textContent).toBe(
    JSON.stringify({ path: '/tmp/test' }, null, 2)
  );
  expect(screen.queryByRole('button', { name: 'Raw arguments' })).not.toBeInTheDocument();
});

// The redundancy check compares the rendered code to the kwargs JSON, so a
// preview that is something else (here, a non-shell tool's `content`) keeps them.
it('keeps Raw arguments when the preview is not the arguments JSON', () => {
  const { container } = render(
    <ToolPreview
      toolUse={{ ...native({ path: '/tmp/test' }), tool: 'read', content: 'file contents' }}
    />
  );
  expect(container.querySelector('pre')?.textContent).toBe('file contents');
  expect(screen.getByRole('button', { name: 'Raw arguments' })).toBeInTheDocument();
});

it('copies the exact command, expands long single lines and toggles visual wrapping only', async () => {
  const long = 'echo ' + 'x; '.repeat(400);
  const writeText = jest.fn().mockResolvedValue(undefined);
  Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } });
  const { container } = render(
    <ToolPreview toolUse={native({ command: long, background: true })} />
  );
  expect(screen.getByText('Background')).toBeVisible();
  const expand = screen.getByRole('button', { name: 'Expand' });
  expect(expand).toHaveAttribute('aria-expanded', 'false');
  fireEvent.click(expand);
  expect(screen.getByRole('button', { name: 'Collapse' })).toHaveAttribute('aria-expanded', 'true');
  const wrap = screen.getByRole('checkbox', { name: 'Wrap lines' });
  expect(wrap).toBeChecked();
  fireEvent.click(wrap);
  expect(container.querySelector('pre')).toHaveClass('whitespace-pre');
  expect(container.querySelector('pre')?.textContent).toBe(long);
  fireEvent.click(screen.getByRole('button', { name: 'Copy command' }));
  await waitFor(() => expect(writeText).toHaveBeenCalledWith(long));
  expect(await screen.findByRole('button', { name: 'Copied' })).toBeVisible();
});

it('preserves legacy content and exposes native raw args separately', () => {
  const { container } = render(
    <ToolPreview toolUse={{ ...native({ command: 'native' }), content: command }} />
  );
  expect(container.querySelector('pre')?.textContent).toBe(command);
  expect(screen.getByText('Raw arguments')).toBeInTheDocument();
});

it.each([{ command: 42 }, { unknown: ['a', 'b'] }])(
  'falls back to JSON for malformed shell arguments %j',
  (kwargs) => {
    const { container } = render(<ToolPreview toolUse={native(kwargs)} />);
    expect(container.querySelector('pre')?.textContent).toBe(JSON.stringify(kwargs, null, 2));
    expect(screen.getByRole('button', { name: 'Copy content' })).toBeVisible();
  }
);

it('supports generic tools and empty content', () => {
  const { rerender, container } = render(
    <ToolPreview toolUse={{ ...native({ path: '/tmp/test' }), tool: 'read' }} />
  );
  expect(container.querySelector('pre')?.textContent).toContain('"path"');
  rerender(<ToolPreview toolUse={{ tool: 'shell', args: [], content: null }} />);
  expect(container.querySelector('pre')).toBeNull();
});

describe('a save over an existing file', () => {
  const diff = '-b = 2\n+b = 20';
  it('offers Expand for a long whole file even when the changes are short', () => {
    const content = Array.from({ length: 20 }, (_, n) => `line ${n}`).join('\n');
    const toolUse = { tool: 'save', args: ['a.txt'], content, diff } as ToolUse;
    render(<ToolPreview toolUse={toolUse} />);
    expect(screen.queryByRole('button', { name: 'Expand' })).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: 'Show whole file' }));
    expect(screen.getByRole('button', { name: 'Expand' })).not.toBeNull();
  });

  it.each([
    ['fenced', { tool: 'save', args: ['a.py'], content: 'import a\nb = 20', diff }],
    [
      'native',
      {
        tool: 'save',
        args: null,
        content: null,
        kwargs: { path: 'a.py', content: 'import a\nb = 20' },
        diff,
      },
    ],
  ])('shows the changes first and the whole file on request (%s)', (_label, toolUse) => {
    const { container } = render(<ToolPreview toolUse={toolUse as ToolUse} />);
    const shown = () => container.querySelector('pre')?.textContent;
    expect(shown()).toBe(diff);
    fireEvent.click(screen.getByRole('button', { name: 'Show whole file' }));
    expect(shown()).toBe('import a\nb = 20');
    // Highlighted as the file it is, not as JSON.
    expect(container.querySelector('.hljs-keyword')?.textContent).toBe('import');
    fireEvent.click(screen.getByRole('button', { name: 'Show changes' }));
    expect(shown()).toBe(diff);
  });

  it.each(['fenced', 'native'])('labels and copies the displayed save (%s)', async (format) => {
    const full = 'import a\nb = 20';
    const toolUse: ToolUse =
      format === 'fenced'
        ? { tool: 'save', args: ['a.py'], content: full, diff }
        : {
            tool: 'save',
            args: null,
            content: null,
            kwargs: { path: 'a.py', content: full },
            diff,
          };
    const writeText = jest.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } });
    const { unmount } = render(<ToolPreview toolUse={toolUse} />);
    expect(screen.queryByRole('button', { name: 'Copy content' })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Copy changes' }));
    await waitFor(() => expect(writeText).toHaveBeenLastCalledWith(diff));
    await screen.findByRole('button', { name: 'Copied' });
    unmount();

    render(<ToolPreview toolUse={toolUse} />);
    fireEvent.click(screen.getByRole('button', { name: 'Show whole file' }));
    fireEvent.click(screen.getByRole('button', { name: 'Copy content' }));
    await waitFor(() => expect(writeText).toHaveBeenLastCalledWith(full));
    await screen.findByRole('button', { name: 'Copied' });
  });

  it.each([
    ['fenced', { tool: 'save', args: ['a.py'], content: '' }],
    ['native', { tool: 'save', args: null, content: null, kwargs: { path: 'a.py', content: '' } }],
  ])('keeps the way back to the changes when the file becomes empty (%s)', (_label, toolUse) => {
    const { container } = render(
      <ToolPreview toolUse={{ ...toolUse, diff: '-a = 1' } as ToolUse} />
    );
    fireEvent.click(screen.getByRole('button', { name: 'Show whole file' }));
    expect(screen.getByText(/The file is empty after the change/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Show changes' }));
    expect(container.querySelector('pre')?.textContent).toBe('-a = 1');
  });

  it('shows the content alone when the server sends no diff', () => {
    const { container } = render(
      <ToolPreview toolUse={{ tool: 'save', args: ['a.py'], content: 'a = 1' }} />
    );
    expect(container.querySelector('pre')?.textContent).toBe('a = 1');
    expect(screen.queryByRole('button', { name: 'Show whole file' })).not.toBeInTheDocument();
  });
});

// The same examples as the terminal UI's test (gptme/gptme#7862).
describe('a native call with its text in `content`', () => {
  const { cases } = JSON.parse(
    fs.readFileSync(
      path.resolve(__dirname, '../../../../tests/fixtures/tool_content_previews.json'),
      'utf8'
    )
  ) as {
    cases: {
      name: string;
      tool: string;
      kwargs: Record<string, unknown>;
      text: string | null;
      other: Record<string, unknown>;
    }[];
  };
  const render_ = (tool: string, kwargs: Record<string, unknown>) =>
    render(<ToolPreview toolUse={{ tool, args: null, content: null, kwargs }} />).container;
  const text = (container: HTMLElement) =>
    [...container.querySelectorAll('pre')].map((pre) => pre.textContent);

  it.each(cases)('$name', ({ tool, kwargs, text: expected, other }) => {
    const before = JSON.stringify(kwargs);
    const container = render_(tool, kwargs);
    const others = Object.keys(other).length ? [JSON.stringify(other, null, 2)] : [];
    expect(text(container)).toEqual([...others, expected ?? JSON.stringify(kwargs, null, 2)]);
    expect(container.querySelector('b')).toBeNull();
    expect(JSON.stringify(kwargs)).toBe(before);
  });

  it('shows a new file as its text, with its path', () => {
    const container = render_('save', { path: 'a.py', content: 'import a\n' });
    expect(text(container)).toEqual([JSON.stringify({ path: 'a.py' }, null, 2), 'import a\n']);
  });

  it.each(['command', 'code', 'patch'])('keeps the JSON when there is also a %s', (key) => {
    const kwargs = { [key]: 'x', content: 'hello' };
    expect(text(render_('sample_plugin', kwargs))).toEqual([JSON.stringify(kwargs, null, 2)]);
  });
});
