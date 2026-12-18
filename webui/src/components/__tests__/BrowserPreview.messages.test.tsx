import { act, fireEvent, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { BrowserPreview } from '../BrowserPreview';
import { ErrorBoundary } from '../ErrorBoundary';
import { rightSidebarBrowserUrl$ } from '@/stores/sidebar';

function mount() {
  render(
    <ErrorBoundary>
      <BrowserPreview />
    </ErrorBoundary>
  );
  return (screen.getByTitle('Browser Preview') as HTMLIFrameElement).contentWindow!;
}

function post(data: unknown, source: MessageEventSource | null) {
  act(() => {
    window.dispatchEvent(new MessageEvent('message', { data, source }));
  });
}

beforeEach(() => {
  jest.spyOn(console, 'error').mockImplementation(() => {});
});
afterEach(() => jest.restoreAllMocks());

it('renders messages from the preview, including cross-origin pages', () => {
  const source = mount();
  post({ type: 'console', level: 'warn', args: ['hello', { answer: 42 }] }, source);
  expect(screen.getByText('hello')).toBeInTheDocument();
  expect(screen.getByText(/"answer": 42/)).toBeInTheDocument();
});

it('ignores messages from other windows and messages with no source', () => {
  mount();
  post({ type: 'console', level: 'log', args: ['spoofed'] }, window);
  post({ type: 'console', level: 'log', args: ['missing source'] }, null);
  expect(screen.queryByText('spoofed')).not.toBeInTheDocument();
  expect(screen.queryByText('missing source')).not.toBeInTheDocument();
});

it.each([
  null,
  'console',
  { type: 'other', level: 'log', args: ['bad message'] },
  { type: 'console', level: 'log' },
  { type: 'console', level: 'log', args: 'bad message' },
  { type: 'console', level: 'bogus', args: ['bad message'] },
  { type: 'console', args: ['bad message'] },
])('ignores malformed console messages: %p', (data) => {
  const source = mount();
  post(data, source);
  expect(screen.queryByText('Something went wrong')).not.toBeInTheDocument();
  expect(screen.queryByText('bad message')).not.toBeInTheDocument();
  expect(screen.getByTitle('Browser Preview')).toBeInTheDocument();
  post({ type: 'console', level: 'info', args: ['still working'] }, source);
  expect(screen.getByText('still working')).toBeInTheDocument();
});

it('survives structured-clone values that JSON cannot serialize', () => {
  const source = mount();
  const cycle: Record<string, unknown> = {};
  cycle.self = cycle;
  post({ type: 'console', level: 'error', args: [cycle, { bigint: BigInt(1) }] }, source);
  expect(screen.queryByText('Something went wrong')).not.toBeInTheDocument();
  expect(screen.getByTitle('Browser Preview')).toBeInTheDocument();
  post({ type: 'console', level: 'debug', args: ['after bad arguments'] }, source);
  expect(screen.getByText('after bad arguments')).toBeInTheDocument();
});

it('retains only the newest 500 console messages', () => {
  const source = mount();
  act(() => {
    for (let i = 0; i < 505; i++) {
      window.dispatchEvent(
        new MessageEvent('message', {
          source,
          data: { type: 'console', level: 'log', args: [`entry-${i}`] },
        })
      );
    }
  });
  expect(screen.queryByText('entry-0')).not.toBeInTheDocument();
  expect(screen.queryByText('entry-4')).not.toBeInTheDocument();
  expect(screen.getByText('entry-5')).toBeInTheDocument();
  expect(screen.getByText('entry-504')).toBeInTheDocument();
  expect(screen.getAllByText(/^entry-/)).toHaveLength(500);
});

it('preserves retained row identity when the console cap rolls over', () => {
  const source = mount();
  act(() => {
    for (let i = 0; i < 500; i++) {
      window.dispatchEvent(
        new MessageEvent('message', {
          source,
          data: { type: 'console', level: 'log', args: [`entry-${i}`] },
        })
      );
    }
  });
  const retainedRow = screen.getByText('entry-1').parentElement;
  post({ type: 'console', level: 'log', args: ['entry-500'] }, source);
  expect(screen.getByText('entry-1').parentElement).toBe(retainedRow);
  expect(screen.queryByText('entry-0')).not.toBeInTheDocument();
  expect(screen.getAllByText(/^entry-/)).toHaveLength(500);
});

it('still clears messages and accepts new messages after refresh', () => {
  const source = mount();
  post({ type: 'console', level: 'log', args: ['before clear'] }, source);
  fireEvent.click(screen.getByRole('button', { name: 'Clear' }));
  expect(screen.queryByText('before clear')).not.toBeInTheDocument();
  post({ type: 'console', level: 'log', args: ['before refresh'] }, source);
  fireEvent.click(screen.getByRole('button', { name: 'Refresh' }));
  expect(screen.queryByText('before refresh')).not.toBeInTheDocument();
  const refreshedSource = (screen.getByTitle('Browser Preview') as HTMLIFrameElement)
    .contentWindow!;
  post({ type: 'console', level: 'log', args: ['after refresh'] }, refreshedSource);
  expect(screen.getByText('after refresh')).toBeInTheDocument();
});

it('reloads the frame when the launcher re-opens the URL it is already showing', () => {
  rightSidebarBrowserUrl$.set('http://localhost:3000/');
  mount();
  const first = screen.getByTitle('Browser Preview') as HTMLIFrameElement;
  expect(first).toHaveAttribute('src', 'http://localhost:3000/');
  post({ type: 'console', level: 'error', args: ['stale error'] }, first.contentWindow);
  expect(screen.getByText('stale error')).toBeInTheDocument();

  // The user followed a link inside the frame, then enters the same URL again.
  act(() => {
    rightSidebarBrowserUrl$.set('http://localhost:3000/');
  });
  const second = screen.getByTitle('Browser Preview');
  expect(second).not.toBe(first);
  expect(second).toHaveAttribute('src', 'http://localhost:3000/');
  expect(rightSidebarBrowserUrl$.get()).toBeNull();
  expect(screen.queryByText('stale error')).not.toBeInTheDocument();
});

it('loads a launcher-opened URL once on first mount instead of reloading the fresh frame', () => {
  rightSidebarBrowserUrl$.set('http://localhost:3000/');
  // React attaches every iframe it creates with one of these; a replacement frame is a second one.
  const attached = new Set<Node>();
  const { appendChild, insertBefore } = Node.prototype;
  const track = (node: Node) => {
    if (node instanceof HTMLIFrameElement) attached.add(node);
    else if (node instanceof Element)
      node.querySelectorAll('iframe').forEach((f) => attached.add(f));
  };
  jest.spyOn(Node.prototype, 'appendChild').mockImplementation(function (this: Node, node: Node) {
    track(node);
    return appendChild.call(this, node);
  });
  jest.spyOn(Node.prototype, 'insertBefore').mockImplementation(function (
    this: Node,
    node: Node,
    ref: Node | null
  ) {
    track(node);
    return insertBefore.call(this, node, ref);
  });

  mount();

  expect(attached.size).toBe(1);
  expect(rightSidebarBrowserUrl$.get()).toBeNull();
});
