import '@testing-library/jest-dom';
import { act, render, screen } from '@testing-library/react';
import { useLayoutEffect, useRef } from 'react';
import { observable } from '@legendapp/state';
import { use$ } from '@legendapp/state/react';
import { EXECUTING_CARD_DELAY_MS, InlineToolExecution } from '../InlineToolExecution';
import type { ConversationState, ExecutingTool } from '@/stores/conversations';

// A tool that has run long enough for its card to be up.
const runningSince = () => Date.now() - EXECUTING_CARD_DELAY_MS;

function renderExecution(args: ExecutingTool['tooluse']['args']) {
  const executingTool$ = observable<ExecutingTool | null>({
    id: 'tool-1',
    tooluse: { tool: 'shell', args, content: 'regression-content' },
    startedAt: runningSince(),
    partialOutput: 'regression-output',
  });
  render(<InlineToolExecution executingTool$={executingTool$} />);
}

describe('InlineToolExecution — nullable arguments', () => {
  it.each([null, []])('renders content and output with args=%j', (args) => {
    renderExecution(args);

    expect(screen.getByText('regression-content')).toBeVisible();
    expect(screen.getByText('regression-output')).toBeVisible();
    expect(screen.queryByText('Arguments:')).not.toBeInTheDocument();
  });

  it('keeps non-empty arguments, content, and output visible', () => {
    renderExecution(['--verbose']);

    expect(screen.getByText('Arguments:')).toBeVisible();
    expect(screen.getByText('--verbose')).toBeVisible();
    expect(screen.getByText('regression-content')).toBeVisible();
    expect(screen.getByText('regression-output')).toBeVisible();
  });
});

describe('InlineToolExecution — native kwargs preview', () => {
  const kwargs = { command: 'sleep 8; printf packaged-null-args-ac2e' };

  it('shows the exact shell command, not its JSON transport encoding', () => {
    const executingTool$ = observable<ExecutingTool | null>({
      id: 'tool-1',
      tooluse: { tool: 'shell', args: null, content: null, kwargs },
      startedAt: runningSince(),
      partialOutput: '',
    });
    const { container } = render(<InlineToolExecution executingTool$={executingTool$} />);

    expect(container.querySelector('pre')?.textContent).toBe(kwargs.command);
    expect(screen.getByRole('button', { name: /copy command/i })).toBeVisible();
  });
});

describe('InlineToolExecution — show delay (gptme/gptme#5736)', () => {
  beforeEach(() => jest.useFakeTimers());
  afterEach(() => jest.useRealTimers());

  const justStarted = (): ExecutingTool => ({
    id: 'tool-1',
    tooluse: { tool: 'shell', args: [], content: 'ls -la' },
    startedAt: Date.now(),
    partialOutput: 'Ran command: `ls -la`',
  });

  it('never mounts a card for a tool that finishes within the delay', () => {
    const executingTool$ = observable<ExecutingTool | null>(justStarted());
    const onShown = jest.fn();
    const { container } = render(
      <InlineToolExecution executingTool$={executingTool$} onShown={onShown} />
    );
    act(() => {
      jest.advanceTimersByTime(EXECUTING_CARD_DELAY_MS - 50);
    });
    expect(container).toBeEmptyDOMElement();
    act(() => executingTool$.set(null));
    act(() => {
      jest.advanceTimersByTime(EXECUTING_CARD_DELAY_MS);
    });
    expect(container).toBeEmptyDOMElement();
    expect(onShown).not.toHaveBeenCalled();
  });

  it('shows the card once the tool has run for the delay', () => {
    const executingTool$ = observable<ExecutingTool | null>(justStarted());
    const onShown = jest.fn();
    render(<InlineToolExecution executingTool$={executingTool$} onShown={onShown} />);
    expect(screen.queryByText(/Running/)).not.toBeInTheDocument();
    act(() => {
      jest.advanceTimersByTime(EXECUTING_CARD_DELAY_MS);
    });
    expect(screen.getByText(/Running/)).toBeInTheDocument();
    expect(onShown).toHaveBeenCalledTimes(1);
  });

  it('leaves with its tool when it has no turn to follow', () => {
    const executingTool$ = observable<ExecutingTool | null>(justStarted());
    const { container } = render(<InlineToolExecution executingTool$={executingTool$} />);
    act(() => {
      jest.advanceTimersByTime(EXECUTING_CARD_DELAY_MS);
    });
    expect(screen.getByText(/Running/)).toBeInTheDocument();
    act(() => executingTool$.set(null));
    expect(container).toBeEmptyDOMElement();
  });
});

describe('InlineToolExecution — one card for the turn (gptme/gptme#5736)', () => {
  beforeEach(() => jest.useFakeTimers());
  afterEach(() => jest.useRealTimers());

  const tool = (id: string, content: string): ExecutingTool => ({
    id,
    tooluse: { tool: 'shell', args: [], content },
    startedAt: Date.now(),
    partialOutput: '',
  });

  function renderTurn() {
    const executingTool$ = observable<ExecutingTool | null>(tool('tool-1', 'echo one'));
    const lastCompletedTool$ = observable<ConversationState['lastCompletedTool']>(null);
    const turnOpen$ = observable(true);
    const onShown = jest.fn();
    const view = render(
      <InlineToolExecution
        executingTool$={executingTool$}
        lastCompletedTool$={lastCompletedTool$}
        turnOpen$={turnOpen$}
        onShown={onShown}
      />
    );
    act(() => {
      jest.advanceTimersByTime(EXECUTING_CARD_DELAY_MS);
    });
    const complete = (durationMs: number, success = true) =>
      act(() => {
        const toolId = executingTool$.peek()?.id;
        executingTool$.set(null);
        lastCompletedTool$.set({
          toolId,
          toolName: 'shell',
          durationMs,
          completedAt: Date.now(),
          success,
        });
      });
    return { ...view, executingTool$, lastCompletedTool$, turnOpen$, onShown, complete };
  }

  it("keeps the same card through the turn's tools and their results", () => {
    const { container, executingTool$, onShown, complete } = renderTurn();
    const card = container.firstElementChild;
    expect(card).not.toBeNull();
    expect(container.textContent).toContain('echo one');

    complete(450);
    expect(container.firstElementChild).toBe(card);
    expect(screen.getByText(/completed/)).toBeInTheDocument();
    expect(screen.getByText('in 450ms')).toBeInTheDocument();
    expect(container.textContent).toContain('echo one');

    // A fast next tool takes the card over at once: no delay, no new card.
    act(() => executingTool$.set(tool('tool-2', 'echo two')));
    expect(container.firstElementChild).toBe(card);
    expect(screen.getByText(/Running/)).toBeInTheDocument();
    expect(container.textContent).toContain('echo two');
    complete(20);
    expect(container.firstElementChild).toBe(card);
    expect(screen.getByText('in 20ms')).toBeInTheDocument();
    expect(onShown).toHaveBeenCalledTimes(1);
  });

  it('keeps the output section for the next tool instead of remounting it', () => {
    const { executingTool$, complete } = renderTurn();
    act(() => executingTool$.set({ ...tool('tool-1', 'echo one'), partialOutput: 'one' }));
    const output = screen.getByText('Output').parentElement;
    complete(450);
    act(() => executingTool$.set(tool('tool-2', 'echo two')));
    expect(screen.getByText('Output').parentElement).toBe(output);
  });

  it('shows a failed tool as failed', () => {
    const { complete } = renderTurn();
    complete(900, false);
    expect(screen.getByText(/failed/)).toBeInTheDocument();
  });

  it('leaves when the turn ends, and the next turn waits out the delay again', () => {
    const { container, executingTool$, turnOpen$, complete } = renderTurn();
    complete(450);
    act(() => turnOpen$.set(false));
    expect(container).toBeEmptyDOMElement();

    act(() => {
      turnOpen$.set(true);
      executingTool$.set(tool('tool-3', 'echo three'));
    });
    expect(container).toBeEmptyDOMElement();
    act(() => {
      jest.advanceTimersByTime(EXECUTING_CARD_DELAY_MS);
    });
    expect(container.textContent).toContain('echo three');
  });

  it('does not flash the stale card for a frame when executingTool clears and turnOpen goes false together', () => {
    const executingTool$ = observable<ExecutingTool | null>(tool('tool-1', 'echo flash'));
    const lastCompletedTool$ = observable<ConversationState['lastCompletedTool']>(null);
    const turnOpen$ = observable(true);
    const cardVisibleAfterTurnClosed: boolean[] = [];

    function Probe() {
      const executing = use$(executingTool$);
      const open = use$(turnOpen$);
      const wrapRef = useRef<HTMLDivElement>(null);
      useLayoutEffect(() => {
        if (!executing && !open) {
          cardVisibleAfterTurnClosed.push(
            wrapRef.current?.querySelector('[data-testid="tool-execution-card"]') !== null
          );
        }
      }, [executing, open]);
      return (
        <div ref={wrapRef}>
          <InlineToolExecution
            executingTool$={executingTool$}
            lastCompletedTool$={lastCompletedTool$}
            turnOpen$={turnOpen$}
          />
        </div>
      );
    }

    render(<Probe />);
    act(() => {
      jest.advanceTimersByTime(EXECUTING_CARD_DELAY_MS);
    });
    expect(screen.getByTestId('tool-execution-card')).toBeInTheDocument();

    act(() => {
      executingTool$.set(null);
      turnOpen$.set(false);
    });
    expect(cardVisibleAfterTurnClosed).toEqual([false]);
  });
});
