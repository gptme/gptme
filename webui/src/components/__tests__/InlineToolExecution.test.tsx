import '@testing-library/jest-dom';
import { act, render, screen } from '@testing-library/react';
import { observable } from '@legendapp/state';
import {
  EXECUTING_CARD_DELAY_MS,
  InlineToolExecution,
  ToolCompletionBadge,
} from '../InlineToolExecution';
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

  it('clears a slow badge before a fast completion and never leaves it stuck', () => {
    const completed$ = observable<ConversationState['lastCompletedTool']>({
      toolName: 'shell',
      durationMs: 1000,
      completedAt: Date.now(),
      success: true,
    });
    render(<ToolCompletionBadge lastCompletedTool$={completed$} />);
    expect(screen.getByText(/completed in/)).toBeInTheDocument();
    act(() => completed$.set(null));
    act(() =>
      completed$.set({
        toolName: 'save',
        durationMs: 20,
        completedAt: Date.now(),
        success: true,
      })
    );
    expect(screen.queryByText(/completed in/)).not.toBeInTheDocument();
    act(() => jest.advanceTimersByTime(4000));
    expect(screen.queryByText(/completed in/)).not.toBeInTheDocument();
  });

  it('hides a previous badge when a snapshot replaces it with an expired completion', () => {
    const completed$ = observable<ConversationState['lastCompletedTool']>({
      toolName: 'shell',
      durationMs: 1000,
      completedAt: Date.now(),
      success: true,
    });
    render(<ToolCompletionBadge lastCompletedTool$={completed$} />);
    act(() =>
      completed$.set({
        toolName: 'save',
        durationMs: 1000,
        completedAt: Date.now() - 4000,
        success: true,
      })
    );
    expect(screen.queryByText(/completed in/)).not.toBeInTheDocument();
  });

  it('shows a completion badge only for a tool whose card was shown', () => {
    const completed$ = observable<ConversationState['lastCompletedTool']>(null);
    render(<ToolCompletionBadge lastCompletedTool$={completed$} />);
    act(() =>
      completed$.set({ toolName: 'shell', durationMs: 40, completedAt: Date.now(), success: true })
    );
    expect(screen.queryByText(/completed in/)).not.toBeInTheDocument();
    act(() =>
      completed$.set({
        toolName: 'shell',
        durationMs: EXECUTING_CARD_DELAY_MS + 1000,
        completedAt: Date.now(),
        success: true,
      })
    );
    expect(screen.getByText(/completed in 1.3s/)).toBeInTheDocument();
  });
});
