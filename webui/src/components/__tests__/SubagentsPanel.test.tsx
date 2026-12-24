import '@testing-library/jest-dom';
import { act, fireEvent, render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { SubagentsPanel } from '../SubagentsPanel';
import { openSubagentsPanel, rightSidebarActiveTab$, selectedSubagent$ } from '@/stores/sidebar';
import type { ServerSubagentRun } from '@/types/subagent';

const mockUseSubagentRuns = jest.fn();
jest.mock('@/hooks/useSubagentRuns', () => ({
  useSubagentRuns: (options: unknown) => mockUseSubagentRuns(options),
}));

const run = (over: Partial<ServerSubagentRun>): ServerSubagentRun => ({
  agent_id: 'builder',
  status: 'success',
  started_at: '2026-12-17T10:00:00',
  elapsed_s: 5,
  execution_mode: 'thread',
  prompt_preview: 'Build it',
  progress: null,
  result: null,
  result_truncated: false,
  tool_uses: null,
  conversation_id: null,
  ...over,
});

const respond = (over: object) =>
  mockUseSubagentRuns.mockReturnValue({
    data: [],
    dataUpdatedAt: Date.now(),
    isError: false,
    isLoading: false,
    ...over,
  });

const renderPanel = (serverId?: string) =>
  render(
    <MemoryRouter>
      <SubagentsPanel conversationId="conv-1" serverId={serverId} />
    </MemoryRouter>
  );

describe('SubagentsPanel', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    selectedSubagent$.set(null);
    openSubagentsPanel('conv-1');
  });

  it('says so when there are no subagents, and when live status is missing', () => {
    respond({ isError: true, data: undefined });
    renderPanel();
    expect(screen.getByText('No subagents in this conversation yet.')).toBeInTheDocument();
    expect(screen.getByText(/Live status is unavailable/)).toBeInTheDocument();
  });

  it('ticks the elapsed time of a live run between polls', () => {
    jest.useFakeTimers();
    try {
      respond({ data: [run({ status: 'running', progress: 'Compiling' })] });
      renderPanel();
      expect(screen.getByTestId('subagent-row')).toHaveTextContent('Compiling5s');
      act(() => jest.advanceTimersByTime(3000));
      expect(screen.getByTestId('subagent-row')).toHaveTextContent('Compiling8s');
    } finally {
      jest.useRealTimers();
    }
  });

  it('drills into an agent and links its transcript on the owning server', () => {
    respond({
      data: [run({ result: '**Built**', result_truncated: true, conversation_id: 'subagent-x' })],
    });
    renderPanel('remote-2');
    fireEvent.click(screen.getByTestId('subagent-row'));
    expect(screen.getByRole('button', { name: 'Back to subagents' })).toHaveFocus();
    expect(screen.getByTestId('subagent-result')).toHaveTextContent(/^Built$/);
    expect(screen.getByText('Built').tagName).toBe('STRONG');
    expect(screen.getByText(/Shortened/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /Done · 5s/ }));
    expect(screen.getByRole('link', { name: 'Full transcript' })).toHaveAttribute(
      'href',
      '/chat/subagent-x?server=remote-2'
    );
    fireEvent.click(screen.getByRole('button', { name: 'Back to subagents' }));
    expect(screen.getByTestId('subagent-row')).toHaveFocus();
  });

  it('keeps an expanded run open when an earlier run is added before it', () => {
    const later = run({ started_at: '2026-12-17T10:10:00', prompt_preview: 'Second task' });
    respond({ data: [later] });
    openSubagentsPanel('conv-1', 'builder');
    const { rerender } = renderPanel();
    fireEvent.click(screen.getByRole('button', { name: /Done · 5s/ }));
    expect(screen.getByText('Task: Second task')).toBeInTheDocument();

    // A poll adds a run that started earlier, so it sorts before the open one.
    respond({
      data: [run({ started_at: '2026-12-17T10:00:00', prompt_preview: 'First task' }), later],
    });
    rerender(
      <MemoryRouter>
        <SubagentsPanel conversationId="conv-1" />
      </MemoryRouter>
    );
    expect(screen.getByText('Task: Second task')).toBeInTheDocument();
    expect(screen.queryByText('Task: First task')).not.toBeInTheDocument();
  });

  it("ignores another conversation's selection and stops polling behind another tab", () => {
    respond({ data: [run({})] });
    openSubagentsPanel('conv-2', 'builder');
    renderPanel();
    expect(screen.getByTestId('subagent-row')).toBeInTheDocument();
    expect(mockUseSubagentRuns).toHaveBeenLastCalledWith(
      expect.objectContaining({ conversationId: 'conv-1', enabled: true })
    );
    act(() => rightSidebarActiveTab$.set('tools'));
    expect(mockUseSubagentRuns).toHaveBeenLastCalledWith(
      expect.objectContaining({ enabled: false })
    );
  });
});
