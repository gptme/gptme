import '@testing-library/jest-dom';
import { render, screen } from '@testing-library/react';
import { StepPanel } from '../StepPanel';
import { conversations$ } from '@/stores/conversations';
import {
  openStepInPanel,
  rightSidebarActiveTab$,
  rightSidebarVisible$,
  selectedStep$,
  selectedToolBlock$,
  stepGroupMembers$,
} from '@/stores/sidebar';

jest.mock('../ChatMessage', () => ({
  ChatMessage: ({
    message$,
    messageIndex,
    conversationId,
    serverId,
  }: {
    message$: { content: { get: () => string } };
    messageIndex: number;
    conversationId: string;
    serverId?: string;
  }) => (
    <div
      data-testid={`msg-${messageIndex}`}
      data-conversation={conversationId}
      data-server={serverId}
    >
      {message$.content.get()}
    </div>
  ),
}));

describe('StepPanel', () => {
  beforeEach(() => {
    selectedStep$.set(null);
    selectedToolBlock$.set(null);
    stepGroupMembers$.set({});
    conversations$.set(new Map());
  });

  it('openStepInPanel selects the group and shows the step tab', () => {
    rightSidebarVisible$.set(false);
    openStepInPanel('c1', 4);
    expect(selectedStep$.get()).toEqual({ conversationId: 'c1', groupId: 4 });
    expect(rightSidebarVisible$.get()).toBe(true);
    expect(rightSidebarActiveTab$.get()).toBe('step');
  });

  it('shows a selected tool block and closing clears it', () => {
    selectedToolBlock$.set({
      conversationId: 'c1',
      blockIndex: 0,
      lang: 'result',
      text: 'first\nsecond',
    });
    render(<StepPanel conversationId="c1" />);
    expect(screen.getByText('Tool output — result')).toBeInTheDocument();
    expect(screen.getByTestId('step-panel-tool-block')).toHaveTextContent('first');
    expect(screen.getByText('2 lines')).toBeInTheDocument();
    screen.getByRole('button', { name: 'Close' }).click();
    expect(selectedToolBlock$.get()).toBeNull();
  });

  it('shows an empty state when nothing is selected', () => {
    render(<StepPanel conversationId="c1" />);
    expect(screen.getByText(/Select a step/)).toBeInTheDocument();
  });

  it('renders the selected group members at their window-relative log positions', () => {
    conversations$.set('c1', {
      data: {
        id: 'c1',
        log: [
          { role: 'user', content: 'older' },
          { role: 'assistant', content: 'step A' },
          { role: 'system', content: 'result A' },
          { role: 'assistant', content: 'final' },
        ],
      },
      logOffset: 10,
    } as never);
    stepGroupMembers$['c1'].set({ 11: [11, 12] });
    selectedStep$.set({ conversationId: 'c1', groupId: 11 });
    render(<StepPanel conversationId="c1" />);
    expect(screen.getByTestId('msg-11')).toHaveTextContent('step A');
    expect(screen.getByTestId('msg-12')).toHaveTextContent('result A');
    expect(screen.queryByTestId('msg-13')).not.toBeInTheDocument();
  });

  it('follows the clicked split-pane conversation and its server, not the layout conversation', () => {
    conversations$.set('c2', {
      data: { id: 'c2', log: [{ role: 'assistant', content: 'Second pane step' }] },
      logOffset: 1,
      serverId: 'secondary',
    } as never);
    stepGroupMembers$['c2'].set({ 1: [1] });
    openStepInPanel('c2', 1);
    render(<StepPanel conversationId="c1" />);
    expect(screen.getByTestId('msg-1')).toHaveTextContent('Second pane step');
    expect(screen.getByTestId('msg-1')).toHaveAttribute('data-conversation', 'c2');
    expect(screen.getByTestId('msg-1')).toHaveAttribute('data-server', 'secondary');
  });
});
