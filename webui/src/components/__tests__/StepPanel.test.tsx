import '@testing-library/jest-dom';
import { act, fireEvent, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { StepPanel, countLines, previewLanguageForToolBlock } from '../StepPanel';
import { buildStepRoles, groupMemberIndices } from '@/utils/stepGrouping';
import type { Message } from '@/types/conversation';
import { addMessage, conversations$ } from '@/stores/conversations';
import {
  openStepInPanel,
  rightSidebarActiveTab$,
  rightSidebarVisible$,
  selectedStep$,
  selectedToolBlock$,
  stepGroupMembers$,
  stepGroupResponses$,
} from '@/stores/sidebar';

jest.mock('../ChatMessage', () => ({
  ChatMessage: ({
    message$,
    messageIndex,
    conversationId,
    serverId,
    compact,
    resultTool,
    resultOpenKey,
    onResultOpenChange,
  }: {
    message$: { content: { get: () => string } };
    messageIndex: number;
    conversationId: string;
    serverId?: string;
    compact?: boolean;
    resultTool?: string;
    resultOpenKey?: string;
    onResultOpenChange?: (key: string, open: boolean) => void;
  }) =>
    // Stand in for the real result row's `<details>`: closed until the reader
    // opens it, reporting that choice the way `ResultRow` does.
    resultTool !== undefined && resultOpenKey !== undefined && onResultOpenChange ? (
      <details
        data-testid={`msg-${messageIndex}`}
        data-tool-result-row={resultTool}
        onToggle={(event) => onResultOpenChange(resultOpenKey, event.currentTarget.open)}
      >
        <summary>{resultTool}</summary>
        {message$.content.get()}
      </details>
    ) : (
      <div
        data-testid={`msg-${messageIndex}`}
        data-conversation={conversationId}
        data-server={serverId}
        data-compact={compact}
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
    stepGroupResponses$.set({});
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

  it.each([
    ['', 0],
    ['one', 1],
    ['a\nb', 2],
    ['a\nb\n', 2],
    ["cat <<'EOF'\na; b\nEOF\nprintf done\n", 4],
    ['a\n\n', 2],
    ['a\n\n\n', 3],
  ])('countLines(%j) is %i (a terminal newline is not an extra line)', (text, n) => {
    expect(countLines(text)).toBe(n);
  });

  it.each([
    ['first\nsecond\n', 2],
    ["cat <<'EOF'\na; b\nEOF\nprintf done\n", 4],
    ['first\nsecond\n\n', 3],
  ])('counts %j as %i lines while preserving preview and Copy bytes', async (text, n) => {
    // Avoid mounting Radix's hover scrollbar: jsdom has no ResizeObserver.
    const user = userEvent.setup({ skipHover: true });
    const writeText = jest.spyOn(navigator.clipboard, 'writeText');
    selectedToolBlock$.set({ conversationId: 'c1', blockIndex: 0, lang: 'result', text });
    render(<StepPanel conversationId="c1" />);
    expect(screen.getByText(`${n} lines`)).toBeInTheDocument();
    expect(screen.getByTestId('step-panel-tool-block').querySelector('pre')?.textContent).toBe(
      text
    );
    await user.click(screen.getByRole('button', { name: 'Copy output' }));
    expect(writeText).toHaveBeenCalledWith(text);
  });

  it('previews a saved HTML file instead of showing only its source (gptme/gptme#6581)', () => {
    selectedToolBlock$.set({
      conversationId: 'c1',
      blockIndex: 0,
      lang: 'save game_of_life.html',
      text: '<h1>Life</h1>',
    });
    render(<StepPanel conversationId="c1" />);

    expect(screen.getByRole('tab', { name: /preview/i })).toHaveAttribute('aria-selected', 'true');
    const frame = screen.getByTitle('HTML Preview');
    expect(frame.getAttribute('sandbox')).toBe('');
    expect(frame.getAttribute('srcdoc')).toContain('<h1>Life</h1>');
  });

  it('resets to the Preview tab when switching to another previewable tool block', async () => {
    const user = userEvent.setup({ skipHover: true });
    selectedToolBlock$.set({
      conversationId: 'c1',
      messageIndex: 1,
      blockIndex: -1,
      lang: 'markdown',
      text: '# First doc',
    });
    render(<StepPanel conversationId="c1" />);

    await user.click(screen.getByRole('tab', { name: /code/i }));
    expect(screen.getByRole('tab', { name: /code/i })).toHaveAttribute('aria-selected', 'true');

    act(() => {
      selectedToolBlock$.set({
        conversationId: 'c1',
        messageIndex: 1,
        blockIndex: -1,
        lang: 'markdown',
        text: '# Second doc',
      });
    });

    expect(screen.getByRole('tab', { name: /preview/i })).toHaveAttribute('aria-selected', 'true');
    expect(screen.getByRole('tab', { name: /code/i })).toHaveAttribute('aria-selected', 'false');
  });

  it.each([
    ['save report.md', 'md'],
    ['save page.HTML', 'HTML'],
    ['markdown', 'markdown'],
    ['html', 'html'],
    ['patch page.html', null],
    ['append notes.md', null],
    ['save script.py', null],
    ['result', null],
    ['tool-call read', null],
  ])('previewLanguageForToolBlock(%j) is %j', (lang, expected) => {
    expect(previewLanguageForToolBlock(lang)).toBe(expected);
  });

  it('shows an empty state when nothing is selected', () => {
    render(<StepPanel conversationId="c1" />);
    expect(screen.getByText(/Select a turn/)).toBeInTheDocument();
  });

  it('includes the final reply and jumps back with an absolute index', async () => {
    const user = userEvent.setup();
    const jump = jest.fn();
    window.addEventListener('gptme:jump-to-message', jump);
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
    stepGroupResponses$['c1'].set({ 11: 13 });
    selectedStep$.set({ conversationId: 'c1', groupId: 11 });
    render(<StepPanel conversationId="c1" />);
    expect(screen.getByTestId('msg-11')).toHaveTextContent('step A');
    expect(screen.getByTestId('msg-12')).toHaveTextContent('result A');
    expect(screen.getByTestId('msg-13')).toHaveTextContent('final');
    expect(screen.getByTestId('msg-11')).toHaveAttribute('data-compact', 'true');
    expect(screen.getByTestId('turn-details-scroll')).toHaveClass('min-h-0', 'overflow-y-auto');
    await user.click(screen.getByRole('button', { name: 'Back to conversation' }));
    expect((jump.mock.calls[0][0] as CustomEvent).detail).toEqual({
      conversationId: 'c1',
      messageIndex: 13,
    });
    window.removeEventListener('gptme:jump-to-message', jump);
  });

  it('keeps a run open when the reader closes the member that opened it', async () => {
    const user = userEvent.setup();
    const log: Message[] = [
      { role: 'user', content: 'go' },
      { role: 'assistant', content: '@shell(a): {"command": "ls"}' },
      { role: 'system', content: 'out a', call_id: 'a', metadata: { tool: 'shell' } },
    ];
    conversations$.set('c1', { data: { id: 'c1', log }, logOffset: 0 } as never);
    stepGroupMembers$['c1'].set({ 1: [1, 2] });
    selectedStep$.set({ conversationId: 'c1', groupId: 1 });
    render(<StepPanel conversationId="c1" />);

    const unitRow = () => document.querySelector('[data-tool-unit]') as HTMLElement;
    const runRow = () => document.querySelector('[data-tool-run]') as HTMLElement;
    expect(unitRow()).toHaveAttribute('aria-expanded', 'false');
    await user.click(unitRow());
    expect(unitRow()).toHaveAttribute('aria-expanded', 'true');

    // A second call joins and the run defaults open, because that unit is open.
    addMessage('c1', { role: 'assistant', content: '@shell(b): {"command": "pwd"}' });
    addMessage('c1', {
      role: 'system',
      content: 'out b',
      call_id: 'b',
      metadata: { tool: 'shell' },
    });
    act(() => stepGroupMembers$['c1'].set({ 1: [1, 2, 3, 4] }));
    expect(runRow()).toHaveAttribute('aria-expanded', 'true');

    // Closing that one row must not fold every member of the run behind it.
    await user.click(unitRow());
    expect(unitRow()).toHaveAttribute('aria-expanded', 'false');
    expect(runRow()).toHaveAttribute('aria-expanded', 'true');
  });

  // gptme/gptme#6876: a multi-call message is not mounted once its calls fold,
  // so its model/cost label must still reach Turn details.
  const multiCallLog = (extra: Partial<Message>): Message[] => [
    { role: 'user', content: 'go' },
    {
      role: 'assistant',
      content: '@shell(a): {"command": "ls"}\n\n@shell(b): {"command": "pwd"}',
      metadata: { model: 'test/model-x', cost: 0.01 },
      ...extra,
    },
    { role: 'system', content: 'out a', call_id: 'a', metadata: { tool: 'shell' } },
    { role: 'system', content: 'out b', call_id: 'b', metadata: { tool: 'shell' } },
  ];
  const showMultiCall = (extra: Partial<Message> = {}) => {
    conversations$.set('c1', {
      data: { id: 'c1', log: multiCallLog(extra) },
      logOffset: 0,
    } as never);
    stepGroupMembers$['c1'].set({ 1: [1, 2, 3] });
    selectedStep$.set({ conversationId: 'c1', groupId: 1 });
    render(<StepPanel conversationId="c1" />);
  };

  it('shows the model of a multi-call message with its opened calls', () => {
    showMultiCall();
    const meta = () => document.querySelector('[data-tool-unit-meta]') as HTMLElement;
    expect(document.querySelectorAll('[data-tool-unit]')).toHaveLength(2);
    expect(meta()).toHaveTextContent('test/model-x');
    // The two calls form a folded run: open it, then one call.
    fireEvent.click(document.querySelector('[data-tool-run]') as HTMLElement);
    expect(meta()).not.toBeVisible();
    fireEvent.click(document.querySelectorAll('[data-tool-unit]')[1]);
    expect(meta()).toBeVisible();
  });

  it('keeps a multi-call message with attached files as its own row', () => {
    showMultiCall({ files: ['shot.png'] });
    expect(document.querySelector('[data-tool-unit]')).toBeNull();
    expect(screen.getByTestId('msg-1')).toBeInTheDocument();
  });

  it('opens a closed run when a call being watched folds into it', async () => {
    const log: Message[] = [
      { role: 'user', content: 'go' },
      { role: 'assistant', content: '@shell(a): {"command": "ls"}' },
      { role: 'system', content: 'out a', call_id: 'a', metadata: { tool: 'shell' } },
      { role: 'assistant', content: '@shell(b): {"command": "pwd"}' },
      { role: 'system', content: 'out b', call_id: 'b', metadata: { tool: 'shell' } },
    ];
    conversations$.set('c1', { data: { id: 'c1', log }, logOffset: 0 } as never);
    stepGroupMembers$['c1'].set({ 1: [1, 2, 3, 4] });
    selectedStep$.set({ conversationId: 'c1', groupId: 1 });
    render(<StepPanel conversationId="c1" />);
    const runRow = () => document.querySelector('[data-tool-run]') as HTMLElement;
    expect(runRow()).toHaveAttribute('aria-expanded', 'false');

    // A third call is watched as a plain row, then its result arrives.
    addMessage('c1', { role: 'assistant', content: '@shell(c): {"command": "whoami"}' });
    act(() => stepGroupMembers$['c1'].set({ 1: [1, 2, 3, 4, 5] }));
    expect(runRow()).toHaveAttribute('aria-expanded', 'false');
    addMessage('c1', {
      role: 'system',
      content: 'out c',
      call_id: 'c',
      metadata: { tool: 'shell' },
    });
    act(() => stepGroupMembers$['c1'].set({ 1: [1, 2, 3, 4, 5, 6] }));
    expect(runRow()).toHaveAttribute('aria-expanded', 'true');
  });

  // Both halves of the disclosure question for the plain-row → unit transition:
  // a result the reader opened must stay open, and one they left closed must not
  // be expanded for them just because it was on screen.
  const earlyResultLog: Message[] = [
    { role: 'user', content: 'go' },
    {
      role: 'assistant',
      content: '@shell(a): {"command": "ls"}\n\n@shell(b): {"command": "pwd"}',
    },
    { role: 'system', content: 'out a', call_id: 'a', metadata: { tool: 'shell' } },
  ];

  const arriveSecondResult = (readerOpened: boolean) => {
    conversations$.set('c1', {
      data: { id: 'c1', log: [...earlyResultLog] },
      logOffset: 0,
    } as never);
    stepGroupMembers$['c1'].set({ 1: [1, 2] });
    selectedStep$.set({ conversationId: 'c1', groupId: 1 });
    render(<StepPanel conversationId="c1" />);
    // Until `b`'s result arrives the call and its output stay plain messages.
    const plain = screen.getByTestId('msg-2') as HTMLDetailsElement;
    expect(plain).toHaveTextContent('out a');
    expect(plain.open).toBe(false);
    if (readerOpened) {
      plain.open = true;
      fireEvent(plain, new Event('toggle'));
    }

    addMessage('c1', {
      role: 'system',
      content: 'out b',
      call_id: 'b',
      metadata: { tool: 'shell' },
    });
    act(() => stepGroupMembers$['c1'].set({ 1: [1, 2, 3] }));
    return Array.from(document.querySelectorAll('[data-tool-unit]')).map((row) =>
      row.getAttribute('aria-expanded')
    );
  };

  it('keeps an early result open when the last result of a multi-call message arrives', () => {
    // The reader opened `a`'s output, so it stays open; the result that just
    // arrived starts folded like any other fresh row.
    expect(arriveSecondResult(true)).toEqual(['true', 'false']);
  });

  it('does not open an early result the reader left closed when the last result arrives', () => {
    // Being on screen is not the same as being read: folding must not expand
    // output nobody opened.
    expect(arriveSecondResult(false)).toEqual(['false', 'false']);
  });

  it.each([
    [
      { role: 'user', content: 'how do I init a git repo?' },
      { role: 'assistant', content: 'Run:\n\n```shell\ngit init\n```\n\nThen add a README.' },
      { role: 'system', content: '# Relevant Lessons\n## Git Workflow' },
    ],
    [
      { role: 'user', content: 'write a fibonacci function' },
      { role: 'assistant', content: 'Here is a fibonacci function:\n```python\ndef fib(n)...```' },
      { role: 'system', content: 'Executed code block.\nfib(10) = 55' },
      { role: 'system', content: '# Relevant Lessons\n## Git Workflow' },
    ],
  ])('keeps replies before their trailing hooks in transcript order (%j)', (...log) => {
    // Feed the real grouping output to the panel, including absolute indices.
    const offset = 10;
    const roles = buildStepRoles(log as Message[], () => false, offset);
    const groups = groupMemberIndices(roles);
    const responses: Record<number, number> = {};
    for (const role of roles.values()) {
      if (role.type === 'group-start' && role.responseIndex !== undefined) {
        responses[role.groupId] = role.responseIndex;
      }
    }
    conversations$.set('c1', { data: { id: 'c1', log }, logOffset: offset } as never);
    stepGroupMembers$['c1'].set(groups);
    stepGroupResponses$['c1'].set(responses);
    openStepInPanel('c1', Number(Object.keys(groups)[0]));
    render(<StepPanel conversationId="c1" />);
    const messages = screen.getAllByTestId(/^msg-/);
    expect(messages.map((node) => node.textContent)).toEqual(log.slice(1).map((m) => m.content));
    expect(stepGroupMembers$['c1'].peek()).toEqual(groups);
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
