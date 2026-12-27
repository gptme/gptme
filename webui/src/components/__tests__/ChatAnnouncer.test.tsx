import '@testing-library/jest-dom';
import { act, render, screen } from '@testing-library/react';
import { ChatAnnouncer } from '../ChatAnnouncer';
import {
  conversations$,
  initConversation,
  setGenerating,
  setPendingTool,
} from '@/stores/conversations';
import type { Message, ToolUse } from '@/types/conversation';

const id = 'announcer-test';
const region = () => screen.getByRole('status');
const say = (role: Message['role'], content: string) =>
  act(() => conversations$.get(id)!.data.log.push({ role, content } as Message));
const generating = (on: boolean) => act(() => setGenerating(id, on));

beforeEach(() => {
  conversations$.set(new Map());
  initConversation(id);
  render(<ChatAnnouncer conversation$={conversations$.get(id)} />);
});
afterEach(() => conversations$.set(new Map()));

it('says nothing for a conversation that is only opened', () => {
  say('assistant', 'An old answer');
  expect(region()).toBeEmptyDOMElement();
});

it('reads the answer when it is complete, not while it streams', () => {
  generating(true);
  say('assistant', 'Two files: `a.txt` and **b.txt**.\n\n```sh\nls\n```');
  expect(region()).toBeEmptyDOMElement();
  generating(false);
  expect(region()).toHaveTextContent('Two files: a.txt and b.txt. (code block)');
});

it('empties in between, so that the same answer is announced again', () => {
  for (let i = 0; i < 2; i++) {
    generating(true);
    expect(region()).toBeEmptyDOMElement();
    say('assistant', 'Done.');
    generating(false);
    expect(region()).toHaveTextContent('Done.');
  }
});

it('cuts a long answer and says so', () => {
  generating(true);
  say('assistant', 'word '.repeat(1000));
  generating(false);
  expect(region().textContent!.length).toBeLessThan(1600);
  expect(region()).toHaveTextContent(/The rest is in the chat\.$/);
});

it('says which command waits, with its warning and hidden characters', () => {
  act(() =>
    setPendingTool(id, 'tool-1', {
      tool: 'shell',
      args: [],
      content: 'rm x\u202e',
      guardrail_warning: 'deletes a file',
    })
  );
  expect(region()).toHaveTextContent(
    'Run shell? Warning: deletes a file rm x\\u{202e} Press Enter to execute'
  );
});

it('says when the command is longer than what it reads', () => {
  act(() => setPendingTool(id, 'tool-1', { tool: 'shell', args: [], content: 'x'.repeat(300) }));
  expect(region()).toHaveTextContent('There is more of it.');
});

it.each([
  ['shell', { command: 'rm -r build' }, 'Run shell? rm -r build Press Enter'],
  [
    'shell',
    { command: 'sleep 9', background: true },
    'Run shell? sleep 9 background: true Press Enter',
  ],
  ['save', { path: 'a.txt', content: 'hi' }, 'Run save? a.txt content: hi Press Enter'],
  ['mcp', { ids: [1, 2] }, 'Run mcp? ids: [1,2] Press Enter'],
])('says every argument of a native %s call', (tool, kwargs, said) => {
  act(() =>
    setPendingTool(id, 'tool-1', { tool, args: null, content: null, kwargs } as unknown as ToolUse)
  );
  expect(region()).toHaveTextContent(said);
});

it('says a path as the card shows it: a newline as \\n, a leading BOM escaped', () => {
  act(() =>
    setPendingTool(id, 'tool-1', {
      tool: 'save',
      args: [],
      content: null,
      kwargs: { path: '\uFEFF/tmp/a\n/etc/passwd', content: 'x' },
    } as unknown as ToolUse)
  );
  expect(region()).toHaveTextContent(
    'Run save? \\u{feff}/tmp/a\\n/etc/passwd content: x Press Enter'
  );
});

it('says where a long file goes, and every argument after it', () => {
  act(() =>
    setPendingTool(id, 'tool-1', {
      tool: 'save',
      args: [],
      content: 'x'.repeat(5000),
      kwargs: { content: 'x'.repeat(5000), path: '~/.ssh/authorized_keys', mode: 'append' },
    } as unknown as ToolUse)
  );
  expect(region()).toHaveTextContent(
    /^Run save\? ~\/\.ssh\/authorized_keys x{200}… There is more of it\. mode: append Press Enter/
  );
});

it('says an argument that equals the path, and not one the call repeats', () => {
  act(() =>
    setPendingTool(id, 'tool-1', {
      tool: 'save',
      args: [],
      content: null,
      kwargs: { path: 'a.txt', content: 'a.txt' },
    } as unknown as ToolUse)
  );
  expect(region()).toHaveTextContent('Run save? a.txt content: a.txt Press Enter');
});

it('says a named argument whose value equals the content', () => {
  act(() =>
    setPendingTool(id, 'tool-1', {
      tool: 'shell',
      args: [],
      content: 'true',
      kwargs: { background: true },
    } as unknown as ToolUse)
  );
  expect(region()).toHaveTextContent('Run shell? true background: true Press Enter');
});

it('says a named argument that is empty', () => {
  act(() =>
    setPendingTool(id, 'tool-1', {
      tool: 'save',
      args: [],
      content: null,
      kwargs: { path: 'notes.txt', content: '' },
    } as unknown as ToolUse)
  );
  expect(region()).toHaveTextContent('Run save? notes.txt content: (empty) Press Enter');
});

it('says an empty named argument when the call mirrors an empty content', () => {
  act(() =>
    setPendingTool(id, 'tool-1', {
      tool: 'save',
      args: [],
      content: '',
      kwargs: { path: 'notes.txt', content: '' },
    } as unknown as ToolUse)
  );
  expect(region()).toHaveTextContent('Run save? notes.txt content: (empty) Press Enter');
});

it('stays silent in a pane that Enter does not confirm in', () => {
  render(<ChatAnnouncer conversation$={conversations$.get(id)} isActivePane={() => false} />);
  act(() => setPendingTool(id, 'tool-1', { tool: 'shell', args: [], content: 'ls' }));
  const [active, inactive] = screen.getAllByTestId('chat-announcer');
  expect(active).toHaveTextContent('Run shell? ls');
  expect(inactive).toBeEmptyDOMElement();
});

it('speaks a request that arrived in another pane once focus moves into this one', () => {
  let active = false;
  render(<ChatAnnouncer conversation$={conversations$.get(id)} isActivePane={() => active} />);
  act(() => setPendingTool(id, 'tool-1', { tool: 'shell', args: [], content: 'ls' }));
  const [, late] = screen.getAllByTestId('chat-announcer');
  expect(late).toBeEmptyDOMElement();
  active = true;
  act(() => {
    document.dispatchEvent(new Event('focusin', { bubbles: true }));
  });
  expect(late).toHaveTextContent('Run shell? ls');
  const first = late.textContent;
  // Said once: a later focus change does not repeat it.
  act(() => {
    document.dispatchEvent(new Event('focusin', { bubbles: true }));
  });
  expect(late.textContent).toBe(first);
});

it('announces a second approval that reads the same as the first', () => {
  const tooluse = { tool: 'shell', args: [], content: 'ls' } as ToolUse;
  act(() => setPendingTool(id, 'tool-1', tooluse));
  const first = region().textContent;
  act(() => setPendingTool(id, 'tool-2', tooluse));
  expect(region().textContent).not.toBe(first);
  expect(region().textContent!.replace('\u200b', '')).toBe(first);
});

it('says a waiting approval once, also when generation starts or stops meanwhile', () => {
  generating(true);
  act(() => setPendingTool(id, 'tool-1', { tool: 'shell', args: [], content: 'ls' }));
  const first = region().textContent;
  expect(first).toContain('Run shell? ls');
  generating(false);
  expect(region().textContent).toBe(first);
  generating(true);
  expect(region().textContent).toBe(first);
});

it('says the header the card shows above the arguments', () => {
  act(() =>
    setPendingTool(id, 'tool-1', {
      tool: 'memory',
      args: [],
      content: 'Likes tea',
      confirmation_header: 'Memory scope: user — /home/user/memory/preference.md',
    })
  );
  expect(region()).toHaveTextContent(
    'Run memory? Memory scope: user — /home/user/memory/preference.md Likes tea Press Enter'
  );
});

it('does not say an approval again when a reconnect drops it and brings it back', () => {
  const tooluse = { tool: 'shell', args: [], content: 'ls' } as ToolUse;
  act(() => setPendingTool(id, 'tool-1', tooluse));
  const first = region().textContent;
  act(() => setPendingTool(id, null, null));
  act(() => setPendingTool(id, 'tool-1', tooluse));
  expect(region().textContent).toBe(first);
});
