import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import {
  ChatMessage,
  isSystemErrorContent,
  isSystemSuccessContent,
  persistedPromptError,
} from '../ChatMessage';
import { MessageAvatar } from '../MessageAvatar';
import { MergedUserMessage } from '../MergedUserMessage';
import '@testing-library/jest-dom';
import type { Message, MessageRole, StreamingMessage } from '@/types/conversation';
import { observable } from '@legendapp/state';
import { SettingsProvider } from '@/contexts/SettingsContext';
import { EmbeddedContextProvider } from '@/contexts/EmbeddedContext';
import { TooltipProvider } from '@/components/ui/tooltip';
import { NO_PROVIDER_ERROR_DESCRIPTION } from '@/utils/api';
import { serverRegistry$ } from '@/stores/servers';
import { setupWizard$ } from '@/stores/setupWizard';

jest.mock('../ChatInput', () => ({
  ChatInput: ({ value, onChange, onEditSave, onEditCancel }: any) => (
    <>
      <textarea
        aria-label="Edit draft"
        value={value}
        onChange={(event) => onChange(event.target.value)}
      />
      <button onClick={() => onEditSave(value, [], [], false)}>Save edit</button>
      <button onClick={onEditCancel}>Cancel edit</button>
    </>
  ),
}));

// Mock the ApiContext. Primary vs secondary clients let tests assert that
// user identity (color/avatar) comes from the conversation's server.
const mockPrimaryUserInfo$ = observable<{
  name?: string;
  avatar?: string;
  color?: string | null;
} | null>(null);
const mockSecondaryUserInfo$ = observable<{
  name?: string;
  avatar?: string;
  color?: string | null;
} | null>({
  name: 'Secondary User',
  color: '#c01c28',
});

jest.mock('@/contexts/ApiContext', () => ({
  useApi: () => ({
    baseUrl: 'http://localhost:5700',
    connectionConfig: {
      apiKey: '',
      baseUrl: 'http://localhost:5700',
    },
    api: {
      baseUrl: 'http://localhost:5700',
      userInfo$: mockPrimaryUserInfo$,
    },
    getClient: (serverId?: string) =>
      serverId === 'secondary-server'
        ? { baseUrl: 'http://127.0.0.1:5701', userInfo$: mockSecondaryUserInfo$ }
        : { baseUrl: 'http://localhost:5700', userInfo$: mockPrimaryUserInfo$ },
  }),
}));

describe('ChatMessage', () => {
  const testConversationId = 'test-conversation';

  // Helper function to render with providers
  const renderWithProviders = (component: React.ReactElement) => {
    return render(<SettingsProvider>{component}</SettingsProvider>);
  };

  it.each([
    ['attachments/notes#2.png', 'attachments/notes%232.png'],
    ['attachments/report?.pdf', 'attachments/report%3F.pdf'],
    ['attachments/a #?/résumé%20.txt', 'attachments/a%20%23%3F/r%C3%A9sum%C3%A9%2520.txt'],
  ])('encodes attachment URL segments for %s', (filename, encodedPath) => {
    const message$ = observable<Message>({ role: 'user', content: '', files: [filename] });
    renderWithProviders(
      <TooltipProvider>
        <ChatMessage message$={message$} conversationId="notes #2?" />
      </TooltipProvider>
    );
    const expectedUrl = `http://localhost:5700/api/v2/conversations/notes%20%232%3F/files/${encodedPath}`;
    const displayName = filename.split('/').pop()!;

    if (filename.endsWith('.png')) {
      expect(screen.getByRole('img', { name: displayName })).toHaveAttribute('src', expectedUrl);
    } else {
      expect(screen.getByRole('link', { name: 'Download' })).toHaveAttribute('href', expectedUrl);
      expect(screen.getByRole('link', { name: 'Download' })).toHaveAttribute(
        'download',
        displayName
      );
      expect(screen.getByRole('link', { name: 'Open in new tab' })).toHaveAttribute(
        'href',
        expectedUrl
      );
    }
  });

  // gptme#6260: the browser URL parser treats %2e%2e as '..' and '\' as '/',
  // so a literal-'..' filter alone let these forms escape the files route.
  it.each([
    ['plain ..', '../../../health'],
    ['percent-encoded dot segments', '%2e%2e/%2e%2e/%2e%2e/health'],
    ['mixed-case percent-encoded dot segments', '.%2E/%2e./.%2e/health'],
    ['backslash separators', '..\\..\\..\\health'],
    ['mixed separators', '..\\../%2e%2e\\health'],
  ])('keeps %s under the conversation files route', (_name, stem) => {
    const prefix = '/api/v2/conversations/conv1/files/';
    const pathnameOf = (url: string | null) => new URL(url!).pathname;

    const imageMessage$ = observable<Message>({
      role: 'assistant',
      content: '',
      files: [`${stem}.png`],
    });
    const fileMessage$ = observable<Message>({
      role: 'assistant',
      content: '',
      files: [`${stem}.txt`],
    });
    const { container } = renderWithProviders(
      <TooltipProvider>
        <ChatMessage message$={imageMessage$} conversationId="conv1" />
        <ChatMessage message$={fileMessage$} conversationId="conv1" />
      </TooltipProvider>
    );

    const img = container.querySelector('img[src*="/files/"]');
    expect(pathnameOf(img!.getAttribute('src')).startsWith(prefix)).toBe(true);
    for (const name of ['Download', 'Open in new tab']) {
      const href = screen.getByRole('link', { name }).getAttribute('href');
      expect(pathnameOf(href).startsWith(prefix)).toBe(true);
    }

    // The lightbox reuses the same URL.
    fireEvent.click(img!.closest('button')!);
    const original = screen.getByRole('link', { name: /Open original/ }).getAttribute('href');
    expect(pathnameOf(original).startsWith(prefix)).toBe(true);
  });

  it('renders nothing once its row leaves the log (gptme#5743)', () => {
    const log$ = observable<Message[]>([{ role: 'user', content: 'queued', timestamp: 'a' }]);
    const view = renderWithProviders(
      <ChatMessage message$={log$[0]} conversationId={testConversationId} />
    );
    act(() => {
      log$.splice(0, 1);
    });
    expect(view.container).not.toHaveTextContent('queued');
  });

  it('survives a row that turns empty and is written again (gptme/gptme#5743)', () => {
    // Taking back a refused message moves the next reply into its row: the row
    // reads "Thinking..." for a moment, then gets the reply's text.
    const message$ = observable<StreamingMessage>({
      role: 'assistant',
      content: 'An earlier reply',
      isComplete: false,
    });
    const view = renderWithProviders(
      <ChatMessage message$={message$} conversationId={testConversationId} />
    );
    act(() => message$.content.set(''));
    expect(screen.getByText('Thinking...')).toBeVisible();
    expect(view.container).not.toHaveTextContent('An earlier');
    act(() => message$.content.set('Another reply'));
    expect(screen.getByText(/Another/)).toBeVisible();
    expect(view.container).not.toHaveTextContent('Thinking...');
    expect(view.container).not.toHaveTextContent('An earlier');
  });

  it('survives losing the tail of a merged run of user messages (gptme#5743)', () => {
    // A 409 on send removes the optimistic row while the run is still mounted.
    const log$ = observable<Message[]>([
      { role: 'user', content: 'first prompt', timestamp: 'a' },
      { role: 'user', content: 'rejected prompt', timestamp: 'b' },
    ]);
    const view = renderWithProviders(
      <MergedUserMessage
        messages$={[log$[0], log$[1]]}
        runKey="0,1"
        conversationId={testConversationId}
      />
    );
    act(() => {
      log$.splice(1, 1);
    });
    expect(view.container).not.toHaveTextContent('rejected prompt');
  });

  it('continues rendering tokens when mounted with an already-streaming prefix', async () => {
    const message$ = observable<StreamingMessage>({
      role: 'assistant',
      content: 'A partial reply',
      isComplete: false,
    });
    const view = renderWithProviders(
      <ChatMessage message$={message$} conversationId={testConversationId} />
    );
    act(() => message$.content.set('A partial reply with its final tokens.'));
    act(() => message$.isComplete.set(true));
    await waitFor(() =>
      expect(view.container).toHaveTextContent('A partial reply with its final tokens.')
    );
  });

  it('keeps a streamed ```markdown block whole when nested fences arrive', async () => {
    const full = [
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
    // Cut right after an inner fence's backticks, before its tag: the worst case,
    // where the bare ``` looks like the outer closer until "python" arrives.
    const cut = full.indexOf('```python') + 3;
    const message$ = observable<StreamingMessage>({
      role: 'assistant',
      content: full.slice(0, cut),
      isComplete: false,
    });
    const view = renderWithProviders(
      <ChatMessage message$={message$} conversationId={testConversationId} />
    );
    for (const end of [cut + 6, full.indexOf('Text after'), full.length]) {
      act(() => message$.content.set(full.slice(0, end)));
    }
    act(() => message$.isComplete.set(true));
    await waitFor(() => expect(view.container).toHaveTextContent('After the report.'));
    const codeBlocks = [...view.container.querySelectorAll('pre')].filter(
      (pre) => !pre.parentElement?.closest('pre')
    );
    const outer = codeBlocks.find((pre) => pre.textContent?.includes('# Bug report'));
    expect(outer).toBeDefined();
    expect(outer!.textContent).toContain('print("inner")');
    expect(outer!.textContent).toContain('Text after the inner block.');
    expect(outer!.textContent).not.toContain('After the report.');
  });

  it('keeps an earlier block the user opened when a later nested fence widens', async () => {
    const head = 'Ran it:\n```shell\nls -la\n```\n\nReport:\n```markdown\n# Title\n';
    const message$ = observable<StreamingMessage>({
      role: 'assistant',
      content: head,
      isComplete: false,
    });
    const view = renderWithProviders(
      <ChatMessage message$={message$} conversationId={testConversationId} />
    );
    const shell = () =>
      [...view.container.querySelectorAll('details')].find((el) =>
        el.textContent?.includes('ls -la')
      );
    expect(shell()).toBeDefined();
    const opened = !shell()!.open;
    act(() => {
      shell()!.open = opened;
    });
    act(() => message$.content.set(head + '```python\nprint(1)\n```\nend\n```\n'));
    act(() => message$.isComplete.set(true));
    await waitFor(() => expect(view.container).toHaveTextContent('print(1)'));
    expect(shell()!.open).toBe(opened);
  });

  it('keeps the streaming block itself toggled when its fence widens', async () => {
    const head = 'Report:\n```markdown\n# Title\nsome text\n';
    const message$ = observable<StreamingMessage>({
      role: 'assistant',
      content: head,
      isComplete: false,
    });
    const view = renderWithProviders(
      <ChatMessage message$={message$} conversationId={testConversationId} />
    );
    const report = () =>
      [...view.container.querySelectorAll('details')].find((el) =>
        el.textContent?.includes('# Title')
      );
    expect(report()).toBeDefined();
    const toggled = !report()!.open;
    act(() => {
      report()!.open = toggled;
    });
    act(() => message$.content.set(head + '```python\nprint(1)\n```\nmore\n'));
    expect(report()!.open).toBe(toggled);
    act(() => message$.content.set(head + '```python\nprint(1)\n```\nmore\n```\n'));
    act(() => message$.isComplete.set(true));
    await waitFor(() => expect(view.container).toHaveTextContent('print(1)'));
    expect(report()!.open).toBe(toggled);
  });

  it('rebuilds after content is cleared and replaced', async () => {
    // System role: an empty assistant message swaps in a React placeholder.
    const message$ = observable<StreamingMessage>({
      role: 'system',
      content: 'first answer',
      isComplete: false,
    });
    const view = renderWithProviders(
      <ChatMessage message$={message$} conversationId={testConversationId} />
    );
    act(() => message$.content.set(''));
    act(() => message$.content.set('second answer'));
    act(() => message$.isComplete.set(true));
    await waitFor(() => expect(view.container).toHaveTextContent('second answer'));
    expect(view.container).not.toHaveTextContent('first answer');
  });

  it('renders native calls collapsed from the first argument and streams their payload', async () => {
    const message$ = observable<StreamingMessage>({
      role: 'assistant',
      content: 'Inspecting.\n@shell(call_1): {"command":"echo',
      isComplete: false,
    });
    const view = renderWithProviders(
      <ChatMessage message$={message$} conversationId={testConversationId} />
    );
    expect(view.container).not.toHaveTextContent('@shell(call_1)');
    const details = view.container.querySelector('details');
    expect(details).not.toHaveAttribute('open');
    act(() => message$.content.set('Inspecting.\n@shell(call_1): {"command":"echo hello"}'));
    act(() => message$.isComplete.set(true));
    await waitFor(() => expect(view.container).toHaveTextContent('echo hello'));
    expect(view.container.querySelector('details')).not.toHaveAttribute('open');
  });

  it('renders a bare plugin call when a following tool result supplies its call_id', async () => {
    const message$ = observable<Message>({
      role: 'assistant',
      content: 'Recorded.\n@feedback-extra(call_plugin_1): {"rating":5}',
    });
    const tree = (knownCallIdsKey: string) => (
      <SettingsProvider>
        <ChatMessage
          message$={message$}
          conversationId={testConversationId}
          knownCallIdsKey={knownCallIdsKey}
        />
      </SettingsProvider>
    );
    const view = render(tree(''));
    // No matching call_id yet: the bare plugin name stays raw prose.
    expect(view.container).toHaveTextContent('@feedback-extra(call_plugin_1)');

    // The tool result arrives after mount; the prop change must re-render it.
    view.rerender(tree(JSON.stringify(['call_plugin_1'])));
    await waitFor(() =>
      expect(view.container).not.toHaveTextContent('@feedback-extra(call_plugin_1)')
    );
    expect(view.container).toHaveTextContent('feedback-extra');
  });

  it('keeps expanded blocks toggled when a following tool result rewrites a plugin call', async () => {
    const message$ = observable<Message>({
      role: 'assistant',
      content: '@shell(call_1): {"command":"ls -la"}\n@feedback-extra(call_plugin_1): {"rating":5}',
    });
    const tree = (knownCallIdsKey: string) => (
      <SettingsProvider>
        <ChatMessage
          message$={message$}
          conversationId={testConversationId}
          knownCallIdsKey={knownCallIdsKey}
        />
      </SettingsProvider>
    );
    const view = render(tree(''));
    const block = () =>
      [...view.container.querySelectorAll('details')].find((el) =>
        el.textContent?.includes('ls -la')
      );
    expect(block()).toBeDefined();
    const toggled = !block()!.open;
    act(() => {
      block()!.open = toggled;
    });

    // The tool result arrives after mount, so the plugin call is rewritten as a
    // fence. Blocks before it render identically and must keep their state.
    view.rerender(tree(JSON.stringify(['call_plugin_1'])));
    await waitFor(() =>
      expect(view.container).not.toHaveTextContent('@feedback-extra(call_plugin_1)')
    );
    expect(block()!.open).toBe(toggled);
  });

  it('keeps a later block toggled when a plugin call before it is rewritten', async () => {
    const message$ = observable<Message>({
      role: 'assistant',
      content:
        '@shell(call_1): {"command":"ls -la"}\n' +
        '@feedback-extra(call_plugin_1): {"rating":5}\n' +
        '@shell(call_2): {"command":"pwd"}',
    });
    const tree = (knownCallIdsKey: string) => (
      <SettingsProvider>
        <ChatMessage
          message$={message$}
          conversationId={testConversationId}
          knownCallIdsKey={knownCallIdsKey}
        />
      </SettingsProvider>
    );
    const view = render(tree(''));
    const block = (text: string) =>
      [...view.container.querySelectorAll('details')].find((el) => el.textContent?.includes(text));
    expect(view.container.querySelectorAll('details')).toHaveLength(2);
    act(() => {
      block('pwd')!.open = true;
    });

    // The tool result for the middle plugin call arrives, so that line is
    // rewritten as a fence and a new block is inserted before the `pwd` block.
    view.rerender(tree(JSON.stringify(['call_plugin_1'])));
    await waitFor(() =>
      expect(view.container).not.toHaveTextContent('@feedback-extra(call_plugin_1)')
    );
    expect(view.container.querySelectorAll('details')).toHaveLength(3);
    expect(block('pwd')!.open).toBe(true);
    expect(block('rating')!.open).toBe(false);
  });

  it('resets block state on a regenerated replacement sharing only prose', async () => {
    const message$ = observable<Message>({
      role: 'assistant',
      content: 'Let me check:\n```shell\necho old-answer\n```\n',
    });
    const view = renderWithProviders(
      <ChatMessage message$={message$} conversationId={testConversationId} />
    );
    const block = () =>
      [...view.container.querySelectorAll('details')].find((el) =>
        el.textContent?.includes('echo ')
      );
    await waitFor(() => expect(block()).toBeDefined());
    const defaultOpen = block()!.open;
    act(() => {
      block()!.open = !defaultOpen;
    });
    act(() => message$.content.set('Let me check:\n```shell\necho unrelated-new-answer\n```\n'));
    await waitFor(() => expect(view.container).toHaveTextContent('unrelated-new-answer'));
    expect(block()!.open).toBe(defaultOpen);
  });

  it('resets block state when a cleared reply is streamed again', async () => {
    // System role: an empty assistant message swaps in a React placeholder,
    // which would discard the old DOM and hide a state leak.
    const message$ = observable<StreamingMessage>({
      role: 'system',
      content: 'Let me check:\n```shell\necho old-answer\n```\n',
      isComplete: false,
    });
    const view = renderWithProviders(
      <ChatMessage message$={message$} conversationId={testConversationId} />
    );
    const block = () =>
      [...view.container.querySelectorAll('details')].find((el) =>
        el.textContent?.includes('echo ')
      );
    const defaultOpen = block()!.open;
    act(() => {
      block()!.open = !defaultOpen;
    });
    act(() => message$.content.set(''));
    const next = 'Let me check:\n```shell\necho new-answer\n```\n';
    act(() => message$.content.set(next.slice(0, 30)));
    act(() => message$.content.set(next));
    act(() => message$.isComplete.set(true));
    await waitFor(() => expect(view.container).toHaveTextContent('new-answer'));
    expect(block()!.open).toBe(defaultOpen);
  });

  it('renders existing content exactly once after cancelling an edit', () => {
    const message$ = observable<Message>({ role: 'user', content: 'original' });
    const view = renderWithProviders(
      <ChatMessage
        message$={message$}
        conversationId={testConversationId}
        messageIndex={0}
        onEdit={jest.fn()}
      />
    );
    expect(view.container.querySelector('.prose')?.textContent).toBe('original');
    for (let attempt = 0; attempt < 2; attempt++) {
      fireEvent.click(screen.getByRole('button', { name: 'Edit message' }));
      fireEvent.change(screen.getByRole('textbox', { name: 'Edit draft' }), {
        target: { value: 'discarded draft' },
      });
      fireEvent.click(screen.getByRole('button', { name: 'Cancel edit' }));
      expect(view.container.querySelector('.prose')?.textContent).toBe('original');
    }
  });

  it('keeps the edit draft open when saving is blocked, then closes after success', async () => {
    const onEdit = jest.fn().mockResolvedValueOnce(false).mockResolvedValueOnce(true);
    const message$ = observable<Message>({ role: 'user', content: 'original' });
    renderWithProviders(
      <ChatMessage
        message$={message$}
        conversationId={testConversationId}
        messageIndex={0}
        onEdit={onEdit}
      />
    );
    fireEvent.click(screen.getByRole('button', { name: 'Edit message' }));
    fireEvent.change(screen.getByRole('textbox', { name: 'Edit draft' }), {
      target: { value: 'retained edit' },
    });
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Save edit' }));
    });
    expect(screen.getByRole('textbox', { name: 'Edit draft' })).toHaveValue('retained edit');
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Save edit' }));
    });
    expect(screen.queryByRole('textbox', { name: 'Edit draft' })).not.toBeInTheDocument();
    expect(onEdit).toHaveBeenLastCalledWith(0, 'retained edit', false, [], []);
  });

  it('does not close a replacement edit session when an older save finishes', async () => {
    let finishSave!: (saved: boolean) => void;
    const onEdit = jest.fn().mockImplementation(
      () =>
        new Promise<boolean>((resolve) => {
          finishSave = resolve;
        })
    );
    const message$ = observable<Message>({ role: 'user', content: 'original' });
    renderWithProviders(
      <ChatMessage
        message$={message$}
        conversationId={testConversationId}
        messageIndex={0}
        onEdit={onEdit}
      />
    );
    fireEvent.click(screen.getByRole('button', { name: 'Edit message' }));
    fireEvent.change(screen.getByRole('textbox', { name: 'Edit draft' }), {
      target: { value: 'first edit' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Save edit' }));
    fireEvent.click(screen.getByRole('button', { name: 'Cancel edit' }));
    fireEvent.click(screen.getByRole('button', { name: 'Edit message' }));
    fireEvent.change(screen.getByRole('textbox', { name: 'Edit draft' }), {
      target: { value: 'replacement draft' },
    });
    await act(async () => {
      finishSave(true);
    });
    expect(screen.getByRole('textbox', { name: 'Edit draft' })).toHaveValue('replacement draft');
  });

  it('renders user message', () => {
    const message$ = observable<Message>({
      role: 'user',
      content: 'Hello!',
      timestamp: new Date().toISOString(),
    });

    renderWithProviders(<ChatMessage message$={message$} conversationId={testConversationId} />);
    expect(screen.getByText('Hello!')).toBeInTheDocument();
  });

  it('shows a user message as typed, also after an edit, and the answer as Markdown', () => {
    const typed = 'print(42*2, x*3)\n# __init__';
    const user$ = observable<Message>({ role: 'user', content: typed });
    const user = renderWithProviders(
      <ChatMessage message$={user$} conversationId={testConversationId} />
    );
    const shown = () => user.container.querySelector('.prose');
    expect(shown()?.textContent).toBe(typed);
    expect(shown()?.querySelector('em, i, strong, b, h1')).toBeNull();
    act(() => user$.content.set('now *this*'));
    expect(shown()?.textContent).toBe('now *this*');
    user.unmount();

    const answer = renderWithProviders(
      <ChatMessage
        message$={observable<Message>({ role: 'assistant', content: 'now *this*' })}
        conversationId={testConversationId}
      />
    );
    expect(answer.container.querySelector('.prose')?.textContent).toBe('now this');
  });

  it('keeps the reported intraword underscore literal in completed and reloaded messages', () => {
    const content =
      'what can you read in it about the related concepts/issues? weird, isee goldfish.search_memory etc (10+ more) in the “Functions” right-side panel in gptme-webui';
    const mount = () =>
      renderWithProviders(
        <ChatMessage
          message$={observable<Message>({ role: 'user', content })}
          conversationId={testConversationId}
        />
      );
    const view = mount();
    expect(view.container.querySelector('.prose')?.textContent).toBe(content);
    expect(view.container.querySelector('i, em')).toBeNull();
    view.unmount();
    const reloaded = mount();
    expect(reloaded.container.querySelector('.prose')?.textContent).toBe(content);
    expect(reloaded.container.querySelector('i, em')).toBeNull();
  });

  it.each(['goldfish.search', 'goldfish.search_'])(
    'preserves identifiers when streaming resumes after %s',
    async (prefix) => {
      const content = 'goldfish.search_memory and foo_bar_baz remain literal.';
      const message$ = observable<StreamingMessage>({
        role: 'assistant',
        content: prefix,
        isComplete: false,
      });
      const view = renderWithProviders(
        <ChatMessage message$={message$} conversationId={testConversationId} />
      );
      act(() => message$.content.set(content));
      act(() => message$.isComplete.set(true));
      await waitFor(() =>
        expect(view.container.querySelector('.prose')?.textContent).toBe(content)
      );
      expect(view.container.querySelector('i, em, strong')).toBeNull();
    }
  );

  it('restores an unpaired underscore when a streamed message completes', async () => {
    const message$ = observable<StreamingMessage>({
      role: 'assistant',
      content: 'call _private',
      isComplete: false,
    });
    const view = renderWithProviders(
      <ChatMessage message$={message$} conversationId={testConversationId} />
    );
    act(() => message$.content.set('call _private and stop'));
    act(() => message$.isComplete.set(true));
    await waitFor(() =>
      expect(view.container.querySelector('.prose')?.textContent).toBe('call _private and stop')
    );
    expect(view.container.querySelector('i, em, strong')).toBeNull();
  });

  it('renders a compact visible user avatar fallback', () => {
    const message$ = observable<Message>({
      role: 'user',
      content: 'Hello!',
      timestamp: new Date().toISOString(),
    });

    renderWithProviders(<ChatMessage message$={message$} conversationId={testConversationId} />);

    const avatar = screen.getByLabelText('User avatar');
    expect(avatar).toBeInTheDocument();
    expect(avatar).toHaveTextContent('U');
    expect(avatar).not.toHaveClass('hidden');
  });

  it('uses initials for named user avatar fallback', () => {
    render(
      <MessageAvatar
        role$={observable<MessageRole>('user')}
        chainType$={observable<'start' | 'middle' | 'end' | 'standalone'>('standalone')}
        userName="Erik Bjareholt"
      />
    );

    const avatar = screen.getByLabelText('Erik Bjareholt avatar');
    expect(avatar).toHaveTextContent('EB');
    expect(avatar).not.toHaveClass('hidden');
  });

  it('uses the configured user color for the avatar fallback', () => {
    render(
      <MessageAvatar
        role$={observable<MessageRole>('user')}
        chainType$={observable<'start' | 'middle' | 'end' | 'standalone'>('standalone')}
        userColor="#e5a50a"
      />
    );

    expect(screen.getByLabelText('User avatar')).toHaveStyle({
      backgroundColor: '#e5a50a',
      color: '#000000',
    });
  });

  it('reads user color from the conversation server, not the primary client', () => {
    const message$ = observable<Message>({
      role: 'user',
      content: 'Hello!',
      timestamp: new Date().toISOString(),
    });

    renderWithProviders(
      <ChatMessage
        message$={message$}
        conversationId={testConversationId}
        serverId="secondary-server"
      />
    );

    expect(screen.getByLabelText('Secondary User avatar')).toHaveStyle({
      backgroundColor: '#c01c28',
      color: '#ffffff',
    });
  });

  it('renders assistant message', () => {
    const message$ = observable<Message>({
      role: 'assistant',
      content: 'Hi there!',
      timestamp: new Date().toISOString(),
    });

    renderWithProviders(<ChatMessage message$={message$} conversationId={testConversationId} />);
    expect(screen.getByText('Hi there!')).toBeInTheDocument();
  });

  it('uses the configured agent color as the assistant message accent', () => {
    const message$ = observable<Message>({
      role: 'assistant',
      content: 'Hi there!',
      timestamp: new Date().toISOString(),
    });

    const { container } = renderWithProviders(
      <ChatMessage message$={message$} conversationId={testConversationId} agentColor="#e5a50a" />
    );

    expect(container.querySelector('.group\\/message')).toHaveStyle({
      borderLeft: '3px solid #e5a50a',
    });
  });

  it('renders system message with monospace font', () => {
    const message$ = observable<Message>({
      role: 'system',
      content: 'System message',
      timestamp: new Date().toISOString(),
    });

    const { container } = renderWithProviders(
      <ChatMessage message$={message$} conversationId={testConversationId} />
    );
    const messageElement = container.querySelector('.font-mono');
    expect(messageElement).toBeInTheDocument();
  });

  it.each([false, true])(
    'preserves desktop padding and applies tool-result styling only when enabled (%s)',
    (isToolResult) => {
      const message$ = observable<Message>({
        role: 'system',
        content: 'Saved example.py',
      });

      const { container } = renderWithProviders(
        <ChatMessage
          message$={message$}
          conversationId={testConversationId}
          isToolResult={isToolResult}
          hideAvatar={isToolResult}
        />
      );
      const contentWrapper = container.querySelector('.group\\/message')?.parentElement;
      expect(contentWrapper).toHaveClass('md:px-12');
      for (const className of ['md:border-l-2', 'md:border-border/40', 'md:ml-4']) {
        if (isToolResult) {
          expect(contentWrapper).toHaveClass(className);
        } else {
          expect(contentWrapper).not.toHaveClass(className);
        }
      }
    }
  );

  it('renders copy button on messages', () => {
    const message$ = observable<Message>({
      role: 'assistant',
      content: 'Some response text',
      timestamp: new Date().toISOString(),
    });

    renderWithProviders(<ChatMessage message$={message$} conversationId={testConversationId} />);
    const copyButton = screen.getByRole('button', { name: 'Copy message' });
    expect(copyButton).toBeInTheDocument();
  });

  it('renders fork button and calls handler with the message index', () => {
    const onFork = jest.fn();
    const message$ = observable<Message>({
      role: 'assistant',
      content: 'Some response text',
      timestamp: new Date().toISOString(),
    });

    renderWithProviders(
      <ChatMessage
        message$={message$}
        conversationId={testConversationId}
        messageIndex={3}
        onFork={onFork}
      />
    );

    fireEvent.click(screen.getByRole('button', { name: 'Fork from here' }));
    expect(onFork).toHaveBeenCalledWith(3);
  });

  it('copies message content to clipboard on copy button click', async () => {
    const writeText = jest.fn().mockResolvedValue(undefined);
    Object.assign(navigator, {
      clipboard: { writeText },
    });

    const message$ = observable<Message>({
      role: 'assistant',
      content: 'Text to copy',
      timestamp: new Date().toISOString(),
    });

    renderWithProviders(<ChatMessage message$={message$} conversationId={testConversationId} />);
    const copyButton = screen.getByRole('button', { name: 'Copy message' });
    fireEvent.click(copyButton);
    expect(writeText).toHaveBeenCalledWith('Text to copy');
  });

  it('shows check icon after successful copy', async () => {
    const writeText = jest.fn().mockResolvedValue(undefined);
    Object.assign(navigator, {
      clipboard: { writeText },
    });

    const message$ = observable<Message>({
      role: 'user',
      content: 'My message',
      timestamp: new Date().toISOString(),
    });

    renderWithProviders(<ChatMessage message$={message$} conversationId={testConversationId} />);

    const copyButton = screen.getByRole('button', { name: 'Copy message' });
    expect(copyButton).toBeInTheDocument();

    await act(async () => {
      fireEvent.click(copyButton);
    });

    expect(writeText).toHaveBeenCalledWith('My message');

    await waitFor(() => {
      expect(copyButton.querySelector('svg.lucide-check')).toBeInTheDocument();
      expect(copyButton.querySelector('svg.lucide-clipboard')).not.toBeInTheDocument();
    });
  });

  it('does not show success icon when clipboard write fails', async () => {
    const writeText = jest.fn().mockRejectedValue(new Error('Permission denied'));
    Object.assign(navigator, {
      clipboard: { writeText },
    });
    const consoleSpy = jest.spyOn(console, 'error').mockImplementation();

    const message$ = observable<Message>({
      role: 'assistant',
      content: 'Some text',
      timestamp: new Date().toISOString(),
    });

    renderWithProviders(<ChatMessage message$={message$} conversationId={testConversationId} />);

    const copyButton = screen.getByRole('button', { name: 'Copy message' });
    await act(async () => {
      fireEvent.click(copyButton);
    });

    await waitFor(() => {
      expect(consoleSpy).toHaveBeenCalledWith('Failed to copy to clipboard:', expect.any(Error));
    });

    expect(copyButton.querySelector('svg.lucide-clipboard')).toBeInTheDocument();
    expect(copyButton.querySelector('svg.lucide-check')).not.toBeInTheDocument();

    consoleSpy.mockRestore();
  });

  it('renders system message with empty content without throwing', () => {
    const message$ = observable<Message>({
      role: 'system',
      content: '',
      timestamp: new Date().toISOString(),
    });

    expect(() =>
      renderWithProviders(<ChatMessage message$={message$} conversationId={testConversationId} />)
    ).not.toThrow();
  });

  it('renders system message when content is undefined without throwing', () => {
    const message$ = observable({
      role: 'system',
      content: undefined,
      timestamp: new Date().toISOString(),
    } as unknown as Message);

    expect(() =>
      renderWithProviders(<ChatMessage message$={message$} conversationId={testConversationId} />)
    ).not.toThrow();
  });
});

describe('isSystemErrorContent', () => {
  it('returns false for undefined without throwing', () => {
    expect(() => isSystemErrorContent(undefined)).not.toThrow();
    expect(isSystemErrorContent(undefined)).toBe(false);
  });

  it('returns false for empty string', () => {
    expect(isSystemErrorContent('')).toBe(false);
  });

  it('returns true when content starts with Error', () => {
    expect(isSystemErrorContent('Error: file not found')).toBe(true);
  });

  it('returns false for non-error content', () => {
    expect(isSystemErrorContent('Saved foo.py')).toBe(false);
  });
});

describe('isSystemSuccessContent', () => {
  it('returns false for undefined without throwing', () => {
    expect(() => isSystemSuccessContent(undefined)).not.toThrow();
    expect(isSystemSuccessContent(undefined)).toBe(false);
  });

  it('returns false for empty string', () => {
    expect(isSystemSuccessContent('')).toBe(false);
  });

  it('returns true for saved/appended/success prefixes', () => {
    expect(isSystemSuccessContent('Saved foo.py')).toBe(true);
    expect(isSystemSuccessContent('Appended to foo.py')).toBe(true);
    expect(isSystemSuccessContent('Patch applied successfully')).toBe(true);
  });

  it('returns false for error content', () => {
    expect(isSystemSuccessContent('Error: file not found')).toBe(false);
  });
  describe('persisted prompt error after reload', () => {
    const prompt: Message = { role: 'user', content: 'say hi', timestamp: '2026-11-29T07:47:45Z' };
    const refusal: Message = {
      role: 'system',
      content: 'Error: Payment required — the model account has no credits left.',
      timestamp: '2026-11-29T07:47:46Z',
    };

    it('reads the step error that directly follows a prompt', () => {
      expect(persistedPromptError(prompt, refusal)).toBe(
        'Payment required — the model account has no credits left.'
      );
    });

    it('shows only the first line of a multi-line persisted error', () => {
      const dump: Message = {
        ...refusal,
        content:
          'Error: Payment required — no credits left.\nTraceback (most recent call last):\n  File "x.py", line 1',
      };
      expect(persistedPromptError(prompt, dump)).toBe('Payment required — no credits left.');
      // A blank line before the first non-empty line is skipped
      const blankFirst: Message = {
        ...refusal,
        content: 'Error:\n\n  Provider returned 402',
      };
      expect(persistedPromptError(prompt, blankFirst)).toBe('Provider returned 402');
    });

    it('ignores tool failures, replies and non-error system messages', () => {
      expect(persistedPromptError(prompt, { ...refusal, call_id: 'call_1' })).toBeUndefined();
      expect(persistedPromptError(prompt, { ...refusal, content: 'Saved file' })).toBeUndefined();
      expect(persistedPromptError(prompt, { ...refusal, role: 'assistant' })).toBeUndefined();
      expect(persistedPromptError(prompt, undefined)).toBeUndefined();
      expect(persistedPromptError({ ...prompt, role: 'assistant' }, refusal)).toBeUndefined();
    });

    it('drops the saved error once the turn has been answered', () => {
      // Retry keeps the error in history and appends the reply after it
      expect(
        persistedPromptError(prompt, refusal, { role: 'assistant', content: 'hi' })
      ).toBeUndefined();
      // A tool-use step also means the turn continued past the error
      expect(
        persistedPromptError(prompt, refusal, { role: 'assistant', content: '```shell\nls\n```' })
      ).toBeUndefined();
      // Still failed when nothing follows the error
      expect(persistedPromptError(prompt, refusal, undefined)).toBe(
        'Payment required — the model account has no credits left.'
      );
    });

    it('shows the persisted error inline on the reloaded prompt, without Retry', () => {
      const onRetry = jest.fn();
      render(
        <SettingsProvider>
          <ChatMessage
            message$={observable<Message>(prompt)}
            nextMessage$={observable<Message | undefined>(undefined)}
            nextLogMessage$={observable<Message | undefined>(refusal)}
            conversationId="test-conversation"
            onRetry={onRetry}
          />
        </SettingsProvider>
      );
      expect(
        screen.getByText('Payment required — the model account has no credits left.')
      ).toBeInTheDocument();
      // retryMessage only resends a prompt whose client-side status is failed
      expect(screen.queryByRole('button', { name: /retry/i })).not.toBeInTheDocument();
    });

    it.each(['streamed', 'persisted'] as const)(
      'offers host credits for a %s refusal',
      (source) => {
        const error = 'Insufficient credits. Please add more credits to your account.';
        const getCreditPurchaseUrl = (message: string) =>
          message === error ? '/account/credits' : undefined;
        const live = source === 'streamed';
        render(
          <EmbeddedContextProvider getCreditPurchaseUrl={getCreditPurchaseUrl}>
            <SettingsProvider>
              <ChatMessage
                message$={observable<Message>(
                  live ? { ...prompt, _status: 'failed', _error: error } : prompt
                )}
                nextLogMessage$={observable<Message | undefined>(
                  live ? undefined : { ...refusal, content: `Error: ${error}` }
                )}
                conversationId="test-conversation"
                onRetry={jest.fn()}
              />
            </SettingsProvider>
          </EmbeddedContextProvider>
        );

        expect(screen.getByRole('link', { name: 'Buy credits' })).toHaveAttribute(
          'href',
          '/account/credits'
        );
        expect(Boolean(screen.queryByRole('button', { name: 'Retry' }))).toBe(live);
      }
    );

    it.each([
      ['unknown', false],
      ['rejected', true],
    ] as const)(
      'offers Retry for a %s save only when it cannot duplicate',
      (persistence, retry) => {
        render(
          <SettingsProvider>
            <ChatMessage
              message$={observable<Message>({
                ...prompt,
                _status: 'failed',
                _error: 'Failed to fetch',
                _retry: { persistence, options: {} },
              })}
              conversationId="test-conversation"
              onRetry={jest.fn()}
            />
          </SettingsProvider>
        );

        expect(Boolean(screen.queryByRole('button', { name: 'Retry' }))).toBe(retry);
        expect(Boolean(screen.queryByText(/Not confirmed saved/))).toBe(!retry);
      }
    );

    it('keeps the credit link on an unconfirmed save', () => {
      const error = 'Insufficient credits. Please add more credits to your account.';
      render(
        <EmbeddedContextProvider
          getCreditPurchaseUrl={(text: string) => (text === error ? '/account/credits' : undefined)}
        >
          <SettingsProvider>
            <ChatMessage
              message$={observable<Message>({
                ...prompt,
                _status: 'failed',
                _error: error,
                _retry: { persistence: 'unknown', options: {} },
              })}
              conversationId="test-conversation"
              onRetry={jest.fn()}
            />
          </SettingsProvider>
        </EmbeddedContextProvider>
      );

      expect(screen.getByRole('link')).toHaveAttribute('href', '/account/credits');
      expect(screen.getByText(/your account\. Not confirmed saved/)).toBeInTheDocument();
    });

    it('leads a no-provider refusal to the provider step of the setup wizard', () => {
      setupWizard$.open.set(false);
      render(
        <SettingsProvider>
          <ChatMessage
            message$={observable<Message>({
              ...prompt,
              _status: 'failed',
              _error: NO_PROVIDER_ERROR_DESCRIPTION,
            })}
            conversationId="test-conversation"
            onRetry={jest.fn()}
          />
        </SettingsProvider>
      );

      expect(screen.getByText(NO_PROVIDER_ERROR_DESCRIPTION)).toBeInTheDocument();
      fireEvent.click(screen.getByRole('button', { name: 'Set up provider' }));
      expect(setupWizard$.open.get()).toBe(true);
      expect(setupWizard$.step.get()).toBe('provider');
    });

    it('shows a saved no-provider refusal the same way after a reload', () => {
      expect(
        persistedPromptError(prompt, {
          ...refusal,
          content: 'Error: No model specified and no default model set',
        })
      ).toBe(NO_PROVIDER_ERROR_DESCRIPTION);
    });

    it.each([
      ['the active server', (): string => serverRegistry$.activeServerId.get(), true],
      ['another server', (): string => 'secondary', false],
    ] as const)('offers provider setup for a conversation on %s', (_name, serverId, shown) => {
      render(
        <SettingsProvider>
          <ChatMessage
            message$={observable<Message>({
              ...prompt,
              _status: 'failed',
              _error: NO_PROVIDER_ERROR_DESCRIPTION,
            })}
            conversationId="test-conversation"
            serverId={serverId()}
            onRetry={jest.fn()}
          />
        </SettingsProvider>
      );
      // The wizard would set up the active server, not the one that refused.
      expect(Boolean(screen.queryByRole('button', { name: 'Set up provider' }))).toBe(shown);
    });

    it('offers no provider setup for other refusals', () => {
      render(
        <SettingsProvider>
          <ChatMessage
            message$={observable<Message>({
              ...prompt,
              _status: 'failed',
              _error: 'Payment required — the model account has no credits left.',
            })}
            conversationId="test-conversation"
            onRetry={jest.fn()}
          />
        </SettingsProvider>
      );

      expect(screen.queryByRole('button', { name: 'Set up provider' })).not.toBeInTheDocument();
    });

    it('hides the saved error once an answer follows it', () => {
      const answer: Message = { role: 'assistant', content: 'hi', timestamp: '2026-11-29T07:48Z' };
      render(
        <SettingsProvider>
          <ChatMessage
            message$={observable<Message>(prompt)}
            nextMessage$={observable<Message | undefined>(answer)}
            nextLogMessage$={observable<Message | undefined>(refusal)}
            messagesAfterNextLog$={observable<Array<Message> | undefined>([answer])}
            conversationId="test-conversation"
            onRetry={jest.fn()}
          />
        </SettingsProvider>
      );
      expect(screen.queryByText(/model account has no credits/)).not.toBeInTheDocument();
    });

    it('follows saved-log neighbours that change after the row has mounted', () => {
      // The row first mounts before step roles hide the error, and a retried
      // reply is appended later: both only arrive as new props.
      const message$ = observable<Message>(prompt);
      const refusal$ = observable<Message | undefined>(refusal);
      const answer: Message = { role: 'assistant', content: 'hi', timestamp: '2026-11-29T07:48Z' };
      const row = (next$?: typeof refusal$, after?: Array<Message>) => (
        <SettingsProvider>
          <ChatMessage
            message$={message$}
            nextLogMessage$={next$}
            messagesAfterNextLog$={after && observable<Array<Message> | undefined>(after)}
            conversationId="test-conversation"
          />
        </SettingsProvider>
      );
      const error = () => screen.queryByText(/model account has no credits/);

      const view = render(row());
      expect(error()).not.toBeInTheDocument();
      view.rerender(row(refusal$));
      expect(error()).toBeInTheDocument();
      view.rerender(row(refusal$, [answer]));
      expect(error()).not.toBeInTheDocument();
      view.rerender(row(refusal$));
      expect(error()).toBeInTheDocument();
      // Expanding the step group shows the error row itself, so drop the copy
      view.rerender(row());
      expect(error()).not.toBeInTheDocument();
    });

    it('skips a second failed retry before finding the answer', () => {
      // A retry that fails again appends another `Error:` system message:
      // user, Error(402), Error(402), assistant. The turn was answered.
      const secondRefusal: Message = {
        ...refusal,
        content: 'Error: Payment required — retry also failed.',
      };
      const answer: Message = { role: 'assistant', content: 'hi', timestamp: '2026-11-29T07:49Z' };
      expect(persistedPromptError(prompt, refusal, [secondRefusal, answer])).toBeUndefined();
      // Without an answer, consecutive errors still leave the error standing
      expect(persistedPromptError(prompt, refusal, [secondRefusal])).toBe(
        'Payment required — the model account has no credits left.'
      );
      // A tool result means the turn progressed past the refusal
      const toolResult: Message = { role: 'system', content: 'output', call_id: 'call_1' };
      expect(persistedPromptError(prompt, refusal, [secondRefusal, toolResult])).toBeUndefined();
      // A new user turn means this turn ended unanswered; keep the error
      expect(
        persistedPromptError(prompt, refusal, [secondRefusal, { role: 'user', content: 'again' }])
      ).toBe('Payment required — the model account has no credits left.');
      // A non-error system notice followed by an answer clears the error
      const notice: Message = { role: 'system', content: 'Saved file' };
      expect(
        persistedPromptError(prompt, refusal, [secondRefusal, notice, answer])
      ).toBeUndefined();
    });

    it('prefers the live failure, with Retry, over the persisted copy', () => {
      render(
        <SettingsProvider>
          <ChatMessage
            message$={observable<Message>({
              ...prompt,
              _status: 'failed',
              _error: 'Out of credits',
            })}
            nextMessage$={observable<Message | undefined>(undefined)}
            nextLogMessage$={observable<Message | undefined>(refusal)}
            conversationId="test-conversation"
            onRetry={jest.fn()}
          />
        </SettingsProvider>
      );
      expect(screen.getByText('Out of credits')).toBeInTheDocument();
      expect(screen.queryByText(/model account has no credits/)).not.toBeInTheDocument();
      expect(screen.getByRole('button', { name: /retry/i })).toBeInTheDocument();
    });
  });

  describe('provider credit-limit dumps', () => {
    const previousErrors = Array.from({ length: 5 }, (_, index) => ({
      code: 402,
      message:
        'This request requires more credits, or fewer max_tokens. ' +
        'You requested up to 65536 tokens, but can only afford ' +
        `${9 + index}. To increase, visit https://openrouter.ai/settings/credits`,
    }));
    const creditDump =
      'Error code: 402 - ' +
      JSON.stringify({
        message:
          'This request requires more credits, or fewer max_tokens. ' +
          'You requested up to 65536 tokens, but can only afford 9. ' +
          'To increase, visit https://openrouter.ai/settings/credits',
        code: 402,
        metadata: { provider_name: null, previous_errors: previousErrors },
      });
    const description =
      'Provider credit limit reached. Select another available model or provider, or replenish the provider balance.';
    const systemDump: Message = {
      role: 'system',
      content: `Error: ${creditDump}`,
      timestamp: '2026-11-29T07:47:46Z',
    };

    it.each([
      ['wrapped', systemDump],
      ['raw', { ...systemDump, content: creditDump }],
    ])(
      'shows the compact credit-limit cause inline after reload for a %s error',
      (_kind, persistedError) => {
        render(
          <SettingsProvider>
            <ChatMessage
              message$={observable<Message>({
                role: 'user',
                content: 'say hi',
                timestamp: '2026-11-29T07:47:45Z',
              })}
              nextLogMessage$={observable<Message | undefined>(persistedError)}
              conversationId="test-conversation"
              onRetry={jest.fn()}
            />
          </SettingsProvider>
        );

        expect(screen.getByText(description)).toBeInTheDocument();
        expect(screen.queryByText(/previous_errors/)).not.toBeInTheDocument();
      }
    );

    it('does not flag a prompt for a non-error system message containing credit JSON', () => {
      const prompt: Message = {
        role: 'user',
        content: 'run it',
        timestamp: '2026-11-29T07:47:45Z',
      };
      expect(
        persistedPromptError(prompt, { ...systemDump, content: `Command output:\n${creditDump}` })
      ).toBeUndefined();
      expect(persistedPromptError(prompt, systemDump)).toBe(description);
    });

    it.each<Partial<Message>>([
      { call_id: 'call_1' },
      { metadata: { tool_call: 0 } },
      { metadata: { tool: 'shell' } },
      { metadata: { tool_status: 'failed' } },
    ])('keeps a tool credit dump as plain text with provenance %j', (provenance) => {
      const toolError = { ...systemDump, ...provenance };
      const view = render(
        <SettingsProvider>
          <ChatMessage
            message$={observable<Message>(toolError)}
            conversationId="test-conversation"
          />
        </SettingsProvider>
      );

      expect(screen.queryByText(description)).not.toBeInTheDocument();
      expect(view.container.querySelector('[data-tool-result-row]')).toBeNull();
      // An unpaired row keeps an empty hidden summary (no visible disclosure control).
      const summary = view.container.querySelector('details > summary');
      expect(summary).not.toBeNull();
      expect(summary).toHaveClass('hidden');
      expect(summary).toBeEmptyDOMElement();
      expect(view.container.querySelector('summary:not(.hidden)')).toBeNull();
      expect(view.container).toHaveTextContent(/previous_errors/);
      // Direct tool commands can follow a user row, not just an assistant.
      expect(persistedPromptError({ role: 'user', content: '/shell' }, toolError)).toBeUndefined();
    });

    it('renders a visible saved no-provider error row in words, with the setup button', () => {
      setupWizard$.open.set(false);
      render(
        <SettingsProvider>
          <ChatMessage
            message$={observable<Message>({
              role: 'system',
              content: 'Error: No model specified and no default model set',
            })}
            conversationId="test-conversation"
          />
        </SettingsProvider>
      );

      expect(screen.getByText(NO_PROVIDER_ERROR_DESCRIPTION)).toBeInTheDocument();
      expect(screen.queryByText(/No model specified/)).not.toBeInTheDocument();
      fireEvent.click(screen.getByRole('button', { name: 'Set up provider' }));
      expect(setupWizard$.step.get()).toBe('provider');
    });

    it('renders the persisted credit-limit dump with collapsed technical details', () => {
      const view = render(
        <SettingsProvider>
          <ChatMessage
            message$={observable<Message>(systemDump)}
            conversationId="test-conversation"
          />
        </SettingsProvider>
      );

      expect(screen.getByText(description)).toBeInTheDocument();
      expect(screen.getByText('Technical details')).toBeInTheDocument();
      const details = [...view.container.querySelectorAll('details')].find(
        (el) => el.querySelector(':scope > summary')?.textContent === 'Technical details'
      );
      expect(details).not.toHaveAttribute('open');
      expect(details).toHaveTextContent(/previous_errors/);
      expect(details).toHaveTextContent(/can only afford 9/);
    });
  });
});

describe('tool result rows', () => {
  const toolResult: Message = {
    role: 'system',
    content: 'Ran command: `pwd`\n\n```stdout\n/tmp\n```',
    metadata: { tool: 'shell', tool_call: 0 },
  };

  const row = (resultTool?: string) => {
    const message$ = observable<Message>(toolResult);
    return (
      <SettingsProvider>
        <ChatMessage
          message$={message$}
          conversationId="test-conversation"
          resultTool={resultTool}
          resultSummary="pwd"
          resultLines={1}
        />
      </SettingsProvider>
    );
  };

  it('renders an unpaired result open, with no row summary', () => {
    const view = render(row());
    expect(view.container.querySelector('[data-tool-result-row]')).toBeNull();
    const outer = view.container.querySelector('details')!;
    expect(outer.hasAttribute('open')).toBe(true);
    // No visible disclosure control: the only summary is the empty hidden one that
    // stops Chromium painting its default "Details" label.
    const summaries = [...outer.children].filter((child) => child.tagName === 'SUMMARY');
    expect(summaries).toHaveLength(1);
    expect(
      summaries.every((summary) => summary.classList.contains('hidden') && !summary.textContent)
    ).toBe(true);
    expect(view.container).toHaveTextContent('/tmp');
  });

  it('reports the reader opening a paired result, so a later fold can keep it', () => {
    const onResultOpenChange = jest.fn();
    const view = render(
      <SettingsProvider>
        <ChatMessage
          message$={observable<Message>(toolResult)}
          conversationId="test-conversation"
          resultTool="shell"
          resultSummary="pwd"
          resultLines={1}
          resultOpenKey="c:0:2"
          onResultOpenChange={onResultOpenChange}
        />
      </SettingsProvider>
    );
    const details = view.container.querySelector('details')!;
    expect(details).not.toHaveAttribute('open');
    details.open = true;
    fireEvent(details, new Event('toggle'));
    expect(onResultOpenChange).toHaveBeenCalledWith('c:0:2', true);
  });

  it('keeps the content mounted when pairing arrives after mount', () => {
    // stepRole (and so resultTool) can resolve after the row first renders.
    // Remounting here would rebuild the markdown parser and collapse any
    // block the user had expanded.
    const message$ = observable<Message>(toolResult);
    const view = render(
      <SettingsProvider>
        <ChatMessage
          message$={message$}
          conversationId="test-conversation"
          resultSummary="pwd"
          resultLines={1}
        />
      </SettingsProvider>
    );
    const content = view.container.querySelector('.chat-message');
    expect(content).not.toBeNull();
    view.rerender(
      <SettingsProvider>
        <ChatMessage
          message$={message$}
          conversationId="test-conversation"
          resultTool="shell"
          resultSummary="pwd"
          resultLines={1}
        />
      </SettingsProvider>
    );
    expect(view.container.querySelector('.chat-message')).toBe(content);
    expect(view.container.querySelector('[data-tool-result-row="shell"]')).toHaveTextContent('pwd');
  });
});
