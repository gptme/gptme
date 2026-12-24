import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { act } from 'react';
import { ConversationTitleBar } from '../ConversationTitleBar';
import { setMenuBarTitleSlot } from '@/stores/menuBarTitleSlot';
import { conversations$, updateConversation, updateConversationName } from '@/stores/conversations';
import type { ConversationSummary } from '@/types/conversation';

const mockGetChatConfig = jest.fn();
const mockUpdateChatConfig = jest.fn();
const mockFork = jest.fn();
const mockApi = {
  baseUrl: 'http://primary',
  getChatConfig: (...a: unknown[]) => mockGetChatConfig(...a),
  updateChatConfig: (...a: unknown[]) => mockUpdateChatConfig(...a),
  forkConversation: (...a: unknown[]) => mockFork(...a),
};
const mockToggleStar = jest.fn();
const mockNavigate = jest.fn();
const mockInvalidate = jest.fn();
let mockOwner: typeof mockApi | null = mockApi;

jest.mock('@/contexts/ApiContext', () => ({ useApi: () => ({ api: mockApi }) }));
jest.mock('@/stores/serverClients', () => ({ getClientForServer: () => mockOwner }));
jest.mock('@/hooks/useConversationMetadata', () => ({
  useConversationMetadata: () => ({ toggleStar: mockToggleStar }),
}));
jest.mock('@tanstack/react-query', () => ({
  useQueryClient: () => ({ invalidateQueries: mockInvalidate }),
}));
jest.mock('react-router-dom', () => ({ useNavigate: () => mockNavigate }));
jest.mock('@/components/DeleteConversationConfirmationDialog', () => ({
  DeleteConversationConfirmationDialog: ({ open }: { open: boolean }) =>
    open ? <div data-testid="delete-dialog" /> : null,
}));
jest.mock('sonner', () => ({ toast: { success: jest.fn(), error: jest.fn() } }));

const conv = (over: Partial<ConversationSummary> = {}): ConversationSummary =>
  ({
    id: '2026-12-17-chat',
    name: 'Planning chat',
    modified: 0,
    messages: 3,
    ...over,
  }) as ConversationSummary;

const openMenu = async (user: ReturnType<typeof userEvent.setup>) =>
  user.click(screen.getByRole('button', { name: /^Conversation actions for / }));

describe('ConversationTitleBar', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mockOwner = mockApi;
  });

  it('shows the conversation name as the menu trigger', () => {
    render(<ConversationTitleBar conversation={conv()} onOpenInSplitView={jest.fn()} />);
    expect(screen.getByTestId('conversation-title-bar-name')).toHaveTextContent('Planning chat');
  });

  it('shows the name the server gives a new conversation without a reload', () => {
    const id = '2026-12-17-dancing-sad-rat';
    conversations$.set(new Map());
    updateConversation(id, { data: { name: 'Dancing Sad Rat', log: [] } } as never);
    render(<ConversationTitleBar conversation={conv({ id })} onOpenInSplitView={jest.fn()} />);
    act(() => updateConversationName(id, 'Simple Sum Question'));
    expect(screen.getByTestId('conversation-title-bar-name')).toHaveTextContent(
      'Simple Sum Question'
    );
  });

  it('groups session actions with delete last and marked destructive', async () => {
    const user = userEvent.setup();
    render(<ConversationTitleBar conversation={conv()} onOpenInSplitView={jest.fn()} />);
    await openMenu(user);
    const items = screen.getAllByRole('menuitem').map((i) => i.textContent?.trim());
    expect(items).toEqual(['Rename', 'Star', 'Fork', 'Copy link', 'Open in split view', 'Delete']);
    expect(screen.getByRole('menuitem', { name: 'Delete' })).toHaveClass('text-destructive');
    await user.click(screen.getByRole('menuitem', { name: 'Delete' }));
    expect(screen.getByTestId('delete-dialog')).toBeInTheDocument();
  });

  it('hides mutating actions for read-only conversations', async () => {
    const user = userEvent.setup();
    const onSplit = jest.fn();
    render(
      <ConversationTitleBar conversation={conv({ readonly: true })} onOpenInSplitView={onSplit} />
    );
    await openMenu(user);
    expect(screen.getAllByRole('menuitem').map((i) => i.textContent?.trim())).toEqual([
      'Copy link',
      'Open in split view',
    ]);
    await user.click(screen.getByRole('menuitem', { name: 'Open in split view' }));
    expect(onSplit).toHaveBeenCalled();
  });

  it('renames inline through the owning server', async () => {
    const user = userEvent.setup();
    mockGetChatConfig.mockResolvedValue({ chat: { name: 'Planning chat', model: 'm' } });
    mockUpdateChatConfig.mockResolvedValue(undefined);
    render(<ConversationTitleBar conversation={conv()} onOpenInSplitView={jest.fn()} />);
    await openMenu(user);
    await user.click(screen.getByRole('menuitem', { name: 'Rename' }));
    const input = await screen.findByRole('textbox', { name: 'Conversation name' });
    await user.clear(input);
    await user.type(input, 'Roadmap{Enter}');
    await waitFor(() =>
      expect(mockUpdateChatConfig).toHaveBeenCalledWith('2026-12-17-chat', {
        chat: { name: 'Roadmap', model: 'm' },
      })
    );
    expect(mockUpdateChatConfig).toHaveBeenCalledTimes(1);
  });

  it('does not submit on an Enter that accepts an IME candidate', async () => {
    const user = userEvent.setup();
    render(<ConversationTitleBar conversation={conv()} onOpenInSplitView={jest.fn()} />);
    await openMenu(user);
    await user.click(screen.getByRole('menuitem', { name: 'Rename' }));
    const input = await screen.findByRole('textbox', { name: 'Conversation name' });
    fireEvent.change(input, { target: { value: 'ロードマップ' } });
    fireEvent.keyDown(input, { key: 'Enter', isComposing: true });
    expect(input).toBeInTheDocument();
    expect(mockGetChatConfig).not.toHaveBeenCalled();
  });

  it('does not submit on the WebKit IME commit Enter (isComposing false, keyCode 229)', async () => {
    const user = userEvent.setup();
    render(<ConversationTitleBar conversation={conv()} onOpenInSplitView={jest.fn()} />);
    await openMenu(user);
    await user.click(screen.getByRole('menuitem', { name: 'Rename' }));
    const input = await screen.findByRole('textbox', { name: 'Conversation name' });
    fireEvent.change(input, { target: { value: 'ロードマップ' } });
    // WebKit dispatches the Enter that commits an IME candidate after
    // compositionend, so isComposing is already false.
    const event = new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true });
    Object.defineProperty(event, 'keyCode', { get: () => 229 });
    fireEvent(input, event);
    expect(input).toBeInTheDocument();
    expect(mockGetChatConfig).not.toHaveBeenCalled();
    expect(mockUpdateChatConfig).not.toHaveBeenCalled();
  });

  it('shows the new name of an open chat on a secondary server', async () => {
    const user = userEvent.setup();
    const secondary = { ...mockApi, baseUrl: 'http://secondary' };
    mockOwner = secondary;
    mockGetChatConfig.mockResolvedValue({ chat: { name: 'Planning chat', model: 'm' } });
    mockUpdateChatConfig.mockResolvedValue(undefined);
    updateConversation('2026-12-17-chat', {
      serverId: 'secondary',
      data: {
        id: '2026-12-17-chat',
        name: 'Planning chat',
        log: [],
        logfile: '2026-12-17-chat',
        branches: {},
        workspace: '.',
      },
    });
    render(
      <ConversationTitleBar
        conversation={conv({ serverId: 'secondary' })}
        onOpenInSplitView={jest.fn()}
      />
    );
    await openMenu(user);
    await user.click(screen.getByRole('menuitem', { name: 'Rename' }));
    const input = await screen.findByRole('textbox', { name: 'Conversation name' });
    await user.clear(input);
    await user.type(input, 'Roadmap{Enter}');
    await waitFor(() =>
      expect(conversations$.get('2026-12-17-chat')?.data.name.peek()).toBe('Roadmap')
    );
  });

  it('Escape cancels a rename without saving', async () => {
    const user = userEvent.setup();
    render(<ConversationTitleBar conversation={conv()} onOpenInSplitView={jest.fn()} />);
    await openMenu(user);
    await user.click(screen.getByRole('menuitem', { name: 'Rename' }));
    const input = await screen.findByRole('textbox', { name: 'Conversation name' });
    await user.type(input, 'x{Escape}');
    expect(mockGetChatConfig).not.toHaveBeenCalled();
    expect(screen.getByTestId('conversation-title-bar-name')).toHaveTextContent('Planning chat');
  });

  it('does not rename on the active server when the owner is gone', async () => {
    const user = userEvent.setup();
    mockOwner = null;
    render(
      <ConversationTitleBar
        conversation={conv({ serverId: 'gone' })}
        onOpenInSplitView={jest.fn()}
      />
    );
    await openMenu(user);
    await user.click(screen.getByRole('menuitem', { name: 'Rename' }));
    const input = await screen.findByRole('textbox', { name: 'Conversation name' });
    await user.type(input, '2{Enter}');
    expect(mockGetChatConfig).not.toHaveBeenCalled();
    expect(mockUpdateChatConfig).not.toHaveBeenCalled();
  });

  it('reports a fork whose owning server is gone instead of doing nothing', async () => {
    const user = userEvent.setup();
    const { toast } = jest.requireMock('sonner') as { toast: { error: jest.Mock } };
    mockOwner = null;
    render(
      <ConversationTitleBar
        conversation={conv({ serverId: 'gone' })}
        onOpenInSplitView={jest.fn()}
      />
    );
    await openMenu(user);
    await user.click(screen.getByRole('menuitem', { name: 'Fork' }));
    expect(mockFork).not.toHaveBeenCalled();
    expect(toast.error).toHaveBeenCalledWith(
      'Failed to fork conversation: owning server is no longer available'
    );
  });

  it('toggles the star through the metadata API', async () => {
    const user = userEvent.setup();
    mockToggleStar.mockResolvedValue(true);
    render(<ConversationTitleBar conversation={conv()} onOpenInSplitView={jest.fn()} />);
    await openMenu(user);
    await user.click(screen.getByRole('menuitem', { name: 'Star' }));
    expect(mockToggleStar).toHaveBeenCalledWith('2026-12-17-chat', false, undefined);
    await openMenu(user);
    expect(screen.getByRole('menuitem', { name: 'Unstar' })).toBeInTheDocument();
  });

  it('renders into the top bar slot when one is registered, and falls back without it', () => {
    const slot = document.createElement('div');
    document.body.appendChild(slot);
    act(() => setMenuBarTitleSlot(slot));
    const { container } = render(
      <ConversationTitleBar conversation={conv()} onOpenInSplitView={jest.fn()} />
    );
    expect(slot).toContainElement(screen.getByTestId('conversation-title-bar-name'));
    expect(container).not.toContainElement(screen.getByTestId('conversation-title-bar-name'));
    act(() => setMenuBarTitleSlot(null));
    expect(container).toContainElement(screen.getByTestId('conversation-title-bar-name'));
    slot.remove();
  });
  it('forks at the absolute index of the last message, not the window length', async () => {
    const user = userEvent.setup();
    // A windowed load: 50 messages loaded, starting at absolute index 150.
    updateConversation('2026-12-17-chat', {
      logOffset: 150,
      currentBranch: 'feat/branch-x',
      data: {
        id: '2026-12-17-chat',
        name: 'Planning chat',
        log: Array.from({ length: 50 }, (_, i) => ({ role: 'user' as const, content: `m${i}` })),
        logfile: '2026-12-17-chat',
        branches: {},
        workspace: '.',
      },
    });
    mockFork.mockResolvedValue('2026-12-17-chat-fork');
    render(<ConversationTitleBar conversation={conv()} onOpenInSplitView={jest.fn()} />);
    await openMenu(user);
    await user.click(screen.getByRole('menuitem', { name: 'Fork' }));
    await waitFor(() =>
      expect(mockFork).toHaveBeenCalledWith('2026-12-17-chat', 199, 'feat/branch-x')
    );
  });

  it('opens the fork on the server that created it, even if the page moved', async () => {
    const user = userEvent.setup();
    updateConversation('2026-12-17-chat', {
      logOffset: 0,
      currentBranch: 'main',
      data: {
        id: '2026-12-17-chat',
        name: 'Planning chat',
        log: [{ role: 'user' as const, content: 'hi' }],
        logfile: '2026-12-17-chat',
        branches: {},
        workspace: '.',
      },
    });
    mockFork.mockImplementation(async () => {
      // The user switched to another server's chat while the fork was pending.
      window.history.pushState({}, '', '/chat/other?server=other&split=a,b');
      return 'forked-chat';
    });
    render(
      <ConversationTitleBar
        conversation={conv({ serverId: 'secondary' })}
        onOpenInSplitView={jest.fn()}
      />
    );
    await openMenu(user);
    await user.click(screen.getByRole('menuitem', { name: 'Fork' }));
    await waitFor(() => expect(mockNavigate).toHaveBeenCalled());
    const target = String(mockNavigate.mock.calls[0][0]);
    expect(target).toContain('forked-chat');
    expect(target).toContain('server=secondary');
    expect(target).not.toContain('split=');
    window.history.pushState({}, '', '/');
  });
});
