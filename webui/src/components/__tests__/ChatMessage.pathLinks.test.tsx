import { act, fireEvent, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { observable } from '@legendapp/state';
import { ChatMessage } from '../ChatMessage';
import { SettingsProvider } from '@/contexts/SettingsContext';
import { workspaceNavigateTo$ } from '@/stores/workspaceExplorer';
import { rightSidebarActiveTab$, rightSidebarVisible$ } from '@/stores/sidebar';
import type { Message, StreamingMessage } from '@/types/conversation';

const mockListWorkspace = jest.fn();
const mockWorkspaceApi = jest.fn((_serverId?: string) => ({ listWorkspace: mockListWorkspace }));
jest.mock('@/utils/workspaceApi', () => ({
  useWorkspaceApi: (serverId?: string) => mockWorkspaceApi(serverId),
}));

const mockClient = {
  baseUrl: 'http://localhost:5700',
  userInfo$: observable(null),
  getChatConfig: jest.fn().mockResolvedValue({
    chat: { workspace: '~/ws' },
    workspace_path: '/home/me/ws',
  }),
};
jest.mock('@/contexts/ApiContext', () => ({
  useApi: () => ({
    connectionConfig: { baseUrl: 'http://localhost:5700' },
    api: mockClient,
    getClient: () => mockClient,
  }),
}));

const settle = () => act(async () => new Promise((resolve) => setTimeout(resolve, 20)));

function renderMessage(message: Message | StreamingMessage, host = true) {
  const message$ = observable<Message | StreamingMessage>(message);
  render(
    <SettingsProvider>
      <div data-tool-panel-host={host ? '' : undefined}>
        <ChatMessage message$={message$} conversationId="conv-1" serverId="server-2" />
      </div>
    </SettingsProvider>
  );
  return message$;
}

describe('ChatMessage workspace path links', () => {
  beforeEach(() => {
    mockListWorkspace.mockReset().mockResolvedValue([{ name: 'report.md', type: 'file' }]);
    workspaceNavigateTo$.set(null);
    rightSidebarVisible$.set(false);
    rightSidebarActiveTab$.set('settings');
  });

  it('opens a verified path in the side panel, on the server of the conversation', async () => {
    renderMessage({ role: 'assistant', content: 'I wrote `/home/me/ws/out/report.md`.' });
    fireEvent.click(await screen.findByRole('link', { name: '/home/me/ws/out/report.md' }));
    expect(mockWorkspaceApi).toHaveBeenCalledWith('server-2');
    expect(mockListWorkspace).toHaveBeenCalledWith('conv-1', 'out', true);
    expect(workspaceNavigateTo$.get()).toEqual({
      path: 'out',
      root: 'workspace',
      selectName: 'report.md',
      source: { conversationId: 'conv-1', serverId: 'server-2' },
    });
    expect(rightSidebarVisible$.get()).toBe(true);
    expect(rightSidebarActiveTab$.get()).toBe('workspace');
  });

  it('opens a markdown link to a file in the side panel', async () => {
    renderMessage({ role: 'assistant', content: 'Saved. [Download the table](report.md).' });
    await settle();
    const link = screen.getByRole('link', { name: 'Download the table' });
    expect(link).not.toHaveAttribute('href');
    fireEvent.click(link);
    expect(workspaceNavigateTo$.get()).toMatchObject({ path: '', selectName: 'report.md' });
    expect(rightSidebarVisible$.get()).toBe(true);
  });

  it('waits for a streaming message to finish', async () => {
    const message$ = renderMessage({
      role: 'assistant',
      content: 'I wrote `report',
      isComplete: false,
    } as StreamingMessage);
    act(() => message$.content.set('I wrote `report.md`.'));
    await settle();
    expect(mockListWorkspace).not.toHaveBeenCalled();
    act(() => (message$ as ReturnType<typeof observable<StreamingMessage>>).isComplete.set(true));
    expect(await screen.findByRole('link', { name: 'report.md' })).toBeInTheDocument();
    expect(mockListWorkspace).toHaveBeenCalledTimes(1);
  });

  it('links again after the content is replaced', async () => {
    const message$ = renderMessage({ role: 'assistant', content: 'See `report.md`.' });
    await screen.findByRole('link', { name: 'report.md' });
    act(() => message$.content.set('Now `./report.md`.'));
    expect(await screen.findByRole('link', { name: './report.md' })).toBeInTheDocument();
  });

  it('retries a directory listing that failed once when the same content is relinked', async () => {
    mockListWorkspace.mockReset().mockRejectedValueOnce(new Error('503'));
    mockListWorkspace.mockResolvedValue([{ name: 'report.md', type: 'file' }]);
    const message$ = observable<Message | StreamingMessage>({
      role: 'assistant',
      content: 'See `out/report.md`.',
    });
    const ui = (callIds: string) => (
      <SettingsProvider>
        <div data-tool-panel-host="">
          <ChatMessage
            message$={message$}
            conversationId="conv-1"
            serverId="server-2"
            knownCallIdsKey={callIds}
          />
        </div>
      </SettingsProvider>
    );
    const { rerender } = render(ui('[]'));
    await settle();
    expect(screen.queryByRole('link')).not.toBeInTheDocument();
    // A later tool result rebuilds the DOM from the same message content.
    rerender(ui('["call-1"]'));
    expect(await screen.findByRole('link', { name: 'out/report.md' })).toBeInTheDocument();
    expect(mockListWorkspace).toHaveBeenCalledTimes(2);
  });

  it('retries a workspace lookup that failed once when the same content is relinked', async () => {
    mockListWorkspace.mockReset().mockResolvedValue([{ name: 'report.md', type: 'file' }]);
    const message$ = observable<Message | StreamingMessage>({
      role: 'assistant',
      content: 'See `/home/me/ws/out/report.md`.',
    });
    const ui = (callIds: string) => (
      <SettingsProvider>
        <div data-tool-panel-host="">
          <ChatMessage
            message$={message$}
            conversationId="conv-1"
            serverId="server-2"
            knownCallIdsKey={callIds}
          />
        </div>
      </SettingsProvider>
    );
    mockClient.getChatConfig.mockClear().mockRejectedValueOnce(new Error('503'));
    const { rerender } = render(ui('[]'));
    await settle();
    expect(screen.queryByRole('link')).not.toBeInTheDocument();
    // A later tool result rebuilds the DOM from the same message content.
    rerender(ui('["call-1"]'));
    expect(
      await screen.findByRole('link', { name: '/home/me/ws/out/report.md' })
    ).toBeInTheDocument();
    expect(mockClient.getChatConfig).toHaveBeenCalledTimes(2);
  });

  it.each([
    ['a user message', 'user', true],
    ['a layout without a side panel', 'assistant', false],
  ] as const)('does nothing for %s', async (_name, role, host) => {
    renderMessage({ role, content: 'See `report.md`.' }, host);
    await settle();
    expect(mockListWorkspace).not.toHaveBeenCalled();
    expect(screen.queryByRole('link')).not.toBeInTheDocument();
  });
});
