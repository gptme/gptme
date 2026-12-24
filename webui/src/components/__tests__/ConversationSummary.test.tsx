import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { ConversationSummary } from '../ConversationSummary';
import { initConversation } from '@/stores/conversations';
import { rightSidebarVisible$ } from '@/stores/sidebar';
import type { Artifact } from '@/types/artifact';
import type { Message } from '@/types/conversation';

const mockListArtifacts = jest.fn();
const mockOpenArtifactsPanel = jest.fn();

const mockUseArtifactsApi = jest.fn((_serverId?: string) => ({ listArtifacts: mockListArtifacts }));

jest.mock('@/utils/artifactsApi', () => ({
  useArtifactsApi: (serverId?: string) => mockUseArtifactsApi(serverId),
}));

jest.mock('@/stores/sidebar', () => ({
  ...jest.requireActual('@/stores/sidebar'),
  openArtifactsPanel: (...args: unknown[]) => mockOpenArtifactsPanel(...args),
}));

const artifact = (id: string, title: string, createdAt: string): Artifact => ({
  id,
  kind: 'markdown',
  title,
  source: { type: 'workspace', path: title, url: null },
  created_at: createdAt,
  size: 10,
  mime_type: 'text/markdown',
  provenance: { message_index: null, tool: 'save' },
  preview: { type: 'text' },
  actions: [],
  diff: null,
});

describe('ConversationSummary', () => {
  beforeEach(() => jest.clearAllMocks());

  it('does not fetch outputs until opened', () => {
    render(<ConversationSummary conversationId="conv-1" />);
    expect(mockListArtifacts).not.toHaveBeenCalled();
  });

  it('shows the three newest outputs, see all, and opens the selected one', async () => {
    mockListArtifacts.mockResolvedValue([
      artifact('a1', 'oldest.md', '2026-12-01T00:00:00Z'),
      artifact('a4', 'newest.md', '2026-12-04T00:00:00Z'),
      artifact('a2', 'older.md', '2026-12-02T00:00:00Z'),
      artifact('a3', 'middle.md', '2026-12-03T00:00:00Z'),
    ]);
    render(<ConversationSummary conversationId="conv-1" />);
    fireEvent.click(screen.getByRole('button', { name: 'Conversation summary' }));

    await waitFor(() =>
      expect(screen.getAllByTestId('conversation-summary-output')).toHaveLength(3)
    );
    expect(
      screen.getAllByTestId('conversation-summary-output').map((row) => row.textContent)
    ).toEqual(['newest.mdmarkdown', 'middle.mdmarkdown', 'older.mdmarkdown']);
    expect(mockListArtifacts).toHaveBeenCalledWith('conv-1', expect.any(AbortSignal));

    fireEvent.click(screen.getAllByTestId('conversation-summary-output')[1]);
    expect(mockOpenArtifactsPanel).toHaveBeenCalledWith('conv-1', 'a3');
    await waitFor(() => expect(screen.queryByTestId('conversation-summary')).toBeNull());

    fireEvent.click(screen.getByRole('button', { name: 'Conversation summary' }));
    fireEvent.click(await screen.findByRole('button', { name: 'See all 4 outputs' }));
    expect(mockOpenArtifactsPanel).toHaveBeenLastCalledWith('conv-1');
  });

  it('says outputs are unavailable instead of showing a count when the API fails', async () => {
    mockListArtifacts.mockRejectedValue(new Error('boom'));
    render(<ConversationSummary conversationId="conv-1" />);
    fireEvent.click(screen.getByRole('button', { name: 'Conversation summary' }));
    expect(await screen.findByText('Couldn’t load outputs')).toHaveAttribute('title', 'boom');
  });

  it('keeps the refresh failure visible when an earlier load succeeded', async () => {
    mockListArtifacts.mockResolvedValueOnce([artifact('a1', 'first.md', '2026-12-01T00:00:00Z')]);
    render(<ConversationSummary conversationId="conv-1" />);
    const trigger = screen.getByRole('button', { name: 'Conversation summary' });
    fireEvent.click(trigger);
    expect(await screen.findByText('first.md')).toBeTruthy();

    fireEvent.click(trigger);
    await waitFor(() => expect(screen.queryByTestId('conversation-summary')).toBeNull());
    mockListArtifacts.mockRejectedValueOnce(new Error('500'));
    fireEvent.click(trigger);
    expect(await screen.findByText(/Couldn’t refresh outputs/)).toHaveAttribute('title', '500');
  });

  it("never shows another conversation's outputs after a chat switch", async () => {
    mockListArtifacts.mockResolvedValueOnce([artifact('a1', 'chat-a.md', '2026-12-01T00:00:00Z')]);
    const { rerender } = render(<ConversationSummary conversationId="conv-a" />);
    const trigger = screen.getByRole('button', { name: 'Conversation summary' });
    fireEvent.click(trigger);
    expect(await screen.findByText('chat-a.md')).toBeTruthy();
    fireEvent.click(trigger);
    await waitFor(() => expect(screen.queryByTestId('conversation-summary')).toBeNull());

    mockListArtifacts.mockRejectedValueOnce(new Error('down'));
    rerender(<ConversationSummary conversationId="conv-b" />);
    fireEvent.click(trigger);
    expect(await screen.findByText('Couldn’t load outputs')).toBeTruthy();
    expect(screen.queryByText('chat-a.md')).toBeNull();
  });

  it('requests outputs from the server that owns the conversation', async () => {
    mockListArtifacts.mockResolvedValue([]);
    render(<ConversationSummary conversationId="conv-1" serverId="remote-2" />);
    fireEvent.click(screen.getByRole('button', { name: 'Conversation summary' }));
    await screen.findByText('No outputs yet');
    expect(mockUseArtifactsApi).toHaveBeenCalledWith('remote-2');
  });

  describe('tool-declared sources', () => {
    const lookup = (readOnly?: boolean): Message => ({
      role: 'system',
      content: 'raw personal record',
      metadata: {
        sources: [{ provider: 'activitywatch', label: 'Query events', read_only: readOnly }],
      },
    });
    const openWith = async (log: Message[]) => {
      mockListArtifacts.mockResolvedValue([]);
      initConversation('conv-src', { id: 'conv-src', name: 'x', log, branches: {} } as never);
      render(<ConversationSummary conversationId="conv-src" />);
      fireEvent.click(screen.getByRole('button', { name: 'Conversation summary' }));
      return screen.findByTestId('conversation-summary-provider');
    };

    it('expands a provider to its lookups without showing the result', async () => {
      const provider = await openWith([
        { role: 'user', content: 'How was Monday?' },
        lookup(true),
        lookup(true),
      ]);
      expect(provider).toHaveTextContent('activitywatch2 calls');
      expect(provider).toHaveAttribute('aria-expanded', 'false');
      expect(screen.getByTestId('conversation-summary-lookup')).not.toBeVisible();

      fireEvent.click(provider);
      expect(provider).toHaveAttribute('aria-expanded', 'true');
      const row = screen.getByTestId('conversation-summary-lookup');
      expect(row).toBeVisible();
      expect(row).toHaveTextContent('Query events×2Asked in “How was Monday?”');
      expect(screen.getByText('Retrieved, not cited')).toBeTruthy();
      expect(screen.queryByText(/raw personal record/)).toBeNull();

      fireEvent.click(row);
      await waitFor(() => expect(screen.queryByTestId('conversation-summary')).toBeNull());
      expect(rightSidebarVisible$.get()).toBe(true);
    });

    it('does not call it retrieval when a tool never said it was read-only', async () => {
      await openWith([lookup(true), lookup()]);
      expect(screen.getByText('Used, not cited')).toBeTruthy();
    });
  });
});
