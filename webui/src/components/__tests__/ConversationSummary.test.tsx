import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { ConversationSummary } from '../ConversationSummary';
import type { Artifact } from '@/types/artifact';

const mockListArtifacts = jest.fn();
const mockOpenArtifactsPanel = jest.fn();

jest.mock('@/utils/artifactsApi', () => ({
  useArtifactsApi: () => ({ listArtifacts: mockListArtifacts }),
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
});
