import '@testing-library/jest-dom';
import userEvent from '@testing-library/user-event';
import { fireEvent, render, screen } from '@testing-library/react';
import { ExternalSessionDetail, externalSessionSource } from '../ExternalSessionDetail';

const mockUseQuery = jest.fn();
const mockMutate = jest.fn();
const mockUseMutation = jest.fn();
let mockAuthHeader: string | null = null;

jest.mock('@tanstack/react-query', () => ({
  useQuery: (...args: unknown[]) => mockUseQuery(...args),
  useMutation: (...args: unknown[]) => mockUseMutation(...args),
}));

jest.mock('@legendapp/state/react', () => ({
  use$: jest.fn(() => true),
}));

jest.mock('@/contexts/ApiContext', () => ({
  useApi: () => ({
    api: {
      isConnected$: {},
      baseUrl: 'http://server',
      authHeader: mockAuthHeader,
      getExternalSession: jest.fn(),
      steerExternalSession: jest.fn(),
    },
  }),
}));

const baseTranscript: { messages: { role: string; content: string }[]; capabilities: string[] } = {
  messages: [
    { role: 'user', content: 'do the thing' },
    { role: 'assistant', content: 'doing it' },
  ],
  capabilities: [],
};

function setupQueryAndMutation(
  transcriptOverrides: Partial<typeof baseTranscript> = {},
  mutationOverrides: object = {}
) {
  mockUseQuery.mockReturnValue({
    data: { transcript: { ...baseTranscript, ...transcriptOverrides } },
    isLoading: false,
    error: null,
  });
  mockUseMutation.mockReturnValue({
    mutate: mockMutate,
    isPending: false,
    isError: false,
    isSuccess: false,
    error: null,
    ...mutationOverrides,
  });
}

describe('ExternalSessionDetail', () => {
  beforeEach(() => {
    mockMutate.mockReset();
  });

  it('clears inline steering drafts when credentials change for the same opaque ID', async () => {
    setupQueryAndMutation({ capabilities: ['steer_inject'] });
    const user = userEvent.setup();
    const view = render(<ExternalSessionDetail sessionId="same-opaque-id" />);
    await user.type(screen.getByLabelText('Steer message'), 'private account A draft');
    mockAuthHeader = 'Bearer account-b';
    view.rerender(<ExternalSessionDetail sessionId="same-opaque-id" />);
    expect(screen.getByLabelText('Steer message')).toHaveValue('');
    mockAuthHeader = null;
  });

  it('renders transcript messages', () => {
    setupQueryAndMutation();
    render(<ExternalSessionDetail sessionId="abc123" />);
    expect(screen.getByText('do the thing')).toBeInTheDocument();
    expect(screen.getByText('doing it')).toBeInTheDocument();
  });

  it('does not show steer input when steer_inject is absent from capabilities', () => {
    setupQueryAndMutation({ capabilities: [] });
    render(<ExternalSessionDetail sessionId="abc123" />);
    expect(screen.queryByLabelText('Steer message')).not.toBeInTheDocument();
  });

  it('shows steer input when steer_inject is in capabilities', () => {
    setupQueryAndMutation({ capabilities: ['steer_inject'] });
    render(<ExternalSessionDetail sessionId="abc123" />);
    expect(screen.getByLabelText('Steer message')).toBeInTheDocument();
    expect(screen.getByLabelText('Send steer message')).toBeInTheDocument();
  });

  it('calls steer mutation when send button is clicked', async () => {
    setupQueryAndMutation({ capabilities: ['steer_inject'] });
    const user = userEvent.setup();
    render(<ExternalSessionDetail sessionId="abc123" />);
    const textarea = screen.getByLabelText('Steer message');
    await user.type(textarea, 'hello session');
    await user.click(screen.getByLabelText('Send steer message'));
    expect(mockMutate).toHaveBeenCalledWith('hello session');
  });

  it('calls steer mutation on Enter key without shift', async () => {
    setupQueryAndMutation({ capabilities: ['steer_inject'] });
    const user = userEvent.setup();
    render(<ExternalSessionDetail sessionId="abc123" />);
    const textarea = screen.getByLabelText('Steer message');
    await user.type(textarea, 'shortcut send');
    await user.keyboard('{Enter}');
    expect(mockMutate).toHaveBeenCalledWith('shortcut send');
  });

  it('does not steer on the Enter that accepts an IME candidate', () => {
    setupQueryAndMutation({ capabilities: ['steer_inject'] });
    render(<ExternalSessionDetail sessionId="abc123" />);
    const textarea = screen.getByLabelText('Steer message');
    fireEvent.change(textarea, { target: { value: 'こんにちは' } });

    fireEvent.keyDown(textarea, { key: 'Enter', isComposing: true });
    fireEvent.keyDown(textarea, { key: 'Enter', keyCode: 229 }); // WebKit
    expect(mockMutate).not.toHaveBeenCalled();

    fireEvent.keyDown(textarea, { key: 'Enter', keyCode: 13 });
    expect(mockMutate).toHaveBeenCalledWith('こんにちは');
  });

  it('disables send button when message is empty', () => {
    setupQueryAndMutation({ capabilities: ['steer_inject'] });
    render(<ExternalSessionDetail sessionId="abc123" />);
    expect(screen.getByLabelText('Send steer message')).toBeDisabled();
  });

  it('disables send button while mutation is pending', () => {
    setupQueryAndMutation({ capabilities: ['steer_inject'] }, { isPending: true });
    render(<ExternalSessionDetail sessionId="abc123" />);
    expect(screen.getByLabelText('Send steer message')).toBeDisabled();
  });

  it('shows error message when steer mutation fails', () => {
    setupQueryAndMutation(
      { capabilities: ['steer_inject'] },
      { isError: true, error: new Error('steer failed') }
    );
    render(<ExternalSessionDetail sessionId="abc123" />);
    expect(screen.getByText('steer failed')).toBeInTheDocument();
  });

  it('shows success message after steer', () => {
    setupQueryAndMutation({ capabilities: ['steer_inject'] }, { isSuccess: true });
    render(<ExternalSessionDetail sessionId="abc123" />);
    expect(screen.getByText('Message injected.')).toBeInTheDocument();
  });

  it('shows loading state while fetching', () => {
    mockUseQuery.mockReturnValue({ data: undefined, isLoading: true, error: null });
    mockUseMutation.mockReturnValue({
      mutate: mockMutate,
      isPending: false,
      isError: false,
      isSuccess: false,
      error: null,
    });
    render(<ExternalSessionDetail sessionId="abc123" />);
    expect(screen.getByText('Loading session…')).toBeInTheDocument();
  });

  it('shows error state when fetch fails', () => {
    mockUseQuery.mockReturnValue({
      data: undefined,
      isLoading: false,
      error: new Error('not found'),
    });
    mockUseMutation.mockReturnValue({
      mutate: mockMutate,
      isPending: false,
      isError: false,
      isSuccess: false,
      error: null,
    });
    render(<ExternalSessionDetail sessionId="abc123" />);
    expect(screen.getByText('Failed to load session details')).toBeInTheDocument();
  });
});

describe('externalSessionSource', () => {
  it('uses the transcript source harness and full source session id', () => {
    expect(
      externalSessionSource({
        id: 'opaque-catalog-id',
        transcript: { harness: 'claude-code', session_id: 'abc-123', session_name: 'Fix it' },
      })
    ).toEqual({ harness: 'claude-code', sessionId: 'abc-123', title: 'Fix it' });
  });

  it('omits an empty or missing title', () => {
    expect(
      externalSessionSource({
        id: 'x',
        transcript: { harness: 'codex', session_id: 'r1', session_name: null },
      })
    ).toEqual({ harness: 'codex', sessionId: 'r1' });
  });

  it.each([
    [undefined],
    [{ id: 'x', transcript: {} }],
    [{ id: 'x', transcript: { harness: 'codex' } }],
    [{ id: 'x', transcript: { session_id: 'r1' } }],
    [{ id: 'x', transcript: { harness: '', session_id: 'r1' } }],
    [{ id: 'x', transcript: { harness: 'codex', session_id: 42 } }],
  ])('returns null without a complete source identity (%p)', (detail) => {
    expect(externalSessionSource(detail)).toBeNull();
  });
});

describe('useExternalSessionDetail cache key', () => {
  it('scopes the detail query by server as well as session id', () => {
    setupQueryAndMutation();
    const { use$ } = jest.requireMock('@legendapp/state/react') as { use$: jest.Mock };
    const { serverRegistry$ } = jest.requireActual('@/stores/servers') as {
      serverRegistry$: { activeServerId: unknown };
    };
    let serverId = 'server-a';
    use$.mockImplementation((obs: unknown) =>
      obs === serverRegistry$.activeServerId ? serverId : true
    );
    const { rerender } = render(<ExternalSessionDetail sessionId="opaque-1" />);
    expect(mockUseQuery.mock.calls.at(-1)?.[0].queryKey).toEqual([
      'external-session-detail',
      'server-a',
      'opaque-1',
      undefined,
      'http://server',
      'anon',
    ]);
    serverId = 'server-b';
    rerender(<ExternalSessionDetail sessionId="opaque-1" />);
    expect(mockUseQuery.mock.calls.at(-1)?.[0].queryKey).toEqual([
      'external-session-detail',
      'server-b',
      'opaque-1',
      undefined,
      'http://server',
      'anon',
    ]);
    use$.mockReturnValue(true);
  });
});
