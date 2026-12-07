import '@testing-library/jest-dom';
import userEvent from '@testing-library/user-event';
import { render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { ExternalSessionsView } from '../ExternalSessionsView';

const renderInRouter = (initialEntry = '/external-sessions') =>
  render(
    <MemoryRouter initialEntries={[initialEntry]}>
      <ExternalSessionsView />
    </MemoryRouter>
  );

const mockUseQuery = jest.fn();

jest.mock('@tanstack/react-query', () => ({
  useQuery: (...args: unknown[]) => mockUseQuery(...args),
  useMutation: jest.fn(() => ({
    mutate: jest.fn(),
    isPending: false,
    isError: false,
    isSuccess: false,
    error: null,
  })),
}));

jest.mock('@legendapp/state/react', () => ({
  use$: jest.fn(() => true),
}));

jest.mock('@/contexts/ApiContext', () => ({
  useApi: () => ({
    api: {
      isConnected$: {},
      getExternalSessions: jest.fn(),
      getExternalSession: jest.fn(),
    },
  }),
}));

const mockSettings: { windowTitleMode?: string } = {};
jest.mock('@/contexts/SettingsContext', () => ({
  useSettings: () => ({ settings: mockSettings }),
}));

// A stand-in for the active-server observable, so use$ can answer it separately.
jest.mock('@/stores/servers', () => ({
  ...jest.requireActual('@/stores/servers'),
  serverRegistry$: { activeServerId: { activeServerObservable: true } },
}));

describe('ExternalSessionsView', () => {
  beforeEach(() => {
    const { use$ } = jest.requireMock('@legendapp/state/react') as { use$: jest.Mock };
    use$.mockReturnValue(true);
    mockUseQuery.mockReset();
    mockUseQuery.mockImplementation(({ queryKey }: { queryKey: unknown[] }) => {
      if (queryKey[0] === 'external-sessions') {
        return {
          data: [
            {
              id: 'session-1',
              session_id: 'session-1',
              harness: 'codex',
              session_name: 'Imported session',
              project: 'bob',
              model: 'gpt-5.4',
              started_at: '2026-05-31T12:00:00Z',
              last_activity: '2026-05-31T12:05:00Z',
              capabilities: ['shell'],
              trajectory_path: '/tmp/trajectory.jsonl',
            },
          ],
          isLoading: false,
          error: null,
        };
      }

      return {
        data: { transcript: { hello: 'world' } },
        isLoading: false,
        error: null,
      };
    });
  });

  it('asks for a server connection instead of reporting no sessions while disconnected', () => {
    const { use$ } = jest.requireMock('@legendapp/state/react') as { use$: jest.Mock };
    use$.mockReturnValueOnce(false);
    mockUseQuery.mockImplementation(() => ({ data: undefined, isLoading: false, error: null }));

    renderInRouter();

    expect(
      screen.getByText('Connect to a gptme server to view external sessions.')
    ).toBeInTheDocument();
    expect(screen.queryByText('No external sessions found')).not.toBeInTheDocument();
  });

  it('hides cached sessions and an open detail panel while disconnected', () => {
    const { use$ } = jest.requireMock('@legendapp/state/react') as { use$: jest.Mock };
    use$.mockReturnValueOnce(false);
    renderInRouter('/external-sessions?selected=session-1');

    expect(
      screen.getByText('Connect to a gptme server to view external sessions.')
    ).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Imported session/i })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Close session details' })).not.toBeInTheDocument();
    expect(screen.queryByText(/session · last 30 days/)).not.toBeInTheDocument();
  });

  it('preserves an unsent steer draft across disconnect and reconnect without exposing it offline', async () => {
    const { use$ } = jest.requireMock('@legendapp/state/react') as { use$: jest.Mock };
    const catalogQuery = mockUseQuery.getMockImplementation()!;
    mockUseQuery.mockImplementation((options: { queryKey: unknown[] }) =>
      options.queryKey[0] === 'external-sessions'
        ? catalogQuery(options)
        : {
            data: { transcript: { messages: [], capabilities: ['steer_inject'] } },
            isLoading: false,
            error: null,
          }
    );
    const user = userEvent.setup();
    const view = () => (
      <MemoryRouter initialEntries={['/external-sessions?selected=session-1']}>
        <ExternalSessionsView />
      </MemoryRouter>
    );
    const { rerender } = render(view());
    await user.type(screen.getByRole('textbox', { name: 'Steer message' }), 'Keep this draft');

    use$.mockReturnValue(false);
    rerender(view());
    expect(
      screen.getByText('Connect to a gptme server to view external sessions.')
    ).toBeInTheDocument();
    expect(screen.queryByRole('textbox', { name: 'Steer message' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Send steer message' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Close session details' })).not.toBeInTheDocument();

    use$.mockReturnValue(true);
    rerender(view());
    expect(screen.getByRole('textbox', { name: 'Steer message' })).toHaveValue('Keep this draft');
  });

  it('shows the connect prompt instead of a cached error while disconnected', () => {
    const { use$ } = jest.requireMock('@legendapp/state/react') as { use$: jest.Mock };
    use$.mockReturnValueOnce(false);
    mockUseQuery.mockImplementation(() => ({
      data: undefined,
      isLoading: false,
      error: new Error('Server unavailable'),
    }));
    renderInRouter();

    expect(
      screen.getByText('Connect to a gptme server to view external sessions.')
    ).toBeInTheDocument();
    expect(screen.queryByText('Failed to load sessions')).not.toBeInTheDocument();
  });

  it('labels the search field and detail close button', async () => {
    const user = userEvent.setup();
    renderInRouter();

    expect(screen.getByRole('textbox', { name: 'Search external sessions' })).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: /Imported session/i }));

    expect(screen.getByRole('button', { name: 'Close session details' })).toBeInTheDocument();
  });

  it('pre-selects a session when ?selected param is present in URL', async () => {
    renderInRouter('/external-sessions?selected=session-1');

    // Detail panel should open immediately without a click
    expect(
      await screen.findByRole('button', { name: 'Close session details' })
    ).toBeInTheDocument();
  });

  it('renders normalized transcript messages with a collapsed system prelude', async () => {
    mockUseQuery.mockImplementation(({ queryKey }: { queryKey: unknown[] }) => {
      if (queryKey[0] === 'external-sessions') {
        return {
          data: [
            {
              id: 'session-1',
              session_id: 'session-1',
              harness: 'codex',
              session_name: 'Imported session',
              project: 'bob',
              model: 'gpt-5.4',
              started_at: '2026-05-31T12:00:00Z',
              last_activity: '2026-05-31T12:05:00Z',
              capabilities: ['shell'],
              trajectory_path: '/tmp/trajectory.jsonl',
            },
          ],
          isLoading: false,
          error: null,
        };
      }

      return {
        data: {
          transcript: {
            messages: [
              { role: 'system', content: 'system prompt' },
              { role: 'user', content: 'do the thing' },
              {
                role: 'assistant',
                content: 'running it',
                tool_name: 'shell',
                tool_input: { command: 'ls' },
              },
              { role: 'tool_result', content: '', tool_result: 'boom', is_error: true },
            ],
          },
        },
        isLoading: false,
        error: null,
      };
    });

    const user = userEvent.setup();
    renderInRouter();
    await user.click(screen.getByRole('button', { name: /Imported session/i }));

    expect(screen.getByRole('button', { name: /Show 1 system message/i })).toBeInTheDocument();
    expect(screen.getByText('do the thing')).toBeInTheDocument();
    expect(screen.getByText('running it')).toBeInTheDocument();
    expect(screen.getByText('boom')).toBeInTheDocument();
    expect(screen.getByText('error')).toBeInTheDocument();
  });

  describe('window title', () => {
    afterEach(() => {
      delete mockSettings.windowTitleMode;
      document.title = 'gptme';
    });

    function withActiveServer(serverId: string) {
      const { use$ } = jest.requireMock('@legendapp/state/react') as { use$: jest.Mock };
      const { serverRegistry$ } = jest.requireMock('@/stores/servers') as {
        serverRegistry$: { activeServerId: unknown };
      };
      use$.mockImplementation((obs: unknown) =>
        obs === serverRegistry$.activeServerId ? serverId : true
      );
    }

    function withDetail(transcript: Record<string, unknown>) {
      const catalogQuery = mockUseQuery.getMockImplementation()!;
      mockUseQuery.mockImplementation((options: { queryKey: unknown[] }) =>
        options.queryKey[0] === 'external-sessions'
          ? catalogQuery(options)
          : { data: { id: 'session-1', transcript }, isLoading: false, error: null }
      );
    }

    it('attributes the selected transcript to its source identity on the active server', () => {
      mockSettings.windowTitleMode = 'id';
      withActiveServer('server-1');
      withDetail({ harness: 'codex', session_id: 'rollout-full-id', messages: [] });
      renderInRouter('/external-sessions?selected=session-1');
      expect(document.title).toBe(
        'gptme [gptme-session:v1 harness=codex id=rollout-full-id server=server-1]'
      );
    });

    it('carries no marker without a selection or a complete source identity', () => {
      mockSettings.windowTitleMode = 'id';
      withActiveServer('server-1');
      withDetail({ harness: 'codex', messages: [] });
      document.title = 'stale';
      renderInRouter('/external-sessions?selected=session-1');
      expect(document.title).toBe('gptme');

      document.title = 'stale';
      renderInRouter('/external-sessions');
      expect(document.title).toBe('gptme');
    });

    it.each(['disconnect', 'catalog error', 'detail error', 'detail loading'])(
      'clears a cached transcript marker on %s and restores it on recovery',
      (failure) => {
        mockSettings.windowTitleMode = 'id';
        let connected = true;
        let catalogError: Error | null = null;
        let detailError: Error | null = null;
        let detailLoading = false;
        const { use$ } = jest.requireMock('@legendapp/state/react') as { use$: jest.Mock };
        const { serverRegistry$ } = jest.requireMock('@/stores/servers') as {
          serverRegistry$: { activeServerId: unknown };
        };
        use$.mockImplementation((obs: unknown) =>
          obs === serverRegistry$.activeServerId ? 'server-1' : connected
        );
        mockUseQuery.mockImplementation(({ queryKey }: { queryKey: unknown[] }) =>
          queryKey[0] === 'external-sessions'
            ? { data: [], isLoading: false, error: catalogError }
            : {
                data: {
                  id: 'session-1',
                  transcript: { harness: 'codex', session_id: 'r1', messages: [] },
                },
                isLoading: detailLoading,
                error: detailError,
              }
        );
        const view = () => (
          <MemoryRouter initialEntries={['/external-sessions?selected=session-1']}>
            <ExternalSessionsView />
          </MemoryRouter>
        );
        const { rerender } = render(view());
        const marker = 'gptme [gptme-session:v1 harness=codex id=r1 server=server-1]';
        expect(document.title).toBe(marker);

        connected = failure !== 'disconnect';
        catalogError = failure === 'catalog error' ? new Error('catalog failed') : null;
        detailError = failure === 'detail error' ? new Error('detail failed') : null;
        detailLoading = failure === 'detail loading';
        rerender(view());
        expect(document.title).toBe('gptme');
        if (failure === 'disconnect') {
          expect(screen.queryByRole('button', { name: 'Close session details' })).toBeNull();
        } else if (failure === 'catalog error') {
          expect(screen.getByText('Failed to load sessions')).toBeVisible();
        } else if (failure === 'detail error') {
          expect(screen.getByText('Failed to load session details')).toBeVisible();
        } else {
          expect(screen.getByText('Loading session…')).toBeVisible();
        }

        connected = true;
        catalogError = null;
        detailError = null;
        detailLoading = false;
        rerender(view());
        expect(document.title).toBe(marker);
      }
    );

    it('resets the title on unmount', () => {
      mockSettings.windowTitleMode = 'title-id';
      withActiveServer('server-1');
      withDetail({ harness: 'codex', session_id: 'r1', session_name: 'Codex run', messages: [] });
      const { unmount } = renderInRouter('/external-sessions?selected=session-1');
      expect(document.title).toBe(
        'gptme [gptme-session:v1 harness=codex id=r1 server=server-1] Codex run'
      );
      unmount();
      expect(document.title).toBe('gptme');
    });
  });
});
