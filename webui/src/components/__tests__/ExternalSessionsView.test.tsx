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
const mockUseInfiniteQuery = jest.fn();
const mockFetchNextPage = jest.fn();
const mockRefetch = jest.fn();
const mockNavigate = jest.fn();
let mockWorkspace = '';
jest.mock('@/hooks/useWorkspaceSelection', () => ({
  useWorkspaceSelection: () => {
    const React = jest.requireActual('react');
    const [workspace, update] = React.useState(mockWorkspace);
    return {
      workspace,
      setWorkspace: (path: string) => {
        mockWorkspace = path;
        update(path);
      },
      scope: 'http://localhost:5700\nanon',
    };
  },
}));
jest.mock('@/utils/gptodoApi', () => ({ getGptodoStatus: jest.fn() }));

jest.mock('react-router-dom', () => ({
  ...jest.requireActual('react-router-dom'),
  useNavigate: () => mockNavigate,
}));

const externalRow = {
  source: { key: 'codex:session-1', harness: 'codex', session_id: 'session-1' },
  route: { kind: 'external', id: 'session-1', days: 30 },
  harness: 'codex',
  name: 'Imported session',
  model: 'gpt-5.4',
  started_at: '2026-05-31T12:00:00Z',
  last_activity: '2026-05-31T12:05:00Z',
  workspace: { path: '/work/bob', source: 'metadata' },
  agent: { name: 'bob', path: null, source: 'metadata' },
  runtime_state: 'unknown',
};

const nativeRow = {
  source: { key: 'gptme:conv-1', harness: 'gptme', session_id: 'conv-1' },
  route: { kind: 'native', id: 'conv-1' },
  harness: 'gptme',
  name: 'Native chat',
  model: null,
  started_at: '2026-05-31T11:00:00Z',
  last_activity: '2026-05-31T11:30:00Z',
  workspace: { path: null, source: 'unknown' },
  agent: { name: null, path: null, source: 'unknown' },
  runtime_state: 'running',
};

const mockGetSessionCatalog = jest.fn();

const infinite = (page: unknown, extra: Record<string, unknown> = {}) => ({
  data: { pages: [page] },
  isLoading: false,
  error: null,
  fetchNextPage: mockFetchNextPage,
  hasNextPage: false,
  isFetchingNextPage: false,
  isFetchNextPageError: false,
  isRefetchError: false,
  isRefetching: false,
  refetch: mockRefetch,
  ...extra,
});

const catalogResponse = (overrides: Record<string, unknown> = {}) => ({
  sessions: [externalRow],
  total: 1,
  offset: 0,
  limit: 50,
  facets: {
    workspace: { '/work/bob': 1 },
    agent: { bob: 1 },
    harness: { codex: 1 },
    kind: { external: 1 },
  },
  providers: [
    { name: 'gptme-sessions', status: 'available', reason: null, truncated: false, scan: null },
  ],
  ...overrides,
});

jest.mock('@tanstack/react-query', () => ({
  useQuery: (...args: unknown[]) => mockUseQuery(...args),
  useInfiniteQuery: (...args: unknown[]) => mockUseInfiniteQuery(...args),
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
      baseUrl: 'http://localhost:5700',
      getSessionCatalog: mockGetSessionCatalog,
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
    mockUseInfiniteQuery.mockReset();
    mockFetchNextPage.mockReset();
    mockRefetch.mockReset();
    mockGetSessionCatalog.mockReset();
    mockNavigate.mockReset();
    mockWorkspace = '';
    mockUseInfiniteQuery.mockReturnValue(infinite(catalogResponse()));
    mockUseQuery.mockImplementation(() => {
      return {
        data: { transcript: { hello: 'world' } },
        isLoading: false,
        error: null,
      };
    });
  });

  it('opens the catalog agent filter from an Agents inventory link', () => {
    renderInRouter('/external-sessions?agent=%2Fagents%2Fbuilder');
    const options = mockUseInfiniteQuery.mock.calls.at(-1)?.[0];
    expect(options.queryKey[2].agent).toBe('/agents/builder');
    expect(screen.getByRole('combobox', { name: 'Filter by agent' })).toHaveValue(
      '/agents/builder'
    );
  });

  it.each(['agent', 'harness'])(
    'preserves a row-opened draft when the %s filter changes',
    async (filter) => {
      mockUseQuery.mockReturnValue({
        data: { transcript: { messages: [], capabilities: ['steer_inject'] } },
        isLoading: false,
        error: null,
      });
      const user = userEvent.setup();
      renderInRouter();
      await user.click(screen.getByRole('button', { name: /Imported session/i }));
      await user.type(screen.getByRole('textbox', { name: 'Steer message' }), 'Keep my draft');
      await user.selectOptions(
        screen.getByRole('combobox', { name: `Filter by ${filter}` }),
        filter === 'agent' ? 'bob' : 'codex'
      );
      expect(screen.getByRole('textbox', { name: 'Steer message' })).toHaveValue('Keep my draft');
    }
  );

  it('uses explicit inventory-link scope instead of a previously selected workspace', () => {
    mockWorkspace = '/work/other';
    renderInRouter('/external-sessions?workspace=&agent=bob&kind=external');
    const options = mockUseInfiniteQuery.mock.calls.at(-1)?.[0];
    expect(options.queryKey[2]).toMatchObject({ workspace: '', agent: 'bob', kind: 'external' });
    expect(mockWorkspace).toBe('');
  });

  it('asks for a server connection instead of reporting no sessions while disconnected', () => {
    const { use$ } = jest.requireMock('@legendapp/state/react') as { use$: jest.Mock };
    use$.mockReturnValueOnce(false);
    mockUseInfiniteQuery.mockReturnValue(infinite(undefined, { data: undefined }));

    renderInRouter();

    expect(
      screen.getByText('Connect to a gptme server to view external sessions.')
    ).toBeInTheDocument();
    expect(screen.queryByText('No sessions found')).not.toBeInTheDocument();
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
    mockUseQuery.mockImplementation(() => ({
      data: { transcript: { messages: [], capabilities: ['steer_inject'] } },
      isLoading: false,
      error: null,
    }));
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
    mockUseInfiniteQuery.mockReturnValue(
      infinite(undefined, { data: undefined, error: new Error('Server unavailable') })
    );
    renderInRouter();

    expect(
      screen.getByText('Connect to a gptme server to view external sessions.')
    ).toBeInTheDocument();
    expect(screen.queryByText('Failed to load sessions')).not.toBeInTheDocument();
  });

  it('labels the search field and detail close button', async () => {
    const user = userEvent.setup();
    renderInRouter();

    expect(screen.getByRole('textbox', { name: 'Search sessions' })).toBeInTheDocument();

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
    mockUseQuery.mockImplementation(() => {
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

  const useCatalog = (page: unknown, extra: Record<string, unknown> = {}) =>
    mockUseInfiniteQuery.mockReturnValue(infinite(page, extra));
  const lastCatalogOptions = () => mockUseInfiniteQuery.mock.calls.at(-1)![0];

  it('groups rows by workspace with unknown last and badges every row with its harness', () => {
    useCatalog(
      catalogResponse({
        sessions: [nativeRow, externalRow],
        total: 2,
        facets: {
          workspace: { '/work/bob': 1, unknown: 1 },
          agent: { bob: 1, unknown: 1 },
          harness: { codex: 1, gptme: 1 },
          kind: { external: 1, native: 1 },
        },
      })
    );
    renderInRouter();

    const known = screen.getByTitle('/work/bob');
    const unknown = screen.getByText('Unknown workspace');
    expect(known.compareDocumentPosition(unknown) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(screen.getByText('Codex')).toBeInTheDocument();
    expect(screen.getByText('gptme')).toBeInTheDocument();
    expect(screen.getByText('running')).toBeInTheDocument();
    expect(screen.getByText('unknown agent')).toBeInTheDocument();
  });

  it('distinguishes workspaces with the same basename in filters and group headers', () => {
    useCatalog(
      catalogResponse({
        sessions: [
          { ...externalRow, workspace: { path: '/home/a/gptme', source: 'metadata' } },
          {
            ...nativeRow,
            workspace: { path: '/srv/b/gptme', source: 'metadata' },
          },
        ],
        facets: {
          workspace: { '/home/a/gptme': 1, '/srv/b/gptme': 1 },
          agent: {},
          harness: {},
          kind: {},
        },
      })
    );
    renderInRouter();

    expect(screen.getByRole('option', { name: '/home/a/gptme (1)' })).toBeInTheDocument();
    expect(screen.getByRole('option', { name: '/srv/b/gptme (1)' })).toBeInTheDocument();
    expect(screen.getByTitle('/home/a/gptme')).toHaveTextContent('/home/a/gptme');
    expect(screen.getByTitle('/srv/b/gptme')).toHaveTextContent('/srv/b/gptme');
  });

  it('shows matching loaded counts during search and inventory counts otherwise', async () => {
    useCatalog(
      catalogResponse({
        facets: {
          workspace: { '/work/bob': 40 },
          agent: { bob: 40 },
          harness: { codex: 40 },
          kind: { external: 40 },
        },
      })
    );
    const user = userEvent.setup();
    renderInRouter();

    expect(screen.getByTitle('/work/bob')).toHaveTextContent('bob(40)');
    await user.type(screen.getByRole('textbox', { name: 'Search sessions' }), 'Imported');
    expect(screen.getByTitle('/work/bob')).toHaveTextContent('bob(1)');
    await user.clear(screen.getByRole('textbox', { name: 'Search sessions' }));
    expect(screen.getByTitle('/work/bob')).toHaveTextContent('bob(40)');
  });

  it('opens a native row in its chat instead of the external transcript panel', async () => {
    useCatalog(catalogResponse({ sessions: [nativeRow], total: 1 }));
    const user = userEvent.setup();
    renderInRouter();

    await user.click(screen.getByRole('button', { name: /Native chat/i }));

    expect(mockNavigate).toHaveBeenCalledWith('/chat/conv-1');
    expect(screen.queryByRole('button', { name: 'Close session details' })).not.toBeInTheDocument();
  });

  it('reports server-side totals, not the loaded page, and pages by offset', async () => {
    useCatalog(catalogResponse({ total: 120 }), { hasNextPage: true });
    const user = userEvent.setup();
    renderInRouter();

    expect(screen.getByText(/120 sessions/)).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: /Load more \(119 remaining\)/ }));
    expect(mockFetchNextPage).toHaveBeenCalledTimes(1);

    const options = lastCatalogOptions();
    expect(options.queryKey).toEqual([
      'session-catalog',
      'http://localhost:5700\nanon',
      { workspace: '', agent: '', harness: '', kind: '' },
    ]);
    // Next page starts after what was loaded, and stops when everything is loaded.
    expect(options.getNextPageParam({ offset: 0, total: 120, sessions: [externalRow] })).toBe(1);
    expect(
      options.getNextPageParam({ offset: 500, total: 501, sessions: [externalRow] })
    ).toBeUndefined();
  });

  it('keeps paging available when a search matches nothing in the loaded rows', async () => {
    useCatalog(catalogResponse({ total: 120 }), { hasNextPage: true });
    const user = userEvent.setup();
    renderInRouter();

    await user.type(screen.getByRole('textbox', { name: 'Search sessions' }), 'zzz-no-match');
    expect(screen.getByText(/No sessions match/)).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: /Load more/ }));
    expect(mockFetchNextPage).toHaveBeenCalledTimes(1);
  });

  it('keeps loaded rows and an unsent steer draft when loading another page fails', async () => {
    mockUseQuery.mockReturnValue({
      data: { transcript: { messages: [], capabilities: ['steer_inject'] } },
      isLoading: false,
      error: null,
    });
    useCatalog(catalogResponse({ total: 120 }), { hasNextPage: true });
    const user = userEvent.setup();
    const view = () => (
      <MemoryRouter initialEntries={['/external-sessions?selected=session-1']}>
        <ExternalSessionsView />
      </MemoryRouter>
    );
    const { rerender } = render(view());
    await user.type(screen.getByRole('textbox', { name: 'Steer message' }), 'Keep my draft');

    useCatalog(catalogResponse({ total: 120 }), {
      hasNextPage: true,
      error: new Error('Page request failed'),
      isFetchNextPageError: true,
    });
    rerender(view());

    expect(screen.getByRole('button', { name: /Imported session/i })).toBeInTheDocument();
    expect(screen.getByRole('textbox', { name: 'Steer message' })).toHaveValue('Keep my draft');
    expect(screen.getByRole('alert')).toHaveTextContent('Page request failed');
    await user.click(screen.getByRole('button', { name: /Retry loading more/ }));
    expect(mockFetchNextPage).toHaveBeenCalledTimes(1);
  });

  it.each([false, true])(
    'retries a failed background refresh without fetching another page (hasNextPage=%s)',
    async (hasNextPage) => {
      useCatalog(catalogResponse({ total: hasNextPage ? 120 : 1 }), {
        hasNextPage,
        error: new Error('Refresh failed'),
        isRefetchError: true,
      });
      const user = userEvent.setup();
      renderInRouter();

      expect(screen.getByRole('button', { name: /Imported session/i })).toBeInTheDocument();
      expect(screen.getByRole('alert')).toHaveTextContent('Failed to refresh sessions');
      expect(screen.queryByRole('button', { name: /Retry loading more/ })).not.toBeInTheDocument();
      await user.click(screen.getByRole('button', { name: 'Retry refreshing sessions' }));
      expect(mockRefetch).toHaveBeenCalledTimes(1);
      expect(mockFetchNextPage).not.toHaveBeenCalled();
    }
  );

  it('keeps the draft and allows clearing a filter after its first request fails', async () => {
    mockUseQuery.mockReturnValue({
      data: { transcript: { messages: [], capabilities: ['steer_inject'] } },
      isLoading: false,
      error: null,
    });
    const user = userEvent.setup();
    const view = () => (
      <MemoryRouter initialEntries={['/external-sessions?selected=session-1']}>
        <ExternalSessionsView />
      </MemoryRouter>
    );
    const { rerender } = render(view());
    await user.type(screen.getByRole('textbox', { name: 'Steer message' }), 'Keep my draft');
    await user.selectOptions(screen.getByLabelText('Filter by workspace'), '/work/bob');
    useCatalog(undefined, { data: undefined, error: new Error('Filter request failed') });
    rerender(view());

    expect(screen.getByRole('textbox', { name: 'Steer message' })).toHaveValue('Keep my draft');
    expect(screen.getByRole('alert')).toHaveTextContent('Filter request failed');
    await user.selectOptions(screen.getByLabelText('Filter by workspace'), '');
    expect(lastCatalogOptions().queryKey[2].workspace).toBe('');
  });

  it("never reuses another server's rows as placeholder data", () => {
    renderInRouter();
    const { placeholderData } = lastCatalogOptions();
    const previous = { pages: [catalogResponse()] };
    expect(
      placeholderData(previous, {
        queryKey: ['session-catalog', 'http://localhost:5700\nanon', {}],
      })
    ).toBe(previous);
    expect(
      placeholderData(previous, { queryKey: ['session-catalog', 'http://other:5700', {}] })
    ).toBeUndefined();
  });

  it('scopes the query to a chosen workspace', async () => {
    useCatalog(catalogResponse());
    const user = userEvent.setup();
    renderInRouter();

    await user.selectOptions(screen.getByLabelText('Filter by workspace'), '/work/bob');
    expect(lastCatalogOptions().queryKey[2]).toEqual({
      workspace: '/work/bob',
      agent: '',
      harness: '',
      kind: '',
    });
  });

  it('shows native rows and polls only until external discovery completes', async () => {
    const partial = catalogResponse({
      sessions: [nativeRow],
      providers: [{ ...catalogResponse().providers[0], scan: { loading: true } }],
    });
    useCatalog(partial);
    renderInRouter();
    expect(screen.getByRole('status')).toHaveTextContent(/Loading external sessions/);
    expect(screen.getByRole('button', { name: /Native chat/i })).toBeInTheDocument();
    const options = lastCatalogOptions();
    expect(options.refetchInterval({ state: { data: { pages: [partial] } } })).toBe(3000);
    expect(
      options.refetchInterval({ state: { status: 'error', data: { pages: [partial] } } })
    ).toBe(30000);
    expect(options.refetchInterval({ state: { status: 'error' } })).toBe(false);
    expect(options.getNextPageParam(partial)).toBeUndefined();
    const complete = catalogResponse();
    expect(options.refetchInterval({ state: { data: { pages: [complete] } } })).toBe(false);
    mockGetSessionCatalog.mockResolvedValue(complete);
    await options.queryFn({ pageParam: 0 });
    expect(mockGetSessionCatalog).toHaveBeenCalledWith(
      expect.objectContaining({ background: true })
    );
  });

  it('polls slowly after a scan failure and stops after recovery', () => {
    const failed = catalogResponse({
      providers: [
        {
          ...catalogResponse().providers[0],
          status: 'error',
          scan: { loading: false, refresh_error: 'OSError' },
        },
      ],
    });
    useCatalog(failed);
    renderInRouter();
    const { refetchInterval } = lastCatalogOptions();
    const data = { pages: [failed] };
    expect(refetchInterval({ state: { data } })).toBe(30000);
    expect(refetchInterval({ state: { data, status: 'error' } })).toBe(30000);
    expect(refetchInterval({ state: { data: { pages: [catalogResponse()] } } })).toBe(false);
  });

  it('shows a broken provider as a notice while still listing native rows', () => {
    useCatalog(
      catalogResponse({
        sessions: [nativeRow],
        providers: [
          {
            name: 'gptme-sessions',
            status: 'error',
            reason: 'boom',
            truncated: false,
            scan: null,
          },
        ],
      })
    );
    renderInRouter();

    expect(screen.getByRole('status')).toHaveTextContent(/discovery reported errors: boom/);
    expect(screen.getByRole('button', { name: /Native chat/i })).toBeInTheDocument();
    // Re-detecting an installed provider is not a scan-cache refresh.
    expect(screen.queryByRole('button', { name: 'Check again' })).not.toBeInTheDocument();
  });
  it('re-probes an unavailable provider once when Check again is pressed', async () => {
    useCatalog(
      catalogResponse({
        sessions: [],
        total: 0,
        providers: [
          {
            name: 'gptme-sessions',
            status: 'unavailable',
            reason: 'not_installed',
            truncated: false,
            scan: null,
          },
        ],
      })
    );
    mockGetSessionCatalog.mockResolvedValue(catalogResponse());
    const user = userEvent.setup();
    renderInRouter();

    await user.click(screen.getByRole('button', { name: 'Check again' }));
    expect(mockRefetch).toHaveBeenCalledTimes(1);

    // Paging must not consume the intent, and a failed first-page request must
    // retain it for TanStack Query's retry. Only a successful re-probe clears it.
    await lastCatalogOptions().queryFn({ pageParam: 50 });
    mockGetSessionCatalog.mockRejectedValueOnce(new Error('network offline'));
    await expect(lastCatalogOptions().queryFn({ pageParam: 0 })).rejects.toThrow('network offline');
    await lastCatalogOptions().queryFn({ pageParam: 0 });
    await lastCatalogOptions().queryFn({ pageParam: 0 });
    expect(mockGetSessionCatalog.mock.calls.map(([q]) => q.refresh)).toEqual([
      false,
      true,
      true,
      false,
    ]);
  });

  it('offers no re-probe for an available provider', () => {
    renderInRouter();
    expect(screen.queryByRole('button', { name: 'Check again' })).not.toBeInTheDocument();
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

    it.each(['disconnect', 'detail error', 'detail loading'])(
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
