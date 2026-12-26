import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { observable } from '@legendapp/state';
import { GptodoTasksView } from '../GptodoTasksView';

const mockApi = {
  baseUrl: 'https://tasks.example',
  authHeader: 'Bearer first',
  isConnected$: observable(true),
  getSessionCatalog: jest.fn(),
};
jest.mock('@/contexts/ApiContext', () => ({ useApi: () => ({ api: mockApi }) }));
jest.mock('@/components/PreviewTabs', () => ({
  PreviewTabs: ({ content }: { content: string }) => <div>{content}</div>,
}));

const task = (store: string, extra = {}) => ({
  key: `${store}:ship`,
  id: 'ship',
  name: 'ship',
  store,
  path: `/${store}/ship.md`,
  title: `Ship ${store}`,
  state: 'active',
  bucket: 'active',
  ready: true,
  blocking_reasons: [],
  ...extra,
});
const status = {
  available: true,
  reason: null,
  read_only: true,
  workspaces: [{ workspace: '/task-only', source: 'config', stores: [] }],
};
const tasks = {
  available: true,
  state: 'ok',
  workspace: '/task-only',
  mapping_source: 'config',
  stores: [],
  overview: { active: 2, ready: 0, waiting: 0, blocked: 0, review: 0, backlog: 0, closed: 0 },
  tasks: [task('project'), task('agent')],
};
let mockList: unknown;
let mockStatus: unknown;
let mockDetail: (key: string) => unknown | Promise<unknown>;
const fetchMock = jest.fn();
const onCreateTask = jest.fn();
let onShowTasks: jest.Mock | undefined;
function mount() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const view = render(
    <QueryClientProvider client={client}>
      <GptodoTasksView onCreateTask={onCreateTask} onShowTasks={onShowTasks} />
    </QueryClientProvider>
  );
  return {
    ...view,
    /** For tests that something is absent: wait until every answer is on the page. */
    settled: async () => {
      await waitFor(() => {
        expect(fetchMock).toHaveBeenCalled();
        expect(client.isFetching()).toBe(0);
      });
      // React Query tells the components in a timeout of its own
      await act(() => new Promise<void>((resolve) => setTimeout(resolve, 0)));
    },
    refresh: () =>
      view.rerender(
        <QueryClientProvider client={client}>
          <GptodoTasksView onCreateTask={onCreateTask} onShowTasks={onShowTasks} />
        </QueryClientProvider>
      ),
  };
}
async function selectWorkspace() {
  await screen.findByRole('option', { name: /\/task-only/ });
  fireEvent.change(screen.getByRole('combobox', { name: 'Filter by workspace' }), {
    target: { value: '/task-only' },
  });
}

beforeEach(() => {
  mockApi.baseUrl = 'https://tasks.example';
  mockApi.authHeader = `Bearer ${Math.random()}`;
  mockApi.isConnected$.set(true);
  mockApi.getSessionCatalog
    .mockReset()
    .mockResolvedValue({ facets: { workspace: { '/sessions': 3 } } });
  onCreateTask.mockReset();
  onShowTasks = undefined;
  mockList = tasks;
  mockStatus = status;
  mockDetail = (key) => ({
    ...task(key.split(':')[0]),
    body: '# Task body',
    next_action: 'Open PR',
    blocking_reasons: ['Needs review'],
    tracking_issue: 'https://github.com/o/r/issues/1',
  });
  fetchMock.mockReset().mockImplementation(async (url: string) => {
    const parsed = new URL(url);
    const data = parsed.pathname.endsWith('/status')
      ? mockStatus
      : parsed.pathname.endsWith('/tasks')
        ? mockList
        : await mockDetail(parsed.searchParams.get('key')!);
    return { ok: true, status: 200, json: async () => data };
  });
  global.fetch = fetchMock;
});

it('does not fetch task stores from the offline demo client', () => {
  mockApi.baseUrl = 'demo://offline';
  mount();
  expect(fetchMock).not.toHaveBeenCalled();
  expect(mockApi.getSessionCatalog).not.toHaveBeenCalled();
  expect(screen.getByRole('status')).toHaveTextContent('Connect to a gptme server');
});

it('discovers session and task-only workspaces and loads store-qualified read-only details', async () => {
  mount();
  expect(await screen.findByRole('option', { name: /\/sessions/ })).toBeInTheDocument();
  expect(mockApi.getSessionCatalog).toHaveBeenCalledWith({ limit: 1, days: 30 });
  await selectWorkspace();
  fireEvent.click(await screen.findByRole('button', { name: /Ship agent/ }));
  expect(await screen.findByText('# Task body')).toBeInTheDocument();
  expect(screen.getByText('Open PR')).toBeInTheDocument();
  expect(screen.getByText('Needs review')).toBeInTheDocument();
  expect(screen.getByRole('link', { name: /Tracking issue/ })).toHaveAttribute(
    'href',
    'https://github.com/o/r/issues/1'
  );
  const detailCall = fetchMock.mock.calls.find(([url]) => new URL(url).pathname.endsWith('/task'));
  expect(new URL(detailCall![0]).searchParams.get('key')).toBe('agent:ship');
  expect(new URL(detailCall![0]).searchParams.get('workspace')).toBe('/task-only');
  expect(detailCall![1].headers.Authorization).toBe(mockApi.authHeader);
  expect(
    fetchMock.mock.calls.every(([, options]) => !options.method || options.method === 'GET')
  ).toBe(true);
  for (const bucket of ['Active', 'Ready', 'Waiting', 'Blocked', 'Review', 'Backlog', 'Closed']) {
    expect(
      screen.getByRole('button', { name: new RegExp(`^${bucket} \\d+$`) })
    ).toBeInTheDocument();
  }
  const files = screen.getByRole('region', { name: 'Task files' });
  expect(
    within(files).queryByRole('button', { name: /Create|Delete|Save|Complete/i })
  ).not.toBeInTheDocument();
});

it.each([
  ['unconfigured', 'No task stores configured'],
  ['empty', 'No tasks found'],
  ['error', 'Task stores could not be loaded'],
])('distinguishes %s from empty and shows store diagnostics', async (state, message) => {
  mockList = {
    ...tasks,
    state,
    tasks: [],
    stores: [
      {
        name: 'broken',
        path: '/missing',
        status: 'missing',
        error: 'directory not found',
        count: 0,
        load_errors: [],
      },
    ],
  };
  mount();
  await selectWorkspace();
  expect(await screen.findByText(new RegExp(message))).toBeInTheDocument();
  expect(screen.getByText(/directory not found/)).toBeInTheDocument();
});

it('says what a task is and offers to create one, without gptodo', async () => {
  mockStatus = {
    ...status,
    available: false,
    reason: "gptodo>=0.2.0 is not installed (No module named 'gptodo')",
    workspaces: [],
  };
  await mount().settled();
  expect(screen.getByText(/A task is a job you hand to gptme/)).toBeInTheDocument();
  expect(screen.queryByText(/gptodo/)).not.toBeInTheDocument();
  expect(screen.queryByRole('combobox')).not.toBeInTheDocument();
  expect(mockApi.getSessionCatalog).not.toHaveBeenCalled();
  expect(screen.queryByRole('button', { name: 'Show your tasks' })).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole('button', { name: 'Create task' }));
  expect(onCreateTask).toHaveBeenCalledTimes(1);
});

it('has nothing to report on a server from before the gptodo source', async () => {
  fetchMock.mockResolvedValue({
    ok: false,
    status: 404,
    json: async () => ({ error: 'Not Found' }),
  });
  await mount().settled();
  expect(screen.getByRole('button', { name: 'Create task' })).toBeInTheDocument();
  expect(screen.queryByRole('alert')).not.toBeInTheDocument();
  expect(screen.queryByText(/gptodo/)).not.toBeInTheDocument();
});

it('says that an installed gptodo is too old', async () => {
  mockStatus = {
    ...status,
    available: false,
    reason: "gptodo>=0.2.0 is not installed (No module named 'gptodo.stores')",
    workspaces: [],
  };
  mount();
  expect(await screen.findByText(/gptodo>=0.2.0 is not installed/)).toBeInTheDocument();
});

it('leads to the list of tasks where it is out of sight', () => {
  onShowTasks = jest.fn();
  mount();
  fireEvent.click(screen.getByRole('button', { name: 'Show your tasks' }));
  expect(onShowTasks).toHaveBeenCalledTimes(1);
});

it('says that gptodo is missing to somebody who configured task files', async () => {
  mockStatus = { ...status, available: false, reason: 'gptodo not installed' };
  mount();
  expect(await screen.findByText(/gptodo not installed/)).toBeInTheDocument();
  expect(screen.queryByText(/No tasks found/)).not.toBeInTheDocument();
});

it('reports HTTP errors rather than silently emptying results', async () => {
  fetchMock.mockResolvedValue({
    ok: false,
    status: 403,
    json: async () => ({ error: 'Forbidden task source' }),
  });
  mount();
  expect(await screen.findByText(/Forbidden task source/)).toBeInTheDocument();
});

it('shows disconnected state without fetching', () => {
  mockApi.isConnected$.set(false);
  mount();
  expect(screen.getByText(/Connect to a gptme server/)).toBeInTheDocument();
  expect(screen.queryByRole('button', { name: 'Create task' })).not.toBeInTheDocument();
  expect(fetchMock).not.toHaveBeenCalled();
  expect(mockApi.getSessionCatalog).not.toHaveBeenCalled();
});

it('clears selected details immediately on workspace and credential switches', async () => {
  const view = mount();
  await selectWorkspace();
  fireEvent.click(await screen.findByRole('button', { name: /Ship project/ }));
  await screen.findByText('# Task body');
  fireEvent.change(screen.getByRole('combobox'), { target: { value: '/sessions' } });
  expect(screen.queryByText('# Task body')).not.toBeInTheDocument();
  await selectWorkspace();
  fireEvent.click(await screen.findByRole('button', { name: /Ship agent/ }));
  await screen.findByText('# Task body');
  mockApi.authHeader = 'Bearer switched-account';
  view.refresh();
  expect(screen.queryByText('# Task body')).not.toBeInTheDocument();
  expect(screen.queryByRole('button', { name: /Ship agent/ })).not.toBeInTheDocument();
});

it('does not show a late detail response after switching sources', async () => {
  let resolve!: (value: unknown) => void;
  mockDetail = () =>
    new Promise((done) => {
      resolve = done;
    });
  const view = mount();
  await selectWorkspace();
  fireEvent.click(await screen.findByRole('button', { name: /Ship agent/ }));
  await waitFor(() => expect(resolve).toBeDefined());
  mockApi.baseUrl = 'https://other.example';
  view.refresh();
  await act(async () => resolve({ ...task('agent'), body: 'Private old body' }));
  expect(screen.queryByText('Private old body')).not.toBeInTheDocument();
});

it('renders parse errors alongside readable tasks and rejects unsafe tracking URLs', async () => {
  mockList = {
    ...tasks,
    stores: [
      {
        name: 'agent',
        path: '/tasks',
        status: 'ok',
        error: null,
        count: 2,
        load_errors: [{ path: '/tasks/bad.md', error: 'Invalid YAML' }],
      },
    ],
  };
  mockDetail = () => ({
    ...task('agent'),
    body: 'Safe body',
    tracking_issue: 'javascript:alert(1)',
  });
  mount();
  await selectWorkspace();
  expect(await screen.findByText(/Invalid YAML/)).toBeInTheDocument();
  fireEvent.click(screen.getByRole('button', { name: /Ship agent/ }));
  await screen.findByText('Safe body');
  expect(screen.queryByRole('link', { name: /Tracking issue/ })).not.toBeInTheDocument();
});

it('offers to create a task while the source loads and does not invent an empty result', () => {
  fetchMock.mockImplementation(() => new Promise(() => {}));
  mount();
  expect(screen.getByRole('button', { name: 'Create task' })).toBeInTheDocument();
  expect(screen.queryByText(/gptodo/)).not.toBeInTheDocument();
  expect(screen.queryByText(/No tasks found/)).not.toBeInTheDocument();
});

it('filters by readiness bucket without changing store-qualified detail selection', async () => {
  mockList = {
    ...tasks,
    tasks: [task('project'), task('agent', { bucket: 'waiting' })],
    overview: { ...tasks.overview, active: 1, waiting: 1 },
  };
  mount();
  await selectWorkspace();
  fireEvent.click(await screen.findByRole('button', { name: 'Waiting 1' }));
  expect(screen.queryByRole('button', { name: /Ship project/ })).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole('button', { name: /Ship agent/ }));
  expect(await screen.findByText('# Task body')).toBeInTheDocument();
});

it('reports detail failure independently without hiding readable list results', async () => {
  const original = fetchMock.getMockImplementation()!;
  fetchMock.mockImplementation((url: string, ...args: unknown[]) =>
    new URL(url).pathname.endsWith('/task')
      ? Promise.resolve({
          ok: false,
          status: 404,
          json: async () => ({ error: 'Task was removed' }),
        })
      : original(url, ...args)
  );
  mount();
  await selectWorkspace();
  fireEvent.click(await screen.findByRole('button', { name: /Ship agent/ }));
  expect(await screen.findByText(/Task was removed/)).toBeInTheDocument();
  expect(screen.getByRole('button', { name: /Ship project/ })).toBeInTheDocument();
  expect(screen.queryByText('# Task body')).not.toBeInTheDocument();
});

it('preserves HTTP status when the tasks error body is not JSON', async () => {
  const original = fetchMock.getMockImplementation()!;
  fetchMock.mockImplementation((url: string, ...args: unknown[]) =>
    new URL(url).pathname.endsWith('/tasks')
      ? Promise.resolve({
          ok: false,
          status: 502,
          json: async () => {
            throw new Error('Bad gateway HTML');
          },
        })
      : original(url, ...args)
  );
  mount();
  await selectWorkspace();
  expect(await screen.findByText(/Failed to load gptodo tasks \(502\)/)).toBeInTheDocument();
  expect(screen.queryByText(/No tasks found/)).not.toBeInTheDocument();
});
