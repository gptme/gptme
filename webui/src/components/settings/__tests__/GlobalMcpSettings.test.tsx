import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { GlobalMcpSettings } from '../GlobalMcpSettings';
import { toast } from 'sonner';

const mockApi = { baseUrl: 'http://localhost:5700', authHeader: 'Bearer test-token' };
jest.mock('@/contexts/ApiContext', () => ({ useApi: () => ({ api: mockApi }) }));
jest.mock('sonner', () => ({ toast: { success: jest.fn(), error: jest.fn() } }));
const mockFetch = jest.fn();
const config = {
  enabled: true,
  auto_start: false,
  path: '/tmp/config.toml',
  servers: [
    {
      name: 'remote',
      enabled: true,
      command: '',
      args: ['contains, comma', ' spaced '],
      env: { API_TOKEN: '***' },
      url: 'https://example.com/mcp',
      headers: { Authorization: '***' },
      transport: 'sse',
    },
  ],
};
const response = (data: unknown, ok = true) => ({ ok, json: async () => data });

beforeEach(() => {
  jest.clearAllMocks();
  mockFetch.mockReset();
  mockApi.baseUrl = 'http://localhost:5700';
  global.fetch = mockFetch;
  global.ResizeObserver = class {
    observe() {}
    unobserve() {}
    disconnect() {}
  };
});

it('loads the shared form and preserves HTTP fields, secrets and unchanged argument arrays on save', async () => {
  mockFetch.mockResolvedValueOnce(response(config)).mockResolvedValueOnce(response(config));
  render(<GlobalMcpSettings />);
  await screen.findByText('/tmp/config.toml');
  fireEvent.click(screen.getByRole('button', { name: /MCP Servers.*Add or remove/ }));
  expect(screen.getByLabelText('Server Name')).toHaveValue('remote');
  fireEvent.click(screen.getByRole('switch', { name: 'Auto-Start MCP Servers' }));
  fireEvent.click(screen.getByRole('button', { name: 'Save global MCP settings' }));
  await waitFor(() => expect(mockFetch).toHaveBeenCalledTimes(2));
  expect(mockFetch).toHaveBeenLastCalledWith(
    'http://localhost:5700/api/v2/user/config/mcp',
    expect.objectContaining({
      method: 'PUT',
      headers: { Authorization: 'Bearer test-token', 'Content-Type': 'application/json' },
      body: JSON.stringify({ enabled: true, auto_start: true, servers: config.servers }),
    })
  );
  await waitFor(() => expect(toast.success).toHaveBeenCalled());
});

it('cannot save an empty replacement after loading fails', async () => {
  mockFetch.mockResolvedValue(response({ error: 'Unavailable' }, false));
  render(<GlobalMcpSettings />);
  expect(await screen.findByRole('alert')).toHaveTextContent('Unavailable');
  expect(
    screen.queryByRole('button', { name: 'Save global MCP settings' })
  ).not.toBeInTheDocument();
});

it('shows server validation errors and retains unsaved edits', async () => {
  mockFetch
    .mockResolvedValueOnce(response(config))
    .mockResolvedValueOnce(response({ error: 'duplicate server name' }, false));
  render(<GlobalMcpSettings />);
  await screen.findByText('/tmp/config.toml');
  fireEvent.click(screen.getByRole('switch', { name: 'Auto-Start MCP Servers' }));
  fireEvent.click(screen.getByRole('button', { name: 'Save global MCP settings' }));
  expect(await screen.findByRole('alert')).toHaveTextContent('duplicate server name');
  expect(screen.getByRole('switch', { name: 'Auto-Start MCP Servers' })).toBeChecked();
  expect(screen.getByRole('button', { name: 'Save global MCP settings' })).toBeEnabled();
});

it('adds servers through the reused form', async () => {
  const empty = { ...config, servers: [] };
  mockFetch.mockResolvedValue(response(empty));
  render(<GlobalMcpSettings />);
  await screen.findByText('/tmp/config.toml');
  fireEvent.click(screen.getByRole('button', { name: /MCP Servers.*Add or remove/ }));
  fireEvent.click(screen.getByRole('button', { name: 'Add MCP Server' }));
  fireEvent.change(screen.getByLabelText('Server Name'), { target: { value: 'local' } });
  fireEvent.change(screen.getByLabelText('Command'), { target: { value: 'python' } });
  fireEvent.change(screen.getByLabelText('Arguments (JSON array)'), {
    target: { value: '["-m", "my_server"]' },
  });
  fireEvent.click(screen.getByRole('button', { name: 'Save global MCP settings' }));
  await waitFor(() => expect(mockFetch).toHaveBeenCalledTimes(2));
  expect(JSON.parse(mockFetch.mock.calls[1][1].body).servers).toEqual([
    {
      name: 'local',
      enabled: true,
      command: 'python',
      args: ['-m', 'my_server'],
      env: {},
      url: '',
      headers: {},
      transport: '',
    },
  ]);
});

it.each([true, false])('ignores a stale save after changing servers (success=%s)', async (ok) => {
  let finishSave!: (value: unknown) => void;
  const pending = new Promise((resolve) => {
    finishSave = resolve;
  });
  const other = { ...config, path: '/tmp/other.toml', servers: [] };
  mockFetch
    .mockResolvedValueOnce(response(config))
    .mockReturnValueOnce(pending)
    .mockResolvedValueOnce(response(other));
  const { rerender } = render(<GlobalMcpSettings />);
  await screen.findByText('/tmp/config.toml');
  fireEvent.click(screen.getByRole('switch', { name: 'Auto-Start MCP Servers' }));
  fireEvent.click(screen.getByRole('button', { name: 'Save global MCP settings' }));
  await waitFor(() => expect(mockFetch).toHaveBeenCalledTimes(2));
  mockApi.baseUrl = 'http://other-server';
  rerender(<GlobalMcpSettings />);
  await screen.findByText('/tmp/other.toml');
  await act(async () => finishSave(response(ok ? config : { error: 'Old server error' }, ok)));
  expect(screen.getByText('/tmp/other.toml')).toBeInTheDocument();
  expect(screen.queryByRole('alert')).not.toBeInTheDocument();
  expect(toast.success).not.toHaveBeenCalled();
  expect(toast.error).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole('switch', { name: 'Auto-Start MCP Servers' }));
  fireEvent.click(screen.getByRole('button', { name: 'Save global MCP settings' }));
  await waitFor(() => expect(mockFetch).toHaveBeenCalledTimes(4));
  expect(JSON.parse(mockFetch.mock.calls[3][1].body).servers).toEqual([]);
});

it('prevents renaming servers with redacted environment or header secrets', async () => {
  mockFetch.mockResolvedValue(response(config));
  render(<GlobalMcpSettings />);
  await screen.findByText('/tmp/config.toml');
  fireEvent.click(screen.getByRole('button', { name: /MCP Servers.*Add or remove/ }));
  expect(screen.getByLabelText('Server Name')).toBeDisabled();
  expect(screen.getByText(/Rename.*Config files/)).toBeInTheDocument();
});

it('preserves commas, whitespace and empty arguments when editing', async () => {
  mockFetch.mockResolvedValue(response(config));
  render(<GlobalMcpSettings />);
  await screen.findByText('/tmp/config.toml');
  fireEvent.click(screen.getByRole('button', { name: /MCP Servers.*Add or remove/ }));
  const args = ['contains, comma', ' spaced ', '', 'new'];
  fireEvent.change(screen.getByLabelText('Arguments (JSON array)'), {
    target: { value: JSON.stringify(args) },
  });
  fireEvent.click(screen.getByRole('button', { name: 'Save global MCP settings' }));
  await waitFor(() => expect(mockFetch).toHaveBeenCalledTimes(2));
  expect(JSON.parse(mockFetch.mock.calls[1][1].body).servers[0].args).toEqual(args);
});

it.each(['broken', '{}', '[1]'])('rejects invalid argument arrays: %s', async (args) => {
  mockFetch.mockResolvedValue(response(config));
  render(<GlobalMcpSettings />);
  await screen.findByText('/tmp/config.toml');
  fireEvent.click(screen.getByRole('button', { name: /MCP Servers.*Add or remove/ }));
  fireEvent.change(screen.getByLabelText('Arguments (JSON array)'), { target: { value: args } });
  fireEvent.click(screen.getByRole('button', { name: 'Save global MCP settings' }));
  expect(await screen.findByRole('alert')).toHaveTextContent('JSON array of strings');
  expect(mockFetch).toHaveBeenCalledTimes(1);
});

it('locks the editor throughout add and refresh, including a failed refresh', async () => {
  let finishAdd!: (value: unknown) => void;
  let finishRefresh!: (value: unknown) => void;
  mockFetch
    .mockResolvedValueOnce(response(config))
    .mockResolvedValueOnce(
      response({
        name: 'new',
        preview_id: 'reviewed',
        plan: { kind: 'url', target: 'https://new.example/mcp', headers: {}, env: {} },
        inputs: [],
        missing: [],
        warnings: [],
        enable_needs_confirmation: false,
      })
    )
    .mockReturnValueOnce(
      new Promise((resolve) => {
        finishAdd = resolve;
      })
    )
    .mockReturnValueOnce(
      new Promise((resolve) => {
        finishRefresh = resolve;
      })
    );
  render(<GlobalMcpSettings />);
  await screen.findByText('/tmp/config.toml');
  fireEvent.change(screen.getByLabelText('Registry ID'), { target: { value: 'example/new' } });
  fireEvent.click(screen.getByRole('button', { name: 'Preview' }));
  await screen.findByText('https://new.example/mcp');
  fireEvent.click(screen.getByRole('button', { name: 'Add and test' }));
  expect(screen.getByRole('switch', { name: 'Auto-Start MCP Servers' })).toBeDisabled();
  await act(async () => finishAdd(response({ status: 'added', name: 'new', mcp_enabled: false })));
  await waitFor(() => expect(mockFetch).toHaveBeenCalledTimes(4));
  expect(screen.getByRole('switch', { name: 'Auto-Start MCP Servers' })).toBeDisabled();
  await act(async () => finishRefresh(response({ error: 'Refresh unavailable' }, false)));
  expect(await screen.findByRole('alert')).toHaveTextContent('Refresh unavailable');
  expect(screen.getByRole('switch', { name: 'Auto-Start MCP Servers' })).toBeDisabled();
  expect(screen.getByRole('button', { name: 'Save global MCP settings' })).toBeDisabled();
  mockFetch.mockResolvedValueOnce(
    response({ ...config, servers: [...config.servers, { ...config.servers[0], name: 'new' }] })
  );
  fireEvent.click(screen.getByRole('button', { name: 'Retry loading MCP settings' }));
  await waitFor(() =>
    expect(screen.getByRole('switch', { name: 'Auto-Start MCP Servers' })).toBeEnabled()
  );
});

it('prevents renaming when typed credentials live outside config.toml', async () => {
  mockFetch.mockResolvedValue(
    response({
      ...config,
      servers: [{ ...config.servers[0], env: {}, headers: {}, has_stored_secrets: true }],
    })
  );
  render(<GlobalMcpSettings />);
  await screen.findByText('/tmp/config.toml');
  fireEvent.click(screen.getByRole('button', { name: /MCP Servers.*Add or remove/ }));
  expect(screen.getByLabelText('Server Name')).toBeDisabled();
});

it('refreshes before unlocking after an uncertain add response', async () => {
  let finishRefresh!: (value: unknown) => void;
  mockFetch
    .mockResolvedValueOnce(response(config))
    .mockResolvedValueOnce(
      response({
        name: 'new',
        preview_id: 'p',
        plan: { kind: 'url', target: 'https://new.example/mcp', headers: {}, env: {} },
        inputs: [],
        missing: [],
        warnings: [],
        enable_needs_confirmation: false,
      })
    )
    .mockRejectedValueOnce(new Error('Connection lost'))
    .mockReturnValueOnce(
      new Promise((resolve) => {
        finishRefresh = resolve;
      })
    );
  render(<GlobalMcpSettings />);
  await screen.findByText('/tmp/config.toml');
  fireEvent.change(screen.getByLabelText('Registry ID'), { target: { value: 'example/new' } });
  fireEvent.click(screen.getByRole('button', { name: 'Preview' }));
  await screen.findByText('https://new.example/mcp');
  fireEvent.click(screen.getByRole('button', { name: 'Add and test' }));
  await waitFor(() => expect(mockFetch).toHaveBeenCalledTimes(4));
  expect(screen.getByRole('switch', { name: 'Auto-Start MCP Servers' })).toBeDisabled();
  await act(async () => finishRefresh(response(config)));
  await waitFor(() =>
    expect(screen.getByRole('switch', { name: 'Auto-Start MCP Servers' })).toBeEnabled()
  );
});

it('lets a conflicted save reload explicitly before saving with the fresh revision', async () => {
  const stale = { ...config, revision: 'old-revision' };
  const fresh = { ...config, revision: 'new-revision' };
  mockFetch
    .mockResolvedValueOnce(response(stale))
    .mockResolvedValueOnce({ ...response({ error: 'Reload before saving' }, false), status: 409 })
    .mockResolvedValueOnce(response(fresh))
    .mockResolvedValueOnce(response(fresh));
  render(<GlobalMcpSettings />);
  await screen.findByText('/tmp/config.toml');
  fireEvent.click(screen.getByRole('switch', { name: 'Auto-Start MCP Servers' }));
  fireEvent.click(screen.getByRole('button', { name: 'Save global MCP settings' }));
  expect(await screen.findByRole('alert')).toHaveTextContent('Reload before saving');
  expect(screen.getByRole('switch', { name: 'Auto-Start MCP Servers' })).toBeChecked();
  expect(mockFetch).toHaveBeenCalledTimes(2);
  fireEvent.click(
    screen.getByRole('button', { name: 'Reload MCP settings (discard unsaved edits)' })
  );
  await waitFor(() =>
    expect(screen.getByRole('switch', { name: 'Auto-Start MCP Servers' })).not.toBeChecked()
  );
  fireEvent.click(screen.getByRole('switch', { name: 'Auto-Start MCP Servers' }));
  fireEvent.click(screen.getByRole('button', { name: 'Save global MCP settings' }));
  await waitFor(() => expect(mockFetch).toHaveBeenCalledTimes(4));
  expect(JSON.parse(mockFetch.mock.calls[3][1].body).revision).toBe('new-revision');
  await waitFor(() => expect(toast.success).toHaveBeenCalled());
});
