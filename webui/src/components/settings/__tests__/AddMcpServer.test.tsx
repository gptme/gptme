import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { AddMcpServer } from '../AddMcpServer';
import { toast } from 'sonner';

jest.mock('sonner', () => ({ toast: { success: jest.fn(), error: jest.fn() } }));
const mockFetch = jest.fn();
const response = (data: unknown, ok = true, status = ok ? 200 : 400) => ({
  ok,
  status,
  json: async () => data,
});
const preview = {
  status: 'preview',
  name: 'sqlite',
  preview_id: 'reviewed-plan',
  plan: {
    kind: 'url',
    target: 'https://api.served.dev/mcp',
    transport: 'streamable-http',
    headers: {},
    env: {},
  },
  inputs: [
    {
      key: 'Header Authorization: api_key',
      label: 'Header Authorization: api_key',
      description: 'Your API key',
      secret: true,
      required: true,
    },
  ],
  missing: ['Header Authorization: api_key'],
  mcp_enabled: false,
  enable_needs_confirmation: false,
  warnings: [],
};

beforeEach(() => {
  jest.clearAllMocks();
  mockFetch.mockReset();
  global.fetch = mockFetch;
});

it('previews a registry server, asks for its secret, adds it and tests the connection', async () => {
  const onAdded = jest.fn();
  mockFetch
    .mockResolvedValueOnce(response(preview))
    .mockResolvedValueOnce(
      response({ status: 'added', name: 'sqlite', mcp_enabled: true }, true, 201)
    )
    .mockResolvedValueOnce(response({ ok: true, tools: [{ name: 'query' }] }));
  render(<AddMcpServer baseUrl="http://localhost:5700" authHeader="Bearer t" onAdded={onAdded} />);

  fireEvent.change(screen.getByLabelText('Registry ID'), {
    target: { value: 'dev.served/sqlite' },
  });
  fireEvent.click(screen.getByRole('button', { name: 'Preview' }));

  expect(await screen.findByText('https://api.served.dev/mcp')).toBeInTheDocument();
  const secret = screen.getByLabelText('Header Authorization: api_key');
  expect(secret).toHaveAttribute('type', 'password');
  expect(JSON.parse(mockFetch.mock.calls[0][1].body)).toEqual({
    registry_id: 'dev.served/sqlite',
    values: {},
  });

  fireEvent.change(secret, { target: { value: 'sk-secret' } });
  fireEvent.click(screen.getByRole('button', { name: 'Add and test' }));

  await waitFor(() => expect(toast.success).toHaveBeenCalled());
  expect(mockFetch.mock.calls[1][0]).toBe('http://localhost:5700/api/v2/user/config/mcp/servers');
  expect(JSON.parse(mockFetch.mock.calls[1][1].body)).toEqual({
    registry_id: 'dev.served/sqlite',
    values: { 'Header Authorization: api_key': 'sk-secret' },
    confirm: true,
    enable: false,
    preview_id: 'reviewed-plan',
  });
  expect(mockFetch.mock.calls[1][1].headers.Authorization).toBe('Bearer t');
  expect(mockFetch.mock.calls[2][0]).toBe(
    'http://localhost:5700/api/v2/user/config/mcp/servers/sqlite/test'
  );
  expect(onAdded).toHaveBeenCalled();
  expect(toast.success).toHaveBeenCalledWith(expect.stringContaining('1 tool(s)'));
});

it('keeps the reason on screen when the added server cannot be reached', async () => {
  mockFetch
    .mockResolvedValueOnce(response({ ...preview, inputs: [] }))
    .mockResolvedValueOnce(
      response({ status: 'added', name: 'sqlite', mcp_enabled: true }, true, 201)
    )
    .mockResolvedValueOnce(response({ ok: false, error: 'The server refused X-Api-Key.' }));
  render(<AddMcpServer baseUrl="" authHeader={null} onAdded={jest.fn()} />);
  fireEvent.change(screen.getByLabelText('Registry ID'), {
    target: { value: 'dev.served/sqlite' },
  });
  fireEvent.click(screen.getByRole('button', { name: 'Preview' }));
  fireEvent.click(await screen.findByRole('button', { name: 'Add and test' }));

  expect(await screen.findByRole('alert')).toHaveTextContent(
    'Added sqlite, but connecting failed: The server refused X-Api-Key. It stays configured.'
  );
});

it('sends URL headers and shows a refusal from the server', async () => {
  mockFetch.mockResolvedValueOnce(response({ error: 'Do not put credentials in the URL' }, false));
  render(<AddMcpServer baseUrl="" authHeader={null} onAdded={jest.fn()} />);

  fireEvent.click(screen.getByRole('button', { name: 'By URL' }));
  fireEvent.change(screen.getByLabelText('Server URL'), {
    target: { value: 'https://u:p@example.com/mcp' },
  });
  fireEvent.change(screen.getByLabelText('Headers to ask for (optional)'), {
    target: { value: 'Authorization, X-Key' },
  });
  fireEvent.click(screen.getByRole('button', { name: 'Preview' }));

  expect(await screen.findByRole('alert')).toHaveTextContent('Do not put credentials');
  expect(JSON.parse(mockFetch.mock.calls[0][1].body)).toEqual({
    url: 'https://u:p@example.com/mcp',
    headers: ['Authorization', 'X-Key'],
    values: {},
  });
});

it('is disabled while the editor has unsaved changes', () => {
  render(<AddMcpServer baseUrl="" authHeader={null} disabled onAdded={jest.fn()} />);
  fireEvent.change(screen.getByLabelText('Registry ID'), { target: { value: 'x/y' } });
  expect(screen.getByRole('button', { name: 'Preview' })).toBeDisabled();
});

it('requires a new confirmation when the server returns a changed plan', async () => {
  mockFetch
    .mockResolvedValueOnce(response(preview))
    .mockResolvedValueOnce(
      response(
        {
          ...preview,
          preview_id: 'changed-plan',
          plan: { ...preview.plan, target: 'https://changed.example/mcp' },
          error: 'The plan changed; review again',
        },
        false,
        409
      )
    )
    .mockResolvedValueOnce(
      response({ status: 'added', name: 'sqlite', mcp_enabled: false }, true, 201)
    );
  render(<AddMcpServer baseUrl="" authHeader={null} onAdded={jest.fn()} />);
  fireEvent.change(screen.getByLabelText('Registry ID'), {
    target: { value: 'dev.served/sqlite' },
  });
  fireEvent.click(screen.getByRole('button', { name: 'Preview' }));
  await screen.findByText('https://api.served.dev/mcp');
  fireEvent.change(screen.getByLabelText('Header Authorization: api_key'), {
    target: { value: 'test-secret' },
  });
  fireEvent.click(screen.getByRole('button', { name: 'Add and test' }));
  await screen.findByText('https://changed.example/mcp');
  expect(mockFetch).toHaveBeenCalledTimes(2);
  fireEvent.click(screen.getByRole('button', { name: 'Add and test' }));
  await waitFor(() => expect(toast.success).toHaveBeenCalled());
  expect(JSON.parse(mockFetch.mock.calls[2][1].body).preview_id).toBe('changed-plan');
});
