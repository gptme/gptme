import '@testing-library/jest-dom';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { ServerApiKeySettings } from '../ServerApiKeySettings';
import { setupWizard$ } from '@/stores/setupWizard';

const mockSuccess = jest.fn();
const mockError = jest.fn();
const mockFetch = jest.fn();
const mockRefetch = jest.fn();
let mockProviderSource = 'config.local.toml';
let mockLlmProxyConfigured = false;
let mockSettingsLoading = false;
let mockSettingsError: string | null = null;
let mockSettingsUnavailable = false;
let mockDefaultModel: string | null = null;

jest.mock('@/contexts/ApiContext', () => ({
  useApi: () => ({
    api: {
      baseUrl: 'http://127.0.0.1:5700',
      authHeader: 'Bearer test-token',
    },
  }),
}));

jest.mock('@/hooks/useModels', () => ({
  useModels: () => ({
    models: [
      {
        id: 'anthropic/claude-sonnet-4-7',
        provider: 'anthropic',
        model: 'claude-sonnet-4-7',
      },
      {
        id: 'openai/gpt-4.1',
        provider: 'openai',
        model: 'gpt-4.1',
      },
    ],
    recommendedModels: ['anthropic/claude-sonnet-4-7'],
    isLoading: false,
    error: null,
  }),
}));

jest.mock('@/hooks/useUserSettings', () => ({
  useUserSettings: () => ({
    settings: mockSettingsUnavailable
      ? null
      : {
          providers_configured: ['anthropic'],
          provider_sources: {
            anthropic: {
              auth_source: 'ANTHROPIC_API_KEY',
              effective_source: mockProviderSource,
            },
          },
          llm_proxy_configured: mockLlmProxyConfigured,
          default_model: mockDefaultModel,
          default_model_source: 'config.toml',
          config_files: {
            config_path: '~/.config/gptme/config.toml',
            local_config_path: '~/.config/gptme/config.local.toml',
            local_config_exists: true,
            write_target: '~/.config/gptme/config.toml',
            local_overrides_main: true,
          },
        },
    isLoading: mockSettingsLoading,
    error: mockSettingsError,
    refetch: mockRefetch,
  }),
}));

jest.mock('@/components/ui/button', () => ({
  Button: ({ children, ...props }: React.ButtonHTMLAttributes<HTMLButtonElement>) => (
    <button {...props}>{children}</button>
  ),
}));

jest.mock('@/components/ui/input', () => ({
  Input: (props: React.InputHTMLAttributes<HTMLInputElement>) => <input {...props} />,
}));

jest.mock('@/components/ui/label', () => ({
  Label: ({
    children,
    ...props
  }: React.LabelHTMLAttributes<HTMLLabelElement> & { children: React.ReactNode }) => (
    <label {...props}>{children}</label>
  ),
}));

jest.mock('sonner', () => ({
  toast: {
    success: (...args: unknown[]) => mockSuccess(...args),
    error: (...args: unknown[]) => mockError(...args),
  },
}));

describe('ServerApiKeySettings', () => {
  beforeEach(() => {
    mockFetch.mockReset();
    mockSuccess.mockReset();
    mockError.mockReset();
    mockRefetch.mockReset();
    mockProviderSource = 'config.local.toml';
    mockLlmProxyConfigured = false;
    mockSettingsLoading = false;
    mockSettingsError = null;
    mockSettingsUnavailable = false;
    mockDefaultModel = null;
    Object.defineProperty(window, 'fetch', {
      writable: true,
      value: mockFetch,
    });
  });

  it('saves provider API keys through the server API', async () => {
    mockFetch.mockResolvedValue({
      ok: true,
      json: async () => ({
        status: 'ok',
        provider: 'anthropic',
        env_var: 'ANTHROPIC_API_KEY',
        restart_required: true,
      }),
    });

    const statusVersion = setupWizard$.providerStatusVersion.get();
    render(<ServerApiKeySettings />);

    fireEvent.change(screen.getByLabelText(/api key/i), {
      target: { value: '  sk-ant-test-key  ' },
    });
    fireEvent.click(screen.getByRole('button', { name: /save api key/i }));

    await waitFor(() => {
      expect(mockFetch).toHaveBeenCalledWith('http://127.0.0.1:5700/api/v2/user/api-key', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: 'Bearer test-token',
        },
        body: JSON.stringify({
          provider: 'anthropic',
          api_key: 'sk-ant-test-key',
          model: 'anthropic/claude-sonnet-4-7',
        }),
      });
    });

    expect(mockSuccess).toHaveBeenCalledWith('API key saved. Restart the server to apply it.');
    expect(mockRefetch).toHaveBeenCalled();
    // Lets the start page drop "Provider setup required".
    expect(setupWizard$.providerStatusVersion.get()).toBe(statusVersion + 1);
  });

  it('keeps the current default model unless the user picks another', async () => {
    mockDefaultModel = 'openai/gpt-4.1';
    mockFetch.mockResolvedValue({ ok: true, json: async () => ({ restart_required: false }) });
    render(<ServerApiKeySettings />);
    const save = async (key: string) => {
      fireEvent.change(screen.getByLabelText(/api key/i), { target: { value: key } });
      fireEvent.click(screen.getByRole('button', { name: /save api key/i }));
      await waitFor(() => expect(screen.getByLabelText(/api key/i)).toHaveValue(''));
      return JSON.parse(mockFetch.mock.calls.at(-1)[1].body);
    };

    expect(screen.getByLabelText(/default model/i)).toHaveDisplayValue('Keep openai/gpt-4.1');
    expect(await save('sk-ant-1')).toEqual({ provider: 'anthropic', api_key: 'sk-ant-1' });

    fireEvent.change(screen.getByLabelText(/default model/i), {
      target: { value: 'anthropic/claude-sonnet-4-7' },
    });
    expect(await save('sk-ant-2')).toMatchObject({ model: 'anthropic/claude-sonnet-4-7' });
  });

  it('keeps the current default model when the settings arrive after the models', async () => {
    mockSettingsUnavailable = true;
    mockSettingsLoading = true;
    mockFetch.mockResolvedValue({ ok: true, json: async () => ({ restart_required: false }) });
    const { rerender } = render(<ServerApiKeySettings />);

    mockSettingsUnavailable = false;
    mockSettingsLoading = false;
    mockDefaultModel = 'openai/gpt-4.1';
    rerender(<ServerApiKeySettings />);
    fireEvent.change(screen.getByLabelText(/api key/i), { target: { value: 'sk-ant-1' } });
    fireEvent.click(screen.getByRole('button', { name: /save api key/i }));

    await waitFor(() => expect(mockFetch).toHaveBeenCalled());
    expect(JSON.parse(mockFetch.mock.calls[0][1].body)).toEqual({
      provider: 'anthropic',
      api_key: 'sk-ant-1',
    });
  });

  it('shows configured provider source details', () => {
    render(<ServerApiKeySettings />);

    expect(screen.getByText(/already configured/i)).toBeInTheDocument();
    expect(
      screen.getByText('Configured via config.local.toml (ANTHROPIC_API_KEY)')
    ).toBeInTheDocument();
  });

  it('shows runtime defaults as a configured provider source', () => {
    mockProviderSource = 'config.runtime.toml';

    render(<ServerApiKeySettings />);

    expect(
      screen.getByText('Configured via config.runtime.toml (ANTHROPIC_API_KEY)')
    ).toBeInTheDocument();
  });

  it('hides the key form on managed instances that use the LLM proxy', () => {
    mockLlmProxyConfigured = true;

    render(<ServerApiKeySettings />);

    expect(screen.getByText(/managed by the platform/i)).toBeInTheDocument();
    expect(screen.queryByLabelText(/api key/i)).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /save api key/i })).not.toBeInTheDocument();
  });

  it('keeps the form hidden while settings load, then shows the managed note', () => {
    mockSettingsUnavailable = true;
    mockSettingsLoading = true;
    const { rerender } = render(<ServerApiKeySettings />);

    expect(screen.queryByLabelText(/api key/i)).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /save api key/i })).not.toBeInTheDocument();
    expect(screen.getByText(/loading provider settings/i)).toBeInTheDocument();

    mockSettingsUnavailable = false;
    mockSettingsLoading = false;
    mockLlmProxyConfigured = true;
    rerender(<ServerApiKeySettings />);

    expect(screen.getByText(/managed by the platform/i)).toBeInTheDocument();
    expect(screen.queryByLabelText(/api key/i)).not.toBeInTheDocument();
  });

  it('keeps the form hidden on settings failure and offers a retry', () => {
    mockSettingsUnavailable = true;
    mockSettingsError = 'Failed to fetch user settings';
    render(<ServerApiKeySettings />);

    expect(screen.queryByLabelText(/api key/i)).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /save api key/i })).not.toBeInTheDocument();
    expect(screen.getByText(/could not load provider settings/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /retry/i }));
    expect(mockRefetch).toHaveBeenCalledTimes(1);
    expect(mockFetch).not.toHaveBeenCalled();
  });

  it('does not offer key entry without a settings response', () => {
    mockSettingsUnavailable = true;
    render(<ServerApiKeySettings />);

    expect(screen.queryByLabelText(/api key/i)).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /save api key/i })).not.toBeInTheDocument();
  });

  it('toasts nested API error objects instead of [object Object]', async () => {
    mockFetch.mockResolvedValue({
      ok: false,
      json: async () => ({ error: { message: 'Cannot retrieve provider settings' } }),
    });

    render(<ServerApiKeySettings />);

    fireEvent.change(screen.getByLabelText(/api key/i), {
      target: { value: 'sk-or-test-key' },
    });
    fireEvent.click(screen.getByRole('button', { name: /save api key/i }));

    await waitFor(() => {
      expect(mockError).toHaveBeenCalledWith('Cannot retrieve provider settings');
    });
    expect(mockError).not.toHaveBeenCalledWith('[object Object]');
  });
});
