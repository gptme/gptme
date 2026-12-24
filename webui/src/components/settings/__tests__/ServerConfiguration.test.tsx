import '@testing-library/jest-dom';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { ServerConfiguration } from '../ServerConfiguration';
import { TooltipProvider } from '@/components/ui/tooltip';
import { addServer, disconnectServer, removeServer } from '@/stores/servers';
import { toast } from 'sonner';

const mockRegistry = {
  servers: [
    {
      id: 'local',
      name: 'Local',
      baseUrl: 'http://127.0.0.1:5700',
      authToken: null,
      useAuthToken: false,
      isPreset: true,
      createdAt: 1,
      lastUsedAt: 1,
    },
  ],
  activeServerId: 'local',
  connectedServerIds: ['local'],
};

const mockConnect = jest.fn(() => Promise.resolve());
const mockSwitchServer = jest.fn(() => Promise.resolve());

jest.mock('@/contexts/ApiContext', () => ({
  useApi: () => ({
    connect: mockConnect,
    switchServer: mockSwitchServer,
  }),
}));

let mockIsEmbedded = false;
jest.mock('@/contexts/EmbeddedContext', () => ({
  useEmbeddedContext: () => ({ isEmbedded: mockIsEmbedded }),
}));

jest.mock('@/hooks/useUserSettings', () => ({
  useUserSettings: () => ({ settings: null }),
}));

jest.mock('@/stores/servers', () => ({
  serverRegistry$: { get: () => mockRegistry },
  addServer: jest.fn(),
  updateServer: jest.fn(),
  removeServer: jest.fn(),
  connectServer: jest.fn(),
  disconnectServer: jest.fn(),
}));

jest.mock('@/stores/serverClients', () => ({
  getClientForServer: jest.fn(() => null),
}));

jest.mock('@legendapp/state/react', () => ({
  use$: (obs: { get: () => unknown } | null) => (obs ? obs.get() : null),
}));

jest.mock('../ConfigFileEditor', () => ({ ConfigFileEditor: () => null }));
jest.mock('../ServerDefaultModelSettings', () => ({ ServerDefaultModelSettings: () => null }));
jest.mock('../ServerApiKeySettings', () => ({ ServerApiKeySettings: () => null }));
jest.mock('../ServerProviderHealthSettings', () => ({ ServerProviderHealthSettings: () => null }));

jest.mock('sonner', () => ({
  toast: { success: jest.fn(), error: jest.fn() },
}));

describe('ServerConfiguration', () => {
  it('focuses and marks the server URL invalid when submitted empty', async () => {
    const user = userEvent.setup();
    render(
      <TooltipProvider>
        <ServerConfiguration />
      </TooltipProvider>
    );

    await user.click(screen.getByRole('button', { name: 'Add Server' }));
    fireEvent.click(screen.getByRole('button', { name: 'Add & Connect' }));

    const urlInput = screen.getByRole('textbox', { name: 'Server URL' });
    await waitFor(() => expect(urlInput).toHaveFocus());
    expect(urlInput).toHaveAttribute('aria-invalid', 'true');
    expect(urlInput).toHaveAccessibleDescription('Server URL is required');
  });

  it('masks the prefilled auth token in the edit form', async () => {
    const server = mockRegistry.servers[0] as { authToken: string | null; useAuthToken: boolean };
    const original = { authToken: server.authToken, useAuthToken: server.useAuthToken };
    server.authToken = 'super-secret-token';
    server.useAuthToken = true;
    try {
      const user = userEvent.setup();
      const { container } = render(
        <TooltipProvider>
          <ServerConfiguration />
        </TooltipProvider>
      );

      await user.click(container.querySelector('svg.lucide-pencil')!.closest('button')!);

      const input = (await screen.findByLabelText('User Token')) as HTMLInputElement;
      expect(input.value).toBe('super-secret-token');
      expect(input).toHaveAttribute('type', 'password');
      expect(input).toHaveAttribute('autocomplete', 'new-password');
    } finally {
      Object.assign(server, original);
    }
  });

  describe('in a hosted embed', () => {
    beforeEach(() => {
      mockIsEmbedded = true;
      jest.clearAllMocks();
    });
    afterEach(() => {
      mockIsEmbedded = false;
      mockRegistry.servers.splice(1);
      mockRegistry.connectedServerIds.splice(1);
      mockRegistry.activeServerId = 'local';
      jest.mocked(removeServer).mockReset();
    });

    it('does not offer the implicit Local preset as a primary server', () => {
      render(
        <TooltipProvider>
          <ServerConfiguration />
        </TooltipProvider>
      );

      expect(screen.queryByRole('button', { name: 'Set Local as primary server' })).toBeNull();
    });

    it('refuses to disconnect the only listed server', async () => {
      mockRegistry.servers.push({
        ...mockRegistry.servers[0],
        id: 'cloud',
        name: 'Cloud',
        baseUrl: 'https://fleet.example.com',
        isPreset: false,
      });
      mockRegistry.connectedServerIds.push('cloud');
      const user = userEvent.setup();
      render(
        <TooltipProvider>
          <ServerConfiguration />
        </TooltipProvider>
      );

      // The row's first nested button toggles the connection.
      const row = screen.getByRole('button', { name: 'Set Cloud as primary server' });
      await user.click(within(row).getAllByRole('button')[0]);

      expect(disconnectServer).not.toHaveBeenCalled();
      expect(toast.error).toHaveBeenCalledWith('At least one server must be connected');
    });

    it('keeps the active connection when removal of the last listed server is refused', async () => {
      mockRegistry.servers.push({
        ...mockRegistry.servers[0],
        id: 'cloud',
        name: 'Cloud',
        baseUrl: 'https://fleet.example.com',
        isPreset: false,
      });
      mockRegistry.connectedServerIds.push('cloud');
      mockRegistry.activeServerId = 'cloud';
      jest.mocked(removeServer).mockImplementation(() => {
        throw new Error('Cannot remove the last server');
      });
      const user = userEvent.setup();
      render(
        <TooltipProvider>
          <ServerConfiguration />
        </TooltipProvider>
      );

      const row = screen.getByRole('button', { name: 'Set Cloud as primary server' });
      await user.click(within(row).getAllByRole('button')[2]);
      await user.click(within(row).getByRole('button', { name: 'Confirm' }));

      expect(removeServer).toHaveBeenCalledWith('cloud');
      expect(toast.error).toHaveBeenCalledWith('Cannot remove the last server');
      expect(toast.success).not.toHaveBeenCalled();
      expect(mockConnect).not.toHaveBeenCalled();
      expect(mockSwitchServer).not.toHaveBeenCalled();
      expect(screen.getByRole('button', { name: 'Set Cloud as primary server' })).toHaveAttribute(
        'aria-pressed',
        'true'
      );
    });

    it('connects when adding the Local URL returns the already-primary server', async () => {
      jest.mocked(addServer).mockReturnValue(mockRegistry.servers[0]);
      const user = userEvent.setup();
      render(
        <TooltipProvider>
          <ServerConfiguration />
        </TooltipProvider>
      );

      await user.click(screen.getByRole('button', { name: 'Add Server' }));
      await user.type(screen.getByRole('textbox', { name: 'Server URL' }), 'http://127.0.0.1:5700');
      await user.click(screen.getByRole('button', { name: 'Add & Connect' }));

      await waitFor(() => expect(mockConnect).toHaveBeenCalledWith(undefined, 'local'));
      expect(mockSwitchServer).not.toHaveBeenCalled();
    });
  });
});
