import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { observable } from '@legendapp/state';
import { ConversationSettings } from '@/components/ConversationSettings';
import { serverRegistry$ } from '@/stores/servers';

if (typeof global.ResizeObserver === 'undefined') {
  global.ResizeObserver = class {
    observe() {}
    unobserve() {}
    disconnect() {}
  } as unknown as typeof ResizeObserver;
}

const mockPrimaryDelete = jest.fn().mockResolvedValue(undefined);
const mockSecondaryDelete = jest.fn().mockResolvedValue(undefined);
const mockPrimary = {
  baseUrl: 'http://localhost:5700',
  deleteConversation: mockPrimaryDelete,
  getChatConfig: jest.fn(),
  updateChatConfig: jest.fn(),
};
const mockSecondary = {
  baseUrl: 'http://localhost:5701',
  deleteConversation: mockSecondaryDelete,
};

jest.mock('@/contexts/ApiContext', () => ({
  useApi: () => ({
    api: mockPrimary,
    getClient: (id?: string) => (id === 'server-2' ? mockSecondary : mockPrimary),
    isConnected$: observable(true),
  }),
}));
jest.mock('@/stores/serverClients', () => ({
  getClientForServer: (id: string) => (id === 'server-2' ? mockSecondary : null),
}));
jest.mock('@tanstack/react-query', () => ({
  ...jest.requireActual('@tanstack/react-query'),
  useQueryClient: () => ({ invalidateQueries: jest.fn() }),
}));
jest.mock('sonner', () => ({ toast: { success: jest.fn(), error: jest.fn() } }));
jest.mock('@/hooks/useConversationSettings', () => {
  // eslint-disable-next-line @typescript-eslint/no-require-imports
  const { useForm } = require('react-hook-form');
  return {
    useConversationSettings: () => ({
      form: useForm({
        defaultValues: {
          chat: {
            name: 'x',
            model: 'm',
            tools: [],
            tool_format: 'markdown',
            stream: true,
            interactive: false,
            workspace: '/tmp',
            system_prompt: '',
            env: [],
          },
          mcp: { enabled: false, auto_start: false, servers: [] },
        },
      }),
      toolFields: { fields: [] },
      envFields: { fields: [] },
      serverFields: { fields: [] },
      onSubmit: jest.fn(),
      chatConfig: { chat: { name: 'x' }, env: {}, mcp: { servers: [] } },
      configError: null,
      isLoadingConfig: false,
    }),
  };
});
jest.mock('@/components/SessionCostSummary', () => ({ SessionCostSummary: () => null }));
jest.mock('@/components/ModelPicker', () => ({ ModelPickerField: () => null }));
jest.mock('@/components/settings/EnvironmentVariables', () => ({
  EnvironmentVariables: () => null,
}));
jest.mock('@/components/settings/ToolsConfiguration', () => ({ ToolsConfiguration: () => null }));
jest.mock('@/components/settings/McpConfiguration', () => ({ McpConfiguration: () => null }));

test('Settings > Delete for a secondary-server conversation deletes on that server', async () => {
  serverRegistry$.set({
    servers: [
      {
        id: 'server-1',
        name: 'Local',
        baseUrl: 'http://localhost:5700',
        authToken: null,
        useAuthToken: false,
        isPreset: true,
        createdAt: 0,
        lastUsedAt: 0,
      },
      {
        id: 'server-2',
        name: 'Remote',
        baseUrl: 'http://localhost:5701',
        authToken: null,
        useAuthToken: false,
        isPreset: false,
        createdAt: 0,
        lastUsedAt: 0,
      },
    ],
    activeServerId: 'server-1',
    connectedServerIds: ['server-1', 'server-2'],
  } as any);

  render(
    <MemoryRouter initialEntries={['/chat/chat-1?server=server-2']}>
      <ConversationSettings conversationId="chat-1" serverId="server-2" />
    </MemoryRouter>
  );
  fireEvent.click(screen.getByRole('button', { name: /^delete$/i }));
  const dialog = await screen.findByRole('dialog');
  fireEvent.click(
    Array.from(dialog.querySelectorAll('button')).find((b) => b.textContent === 'Delete')!
  );
  await waitFor(() =>
    expect(mockPrimaryDelete.mock.calls.length + mockSecondaryDelete.mock.calls.length).toBe(1)
  );
  // The primary server's same-ID conversation must never be touched.
  expect(mockPrimaryDelete).not.toHaveBeenCalled();
  expect(mockSecondaryDelete).toHaveBeenCalledWith('chat-1');
});
