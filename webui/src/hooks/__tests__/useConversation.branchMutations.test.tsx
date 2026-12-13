import { observable } from '@legendapp/state';
import { act, renderHook, waitFor } from '@testing-library/react';
import { useApi } from '@/contexts/ApiContext';
import { conversations$, initConversation } from '@/stores/conversations';
import { useConversation } from '../useConversation';
import type { Message } from '@/types/conversation';

jest.mock('@/contexts/ApiContext', () => ({ useApi: jest.fn() }));
jest.mock('@/stores/serverClients', () => ({ getClientForServer: jest.fn(() => null) }));
jest.mock('@/components/ui/use-toast', () => ({ useToast: () => ({ toast: jest.fn() }) }));
jest.mock('@/utils/audio', () => ({ playChime: jest.fn().mockResolvedValue(undefined) }));
jest.mock('@/utils/notifications', () => ({
  notifyGenerationComplete: jest.fn().mockResolvedValue(undefined),
  notifyToolConfirmation: jest.fn().mockResolvedValue(undefined),
}));

const message = (role: Message['role'], content: string, timestamp: string): Message => ({
  role,
  content,
  timestamp,
});

describe('positional mutations while viewing a non-main branch', () => {
  const A = message('user', 'A: first prompt', '2026-01-01T00:00:00Z');
  const B = message('assistant', 'B: main reply (keep!)', '2026-01-01T00:00:02Z');
  const C = message('user', 'C: main follow-up', '2026-01-01T00:00:03Z');
  const X = message('assistant', 'X: old backup reply', '2026-01-01T00:00:01Z');

  type ServerState = {
    main: Message[];
    backup: Message[];
    deleteMessage: jest.Mock;
    editMessage: jest.Mock;
  };

  const makeClient = (server: ServerState) => ({
    subscribeToEvents: jest.fn().mockResolvedValue(undefined),
    getChatConfig: jest.fn().mockResolvedValue(null),
    getConversation: jest.fn(),
    closeEventStream: jest.fn(),
    waitForConversationCreation: jest.fn().mockResolvedValue(undefined),
    resyncLogAfterReconnect: jest.fn().mockResolvedValue(undefined),
    reconcileLateUploadOrder: jest.fn().mockResolvedValue(undefined),
    deleteMessage: server.deleteMessage,
    editMessage: server.editMessage,
  });

  const renderBackupView = async (client: ReturnType<typeof makeClient>) => {
    (useApi as jest.Mock).mockReturnValue({
      getClient: () => client,
      isConnected$: observable(true),
    });
    conversations$.set(new Map());
    initConversation('c1', {
      id: 'c1',
      name: 'c1',
      log: [A, B, C],
      logfile: 'c1',
      branches: { main: [A, B, C], backup: [A, X] },
      workspace: '.',
    });

    const { result } = renderHook(() => useConversation('c1'));
    await waitFor(() => expect(client.subscribeToEvents).toHaveBeenCalled());
    act(() => result.current.switchBranch('backup'));
    expect(
      conversations$
        .get('c1')!
        .data.log.get()
        .map((m) => m.content)
    ).toEqual([A.content, X.content]);
    return result;
  };

  it('deletes the displayed backup message instead of main at the same index', async () => {
    const server: ServerState = {
      main: [A, B, C],
      backup: [A, X],
      deleteMessage: jest.fn(),
      editMessage: jest.fn(),
    };
    server.deleteMessage.mockImplementation(
      async (_id: string, index: number, branch: 'main' | 'backup' = 'main') => {
        server[branch] = server[branch].filter((_m: Message, i: number) => i !== index);
        return { log: server[branch], branches: { main: server.main, backup: server.backup } };
      }
    );
    const client = makeClient(server);
    const result = await renderBackupView(client);

    await act(async () => {
      await result.current.deleteMessage(1);
    });

    expect(server.main.map((m) => m.content)).toContain(B.content);
    expect(server.backup.map((m) => m.content)).toEqual([A.content]);
    expect(server.deleteMessage).toHaveBeenCalledWith('c1', 1, 'backup');
  });

  it('edits the displayed backup message instead of main at the same index', async () => {
    const server: ServerState = {
      main: [A, B, C],
      backup: [A, X],
      deleteMessage: jest.fn(),
      editMessage: jest.fn(),
    };
    server.editMessage.mockImplementation(
      async (
        _id: string,
        index: number,
        content?: string,
        _truncate?: boolean,
        _files?: string[],
        branch: 'main' | 'backup' = 'main'
      ) => {
        if (content !== undefined) {
          server[branch] = server[branch].map((m: Message, i: number) =>
            i === index ? { ...m, content } : m
          );
        }
        return { log: server[branch], branches: { main: server.main, backup: server.backup } };
      }
    );
    const client = makeClient(server);
    const result = await renderBackupView(client);

    await act(async () => {
      await result.current.editMessage(1, 'X: revised backup reply');
    });

    expect(server.main.map((m) => m.content)).toContain(B.content);
    expect(server.backup.map((m) => m.content)).toEqual([A.content, 'X: revised backup reply']);
    expect(server.editMessage).toHaveBeenCalledWith(
      'c1',
      1,
      'X: revised backup reply',
      false,
      undefined,
      'backup'
    );
  });
});
