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
    step: jest.fn().mockResolvedValue(undefined),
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
      await result.current.editMessage(0, 'A: revised backup prompt');
    });

    expect(server.main.map((m) => m.content)).toEqual([A.content, B.content, C.content]);
    expect(server.backup.map((m) => m.content)).toEqual(['A: revised backup prompt', X.content]);
    expect(server.editMessage).toHaveBeenCalledWith(
      'c1',
      0,
      'A: revised backup prompt',
      false,
      undefined,
      'backup'
    );
  });

  it('truncates and regenerates on the same backup branch', async () => {
    const server: ServerState = {
      main: [A, B, C],
      backup: [A, X],
      deleteMessage: jest.fn(),
      editMessage: jest.fn().mockResolvedValue({
        log: [A],
        branches: { main: [A, B, C], backup: [A] },
      }),
    };
    const client = makeClient(server);
    const result = await renderBackupView(client);

    await act(async () => {
      await result.current.regenerateMessage(1);
    });

    expect(server.editMessage).toHaveBeenCalledWith('c1', 0, undefined, true, undefined, 'backup');
    expect(client.step.mock.calls[0]?.slice(0, 4)).toEqual(['c1', undefined, true, 'backup']);
  });

  it('does not overwrite or regenerate main if the user switches during backup truncation', async () => {
    const response = { log: [A], branches: { main: [A, B, C], backup: [A] } };
    let resolveEdit!: (value: typeof response) => void;
    const editResponse = new Promise<typeof response>((resolve) => {
      resolveEdit = resolve;
    });
    const server: ServerState = {
      main: [A, B, C],
      backup: [A, X],
      deleteMessage: jest.fn(),
      editMessage: jest.fn().mockReturnValue(editResponse),
    };
    const client = makeClient(server);
    const result = await renderBackupView(client);
    let regenerate!: Promise<void>;

    act(() => {
      regenerate = result.current.regenerateMessage(1);
      result.current.switchBranch('main');
    });
    await act(async () => {
      resolveEdit(response);
      await regenerate;
    });

    expect(server.editMessage).toHaveBeenCalledWith('c1', 0, undefined, true, undefined, 'backup');
    expect(conversations$.get('c1')?.data.log.peek()).toEqual([A, B, C]);
    expect(conversations$.get('c1')?.data.branches.peek().backup).toEqual([A]);
    expect(client.step).not.toHaveBeenCalled();
  });
});
