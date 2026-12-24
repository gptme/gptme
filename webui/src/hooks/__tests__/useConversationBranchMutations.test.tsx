import { observable } from '@legendapp/state';
import { act, renderHook, waitFor } from '@testing-library/react';
import { useApi } from '@/contexts/ApiContext';
import { conversations$, initConversation } from '@/stores/conversations';
import { useConversation } from '@/hooks/useConversation';
import type { Message } from '@/types/conversation';

jest.mock('@/contexts/ApiContext', () => ({ useApi: jest.fn() }));
jest.mock('@/stores/serverClients', () => ({ getClientForServer: jest.fn(() => null) }));

const mockToast = jest.fn();
jest.mock('@/components/ui/use-toast', () => ({ useToast: () => ({ toast: mockToast }) }));
jest.mock('@/utils/audio', () => ({ playChime: jest.fn().mockResolvedValue(undefined) }));
jest.mock('@/utils/notifications', () => ({
  notifyGenerationComplete: jest.fn().mockResolvedValue(undefined),
  notifyToolConfirmation: jest.fn().mockResolvedValue(undefined),
}));

const m = (role: Message['role'], content: string, ts: string): Message => ({
  role,
  content,
  timestamp: ts,
});

// #6147: the edit/delete/rerun/regenerate endpoints take a bare index and the
// server applies it to main. While a backup branch is shown, that index names
// a message the user never saw, so these actions must not reach the server.
describe('positional mutations while viewing a non-main branch', () => {
  const A = m('user', 'A: first prompt', '2026-01-01T00:00:00Z');
  const B = m('assistant', 'B: main reply (keep!)', '2026-01-01T00:00:02Z');
  const C = m('user', 'C: main follow-up', '2026-01-01T00:00:03Z');
  const X = m('assistant', 'X: old backup reply', '2026-01-01T00:00:01Z');

  let serverMain: Message[];
  let client: Record<string, jest.Mock>;

  beforeEach(() => {
    mockToast.mockClear();
    serverMain = [A, B, C];
    const backup: Message[] = [A, X];
    client = {
      subscribeToEvents: jest.fn().mockResolvedValue(undefined),
      getChatConfig: jest.fn().mockResolvedValue(null),
      getConversation: jest.fn(),
      closeEventStream: jest.fn(),
      waitForConversationCreation: jest.fn().mockResolvedValue(undefined),
      resyncLogAfterReconnect: jest.fn().mockResolvedValue(undefined),
      reconcileLateUploadOrder: jest.fn().mockResolvedValue(undefined),
      deleteMessage: jest.fn(async (_id: string, index: number) => {
        serverMain = serverMain.filter((_, i) => i !== index);
        return { log: serverMain, branches: { main: serverMain, backup } };
      }),
      editMessage: jest.fn(async (_id: string, index: number, content?: string) => {
        serverMain = serverMain.map((msg, i) =>
          i === index && content ? { ...msg, content } : msg
        );
        return { log: serverMain, branches: { main: serverMain, backup } };
      }),
    };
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
      branches: { main: [A, B, C], backup },
      workspace: '.',
    });
  });

  const renderOnBackup = async () => {
    const hook = renderHook(() => useConversation('c1'));
    await waitFor(() => expect(client.subscribeToEvents).toHaveBeenCalled());
    act(() => hook.result.current.switchBranch('backup'));
    expect(
      conversations$
        .get('c1')!
        .data.log.get()
        .map((x) => x.content)
    ).toEqual([A.content, X.content]);
    return hook;
  };

  const expectBlocked = () => {
    expect(serverMain).toEqual([A, B, C]);
    expect(mockToast).toHaveBeenCalledWith(
      expect.objectContaining({ title: 'Viewing a backup branch' })
    );
  };

  it('Delete does not delete main at the same index', async () => {
    const { result } = await renderOnBackup();
    await act(async () => {
      await result.current.deleteMessage(1);
    });
    expect(client.deleteMessage).not.toHaveBeenCalled();
    expectBlocked();
  });

  it('Edit does not overwrite main at the same index', async () => {
    const { result } = await renderOnBackup();
    let saved: boolean | undefined;
    await act(async () => {
      saved = await result.current.editMessage(0, 'edited');
    });
    expect(saved).toBe(false);
    expect(client.editMessage).not.toHaveBeenCalled();
    expectBlocked();
  });

  it('Regenerate and rerun do not truncate main', async () => {
    const { result } = await renderOnBackup();
    await act(async () => {
      await result.current.regenerateMessage(1);
      await result.current.rerunFromMessage(0);
    });
    expect(client.editMessage).not.toHaveBeenCalled();
    expectBlocked();
  });

  it('Delete still works after switching back to main', async () => {
    const { result } = await renderOnBackup();
    act(() => result.current.switchBranch('main'));
    await act(async () => {
      await result.current.deleteMessage(1);
    });
    expect(client.deleteMessage).toHaveBeenCalledWith('c1', 1);
    expect(serverMain.map((x) => x.content)).toEqual([A.content, C.content]);
  });
});
