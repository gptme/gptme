import { observable } from '@legendapp/state';
import { act, renderHook, waitFor } from '@testing-library/react';
import { useApi } from '@/contexts/ApiContext';
import { conversations$, initConversation, setGenerating } from '@/stores/conversations';
import { useConversation } from '@/hooks/useConversation';

jest.mock('@/contexts/ApiContext', () => ({ useApi: jest.fn() }));
jest.mock('@/stores/serverClients', () => ({ getClientForServer: jest.fn(() => null) }));
jest.mock('@/components/ui/use-toast', () => ({ useToast: () => ({ toast: jest.fn() }) }));

interface Handlers {
  onReconnectState: (state: { generating: boolean; pendingTools: [] }) => void;
}

// A browser has six connections per server for all its tabs. Three tabs that each
// kept the streams of their last three chats left none for the third tab's reply.
describe('event streams of chats in the background', () => {
  const open = new Set<string>();
  const client = {
    baseUrl: 'http://127.0.0.1:5700',
    subscribeToEvents: jest.fn(async (id: string, handlers: Handlers) => {
      open.add(id);
      handlers.onReconnectState({ generating: false, pendingTools: [] });
    }),
    closeEventStream: jest.fn((id: string) => void open.delete(id)),
    getChatConfig: jest.fn().mockResolvedValue(null),
    waitForConversationCreation: jest.fn().mockResolvedValue(undefined),
    resyncLogAfterReconnect: jest.fn().mockResolvedValue(undefined),
  };

  beforeEach(() => {
    open.clear();
    conversations$.set(new Map());
    for (const id of ['a', 'b', 'c']) {
      initConversation(id, { id, name: id, log: [], logfile: id, branches: {}, workspace: '.' });
    }
    (useApi as jest.Mock).mockReturnValue({
      getClient: () => client,
      isConnected$: observable(true),
    });
  });

  it('a tab holds one stream after opening three chats, and catches up on return', async () => {
    const { rerender, unmount } = renderHook(({ id }) => useConversation(id), {
      initialProps: { id: 'a' },
    });
    await waitFor(() => expect([...open]).toEqual(['a']));
    act(() => setGenerating('a', true));
    rerender({ id: 'b' });
    await waitFor(() => expect([...open]).toEqual(['a', 'b']));
    rerender({ id: 'c' });
    await waitFor(() => expect([...open]).toEqual(['a', 'c']), { timeout: 5000 });

    // The running chat keeps its stream until its reply is done.
    act(() => setGenerating('a', false));
    await waitFor(() => expect([...open]).toEqual(['c']), { timeout: 5000 });

    client.resyncLogAfterReconnect.mockClear();
    rerender({ id: 'a' });
    await waitFor(() => expect(open.has('a')).toBe(true));
    expect(client.resyncLogAfterReconnect).toHaveBeenCalledWith('a');
    unmount();
  }, 20_000);
});
