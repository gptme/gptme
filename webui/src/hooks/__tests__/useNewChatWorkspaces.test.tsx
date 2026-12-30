import type { ReactNode } from 'react';
import { observable } from '@legendapp/state';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { renderHook, waitFor } from '@testing-library/react';
import { useNewChatWorkspaces, withServerDirectory } from '../useNewChatWorkspaces';
import type { WorkspaceProject } from '@/utils/workspaceUtils';

const mockGetServerDirectory = jest.fn();
const mockGetServerInfo = jest.fn();
jest.mock('@/contexts/ApiContext', () => ({
  useApi: () => ({
    api: { getServerDirectory: mockGetServerDirectory, getServerInfo: mockGetServerInfo },
    isConnected$: mockConnected$,
    connectionConfig: { baseUrl: 'http://localhost:5700', authToken: null, useAuthToken: false },
  }),
}));
const mockConnected$ = observable(true);
let mockChooseFolder: (() => Promise<string | null>) | undefined;
jest.mock('@/hooks/useFolderDialog', () => ({ useFolderDialog: () => mockChooseFolder }));
let mockDesktopLoading = false;
jest.mock('@/hooks/useTauriServerStatus', () => ({
  useTauriServerStatus: () => ({ isLoading: mockDesktopLoading }),
}));
jest.mock('@/hooks/useConversationsInfiniteQuery', () => ({
  conversationsCredentialsScope: () => 'anonymous',
}));
const mockWorkspaces = { workspaces: [], addCustomWorkspace: jest.fn() };
jest.mock('@/hooks/useWorkspaces', () => ({ useWorkspaces: () => mockWorkspaces }));

const ws = (path: string, conversationCount = 1): WorkspaceProject => ({
  path,
  name: path.split('/').pop()!,
  conversationCount,
  lastUsed: '2026-12-25T00:00:00.000Z',
});

describe('withServerDirectory', () => {
  it('changes nothing when the server names no folder', () => {
    const known = [ws('/home/me/a')];
    expect(withServerDirectory(known, undefined)).toBe(known);
    expect(withServerDirectory(known, null)).toBe(known);
  });

  it('puts the folder the server was started in on top', () => {
    const offered = withServerDirectory([ws('/home/me/a')], '/home/me/proj');
    expect(offered.map((w) => [w.name, w.path])).toEqual([
      ['proj', '/home/me/proj'],
      ['a', '/home/me/a'],
    ]);
  });

  it('lists it once, with its chats, when chats already used it', () => {
    const offered = withServerDirectory(
      [ws('/home/me/a'), ws('/home/me/proj', 3)],
      '/home/me/proj'
    );
    expect(offered.map((w) => [w.path, w.conversationCount])).toEqual([
      ['/home/me/proj', 3],
      ['/home/me/a', 1],
    ]);
  });

  it('names a Windows folder by its last part', () => {
    expect(withServerDirectory([], 'C:\\Users\\me\\proj')[0].name).toBe('proj');
  });
});

describe('useNewChatWorkspaces', () => {
  const setup = (isNewChat: boolean) => {
    const client = new QueryClient();
    const wrapper = ({ children }: { children: ReactNode }) => (
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    );
    return renderHook(() => useNewChatWorkspaces(isNewChat), { wrapper });
  };
  beforeEach(() => {
    mockChooseFolder = undefined;
    mockDesktopLoading = false;
    mockGetServerDirectory.mockReset();
    mockGetServerInfo.mockReset().mockResolvedValue({});
  });

  it('offers the folder the server names', async () => {
    mockGetServerDirectory.mockResolvedValue('/home/me/proj');
    const { result } = setup(true);
    await waitFor(() => expect(result.current.serverDirectory?.path).toBe('/home/me/proj'));
    expect(result.current.workspaces).toHaveLength(1);
  });

  it('offers the folder dialog instead in the desktop app, whose server starts inside the app', () => {
    mockChooseFolder = jest.fn();
    mockGetServerDirectory.mockResolvedValue('/tmp/.mount_gptme/usr');
    const { result } = setup(true);
    expect(result.current.chooseFolder).toBe(mockChooseFolder);
    expect(result.current.serverDirectory).toBeUndefined();
    expect(result.current.workspaces).toEqual([]);
    expect(mockGetServerDirectory).not.toHaveBeenCalled();
  });

  it('waits for the desktop app to say which server is its own before asking', async () => {
    mockDesktopLoading = true;
    mockGetServerDirectory.mockResolvedValue('/home/me/proj');
    const { result, rerender } = setup(true);
    expect(result.current.serverDirectory).toBeUndefined();
    expect(mockGetServerDirectory).not.toHaveBeenCalled();
    mockDesktopLoading = false;
    rerender();
    await waitFor(() => expect(result.current.serverDirectory?.path).toBe('/home/me/proj'));
  });

  it('names the default workspace of the server beside its start folder', async () => {
    mockGetServerDirectory.mockResolvedValue('/home/me/proj');
    mockGetServerInfo.mockResolvedValue({ default_workspace: { path: '/home/me/bob' } });
    const { result } = setup(true);
    await waitFor(() =>
      expect(result.current.serverDefault).toEqual({ name: 'bob', path: '/home/me/bob' })
    );
    await waitFor(() => expect(result.current.serverDirectory?.path).toBe('/home/me/proj'));
  });

  it('offers nothing, and asks once, on an older server', async () => {
    mockGetServerDirectory.mockRejectedValue(new Error('404'));
    const { result } = setup(true);
    await waitFor(() => expect(mockGetServerDirectory).toHaveBeenCalledTimes(1));
    expect(result.current.serverDirectory).toBeUndefined();
    expect(result.current.workspaces).toEqual([]);
  });

  it('does not ask in a chat that already has its folder', () => {
    setup(false);
    expect(mockGetServerDirectory).not.toHaveBeenCalled();
  });
});
