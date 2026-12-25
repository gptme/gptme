import { withServerDirectory } from '../useNewChatWorkspaces';
import type { WorkspaceProject } from '@/utils/workspaceUtils';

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
