import { extractAgentsFromConversations, isAgentWorkspace } from '../workspaceUtils';

describe('isAgentWorkspace', () => {
  it('returns false for undefined without throwing', () => {
    expect(() => isAgentWorkspace(undefined)).not.toThrow();
    expect(isAgentWorkspace(undefined)).toBe(false);
  });

  it('returns false for empty string without throwing', () => {
    expect(() => isAgentWorkspace('')).not.toThrow();
    expect(isAgentWorkspace('')).toBe(false);
  });

  it('returns true for paths containing agent keywords', () => {
    expect(isAgentWorkspace('/home/user/my-agent')).toBe(true);
    expect(isAgentWorkspace('/home/user/chatbot')).toBe(true);
    expect(isAgentWorkspace('/home/user/assistant-workspace')).toBe(true);
  });

  it('returns false for regular workspace paths', () => {
    expect(isAgentWorkspace('/home/user/my-project')).toBe(false);
  });
});

describe('agent identity', () => {
  it('keeps identical names and paths on different servers separate', () => {
    const agents = extractAgentsFromConversations([
      {
        id: 'a',
        name: 'First',
        modified: 1,
        agent_name: 'Bob',
        agent_path: '/agents/bob',
        serverId: 'one',
      },
      {
        id: 'b',
        name: 'Second',
        modified: 2,
        agent_name: 'Bob',
        agent_path: '/agents/bob',
        serverId: 'two',
      },
      {
        id: 'c',
        name: 'Third',
        modified: 3,
        agent_name: 'Bob',
        agent_path: '/other/bob',
        serverId: 'one',
      },
    ]);
    expect(agents).toHaveLength(3);
    expect(agents.map((agent) => agent.conversationCount)).toEqual([1, 1, 1]);
  });
});

describe('agent avatars', () => {
  it('keeps external avatar URLs so they load directly, not workspace files', () => {
    const agents = extractAgentsFromConversations([
      {
        id: 'a',
        name: 'A',
        modified: 2,
        agent_path: '/agents/remote',
        agent_avatar: 'https://images.example.com/bob.png',
      },
      { id: 'b', name: 'B', modified: 1, agent_path: '/agents/local', agent_avatar: 'avatar.png' },
      { id: 'c', name: 'C', modified: 0, agent_path: '/agents/none' },
    ]);
    expect(
      agents.map(({ path, hasAvatar, avatarUrl }) => ({ path, hasAvatar, avatarUrl }))
    ).toEqual([
      {
        path: '/agents/remote',
        hasAvatar: true,
        avatarUrl: 'https://images.example.com/bob.png',
      },
      { path: '/agents/local', hasAvatar: true, avatarUrl: undefined },
      { path: '/agents/none', hasAvatar: false, avatarUrl: undefined },
    ]);
  });

  it('takes the avatar from the most recent conversation, whichever order they arrive in', () => {
    const older = {
      id: 'old',
      name: 'Old',
      modified: 1,
      agent_path: '/agents/bob',
      agent_avatar: 'https://old.example.com/a.png',
    };
    const newer = {
      id: 'new',
      name: 'New',
      modified: 2,
      agent_path: '/agents/bob',
      agent_avatar: 'avatar.png',
    };
    for (const order of [
      [newer, older],
      [older, newer],
    ]) {
      const [agent] = extractAgentsFromConversations(order);
      expect(agent.hasAvatar).toBe(true);
      expect(agent.avatarUrl).toBeUndefined();
    }
    const [agent] = extractAgentsFromConversations([
      { ...newer, agent_avatar: 'https://new.example.com/b.png' },
      older,
    ]);
    expect(agent.avatarUrl).toBe('https://new.example.com/b.png');
  });
});
