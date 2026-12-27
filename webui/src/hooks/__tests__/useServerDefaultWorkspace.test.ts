import { serverDefaultWorkspaceLabel } from '../useServerDefaultWorkspace';

describe('serverDefaultWorkspaceLabel', () => {
  it('is undefined when the server advertises no default workspace', () => {
    expect(serverDefaultWorkspaceLabel(undefined)).toBeUndefined();
    expect(serverDefaultWorkspaceLabel({ version: '1' })).toBeUndefined();
    expect(serverDefaultWorkspaceLabel({ default_workspace: null })).toBeUndefined();
  });

  it('names the agent and path when the server has a default workspace', () => {
    expect(
      serverDefaultWorkspaceLabel({
        default_workspace: { path: '/srv/agents/bob', agent_name: 'Bob' },
      })
    ).toBe('Bob (/srv/agents/bob)');
  });

  it('falls back to the directory name without an agent name', () => {
    expect(
      serverDefaultWorkspaceLabel({ default_workspace: { path: '/srv/project', agent_name: null } })
    ).toBe('project (/srv/project)');
  });
});
