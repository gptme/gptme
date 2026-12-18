import { act, renderHook } from '@testing-library/react';
import { useWorkspaceSelection } from '../useWorkspaceSelection';

let mockApi = { baseUrl: 'http://one', authHeader: null as string | null };
jest.mock('@/contexts/ApiContext', () => ({ useApi: () => ({ api: mockApi }) }));

describe('shared workspace selection', () => {
  it('survives Tasks/Sessions navigation but isolates servers and credentials', () => {
    const first = renderHook(() => useWorkspaceSelection());
    act(() => first.result.current.setWorkspace('/canonical/project'));
    first.unmount();
    const second = renderHook(() => useWorkspaceSelection());
    expect(second.result.current.workspace).toBe('/canonical/project');
    mockApi = { ...mockApi, baseUrl: 'http://two' };
    second.rerender();
    expect(second.result.current.workspace).toBe('');
    act(() => second.result.current.setWorkspace('/other/project'));
    mockApi = { baseUrl: 'http://one', authHeader: 'Bearer another-user' };
    second.rerender();
    expect(second.result.current.workspace).toBe('');
    mockApi = { baseUrl: 'http://one', authHeader: null };
    second.rerender();
    expect(second.result.current.workspace).toBe('/canonical/project');
  });
});
