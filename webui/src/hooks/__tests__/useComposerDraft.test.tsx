import { act, renderHook } from '@testing-library/react';
import { useComposerDraft } from '../useComposerDraft';

describe('delivered composer drafts', () => {
  beforeEach(() => localStorage.clear());

  it('keeps edits made during temporary registry loss when an earlier steer settles', () => {
    const { result, rerender } = renderHook(
      ({ key }: { key: string | null }) => useComposerDraft(key, 'same-server-and-conversation'),
      { initialProps: { key: 'owner-a' as string | null } }
    );
    act(() => result.current[1]('original'));
    const clearSubmitted = result.current[2];
    rerender({ key: null });
    act(() => result.current[1]('new idea'));
    act(() => clearSubmitted('original'));
    expect(result.current[0]).toBe('new idea');
    rerender({ key: 'owner-a' });
    expect(result.current[0]).toBe('new idea');
    expect(localStorage.getItem('owner-a')).toBe('new idea');
  });

  it('does not resurrect a delivered draft after temporary registry loss', () => {
    const { result, rerender } = renderHook(
      ({ key }: { key: string | null }) => useComposerDraft(key, 'same-server-and-conversation'),
      { initialProps: { key: 'owner-a' as string | null } }
    );
    act(() => result.current[1]('original'));
    const clearSubmitted = result.current[2];
    rerender({ key: null });
    act(() => clearSubmitted('original'));
    rerender({ key: 'owner-a' });
    expect(result.current[0]).toBe('');
    expect(localStorage.getItem('owner-a')).toBeNull();
  });
});
