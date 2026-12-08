import { act, renderHook } from '@testing-library/react';
import { useComposerDraft } from '../useComposerDraft';

describe('delivered composer drafts', () => {
  beforeEach(() => localStorage.clear());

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
