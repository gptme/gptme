import { renderHook } from '@testing-library/react';
import { useStableActions } from '@/hooks/useStableActions';

describe('useStableActions', () => {
  const setup = () =>
    renderHook(
      ({ owner, tag }: { owner: string; tag: string }) =>
        useStableActions({ act: (n: number) => `${owner}/${tag}/${n}` }, [owner]),
      { initialProps: { owner: 'c1', tag: 'first' } }
    );

  it('keeps the same functions across renders and runs the latest version', () => {
    const { result, rerender } = setup();
    const before = result.current;
    expect(before.act(1)).toBe('c1/first/1');

    rerender({ owner: 'c1', tag: 'second' });

    expect(result.current).toBe(before);
    expect(before.act(2)).toBe('c1/second/2');
  });

  it('does not point a held callback at a new owner', () => {
    const { result, rerender } = setup();
    const held = result.current.act;
    rerender({ owner: 'c1', tag: 'second' });

    rerender({ owner: 'c2', tag: 'third' });
    rerender({ owner: 'c2', tag: 'fourth' });

    expect(result.current.act).not.toBe(held);
    expect(held(3)).toBe('c1/second/3');
    expect(result.current.act(3)).toBe('c2/fourth/3');
  });
});
