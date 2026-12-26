import { useLayoutEffect, useMemo } from 'react';

/**
 * Give `actions` the same identity on every render, so `memo` children that
 * receive them can skip. A call runs the version from the latest render.
 *
 * `owner` lists what the actions act on. When it changes, new functions are
 * returned and the old ones stay bound to the old owner, so a callback someone
 * still holds can't act on another conversation or server.
 *
 * The set of action names must not change between renders.
 */
export function useStableActions<T extends object>(actions: T, owner: readonly unknown[]): T {
  const held = useMemo(() => {
    const latest = { current: actions };
    const stable = Object.fromEntries(
      Object.keys(actions).map((name) => [
        name,
        (...args: unknown[]) =>
          (latest.current as Record<string, (...args: unknown[]) => unknown>)[name](...args),
      ])
    ) as T;
    return { latest, stable };
    // `actions` is new on every render; the effect below keeps it current.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, owner);

  useLayoutEffect(() => {
    held.latest.current = actions;
  });

  return held.stable;
}
