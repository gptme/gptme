import type { Message, ToolApproval } from '@/types/conversation';
import { segmentToolRuns } from './toolResultRows';

/**
 * A call (or run of same-tool calls) with its paired results, folded behind one
 * row in an expanded turn of the inline transcript. Indices are LOCAL log
 * indices; `key` carries the absolute start so it survives a window shift.
 */
export interface ToolFold {
  approval?: ToolApproval;
  key: string;
  kind: 'unit' | 'run';
  tool: string;
  /** The first call's one-line summary (the command, path, ...). */
  summary: string;
  calls: number;
  /** Output lines of the paired results (units only). */
  lines: number;
  failed: boolean;
  denied: boolean;
  /** Every message the fold covers, in log order; the first is its start. */
  indices: number[];
}

/**
 * Fold the messages of each expanded turn. `groups` are the turns' local
 * member indices in order; a call with a paired result becomes a `unit` fold,
 * consecutive same-tool units totalling two or more calls a `run` fold that
 * also holds one `unit` fold per call message. Prose, mixed tools and unpaired
 * results are never folded, so no output is hidden that has no row naming it.
 * A message holding several native calls is never folded (its per-call rows
 * already exist in the panel). A fold covering a fork point is skipped: the branch switch renders with its
 * message, which a closed fold would not show.
 */
export function buildInlineToolFolds(
  messages: readonly Message[],
  groups: readonly (readonly number[])[],
  logOffset: number,
  isForkPoint: (localIndex: number) => boolean = () => false
): ToolFold[] {
  const folds: ToolFold[] = [];
  const keyOf = (kind: ToolFold['kind'], start: number) => `${kind}:${start + logOffset}`;
  for (const members of groups) {
    for (const segment of segmentToolRuns(messages, members)) {
      if (segment.type === 'message') continue;
      const units = (segment.type === 'run' ? segment.units : [segment]).filter(
        (unit) => unit.calls === 1 && !unit.indices.some(isForkPoint)
      );
      if (segment.type === 'run' && units.length === segment.units.length) {
        folds.push({
          key: keyOf('run', segment.indices[0]),
          kind: 'run',
          tool: segment.tool,
          summary: units[0].summary,
          calls: segment.calls,
          lines: units.reduce((sum, unit) => sum + unit.lines, 0),
          failed: segment.failed,
          denied: segment.denied,
          indices: segment.indices,
        });
      }
      for (const unit of units) {
        folds.push({
          key: keyOf('unit', unit.indices[0]),
          kind: 'unit',
          ...(unit.approval && { approval: unit.approval }),
          tool: unit.tool,
          summary: unit.summary,
          calls: unit.calls,
          lines: unit.lines,
          failed: unit.failed,
          denied: unit.denied,
          indices: unit.indices,
        });
      }
    }
  }
  return folds;
}

export interface ToolFoldView {
  /** Local indices that get no row of their own while a fold covering them is closed. */
  dropped: ReadonlySet<number>;
  /** Fold rows to draw at a local index, outermost first, up to the first closed one. */
  rowsAt: ReadonlyMap<number, ToolFold[]>;
  /** Local start indices whose own message is replaced by the fold row. */
  replaced: ReadonlySet<number>;
  /** Whether each fold (by key) is open. */
  open: ReadonlyMap<string, boolean>;
  /** Results a unit's row already names: they render in full, not behind a second row. */
  unitResults: ReadonlySet<number>;
}

/**
 * Keys of the runs that gained a call whose unit fold is not in `seenUnits`: a
 * call that was on screen while it ran and folds to its row only when its result
 * arrives. Its run starts open (as in Turn details) so the output the reader was
 * following doesn't collapse into a `shell ×2` row.
 */
export function runsWatchedLive(
  folds: readonly ToolFold[],
  seenUnits: ReadonlySet<string>
): string[] {
  const units = folds.filter((fold) => fold.kind === 'unit');
  return folds
    .filter(
      (fold) =>
        fold.kind === 'run' &&
        units.some((unit) => fold.indices.includes(unit.indices[0]) && !seenUnits.has(unit.key))
    )
    .map((fold) => fold.key);
}

export function resolveToolFolds(
  folds: readonly ToolFold[],
  choice: ReadonlyMap<string, boolean>,
  watchedRuns: ReadonlySet<string> = new Set()
): ToolFoldView {
  const dropped = new Set<number>();
  const replaced = new Set<number>();
  const unitResults = new Set<number>();
  const rowsAt = new Map<number, ToolFold[]>();
  // A failed or unrun fold starts open; otherwise the reader's choice decides. A
  // run that forms around a call the reader has open starts open too, so what
  // they are reading doesn't fold away when a second call joins.
  const open = new Map<string, boolean>();
  for (const fold of folds) {
    const chosen = choice.get(fold.key);
    if (chosen !== undefined) open.set(fold.key, chosen);
    else if (fold.failed || fold.denied) open.set(fold.key, true);
    else if (fold.kind === 'run' && watchedRuns.has(fold.key)) open.set(fold.key, true);
    else if (fold.kind === 'run') {
      const covered = new Set(fold.indices);
      open.set(
        fold.key,
        folds.some(
          (child) => child.kind === 'unit' && covered.has(child.indices[0]) && choice.get(child.key)
        )
      );
    } else open.set(fold.key, false);
  }
  for (const fold of folds) {
    const [start, ...rest] = fold.indices;
    if (fold.kind === 'unit') for (const index of rest) unitResults.add(index);
    if (!open.get(fold.key)) for (const index of rest) dropped.add(index);
    rowsAt.set(start, [...(rowsAt.get(start) ?? []), fold]);
  }
  for (const [start, rows] of rowsAt) {
    // `folds` lists a run before its first unit, so rows are outermost first.
    const firstClosed = rows.findIndex((fold) => !open.get(fold.key));
    if (firstClosed !== -1) {
      replaced.add(start);
      rowsAt.set(start, rows.slice(0, firstClosed + 1));
    }
  }
  return { dropped, rowsAt, replaced, open, unitResults };
}

/**
 * The choice map after the reader toggles `key`. A run that has no choice of its
 * own is following its calls (see `resolveToolFolds`); pin its current state
 * first, so closing one call doesn't fold the whole run away.
 */
export function toggleToolFold(
  folds: readonly ToolFold[],
  view: ToolFoldView,
  choice: ReadonlyMap<string, boolean>,
  key: string
): Map<string, boolean> {
  const next = new Map(choice);
  const target = folds.find((fold) => fold.key === key);
  if (target) {
    for (const fold of folds) {
      if (fold.kind === 'run' && !next.has(fold.key) && fold.indices.includes(target.indices[0]))
        next.set(fold.key, view.open.get(fold.key) ?? false);
    }
  }
  return next.set(key, !(view.open.get(key) ?? false));
}

/**
 * The local index of the row that stands in for `index` while a fold covering
 * it is closed (the outermost closed fold's start), or `index` when none is.
 */
export function foldStandIn(folds: readonly ToolFold[], view: ToolFoldView, index: number): number {
  const closed = folds.find((fold) => fold.indices.includes(index) && !view.open.get(fold.key));
  return closed && view.dropped.has(index) ? closed.indices[0] : index;
}
