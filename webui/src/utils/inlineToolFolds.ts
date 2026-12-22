import type { Message } from '@/types/conversation';
import { segmentToolRuns } from './toolResultRows';

/**
 * A call (or run of same-tool calls) with its paired results, folded behind one
 * row in an expanded turn of the inline transcript. Indices are LOCAL log
 * indices; `key` carries the absolute start so it survives a window shift.
 */
export interface ToolFold {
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
 */
export function buildInlineToolFolds(
  messages: readonly Message[],
  groups: readonly (readonly number[])[],
  logOffset: number
): ToolFold[] {
  const folds: ToolFold[] = [];
  const keyOf = (kind: ToolFold['kind'], start: number) => `${kind}:${start + logOffset}`;
  for (const members of groups) {
    for (const segment of segmentToolRuns(messages, members)) {
      if (segment.type === 'message') continue;
      const units = segment.type === 'run' ? segment.units : [segment];
      if (segment.type === 'run') {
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
  /** Results a unit's row already names: they render in full, not behind a second row. */
  unitResults: ReadonlySet<number>;
}

/** A failed or unrun fold starts open; otherwise the reader's choice decides. */
export function foldIsOpen(fold: ToolFold, choice: ReadonlyMap<string, boolean>): boolean {
  return choice.get(fold.key) ?? (fold.failed || fold.denied);
}

export function resolveToolFolds(
  folds: readonly ToolFold[],
  choice: ReadonlyMap<string, boolean>
): ToolFoldView {
  const dropped = new Set<number>();
  const replaced = new Set<number>();
  const unitResults = new Set<number>();
  const rowsAt = new Map<number, ToolFold[]>();
  const open = new Map(folds.map((fold) => [fold.key, foldIsOpen(fold, choice)]));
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
  return { dropped, rowsAt, replaced, unitResults };
}
