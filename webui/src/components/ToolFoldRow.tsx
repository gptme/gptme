import type { FC } from 'react';
import type { ToolFold } from '@/utils/inlineToolFolds';
import { ToolApprovalBadge } from './ToolApprovalBadge';

interface ToolFoldRowProps {
  fold: ToolFold;
  open: boolean;
  onToggle: (key: string, open: boolean) => void;
}

/** One row for a folded call (`shell ls -la → 6 lines`) or run (`shell ×4`) in an expanded turn. */
export const ToolFoldRow: FC<ToolFoldRowProps> = ({ fold, open, onToggle }) => (
  <div className="mx-auto max-w-3xl px-4 md:px-12">
    <button
      type="button"
      aria-expanded={open}
      data-tool-fold={fold.kind}
      data-tool-fold-tool={fold.tool}
      className="my-1 flex w-full min-w-0 cursor-pointer select-none flex-wrap items-center gap-1 rounded border border-border/40 px-2 py-1 text-left text-xs text-muted-foreground md:ml-4 md:w-[calc(100%-1rem)]"
      onClick={() => onToggle(fold.key, open)}
    >
      <code className="shrink-0 rounded bg-muted px-1.5 py-0.5 font-medium">{fold.tool}</code>
      {fold.kind === 'run' ? (
        <>
          <span>×{fold.calls}</span>
          {fold.failed && <span>· includes a failure</span>}
          {fold.denied && <span>· includes a call that did not run</span>}
        </>
      ) : (
        <>
          <span className="min-w-0 truncate">{fold.summary}</span>
          <span className={`shrink-0 ${fold.failed ? 'text-destructive' : ''}`}>
            {fold.failed ? 'failed · ' : fold.denied ? 'not run · ' : '→ '}
            {fold.lines} line{fold.lines === 1 ? '' : 's'}
          </span>
          <ToolApprovalBadge approval={fold.approval} />
        </>
      )}
    </button>
  </div>
);
