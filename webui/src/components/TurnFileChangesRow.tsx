import { ChevronDown, ChevronRight } from 'lucide-react';
import { useState } from 'react';
import { Button } from '@/components/ui/button';
import type { RestoreAction, TurnFileChanges } from '@/utils/fileChangesApi';
import { useFileChangesApi } from '@/utils/fileChangesApi';

interface Props {
  changes: TurnFileChanges;
  conversationId: string;
  serverId?: string;
  disabled?: boolean;
  onRestored: () => void;
}

const count = (n: number) => `${n} file${n === 1 ? '' : 's'}`;

/** Under an answer: what it did to files, with the way back. */
export function TurnFileChangesRow({
  changes,
  conversationId,
  serverId,
  disabled,
  onRestored,
}: Props) {
  const { listFileChanges, restoreFiles } = useFileChangesApi(serverId);
  const [open, setOpen] = useState(false);
  const [diffs, setDiffs] = useState<Record<string, string>>({});
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const [skipped, setSkipped] = useState<{ action: RestoreAction; paths: string[] } | null>(null);

  const changed = changes.files.filter((f) => f.status !== 'taken_back');
  const takenBack = changes.files.filter((f) => f.status === 'taken_back');
  const canTakeBack = changed.some((f) => f.status !== 'not_kept');

  const toggle = async () => {
    setOpen(!open);
    if (open) return;
    try {
      const turns = await listFileChanges(conversationId, changes.turn);
      const files = turns.find((t) => t.turn === changes.turn)?.files ?? [];
      setDiffs(Object.fromEntries(files.flatMap((f) => (f.diff ? [[f.path, f.diff]] : []))));
    } catch (error) {
      setProblem(error instanceof Error ? error.message : 'Failed to load the differences');
    }
  };

  const restore = async (action: RestoreAction, force = false) => {
    setBusy(true);
    setProblem(null);
    setSkipped(null);
    try {
      const result = await restoreFiles(conversationId, changes.turn, action, force);
      if (result.changed_since.length) setSkipped({ action, paths: result.changed_since });
      if (result.failed.length) {
        setProblem(`Could not write back ${result.failed.join(', ')}; left as it is.`);
      }
      setDiffs({});
      setOpen(false);
      onRestored();
    } catch (error) {
      setProblem(error instanceof Error ? error.message : 'Something went wrong');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="mx-auto max-w-3xl px-4 py-1 md:px-12" data-testid="turn-file-changes">
      <div className="rounded-md border px-3 py-1.5 text-sm">
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            className="flex min-w-0 flex-1 items-center gap-1 text-left"
            aria-expanded={open}
            onClick={toggle}
          >
            {open ? <ChevronDown className="h-4 w-4" /> : <ChevronRight className="h-4 w-4" />}
            {changed.length > 0
              ? `${count(changed.length)} changed`
              : `Changes to ${count(takenBack.length)} taken back`}
          </button>
          {takenBack.length > 0 && (
            <Button
              variant="outline"
              size="sm"
              disabled={disabled || busy}
              onClick={() => restore('put-back')}
            >
              Put back
            </Button>
          )}
          {canTakeBack && (
            <Button
              variant="outline"
              size="sm"
              disabled={disabled || busy}
              onClick={() => restore('take-back')}
            >
              Take back
            </Button>
          )}
        </div>

        {open && (
          <ul className="mt-2 space-y-1">
            {changes.files.map((file) => (
              <li key={`${file.status}:${file.path}`}>
                <span className="break-all">
                  {file.status.replace('_', ' ').replace('not kept', 'changed')} {file.path}
                </span>
                {file.changed_since && (
                  <span className="text-muted-foreground">
                    {' '}
                    (changed again since; the differences go up to now)
                  </span>
                )}
                {file.status === 'not_kept' && (
                  <span className="text-muted-foreground"> (too large, can't be taken back)</span>
                )}
                {diffs[file.path] && (
                  <pre className="mt-1 max-h-64 overflow-auto rounded bg-muted p-2 text-xs">
                    {diffs[file.path]}
                  </pre>
                )}
              </li>
            ))}
          </ul>
        )}

        {changes.commands.length > 0 && (
          <p className="mt-1 break-all text-xs text-muted-foreground">
            Not undone by this, these commands may have changed files:{' '}
            {changes.commands.join(' · ')}
          </p>
        )}

        {skipped && (
          <div className="mt-1 flex flex-wrap items-center gap-2 text-xs" role="alert">
            <span className="break-all">
              Left alone because it was changed again since: {skipped.paths.join(', ')}. Overwriting
              loses those later changes, also the ones from later answers.
            </span>
            <Button
              variant="destructive"
              size="sm"
              disabled={disabled || busy}
              onClick={() => restore(skipped.action, true)}
            >
              Overwrite
            </Button>
          </div>
        )}
        {problem && (
          <p className="mt-1 break-all text-xs text-destructive" role="alert">
            {problem}
          </p>
        )}
      </div>
    </div>
  );
}
