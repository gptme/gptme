import { Clock, Folder, Loader2, Send, X } from 'lucide-react';
import type { FC } from 'react';
import { Button } from '@/components/ui/button';
import { Badge } from '@/components/ui/badge';

export const SubmitButton: FC<{
  /** 'you': the turn is paused on a tool waiting for the user's answer. */
  isBusy: boolean | 'you';
  isDisabled: boolean;
  hasText: boolean;
  /** Plain Enter steers the running turn rather than queueing. */
  steers?: boolean;
}> = ({ isBusy, isDisabled, hasText, steers }) => {
  // When busy (generating or awaiting a tool): show "Queue" (or "Steer" when
  // Enter steers) if there's text, "Stop" if not. When idle: show "Send".
  const showQueue = isBusy && hasText;
  const label = steers ? 'Steer' : 'Queue';
  const showStop = isBusy && !hasText;
  const canSubmit = !isDisabled && (!!isBusy || hasText);
  // Nothing runs while a tool waits for an answer: say so instead of spinning.
  const waitsForYou = showStop && isBusy === 'you';

  const button = (
    <Button
      type="submit"
      className={`h-7 shrink-0 rounded-full text-xs transition-colors ${
        waitsForYou
          ? 'bg-red-600 px-3 text-white hover:bg-red-700'
          : showStop
            ? 'animate-[pulse_1s_ease-in-out_infinite] bg-red-600 px-3 text-white hover:bg-red-700'
            : showQueue
              ? 'bg-blue-600 px-3 text-white hover:bg-blue-700'
              : 'w-7 bg-primary p-0 text-primary-foreground hover:bg-primary/90'
      }`}
      disabled={!canSubmit}
      aria-label={
        showStop
          ? 'Stop generation'
          : showQueue
            ? steers
              ? 'Steer running turn'
              : 'Queue message'
            : 'Send message'
      }
    >
      {showStop ? (
        <div className="flex items-center gap-2">
          <span>Stop</span>
          {!waitsForYou && <Loader2 className="h-3 w-3 animate-spin" />}
        </div>
      ) : showQueue ? (
        <div className="flex items-center gap-2">
          <Clock className="h-3 w-3" />
          <span>{label}</span>
        </div>
      ) : (
        <Send className="h-3 w-3" />
      )}
    </Button>
  );

  if (!waitsForYou) {
    return button;
  }
  return (
    <>
      <span role="status" className="text-xs text-amber-700 dark:text-amber-300">
        Waiting for your answer
      </span>
      {button}
    </>
  );
};

export const WorkspaceBadge: FC<{ workspace: string; onRemove: () => void }> = ({
  workspace,
  onRemove,
}) => {
  // Show a shortened version of the workspace path for better UX
  const displayName = workspace === '.' ? 'Current' : workspace.split('/').pop() || workspace;

  return (
    <Badge variant="secondary" className="flex items-center gap-1.5 pr-1">
      <div className="flex items-center gap-1.5">
        <Folder className="h-3 w-3" />
        <span className="text-xs" title={workspace}>
          {displayName}
        </span>
      </div>
      <Button
        variant="ghost"
        size="sm"
        onClick={onRemove}
        className="h-4 w-4 p-0 hover:bg-destructive/20"
        aria-label={`Remove workspace ${displayName}`}
      >
        <X className="h-2.5 w-2.5" />
      </Button>
    </Badge>
  );
};
