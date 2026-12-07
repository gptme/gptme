import type { FC } from 'react';
import { Clock, Loader2, Send } from 'lucide-react';
import { Button } from '@/components/ui/button';

export const SubmitButton: FC<{
  isBusy: boolean;
  isDisabled: boolean;
  hasText: boolean;
  /** Present when submitting steers the running turn; queues instead on click. */
  onQueue?: () => void;
}> = ({ isBusy, isDisabled, hasText, onQueue }) => {
  // When busy (generating or awaiting a tool): show "Queue" if there's text,
  // "Stop" if not. When idle: show "Send".
  const showQueue = isBusy && hasText;
  const showStop = isBusy && !hasText;
  const canSubmit = !isDisabled && (isBusy || hasText);
  const showSteer = showQueue && !!onQueue;

  const submit = (
    <Button
      type="submit"
      className={`h-7 shrink-0 rounded-full text-xs transition-colors ${
        showStop
          ? 'animate-[pulse_1s_ease-in-out_infinite] bg-red-600 px-3 text-white hover:bg-red-700'
          : showQueue
            ? 'bg-blue-600 px-3 text-white hover:bg-blue-700'
            : 'w-7 bg-primary p-0 text-primary-foreground hover:bg-primary/90'
      }`}
      disabled={!canSubmit}
      aria-label={
        showStop
          ? 'Stop generation'
          : showSteer
            ? 'Steer running turn'
            : showQueue
              ? 'Queue message'
              : 'Send message'
      }
      title={showSteer ? 'Add to the running turn (Enter)' : undefined}
    >
      {showStop ? (
        <div className="flex items-center gap-2">
          <span>Stop</span>
          <Loader2 className="h-3 w-3 animate-spin" />
        </div>
      ) : showSteer ? (
        <span>Steer</span>
      ) : showQueue ? (
        <div className="flex items-center gap-2">
          <Clock className="h-3 w-3" />
          <span>Queue</span>
        </div>
      ) : (
        <Send className="h-3 w-3" />
      )}
    </Button>
  );
  if (!showSteer) return submit;
  return (
    <div className="flex items-center gap-1">
      <Button
        type="button"
        variant="outline"
        className="h-7 shrink-0 rounded-full px-3 text-xs"
        disabled={isDisabled}
        aria-label="Queue message"
        title="Send after the turn ends (Alt+Enter)"
        onClick={onQueue}
      >
        <Clock className="mr-1 h-3 w-3" />
        Queue
      </Button>
      {submit}
    </div>
  );
};
