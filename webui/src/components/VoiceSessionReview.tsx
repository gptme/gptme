import { AudioLines } from 'lucide-react';
import type { SessionReview } from '@/hooks/useVoiceSession';
import { Button } from '@/components/ui/button';

const labels = {
  draft: 'Review message',
  waiting: 'Waiting for receipt…',
  queued: 'Queued',
  discarded: 'Discarded',
  expired: 'Draft expired',
  unknown: 'Delivery unknown. Check the session before retrying.',
};

/** Non-modal: never move focus out of the chat or use chat confirmation shortcuts. */
export function VoiceSessionReview({
  review,
  decide,
  dismiss,
}: {
  review: SessionReview;
  decide: (draft: SessionReview, approve: boolean) => void;
  dismiss: () => void;
}) {
  const { owner, host, target, message, status } = review;
  return (
    <section
      aria-label="Voice session message"
      className="fixed right-3 top-3 z-50 max-h-[calc(100dvh-6rem)] w-[calc(100vw-1.5rem)] max-w-sm overflow-y-auto rounded-xl border bg-background p-4 text-sm text-foreground shadow-lg [overflow-wrap:anywhere]"
    >
      <div className="flex items-center gap-2 font-semibold" role="status">
        <AudioLines className="h-4 w-4 shrink-0" aria-hidden />
        {labels[status]}
      </div>
      <p className="mb-1 mt-3 text-xs text-muted-foreground">
        <bdi>{owner}</bdi> · <bdi className="font-mono">{host}</bdi>
      </p>
      <bdi className="font-medium">{target}</bdi>
      {status === 'draft' ? (
        <>
          <div className="mt-3 whitespace-pre-wrap rounded-md bg-muted p-3" dir="auto">
            {message}
          </div>
          <div className="mt-3 flex justify-end gap-2">
            <Button type="button" variant="outline" size="sm" onClick={() => decide(review, false)}>
              Discard
            </Button>
            <Button type="button" size="sm" onClick={() => decide(review, true)}>
              Queue message
            </Button>
          </div>
        </>
      ) : (
        status !== 'waiting' && (
          <Button type="button" size="xs" className="ml-2" variant="ghost" onClick={dismiss}>
            Dismiss
          </Button>
        )
      )}
    </section>
  );
}
