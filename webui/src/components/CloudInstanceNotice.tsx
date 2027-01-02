import { Loader2, Moon } from 'lucide-react';
import { Button } from '@/components/ui/button';
import type { CloudInstanceState } from '@/hooks/useCloudInstance';

const TEXT: Record<CloudInstanceState, string> = {
  asleep: 'Your gptme.ai instance is asleep.',
  waking: 'Your gptme.ai instance is waking up. This can take a minute.',
  failed: 'Your gptme.ai instance did not wake up.',
};

/** Instead of "Cannot reach the server" when the instance only sleeps. */
export function CloudInstanceNotice({
  state,
  onWake,
}: {
  state: CloudInstanceState;
  onWake: () => void;
}) {
  const Icon = state === 'waking' ? Loader2 : Moon;
  return (
    <div
      role="status"
      className="mb-2 flex items-center gap-2 rounded-md border border-border bg-background/95 px-3 py-2 text-left text-sm text-muted-foreground shadow-sm"
    >
      <Icon
        className={`h-4 w-4 shrink-0 text-amber-500 ${state === 'waking' ? 'animate-spin' : ''}`}
      />
      <span className="min-w-0 flex-1">{TEXT[state]}</span>
      {state !== 'waking' && (
        <Button size="sm" variant="outline" onClick={onWake}>
          {state === 'asleep' ? 'Wake it up' : 'Try again'}
        </Button>
      )}
    </div>
  );
}
