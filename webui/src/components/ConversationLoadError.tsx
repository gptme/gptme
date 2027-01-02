import { useEffect, useRef } from 'react';
import { AlertTriangle, RefreshCw } from 'lucide-react';
import { Button } from '@/components/ui/button';
import type { useCloudInstance } from '@/hooks/useCloudInstance';
import { CloudInstanceNotice } from './CloudInstanceNotice';
import { CloudSignInEndedBanner } from './CloudSignInEndedBanner';

/** Instead of a chat that could not be loaded. */
export function ConversationLoadError({
  error,
  signInEnded,
  cloudInstance: { state, wake },
  onRetry,
  onNewChat,
}: {
  error: string;
  signInEnded: boolean;
  cloudInstance: ReturnType<typeof useCloudInstance>;
  onRetry: () => void;
  onNewChat: () => void;
}) {
  // It couldn't load because its instance slept: load it once that is awake.
  const wasWaking = useRef(false);
  useEffect(() => {
    if (wasWaking.current && !state) onRetry();
    wasWaking.current = state === 'waking';
  }, [state, onRetry]);

  if (signInEnded || state) {
    return (
      <div className="mx-auto flex h-full max-w-2xl flex-col justify-center p-6">
        {signInEnded && <CloudSignInEndedBanner />}
        {!signInEnded && state && <CloudInstanceNotice state={state} onWake={wake} />}
      </div>
    );
  }
  return (
    <div className="flex h-full items-center justify-center p-6">
      <div className="flex max-w-md flex-col items-center gap-3 text-center">
        <AlertTriangle className="h-8 w-8 text-destructive" />
        <div className="font-medium">Failed to load conversation</div>
        <div className="break-words text-sm text-muted-foreground">{error}</div>
        <Button variant="outline" size="sm" onClick={onRetry}>
          <RefreshCw className="mr-2 h-4 w-4" />
          Retry
        </Button>
        <Button variant="ghost" size="sm" onClick={onNewChat}>
          New chat
        </Button>
      </div>
    </div>
  );
}
