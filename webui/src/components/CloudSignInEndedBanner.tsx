import { useState } from 'react';
import { LogIn } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { CLOUD_SIGN_IN_ENDED, openCloudSignIn } from '@/utils/cloudSession';

/** Instead of "Reconnecting" or "Cannot reach": only a new sign-in helps. */
export function CloudSignInEndedBanner({ inChat = true }: { inChat?: boolean }) {
  const [error, setError] = useState<string | null>(null);
  const signIn = () => {
    setError(null);
    openCloudSignIn().catch((err: Error) => setError(err.message));
  };
  return (
    <div
      role="status"
      className="mb-2 rounded-md border border-border bg-background/95 px-3 py-2 text-sm text-muted-foreground shadow-sm"
    >
      <div className="flex items-center gap-2">
        <LogIn className="h-4 w-4 shrink-0 text-amber-500" />
        <span className="min-w-0 flex-1">
          {CLOUD_SIGN_IN_ENDED} Sign in again to go on{inChat && ' with this chat'}.
        </span>
        <Button size="sm" variant="outline" onClick={signIn}>
          Sign in
        </Button>
      </div>
      {error && <p className="mt-1 break-words text-destructive">{error}</p>}
    </div>
  );
}
