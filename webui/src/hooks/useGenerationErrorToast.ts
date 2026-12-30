import { useCallback, useRef } from 'react';
import { useToast } from '@/components/ui/use-toast';
import { useEmbeddedContext } from '@/contexts/EmbeddedContext';

/**
 * Toast a failed generation. With `onMessage`, the error is on its message too:
 * then a credit refusal the host explains itself needs no third notice.
 */
export function useGenerationErrorToast(serverUrl: string) {
  const { toast } = useToast();
  const { getCreditPurchaseUrl } = useEmbeddedContext();
  // A ref, so a host passing a new function doesn't resubscribe the event stream.
  const latest = useRef(getCreditPurchaseUrl);
  latest.current = getCreditPurchaseUrl;
  return useCallback(
    (title: string, description: string, onMessage: boolean) => {
      if (onMessage && latest.current?.(description, serverUrl)) return;
      toast({ variant: 'destructive', title, description });
    },
    [serverUrl, toast]
  );
}
