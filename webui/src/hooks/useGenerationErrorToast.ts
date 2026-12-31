import { useCallback, useRef } from 'react';
import { useToast } from '@/components/ui/use-toast';
import { useEmbeddedContext } from '@/contexts/EmbeddedContext';
import { conversations$ } from '@/stores/conversations';

/**
 * Toast a failed generation, after its error was put on the prompt. A credit
 * refusal the prompt shows and the host explains itself needs no third notice.
 */
export function useGenerationErrorToast(conversationId: string, serverUrl: string) {
  const { toast } = useToast();
  const { getCreditPurchaseUrl } = useEmbeddedContext();
  // A ref, so a host passing a new function doesn't resubscribe the event stream.
  const latest = useRef(getCreditPurchaseUrl);
  latest.current = getCreditPurchaseUrl;
  return useCallback(
    (title: string, description: string) => {
      const log = conversations$.get(conversationId)?.data.log.peek() ?? [];
      const prompt = log.filter((message) => message.role === 'user').at(-1);
      if (prompt?._error === description && latest.current?.(description, serverUrl)) return;
      toast({ variant: 'destructive', title, description });
    },
    [conversationId, serverUrl, toast]
  );
}
