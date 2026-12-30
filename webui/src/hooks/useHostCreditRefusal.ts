import { useCallback, useRef } from 'react';
import { useEmbeddedContext } from '@/contexts/EmbeddedContext';

/** Whether the host explains this error itself, as one of its own credit refusals. */
export function useHostCreditRefusal(): (error: string, serverUrl: string) => boolean {
  const { getCreditPurchaseUrl } = useEmbeddedContext();
  // A ref, so a host passing a new function doesn't resubscribe the event stream.
  const latest = useRef(getCreditPurchaseUrl);
  latest.current = getCreditPurchaseUrl;
  return useCallback((error, serverUrl) => Boolean(latest.current?.(error, serverUrl)), []);
}
