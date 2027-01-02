import { useRef } from 'react';
import { use$, useObservable } from '@legendapp/state/react';
import type { useToast } from '@/components/ui/use-toast';
import { conversations$, prependLogPage } from '@/stores/conversations';
import { getApiErrorPresentation } from '@/utils/api';
import type { IApiClient } from '@/utils/api';

/** Pages older log messages into a conversation, one request at a time. */
export function useOlderMessages(
  conversationId: string,
  api: IApiClient,
  toast: ReturnType<typeof useToast>['toast']
) {
  // The request on its way: a second caller waits for it instead of returning at
  // once, so "the load is over" means the same to everyone who asked.
  const loadingOlderMessagesRef = useRef<Promise<void> | null>(null);
  const isLoadingOlderMessages$ = useObservable(false);
  const isLoadingOlderMessages = use$(isLoadingOlderMessages$);

  const fetchOlderMessages = async (downTo?: number) => {
    const conv$ = conversations$.get(conversationId);
    if (!conv$) return;
    const logOffset = conv$.logOffset.peek();
    if (logOffset <= 0) return;
    isLoadingOlderMessages$.set(true);
    const revision = conv$.logRevision.peek();
    try {
      const data = await api.getConversation(conversationId, {
        limit: Math.max(50, logOffset - (downTo ?? logOffset)),
        before: logOffset,
      });
      // A reconnect resync or edit replaced the window while this page was in
      // flight; the page no longer adjoins the displayed log.
      if (conv$.logRevision.peek() !== revision || conv$.logOffset.peek() !== logOffset) return;
      prependLogPage(
        conversationId,
        data.log,
        data.has_more ? (data.before ?? 0) : 0,
        data.has_more ?? false
      );
    } catch (error) {
      console.warn('[useConversation] Failed to load older messages:', error);
      const { title, description } = getApiErrorPresentation(error, {
        fallbackTitle: 'Failed to load older messages',
        fallbackDescription: 'Failed to load older messages',
      });
      toast({
        variant: 'destructive',
        title,
        description,
      });
    } finally {
      isLoadingOlderMessages$.set(false);
    }
  };

  const loadOlderMessages = (downTo?: number): Promise<void> => {
    if (loadingOlderMessagesRef.current) return loadingOlderMessagesRef.current;
    const loading = fetchOlderMessages(downTo).finally(() => {
      loadingOlderMessagesRef.current = null;
    });
    loadingOlderMessagesRef.current = loading;
    return loading;
  };

  return { isLoadingOlderMessages, loadOlderMessages };
}
