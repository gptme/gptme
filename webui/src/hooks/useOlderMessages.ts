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
  const loadingOlderMessagesRef = useRef(false);
  const isLoadingOlderMessages$ = useObservable(false);
  const isLoadingOlderMessages = use$(isLoadingOlderMessages$);

  const loadOlderMessages = async (downTo?: number) => {
    const conv$ = conversations$.get(conversationId);
    if (!conv$) return;
    const logOffset = conv$.logOffset.peek();
    if (logOffset <= 0) return;
    if (loadingOlderMessagesRef.current) return;
    loadingOlderMessagesRef.current = true;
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
      loadingOlderMessagesRef.current = false;
      isLoadingOlderMessages$.set(false);
    }
  };

  return { isLoadingOlderMessages, loadOlderMessages };
}
