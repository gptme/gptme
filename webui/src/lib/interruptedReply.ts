import type { Observable } from '@legendapp/state';
import { conversations$, removeMessage } from '@/stores/conversations';
import type { Message, StreamingMessage } from '@/types/conversation';
import { sameLogMessage } from '@/utils/api';
import { findLatestAssistantIndexForError } from '@/utils/conversationErrorHandling';

/** Mark the last reply as cut off when the server did not send a saved copy. */
export function markLastReplyInterrupted(messages$: Observable<Message[]> | undefined): void {
  const lastMessage$ = messages$?.[messages$.length - 1];
  if (lastMessage$?.role.get() !== 'assistant') return;
  const content = lastMessage$.content.get();
  if (!content.toLowerCase().includes('[interrupted]')) {
    lastMessage$.content.set(content + ' [INTERRUPTED]');
  }
}

/**
 * End the reply that a provider error cut off. `saved` is the server's copy of the
 * text so far; without one, keep what was streamed and drop an empty placeholder.
 */
export function settleReplyOnError(
  conversationId: string,
  saved: Message | undefined,
  streamingMessage: (options: {
    allowComplete: boolean;
    create?: boolean;
  }) => Observable<Message> | undefined
): void {
  const conversation$ = conversations$.get(conversationId);
  const messages$ = conversation$?.data.log;
  // A reconnect may have loaded the saved copy already.
  if (saved && !messages$?.peek().some((entry) => sameLogMessage(entry, saved))) {
    // allowComplete: a reconnect may have left the streamed row without `isComplete: false`.
    const streamed$ = streamingMessage({ allowComplete: true, create: false });
    const complete: StreamingMessage = { ...saved, isComplete: true };
    if (streamed$) {
      streamed$.set(complete);
    } else if (messages$) {
      // A missed generation_started/token stream leaves no row to replace. The
      // server saved this reply immediately before its hidden failure marker.
      const marker = messages$
        .peek()
        .map((entry) => entry.role === 'system' && entry.content.startsWith('LLM request failed:'))
        .lastIndexOf(true);
      messages$.splice(marker >= 0 ? marker : messages$.length, 0, complete);
    }
    // The error row has folded the streamed text into a step: group again.
    conversation$?.stepGroupingRevision.set((value) => (value ?? 0) + 1);
  }
  const index = findLatestAssistantIndexForError(messages$?.peek());
  const reply = index >= 0 ? messages$?.peek()[index] : undefined;
  if (reply?.role !== 'assistant') return;
  if (reply.content === '') {
    if (reply.timestamp) removeMessage(conversationId, reply.timestamp);
  } else if ('isComplete' in reply) {
    (messages$![index] as Observable<StreamingMessage>).isComplete.set(true);
  }
}
