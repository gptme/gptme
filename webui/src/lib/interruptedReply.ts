import type { Observable } from '@legendapp/state';
import type { Message } from '@/types/conversation';

/** Mark the last reply as cut off when the server did not send a saved copy. */
export function markLastReplyInterrupted(messages$: Observable<Message[]> | undefined): void {
  const lastMessage$ = messages$?.[messages$.length - 1];
  if (lastMessage$?.role.get() !== 'assistant') return;
  const content = lastMessage$.content.get();
  if (!content.toLowerCase().includes('[interrupted]')) {
    lastMessage$.content.set(content + ' [INTERRUPTED]');
  }
}
