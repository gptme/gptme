import { setGenerating } from '@/stores/conversations';

/**
 * Another tab or device deleted this conversation. The text stays on screen, so
 * nobody loses what they were reading or typing, but it is gone on the server.
 */
export function deletedElsewhere(conversationId: string) {
  setGenerating(conversationId, false);
  return {
    variant: 'destructive' as const,
    title: 'This conversation was deleted',
    description:
      'It was deleted in another tab or on another device. Copy what you need from here, then start a new one.',
  };
}
