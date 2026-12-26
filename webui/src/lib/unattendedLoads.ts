// Loads that go on after their page was left, because their conversation still
// has to start: whoever leaves a new chat or task right after creating it still
// expects it to run. Values cancel the load.
const loads = new Map<string, () => void>();

export function keepLoading(conversationId: string, cancel: () => void) {
  loads.set(conversationId, cancel);
}

/** Before a conversation is loaded anew, so that it starts only once. */
export function cancelUnattendedLoad(conversationId: string) {
  loads.get(conversationId)?.();
  loads.delete(conversationId);
}
