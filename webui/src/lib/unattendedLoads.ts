import { conversations$ } from '@/stores/conversations';

// Loads that go on after their page was left, because their conversation still
// has to start: whoever leaves a new chat or task right after creating it still
// expects it to run. Values cancel the loads; a split view can leave two.
const loads = new Map<string, (() => void)[]>();

export function keepLoading(conversationId: string, cancel: () => void) {
  loads.set(conversationId, [...(loads.get(conversationId) ?? []), cancel]);
}

/** Before a conversation is loaded anew, so that it starts only once. */
export function cancelUnattendedLoad(conversationId: string) {
  loads.get(conversationId)?.forEach((cancel) => cancel());
  loads.delete(conversationId);
}

// Loads under way, by whether they were cancelled. The event stream opens after them.
const opening = new Map<string, Map<() => boolean, Promise<void>>>();

export function trackOpening(
  conversationId: string,
  isCancelled: () => boolean,
  load: Promise<void>
) {
  const loads = opening.get(conversationId) ?? new Map<() => boolean, Promise<void>>();
  opening.set(conversationId, loads);
  loads.set(
    isCancelled,
    load.finally(() => {
      loads.delete(isCancelled);
      if (loads.size === 0) opening.delete(conversationId);
    })
  );
}

/** Whether a load that will open the chat's event stream is still under way. */
export const isOpening = (conversationId: string) =>
  [...(opening.get(conversationId)?.keys() ?? [])].some((isCancelled) => !isCancelled());

const exists = (conversationId: string) => conversations$.peek().has(conversationId);

/**
 * A step needs the event stream: waits for the load that will open it, at most a minute.
 * False if the step isn't wanted any more, because of Stop or since the chat was deleted.
 */
export async function whenOpened(conversationId: string, isStale: () => boolean) {
  const isUnwanted = () => isStale() || !exists(conversationId);
  const deadline = Date.now() + 60_000;
  while (isOpening(conversationId) && !isUnwanted() && Date.now() < deadline) {
    const pause = new Promise<void>((resolve) => setTimeout(resolve, 100));
    await Promise.race([pause, ...(opening.get(conversationId)?.values() ?? [])]);
  }
  return !isUnwanted();
}

// Chats with a message whose step is still to come, with their number.
const sends = new Map<string, number>();

/** While `send` runs, the chat goes on opening, even if its page is left. */
export async function holdOpen(conversationId: string, send: () => Promise<void>) {
  sends.set(conversationId, (sends.get(conversationId) ?? 0) + 1);
  try {
    await send();
  } finally {
    const others = sends.get(conversationId)! - 1;
    if (others > 0) sends.set(conversationId, others);
    else sends.delete(conversationId);
  }
}

export const isHeldOpen = (conversationId: string) =>
  sends.has(conversationId) && exists(conversationId);
