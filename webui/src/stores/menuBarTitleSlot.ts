import { useSyncExternalStore } from 'react';

/**
 * The element in the app's top bar that holds the current conversation's
 * title. MenuBar registers it; ConversationTitleBar portals into it so the
 * window has one top bar instead of a second title row above the chat.
 * Pages without a conversation leave it empty.
 */
let slot: HTMLElement | null = null;
const listeners = new Set<() => void>();

export function setMenuBarTitleSlot(element: HTMLElement | null): void {
  if (slot === element) return;
  slot = element;
  listeners.forEach((listener) => listener());
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function useMenuBarTitleSlot(): HTMLElement | null {
  return useSyncExternalStore(
    subscribe,
    () => slot,
    () => null
  );
}
