import { useCallback, useSyncExternalStore, type SetStateAction } from 'react';
import type { ChatOptions } from '@/components/ChatInput';

export interface QueuedMessage {
  id?: string;
  text: string;
  /** A retry must keep the original steer ID even if its acknowledgement arrives before flush. */
  retrySteerId?: string;
  sending?: boolean;
  editDraft?: string;
  options: ChatOptions;
  uploadFailed?: boolean;
  /** The send may have been saved server-side; never repost without an explicit check. */
  saveUnknown?: boolean;
  missingFiles?: string[];
}

const queues = new Map<string, QueuedMessage[]>();
/** Queues of chats no composer shows right now, as this page last knew them. */
const parked = new Map<string, QueuedMessage[]>();
/** What this page last wrote to storage: anything else there is another tab's doing. */
const written = new Map<string, string>();
const listeners = new Set<() => void>();
const empty: QueuedMessage[] = [];
const newId = () =>
  globalThis.crypto?.randomUUID?.() ?? `${Date.now()}-${Math.random().toString(36).slice(2)}`;

function parkQueues() {
  queues.forEach((items, key) => parked.set(key, items));
  queues.clear();
}

/** What a page reload does: only localStorage is left. For tests. */
export function forgetQueueMemory() {
  queues.clear();
  parked.clear();
  written.clear();
}

const interrupted = { sending: false, uploadFailed: true, saveUnknown: true };

/**
 * A queue that only this page touched goes on where it was, files included. After a
 * reload, or once another tab changed it, each message needs a Retry: sending it from
 * here could post it twice.
 */
function readQueue(key: string): QueuedMessage[] {
  const mine = parked.get(key);
  parked.delete(key);
  try {
    const stored = localStorage.getItem(`${key}:queue`);
    if (mine && stored && stored === written.get(key))
      return mine.map((item) => (item.sending ? { ...item, ...interrupted } : item));
    const saved: unknown = JSON.parse(stored || '[]');
    if (!Array.isArray(saved)) return [];
    return saved
      .filter(
        (item): item is QueuedMessage =>
          !!item &&
          typeof item.text === 'string' &&
          !!item.options &&
          typeof item.options === 'object'
      )
      .map((item) => ({
        ...item,
        id: item.id || newId(),
        sending: false,
        uploadFailed: true,
        // A send interrupted by reload has the same ambiguous outcome as a lost response.
        ...(item.sending || item.saveUnknown ? { saveUnknown: true } : {}),
      }));
  } catch {
    return [];
  }
}

/** Persist before releasing the composer; keep File objects in memory only. */
export function useMessageQueue(key: string | null) {
  const snapshot = useCallback(() => {
    if (!key) return empty;
    if (!queues.has(key)) queues.set(key, readQueue(key));
    return queues.get(key)!;
  }, [key]);
  const subscribe = useCallback((listener: () => void) => {
    listeners.add(listener);
    return () => {
      listeners.delete(listener);
      if (!listeners.size) parkQueues();
    };
  }, []);
  const items = useSyncExternalStore(subscribe, snapshot, snapshot);

  const setQueue = useCallback(
    (update: SetStateAction<QueuedMessage[]>, opts?: { memoryFallback?: boolean }) => {
      if (!key) return false;
      // The cache is parked when the last composer unmounts; a pending send's
      // captured setter must then start from storage, not an empty queue.
      const previous = queues.get(key) ?? readQueue(key);
      const next = (typeof update === 'function' ? update(previous) : update).map((item) => ({
        ...item,
        id: item.id || newId(),
      }));
      const serializable = next.map(({ options, ...item }) => {
        const {
          pendingFiles,
          onFilesUploaded: _callback,
          onPersistenceOutcome: _outcome,
          ...savedOptions
        } = options;
        const missingFiles = pendingFiles?.length
          ? pendingFiles.map((file) => file.name)
          : item.missingFiles;
        return {
          ...item,
          options: savedOptions,
          ...(missingFiles?.length ? { missingFiles, uploadFailed: true } : {}),
        };
      });
      try {
        const stored = JSON.stringify(serializable);
        if (serializable.length) localStorage.setItem(`${key}:queue`, stored);
        else localStorage.removeItem(`${key}:queue`);
        written.set(key, stored);
      } catch {
        // Settling a finished send must still unlock the UI; storage keeps the
        // stale row (restored as unconfirmed) until the next successful write.
        if (!opts?.memoryFallback) return false;
        queues.set(key, next);
        listeners.forEach((listener) => listener());
        return false;
      }
      queues.set(key, next);
      if (!listeners.size) parkQueues();
      listeners.forEach((listener) => listener());
      return true;
    },
    [key]
  );

  return [items, setQueue] as const;
}
