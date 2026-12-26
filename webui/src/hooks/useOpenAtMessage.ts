import { useEffect, useRef, useState } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import { openAtFrom, type OpenAt } from '@/utils/openAtMessage';

// Older messages to load before the one that was found, for context.
const CONTEXT_MESSAGES = 10;
// Requests for the same older page: it can be dropped when the log changes meanwhile.
const MAX_LOADS = 2;

interface Args {
  conversationId: string;
  /** The branch on show: a hit's position is in the log of main. */
  branch: string;
  showMain: () => void;
  /** Messages in the loaded window; 0 while the conversation loads. */
  messageCount: number;
  /** Absolute index of the first loaded message. */
  logOffset: number;
  /** Load older messages, down to this absolute index. */
  loadOlder: (downTo: number) => Promise<void>;
  open: (openAt: OpenAt) => void;
}

/** Stand at the message that a text search found, once per navigation. */
export function useOpenAtMessage({
  conversationId,
  branch,
  showMain,
  messageCount,
  logOffset,
  loadOlder,
  open,
}: Args): void {
  const location = useLocation();
  const navigate = useNavigate();
  const openAt = openAtFrom(location, conversationId);
  // A rewrite of the URL keeps the id, a new click makes a new one.
  const openedRef = useRef<string | null>(null);
  const loadsRef = useRef({ key: '', count: 0 });
  const [loadsEnded, setLoadsEnded] = useState(0);
  const cancelRef = useRef<(() => void) | null>(null);
  // The browser keeps the state through a reload and Back: once used, it goes.
  const forget = () => {
    const { pathname, search, hash, state } = location;
    navigate({ pathname, search, hash }, { replace: true, state: { ...state, openAt: undefined } });
  };
  const callbacksRef = useRef({ loadOlder, open, forget, showMain });
  callbacksRef.current = { loadOlder, open, forget, showMain };

  useEffect(() => {
    if (!openAt || messageCount === 0 || openedRef.current === openAt.id) return;
    // The search read the log of main; on a backup branch the index is another message.
    if (branch !== 'main') {
      callbacksRef.current.showMain();
      return;
    }
    if (openAt.messageIndex < logOffset) {
      const key = `${openAt.id}:${logOffset}`;
      if (loadsRef.current.key !== key) loadsRef.current = { key, count: 0 };
      if (loadsRef.current.count++ >= MAX_LOADS) return;
      // Runs again when the older page moved the window, or when it did not come.
      void callbacksRef.current
        .loadOlder(Math.max(0, openAt.messageIndex - CONTEXT_MESSAGES))
        .finally(() => setLoadsEnded((n) => n + 1));
      return;
    }
    // A search can see messages that a cached transcript lacks: wait for them.
    if (openAt.messageIndex >= logOffset + messageCount) return;
    openedRef.current = openAt.id;
    // Two frames: the first lets the opened conversation draw, and lets its own
    // scroll to the newest message happen before this one.
    let frame = requestAnimationFrame(() => {
      frame = requestAnimationFrame(() => {
        callbacksRef.current.open(openAt);
        callbacksRef.current.forget();
      });
    });
    // Not cancelled when a message arrives in between: only leaving ends it.
    cancelRef.current = () => cancelAnimationFrame(frame);
  }, [openAt, branch, messageCount, logOffset, loadsEnded]);

  useEffect(
    () => () => {
      cancelRef.current?.();
      openedRef.current = null;
    },
    [conversationId]
  );
}
