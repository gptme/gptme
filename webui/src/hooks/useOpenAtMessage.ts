import { useEffect, useRef, useState } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import { toast } from 'sonner';
import { openAtFrom, type OpenAt } from '@/utils/openAtMessage';

// Older messages to load before the one that was found, for context.
const CONTEXT_MESSAGES = 10;
// Requests for the same page: it can be dropped when the log changes meanwhile.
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
  /** Fetch what the log has after the loaded window. */
  loadNewer: () => Promise<void>;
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
  loadNewer,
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
  // A place the loaded window never reached: dropped from the entry (a reload or
  // Back must not fetch again) but kept here, so a message the stream brings
  // later still opens. `toldRef` keeps the notice to one per click.
  const pendingRef = useRef<OpenAt | null>(null);
  const toldRef = useRef<string | null>(null);
  // A page this hook asked for that has not settled. A rerun while it is on its
  // way (a message streaming in) must not spend another retry. A page the user
  // asked for is waited on by `loadOlder` itself, so it settles when that one does.
  const inFlightRef = useRef(false);
  // The browser keeps the state through a reload and Back: once used, it goes.
  const forget = () => {
    const { pathname, search, hash, state } = location;
    navigate({ pathname, search, hash }, { replace: true, state: { ...state, openAt: undefined } });
  };
  const callbacksRef = useRef({ loadOlder, loadNewer, open, forget, showMain });
  callbacksRef.current = { loadOlder, loadNewer, open, forget, showMain };

  useEffect(() => {
    const request = openAt ?? pendingRef.current;
    // A new click replaces one that is still waiting.
    if (openAt) pendingRef.current = null;
    // Leaving the entry that holds the request ends one that waits for its frames.
    if (!request) {
      cancelRef.current?.();
      cancelRef.current = null;
      return;
    }
    // The entry is reset while another conversation's messages load (the same id
    // on another server): what waits for its frames belongs to the old window.
    if (messageCount === 0) {
      if (cancelRef.current) openedRef.current = null;
      cancelRef.current?.();
      cancelRef.current = null;
      return;
    }
    if (openedRef.current === request.id) return;
    // The search read the log of main; on a backup branch the index is another message.
    if (branch !== 'main') {
      callbacksRef.current.showMain();
      return;
    }
    // A new click replaces one that is still waiting for its frames.
    cancelRef.current?.();
    cancelRef.current = null;
    const end = logOffset + messageCount;
    const isOlder = request.messageIndex < logOffset;
    // A search also finds what another program wrote after this transcript was
    // loaded, which no live event announces.
    if (isOlder || request.messageIndex >= end) {
      const key = `${request.id}:${isOlder ? logOffset : `to ${end}`}`;
      if (loadsRef.current.key !== key) loadsRef.current = { key, count: 0 };
      if (inFlightRef.current) return;
      if (loadsRef.current.count++ >= MAX_LOADS) {
        // Out of reach after the retries: the message was edited away, or the
        // page did not come. Say so instead of leaving the click silent.
        if (toldRef.current !== request.id) {
          toldRef.current = request.id;
          pendingRef.current = request;
          toast.error('That message is no longer in this conversation.');
          callbacksRef.current.forget();
        }
        return;
      }
      const { loadOlder, loadNewer } = callbacksRef.current;
      inFlightRef.current = true;
      // Runs again when the page moved the window, or when it did not come.
      void (isOlder ? loadOlder(Math.max(0, request.messageIndex - CONTEXT_MESSAGES)) : loadNewer())
        .catch((error) => console.warn('[useOpenAtMessage] Failed to load messages:', error))
        .finally(() => {
          inFlightRef.current = false;
          setLoadsEnded((n) => n + 1);
        });
      return;
    }
    openedRef.current = request.id;
    // Two frames: the first lets the opened conversation draw, and lets its own
    // scroll to the newest message happen before this one.
    let frame = requestAnimationFrame(() => {
      frame = requestAnimationFrame(() => {
        callbacksRef.current.open(request);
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
      pendingRef.current = null;
      toldRef.current = null;
      inFlightRef.current = false;
    },
    [conversationId]
  );
}
