import { useCallback, useMemo, useRef, type MutableRefObject } from 'react';
import type { Virtualizer } from '@tanstack/react-virtual';

/** A character in the transcript and where it sat relative to the viewport top. */
interface Anchor {
  node: Text;
  offset: number;
  top: number;
}

/** A message in view when the log was replaced, and where its row began. */
interface MessageAnchor {
  message: number;
  top: number;
}

/** The virtual row that shows a message (absolute index), -1 if none does. */
type RowOfMessage = (message: number) => number;

export interface ReadingAnchor {
  /** Ref for the virtual list element, a direct child of the scroll container. */
  listRef: (list: HTMLElement | null) => void;
  /**
   * Call before every replaced log is rendered, while the old rows are still
   * there. Only a reader who scrolled up has a place to keep.
   */
  beforeReplace: (scrolledUp: boolean) => void;
  /** Call once the replaced log is in the document. */
  afterReplace: (rowOf: RowOfMessage) => void;
  /** The app moves the view itself: stop holding the reader's place. */
  release: () => void;
}

type Controls = Omit<ReadingAnchor, 'listRef'>;

// Frames without movement before the layout counts as settled, and the most
// frames to wait for that after the last width change.
const SETTLED_FRAMES = 8;
const MAX_FRAMES = 120;
// Input that means the reader is moving the view themselves.
const USER_INPUT_EVENTS = ['wheel', 'touchstart', 'pointerdown', 'keydown'] as const;
// Keys that move the view. A letter typed into the composer is not the reader
// moving the transcript, so it must not end the hold (gptme/gptme#6663).
const SCROLL_KEYS = new Set(['ArrowUp', 'ArrowDown', 'PageUp', 'PageDown', 'Home', 'End', ' ']);

/** A control the reader types into, rather than the transcript itself. */
function isEditable(target: EventTarget | null): boolean {
  return (
    target instanceof HTMLElement &&
    (target.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(target.tagName))
  );
}
// The app moving the view on purpose (e.g. "Back to conversation"). The target
// is unknown until the jump lands, so the held place must not be put back over it.
const JUMP_EVENT = 'gptme:jump-to-message';

/** The box of the first rendered character at or after `offset`, if any. */
function charRect(node: Text, offset: number): DOMRect | undefined {
  const range = document.createRange();
  // Collapsed whitespace has no box, so look on to the next character.
  for (let i = offset; i < node.length; i++) {
    range.setStart(node, i);
    range.setEnd(node, i + 1);
    const rect = range.getClientRects?.()[0];
    if (rect && rect.height > 0) return rect;
  }
  return undefined;
}

interface Line {
  node: Text;
  offset: number;
  y: number;
}

/**
 * The highest line under `node` that ends below `top`, if higher than `best`.
 * Document order is not enough: a message's date stamp can come first in the
 * DOM and be drawn under its text.
 */
function highestLine(node: Node, top: number, best: Line | null): Line | null {
  if (node instanceof Text) {
    if (!node.data.trim()) return best;
    let low = 0;
    let high = node.length;
    while (low < high) {
      const middle = (low + high) >> 1;
      const rect = charRect(node, middle);
      if (!rect || rect.bottom > top) high = middle;
      else low = middle + 1;
    }
    const rect = charRect(node, low);
    return rect && (!best || rect.top < best.y) ? { node, offset: low, y: rect.top } : best;
  }
  // A closed disclosure shows only its summary. Its hidden text has no boxes,
  // so searching it would read every character for nothing.
  if (node instanceof HTMLDetailsElement && !node.open) {
    const summary = node.querySelector(':scope > summary');
    return summary ? highestLine(summary, top, best) : best;
  }
  if (node instanceof Element) {
    const rect = node.getBoundingClientRect();
    // Skip subtrees above the viewport or below the best line so far. A
    // zero-height box (display: contents) says nothing about its children.
    if (rect.height > 0 && (rect.bottom <= top || (best && rect.top >= best.y))) return best;
  }
  for (const child of node.childNodes) best = highestLine(child, top, best);
  return best;
}

/** The character to hold on to: on the highest line of the first visible row. */
function findAnchorChar(list: Element, top: number): Line | null {
  for (const row of list.children) {
    const line = highestLine(row, top, null);
    if (line) return line;
  }
  return null;
}

/**
 * Keeps the reader's place when the message list changes width, e.g. when a side
 * panel opens or closes and everything above the reader rewraps.
 *
 * Neither the virtualizer's scroll correction nor CSS scroll anchoring holds the
 * line being read across that, and together they leave a permanent drift
 * (gptme/gptme#6651). So remember the character at the top of the viewport while
 * the width is stable, and put it back there while the layout settles. The same
 * character is kept until the reader scrolls, so closing the panel again lands
 * exactly where it started. A reader at the bottom stays at the bottom.
 *
 * A replaced log (e.g. the whole history after a reconnect) mounts new rows, so
 * no character survives it. There the message at the top of the viewport is held
 * instead, by its index in the conversation.
 *
 * Jumps aimed at another conversation's pane are ignored, so split
 * panes keep their own held place.
 */
export function useReadingAnchor<TScroll extends Element, TItem extends Element>(
  virtualizerRef: MutableRefObject<Virtualizer<TScroll, TItem>>,
  conversationId: string,
  isStreaming: () => boolean
): ReadingAnchor {
  const controlsRef = useRef<Controls | null>(null);
  const cleanupRef = useRef<(() => void) | null>(null);
  const isStreamingRef = useRef(isStreaming);
  isStreamingRef.current = isStreaming;

  const listRef = useCallback(
    (list: HTMLElement | null) => {
      cleanupRef.current?.();
      cleanupRef.current = null;
      controlsRef.current = null;
      const container = list?.parentElement;
      if (!list || !container || typeof ResizeObserver === 'undefined') return;
      // The minimap and scroll-to-bottom button sit beside the viewport.
      const pane = container.parentElement ?? container;

      let width = container.clientWidth;
      let scrollTop = container.scrollTop;
      let scrollHeight = container.scrollHeight;
      // Start from the real position, not an assumed bottom: a list can mount
      // scrolled to a restored position.
      let atBottom = container.scrollHeight - container.scrollTop - container.clientHeight <= 1;
      let anchor: Anchor | null = null;
      // Messages in view before the log was replaced, top one first. Set only
      // from then until the hold that follows it ends.
      let messages: MessageAnchor[] = [];
      let rowOf: RowOfMessage | null = null;
      let holdFrame: number | null = null;
      let stableFrames = 0;
      let frames = 0;

      const anchorTop = (node: Text, offset: number) => {
        const rect = node.isConnected && offset < node.length ? charRect(node, offset) : undefined;
        return rect ? rect.top - container.getBoundingClientRect().top : null;
      };

      // Record where the reader is. The held character only changes once the
      // viewport has scrolled; content moving under it just updates its offset.
      const remember = () => {
        const scrolled = container.scrollTop !== scrollTop;
        scrollTop = container.scrollTop;
        const height = container.scrollHeight;
        // A streaming reply grows the list before its auto-scroll lands, and the
        // observers can fire again with the height unchanged. Growth alone must
        // not end the bottom state, or a reader following the stream would be
        // anchored to mid-transcript text for that window. Carry the state
        // forward while the reader has not scrolled and the list was scrollable:
        // inferring it from one growth step drops it on the next notification.
        // Content filling in from empty at scrollTop 0 is not a reader at the
        // bottom, because the list was not scrollable yet (gptme/gptme#6663).
        // Static disclosure expansion is not stream growth: once it leaves the
        // reader above the bottom, keep that text rather than jumping past it.
        const followedBottom =
          isStreamingRef.current() &&
          !scrolled &&
          atBottom &&
          scrollHeight - container.clientHeight > 1;
        scrollHeight = height;
        atBottom = height - scrollTop - container.clientHeight <= 1 || followedBottom;
        if (atBottom) {
          anchor = null;
          return;
        }
        if (!scrolled && anchor) {
          const top = anchorTop(anchor.node, anchor.offset);
          if (top !== null) {
            anchor.top = top;
            return;
          }
        }
        const found = findAnchorChar(list, container.getBoundingClientRect().top);
        const top = found && anchorTop(found.node, found.offset);
        anchor = found && top !== null ? { node: found.node, offset: found.offset, top } : null;
      };

      const visibleMessages = () => {
        const { top, bottom } = container.getBoundingClientRect();
        return [...list.querySelectorAll<HTMLElement>('[data-message-index]')].flatMap((row) => {
          const rect = row.getBoundingClientRect();
          return rect.height > 0 && rect.bottom > top && rect.top < bottom
            ? [{ message: Number(row.dataset.messageIndex), top: rect.top - top }]
            : [];
        });
      };

      // The first of those messages that the new log still shows.
      const heldMessage = () => messages.find(({ message }) => rowOf && rowOf(message) >= 0);

      const restoreMessage = (held: MessageAnchor) => {
        const row = list.querySelector(`[data-message-index="${held.message}"]`);
        const before = container.scrollTop;
        if (row) {
          const top = row.getBoundingClientRect().top - container.getBoundingClientRect().top;
          if (Math.abs(top - held.top) < 1) return false;
          container.scrollTop += top - held.top;
        } else {
          // Not rendered yet: go to about where it is. The next frame corrects it.
          const start = virtualizerRef.current.getOffsetForIndex(rowOf!(held.message), 'start');
          if (start) container.scrollTop = start[0] - held.top;
        }
        return container.scrollTop !== before;
      };

      const restore = () => {
        const held = heldMessage();
        if (held) return restoreMessage(held);
        if (atBottom) {
          const bottom = container.scrollHeight - container.clientHeight;
          if (Math.abs(bottom - container.scrollTop) < 1) return false;
          container.scrollTop = bottom;
          return true;
        }
        const top = anchor && anchorTop(anchor.node, anchor.offset);
        if (!anchor || top === null || Math.abs(top - anchor.top) < 1) return false;
        // The target can lie beyond the scroll range (content below the held
        // character rewrapped shorter and the browser clamped scrollTop). A
        // write that changes nothing is not movement: counting it as movement
        // would keep the hold alive for MAX_FRAMES and force the browser's and
        // the virtualizer's own corrections off for that whole window.
        const before = container.scrollTop;
        container.scrollTop += top - anchor.top;
        return container.scrollTop !== before;
      };

      // Nothing to put back: the held character left the document, or none was
      // found. Holding anyway would switch off the browser's and the
      // virtualizer's own corrections for nothing.
      const anchorLost = () =>
        !atBottom && !heldMessage() && (!anchor || anchorTop(anchor.node, anchor.offset) === null);

      const release = () => {
        messages = [];
        if (rowOf) {
          // From here on a character of the new rows can be held again.
          rowOf = null;
          anchor = null;
        }
        if (holdFrame === null) return;
        cancelAnimationFrame(holdFrame);
        holdFrame = null;
        container.style.overflowAnchor = '';
        virtualizerRef.current.shouldAdjustScrollPositionOnItemSizeChange = undefined;
        scrollTop = container.scrollTop;
        scrollHeight = container.scrollHeight;
        if (!anchor) remember();
      };

      controlsRef.current = {
        beforeReplace: (scrolledUp) => {
          if (!scrolledUp) release();
          // A second replacement before the first has settled: the place is known.
          else if (!rowOf) messages = visibleMessages();
        },
        afterReplace: (find) => {
          if (messages.length === 0) return;
          rowOf = find;
          atBottom = false;
          hold();
        },
        release,
      };

      // The app is about to move the view itself, and may change the width in the
      // same breath. Forget the held place so the move lands where it is aimed.
      // Jumps name their conversation: another pane's jump must not clear this one.
      const onJump = (event: Event) => {
        const detail = (event as CustomEvent<{ conversationId?: string }>).detail;
        if (detail?.conversationId !== conversationId) return;
        release();
        anchor = null;
        atBottom = false;
      };

      const settle = () => {
        if (anchorLost()) {
          release();
          remember();
          return;
        }
        const moved = restore();
        stableFrames = moved ? 0 : stableFrames + 1;
        frames++;
        if (stableFrames >= SETTLED_FRAMES || frames >= MAX_FRAMES) release();
        else holdFrame = requestAnimationFrame(settle);
      };

      // While holding, this is the only thing allowed to move the viewport.
      const hold = () => {
        width = container.clientWidth;
        if (anchorLost()) {
          release();
          remember();
          return;
        }
        stableFrames = 0;
        frames = 0;
        container.style.overflowAnchor = 'none';
        virtualizerRef.current.shouldAdjustScrollPositionOnItemSizeChange = () => false;
        restore();
        if (holdFrame === null) holdFrame = requestAnimationFrame(settle);
      };

      // A hidden pane has no width: keep what was recorded until it is shown, and
      // don't treat its first width as a change.
      const widthChanged = () =>
        width > 0 && container.clientWidth > 0 && container.clientWidth !== width;

      const onScroll = () => {
        if (widthChanged()) hold();
        else if (holdFrame === null && container.scrollTop !== scrollTop) remember();
      };

      // A list that did not overflow the viewport was only trivially "at the
      // bottom". Once it grows past it, a classic scrollbar can narrow the
      // container in the same pass, so the width change would hold that stale
      // bottom and snap a reader at the top down to it (gptme/gptme#6663). Take
      // the new geometry first, as a reader who has not scrolled is not at the bottom.
      // A streaming reply is different: its reader follows it down, so the bottom stays.
      const leftVacuousBottom = () =>
        !isStreamingRef.current() &&
        atBottom &&
        scrollHeight - container.clientHeight <= 1 &&
        container.scrollHeight - container.clientHeight > 1 &&
        container.scrollTop === scrollTop;

      // The viewport changed size, or the list changed height.
      const onLayout = () => {
        if (widthChanged()) {
          // Nothing is above that reader, so there is no place to hold. Holding the
          // top would undo the scroll to the end of a chat that just loaded.
          if (leftVacuousBottom()) {
            release();
            width = container.clientWidth;
            remember();
          } else hold();
        }
        // Content rewrapped during a hold: correct it straight away.
        else if (holdFrame !== null) restore();
        else if (container.clientWidth > 0) {
          width = container.clientWidth;
          remember();
        }
      };

      const resizeObserver = new ResizeObserver(onLayout);
      // The virtualizer writes the list's height as a style. Watching that rather
      // than its size avoids a ResizeObserver loop with the row measurements.
      const heightObserver = new MutationObserver(onLayout);

      // Typing or clicking into the composer is not the reader moving the
      // transcript: it must not cancel a hold that is still settling.
      const onUserInput = (event: Event) => {
        if (isEditable(event.target)) return;
        if (event.type === 'keydown' && !SCROLL_KEYS.has((event as KeyboardEvent).key)) return;
        release();
      };

      container.addEventListener('scroll', onScroll, { passive: true });
      // Capture, so the hold is gone before a control's own handler scrolls.
      USER_INPUT_EVENTS.forEach((type) =>
        pane.addEventListener(type, onUserInput, { capture: true, passive: true })
      );
      window.addEventListener(JUMP_EVENT, onJump);
      resizeObserver.observe(container);
      heightObserver.observe(list, { attributeFilter: ['style'] });

      cleanupRef.current = () => {
        release();
        resizeObserver.disconnect();
        heightObserver.disconnect();
        container.removeEventListener('scroll', onScroll);
        window.removeEventListener(JUMP_EVENT, onJump);
        USER_INPUT_EVENTS.forEach((type) =>
          pane.removeEventListener(type, onUserInput, { capture: true })
        );
      };
    },
    [virtualizerRef, conversationId]
  );

  return useMemo(
    () => ({
      listRef,
      beforeReplace: (scrolledUp) => controlsRef.current?.beforeReplace(scrolledUp),
      afterReplace: (rowOf) => controlsRef.current?.afterReplace(rowOf),
      release: () => controlsRef.current?.release(),
    }),
    [listRef]
  );
}
