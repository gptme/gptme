import { renderHook } from '@testing-library/react';
import type { Virtualizer } from '@tanstack/react-virtual';
import { useReadingAnchor } from '../useReadingAnchor';

// jsdom has no layout: one line per character of the paragraph, each 10px tall,
// plus a date stamp that comes first in the DOM but is drawn below the text.
const LINE = 10;
const VIEWPORT = 100;

function setup(options: { height?: number; streaming?: boolean } = {}) {
  const layout = {
    width: 800,
    scrollTop: 0,
    shift: 0,
    grow: 0,
    forcedHeight: options.height ?? null,
  };

  const container = document.createElement('div');
  const list = document.createElement('div');
  const row = document.createElement('div');
  const stamp = document.createElement('span');
  const paragraph = document.createElement('p');
  stamp.textContent = 'date';
  paragraph.textContent = 'x'.repeat(100);
  row.append(stamp, paragraph);
  list.append(row);
  container.append(list);
  // The hook drops characters that have left the document.
  document.body.append(container);

  Object.defineProperties(container, {
    clientWidth: { get: () => layout.width },
    clientHeight: { get: () => VIEWPORT },
    scrollHeight: {
      get: () => layout.forcedHeight ?? 1000 + layout.shift + layout.grow,
    },
    scrollTop: {
      get: () => layout.scrollTop,
      // Browsers clamp a write to the scroll range, and the hold's correctness
      // depends on it: a clamped write must not count as movement.
      set: (value: number) => {
        const max = Math.max(
          0,
          (layout.forcedHeight ?? 1000 + layout.shift + layout.grow) - VIEWPORT
        );
        layout.scrollTop = Math.min(Math.max(value, 0), max);
      },
    },
  });
  const box = (top: number, height: number) =>
    ({ top, bottom: top + height, height, width: 100 }) as DOMRect;
  container.getBoundingClientRect = () => box(0, VIEWPORT);
  for (const element of [list, row, paragraph]) {
    element.getBoundingClientRect = () => box(layout.shift - layout.scrollTop, 1000);
  }
  stamp.getBoundingClientRect = () => box(90, LINE);

  jest.spyOn(document, 'createRange').mockImplementation(() => {
    let node: Node;
    let offset = 0;
    return {
      setStart: (start: Node, at: number) => {
        node = start;
        offset = at;
      },
      setEnd: () => {},
      getClientRects: () => [
        node.parentElement === stamp
          ? box(90, LINE)
          : box(layout.shift - layout.scrollTop + offset * LINE, LINE),
      ],
    } as unknown as Range;
  });

  const virtualizer = {} as Virtualizer<Element, Element>;
  const { result } = renderHook(() =>
    useReadingAnchor({ current: virtualizer }, 'c', () => options.streaming ?? true)
  );
  result.current.listRef(list);

  const scrollTo = (top: number) => {
    layout.scrollTop = top;
    container.dispatchEvent(new Event('scroll'));
  };
  // What rewrapping does: the width changes and the content above moves.
  const resize = (width: number, shift: number) => {
    layout.width = width;
    layout.shift = shift;
    resizeCallback();
  };

  return { layout, container, row, virtualizer, scrollTo, resize, place: result.current };
}

let resizeCallback: () => void;
let frames: Map<number, FrameRequestCallback>;
const runFrames = () => {
  while (frames.size) {
    const [id, callback] = frames.entries().next().value!;
    frames.delete(id);
    callback(0);
  }
};

describe('useReadingAnchor', () => {
  const originalResizeObserver = global.ResizeObserver;

  beforeEach(() => {
    frames = new Map();
    let nextFrame = 0;
    jest.spyOn(window, 'requestAnimationFrame').mockImplementation((callback) => {
      frames.set(++nextFrame, callback);
      return nextFrame;
    });
    jest.spyOn(window, 'cancelAnimationFrame').mockImplementation((id) => {
      frames.delete(id);
    });
    global.ResizeObserver = class {
      constructor(callback: () => void) {
        resizeCallback = callback;
      }
      observe() {}
      unobserve() {}
      disconnect() {}
    } as unknown as typeof ResizeObserver;
  });

  afterEach(() => {
    global.ResizeObserver = originalResizeObserver;
    jest.restoreAllMocks();
    document.body.replaceChildren();
  });

  it('returns to the same place after a round trip through a narrower width', () => {
    const { layout, container, virtualizer, scrollTo, resize } = setup();
    scrollTo(300);

    resize(600, 70);
    expect(layout.scrollTop).toBe(370);
    expect(container.style.overflowAnchor).toBe('none');
    expect(virtualizer.shouldAdjustScrollPositionOnItemSizeChange).toBeDefined();
    runFrames();
    expect(container.style.overflowAnchor).toBe('');
    expect(virtualizer.shouldAdjustScrollPositionOnItemSizeChange).toBeUndefined();

    resize(800, 0);
    runFrames();
    expect(layout.scrollTop).toBe(300);
  });

  it('keeps a reader at the bottom at the bottom', () => {
    const { layout, scrollTo, resize } = setup();
    scrollTo(900);

    resize(600, 200);
    runFrames();
    expect(layout.scrollTop).toBe(1100);
  });

  it('lets the app jump away from the bottom while the width changes', () => {
    // "Back to conversation" closes the side panel and asks the list to jump.
    // The reader was at the bottom; the held place must not pull the jump back.
    const { layout, scrollTo, resize } = setup();
    scrollTo(900);

    window.dispatchEvent(
      new CustomEvent('gptme:jump-to-message', {
        detail: { conversationId: 'c', messageIndex: 3 },
      })
    );
    resize(600, 200);
    scrollTo(0);
    runFrames();

    expect(layout.scrollTop).toBe(0);
  });

  it("ignores a jump aimed at another conversation's pane", () => {
    // Split view: each pane has its own hook instance. A jump in one pane must
    // not clear the other pane's held place.
    const { layout, container, scrollTo, resize } = setup();
    scrollTo(300);

    window.dispatchEvent(
      new CustomEvent('gptme:jump-to-message', {
        detail: { conversationId: 'other', messageIndex: 3 },
      })
    );
    resize(600, 70);

    expect(container.style.overflowAnchor).toBe('none');
    runFrames();
    expect(layout.scrollTop).toBe(370);
  });

  it('stays at the bottom while a streaming reply grows the list', () => {
    const { layout, scrollTo, resize } = setup();
    scrollTo(900);

    // The reply appends before the rAF auto-scroll catches up, so the layout
    // callback sees a taller list at the old scrollTop.
    layout.grow = 50;
    resize(800, 0);

    // The side panel opens before that auto-scroll lands.
    resize(600, 200);
    runFrames();

    // Still following the stream: the new bottom, not the old top line.
    expect(layout.scrollTop).toBe(1150);
  });

  it('keeps following the stream across repeated layout notifications', () => {
    const { layout, scrollTo, resize } = setup();
    scrollTo(900);

    // The reply grows the list, then the observers fire again with the height
    // unchanged, both before the rAF auto-scroll lands.
    layout.grow = 50;
    resize(800, 0);
    resize(800, 0);

    // The side panel opens before that auto-scroll lands.
    resize(600, 200);
    runFrames();

    // Still following the stream: the new bottom, not a mid-transcript line.
    expect(layout.scrollTop).toBe(1150);
  });

  it('holds expanded content rather than jumping to the new bottom', () => {
    const { layout, scrollTo, resize } = setup({ streaming: false });
    scrollTo(900);

    // A disclosure grows below the reader without scrolling. Layout observers
    // notify repeatedly before the reader opens the side panel.
    layout.grow = 400;
    resize(800, 0);
    resize(800, 0);
    resize(600, 200);
    runFrames();
    expect(layout.scrollTop).toBe(1100);

    resize(800, 0);
    runFrames();
    expect(layout.scrollTop).toBe(900);
  });

  it('does not jump to the bottom when content fills in from empty at the top', () => {
    // A conversation loads empty and fills in while the reader stays at
    // scrollTop 0. That is not a reader at the bottom: opening the side panel
    // must not scroll to the new bottom (gptme/gptme#6663).
    const { layout, resize } = setup({ height: 100 });

    // The transcript grows past the viewport without a scroll event.
    layout.forcedHeight = 900;
    resize(800, 0);
    expect(layout.scrollTop).toBe(0);

    resize(600, 0);
    runFrames();

    expect(layout.scrollTop).toBe(0);
  });

  it('does not snap a reader at the top to the bottom when a scrollbar appears', () => {
    // With classic scrollbars the list growing past the viewport also narrows the
    // container, in the same pass: the width change must not hold a place that was
    // only "the bottom" because the list was empty (gptme/gptme#6663).
    const { layout, resize } = setup({ height: 100, streaming: false });

    layout.forcedHeight = 900;
    resize(785, 0);
    runFrames();

    expect(layout.scrollTop).toBe(0);
  });

  it('lets a loaded chat scroll to its end when a scrollbar appears', () => {
    const { layout, scrollTo, resize, virtualizer } = setup({ height: 100, streaming: false });

    layout.forcedHeight = 900;
    resize(785, 0);
    expect(virtualizer.shouldAdjustScrollPositionOnItemSizeChange).toBeUndefined();
    scrollTo(800);
    runFrames();

    expect(layout.scrollTop).toBe(800);
  });

  it('keeps following a first streaming reply when a scrollbar appears', () => {
    // The same growth while a reply streams is a reader following it down.
    const { layout, resize } = setup({ height: 100, streaming: true });

    layout.forcedHeight = 900;
    resize(785, 0);
    runFrames();

    expect(layout.scrollTop).toBe(800);
  });

  it('lets the reader take over while the layout is settling', () => {
    const { layout, container, scrollTo, resize } = setup();
    scrollTo(300);
    resize(600, 70);

    container.dispatchEvent(new Event('wheel'));
    scrollTo(500);
    runFrames();

    expect(layout.scrollTop).toBe(500);
    expect(container.style.overflowAnchor).toBe('');
  });

  it('ends the hold when the correction cannot move the view', () => {
    // The content below the held line rewraps shorter, so the browser clamps
    // scrollTop to the new bottom and every correction writes the same value.
    // Counting that as movement would keep the hold (and the corrections it
    // switches off) alive for MAX_FRAMES.
    const { layout, container, scrollTo, resize } = setup({ height: 1000 });
    scrollTo(850);
    layout.forcedHeight = 950;
    resize(600, 100);

    // A few frames are enough for a correction that never moves the view to
    // settle (SETTLED_FRAMES); the bug kept the hold for MAX_FRAMES.
    for (let i = 0; i < 10 && frames.size; i++) {
      const [id, callback] = frames.entries().next().value!;
      frames.delete(id);
      callback(0);
    }

    expect(container.style.overflowAnchor).toBe('');
  });

  it('keeps holding while the reader types in the composer', () => {
    // The composer sits inside the pane: typing is not the reader moving the
    // transcript, so it must not cancel a hold that is still settling.
    const { layout, container, scrollTo, resize } = setup();
    const pane = document.createElement('main');
    const composer = document.createElement('textarea');
    document.body.append(pane);
    pane.append(container, composer);
    const { result } = renderHook(() =>
      useReadingAnchor({ current: {} as Virtualizer<Element, Element> }, 'c', () => false)
    );
    result.current.listRef(container.firstElementChild as HTMLElement);
    scrollTo(300);
    resize(600, 70);
    expect(container.style.overflowAnchor).toBe('none');

    composer.dispatchEvent(new KeyboardEvent('keydown', { key: 'a', bubbles: true }));

    expect(container.style.overflowAnchor).toBe('none');
    runFrames();
    expect(layout.scrollTop).toBe(370);
  });

  it('lets a control beside the viewport take over', () => {
    const { layout, container, scrollTo, resize } = setup();
    const pane = document.createElement('main');
    const button = document.createElement('button');
    document.body.append(pane);
    pane.append(container, button);
    // Reattach so the hook sees the pane.
    const { result } = renderHook(() =>
      useReadingAnchor({ current: {} as Virtualizer<Element, Element> }, 'c', () => false)
    );
    result.current.listRef(container.firstElementChild as HTMLElement);
    scrollTo(300);
    resize(600, 70);

    button.dispatchEvent(new Event('pointerdown', { bubbles: true }));

    expect(container.style.overflowAnchor).toBe('');
    layout.scrollTop = 900;
    runFrames();
    expect(layout.scrollTop).toBe(900);
  });

  it('does not search the hidden body of a closed disclosure', () => {
    const { row, scrollTo } = setup();
    const details = document.createElement('details');
    details.innerHTML = '<summary>Output</summary><pre>hidden output</pre>';
    row.prepend(details);
    const searched: Node[] = [];
    const createRange = jest.mocked(document.createRange).getMockImplementation()!;
    jest.mocked(document.createRange).mockImplementation(() => {
      const range = createRange.call(document);
      const setStart = range.setStart.bind(range);
      range.setStart = (node: Node, offset: number) => {
        searched.push(node);
        setStart(node, offset);
      };
      return range;
    });

    scrollTo(300);

    expect(searched.length).toBeGreaterThan(0);
    expect(searched).not.toContain(details.querySelector('pre')!.firstChild);
  });

  it('leaves the native corrections on when the held character left the document', () => {
    const { container, virtualizer, scrollTo, resize } = setup();
    scrollTo(300);
    // A remount (e.g. a log revision) replaces the text node the hook held.
    container.querySelector('p')!.textContent = 'x'.repeat(100);

    resize(600, 70);

    expect(container.style.overflowAnchor).toBe('');
    expect(virtualizer.shouldAdjustScrollPositionOnItemSizeChange).toBeUndefined();
    expect(frames.size).toBe(0);
  });

  it('hands corrections back when the held character leaves during a hold', () => {
    const { container, virtualizer, scrollTo, resize } = setup();
    scrollTo(300);
    resize(600, 70);
    expect(container.style.overflowAnchor).toBe('none');

    container.querySelector('p')!.textContent = 'x'.repeat(100);
    // The very next frame, not the eighth: nothing was being corrected.
    const [id, callback] = frames.entries().next().value!;
    frames.delete(id);
    callback(0);

    expect(container.style.overflowAnchor).toBe('');
    expect(virtualizer.shouldAdjustScrollPositionOnItemSizeChange).toBeUndefined();
  });

  describe('when the log is replaced', () => {
    const replaced = (scrolledUp: boolean) => {
      const view = setup();
      view.row.dataset.messageIndex = '7';
      view.scrollTo(300);
      view.place.beforeReplace(scrolledUp);
      return view;
    };

    it('puts the message in view back where it was', () => {
      const { layout, place } = replaced(true);
      layout.shift = 70; // older messages above
      place.afterReplace(() => 0);
      runFrames();
      expect(layout.scrollTop).toBe(370);
    });

    it('leaves a reader at the end alone, whatever was remembered before', () => {
      // The first replacement was never rendered, e.g. the chat was switched.
      const { layout, place } = replaced(true);
      place.beforeReplace(false);
      layout.shift = 70;
      place.afterReplace(() => 0);
      expect(frames.size).toBe(0);
      expect(layout.scrollTop).toBe(300);
    });

    it('forgets the place when the app moves the view itself', () => {
      const { layout, place } = replaced(true);
      place.release();
      layout.shift = 70;
      place.afterReplace(() => 0);
      expect(frames.size).toBe(0);
      expect(layout.scrollTop).toBe(300);
    });
  });

  it('stops listening once the list is detached', () => {
    const { layout, scrollTo, place } = setup();
    scrollTo(300);
    place.listRef(null);

    // A live listener would see the new width on this scroll and start holding.
    layout.width = 600;
    scrollTo(400);
    expect(frames.size).toBe(0);
  });
});
