// Keeps the prerendered scrollback (components/Scrollback.tsx) going: retypes
// its entries at the bottom, one after another, like a live terminal.

/** Characters shown per text node once `shown` characters have been typed. */
export function typedLengths(lengths: number[], shown: number): number[] {
  let left = Math.max(0, shown);
  return lengths.map((n) => {
    const take = Math.min(n, left);
    left -= take;
    return take;
  });
}

/**
 * Calls `step` again after the delay it returns, for as long as `canRun` holds.
 * Call the returned function whenever that may have changed: it resumes where
 * it left off, and never runs two timers at once.
 */
export function createPlayer(canRun: () => boolean, step: () => number, resumeMs: number): () => void {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const tick = () => {
    timer = undefined;
    if (canRun()) timer = setTimeout(tick, step());
  };
  return () => {
    if (!canRun()) {
      clearTimeout(timer);
      timer = undefined;
    } else if (timer === undefined) {
      timer = setTimeout(tick, resumeMs);
    }
  };
}

const TYPE_MS = 26;
const OUTPUT_MS = 450;
const NEXT_MS = 1900;

export function startScrollback(root: HTMLElement): void {
  const view = root.querySelector<HTMLElement>("[data-scrollback-view]");
  const list = view?.querySelector("ol");
  const toggle = root.querySelector<HTMLButtonElement>("[data-scrollback-toggle]");
  if (!view || !list || !toggle) return;

  const templates = [...list.children].map((li) => li.cloneNode(true) as HTMLElement);
  if (templates.length === 0) return;

  // With reduced motion it only plays when asked to.
  let playing = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  let visible = false;
  let hovered = false;
  let focused = false;
  let next = 0;
  let step: (() => number) | undefined;

  // In a column-reverse box the bottom is scrollTop 0, and older lines are negative.
  const atBottom = () => Math.abs(view.scrollTop) < 8;
  const running = () => playing && visible && !hovered && !focused && atBottom() && !document.hidden;

  const typeEntry = (): (() => number) => {
    const li = templates[next].cloneNode(true) as HTMLElement;
    next = (next + 1) % templates.length;
    const typed = li.querySelector<HTMLElement>("[data-type]");
    const out = li.querySelector<HTMLElement>("[data-out]");
    const nodes: Text[] = [];
    if (typed) {
      const walker = document.createTreeWalker(typed, NodeFilter.SHOW_TEXT);
      while (walker.nextNode()) nodes.push(walker.currentNode as Text);
    }
    const full = nodes.map((n) => n.data);
    const total = full.reduce((sum, s) => sum + s.length, 0);
    let shown = 0;
    const draw = () => {
      typedLengths(full.map((s) => s.length), shown).forEach((n, i) => {
        nodes[i].data = full[i].slice(0, n);
      });
    };
    draw();
    if (out) out.hidden = true;
    li.dataset.typing = "";
    list.append(li);
    // Keep two rounds of history to scroll back through.
    while (list.children.length > templates.length * 2) list.firstElementChild?.remove();

    return () => {
      if (shown < total) {
        shown += 1;
        draw();
        return shown < total ? TYPE_MS : OUTPUT_MS;
      }
      if (out) out.hidden = false;
      delete li.dataset.typing;
      step = undefined;
      return NEXT_MS;
    };
  };

  const update = createPlayer(running, () => (step ??= typeEntry())(), OUTPUT_MS);

  const label = () => {
    toggle.textContent = playing ? "Pause" : "Play";
  };
  label();
  toggle.hidden = false;
  toggle.addEventListener("click", () => {
    playing = !playing;
    if (playing) view.scrollTop = 0;
    label();
    update();
  });
  // Hold still while someone is reading or has scrolled back.
  view.addEventListener("pointerenter", (e) => {
    hovered = e.pointerType === "mouse";
    update();
  });
  view.addEventListener("pointerleave", () => {
    hovered = false;
    update();
  });
  // Only for keyboard focus: a click also focuses the list, and would hold it after the mouse has left.
  view.addEventListener("focus", () => {
    focused = view.matches(":focus-visible");
    update();
  });
  view.addEventListener("blur", () => {
    focused = false;
    update();
  });
  view.addEventListener("scroll", update, { passive: true });
  document.addEventListener("visibilitychange", update);
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    update();
  }, { threshold: 0.4 }).observe(view);
}
