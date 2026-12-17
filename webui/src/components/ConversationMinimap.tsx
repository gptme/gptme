import { useRef, useState, type FC, type KeyboardEvent, type UIEvent } from 'react';
import { cn } from '@/lib/utils';
import type { TurnPreview, TurnTick } from '@/utils/turnMinimap';

interface Props {
  ticks: readonly TurnTick[];
  /** Read lazily on hover/focus so the rail does not re-render on every streamed token. */
  getPreview: (tick: TurnTick) => TurnPreview;
  onJump: (tick: TurnTick) => void;
}

// Tick length by distance from the active tick: the active one extends, its
// neighbours taper back to the resting length.
const TICK_WIDTH = ['w-5', 'w-3.5', 'w-2.5'] as const;
const REST_WIDTH = 'w-2';

/**
 * A quiet rail with one evenly spaced tick per user turn. Hover or keyboard
 * focus previews the turn without moving the conversation; click or Enter jumps.
 */
export const ConversationMinimap: FC<Props> = ({ ticks, getPreview, onJump }) => {
  const [active, setActive] = useState<number | null>(null);
  const [focusIndex, setFocusIndex] = useState(0);
  // Mirror the rail's scroll position so the preview follows its tick when a
  // long rail scrolls (PageDown, wheel) without re-rendering the conversation.
  const [railScrollTop, setRailScrollTop] = useState(0);
  const buttonsRef = useRef<(HTMLButtonElement | null)[]>([]);
  const toolbarRef = useRef<HTMLDivElement>(null);

  if (ticks.length === 0) return null;

  const rovingIndex = Math.min(focusIndex, ticks.length - 1);
  const activeTick = active !== null ? ticks[active] : undefined;
  const preview = activeTick ? getPreview(activeTick) : undefined;
  const activeButton = active !== null ? buttonsRef.current[active] : null;
  // Hide the preview when its tick has scrolled out of the rail's window.
  // offsetTop is relative to the <nav> (padding + centering offset included), so
  // compare in the toolbar's own coordinates before checking its scroll window.
  const toolbar = toolbarRef.current;
  const railHeight = toolbar?.clientHeight ?? 0;
  const tickTop = activeButton && toolbar ? activeButton.offsetTop - toolbar.offsetTop : 0;
  const activeTickVisible =
    !activeButton ||
    !railHeight ||
    (tickTop + activeButton.offsetHeight > railScrollTop && tickTop < railScrollTop + railHeight);

  const moveFocus = (index: number) => {
    const next = Math.max(0, Math.min(ticks.length - 1, index));
    setFocusIndex(next);
    buttonsRef.current[next]?.focus();
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    const keys: Record<string, number> = {
      ArrowUp: rovingIndex - 1,
      ArrowDown: rovingIndex + 1,
      Home: 0,
      End: ticks.length - 1,
    };
    if (event.key in keys) {
      event.preventDefault();
      moveFocus(keys[event.key]);
    } else if (event.key === 'Escape') {
      setActive(null);
      (event.target as HTMLElement).blur();
    }
  };

  return (
    <nav
      aria-label="Conversation turns"
      data-testid="conversation-minimap"
      className="pointer-events-none absolute left-0 top-0 z-10 hidden w-8 flex-col justify-center py-6 md:flex"
      // End above the floating composer, like the scroll-to-bottom button.
      style={{ bottom: 'max(10rem, var(--composer-height, 0px))' }}
      onMouseLeave={() => setActive(null)}
    >
      {/* Ticks shrink to 3px; past that (very long chats) the rail scrolls
          without a visible scrollbar, and focus scrolls the active tick in. */}
      <div
        ref={toolbarRef}
        role="toolbar"
        aria-orientation="vertical"
        className="pointer-events-auto flex max-h-full min-h-0 flex-col overflow-y-auto [scrollbar-width:none] [&::-webkit-scrollbar]:hidden"
        onKeyDown={handleKeyDown}
        onScroll={(event: UIEvent<HTMLDivElement>) =>
          setRailScrollTop(event.currentTarget.scrollTop)
        }
      >
        {ticks.map((tick, i) => {
          const distance = active === null ? Infinity : Math.abs(i - active);
          return (
            <button
              key={tick.logIndex}
              ref={(el) => {
                buttonsRef.current[i] = el;
              }}
              type="button"
              tabIndex={i === rovingIndex ? 0 : -1}
              aria-label={`Jump to message ${i + 1} of ${ticks.length}`}
              data-testid="minimap-tick"
              data-active={i === active || undefined}
              className="group flex h-2 min-h-[3px] shrink items-center pl-2 outline-none"
              onMouseEnter={() => setActive(i)}
              onFocus={() => {
                setActive(i);
                setFocusIndex(i);
              }}
              onBlur={() => setActive(null)}
              onClick={() => onJump(tick)}
            >
              <span
                className={cn(
                  'h-0.5 rounded-full transition-all duration-150',
                  distance < TICK_WIDTH.length ? TICK_WIDTH[distance] : REST_WIDTH,
                  distance === 0
                    ? 'bg-foreground'
                    : distance === 1
                      ? 'bg-muted-foreground/70'
                      : 'bg-muted-foreground/35',
                  'group-focus-visible:ring-2 group-focus-visible:ring-ring'
                )}
              />
            </button>
          );
        })}
      </div>

      {preview && activeButton && activeTickVisible && (
        <div
          role="tooltip"
          data-testid="minimap-preview"
          className="pointer-events-none absolute left-8 w-72 -translate-y-1/2 rounded-md border bg-popover p-3 text-xs text-popover-foreground shadow-md"
          style={{
            top: activeButton.offsetTop - railScrollTop + activeButton.offsetHeight / 2,
          }}
        >
          <p className="line-clamp-3 font-medium">{preview.user || '(empty message)'}</p>
          {preview.reply && (
            <p className="mt-2 line-clamp-3 text-muted-foreground">{preview.reply}</p>
          )}
        </div>
      )}
    </nav>
  );
};
