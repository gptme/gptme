import { test, expect } from '@playwright/test';

// After a gap in the event stream the whole history replaces the last page of it.
// The older messages above must not push a reader away from the end of the chat.
for (const [size, sentences] of [
  ['long', 20],
  ['short', 0],
] as const) {
  for (const reader of [
    'at the end',
    'typing right then',
    'scrolled up',
    'scrolling up right then',
    'pressing PageUp right then',
  ] as const) {
    test(
      `the whole history replaces the last page: ${size} messages, reader ${reader}`,
      { tag: '@dev-only' },
      async ({ page }) => {
        await page.setViewportSize({ width: 1280, height: 800 });
        await page.goto('/?demo=1');
        await page.getByText('Introduction to gptme').click();
        await expect(page.locator('[data-message-index]').first()).toBeVisible();

        const result = await page.evaluate(
          async ({ sentences, reader }) => {
            const { replaceLogWindow } = await import('/src/stores/conversations.ts');
            const viewport = document.querySelector('[data-testid="message-scroll-viewport"]')!;
            const frames = async (count: number) => {
              for (let i = 0; i < count; i++) {
                await new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));
              }
            };
            const toEnd = () =>
              Math.round(viewport.scrollHeight - viewport.scrollTop - viewport.clientHeight);
            const log = Array.from({ length: 85 }, (_, i) => ({
              role: i % 2 ? ('assistant' as const) : ('user' as const),
              content: `Message ${i}. ${'We talked about the budget. '.repeat(sentences)}`,
              timestamp: '2026-01-01T00:00:00Z',
            }));
            replaceLogWindow('introduction', log.slice(35), 35, true);
            await frames(40);
            if (reader === 'scrolled up') viewport.scrollTop -= 600;
            await frames(10);
            const before = toEnd();
            replaceLogWindow('introduction', log, 0, false);
            // Before the next frame, as a turn of the wheel or a key would do it.
            if (reader === 'scrolling up right then') {
              viewport.dispatchEvent(new WheelEvent('wheel', { deltaY: -300, bubbles: true }));
              viewport.scrollTop -= 300;
            } else if (reader === 'pressing PageUp right then') {
              // With nothing focused, the browser sends keys to the body.
              document.body.dispatchEvent(
                new KeyboardEvent('keydown', { key: 'PageUp', bubbles: true })
              );
              viewport.scrollTop -= 300;
            } else if (reader === 'typing right then') {
              document
                .querySelector('textarea')!
                .dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowUp', bubbles: true }));
            }
            await frames(40);
            return { before, after: toEnd() };
          },
          { sentences, reader }
        );

        if (reader === 'at the end' || reader === 'typing right then') {
          expect(result).toEqual({ before: 0, after: 0 });
          await expect(page.getByText('Message 84.')).toBeInViewport();
        } else {
          if (reader === 'scrolled up') {
            // Newly visible rows replace estimated heights after the scroll, so
            // the settled distance need not equal the requested 600px movement.
            expect(result.before).toBeGreaterThan(0);
          } else {
            expect(result.before).toBe(0);
          }
          expect(result.after).toBeGreaterThan(0);
        }
      }
    );
  }
}
