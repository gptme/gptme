import { test, expect } from '@playwright/test';

// After a gap in the event stream the whole history replaces the last page of it.
// The older messages above must not push a reader away from the end of the chat.
for (const [size, sentences] of [
  ['long', 20],
  ['short', 0],
] as const) {
  for (const reader of ['at the end', 'scrolled up', 'scrolling up right then'] as const) {
    test(
      `the whole history replaces the last page: ${size} messages, reader ${reader}`,
      { tag: '@dev-only' },
      async ({ page }) => {
        await page.setViewportSize({ width: 1280, height: 800 });
        await page.goto('/?demo=1');
        await page.getByText('Introduction to gptme').click();
        await expect(page.locator('[data-message-index]').first()).toBeVisible();

        const result = await page.evaluate(
          async ({ sentences, scrolledUp, scrollsThen }) => {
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
            if (scrolledUp) viewport.scrollTop -= 600;
            await frames(10);
            const before = toEnd();
            replaceLogWindow('introduction', log, 0, false);
            if (scrollsThen) {
              // Before the next frame, as a turn of the wheel would do it.
              viewport.dispatchEvent(new WheelEvent('wheel', { deltaY: -300, bubbles: true }));
              viewport.scrollTop -= 300;
            }
            await frames(40);
            return { before, after: toEnd() };
          },
          {
            sentences,
            scrolledUp: reader === 'scrolled up',
            scrollsThen: reader === 'scrolling up right then',
          }
        );

        if (reader === 'at the end') {
          expect(result).toEqual({ before: 0, after: 0 });
          await expect(page.getByText('Message 84.')).toBeInViewport();
        } else {
          expect(result.before).toBe(reader === 'scrolled up' ? 600 : 0);
          expect(result.after).toBeGreaterThan(0);
        }
      }
    );
  }
}
