import { test, expect } from '@playwright/test';

// Playwright hides scrollbars. Most desktops show them, and there the message list
// gets narrower when a loaded chat first overflows the viewport. That was taken for
// a resized window, and the hold on the reader's place kept the chat at its top.
test.use({ launchOptions: { ignoreDefaultArgs: ['--hide-scrollbars'] } });

test(
  'a long chat opens at its end where scrollbars take up room',
  { tag: '@dev-only' },
  async ({ page }) => {
    await page.setViewportSize({ width: 1280, height: 800 });
    await page.goto('/?demo=1');
    await page.getByText('Introduction to gptme').click();
    await expect(page.locator('[data-message-index]').first()).toBeVisible();

    const result = await page.evaluate(async () => {
      const { replaceLog } = await import('/src/stores/conversations.ts');
      const viewport = document.querySelector('[data-testid="message-scroll-viewport"]')!;
      const frames = async (count: number) => {
        for (let i = 0; i < count; i++) {
          await new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));
        }
      };
      const timestamp = '2026-01-01T00:00:00Z';
      // The pane is there before the messages are, as when a chat is loading.
      replaceLog('introduction', []);
      await frames(20);
      const emptyWidth = viewport.clientWidth;
      replaceLog(
        'introduction',
        Array.from({ length: 60 }, (_, i) => ({
          role: i % 2 ? ('assistant' as const) : ('user' as const),
          content: `Message ${i}. ${'We talked about the budget. '.repeat(20)}`,
          timestamp,
        }))
      );
      await frames(40);
      return {
        scrollbar: emptyWidth - viewport.clientWidth,
        toEnd: Math.round(viewport.scrollHeight - viewport.scrollTop - viewport.clientHeight),
      };
    });

    expect(result.scrollbar, 'this browser shows no scrollbar').toBeGreaterThan(0);
    expect(result.toEnd).toBe(0);
    await expect(page.getByText('Message 59.')).toBeInViewport();
  }
);
