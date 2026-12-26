import { test, expect } from '@playwright/test';

// A long message the model refuses at once: the error row arrives a few frames
// after the user's own row, while the scroll to that row is still settling.
// The list used to stop short of the error and to stop following (the settling
// scroll was read as the user scrolling up). Sweep the gap instead of relying
// on one timing, so the test does not depend on the runner's speed.
test(
  'follows a row that arrives while the scroll is settling',
  { tag: '@dev-only' },
  async ({ page }) => {
    await page.setViewportSize({ width: 1280, height: 800 });
    await page.goto('/?demo=1');
    await page.getByText('Introduction to gptme').click();
    await expect(page.locator('[data-message-index]').first()).toBeVisible();

    const shortfalls = await page.evaluate(async () => {
      const { addMessage, replaceLog } = await import('/src/stores/conversations.ts');
      const id = 'introduction';
      const viewport = () => document.querySelector('[data-testid="message-scroll-viewport"]')!;
      const frames = async (count: number) => {
        for (let i = 0; i < count; i++) {
          await new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));
        }
      };
      const timestamp = '2026-01-01T00:00:00Z';
      const long = 'We met the team and talked about the budget. '.repeat(200);
      const result: Record<string, number> = {};
      for (let gap = 0; gap <= 6; gap++) {
        replaceLog(id, [{ role: 'user', content: 'Hello', timestamp }]);
        await frames(20);
        // Start each gap as a reader at the end. Swapping the log can look like the
        // user scrolling up while the demo chat is still opening, and this short
        // page has no scroll range left to start following again by itself.
        viewport().dispatchEvent(new Event('scroll'));
        addMessage(id, { role: 'user', content: long, timestamp });
        await frames(gap);
        addMessage(id, { role: 'system', content: 'Error: the message is too long', timestamp });
        await frames(20);
        const el = viewport();
        result[`${gap} frames`] = Math.round(el.scrollHeight - el.scrollTop - el.clientHeight);
      }
      return result;
    });

    expect(Object.values(shortfalls), JSON.stringify(shortfalls)).toEqual(Array(7).fill(0));
    // The row shows the error without its 'Error:' prefix.
    await expect(page.getByText('the message is too long')).toBeInViewport();
    await expect(page.getByRole('button', { name: 'Scroll to bottom' })).toBeHidden();
  }
);
