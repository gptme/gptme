import { test, expect } from '@playwright/test';

// Text for screen readers is positioned. Without a positioned scroll container it is
// not clipped with the list: every chat below the fold made the whole page taller, and
// scrolling on at the end of a chat moved the app out of the window, leaving it white.
test('chats below the fold do not make the page scroll', async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 200 });
  await page.goto('/chat?demo=1');
  const list = page.getByTestId('conversation-list');
  await expect(list.getByTestId('conversation-title').first()).toBeVisible();

  const hidden = await list.evaluate((el) => el.scrollHeight - el.clientHeight);
  expect(hidden, 'every chat fits, so this shows nothing').toBeGreaterThan(50);

  const pageOverflow = await page.evaluate(
    () => document.documentElement.scrollHeight - window.innerHeight
  );
  expect(pageOverflow).toBeLessThanOrEqual(0);
});
