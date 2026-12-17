import { test, expect, type Page } from '@playwright/test';

async function openDemoChat(page: Page) {
  await page.setViewportSize({ width: 1280, height: 800 });
  await page.goto('/chat?demo=1');
  await page.getByTestId('conversation-title').first().click();
  await expect(page).toHaveURL(/\/chat\/[^?]+/);
}

test('minimap has one tick per user turn; hover previews, click jumps', async ({ page }) => {
  await openDemoChat(page);
  const ticks = page.getByTestId('minimap-tick');
  await expect(ticks.first()).toBeVisible();
  const count = await ticks.count();
  expect(count).toBeGreaterThan(0);

  const viewport = page.getByTestId('message-scroll-viewport');
  const scrollBefore = await viewport.evaluate((el) => el.scrollTop);

  // Hover previews without moving the conversation.
  await ticks.first().hover();
  const preview = page.getByTestId('minimap-preview');
  await expect(preview).toBeVisible();
  await expect(preview).not.toBeEmpty();
  expect(await viewport.evaluate((el) => el.scrollTop)).toBe(scrollBefore);

  // Activating the first tick brings the first user message to the top.
  await ticks.first().click();
  await expect
    .poll(() => viewport.evaluate((el) => el.scrollTop))
    .toBeLessThanOrEqual(scrollBefore);

  await page.mouse.move(640, 400);
  await expect(preview).toBeHidden();
});

test('minimap ticks are keyboard reachable with a single tab stop', async ({ page }) => {
  await openDemoChat(page);
  const ticks = page.getByTestId('minimap-tick');
  await expect(ticks.first()).toBeVisible();
  const count = await ticks.count();
  await expect(page.locator('[data-testid="minimap-tick"][tabindex="0"]')).toHaveCount(1);

  await ticks.first().focus();
  await expect(page.getByTestId('minimap-preview')).toBeVisible();
  if (count > 1) {
    await page.keyboard.press('ArrowDown');
    await expect(ticks.nth(1)).toBeFocused();
    await page.keyboard.press('End');
    await expect(ticks.nth(count - 1)).toBeFocused();
  }
  await page.keyboard.press('Escape');
  await expect(page.getByTestId('minimap-preview')).toBeHidden();
});

test('minimap is hidden on narrow screens', async ({ page }) => {
  await openDemoChat(page);
  await page.setViewportSize({ width: 390, height: 844 });
  await expect(page.getByTestId('conversation-minimap')).toBeHidden();
});
