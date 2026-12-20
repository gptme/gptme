import { test, expect, type Page } from '@playwright/test';

async function openDemoChat(page: Page, nth = 0) {
  await page.setViewportSize({ width: 1280, height: 800 });
  await page.goto('/chat?demo=1');
  await page.getByTestId('conversation-title').nth(nth).click();
  await expect(page).toHaveURL(/\/chat\/[^?]+/);
}

test('minimap has one tick per user turn; hover previews, click jumps', async ({ page }) => {
  // The longer demo chat opens at the tail and is taller than the viewport.
  await openDemoChat(page, 1);
  const ticks = page.getByTestId('minimap-tick');
  await expect(ticks.first()).toBeVisible();
  expect(await ticks.count()).toBeGreaterThan(1);

  const viewport = page.getByTestId('message-scroll-viewport');
  await expect.poll(() => viewport.evaluate((el) => el.scrollTop)).toBeGreaterThan(0);
  const scrollBefore = await viewport.evaluate((el) => el.scrollTop);

  // Hover previews without moving the conversation.
  await ticks.first().hover();
  const preview = page.getByTestId('minimap-preview');
  await expect(preview).toBeVisible();
  await expect(preview).not.toBeEmpty();
  expect(await viewport.evaluate((el) => el.scrollTop)).toBe(scrollBefore);

  // Activating the first tick brings the first user message to the top.
  await ticks.first().click();
  await expect.poll(() => viewport.evaluate((el) => el.scrollTop)).toBeLessThan(scrollBefore);

  await expect(page.getByRole('button', { name: 'Scroll to bottom' })).toBeVisible();

  await page.mouse.move(640, 400);
  await expect(preview).toBeHidden();
});

test('minimap ticks are keyboard reachable with a single tab stop', async ({ page }) => {
  // The longer demo chat, so arrow/End navigation is actually exercised.
  await openDemoChat(page, 1);
  const ticks = page.getByTestId('minimap-tick');
  await expect(ticks.first()).toBeVisible();
  const count = await ticks.count();
  expect(count).toBeGreaterThan(1);
  await expect(page.locator('[data-testid="minimap-tick"][tabindex="0"]')).toHaveCount(1);

  await ticks.first().focus();
  await expect(page.getByTestId('minimap-preview')).toBeVisible();
  await page.keyboard.press('ArrowDown');
  await expect(ticks.nth(1)).toBeFocused();
  await page.keyboard.press('End');
  await expect(ticks.nth(count - 1)).toBeFocused();
  await page.keyboard.press('Escape');
  await expect(page.getByTestId('minimap-preview')).toBeHidden();
});

test('minimap is hidden on narrow screens', async ({ page }) => {
  await openDemoChat(page);
  await page.setViewportSize({ width: 390, height: 844 });
  await expect(page.getByTestId('conversation-minimap')).toBeHidden();
});

test('jumping to a turn that lands at the tail keeps auto-scroll on', async ({ page }) => {
  // The one-turn demo chat fits the viewport, so the jump cannot move it.
  await openDemoChat(page, 0);
  const ticks = page.getByTestId('minimap-tick');
  await expect(ticks.first()).toBeVisible();
  await ticks.last().click();
  // Auto-retrying assertion: the settle frame runs after the jump, so a fixed
  // sleep can race it on a slow runner.
  await expect(page.getByRole('button', { name: 'Scroll to bottom' })).toBeHidden({
    timeout: 1000,
  });
});
