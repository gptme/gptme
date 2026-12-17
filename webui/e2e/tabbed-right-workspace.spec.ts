import { test, expect } from '@playwright/test';

test('tabbed right workspace opens, switches, reorders, and closes tabs without disturbing chat scroll position', async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto('/?demo=1');
  await page.getByText('Introduction to gptme').click();

  // Scroll the chat viewport to a known position and record it
  const viewport = page.getByTestId('message-scroll-viewport');
  await expect(viewport).toBeVisible();
  await viewport.evaluate((el) => {
    el.scrollTop = 120;
  });
  const initialScrollTop = await viewport.evaluate((el) => el.scrollTop);
  expect(initialScrollTop).toBeGreaterThan(0);

  // Open Chat Settings from the right rail
  await page.getByRole('button', { name: 'Chat Settings', exact: true }).click();
  await expect(page.getByTestId('right-workspace-tabbar')).toBeVisible();
  await expect(page.getByTestId('workspace-tab-settings')).toHaveAttribute('aria-selected', 'true');

  // Open Artifacts via the + menu
  await page.getByTestId('workspace-new-tab-button').click();
  await expect(page.getByTestId('workspace-new-tab-menu')).toBeVisible();
  await page.getByTestId('workspace-new-tab-input').fill('art');
  await page.getByTestId('workspace-new-tab-item-artifacts').click();

  await expect(page.getByTestId('workspace-tab-artifacts')).toHaveAttribute(
    'aria-selected',
    'true'
  );
  await expect(page.getByTestId('workspace-tab-settings')).toHaveAttribute(
    'aria-selected',
    'false'
  );

  // Switch tab with ArrowLeft and back with ArrowRight
  await page.getByTestId('workspace-tab-artifacts').focus();
  await page.keyboard.press('ArrowLeft');
  await expect(page.getByTestId('workspace-tab-settings')).toHaveAttribute('aria-selected', 'true');
  await page.keyboard.press('ArrowRight');
  await expect(page.getByTestId('workspace-tab-artifacts')).toHaveAttribute(
    'aria-selected',
    'true'
  );

  // Reorder artifacts before settings via Alt+ArrowLeft
  await page.keyboard.press('Alt+ArrowLeft');
  const tabOrder = await page
    .locator('[data-testid="right-workspace-tabbar"] [role="tab"]')
    .evaluateAll((els) => els.map((el) => el.getAttribute('data-testid')));
  expect(tabOrder).toEqual(['workspace-tab-artifacts', 'workspace-tab-settings']);

  // Close artifacts tab -> settings becomes active
  await page.getByTestId('workspace-tab-close-artifacts').click();
  await expect(page.getByTestId('workspace-tab-artifacts')).toHaveCount(0);
  await expect(page.getByTestId('workspace-tab-settings')).toHaveAttribute('aria-selected', 'true');

  // Close last tab -> right panel hides
  await page.getByTestId('workspace-tab-close-settings').click();
  await expect(page.locator('[data-panel-id="chat-details"]')).toHaveCount(0);

  // Chat scroll position is untouched (within minor layout reflow tolerance)
  const finalScrollTop = await viewport.evaluate((el) => el.scrollTop);
  expect(Math.abs(finalScrollTop - initialScrollTop)).toBeLessThanOrEqual(50);
});
