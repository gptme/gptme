import { test, expect } from '@playwright/test';

test.describe('Conversation title bar', () => {
  test('shows the title above the chat and opens session actions below it', async ({ page }) => {
    await page.setViewportSize({ width: 1280, height: 900 });
    await page.goto('/?demo=1');
    await page.getByText('Introduction to gptme').first().click();

    // One top bar: the title lives in the app bar, not a second row above the chat.
    const bar = page.getByTestId('menubar-title-slot').getByTestId('conversation-title-bar');
    await expect(bar).toBeVisible();
    await expect(page.getByTestId('conversation-title-bar')).toHaveCount(1);
    await expect(page.getByTestId('conversation-title-bar-name')).toHaveText(
      'Introduction to gptme'
    );

    const trigger = page.getByRole('button', { name: /^Conversation actions for / });
    // Measure before opening: the open menu hides the page from the a11y tree.
    const triggerBox = await trigger.boundingBox();
    await trigger.click();
    const menu = page.getByRole('menu');
    await expect(menu).toBeVisible();
    // The menu opens directly below the title, not elsewhere in the window.
    const menuBox = await menu.boundingBox();
    expect(menuBox!.y).toBeGreaterThan(triggerBox!.y + triggerBox!.height / 2);
    expect(Math.abs(menuBox!.x - triggerBox!.x)).toBeLessThan(24);
    await page.screenshot({ path: test.info().outputPath('title-menu-open.png') });

    // Demo chats are read-only: mutating actions are hidden, not shown disabled.
    await expect(page.getByRole('menuitem', { name: 'Copy link' })).toBeVisible();
    await expect(page.getByRole('menuitem', { name: 'Open in split view' })).toBeVisible();
    await expect(page.getByRole('menuitem', { name: 'Delete' })).toHaveCount(0);

    // Keyboard: Escape closes and returns focus to the title.
    await page.keyboard.press('Escape');
    await expect(menu).toBeHidden();
    await expect(trigger).toBeFocused();

    await trigger.press('Enter');
    await page.getByRole('menuitem', { name: 'Open in split view' }).click();
    await expect(page.getByTestId('split-pane-left')).toBeVisible();
  });
});
