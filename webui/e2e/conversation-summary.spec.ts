import { test, expect, type Page } from '@playwright/test';

async function openDemoChat(page: Page) {
  await page.setViewportSize({ width: 1280, height: 800 });
  await page.goto('/chat?demo=1');
  // "Introduction to gptme": it runs a web search through ipython.
  await page.getByTestId('conversation-title').filter({ hasText: 'Introduction to gptme' }).click();
  await expect(page).toHaveURL(/\/chat\/[^?]+/);
}

// Outputs need the artifacts API, which the offline demo client cannot serve
// (its base URL is demo://offline); the output -> Artifacts panel path is
// covered by the ConversationSummary and ArtifactsPanel jest tests.
test('summary groups subagents and sources from the log and is honest about outputs', async ({
  page,
}) => {
  await openDemoChat(page);
  await page.getByTestId('conversation-summary-trigger').click();
  const summary = page.getByTestId('conversation-summary');
  await expect(summary).toBeVisible();

  await expect(summary.getByText('Couldn’t load outputs')).toBeVisible();
  // The demo chat has no subagents, and one executed web search.
  await expect(summary.getByText('No subagents in loaded messages')).toBeVisible();
  await expect(summary.getByTestId('conversation-summary-source')).toHaveText([
    'gptme github repository',
  ]);
  await expect(summary.getByText('Retrieved, not cited')).toBeVisible();
});

test('summary is keyboard operable; a source opens its step in the workspace', async ({ page }) => {
  await openDemoChat(page);
  const trigger = page.getByTestId('conversation-summary-trigger');
  await trigger.focus();
  await page.keyboard.press('Enter');
  const summary = page.getByTestId('conversation-summary');
  await expect(summary).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(summary).toBeHidden();
  await expect(trigger).toBeFocused();

  await trigger.click();
  await summary.getByTestId('conversation-summary-source').first().click();
  await expect(summary).toBeHidden();
  await expect(page.getByTestId('step-panel')).toBeVisible();
  await expect(page.getByTestId('step-panel')).toContainText('gptme github repository');
});
