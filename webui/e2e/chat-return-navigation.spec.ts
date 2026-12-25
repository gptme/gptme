import { test, expect, type Page } from '@playwright/test';

async function openChat(page: Page) {
  await page.goto('/chat?demo=1');
  await page.getByTestId('conversation-title').first().click();
  await expect(page).toHaveURL(/\/chat\/[^?]+/);
  return page.url();
}

for (const section of ['External', 'Tasks', 'Agents', 'Workspaces', 'History', 'Skills', 'Admin']) {
  test(`Chat resumes the native conversation after visiting ${section}`, async ({ page }) => {
    const chatUrl = await openChat(page);
    await page
      .getByTestId('nav-sidebar')
      .getByRole('button', { name: section, exact: true })
      .click();
    await expect(page).not.toHaveURL(chatUrl);
    await page
      .getByTestId('nav-sidebar')
      .getByRole('button', { name: 'Chat', exact: true })
      .click();
    await expect(page).toHaveURL(chatUrl);
    await expect(page.getByRole('main', { name: 'Chat content' })).toBeVisible();
  });
}

test('mobile Chat returns from External, Tasks and History', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  // Select the chat at desktop width, then verify the real mobile navigation.
  await page.setViewportSize({ width: 1280, height: 800 });
  const chatUrl = await openChat(page);
  await page.setViewportSize({ width: 390, height: 844 });
  const nav = page.getByRole('navigation');
  await nav.getByRole('button', { name: 'More', exact: true }).click();
  await page.getByRole('dialog').getByRole('link', { name: 'External', exact: true }).click();
  await expect(page).toHaveURL(/\/external-sessions/);
  await nav.getByRole('link', { name: 'Chat', exact: true }).click();
  await expect(page).toHaveURL(chatUrl);
  for (const section of ['Tasks', 'History']) {
    await nav.getByRole('link', { name: section, exact: true }).click();
    await expect(page).not.toHaveURL(chatUrl);
    await nav.getByRole('link', { name: 'Chat', exact: true }).click();
    await expect(page).toHaveURL(chatUrl);
  }
  await page.screenshot({ path: 'test-results/chat-return-mobile.png' });
});

test('explicit New chat, deep links, back and forward remain authoritative', async ({ page }) => {
  const chatUrl = await openChat(page);
  const nav = page.getByTestId('nav-sidebar');
  await page.getByRole('button', { name: 'New conversation', exact: true }).click();
  await expect(page).toHaveURL(/\/chat\?demo=1$/);
  await page.goBack();
  await expect(page).toHaveURL(chatUrl);
  await page.goForward();
  await expect(page).toHaveURL(/\/chat\?demo=1$/);
  await nav.getByRole('button', { name: 'External', exact: true }).click();
  await nav.getByRole('button', { name: 'Chat', exact: true }).click();
  await expect(page).toHaveURL(/\/chat\?demo=1&server=/);
  await page.goto(chatUrl);
  await expect(page).toHaveURL(chatUrl);
  await expect(page.getByRole('main', { name: 'Chat content' })).toBeVisible();
  await page.screenshot({ path: 'test-results/chat-return-desktop.png' });
});

test('unavailable remembered conversation shows an honest error and New chat escape', async ({
  page,
}) => {
  await page.goto('/chat/unavailable-conversation?demo=1');
  const error = page
    .getByRole('main', { name: 'Chat content' })
    .getByText('Failed to load conversation', { exact: true });
  await expect(error).toBeVisible();
  await expect(page.getByRole('button', { name: 'New chat', exact: true })).toBeVisible();
  const nav = page.getByTestId('nav-sidebar');
  await nav.getByRole('button', { name: 'External', exact: true }).click();
  await nav.getByRole('button', { name: 'Chat', exact: true }).click();
  await expect(page).toHaveURL(/\/chat\/unavailable-conversation\?/);
  await expect(error).toBeVisible();
  await page.getByRole('button', { name: 'New chat', exact: true }).click();
  await expect(page).toHaveURL(/\/chat\?demo=1$/);
});
