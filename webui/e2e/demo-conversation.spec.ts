import { test, expect } from '@playwright/test';

// The public demo is the only way to try the chat without an account. Its reply
// used to end without the event that ends a turn, so the composer kept showing
// Stop, and a second message waited forever as a steer.
test('the demo finishes its reply and answers a second message', async ({ page }) => {
  await page.goto('/?demo=1');
  const composer = page.getByTestId('chat-input');
  const replies = page.getByText('This was a recorded example');

  await composer.fill('Write a Python script');
  await composer.press('Enter');
  await expect(replies).toHaveCount(1);
  await expect(page.getByRole('button', { name: /stop/i })).toBeHidden();

  await composer.fill('second question');
  await composer.press('Enter');
  await expect(replies).toHaveCount(2);
  await expect(page.getByRole('button', { name: /stop/i })).toBeHidden();
});
