import { test, expect } from '@playwright/test';

// A provider's error often ends in JSON without spaces. It used to widen the
// text beyond the toast, which cut off the advice in front of it, and on a
// phone the error under the message ran across Retry and off the screen.
test('a long error without spaces stays inside its toast and its message', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 800 });
  const id = 'long-error';
  const error = `This model is retired. Choose another model. ${JSON.stringify({
    code: 'model_not_found_' + 'x'.repeat(120),
  })}`;
  // The page reloads the chat whenever the short event stream ends.
  const log: unknown[] = [];
  await page.route('**/api/**', async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    const headers = {
      'Access-Control-Allow-Origin': request.headers()['origin'] ?? '*',
      'Access-Control-Allow-Credentials': 'true',
      'Access-Control-Allow-Headers': 'Authorization, Content-Type',
      'Access-Control-Allow-Methods': 'GET, POST, PUT, PATCH, DELETE, OPTIONS',
    };
    const reply = (json: unknown, status = 200) => route.fulfill({ status, headers, json });
    if (request.method() === 'OPTIONS') return route.fulfill({ status: 204, headers });
    if (path === '/api/v2') return reply({ api_version: 2, contract_revision: 5 });
    if (path.endsWith('/models'))
      return reply({
        default: 'mock/echo',
        recommended: [],
        models: [{ id: 'mock/echo', provider: 'mock', model: 'echo' }],
      });
    if (path.endsWith('/user/settings')) return reply({ providers_configured: ['mock'] });
    if (path.endsWith('/user')) return reply({ username: 'toast-test' });
    if (path.endsWith('/events')) {
      const connected = {
        type: 'connected',
        session_id: 'toast-session',
        generating: false,
        executing_tools: [],
        pending_tools: [],
      };
      return route.fulfill({
        headers: { ...headers, 'Content-Type': 'text/event-stream' },
        body: `data: ${JSON.stringify(connected)}\n\n`,
      });
    }
    if (path.endsWith('/step')) return reply({ error }, 400);
    if (path.endsWith('/config')) return reply({ model: 'mock/echo', stream: true });
    if (path.endsWith('/conversations') || path.endsWith('/conversations/'))
      return reply({ conversations: [{ id, name: id, message_count: 0, modified: 1796688000 }] });
    if (path.endsWith(`/conversations/${id}`)) {
      if (request.method() === 'POST') log.push(request.postDataJSON());
      return reply({ id, name: id, log, branches: {}, workspace: '.' });
    }
    return reply({});
  });

  await page.goto(`/chat/${id}`);
  await page.getByTestId('chat-input').fill('Hello');
  await page.getByTestId('chat-input').press('Enter');

  const toast = page.locator('li[data-state="open"]').filter({ hasText: 'Choose another model' });
  await expect(toast).toBeVisible();
  const row = page
    .getByRole('button', { name: 'Retry', exact: true })
    .locator('..')
    .locator('span');
  for (const text of [toast, row.first()]) {
    expect(await text.evaluate((el) => el.scrollWidth - el.clientWidth)).toBeLessThanOrEqual(0);
  }
});
