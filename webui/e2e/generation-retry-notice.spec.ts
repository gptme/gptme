import { test, expect } from '@playwright/test';

// Real EventSource + rendered notice, synthetic server events (no LLM). The
// second stream is a reconnect while the server is still backing off: its
// snapshot only confirms the running generation, so the notice must stay.
test('retry notice says why the reply is waiting and survives a reconnect', async ({ page }) => {
  const id = 'generation-retry-notice';
  let streams = 0;
  let reconnect!: () => void;
  let hold!: () => void;
  const reconnectGate = new Promise<void>((resolve) => (reconnect = resolve));
  const holdGate = new Promise<void>((resolve) => (hold = resolve));
  await page.route('**/api/**', async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    const headers = {
      'Access-Control-Allow-Origin': request.headers()['origin'] ?? '*',
      'Access-Control-Allow-Credentials': 'true',
      'Access-Control-Allow-Headers': 'Authorization, Content-Type',
      'Access-Control-Allow-Methods': 'GET, POST, PUT, PATCH, DELETE, OPTIONS',
    };
    const reply = (json: unknown) => route.fulfill({ headers, json });
    if (request.method() === 'OPTIONS') return route.fulfill({ status: 204, headers });
    if (path === '/api/v2') return reply({ api_version: 2, contract_revision: 5 });
    if (path.endsWith('/models'))
      return reply({
        default: 'mock/echo',
        recommended: [],
        models: [{ id: 'mock/echo', provider: 'mock', model: 'echo' }],
      });
    if (path.endsWith('/user/settings')) return reply({ providers_configured: ['mock'] });
    if (path.endsWith('/user')) return reply({ username: 'retry-test' });
    if (path.endsWith('/events')) {
      const stream = ++streams;
      if (stream === 2) await reconnectGate;
      if (stream >= 3) await holdGate;
      const snapshot = {
        type: 'connected',
        session_id: 'retry-session',
        generating: true,
        executing_tools: [],
        pending_tools: [],
      };
      const events =
        stream === 1
          ? [
              snapshot,
              { type: 'generation_started' },
              {
                type: 'generation_retry',
                attempt: 1,
                max_attempts: 5,
                delay: 7.5,
                reason: 'The provider is overloaded (HTTP 529)',
              },
            ]
          : [snapshot];
      return route.fulfill({
        headers: { ...headers, 'Content-Type': 'text/event-stream' },
        body: events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(''),
      });
    }
    if (path.endsWith('/config')) return reply({ model: 'mock/echo', stream: true });
    if (path.endsWith('/conversations') || path.endsWith('/conversations/'))
      return reply({ conversations: [{ id, name: id, message_count: 1, modified: 1796688000 }] });
    if (path.endsWith(`/conversations/${id}`))
      return reply({
        id,
        name: id,
        log: [
          {
            role: 'user',
            content: 'Summarise the release notes',
            timestamp: '2026-12-24T23:00:00Z',
          },
        ],
        branches: {},
        workspace: '.',
      });
    return reply({});
  });

  await page.goto(`/chat/${id}`);
  const notice = page.getByRole('status').filter({ hasText: 'Model request failed' });
  await expect(notice).toContainText(
    'Model request failed: The provider is overloaded (HTTP 529). Retrying (attempt 2 of 5, pause 8s).'
  );
  await page.screenshot({ path: 'test-results/generation-retry-notice.png' });

  const reconnected = page.waitForResponse(
    (response) => new URL(response.url()).pathname.endsWith('/events') && streams === 2
  );
  reconnect();
  await reconnected;
  await expect(notice).toBeVisible();
  hold();
});
