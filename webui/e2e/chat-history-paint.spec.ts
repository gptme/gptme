import { test, expect } from '@playwright/test';

// Synthetic endpoints isolate transcript paint from optional config latency.
// This measures a critical-path dependency, not production hosted LCP.
test('paints history before the delayed chat config arrives', async ({ page }) => {
  const text = 'Synthetic history should be visible before model configuration finishes.';
  let configStarted = 0;
  let configFinished = 0;
  await page.route('**/api/**', async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    const headers = {
      'Access-Control-Allow-Origin': request.headers()['origin'] ?? '*',
      'Access-Control-Allow-Credentials': 'true',
      'Access-Control-Allow-Headers': 'Authorization, Content-Type',
      'Access-Control-Allow-Methods': 'GET, POST, PUT, DELETE, OPTIONS',
    };
    const reply = (json: unknown) => route.fulfill({ headers, json });
    if (request.method() === 'OPTIONS') return route.fulfill({ status: 204, headers });
    if (path === '/api/v2') return reply({ api_version: 2, contract_revision: 5 });
    if (path.endsWith('/models'))
      return reply({ default: 'mock/echo', models: [], recommended: [] });
    if (path.endsWith('/user/settings')) return reply({ providers_configured: ['mock'] });
    if (path.endsWith('/user')) return reply({ username: 'synthetic-paint' });
    if (path.endsWith('/config')) {
      configStarted = Date.now();
      await new Promise((resolve) => setTimeout(resolve, 2000));
      configFinished = Date.now();
      return reply({ chat: { model: 'mock/echo' } });
    }
    if (path.endsWith('/events'))
      return route.fulfill({
        headers: { ...headers, 'Content-Type': 'text/event-stream' },
        body: `data: ${JSON.stringify({ type: 'connected', session_id: 'synthetic-paint' })}\n\n`,
      });
    if (path.endsWith('/conversations/paint-synthetic'))
      return reply({
        id: 'paint-synthetic',
        name: 'Synthetic paint',
        logfile: 'paint-synthetic',
        workspace: '.',
        branches: {},
        log: [{ role: 'assistant', content: text, timestamp: '2026-12-08T00:00:00Z' }],
      });
    if (path.endsWith('/conversations')) return reply({ conversations: [] });
    return reply({ tasks: [], sessions: [], files: [], workspaces: [], agents: [] });
  });
  await page.goto('/chat/paint-synthetic');
  await expect(page.getByText(text, { exact: true })).toBeVisible();
  const visibleAt = Date.now();
  expect(configStarted).toBeGreaterThan(0);
  expect(configFinished).toBe(0);
  await expect.poll(() => configFinished).toBeGreaterThan(0);
  console.log(
    JSON.stringify({
      visibleAfterConfigStartMs: visibleAt - configStarted,
      configDurationMs: configFinished - configStarted,
      avoidedWaitMs: configFinished - visibleAt,
    })
  );
});
